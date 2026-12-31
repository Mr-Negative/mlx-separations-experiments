"""Tests for run_bs_roformer_mlx.py. They use tiny random or fake models: no checkpoints needed."""

import sys

import numpy as np
import pytest
import soundfile as sf
import torch

import run_bs_roformer_mlx as runner
from async_probe import run_async, run_sequential

RATE = 44100
CHUNK = 8000


class IdentityModel:
    """Returns its input as the only stem and remembers the chunks it was given."""

    num_stems = 1

    def __init__(self):
        self.chunks = []

    def separate(self, audio, mode=None):
        self.chunks.extend(audio.clone())
        return audio[:, None]


def ramp(length=60000):
    # every sample holds its own position (from 1), so a chunk shows which part of the track it contains
    return torch.arange(1, length + 1, dtype=torch.float32).repeat(2, 1)


# ---- chunking ----


@pytest.mark.parametrize("overlap", [1, 2, 4])
@pytest.mark.parametrize("offset", [0, 1234])
def test_chunks_add_up_to_the_input(overlap, offset):
    audio = ramp()
    out = runner.separate(IdentityModel(), audio, CHUNK, overlap, None, "cpu", offset=offset)
    torch.testing.assert_close(out[0], audio, rtol=1e-5, atol=0.01)


def shifted_grid(offset):
    """Where the chunk grid of each pass falls on the track, as a position within one chunk step."""
    model = IdentityModel()
    audio = ramp()
    out = runner.separate_with_shifts(model, audio, CHUNK, 2, None, "cpu", shifts=4, max_shift=2000, offset=offset)
    torch.testing.assert_close(out[0], audio, rtol=1e-5, atol=0.01)
    # chunks completely inside the track are plain ramps; their first value is their position
    starts = [int(chunk[0, 0]) for chunk in model.chunks if chunk[0, 0] > 0 and (chunk[0].diff() == 1).all()]
    grids = [start % (CHUNK // 2) for start in starts]
    return list(dict.fromkeys(grids))


def test_shifts_move_the_chunks():
    grids = shifted_grid(offset=0)
    assert np.diff(grids).tolist() == [500, 500, 500]


def test_shifts_respect_offset():
    without, with_offset = shifted_grid(offset=0), shifted_grid(offset=300)
    assert len(without) == len(with_offset) == 4
    assert [(a - b) % (CHUNK // 2) for a, b in zip(without, with_offset)] == [300] * 4


# ---- folder input ----


def plan(folder, files, output_root=None, names=("vocals", "other"), **options):
    for name in files:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    jobs, skipped = runner.plan_folder(folder, output_root, list(names), **options)
    return ({str(path.relative_to(folder)): base for path, _, base in jobs},
            {str(path.relative_to(folder)) for path in skipped})


def test_same_name_with_different_extensions(tmp_path):
    jobs, skipped = plan(tmp_path, ["song.wav", "Song.flac", "single.mp3"])
    assert jobs == {"song.wav": "song_wav", "Song.flac": "Song_flac", "single.mp3": "single"}
    assert not skipped


def test_same_name_in_different_folders_is_no_collision(tmp_path):
    jobs, _ = plan(tmp_path, ["a/song.wav", "b/song.flac"])
    assert jobs == {"a/song.wav": "song", "b/song.flac": "song"}


def test_input_named_like_a_stem_is_processed(tmp_path):
    jobs, skipped = plan(tmp_path, ["backing_vocals.wav", "song.wav", "song_vocals.flac"])
    assert set(jobs) == {"backing_vocals.wav", "song.wav", "song_vocals.flac"}
    assert not skipped


def test_earlier_outputs_are_skipped(tmp_path):
    outputs = {"song_vocals.wav", "song_other.wav", "twice_wav_vocals.wav", "twice_flac_other.wav"}
    jobs, skipped = plan(tmp_path, ["song.mp3", "twice.wav", "twice.flac", *outputs])
    assert set(jobs) == {"song.mp3", "twice.wav", "twice.flac"}
    assert skipped == outputs


def test_output_folder_inside_the_input_folder_is_skipped(tmp_path):
    jobs, skipped = plan(tmp_path, ["song.wav", "separated/song_vocals.wav"], tmp_path / "separated")
    assert set(jobs) == {"song.wav"}
    assert skipped == {"separated/song_vocals.wav"}


@pytest.mark.parametrize("output", [".", ".."])
def test_output_folder_same_as_or_above_the_input_folder(tmp_path, output):
    folder = tmp_path / "in"
    jobs, _ = plan(folder, ["song.wav"], folder / output)
    assert set(jobs) == {"song.wav"}


# ---- saving ----


@pytest.mark.parametrize("subtype, peak, warns", [
    ("PCM_16", 1.4, True), ("PCM_24", 1.4, True), ("PCM_16", 0.9, False), ("FLOAT", 1.4, False),
])
def test_clipping_warning(tmp_path, capsys, subtype, peak, warns):
    path = tmp_path / "out.wav"
    runner.save_audio(path, torch.tensor([[0.0, -peak], [0.1, 0.2]]), RATE, subtype)
    assert ("clipped" in capsys.readouterr().out) == warns
    assert sf.info(path).subtype == subtype


# ---- checkpoints and the whole script ----


class RunsCode:
    """Pickles to a call that creates a file when it is unpickled."""

    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return open, (str(self.path), "w")


def test_checkpoint_code_only_runs_when_trusted(tmp_path):
    marker, checkpoint = tmp_path / "code_ran", tmp_path / "model.ckpt"
    torch.save({"state_dict": {"weight": torch.ones(2)}, "extra": RunsCode(marker)}, checkpoint)
    with pytest.raises(SystemExit, match="--trust-checkpoint"):
        runner.load_checkpoint_state(checkpoint)
    assert not marker.exists()

    state = runner.load_checkpoint_state(checkpoint, trust=True)
    assert marker.exists()
    assert list(state) == ["weight"]


def test_missing_checkpoint_is_reported_as_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        runner.load_checkpoint_state(tmp_path / "missing.ckpt")


CONFIG = """
audio: {chunk_size: 22050, sample_rate: 44100}
model: {dim: 16, depth: 1, heads: 2, dim_head: 8, stereo: true, num_stems: 1, time_transformer_depth: 1,
        freq_transformer_depth: 1, freqs_per_bands: !!python/tuple [512, 513], mask_estimator_depth: 2}
training: {instruments: [vocals, other], target_instrument: vocals}
"""


def tiny_state():
    dim, inner = 16, 16
    state = {"final_norm.gamma": torch.ones(dim)}

    def add_linear(key, inputs, outputs, bias=True):
        state[f"{key}.weight"] = torch.randn(outputs, inputs) * 0.1
        if bias:
            state[f"{key}.bias"] = torch.randn(outputs) * 0.1

    for band, freqs in enumerate((512, 513)):
        size = freqs * 4  # stereo, real and imaginary
        state[f"band_split.to_features.{band}.0.gamma"] = torch.ones(size)
        add_linear(f"band_split.to_features.{band}.1", size, dim)
        add_linear(f"mask_estimators.0.to_freqs.{band}.0.0", dim, 32)
        add_linear(f"mask_estimators.0.to_freqs.{band}.0.2", 32, size * 2)
    for axis in (0, 1):
        attn, ff = f"layers.0.{axis}.layers.0.0", f"layers.0.{axis}.layers.0.1"
        state[f"{attn}.norm.gamma"] = state[f"{ff}.net.0.gamma"] = torch.ones(dim)
        add_linear(f"{attn}.to_qkv", dim, inner * 3, bias=False)
        add_linear(f"{attn}.to_gates", dim, 2)
        add_linear(f"{attn}.to_out.0", inner, dim, bias=False)
        add_linear(f"{ff}.net.1", dim, 64)
        add_linear(f"{ff}.net.4", 64, dim)
    return state


@pytest.mark.parametrize("chunk_count", [0, 1, 4])
@pytest.mark.parametrize("half", [False, True])
def test_async_gives_the_same_stems_in_the_same_order(tmp_path, chunk_count, half):
    torch.manual_seed(0)
    (tmp_path / "model.yaml").write_text(CONFIG)
    config = runner.load_yaml(tmp_path / "model.yaml")
    model = runner.RoformerMLX(config["model"], compile=False, half=half).load_state_dict(tiny_state())
    rng = np.random.default_rng(0)
    chunks = [rng.uniform(-0.3, 0.3, (1, 2, 22050)).astype(np.float32) for _ in range(chunk_count)]

    expected, result = run_sequential(model, chunks), run_async(model, chunks)
    assert len(result) == len(expected) == chunk_count
    for stems, reference in zip(result, expected):
        assert np.abs(reference).max() > 0
        np.testing.assert_allclose(stems, reference, atol=1e-6)


def test_folder_run_end_to_end(tmp_path, monkeypatch, capsys):
    torch.manual_seed(0)
    (tmp_path / "model.yaml").write_text(CONFIG)
    torch.save({"state_dict": tiny_state()}, tmp_path / "model.ckpt")
    folder = tmp_path / "in"
    folder.mkdir()
    inputs = {"song.wav": "song_wav", "song.flac": "song_flac", "backing_vocals.wav": "backing_vocals"}
    rng = np.random.default_rng(0)
    for name in inputs:
        sf.write(folder / name, rng.uniform(-0.3, 0.3, (30000, 2)), RATE)
    monkeypatch.setattr(sys, "argv", ["run", str(tmp_path / "model.yaml"), str(tmp_path / "model.ckpt"),
                                      str(folder), "--no-compile"])

    runner.main()
    assert "Done, 0 failed" in capsys.readouterr().out
    expected = {f"{base}_{stem}.wav" for base in inputs.values() for stem in ("vocals", "other")}
    assert {path.name for path in folder.iterdir()} == expected | set(inputs)
    for name, base in inputs.items():
        original = sf.read(folder / name)[0]
        stems = [sf.read(folder / f"{base}_{stem}.wav")[0] for stem in ("vocals", "other")]
        assert np.abs(stems[0]).max() > 0
        np.testing.assert_allclose(sum(stems), original, atol=1e-5)

    # a second run finds its own outputs and has nothing left to do
    runner.main()
    out = capsys.readouterr().out
    assert "Skipping 6 file(s)" in out
    assert out.count("Already done") == 3
    assert {path.name for path in folder.iterdir()} == expected | set(inputs)
