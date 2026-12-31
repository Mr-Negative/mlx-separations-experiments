"""
check_song.py - checks run_bs_roformer_mlx.py with a real checkpoint on part of a real song.

  1. normal settings: stems are valid and not all silent, and (with --old) the same as from an older version
  2. --overlap 1:     no silent samples where two chunks meet
  3. --shifts 2:      the second pass really uses different chunks

The stems are saved for listening. Nothing else is written.

Usage:
    python check_song.py model.yaml model.ckpt song.flac [--half] [--old old_version.py] [--new new_version.py]
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import soundfile as sf
import torch


def load_script(path: Path, name: str):
    if not path.is_file():
        raise SystemExit(f"Script not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Recorder:
    """Passes chunks on to the model and keeps a copy of them."""

    def __init__(self, model):
        self.model, self.num_stems, self.chunks = model, model.num_stems, []

    def separate(self, audio, mode=None):
        self.chunks.extend(audio.clone())
        return self.model.separate(audio, mode)


def main():
    parser = argparse.ArgumentParser(description="Check run_bs_roformer_mlx.py on part of a real song")
    parser.add_argument("config", help="model yml (MSST format)")
    parser.add_argument("checkpoint", help="model checkpoint (.ckpt)")
    parser.add_argument("song", help="an audio file")
    parser.add_argument("--new", type=Path, default=Path(__file__).with_name("run_bs_roformer_mlx.py"),
                        help="the script to check (default: run_bs_roformer_mlx.py next to this file)")
    parser.add_argument("--old", type=Path, default=None, help="an older version of the script to compare with")
    parser.add_argument("--half", action="store_true", help="16-bit network")
    parser.add_argument("--start", type=float, default=30, help="where the part starts, in seconds")
    parser.add_argument("--seconds", type=float, default=30, help="length of the part (longer than one chunk)")
    parser.add_argument("--output", type=Path, default=Path("check_song_output"), help="folder for the stems")
    parser.add_argument("--trust-checkpoint", action="store_true",
                        help="load checkpoints that store Python objects besides the weights; this can run code "
                             "from the file, so only use it for files you trust")
    args = parser.parse_args()

    new = load_script(args.new, "new_version")
    old = load_script(args.old, "old_version") if args.old else None
    config = new.load_yaml(args.config)
    rate, chunk = config["audio"].get("sample_rate", 44100), config["audio"]["chunk_size"]
    overlap = config.get("inference", {}).get("num_overlap", 2)

    audio, song_rate = new.read_stereo(args.song)
    audio = new.resample(audio, song_rate, rate)
    length = min(int(args.seconds * rate), audio.shape[-1])
    start = max(0, min(int(args.start * rate), audio.shape[-1] - length))
    audio = audio[:, start : start + length].clone()
    if length <= chunk:
        raise SystemExit(f"The part must be longer than one chunk ({chunk / rate:.1f} s): use a longer song or --seconds")
    if not audio.abs().max() > 0:
        raise SystemExit("This part of the song is silent: choose another --start")
    print(f"Checking {length / rate:.1f} s of {Path(args.song).name}, from {start / rate:.1f} s")

    results = []

    def report(name, passed, details):
        results.append(passed)
        print(f"{'PASS' if passed else 'FAIL'}  {name}: {details}\n")

    trust = {"trust": True} if args.trust_checkpoint else {}
    model = new.MLXSeparator(new.build_from_config(config["model"], args.checkpoint, half=args.half, **trust))
    names, _ = new.output_names(config, model.num_stems)

    print(f"\n1. Normal settings (overlap {overlap})")
    stems = new.separate(model, audio, chunk, overlap, None, "cpu")
    peaks = stems.abs().amax(dim=(1, 2)).tolist()
    report("stems", bool(torch.isfinite(stems).all()) and max(peaks) > 0,
           "peaks " + ", ".join(f"{name} {peak:.3f}" for name, peak in zip(names, peaks)))

    print("2. --overlap 1")
    single = new.separate(model, audio, chunk, 1, None, "cpu")
    seams = [position for seam in range(chunk, length, chunk) for position in (seam - 1, seam)]
    silent = [position for position in seams if not single[..., position].any() and audio[:, position].any()]
    report("chunk seams", not silent, f"{len(silent)} of {len(seams)} samples at the seams are silent")

    print("3. --shifts 2")
    recorder = Recorder(model)
    new.separate_with_shifts(recorder, audio, chunk, overlap, None, "cpu", 2, rate // 2)
    first, second = recorder.chunks[: len(recorder.chunks) // 2], recorder.chunks[len(recorder.chunks) // 2 :]
    second = [part for part in second if part.any()]  # silent chunks (padding at the edges) are all alike
    repeated = sum(any(torch.equal(a, b) for a in first) for b in second)
    report("shifted passes", repeated == 0, f"{repeated} of {len(second)} chunks in the second pass repeat the first")

    if old is not None:
        print("4. Old version, normal settings")
        del model, recorder  # don't keep two models in memory
        old_model = old.MLXSeparator(old.build_from_config(config["model"], args.checkpoint, half=args.half))
        old_stems = old.separate(old_model, audio, chunk, overlap, None, "cpu")
        difference = (stems - old_stems).abs().max().item()
        report("same as the old version", difference < 1e-5, f"largest difference {difference:.1e} (limit 1e-5)")

    args.output.mkdir(parents=True, exist_ok=True)
    for name, stem in zip(names, stems):
        path = args.output / f"{Path(args.song).stem}_part_{name}.wav"
        sf.write(path, stem.numpy().T, rate, subtype="FLOAT")
        print(f"Saved {path}")
    print(f"\n{sum(results)} of {len(results)} checks passed. Now listen to the files in {args.output}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
