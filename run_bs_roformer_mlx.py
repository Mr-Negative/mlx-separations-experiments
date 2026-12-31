"""
run_bs_roformer_mlx.py - BS-RoFormer and Mel-Band RoFormer music source separation in MLX (Apple Silicon).

Runs Music-Source-Separation-Training (MSST) checkpoints (.ckpt + .yaml): vocal / instrumental,
multi-stem (e.g. BS-RoFormer SW 6 stems), de-reverb, denoise and other RoFormer models.
The network runs in MLX on the Apple GPU; PyTorch is only used to read the checkpoint, resample audio
and cut the audio into overlapping chunks.

Usage:
    python run_bs_roformer_mlx.py model.yaml model.ckpt <file or folder> [output_dir] [options]

See README.md for options, speed and accuracy.

Requires: Apple Silicon Mac, Python 3.10+, pip install mlx torch numpy soundfile pyyaml
"""

import argparse
import math
import pickle
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import yaml

AUDIO_EXTENSIONS = {".wav", ".aif", ".aiff", ".flac", ".ogg", ".mp3"}

DEFAULT_FREQS_PER_BANDS = (
    (2,) * 24 + (4,) * 12 + (12,) * 8 + (24,) * 8 + (48,) * 8 + (128, 129)
)


# ---------------------------------------------------------------------------
# Audio: loading and sample rate conversion
# ---------------------------------------------------------------------------


def _sinc_kernel(orig_rate: int, new_rate: int, filter_width: int, rolloff: float, dtype):
    # windowed-sinc polyphase kernel: one filter per output phase
    base_freq = min(orig_rate, new_rate) * rolloff
    width = math.ceil(filter_width * orig_rate / base_freq)
    taps = torch.arange(-width, width + orig_rate, dtype=torch.float64)[None, None] / orig_rate
    phases = -torch.arange(new_rate, dtype=torch.float64)[:, None, None] / new_rate
    t = (phases + taps) * base_freq
    t = t.clamp(-filter_width, filter_width)
    window = torch.cos(t * math.pi / filter_width / 2) ** 2
    t = t * math.pi
    sinc = torch.where(t == 0, torch.ones_like(t), torch.sin(t) / t)
    kernel = sinc * window * (base_freq / orig_rate)
    return kernel.to(dtype), width


def resample(audio: torch.Tensor, orig_rate: int, new_rate: int,
             filter_width: int = 32, rolloff: float = 0.97) -> torch.Tensor:
    """Resamples [..., samples] from orig_rate to new_rate."""
    if orig_rate == new_rate:
        return audio
    gcd = math.gcd(orig_rate, new_rate)
    orig_step, new_step = orig_rate // gcd, new_rate // gcd
    kernel, width = _sinc_kernel(orig_step, new_step, filter_width, rolloff, audio.dtype)

    leading = audio.shape[:-1]
    length = audio.shape[-1]
    flat = audio.reshape(-1, 1, length)
    flat = F.pad(flat, (width, width + orig_step))
    out = F.conv1d(flat, kernel.to(audio.device), stride=orig_step)  # [n, new_step, frames]
    out = out.transpose(1, 2).reshape(flat.shape[0], -1)
    target_length = math.ceil(new_step * length / orig_step)
    return out[..., :target_length].reshape(*leading, target_length)


def read_stereo(path: str) -> tuple[torch.Tensor, int]:
    """Reads a file as stereo float32 [2, samples] at its own sample rate."""
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    return torch.from_numpy(audio[:, :2].T.copy()), sample_rate


# ---------------------------------------------------------------------------
# Checkpoint and yml
# ---------------------------------------------------------------------------


def load_yaml(path: str) -> dict:
    # MSST configs use !!python/tuple tags; read them as plain lists
    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor(
        "tag:yaml.org,2002:python/tuple", lambda loader, node: list(loader.construct_sequence(node))
    )
    with open(path) as config_file:
        return yaml.load(config_file, Loader=Loader)


def load_checkpoint_state(path: str, trust: bool = False) -> dict:
    """
    Loads an MSST checkpoint and returns a plain state dict.
    trust: allow checkpoints that store extra Python objects. Loading those can run any code the file
    contains, so it is never done unless asked for.
    """
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as error:
        if not trust:
            raise SystemExit(
                f"{path} can't be loaded safely: it is damaged, or it stores Python objects besides the weights.\n"
                "Loading such objects can run any code the file contains. If you trust where the file came from, "
                f"add --trust-checkpoint.\n\nDetails: {error}"
            ) from None
        print("Note: loading the checkpoint with full unpickling (--trust-checkpoint)")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("state_dict", "state", "model", "model_state_dict"):
        if isinstance(checkpoint, dict) and isinstance(checkpoint.get(key), dict):
            checkpoint = checkpoint[key]
    # strip wrapper prefixes (Lightning, DataParallel)
    for prefix in ("model.", "module."):
        if checkpoint and all(key.startswith(prefix) for key in checkpoint):
            checkpoint = {key[len(prefix):]: value for key, value in checkpoint.items()}
    return checkpoint


def mel_band_layout(sample_rate: int, n_fft: int, num_bands: int):
    """
    Which STFT bins belong to which band, as in MSST (librosa.filters.mel, Slaney scale and
    normalization, binarized). Re-implemented with numpy so librosa is not needed.
    Returns a bool tensor [num_bands, n_fft // 2 + 1].
    """
    import numpy as np

    def hz_to_mel(freqs):
        freqs = np.asanyarray(freqs, dtype=np.float64)
        f_sp = 200.0 / 3
        mels = freqs / f_sp
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        log_region = freqs >= min_log_hz
        mels = np.where(log_region, min_log_mel + np.log(np.maximum(freqs, 1e-10) / min_log_hz) / logstep, mels)
        return mels

    def mel_to_hz(mels):
        mels = np.asanyarray(mels, dtype=np.float64)
        f_sp = 200.0 / 3
        freqs = f_sp * mels
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        log_region = mels >= min_log_mel
        return np.where(log_region, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freqs)

    fft_freqs = np.fft.rfftfreq(n=n_fft, d=1.0 / sample_rate)
    mel_points = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(sample_rate / 2.0), num_bands + 2))
    fdiff = np.diff(mel_points)
    ramps = np.subtract.outer(mel_points, fft_freqs)
    weights = np.zeros((num_bands, len(fft_freqs)), dtype=np.float32)
    for index in range(num_bands):
        lower = -ramps[index] / fdiff[index]
        upper = ramps[index + 2] / fdiff[index + 1]
        weights[index] = np.maximum(0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_points[2 : num_bands + 2] - mel_points[:num_bands])
    weights *= enorm[:, np.newaxis]

    # same fixes as MSST: make sure the first and last bins are covered
    weights[0, 0] = 1.0
    weights[-1, -1] = 1.0
    layout = torch.from_numpy(weights > 0)
    if not layout.any(dim=0).all():
        raise ValueError("mel bands don't cover every frequency")
    return layout


# ---------------------------------------------------------------------------
# MLX building blocks
# ---------------------------------------------------------------------------


def rms_norm(x, gamma):
    # same as the PyTorch RMSNorm: x / ||x|| * sqrt(dim) * gamma  ==  x / rms(x) * gamma
    return mx.fast.rms_norm(x, gamma, 1e-24)


def linear(x, layer):
    # layer: {"w": [in, out] (already transposed), "b": [out] or None}
    out = x @ layer["w"]
    return out if layer["b"] is None else out + layer["b"]


def gelu(x):
    # exact GELU (erf), as torch.nn.GELU() by default
    return 0.5 * x * (1.0 + mx.erf(x / math.sqrt(2.0)))


def glu(x):
    a, b = mx.split(x, 2, axis=-1)
    return a * mx.sigmoid(b)


def contiguous_groups(sizes):
    """[(first_band, count, size)] for runs of neighbouring bands that have the same size."""
    groups = []
    for index, size in enumerate(sizes):
        if groups and groups[-1][2] == size:
            first, count, _ = groups[-1]
            groups[-1] = (first, count + 1, size)
        else:
            groups.append((index, 1, size))
    return groups


def feed_forward(x, p):
    x = rms_norm(x, p["norm"])
    return linear(gelu(linear(x, p["fc1"])), p["fc2"])


def band_split(x, groups):
    # x: [b, t, features] -> [b, t, bands, dim]
    batch, frames, _ = x.shape
    outputs = []
    offset = 0
    for g in groups:
        count, size = g["count"], g["size"]
        part = x[..., offset : offset + count * size].reshape(batch * frames, count, size).transpose(1, 0, 2)
        offset += count * size
        # RMSNorm per band (a different gamma for every band of the group)
        part = part * mx.rsqrt(mx.mean(part * part, axis=-1, keepdims=True) + 1e-24 / size) * g["gamma"][:, None]
        outputs.append(part @ g["w"] + g["b"][:, None])  # [count, n, dim]
    out = mx.concatenate(outputs, axis=0)  # [bands, n, dim]
    return out.transpose(1, 0, 2).reshape(batch, frames, out.shape[0], -1)


def rope(x, dim_head, freqs):
    # freqs: None (standard 10000 base) or the periods 1 / inv_freq stored in the checkpoint
    if freqs is None:
        return mx.fast.rope(x, dim_head, traditional=True, base=10000.0, scale=1.0, offset=0)
    return mx.fast.rope(x, dim_head, traditional=True, base=None, scale=1.0, offset=0, freqs=freqs)


def attention(x, p, heads, dim_head):
    batch, length, _ = x.shape
    x = rms_norm(x, p["norm"])
    qkv = linear(x, p["to_qkv"]).reshape(batch, length, 3, heads, dim_head).transpose(2, 0, 3, 1, 4)
    q, k, v = rope(qkv[0], dim_head, p["freqs"]), rope(qkv[1], dim_head, p["freqs"]), qkv[2]
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=dim_head**-0.5)
    gates = mx.sigmoid(linear(x, p["to_gates"])).transpose(0, 2, 1)[..., None]
    out = (out * gates).transpose(0, 2, 1, 3).reshape(batch, length, -1)
    return linear(out, p["to_out"])


def transformer(x, p, heads, dim_head):
    for layer in p["layers"]:
        x = attention(x, layer["attn"], heads, dim_head) + x
        x = feed_forward(x, layer["ff"]) + x
    return x if p["norm"] is None else rms_norm(x, p["norm"])


def mask_estimator(x, p):
    # Linear, Tanh, ..., Linear, GLU per band: hidden layers batched over all bands, last layer grouped
    batch, frames, bands, dim = x.shape
    h = x.reshape(batch * frames, bands, dim).transpose(1, 0, 2)  # [bands, n, dim]
    for w, b in p["hidden"]:
        h = mx.tanh(h @ w + b[:, None])
    outputs = []
    for g in p["groups"]:
        out = glu(h[g["first"] : g["first"] + g["count"]] @ g["w"] + g["b"][:, None])
        outputs.append(out.transpose(1, 0, 2).reshape(batch * frames, -1))
    return mx.concatenate(outputs, axis=-1).reshape(batch, frames, -1)


# ---------------------------------------------------------------------------
# STFT in numpy (same as torch.stft / torch.istft with center=True, Hann window)
# ---------------------------------------------------------------------------


def hann(n):
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)  # periodic, as torch


def stft(audio, n_fft, hop, window):
    # audio: [..., samples] -> complex [..., freqs, frames]
    pad = n_fft // 2
    padded = np.pad(audio, [(0, 0)] * (audio.ndim - 1) + [(pad, pad)], mode="reflect")
    frames = 1 + (padded.shape[-1] - n_fft) // hop
    index = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    spec = np.fft.rfft(padded[..., index] * window, axis=-1)  # [..., frames, freqs]
    return np.swapaxes(spec, -1, -2).astype(np.complex64)


def istft(spec, n_fft, hop, window, length):
    # spec: complex [..., freqs, frames] -> [..., length]
    frames_audio = np.fft.irfft(np.swapaxes(spec, -1, -2), n=n_fft, axis=-1).astype(np.float32) * window
    leading, frames = frames_audio.shape[:-2], frames_audio.shape[-2]
    total = (frames - 1) * hop + n_fft
    out = np.zeros(leading + (total,), dtype=np.float32)
    norm = np.zeros(total, dtype=np.float32)
    for index in range(frames):
        out[..., index * hop : index * hop + n_fft] += frames_audio[..., index, :]
        norm[index * hop : index * hop + n_fft] += window**2
    start = n_fft // 2
    return out[..., start : start + length] / np.maximum(norm[start : start + length], 1e-11)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class RoformerMLX:
    """BS-RoFormer (freqs_per_bands) or Mel-Band RoFormer (num_bands), built from the yml's model section."""

    def __init__(self, model_config: dict, model_type: str | None = None, compile: bool = True, half: bool = False):

        c = dict(model_config)
        self.model_type = model_type or ("mel_band_roformer" if "num_bands" in c else "bs_roformer")
        if c.get("linear_transformer_depth", 0):
            raise NotImplementedError("linear_transformer_depth > 0 is not supported")
        if c.get("use_pope", False):
            raise NotImplementedError("use_pope is not supported")
        self.mel = self.model_type == "mel_band_roformer"
        self.dim, self.depth = c["dim"], c["depth"]
        self.heads, self.dim_head = c.get("heads", 8), c.get("dim_head", 64)
        self.stereo = c.get("stereo", False)
        self.audio_channels = 2 if self.stereo else 1
        self.num_stems = c.get("num_stems", 1)
        self.time_depth = c.get("time_transformer_depth", 2)
        self.freq_depth = c.get("freq_transformer_depth", 2)
        self.skip_connection = c.get("skip_connection", False)
        self.zero_dc = c.get("zero_dc", True)
        self.n_fft = c.get("stft_n_fft", 2048)
        self.hop = c.get("stft_hop_length", 512)
        if c.get("stft_win_length", 2048) != self.n_fft:
            raise NotImplementedError("stft_win_length different from stft_n_fft is not supported")
        self.normalized = c.get("stft_normalized", False)
        self.window = hann(self.n_fft)
        freqs = self.n_fft // 2 + 1
        channels = self.audio_channels

        if self.mel:
            self.mask_hidden = c.get("mask_estimator_depth", 1)  # hidden layers
            layout = mel_band_layout(c.get("sample_rate", 44100), self.n_fft,
                                                       c.get("num_bands", 60)).numpy()
            band_bins = np.concatenate([np.nonzero(row)[0] for row in layout])  # bins in band order
            if self.stereo:
                band_bins = (band_bins[:, None] * 2 + np.arange(2)).reshape(-1)
            self.indices = band_bins
            self.indices_mx = mx.array(band_bins.astype(np.int32))
            counts = np.maximum(layout.sum(axis=0), 1).repeat(channels).astype(np.float32)  # per (f s)
            self.inverse_counts = mx.array(1.0 / counts)
            self.dims_per_band = [int(n) * 2 * channels for n in layout.sum(axis=1)]
        else:
            self.mask_hidden = c.get("mask_estimator_depth", 2) - 1  # MSST counts linear layers here
            freqs_per_bands = tuple(c.get("freqs_per_bands", DEFAULT_FREQS_PER_BANDS))
            if sum(freqs_per_bands) != freqs:
                raise ValueError(f"freqs_per_bands sums to {sum(freqs_per_bands)}, expected {freqs}")
            self.dims_per_band = [band * channels * 2 for band in freqs_per_bands]
        self.use_compile = compile
        self.half = half
        self.compute_dtype = mx.float16 if half else mx.float32
        self._compiled = {}
        self.params = None
        self.kept_stems = list(range(self.num_stems))

    # ---- weights ----

    def load_state_dict(self, state_dict, strict=True):
        """MSST checkpoint state dict (from load_checkpoint_state), torch or numpy values."""
        s = {k: (v.detach().cpu().float().numpy() if hasattr(v, "detach") else np.asarray(v, np.float32))
             for k, v in state_dict.items()}
        used = set()

        def get(key):
            used.add(key)
            return s[key]

        def arr(key):
            return mx.array(get(key))

        def lin(prefix, bias=True):
            return {"w": mx.array(get(f"{prefix}.weight").T.copy()), "b": arr(f"{prefix}.bias") if bias else None}

        def transformer_params(prefix, depth, final_norm):
            layers = []
            for j in range(depth):
                a, f = f"{prefix}.layers.{j}.0", f"{prefix}.layers.{j}.1"
                rotary = f"{a}.rotary_embed.freqs"
                freqs = None
                if rotary in s:
                    # the checkpoint stores inv_freq (per pair); MLX wants the periods
                    freqs = mx.array((1.0 / get(rotary).reshape(-1)[: self.dim_head // 2]).astype(np.float32))
                layers.append({
                    "attn": {"norm": arr(f"{a}.norm.gamma"), "to_qkv": lin(f"{a}.to_qkv", False),
                             "to_gates": lin(f"{a}.to_gates"), "to_out": lin(f"{a}.to_out.0", False),
                             "freqs": freqs},
                    "ff": {"norm": arr(f"{f}.net.0.gamma"), "fc1": lin(f"{f}.net.1"), "fc2": lin(f"{f}.net.4")},
                })
            return {"layers": layers, "norm": arr(f"{prefix}.norm.gamma") if final_norm else None}

        p = {"band_split": [{
            "count": count, "size": size,
            "gamma": mx.array(np.stack([get(f"band_split.to_features.{i}.0.gamma") for i in range(first, first + count)])),
            "w": mx.array(np.stack([get(f"band_split.to_features.{i}.1.weight").T for i in range(first, first + count)])),
            "b": mx.array(np.stack([get(f"band_split.to_features.{i}.1.bias") for i in range(first, first + count)])),
        } for first, count, size in contiguous_groups(self.dims_per_band)]}
        p["layers"] = [(transformer_params(f"layers.{i}.0", self.time_depth, self.mel),
                        transformer_params(f"layers.{i}.1", self.freq_depth, self.mel)) for i in range(self.depth)]
        p["final_norm"] = None if self.mel else arr("final_norm.gamma")
        bands = len(self.dims_per_band)
        estimators = []
        for stem in range(self.num_stems):
            prefix = f"mask_estimators.{stem}.to_freqs"
            hidden = [(mx.array(np.stack([get(f"{prefix}.{i}.0.{2 * k}.weight").T for i in range(bands)])),
                       mx.array(np.stack([get(f"{prefix}.{i}.0.{2 * k}.bias") for i in range(bands)])))
                      for k in range(self.mask_hidden)]
            last = 2 * self.mask_hidden
            out_sizes = [s[f"{prefix}.{i}.0.{last}.weight"].shape[0] for i in range(bands)]
            groups = [{
                "first": first, "count": count,
                "w": mx.array(np.stack([get(f"{prefix}.{i}.0.{last}.weight").T for i in range(first, first + count)])),
                "b": mx.array(np.stack([get(f"{prefix}.{i}.0.{last}.bias") for i in range(first, first + count)])),
            } for first, count, _ in contiguous_groups(out_sizes)]
            estimators.append({"hidden": hidden, "groups": groups})
        p["mask_estimators"] = estimators

        unused = sorted(set(s) - used)
        if strict and unused:
            raise ValueError(f"Checkpoint has weights the MLX model does not use ({len(unused)}): {unused[:10]}")
        if self.half:
            p = self.to_half(p)
        mx.eval(p)
        self.params = p
        return self

    @staticmethod
    def to_half(params):
        # float16 everywhere except the band split (its input are raw STFT values) and the rotary periods
        from mlx.utils import tree_map_with_path

        def convert(path, value):
            if (isinstance(value, mx.array) and value.dtype == mx.float32
                    and not path.startswith("band_split") and not path.endswith("freqs")):
                return value.astype(mx.float16)
            return value

        return tree_map_with_path(convert, params)

    def keep_stems(self, indices):
        """Compute only these stems (like run_bs_roformer.py --stems)."""
        self.params["mask_estimators"] = [self.params["mask_estimators"][i] for i in indices]
        self.num_stems = len(indices)
        self._compiled.clear()

    # ---- forward ----

    def network(self, features):
        """features [b, t, band features] -> masks [b, stems, t, band features] (MLX)."""
        x = band_split(features, self.params["band_split"]).astype(self.compute_dtype)
        batch, frames, bands, _ = x.shape
        stored = []
        for time_p, freq_p in self.params["layers"]:
            if self.skip_connection:
                for previous in stored:
                    x = x + previous
            y = x.transpose(0, 2, 1, 3).reshape(batch * bands, frames, -1)
            y = transformer(y, time_p, self.heads, self.dim_head)
            y = y.reshape(batch, bands, frames, -1).transpose(0, 2, 1, 3)
            x = transformer(y.reshape(batch * frames, bands, -1), freq_p, self.heads, self.dim_head)
            x = x.reshape(batch, frames, bands, -1)
            if self.skip_connection:
                stored.append(x)
        if self.params["final_norm"] is not None:
            x = rms_norm(x, self.params["final_norm"])
        masks = mx.stack([mask_estimator(x, p) for p in self.params["mask_estimators"]], axis=1).astype(mx.float32)
        if self.mel:
            # average the masks where bands overlap: [b, n, t, band bins * 2] -> [b, n, t, (f s), 2]
            batch_, stems, frames_, _ = masks.shape
            masks = masks.reshape(batch_, stems, frames_, -1, 2)
            total = self.n_fft // 2 + 1
            summed = mx.zeros((batch_, stems, frames_, total * self.audio_channels, 2), dtype=masks.dtype)
            summed = summed.at[:, :, :, self.indices_mx].add(masks)
            masks = (summed * self.inverse_counts[:, None]).reshape(batch_, stems, frames_, -1)
        return masks

    def prepare(self, audio):
        """CPU, before the network: numpy [b, channels, samples] -> (network input, STFT for finish())."""
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        batch, channels, _ = audio.shape
        if channels != self.audio_channels:
            raise ValueError(f"model expects {self.audio_channels} channel(s), got {channels}")
        spec = stft(audio, self.n_fft, self.hop, self.window)  # [b, s, f, t]
        if self.normalized:
            spec = spec * np.float32(self.n_fft**-0.5)
        _, _, freqs, frames = spec.shape
        ri = np.stack([spec.real, spec.imag], axis=-1).transpose(0, 3, 2, 1, 4)  # [b, t, f, s, 2]
        ri = ri.reshape(batch, frames, freqs * channels, 2)
        if self.mel:
            ri = ri[:, :, self.indices]  # band bins, overlapping
        return mx.array(np.ascontiguousarray(ri.reshape(batch, frames, -1))), spec

    def run_network(self, features):
        """GPU: network input -> masks. MLX is lazy: the work starts when the masks are evaluated."""
        network = self.network
        if self.use_compile:
            if "network" not in self._compiled:
                self._compiled["network"] = mx.compile(self.network)
            network = self._compiled["network"]
        return network(features)

    def finish(self, masks, spec, samples):
        """CPU, after the network: applies the masks to the STFT -> stems numpy [b, stems, channels, samples]."""
        batch, channels, freqs, frames = spec.shape
        masks = np.array(masks)  # [b, n, t, (f s) * 2]; waits for the GPU
        masks = masks.reshape(batch, self.num_stems, frames, freqs, channels, 2)
        masks = masks[..., 0] + 1j * masks[..., 1]  # [b, n, t, f, s]
        stem_spec = spec.transpose(0, 3, 2, 1)[:, None] * masks  # [b, n, t, f, s]
        stem_spec = stem_spec.transpose(0, 1, 4, 3, 2).astype(np.complex64)  # [b, n, s, f, t]
        if self.zero_dc:
            stem_spec[..., 0, :] = 0
        if self.normalized:
            stem_spec = stem_spec * np.float32(self.n_fft**0.5)
        return istft(stem_spec, self.n_fft, self.hop, self.window, samples)

    def forward(self, audio):
        """audio: numpy [b, channels, samples] -> stems numpy [b, stems, channels, samples]."""
        features, spec = self.prepare(audio)
        return self.finish(self.run_network(features), spec, audio.shape[-1])

    def separate(self, audio, mode=None):
        """Same as BSRoformer.separate: [b, channels, samples] -> [b, stems, channels, samples] (numpy)."""
        batch, channels, samples = audio.shape
        if not self.stereo and channels > 1:
            stems = self.forward(audio.reshape(batch * channels, 1, samples))
            return stems.reshape(batch, channels, self.num_stems, samples).transpose(0, 2, 1, 3)
        return self.forward(audio)


def build_from_config(model_config: dict, checkpoint_path: str, model_type: str | None = None,
                      compile: bool = True, half: bool = False, trust: bool = False) -> RoformerMLX:
    """Builds the MLX model from the yml's model section and loads the checkpoint."""

    model = RoformerMLX(model_config, model_type, compile=compile, half=half)
    print(f"Model: {model.model_type} (MLX{', compiled' if compile else ''}{', 16-bit' if half else ''})")
    model.load_state_dict(load_checkpoint_state(checkpoint_path, trust))
    return model


# ---------------------------------------------------------------------------
# Chunked separation (overlapping chunks, same edge handling as MSST)
# ---------------------------------------------------------------------------


def format_duration(seconds: float) -> str:
    # 75.3 -> "1:15", 3725 -> "1:02:05"
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def speed_report(elapsed: float, audio_seconds: float) -> str:
    """e.g. 'Processed 3:12 of audio in 0:41 (4.7x realtime, RTF 0.21)'"""
    speed = audio_seconds / elapsed if elapsed > 0 else float("inf")
    rtf = elapsed / audio_seconds if audio_seconds > 0 else float("inf")
    speed_text = f"{speed:.2f}" if speed < 1 else f"{speed:.1f}"
    return (f"Processed {format_duration(audio_seconds)} of audio in {format_duration(elapsed)} "
            f"({speed_text}x realtime, RTF {rtf:.2f})")


@torch.no_grad()
def separate(model, audio: torch.Tensor, chunk_size: int, num_overlap: int, mode: str, device,
             label: str = "", batch_size: int = 1, offset: int = 0) -> torch.Tensor:
    """
    Chunked separation with the same edge handling as MSST's demix (and so Pymss):
    mirrored (reflect) padding at the track edges, no fade-in on the first chunk and no fade-out
    on the last one, and a short last chunk completed with mirrored audio (or silence if less
    than half of it is real). Chunks lying entirely in the padding after the track are skipped:
    they would only change the part that is cropped away.

    audio: [channels, samples] -> [stems, channels, samples]
    batch_size: how many chunks go through the model at once (same result)
    offset: move the chunk grid later by this many samples (0 = same as MSST); the audio itself
            is not changed, only where the chunks start and end
    """
    channels, length = audio.shape
    step = chunk_size // num_overlap
    # without overlap there is nothing to blend with, and a fade down to 0 would silence the seam samples
    fade = chunk_size // 10 if num_overlap > 1 else 0
    border = chunk_size - step

    # window with fade in/out for blending chunks
    window = torch.ones(chunk_size)
    if fade:
        window[:fade] = torch.linspace(0, 1, fade)
        window[-fade:] = torch.linspace(1, 0, fade)

    # mirrored padding at the edges (only for tracks long enough, as in MSST);
    # an offset adds that much more padding at the start, which moves every chunk boundary
    offset = offset % step  # the grid repeats every step
    edge_padding = border if (length > 2 * border and border > 0) else 0
    left = edge_padding + offset
    padded = audio
    if left or edge_padding:
        mode_pad = "reflect" if edge_padding and left < length else "constant"
        padded = torch.nn.functional.pad(audio[None], (left, edge_padding), mode=mode_pad)[0]
    total = padded.shape[-1]

    # MSST processes chunks at 0, step, 2*step, ... while start < total; we skip the ones that
    # start after the real audio has ended (they only touch the cropped padding)
    all_starts = list(range(0, total, step))
    starts = [start for start in all_starts if start < left + length]

    result = torch.zeros(model.num_stems, channels, total)
    weights = torch.zeros(total)
    started = time.time()
    batch_size = max(1, batch_size)
    for first in range(0, len(starts), batch_size):
        batch_starts = starts[first : first + batch_size]
        chunks, lengths = [], []
        for start in batch_starts:
            part = padded[:, start : start + chunk_size]
            part_length = part.shape[-1]
            if part_length < chunk_size:
                # short last chunk: complete it with mirrored audio if more than half is real
                pad_mode = "reflect" if part_length > chunk_size // 2 else "constant"
                part = torch.nn.functional.pad(part[None], (0, chunk_size - part_length), mode=pad_mode)[0]
            chunks.append(part)
            lengths.append(part_length)
        batch_stems = model.separate(torch.stack(chunks).to(device), mode=mode).cpu()  # [batch, stems, ch, n]
        for start, part_length, stems in zip(batch_starts, lengths, batch_stems):
            chunk_window = window
            is_first = start == 0
            is_last = start + step >= total  # MSST's definition of the last chunk
            if fade and (is_first or is_last):
                chunk_window = window.clone()
                if is_first:
                    chunk_window[:fade] = 1
                if is_last:
                    chunk_window[-fade:] = 1
            result[..., start : start + part_length] += stems[..., :part_length] * chunk_window[:part_length]
            weights[start : start + part_length] += chunk_window[:part_length]
        # progress with elapsed time and estimate for the rest
        count = first + len(batch_starts)
        elapsed = time.time() - started
        remaining = elapsed / count * (len(starts) - count)
        print(f"\r{label}Chunk {count}/{len(starts)}  {format_duration(elapsed)} elapsed, "
              f"~{format_duration(remaining)} left   ", end="", flush=True)
    print()

    result = torch.nan_to_num(result / weights)
    return result[..., left : left + length]


def separate_with_shifts(model, audio: torch.Tensor, chunk_size: int, num_overlap: int, mode: str, device,
                         shifts: int, max_shift: int, batch_size: int = 1, offset: int = 0) -> torch.Tensor:
    """
    Shift trick from Demucs / UVR: run the whole separation several times, each time with the
    audio starting at a different offset (0 .. max_shift samples), so chunk boundaries and the
    model's frame grid land in different places. The results are shifted back and averaged.
    offset moves the chunk grid of every pass, as in separate().
    """
    if shifts <= 1:
        return separate(model, audio, chunk_size, num_overlap, mode, device, batch_size=batch_size, offset=offset)

    length = audio.shape[-1]
    padded = torch.nn.functional.pad(audio, (max_shift, max_shift))
    # evenly spread offsets (deterministic, so runs are repeatable)
    shift_samples = [round(index * max_shift / shifts) for index in range(shifts)]
    total = None
    for index, shift in enumerate(shift_samples, 1):
        shifted = padded[:, shift:]
        stems = separate(model, shifted, chunk_size, num_overlap, mode, device,
                         label=f"Shift {index}/{shifts} ", batch_size=batch_size, offset=offset)
        # sample j of the input sits at max_shift - shift + j in the shifted signal
        start = max_shift - shift
        aligned = stems[..., start : start + length]
        total = aligned if total is None else total + aligned
    return total / shifts


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def output_names(config: dict, num_stems: int) -> tuple[list, str | None]:
    # names of the model's stems, plus the name of the remainder (or None)
    training = config.get("training", {})
    instruments = list(training.get("instruments", []))
    target = training.get("target_instrument")
    if num_stems == 1:
        stem = target or (instruments[0] if instruments else "stem")
        others = [name for name in instruments if name != stem]
        return [stem], (others[0] if others else "remainder")
    if len(instruments) == num_stems:
        return instruments, None
    return [f"stem_{index}" for index in range(num_stems)], None


class MLXSeparator:
    """Gives the MLX model the interface the chunking code expects (torch tensors in and out)."""

    def __init__(self, model):
        self.model = model

    @property
    def num_stems(self):
        return self.model.num_stems

    def separate(self, audio, mode=None):
        return torch.from_numpy(self.model.separate(audio.detach().cpu().numpy(), mode))


def keep_only_stems(model, stem_names, wanted, parser):
    # each stem has its own mask estimator after the shared transformer, so dropping the others
    # gives exactly the same result for the kept stems, just faster
    lookup = {name.lower(): index for index, name in enumerate(stem_names)}
    missing = [name for name in wanted if name.lower() not in lookup]
    if missing:
        parser.error(f"unknown stem(s) {', '.join(missing)}; this model has: {', '.join(stem_names)}")
    indices = [lookup[name.lower()] for name in wanted]
    model.model.keep_stems(indices)
    return [stem_names[index] for index in indices], "rest"


def plan_folder(input_path: Path, output_root: Path | None, names: list, recursive: bool = True):
    """
    Finds the audio files of a folder and decides where their outputs go.
    Returns ([(audio file, output folder, output name without _<stem>.wav)], [skipped earlier outputs]).
    """
    found = sorted(
        path for path in input_path.glob("**/*" if recursive else "*")
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS and not path.name.startswith(".")
    )

    def with_extension(path: Path) -> str:
        return f"{path.stem}_{path.suffix[1:].lower()}"

    # names are compared in lower case: macOS file systems usually ignore case
    same_stem = {}
    for path in found:
        same_stem.setdefault((path.parent, path.stem.lower()), []).append(path)
    bases = set(same_stem) | {(path.parent, with_extension(path).lower()) for path in found}

    # an output folder inside the input folder holds outputs only
    root = output_root.resolve() if output_root is not None else None
    separate_root = root if root is not None and input_path.resolve() in root.parents else None

    def is_own_output(path: Path) -> bool:
        # outputs saved next to the inputs must not be processed again on the next run. The name alone
        # is not enough ("backing_vocals.wav" can be an input): the file it was made from must be there too
        if separate_root is not None and separate_root in path.resolve().parents:
            return True
        stem = path.stem.lower()
        return path.suffix.lower() == ".wav" and any(
            stem.endswith(f"_{name.lower()}") and (path.parent, stem[: -len(name) - 1]) in bases for name in names
        )

    skipped = [path for path in found if is_own_output(path)]
    jobs = []
    for path in found:
        if path in skipped:
            continue
        # song.wav and song.flac would write the same files, so they keep their extension in the name
        base = with_extension(path) if len(same_stem[path.parent, path.stem.lower()]) > 1 else path.stem
        output_dir = path.parent if output_root is None else output_root / path.parent.relative_to(input_path)
        jobs.append((path, output_dir, base))
    return jobs, skipped


def save_audio(path: Path, audio: torch.Tensor, sample_rate: int, subtype: str):
    """Saves [channels, samples] as WAV; warns if the PCM formats cut off peaks above full scale."""
    peak = audio.abs().max().item() if audio.numel() else 0.0
    sf.write(path, audio.numpy().T, sample_rate, subtype=subtype)
    print(f"Saved {path}")
    if subtype != "FLOAT" and peak > 1.0:
        print(f"WARNING: {path.name} is clipped, its peak is {20 * math.log10(peak):+.1f} dB over full scale "
              "(use --format float to keep it intact)")


def main():
    parser = argparse.ArgumentParser(description="BS-RoFormer / Mel-Band RoFormer separation in MLX (Apple Silicon)")
    parser.add_argument("config", help="model yml (MSST format)")
    parser.add_argument("checkpoint", help="model checkpoint (.ckpt)")
    parser.add_argument("audio", help="an audio file, or a folder of audio files")
    parser.add_argument("output_dir", nargs="?", default=None,
                        help="where to save the outputs (default: next to each input file)")
    parser.add_argument("--half", action="store_true",
                        help="16-bit network (about 1.4x faster, about -70 dB from 32-bit; check new models first)")
    parser.add_argument("--no-compile", action="store_true",
                        help="don't use mx.compile (slower; only for debugging or a single very short file)")
    parser.add_argument("--stems", nargs="+", default=None,
                        help="compute only these stems (e.g. --stems drums); everything else is saved as one file, "
                             "input minus these stems (faster)")
    parser.add_argument("--names", nargs="+", default=None, help="rename the outputs, in order (stems, then remainder)")
    parser.add_argument("--no-remainder", action="store_true", help="don't save input minus stem for single-stem models")
    parser.add_argument("--chunk-seconds", type=float, default=None, help="chunk length (default from yml audio.chunk_size)")
    parser.add_argument("--overlap", type=int, default=None, help="chunk overlap (default from yml inference.num_overlap)")
    parser.add_argument("--shifts", type=int, default=1, help="shifted passes to average, like Demucs/UVR")
    parser.add_argument("--offset", default=None,
                        help="move the chunk grid: seconds (e.g. 2) or a fraction of a chunk (e.g. 0.25c). "
                             "Output names get an _offset suffix")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="chunks processed at once (same result, more memory; default 1, the yml's value is ignored)")
    parser.add_argument("--format", choices=["float", "24", "16"], default="float")
    parser.add_argument("--resample-back", action="store_true",
                        help="convert outputs back to the input's sample rate (default: keep the model's rate)")
    parser.add_argument("--model-type", choices=["bs_roformer", "mel_band_roformer"], default=None,
                        help="architecture (default: detected from the yml)")
    parser.add_argument("--trust-checkpoint", action="store_true",
                        help="load checkpoints that store Python objects besides the weights; this can run code "
                             "from the file, so only use it for files you trust")
    parser.add_argument("--no-recursive", action="store_true", help="folder input: don't look into subfolders")
    parser.add_argument("--overwrite", action="store_true", help="folder input: redo files that already have outputs")
    args = parser.parse_args()

    config = load_yaml(args.config)
    sample_rate = config.get("audio", {}).get("sample_rate", 44100)
    chunk_size = int(args.chunk_seconds * sample_rate) if args.chunk_seconds else config["audio"]["chunk_size"]
    num_overlap = args.overlap or config.get("inference", {}).get("num_overlap", 2)
    batch_size = max(1, args.batch_size)
    max_shift = int(0.5 * sample_rate)

    # the chunks stay on the CPU side in PyTorch; MLX moves them to the GPU itself
    device = torch.device("cpu")
    print(f"Device: MLX ({mx.default_device()})" + (", not compiled" if args.no_compile else ", compiled"))
    model = MLXSeparator(build_from_config(config["model"], args.checkpoint, args.model_type,
                                           compile=not args.no_compile, half=args.half,
                                           trust=args.trust_checkpoint))
    stem_names, remainder_name = output_names(config, model.num_stems)
    if args.stems:
        stem_names, remainder_name = keep_only_stems(model, stem_names, args.stems, parser)
    if args.no_remainder:
        remainder_name = None
    names = stem_names + ([remainder_name] if remainder_name else [])
    if args.names:
        if len(args.names) != len(names):
            parser.error(f"--names needs {len(names)} names (outputs: {', '.join(names)})")
        names = list(args.names)
    offset = 0
    if args.offset:
        try:
            if args.offset.endswith("c"):
                offset = round(float(args.offset[:-1]) * chunk_size)
            else:
                offset = round(float(args.offset) * sample_rate)
        except ValueError:
            parser.error("--offset must be seconds (e.g. 2) or a fraction of a chunk (e.g. 0.25c)")
        step = chunk_size // num_overlap
        if offset % step == 0:
            parser.error(f"--offset {args.offset} is a whole number of chunk steps ({step / sample_rate:.2f} s), "
                         "so the chunks would land in the same places as without it")
        suffix = f"offset{offset / sample_rate:.2f}s"
        names = [f"{name}_{suffix}" for name in names]
    print(f"Chunk: {chunk_size / sample_rate:.1f} s, overlap: {num_overlap}, batch: {batch_size}, "
          f"precision: {'16-bit' if args.half else '32-bit'}, "
          + (f"offset: {offset / sample_rate:.2f} s, " if offset else "")
          + f"outputs: {', '.join(names)}")

    subtype = {"float": "FLOAT", "24": "PCM_24", "16": "PCM_16"}[args.format]

    totals = {"elapsed": 0.0, "audio": 0.0, "files": 0}

    def process_file(audio_path: Path, output_dir: Path, base: str):
        started = time.time()
        original, original_rate = read_stereo(str(audio_path))
        audio = original
        if original_rate != sample_rate:
            print(f"Resampling {original_rate} Hz -> {sample_rate} Hz")
            audio = resample(original, original_rate, sample_rate)

        stems = separate_with_shifts(model, audio, chunk_size, num_overlap, None, device, args.shifts, max_shift,
                                     batch_size, offset)

        output_rate, reference = sample_rate, audio
        if original_rate != sample_rate and args.resample_back:
            stems = resample(stems, sample_rate, original_rate)[..., : original.shape[-1]]
            output_rate, reference = original_rate, original

        outputs = list(stems)
        if remainder_name:
            outputs.append(reference - stems.sum(dim=0))
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, stem_audio in zip(names, outputs):
            save_audio(output_dir / f"{base}_{name}.wav", stem_audio, output_rate, subtype)
        elapsed = time.time() - started
        audio_seconds = original.shape[-1] / original_rate
        totals["elapsed"] += elapsed
        totals["audio"] += audio_seconds
        totals["files"] += 1
        print(speed_report(elapsed, audio_seconds))

    input_path = Path(args.audio)
    output_root = Path(args.output_dir) if args.output_dir else None
    if not input_path.is_dir():
        process_file(input_path, output_root or input_path.parent, input_path.stem)
        return

    jobs, skipped = plan_folder(input_path, output_root, names, recursive=not args.no_recursive)
    if skipped:
        print(f"\nSkipping {len(skipped)} file(s) that look like outputs of an earlier run:")
        for path in skipped[:10]:
            print(f"  {path.relative_to(input_path)}")
        if len(skipped) > 10:
            print(f"  ... and {len(skipped) - 10} more")
    if not jobs:
        raise SystemExit(f"No audio files found in {input_path}")

    failed = []
    for number, (audio_path, output_dir, base) in enumerate(jobs, 1):
        print(f"\n[{number}/{len(jobs)}] {audio_path.relative_to(input_path)}")
        if not args.overwrite and all((output_dir / f"{base}_{name}.wav").exists() for name in names):
            print("Already done, skipping (use --overwrite to redo)")
            continue
        try:
            process_file(audio_path, output_dir, base)
        except Exception as error:  # one bad file should not stop the batch
            print(f"FAILED: {error}")
            failed.append((audio_path, error))
    print(f"\nDone, {len(failed)} failed")
    if totals["files"] > 1:
        print("Total: " + speed_report(totals["elapsed"], totals["audio"]))
    for audio_path, error in failed:
        print(f"  {audio_path}: {error}")


if __name__ == "__main__":
    main()
