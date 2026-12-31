"""
ane_probe.py - is the Neural Engine faster than MLX for RoFormer models on this Mac?

Takes the first time transformer and the first band transformer of a real BS-RoFormer or Mel-Band
RoFormer checkpoint, converts each one to Core ML (16-bit) and times it:
  - Core ML on the Neural Engine (CPU_AND_NE),
  - Core ML on the GPU (CPU_AND_GPU),
  - MLX 16-bit (what run_bs_roformer_mlx.py --half uses).
Each Core ML layer is timed on a slice of the chunk (a few bands / frames per call, so the attention fits
on the Neural Engine) and scaled up to a whole chunk; MLX runs the whole chunk at once.
It also prints how far each result is from the same layer in 32-bit PyTorch.

On an M1 MacBook Pro (BS-RoFormer SW 6 stems) the Neural Engine was slower than MLX 16-bit:
0.457 s vs 0.194 s per chunk for the time transformer, 0.112 s vs 0.113 s for the band transformer.
M2 and newer chips (M2–M5) have faster Neural Engines, so the result may be different there.

Usage (in the same folder as run_bs_roformer_mlx.py):
    pip install coremltools
    python ane_probe.py model.yaml model.ckpt [--repeats 5]

The first Neural Engine load compiles the layer (from seconds up to a few minutes).
Only temporary .mlpackage files are written, in a temp folder.

Requires: Apple Silicon Mac, macOS 15, mlx, torch, numpy, pyyaml, coremltools
"""

import sys

# coremltools loads TensorFlow if it is installed; a TensorFlow with the Metal plugin can crash while
# loading ("platform is already registered"). TensorFlow is not needed here, so it is blocked.
for _blocked in ("tensorflow", "tensorflow_metal", "tf_keras", "keras"):
    sys.modules[_blocked] = None

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from run_bs_roformer_mlx import (DEFAULT_FREQS_PER_BANDS, build_from_config, load_checkpoint_state, load_yaml,
                                 transformer as mlx_transformer)

# ---------------------------------------------------------------------------
# One RoFormer transformer in PyTorch (32-bit reference, same weights as the checkpoint)
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.normalize(x.float(), dim=-1).to(x.dtype) * self.scale * self.gamma


def rotary_tables(seq_len: int, dim: int, inv_freq=None, theta: float = 10000.0):
    # cos/sin tables for rotary embedding (interleaved pairs, as in rotary_embedding_torch)
    if inv_freq is None:
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    positions = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq.float()).repeat_interleave(2, dim=-1)
    return freqs.cos(), freqs.sin()


def apply_rotary(x, cos, sin):
    pairs = x.unflatten(-1, (-1, 2))
    rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
    return x * cos + rotated * sin


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int):
        super().__init__()
        self.heads, self.dim_head = heads, dim_head
        self.rotary_freqs = None  # inv_freq stored in the checkpoint, if any
        inner = heads * dim_head
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(inner, dim, bias=False), nn.Dropout(0.0))

    def forward(self, x):
        batch, length, _ = x.shape
        x = self.norm(x)
        q, k, v = self.to_qkv(x).view(batch, length, 3, self.heads, self.dim_head).permute(2, 0, 3, 1, 4)
        cos, sin = rotary_tables(length, self.dim_head, self.rotary_freqs)
        out = F.scaled_dot_product_attention(apply_rotary(q, cos, sin), apply_rotary(k, cos, sin), v)
        gates = self.to_gates(x).sigmoid().permute(0, 2, 1).unsqueeze(-1)
        return self.to_out((out * gates).transpose(1, 2).reshape(batch, length, -1))


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        self.net = nn.Sequential(RMSNorm(dim), nn.Linear(dim, dim * mult), nn.GELU(), nn.Dropout(0.0),
                                 nn.Linear(dim * mult, dim), nn.Dropout(0.0))

    def forward(self, x):
        return self.net(x)


class Transformer(nn.Module):
    """time_transformer_depth / freq_transformer_depth layers; Mel-Band RoFormer adds a final RMSNorm."""

    def __init__(self, dim: int, depth: int, heads: int, dim_head: int, final_norm: bool):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleList([Attention(dim, heads, dim_head), FeedForward(dim)])
                                     for _ in range(depth)])
        self.norm = RMSNorm(dim) if final_norm else None

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x if self.norm is None else self.norm(x)


def load_transformer(state, prefix, dim, depth, heads, dim_head, final_norm):
    model = Transformer(dim, depth, heads, dim_head, final_norm)
    subset = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    for key in [key for key in subset if key.endswith(".rotary_embed.freqs")]:
        attention = model.get_submodule(key[: -len(".rotary_embed.freqs")])
        attention.rotary_freqs = subset.pop(key).float().flatten()[: dim_head // 2]
    model.load_state_dict({key: value.float() for key, value in subset.items()})
    return model.eval()


# ---------------------------------------------------------------------------
# The same transformer written with simple operations Core ML converts well
# ---------------------------------------------------------------------------


class PlainTransformer(nn.Module):
    """
    Same math as Transformer: RMSNorm by hand, rotary embedding as fixed cos/sin tables and a fixed
    rotation matrix, attention as matmul + softmax + matmul, fixed shapes.
    """

    def __init__(self, transformer: Transformer, batch: int, length: int):
        super().__init__()
        self.layers, self.final_norm = transformer.layers, transformer.norm
        self.batch, self.length = batch, length
        attn = transformer.layers[0][0]
        self.heads, self.dim_head = attn.heads, attn.dim_head
        for index, (layer_attn, _) in enumerate(transformer.layers):
            cos, sin = rotary_tables(length, self.dim_head, layer_attn.rotary_freqs)
            self.register_buffer(f"cos{index}", cos)
            self.register_buffer(f"sin{index}", sin)
        rotation = torch.zeros(self.dim_head, self.dim_head)  # (x1, x2) -> (-x2, x1)
        for i in range(0, self.dim_head, 2):
            rotation[i + 1, i] = -1.0
            rotation[i, i + 1] = 1.0
        self.register_buffer("rotation", rotation)

    @staticmethod
    def rms(x, norm):
        return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-12) * norm.gamma

    def forward(self, x):
        batch, length = self.batch, self.length
        for index, (attn, ff) in enumerate(self.layers):
            cos, sin = getattr(self, f"cos{index}"), getattr(self, f"sin{index}")
            h = self.rms(x, attn.norm)
            qkv = attn.to_qkv(h).view(batch, length, 3, self.heads, self.dim_head).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            q = q * cos + (q @ self.rotation) * sin
            k = k * cos + (k @ self.rotation) * sin
            out = torch.softmax((q @ k.transpose(-1, -2)) * self.dim_head**-0.5, dim=-1) @ v
            gates = attn.to_gates(h).sigmoid().permute(0, 2, 1).unsqueeze(-1)
            x = attn.to_out((out * gates).transpose(1, 2).reshape(batch, length, -1)) + x
            net = ff.net
            x = net[4](F.gelu(net[1](self.rms(x, net[0])))) + x
        return x if self.final_norm is None else self.rms(x, self.final_norm)


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------


def db(value, reference):
    error = np.linalg.norm(value.astype(np.float64) - reference) / np.linalg.norm(reference)
    return 20 * np.log10(max(error, 1e-20))


def time_call(function, repeats):
    function()  # warm-up
    started = time.time()
    for _ in range(repeats):
        function()
    return (time.time() - started) / repeats


def main():
    parser = argparse.ArgumentParser(description="Neural Engine vs MLX 16-bit for one RoFormer layer")
    parser.add_argument("config", help="model yml (MSST format)")
    parser.add_argument("checkpoint", help="model checkpoint (.ckpt)")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--time-slice", type=int, default=4, help="bands per Core ML call in the time transformer")
    parser.add_argument("--band-slice", type=int, default=128, help="frames per Core ML call in the band transformer")
    parser.add_argument("--trust-checkpoint", action="store_true",
                        help="load checkpoints that store Python objects besides the weights; this can run code "
                             "from the file, so only use it for files you trust")
    args = parser.parse_args()

    import coremltools as ct
    import mlx.core as mx

    config = load_yaml(args.config)
    c = config["model"]
    mel = "num_bands" in c
    dim, heads, dim_head = c["dim"], c.get("heads", 8), c.get("dim_head", 64)
    bands = c.get("num_bands", 60) if mel else len(c.get("freqs_per_bands", DEFAULT_FREQS_PER_BANDS))
    frames = config["audio"]["chunk_size"] // c.get("stft_hop_length", 512) + 1
    print(f"{'Mel-Band' if mel else 'BS'}-RoFormer, chunk: {frames} frames x {bands} bands, dim {dim}, "
          f"{c['depth']} layers")

    state = load_checkpoint_state(args.checkpoint, args.trust_checkpoint)
    mlx_model = build_from_config(c, args.checkpoint, compile=True, half=True, trust=args.trust_checkpoint)
    tests = [
        ("time transformer", load_transformer(state, "layers.0.0.", dim, c.get("time_transformer_depth", 2),
                                              heads, dim_head, mel),
         frames, args.time_slice, bands, mlx_model.params["layers"][0][0]),
        ("band transformer", load_transformer(state, "layers.0.1.", dim, c.get("freq_transformer_depth", 2),
                                              heads, dim_head, mel),
         bands, args.band_slice, frames, mlx_model.params["layers"][0][1]),
    ]

    work = Path(tempfile.mkdtemp(prefix="ane_probe_"))
    total = {}
    for name, transformer, length, slice_size, full_batch, mlx_params in tests:
        plain = PlainTransformer(transformer, slice_size, length).eval()
        x = torch.randn(slice_size, length, dim)
        with torch.no_grad():
            reference = transformer(x).numpy().astype(np.float64)
            check = plain(x).numpy()
        calls = full_batch / slice_size
        print(f"\n{name}: one Core ML call = {slice_size} x {length} x {dim}, {calls:.0f} calls per chunk")
        print(f"  Core ML rewrite vs original (32-bit PyTorch): {db(check, reference):.1f} dB (should be below -100)")

        traced = torch.jit.trace(plain, x)
        package = work / f"{name.replace(' ', '_')}.mlpackage"
        started = time.time()
        mlmodel = ct.convert(traced, inputs=[ct.TensorType(name="x", shape=tuple(x.shape))],
                             outputs=[ct.TensorType(name="y")], compute_precision=ct.precision.FLOAT16,
                             minimum_deployment_target=ct.target.macOS15, convert_to="mlprogram")
        mlmodel.save(str(package))
        print(f"  converted in {time.time() - started:.1f} s")

        inputs = {"x": x.numpy()}
        for units_name, units in (("Neural Engine", ct.ComputeUnit.CPU_AND_NE), ("Core ML GPU", ct.ComputeUnit.CPU_AND_GPU)):
            started = time.time()
            loaded = ct.models.MLModel(str(package), compute_units=units)
            out = loaded.predict(inputs)["y"]
            load_time = time.time() - started
            seconds = time_call(lambda: loaded.predict(inputs), args.repeats)
            total[units_name] = total.get(units_name, 0.0) + seconds * calls
            print(f"  {units_name:14s} {seconds * 1000:7.1f} ms per call -> {seconds * calls:6.3f} s per chunk, "
                  f"difference {db(out, reference):6.1f} dB (first load {load_time:.1f} s)")

        # MLX 16-bit, the whole layer at once (as run_bs_roformer_mlx.py --half runs it)
        x_full = mx.array(np.random.default_rng(0).standard_normal((full_batch, length, dim)).astype(np.float16))
        layer = mx.compile(lambda y: mlx_transformer(y, mlx_params, heads, dim_head))
        seconds = time_call(lambda: mx.eval(layer(x_full)), args.repeats)
        out = np.array(layer(mx.array(x.numpy().astype(np.float16))).astype(mx.float32))
        total["MLX 16-bit"] = total.get("MLX 16-bit", 0.0) + seconds
        print(f"  {'MLX 16-bit':14s} whole chunk at once        -> {seconds:6.3f} s per chunk, "
              f"difference {db(out, reference):6.1f} dB")

    layers = c["depth"]
    print(f"\nOne time + one band transformer, per chunk (the model has {layers} of each):")
    for units_name, seconds in total.items():
        print(f"  {units_name:14s} {seconds:6.3f} s   x {layers} layers = {seconds * layers:6.2f} s")
    print("If the Neural Engine is not clearly below MLX 16-bit here, a Neural Engine port is not worth it on this Mac.")


if __name__ == "__main__":
    main()
