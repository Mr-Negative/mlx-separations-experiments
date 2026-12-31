"""
async_probe.py - does overlapping CPU and GPU work make RoFormer separation faster on this Mac?

run_bs_roformer_mlx.py handles one chunk at a time: STFT (CPU), network (GPU), inverse STFT (CPU), so the
GPU waits during the CPU steps. This script times that against an overlapped version, which starts the
next chunk on the GPU with mx.async_eval and finishes the previous chunk on the CPU meanwhile.
It also compares the peak MLX memory and checks that both give the same output. The input is noise; no files are written.

Usage (in the same folder as run_bs_roformer_mlx.py):
    python async_probe.py model.yaml model.ckpt [--half] [--chunks 6] [--repeats 3]
"""

import argparse
import statistics
import time

import mlx.core as mx
import numpy as np

from run_bs_roformer_mlx import build_from_config, load_yaml


def run_sequential(model, chunks):
    """One chunk after the other, as run_bs_roformer_mlx.py does."""
    return [model.forward(chunk) for chunk in chunks]


def run_async(model, chunks):
    """Same results as run_sequential; the GPU works on the next chunk while the CPU finishes the previous one."""
    results = []
    previous = None
    for chunk in chunks:
        features, spec = model.prepare(chunk)
        masks = model.run_network(features)
        mx.async_eval(masks)  # starts the GPU work and returns at once
        if previous is not None:
            results.append(model.finish(*previous))
        previous = (masks, spec, chunk.shape[-1])
    if previous is not None:
        results.append(model.finish(*previous))
    return results


def main():
    parser = argparse.ArgumentParser(description="One chunk at a time vs overlapped CPU and GPU work")
    parser.add_argument("config", help="model yml (MSST format)")
    parser.add_argument("checkpoint", help="model checkpoint (.ckpt)")
    parser.add_argument("--half", action="store_true", help="16-bit network")
    parser.add_argument("--chunks", type=int, default=6, help="chunks per run (at least 2)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--trust-checkpoint", action="store_true",
                        help="load checkpoints that store Python objects besides the weights; this can run code "
                             "from the file, so only use it for files you trust")
    args = parser.parse_args()
    if args.chunks < 2 or args.repeats < 1:
        parser.error("--chunks must be at least 2 and --repeats at least 1")

    config = load_yaml(args.config)
    model = build_from_config(config["model"], args.checkpoint, half=args.half, trust=args.trust_checkpoint)
    rng = np.random.default_rng(0)
    shape = (1, model.audio_channels, config["audio"]["chunk_size"])
    chunks = [rng.uniform(-0.3, 0.3, shape).astype(np.float32) for _ in range(args.chunks)]
    model.forward(chunks[0])  # warm-up: compiles the network

    versions = [("one at a time", run_sequential), ("overlapped", run_async)]
    times = {name: [] for name, _ in versions}
    peaks = {name: 0 for name, _ in versions}
    outputs = {}
    for repeat in range(args.repeats):
        # swap the order every time, so a Mac that gets warm doesn't favour one version
        for name, run in versions if repeat % 2 == 0 else versions[::-1]:
            mx.reset_peak_memory()
            started = time.perf_counter()
            outputs[name] = run(model, chunks)
            times[name].append((time.perf_counter() - started) / args.chunks)
            peaks[name] = max(peaks[name], mx.get_peak_memory())

    print(f"\nTime per chunk, median of {args.repeats} runs with {args.chunks} chunks:")
    for name, values in times.items():
        print(f"  {name:14s} {statistics.median(values):6.3f} s  (from {min(values):.3f} to {max(values):.3f})")
    before, after = (statistics.median(times[name]) for name, _ in versions)
    print(f"  overlapped is {before / after:.2f}x as fast")
    print("Peak MLX memory (model weights included, the CPU's STFT arrays not):")
    for name, peak in peaks.items():
        print(f"  {name:14s} {peak / 1e6:7.0f} MB")
    extra = peaks["overlapped"] - peaks["one at a time"]
    print(f"  overlapped needs {extra / 1e6:+.0f} MB")
    difference = max(np.abs(a - b).max() for a, b in zip(*outputs.values()))
    print(f"Largest difference between the outputs: {difference:.1e} (should be about 0)")


if __name__ == "__main__":
    main()
