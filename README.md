# MLX separation experiments

`run_bs_roformer_mlx.py` runs **BS-RoFormer** and **Mel-Band RoFormer** music source separation models
on Apple Silicon with Apple's [MLX](https://github.com/ml-explore/mlx) framework. It uses checkpoints
in the `.ckpt` + `.yaml` format: vocals / instrumental, multi-stem (e.g. BS-RoFormer SW 6 stems),
de-reverb, denoise and other RoFormer models.

It is one self-contained Python file. On an M1 MacBook Pro it is **1.5–1.8x faster than PyTorch on the
Mac GPU (MPS)**, and **about 2x faster with `--half`**, with the same results.

No model weights are included: download the checkpoints and their yml files from the model authors.

See also: [mlx-stem-fission-MAC](https://github.com/Mr-Negative/mlx-stem-fission-MAC), my MLX port of Meta's
Stem Fission (vocals, drums, bass and other), which uses the same speed ideas.

## Requirements

- A Mac with Apple Silicon (M1 or newer), macOS 14 or newer (tested on macOS 15)
- Python 3.10+

```bash
pip install mlx torch numpy soundfile pyyaml
```

PyTorch is only used to read the `.ckpt` file, to resample audio and to cut it into chunks.
The network itself runs in MLX on the GPU.

## Usage

```bash
python run_bs_roformer_mlx.py model.yaml model.ckpt <file or folder> [output_dir] [options]
```

Examples:

```bash
# 6 stems with BS-RoFormer SW, 16-bit (fastest)
python run_bs_roformer_mlx.py bs_6stem_fixed_config.yaml bs_6stem_fixed.ckpt "song.flac" --half

# only drums and bass; everything else goes into one "rest" file
python run_bs_roformer_mlx.py bs_6stem_fixed_config.yaml bs_6stem_fixed.ckpt "song.flac" --stems drums bass

# de-reverb model, outputs renamed
python run_bs_roformer_mlx.py deeffect.yaml deeffect.ckpt "vocals.wav" --names dry fx

# a whole folder (subfolders included), outputs into another folder
python run_bs_roformer_mlx.py model.yaml model.ckpt "My Folder" "My Folder/separated"
```

Outputs are saved next to each input file as `<input>_<stem>.wav` unless an output folder is given.
In a folder with both `song.wav` and `song.flac`, the outputs are named `song_wav_<stem>.wav` and
`song_flac_<stem>.wav`. Files that look like outputs of an earlier run (`song_vocals.wav` next to
`song.wav`) are skipped and listed.
For single-stem models the remainder (input minus the stem) is saved too.
Paths with spaces go in quotes, without backslashes.

## Options

| Option | Meaning |
|---|---|
| `--half` | Run the network in 16-bit: about 1.4x faster than 32-bit, output within about −70 dB of 32-bit (see Accuracy). |
| `--no-compile` | Don't use `mx.compile`. Slower; only for debugging or a single very short file. |
| `--stems A B` | Compute only these stems; the rest of the input is saved as one `rest` file. The kept stems are identical to a full run. |
| `--names A B` | Rename the outputs, in order (stems, then remainder). |
| `--no-remainder` | Single-stem models: don't save input minus stem. |
| `--overlap N` | How many times each moment is processed (default from the yml). 2 = half the time of 4; 1 is fastest but chunk seams can sometimes be heard. |
| `--chunk-seconds S` | Chunk length (default from the yml). Shorter = less memory, possibly slightly worse separation. |
| `--shifts N` | Average N runs with shifted start positions, like Demucs/UVR "shifts" (N times slower). |
| `--offset 0.25c` / `--offset 2` | Move the chunk grid by a fraction of a chunk or by seconds (for combining versions, e.g. min-spec). Output names get an `_offset…s` suffix. |
| `--batch-size N` | Chunks processed at once: same result, more memory. No speed gain measured on an M1. |
| `--format float\|24\|16` | Output format: 32-bit float WAV (default), 24-bit or 16-bit PCM. PCM cuts off peaks above full scale; the script warns when that happens. |
| `--resample-back` | Save at the input's sample rate (default: the model's rate, usually 44.1 kHz). |
| `--model-type` | `bs_roformer` or `mel_band_roformer` (default: detected from the yml). |
| `--trust-checkpoint` | Load a checkpoint that stores Python objects besides the weights. This can run code from the file, so only use it for files you trust. Without it, the script stops with a message. |
| `--no-recursive`, `--overwrite` | Folder input: don't look into subfolders / redo files that already have outputs. |

## Speed

M1 MacBook Pro, macOS 15, MLX 0.32.5 vs PyTorch 2.15 on MPS, time per chunk:

| Model | Type, chunk | PyTorch (MPS) | MLX | MLX `--half` |
|---|---|---|---|---|
| BS-RoFormer SW 6 stems | BS, 13.4 s | 9.5 s | 6.7 s (1.4x) | **4.7 s (2.0x)** |
| becruily deux | Mel-Band, 13 s | 11.1 s | 6.9 s (1.6x) | **5.0 s (2.2x)** |
| gilliaan deeffect v1beta | BS, 20 s | 14.6 s | 9.0 s (1.6x) | – |
| becruily delimit | BS, 5 s | 2.6 s | 1.6 s (1.6x) | – |
| becruily invert_clean | Mel-Band, 11 s | 5.9 s | 3.7 s (1.6x) | – |
| gaboxFlowersV10 | Mel-Band, 8 s | 6.0 s | 3.4 s (1.8x) | – |
| denoisedebleed (gabox) | Mel-Band, 11 s | 5.9 s | 3.7 s (1.6x) | – |
| aufr33 denoise aggr | Mel-Band, 8 s | 4.1 s | 2.6 s (1.6x) | – |
| gilliaan bowed strings v2 | BS, 20 s | 17.5 s | 11.6 s (1.5x) | – |

Times vary 10–20% between runs on a Mac that gets warm; compare settings within one session.
The first chunk of a run takes a few seconds longer while `mx.compile` compiles (once per run, so a
folder compiles only once).

What makes it faster than PyTorch: MLX's fused kernels for attention, rotary embedding and RMSNorm,
`mx.compile` (merges the many small steps into fewer GPU operations), the per-band layers run as a few
batched matrix products, and 16-bit with `--half`.

## Accuracy

Compared with the PyTorch version of the same models (same checkpoint, same input):

- **32-bit:** −95 to −131 dB difference on all 9 models above, i.e. float rounding only.
- **`--half`:** about −70 dB (BS-RoFormer SW 6 stems, becruily deux). That is far below audibility.
  Test a new model before relying on `--half` (see below), and on very quiet material listen once.

The PyTorch reference implementation itself was checked against MSST's own code with real checkpoints.

### Checking a new model

Before using a model you haven't used before, compare it once with a PyTorch run (for example MSST or
UVR) on the same file with the same settings, and null-test the outputs (one inverted against the
other). With `--half`, also compare a 32-bit run against a `--half` run.

## Supported models

- BS-RoFormer (yml with `freqs_per_bands`) and Mel-Band RoFormer (yml with `num_bands`)
- stereo and mono models, any number of stems, any transformer / mask estimator depth
- `skip_connection`, `zero_dc`, `stft_normalized`, rotary frequencies stored in the checkpoint

**Not supported** (the script stops with an error message, it does not produce wrong output):

- other architectures: SCNet, MDX23C, HTDemucs, BandIt, Apollo, BS/Mel-Band *Conformer*, UVR VR and ONNX models
- RoFormers with `linear_transformer_depth > 0` or `use_pope: true`
- `stft_win_length` different from `stft_n_fft`
- models that ship their own model code (e.g. BS-RoFormer HyperACE): use them in MSST / PyTorch

Every weight in the checkpoint must be used by the model and every model weight must be in the
checkpoint, so a checkpoint for a different variant stops with a "does not use" / missing-key error.

## Memory

There is no memory limit setting. Models up to 20 s chunks (e.g. bowed strings v2, deeffect) ran fine
on the M1. If a large model with long chunks fills your RAM, use a shorter `--chunk-seconds` (e.g. 8)
or keep `--batch-size 1`.

## Tried and not worth it (on an M1)

- **Neural Engine (Core ML):** based on [fast-melroformer](https://github.com/aipdv/fast-melroformer), which runs a
  Mel-Band RoFormer's transformer on the Neural Engine (measured there on an M3). Measured here on
  **BS-RoFormer SW 6 stems**: the first time transformer and the first band transformer of the
  checkpoint were each converted to Core ML in 16-bit and timed on the M1, against the same layer in
  MLX 16-bit. Time transformer: Neural Engine 0.457 s vs MLX 16-bit 0.194 s per chunk; band
  transformer: 0.112 s vs 0.113 s. Also
  less precise (−51 dB vs −68 dB). Newer chips (M2 and newer, up to M5) have much faster Neural Engines, so this
  may be different there. **If you have an M2 or newer Mac, this is worth testing** with `ane_probe.py`
  (see below). If the Neural Engine is clearly faster on your chip, a Neural Engine version (as in
  fast-melroformer) could pay off; results are welcome as an issue or pull request.
- **Overlapping CPU and GPU work (`mx.async_eval`):** starting the next chunk on the GPU while the CPU does the
  inverse STFT of the previous one. Measured on **BS-RoFormer SW 6 stems** with `--half`, 6 chunks, 3 runs each:
  4.28 s vs 4.34 s per chunk, only about 1.5% faster (two earlier, noisier tests: 1.03x and 1.07x). The
  output was identical, but peak MLX memory rose from 1653 MB to 1766 MB, and to 2216 MB in one test. Not
  worth the extra memory and code, so the script still handles one chunk at a time.
- **Folding the attention gates into the q/k/v matrix product:** same output, no speed gain
  (`mx.compile` already merges those steps).
- **16-bit is fine for RoFormers but not for every model:** a hybrid drum separation model (RoFormer
  plus a convolutional time branch) lost too much (−30 dB) in 16-bit.

## Testing the Neural Engine on your Mac (`ane_probe.py`)

`ane_probe.py` repeats the Neural Engine test above with any BS-RoFormer or Mel-Band RoFormer
checkpoint: it converts the first time transformer and the first band transformer to Core ML (16-bit),
times them on the Neural Engine and on the GPU through Core ML, times the same layers in MLX 16-bit, and
prints how far each result is from 32-bit PyTorch. Keep it in the same folder as `run_bs_roformer_mlx.py`.

```bash
pip install coremltools
python ane_probe.py bs_6stem_fixed_config.yaml bs_6stem_fixed.ckpt
```

The first Neural Engine load compiles each layer (on the M1: 28 s and 93 s). The last lines compare the
three ways per chunk, scaled to all layers of the model. Requires macOS 15.

## Testing async evaluation (`async_probe.py`)

`run_bs_roformer_mlx.py` handles one chunk at a time, so the GPU waits while the CPU does the STFT and
inverse STFT. `async_probe.py` measures what overlapping the two (with `mx.async_eval`) would gain on your
Mac and how much more memory it needs, and checks that the output stays the same. It uses noise as input and writes no files.

```bash
python async_probe.py model.yaml model.ckpt --half
```

## Tests

The tests use tiny random models, so no checkpoints are needed. They also run on Linux (`pip install "mlx[cpu]"`).

```bash
pip install pytest
python -m pytest
```

`check_song.py` does a similar check with a real checkpoint on 30 seconds of a real song, and saves the
stems so you can listen to them. `--old` also compares them with an older version of the script.

```bash
python check_song.py model.yaml model.ckpt song.flac --half --old old_version.py
```

## macOS note

There are reports that macOS 26 (Tahoe) has an M1-specific bug in Apple's GPU attention kernel that
breaks Core ML / MPS inference of separation models on M1 Macs, while macOS 15 works. MLX uses its own
GPU kernels, so it may not be affected, but this was not tested. If you use an M1, check the output
after updating macOS.
