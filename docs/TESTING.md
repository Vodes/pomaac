# Testing and benchmarks

## Building and running the tests

For local development, start with `zig build fmt-check` and `zig build test` from the repository root. For releases and build changes, check the cross-compilation targets below as well.

```powershell
# Format check
zig build fmt-check

# Unit tests + C99 ABI smoke test + dependency tests + compat DLL tests
zig build test
zig build test -Doptimize=ReleaseFast

# Full build (libpomaac, pomaac CLI, compat DLLs on Windows)
zig build
zig build -Doptimize=ReleaseFast

# Cross-compilation verification (core library, CLI, Windows compat DLLs)
zig build lib -Dtarget=x86_64-windows-gnu
zig build lib -Dtarget=x86_64-linux-musl
zig build lib -Dtarget=aarch64-linux-musl
zig build lib -Dtarget=aarch64-macos
zig build cli -Dtarget=x86_64-windows-gnu -Doptimize=ReleaseFast
zig build cli -Dtarget=x86_64-linux-musl -Doptimize=ReleaseFast
zig build compat -Dtarget=x86_64-windows-gnu -Doptimize=ReleaseFast
```

### What gets tested?

- The core tests cover streaming, priming and padding, FFTs against a reference DFT, SIMD against scalar math, AAC tables and bitstream syntax. They also check that multichannel encoding gives the same packets with and without threading and that the encode loop doesn't allocate.
- `pomaac-c-api-tests` exercises the C wrapper. [c_abi_smoke.c](../tests/c_abi_smoke.c) also compiles as C99 and runs a full push, pull and drain cycle against the static library.
- The media and CLI tests cover file and pipe input, FLAC tags, resampling, M4A gapless metadata and argument parsing. The pipeline tests compare auto threading with `--threads 1`, including resampling with `--no-delay`.
- On Windows the compat tests cover CoreFoundation objects and the AudioConverter lifecycle.

## Benchmarking the encoder

```powershell
zig build bench -Doptimize=ReleaseFast
```

[bench/main.zig](../bench/main.zig) times the FFTs and compares scalar and vector versions of `mulWindow`, `dotProduct` and `complexPower`. The 48 kHz benchmarks measure end-to-end encoder throughput.

| Input | Modes | Comparison |
| --- | --- | --- |
| Stereo | TVBR 7.0 and CBR 128 kbps | Default vs. fast |
| 5.1 | TVBR 7.0 and CBR 384 kbps | Single thread vs. auto |
| 7.1 | TVBR 7.0 | Single thread vs. auto |

On x86-64 you can also run the benchmark with `-Dcpu=baseline`, then repeat it with `-Dcpu=baseline -Druntime-dispatch=false` to see what [runtime dispatch](ARCHITECTURE.md#cpu-dispatch) does on your machine.

## Comparing audio quality

Use [uv](https://docs.astral.sh/uv/) for the Python scripts. The self-test generates its own audio. For M4A or AAC decoding, put FFmpeg on your PATH or pass `--ffmpeg` to `evaluate.py`. Add `--extra zimtohrli` just before `python` in the commands below if you want to include Zimtohrli.

Keep the original clips outside the repo. Both scripts accept `--corpus-dir`. Only `evaluate.py` also picks up `POMAAC_CORPUS_DIR`.

### Comparing existing encodes

For batch comparisons, keep the same basename in each directory. For example, `song.flac` in the corpus would match `song.m4a` in each output directory.

```powershell
# Self-test on synthetic harmonic + transient signals (no external corpus needed)
uv run --project scripts/eval python scripts/eval/evaluate.py --self-test

# Compare single reference vs candidate encode against original WAV
uv run --project scripts/eval python scripts/eval/evaluate.py `
  --orig path\to\orig.wav `
  --ref path\to\reference.m4a `
  --cand path\to\pomaac.m4a

# Batch-evaluate a corpus directory
uv run --project scripts/eval python scripts/eval/evaluate.py `
  --corpus-dir path\to\corpus `
  --ref-dir path\to\ref_out `
  --cand-dir path\to\cand_out `
  --json-out scratch\eval_report.json
```

### Encoding and comparing in one run

```powershell
uv run --project scripts/eval python scripts/eval/benchmark_encoders.py `
  --pomaac-bin zig-out/bin/pomaac.exe --out-dir scratch/encodes `
  --corpus-dir path\to\corpus --modes tvbr:7.0 --include-fast --no-ffmpeg-nmr
```

Add `--qaac-bin path\to\qaac.exe` to include qaac. You can also use `--synthetic` in place of a corpus.

### Matching TVBR settings

| pomaac `--vbr` | qaac `-V` |
| --- | --- |
| 0.0 | 0 |
| 5.0 | 65 |
| 7.0 (default) | 91 |
| 10.0 | 127 |

### Reading the results

The scripts report the measurements without applying the thresholds below.

- **Zimtohrli** measures perceptual distance and MOS at 48 kHz when available.
- **Bark LSD** uses a 2048-point window for tonal detail and bandwidth and a 256-point window for transients and pre-echo.
- **SegSNR** measures waveform error after alignment. Check the reported offset as well, since aligning the signals can hide a delay issue.
- **Bitrate** is estimated from file size and duration, so container overhead counts.
- **PEAQ Basic** runs if the `peaq` executable is on your PATH.

### Quality and bitrate targets

- **Zimtohrli MOS delta** (`cand - ref`): ≥ `-0.05` MOS mean across the 7-clip corpus, no individual clip worse than `-0.10` MOS.
- **Bark LSD (2048-pt & 256-pt)**: Within `+0.15 dB` of reference across the corpus.
- **Gapless alignment**: `delay_offset_samples` within `±1` sample after container priming compensation.
- **Bitrate delta**: Within `±5%` (TVBR) and `±2%` (CBR/ABR) of reference.
