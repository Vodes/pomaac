# Testing, Benchmarks & Perceptual Quality Evaluation

## 1. Automated Build, Unit, C ABI & Cross-Compilation Checks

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

### What `zig build test` Covers

- **`libpomaac-tests`**: Config validation, streaming push/pull + 2112-sample priming & trailing EOF padding math, **zero hot-path allocations** via `std.testing.FailingAllocator`, `PFFFT` 64-pt & 512-pt complex transforms verified against pure-Zig DFT, `comptime` AAC tables (SFB, sine/KBD windows, quant LUTs), `BitWriter` / `AudioSpecificConfig` / ADTS headers, portable `@Vector` SIMD kernels vs scalar, and runtime CPU feature detection.
- **`c_abi_smoke`**: Standalone C99 (`-std=c99 -Wall -Wextra -Werror`) program compiling `include/pomaac.h`, linking static `libpomaac`, pushing PCM, pulling packets, and draining EOF.
- **`meta-tests`, `io-tests`, `resample-tests`, `mux-tests`, `cli-tests`**: Tag management, `dr_wav` WAV round-trip, `libFLAC` decoder init, `r8brain` 44.1 kHz -> 48 kHz resampling sanity, `L-SMASH` M4A creation with gapless metadata, and CLI argument parsing.
- **`compat-cf-tests`, `compat-at-tests`**: `CoreFoundation` ref-counted primitives and `CoreAudioToolbox` `AudioConverterNew` -> `FillComplexBuffer` -> `Dispose` lifecycle delegating to `libpomaac`.

## 2. DSP Microbenchmarks

```powershell
zig build bench -Doptimize=ReleaseFast
```

Measures `PFFFT` 64-pt and 512-pt forward complex transforms alongside scalar vs `@Vector(8, f32)` implementations of `mulWindow`, `dotProduct`, and `complexPower`, reporting detected CPU SIMD tier and `ns/op`.

## 3. Perceptual Quality Equivalence Evaluation (`scripts/eval/`)

Because `pomaac` targets **perceptual transparency and quality parity** (not bit-exact packet identity) against reference AAC encoders such as Apple's encoder (`qaac`), quality regressions and psychoacoustic simplifications are judged quantitatively using a multi-metric evaluation suite managed with `uv`:

### Metrics

1. **Google Zimtohrli** (primary perceptual metric): Full-reference psychoacoustic distance and MOS at 48 kHz (`zimtohrli` Python package, optional extra `--extra zimtohrli`).
2. **Multi-resolution Bark-band Log-Spectral Distance (LSD)**:
   - Long window (`2048`-pt STFT) — tracks tonal fidelity, spectral envelope, and bandwidth preservation.
   - Short window (`256`-pt STFT) — tracks transient crispness and pre-echo suppression.
3. **Cross-correlation Delay-Aligned Segmental SNR (SegSNR)** & **Sample-Offset Check**: Verifies gapless delay alignment (±1 sample) and waveform distortion without phase/delay skew.
4. **Bitrate & File-Size Tracking**: Checks TVBR bitrate consistency (±5% of reference) and CBR/ABR rate accuracy (±2%).
5. **Optional PEAQ Basic ODG Hook**: Automatically runs if `peaq` (`gstpeaq`) is available on `PATH`.

### Reference Corpus Policy

Copyrighted test audio samples are **never committed into `pomaac`**. Keep your local evaluation corpus outside the repository and point `evaluate.py` (or `benchmark_encoders.py`) to it via `--corpus-dir` or the `POMAAC_CORPUS_DIR` environment variable.

### Running the Evaluation Harness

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

### Bitrate & TVBR Scale Equivalence Note

`pomaac` uses a continuous `0.0..10.0` TVBR quality scale (default **`7.0`**) instead of Apple/`qaac`'s integer `0..127` scale. When running side-by-side perceptual comparisons:
- `pomaac --vbr 7.0` (default) corresponds directly to `-V 91` (`91/127`).
- `pomaac --vbr 10.0` (max) corresponds directly to `-V 127` (`127/127`).
- `pomaac --vbr 5.0` corresponds to `-V 65`, and `0.0` to `0` (piecewise-linear: `q * 13` on `[0, 7]`, `91 + (q - 7) * 12` on `[7, 10]`).

### Target Equivalence Thresholds

- **Zimtohrli MOS delta** (`cand - ref`): ≥ `-0.05` MOS mean across the 7-clip corpus, no individual clip worse than `-0.10` MOS.
- **Bark LSD (2048-pt & 256-pt)**: Within `+0.15 dB` of reference across the corpus.
- **Gapless alignment**: `delay_offset_samples` within `±1` sample after container priming compensation.
- **Bitrate delta**: Within `±5%` (TVBR) and `±2%` (CBR/ABR) of reference.
