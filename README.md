# pomaac

A high-quality AAC-LC encoder written primarily in **Zig** (`0.17.1`), with heavy inspiration from Apple's AAC encoder and select techniques from open-source codecs, exposing:

- **`libpomaac`** — Reusable Zig module + C99 ABI static/shared library (`include/pomaac.h`) with streaming PCM input, gapless delay/padding accounting, `comptime` table generation, portable `@Vector` SIMD + runtime CPU dispatch, zero hot-path heap allocations, and `PFFFT`-accelerated FFTs.
- **`pomaac`** — Self-contained, statically linked native CLI (`pomaac input.flac -o output.m4a`, `--inspect`), WAV/RF64/Wave64 (`dr_wav`), FLAC (`libFLAC`), high-quality resampling (`r8brain-free-src`), and gapless M4A/MP4 muxing (`L-SMASH`).
- **Slim `qaac` compatibility DLLs** (Windows) — Separate `CoreFoundation.dll` and `CoreAudioToolbox.dll` targets exposing only the minimal surface needed by `qaac`, delegating encoding directly to `libpomaac`.

> **Current status**: Full AAC-LC psychoacoustic/MDCT/TNS/M/S+IS/quantization/Huffman encoding (`TVBR`, `CBR`, `ABR`, `CVBR`), C99 ABI (`libpomaac`), native `pomaac` CLI (with batch encoding, live progress UI, and `--inspect`), Windows `qaac` compatibility DLLs, DSP microbenchmarks, and perceptual evaluation harness are implemented and verified.

## Design & Inspirations

`pomaac` is an independent clean-room Zig implementation that combines perceptual ideas inspired by several well-regarded audio encoders:

- **Apple's AAC encoder** — Primary inspiration for the overall psychoacoustic and rate-control architecture: Bark-domain masking and multi-cue tonality cues, TVBR quality-curve scaling (`0.0..10.0` mapped onto `0..127` with `7.0` = `91`), complexity-driven bit-reservoir rate control, multi-filter TNS, adaptive KBD/SINE window-shape switching, and 2112-sample / `iTunSMPB` gapless conventions.
- **Opus (CELT)** — Bidirectional temporal-masking transient energy analysis and 2nd-order covariance LPC pure-tone detection for block switching, 3-point CDF sparsity gating for Perceptual Noise Substitution (PNS), and amplitude-weighted Maximum Ratio Combining (MRC) downmix for Intensity Stereo.
- **Exhale** — Outlier-trimmed per-window energy estimation and short-group noise damping ("Robots fix") for PNS, plus low-frequency Binaural Masking Level Difference (BMLD) protection during M/S stereo decisions.
- **NMR Viterbi trellis quantization** (inspired by FFmpeg's `nmr` AAC coder concepts) — Pooled multi-channel Noise-to-Mask Ratio Viterbi scalefactor trellis with rate-distortion lambda search, per-level MSE quantization borders, and targeted inner RDO (implemented natively in Zig; FFmpeg is not linked or required).

## Quick Start

Requirements: [Zig 0.17.1](https://ziglang.org/) (plus [ZLS 0.17.0](https://github.com/zigtools/zls) for editor integration, and [uv](https://docs.astral.sh/uv/) for the Python perceptual evaluation harness).

```powershell
# Build libpomaac, pomaac CLI, and (on Windows) CoreFoundation/CoreAudioToolbox compat DLLs
zig build -Doptimize=ReleaseFast

# Run all Zig, C ABI, dependency, and compat tests
zig build test

# Run DSP microbenchmarks
zig build bench -Doptimize=ReleaseFast

# Verify formatting
zig build fmt-check
```

## CLI Examples

> **TVBR quality scale**: `--vbr` takes a continuous `0.0..10.0` value (default **`7.0`**). For users familiar with Apple CoreAudio / `qaac -V` (`0..127`), **`7.0`** is equivalent to **`91`** and **`10.0`** is equivalent to **`127`** (piecewise-linear with `5.0` = `65` and `0.0` = `0`).

```powershell
zig-out/bin/pomaac --version
zig-out/bin/pomaac --inspect input.flac
zig-out/bin/pomaac input.wav
zig-out/bin/pomaac input.wav -o output.m4a --vbr 7.0
zig-out/bin/pomaac input.wav -o output_fast.m4a --vbr 7.0 --fast
zig-out/bin/pomaac *.flac -d out/ --cbr 192 --format adts
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Layer boundaries, module map, data flow, and HE-AAC extension seams.
- [docs/CONVENTIONS.md](docs/CONVENTIONS.md) — Zig `0.17.1` conventions, memory ownership, SIMD discipline, and C ABI rules.
- [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md) — Pinned dependency inventory, rationale (including L-SMASH selection), and license boundaries.
- [docs/TESTING.md](docs/TESTING.md) — Unit/C ABI/cross-compile tests, DSP benchmarks, and perceptual quality evaluation (`Zimtohrli` + Bark LSD + SegSNR).
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — Complete third-party provenance and license notices.

## License

`pomaac` and `libpomaac` are licensed under the **Mozilla Public License 2.0** ([LICENSE](LICENSE)). All third-party dependencies retain their permissive upstream licenses under [`third_party/LICENSES/`](third_party/LICENSES/).
