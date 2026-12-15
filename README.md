# pomaac

A high-quality AAC encoder primarily written in **Zig** (`0.17.1`), exposing:

- **`libpomaac`** — Reusable Zig module + C99 ABI static/shared library (`include/pomaac.h`) with streaming PCM input, gapless delay/padding accounting, `comptime` table generation, portable `@Vector` SIMD + runtime CPU dispatch, zero hot-path heap allocations, and `PFFFT`-accelerated FFTs.
- **`pomaac`** — Self-contained, statically linked native CLI (`pomaac input.flac -o output.m4a`, `--inspect`), WAV/RF64/Wave64 (`dr_wav`), FLAC (`libFLAC`), high-quality resampling (`r8brain-free-src`), and gapless M4A/MP4 muxing (`L-SMASH`).
- **Slim `qaac` compatibility DLLs** (Windows) — Separate `CoreFoundation.dll` and `CoreAudioToolbox.dll` targets exposing only the minimal surface needed by `qaac`, delegating encoding directly to `libpomaac`.

> **Current status**: Foundational architecture, build graph, pinned dependencies, C ABI, CLI skeleton, `qaac` compatibility layer, DSP microbenchmarks, and perceptual evaluation harness are complete and verified. Full AAC-LC psychoacoustic/MDCT/quantization/Huffman DSP encoding is the next implementation phase (current packets are valid silent ISO/IEC 14496-3 AAC-LC access units).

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

```powershell
zig-out/bin/pomaac --version
zig-out/bin/pomaac --inspect input.flac
zig-out/bin/pomaac input.wav -o output.m4a --vbr 91
zig-out/bin/pomaac input.wav -o output_fast.m4a --vbr 91 --fast
zig-out/bin/pomaac input.flac -o output.aac --cbr 192 --format adts
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Layer boundaries, module map, data flow, and HE-AAC extension seams.
- [docs/CONVENTIONS.md](docs/CONVENTIONS.md) — Zig `0.17.1` conventions, memory ownership, SIMD discipline, and C ABI rules.
- [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md) — Pinned dependency inventory, rationale (including L-SMASH selection), and license boundaries.
- [docs/TESTING.md](docs/TESTING.md) — Unit/C ABI/cross-compile tests, DSP benchmarks, and perceptual quality evaluation (`Zimtohrli` + Bark LSD + SegSNR).
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — Complete third-party provenance and license notices.

## License

`pomaac` and `libpomaac` are licensed under the **Mozilla Public License 2.0** ([LICENSE](LICENSE)). All third-party dependencies retain their permissive upstream licenses under [`third_party/LICENSES/`](third_party/LICENSES/).
