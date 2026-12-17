# Dependencies & Evaluation Notes

All C/C++ dependencies are pinned to immutable upstream commits or tags in `build.zig.zon` and compiled directly by the Zig toolchain (`build/*.zig`). No FFmpeg dependency is used anywhere in the Zig build graph.

## Dependency Inventory

| Dependency | Build Module | Lazy? | Pinned Revision | License | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PFFFT** | `build/pffft.zig` | No (core) | `marton78/pffft` @ `4d219e1f` | BSD-like | SIMD-accelerated 64-pt & 512-pt single-precision complex FFTs inside `libpomaac` |
| **dr_libs (`dr_wav`)** | `build/dr_wav.zig` | Yes (CLI) | `mackron/dr_libs` @ `dfbebc36` | Public Domain / MIT-0 | WAV, RF64 and Wave64 decoding from files and pipes |
| **libFLAC** | `build/flac.zig` | Yes (CLI) | `xiph/flac` tag `1.5.0` | BSD-3-Clause (`COPYING.Xiph`) | FLAC decoding + Vorbis comment & picture extraction (`src/libFLAC` only, `OGG_FOUND=0`) |
| **r8brain-free-src** | `build/r8brain.zig` | Yes (CLI and Windows compat) | `avaneev/r8brain-free-src` @ `5792291a` | MIT | High-quality linear-phase sample-rate conversion via thin C ABI shim (`src/resample/r8brain_shim.cpp`) |
| **L-SMASH** | `build/lsmash.zig` | Yes (CLI) | `HomeOfAviSynthPlusEvolution/L-SMASH` @ `ea3a59b7` | ISC | M4A/MP4 container muxing with gapless `edts`/`elst`, `sbgp`/`sgpd` roll groups, `iTunSMPB`, tags & artwork |
| **obuparse** | `build/lsmash.zig` | Yes (CLI) | `HomeOfAviSynthPlusEvolution/obuparse` @ `76a68d2c` | ISC | Single-file AV1 OBU parser required by `HomeOfAviSynthPlusEvolution/L-SMASH` |
| **zig-clap** | `build.zig` | Yes (CLI) | `Hejsil/zig-clap` tag `0.13.0` | MIT | Declarative Zig `0.17` CLI argument parser for `pomaac` |

Verbatim upstream license texts are stored in `third_party/LICENSES/` and indexed in [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

## Why L-SMASH?

L-SMASH supports the edit lists (`edts`/`elst`), roll groups (`sbgp`/`sgpd`) and `iTunSMPB` tag we use for gapless M4A playback. It also handles iTunes tags and cover art. [build/lsmash.zig](../build/lsmash.zig) builds the library along with obuparse, which the selected fork requires.

We also looked at MP4v2 and mmtisobmff. Sample groups were more awkward to work with in MP4v2 and licensing was a concern for mmtisobmff.

## Optional tools and alternatives

- **TagLib** — libFLAC reads Vorbis comments and pictures, and L-SMASH writes the corresponding M4A tags. WAV tags currently don't carry over. New input formats can use the existing [TagSet](../src/meta/tags.zig).
- **Highway and SLEEF** — We use Zig vectors and lookup tables. Check the [benchmarks](TESTING.md) and generated assembly before adding another math library.
- **Zimtohrli** — This is an optional dependency of the [evaluation scripts](../scripts/eval/). Only the Python environment needs it.
