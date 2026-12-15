# Dependencies & Evaluation Notes

All C/C++ dependencies are pinned to immutable upstream commits or tags in `build.zig.zon` and compiled directly by the Zig toolchain (`build/*.zig`). No FFmpeg dependency is used anywhere in the Zig build graph.

## Dependency Inventory

| Dependency | Build Module | Lazy? | Pinned Revision | License | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PFFFT** | `build/pffft.zig` | No (core) | `marton78/pffft` @ `4d219e1f` | BSD-like | SIMD-accelerated 64-pt & 512-pt single-precision complex FFTs inside `libpomaac` |
| **dr_libs (`dr_wav`)** | `build/dr_wav.zig` | Yes (CLI) | `mackron/dr_libs` @ `dfbebc36` | Public Domain / MIT-0 | WAV, RF64, and Wave64 decoding + metadata chunks |
| **libFLAC** | `build/flac.zig` | Yes (CLI) | `xiph/flac` tag `1.5.0` | BSD-3-Clause (`COPYING.Xiph`) | FLAC decoding + Vorbis comment & picture extraction (`src/libFLAC` only, `OGG_FOUND=0`) |
| **r8brain-free-src** | `build/r8brain.zig` | Yes (CLI) | `avaneev/r8brain-free-src` @ `5792291a` | MIT | High-quality linear-phase sample-rate conversion via thin C ABI shim (`src/resample/r8brain_shim.cpp`) |
| **L-SMASH** | `build/lsmash.zig` | Yes (CLI) | `HomeOfAviSynthPlusEvolution/L-SMASH` @ `ea3a59b7` | ISC | M4A/MP4 container muxing with gapless `edts`/`elst`, `sbgp`/`sgpd` roll groups, `iTunSMPB`, tags & artwork |
| **obuparse** | `build/lsmash.zig` | Yes (CLI) | `HomeOfAviSynthPlusEvolution/obuparse` @ `76a68d2c` | ISC | Single-file AV1 OBU parser required by `HomeOfAviSynthPlusEvolution/L-SMASH` |
| **zig-clap** | `build.zig` | Yes (CLI) | `Hejsil/zig-clap` tag `0.13.0` | MIT | Declarative Zig `0.17` CLI argument & subcommand parser for `pomaac` |

Verbatim upstream license texts are stored in `third_party/LICENSES/` and indexed in [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

## MP4/M4A Muxer Evaluation: Why L-SMASH

We evaluated **L-SMASH**, **MP4v2**, and `qaac` 3.x's **mmtisobmff** across gapless playback, metadata/chapters/artwork, licensing, maintenance, and Zig buildability:

1. **L-SMASH (`HomeOfAviSynthPlusEvolution/L-SMASH`) — Selected**:
   - **License**: Permissive **ISC** (cleanly compatible with MPL-2.0 static binaries).
   - **Gapless playback**: First-class ISO/IEC 14496-12 `edts`/`elst` edit lists, `sbgp`/`sgpd` `roll` pre-roll sample grouping, and custom Apple `iTunSMPB` freeform atoms.
   - **Metadata, chapters, artwork**: Full iTunes `meta`/`ilst` tagging (`lsmash_set_itunes_metadata`), QuickTime/Nero chapter tracks, and embedded JPEG/PNG cover art.
   - **Buildability**: Pure C99 with zero external dependencies, trivial to cross-compile through `build/lsmash.zig`.
   - **Maintenance**: Note that the original `l-smash/l-smash` GitHub repo's `HEAD`/`master` no longer hosts C sources; the actively maintained fork `HomeOfAviSynthPlusEvolution/L-SMASH` preserves the full C99 codebase under ISC.
2. **MP4v2 — Rejected**:
   - Aging C++ codebase with heavier build/portability surface and weaker native ISO BMFF sample-group (`sbgp`/`sgpd`) ergonomics than L-SMASH.
3. **mmtisobmff (used by `qaac` 3.x) — Rejected**:
   - Distributed under the restrictive, non-OSI Fraunhofer FDK MPEG-H license (incompatible with permissive open-source static distribution).

## Deferred / Optional Dependencies

- **TagLib**: Intentionally **deferred**. `libFLAC` (Vorbis comments + `PICTURE`), `dr_wav` (`LIST INFO` / `id3`), and `L-SMASH` (iTunes `ilst` tags) cover all current CLI input/output formats cleanly without pulling in C++ TagLib + zlib. `src/meta/tags.zig` provides the unified `TagSet` seam if additional container formats are added later.
- **Highway / SLEEF**: Intentionally **deferred**. Native Zig `@Vector` + `comptime` LUTs are the baseline; consider Highway or SLEEF only if `zig build bench -Doptimize=ReleaseFast` and assembly inspection prove a concrete hot-spot win.
- **Zimtohrli** (`scripts/eval/`): Development-only Python evaluation dependency managed by `uv` — never linked into `libpomaac` or `pomaac`.
