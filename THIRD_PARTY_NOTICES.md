# Third-Party Notices

`pomaac` and `libpomaac` are licensed under the **Mozilla Public License 2.0** (`LICENSE`).
All upstream C/C++ dependencies are fetched via `build.zig.zon` at pinned commits/tags and compiled directly through the Zig toolchain. Verbatim upstream license texts are preserved in `third_party/LICENSES/`.

| Dependency | Scope | Upstream Repository | Pinned Revision | Zig Package Hash | License | License File |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **PFFFT** | `libpomaac` core (eager) | `https://github.com/marton78/pffft` | `4d219e1fa29609b74b6026aa41b902b91d67db1c` | `N-V-__8AAAn_OwA3fINpm-6Sp6fgw_YKjo6EBAExhQESmE2W` | BSD-like (FFTPACKv5 / Julien Pommier) | [`third_party/LICENSES/PFFFT-LICENSE.txt`](third_party/LICENSES/PFFFT-LICENSE.txt) |
| **dr_libs (`dr_wav`)** | `pomaac` CLI (lazy) | `https://github.com/mackron/dr_libs` | `dfbebc36e7a17a0f9511798c1bd77d96f0e74413` | `N-V-__8AAOM1GwBuN-Hmn39XgJrgp7gWL2F7pQKt-UnM-7OJ` | Public Domain / MIT-0 | [`third_party/LICENSES/DR_LIBS-LICENSE.txt`](third_party/LICENSES/DR_LIBS-LICENSE.txt) |
| **libFLAC** (library only) | `pomaac` CLI (lazy) | `https://github.com/xiph/flac` | Tag `1.5.0` | `N-V-__8AAOSLRQBlGP8iTgRYpJ2vCPXEyIAWRnTfa1C5E2of` | BSD-3-Clause (`COPYING.Xiph`) | [`third_party/LICENSES/FLAC-COPYING.Xiph.txt`](third_party/LICENSES/FLAC-COPYING.Xiph.txt) |
| **r8brain-free-src** | `pomaac` CLI and Windows `CoreAudioToolbox.dll` (lazy) | `https://github.com/avaneev/r8brain-free-src` | `5792291ad66b04e87fd61a3d92606214632c6cfc` | `N-V-__8AAAsfPgF2HcXS0bqAw-WRdymwyBpMNVe4a3EiMDax` | MIT | [`third_party/LICENSES/R8BRAIN-LICENSE.txt`](third_party/LICENSES/R8BRAIN-LICENSE.txt) |
| **L-SMASH** | `pomaac` CLI (lazy) | `https://github.com/HomeOfAviSynthPlusEvolution/L-SMASH` | `ea3a59b7e075673ed3a4caaaeadc7d6d9f1f94e4` | `N-V-__8AAFqSLABlECBqis8NIiojW6f9HTxnC6ySE5BNovrv` | ISC | [`third_party/LICENSES/LSMASH-LICENSE.txt`](third_party/LICENSES/LSMASH-LICENSE.txt) |
| **obuparse** | `pomaac` CLI (lazy, L-SMASH dep) | `https://github.com/HomeOfAviSynthPlusEvolution/obuparse` | `76a68d2c36c8e70d8b248c124677e3b39856e438` | `N-V-__8AAHKfAgCyJk_NmqhcGBxgvXQzZVz_4qMYIedPAKo0` | ISC | [`third_party/LICENSES/OBUPARSE-LICENSE.txt`](third_party/LICENSES/OBUPARSE-LICENSE.txt) |
| **zig-clap** | `pomaac` CLI (lazy) | `https://github.com/Hejsil/zig-clap` | Tag `0.13.0` | `clap-0.13.0-oBajB4XpAQDFFwkiIozDJLhwuw9fNbXmKCDt9auWzzWr` | MIT | [`third_party/LICENSES/ZIG_CLAP-LICENSE.txt`](third_party/LICENSES/ZIG_CLAP-LICENSE.txt) |

## Licensing Notes

- **`xiph/flac`**: Only the BSD-3-Clause `src/libFLAC` library sources (plus `src/share/win_utf8_io/win_utf8_io.c` on Windows) are compiled in `build/flac.zig`, with `OGG_FOUND=0`. No GPL-licensed FLAC CLI/plugin sources are built or linked.
- **No FFmpeg**: FFmpeg is not linked or bundled anywhere in `libpomaac` or `pomaac`.
- **Evaluation Harness**: `scripts/eval/` is a standalone development-only Python environment managed by `uv` (`numpy`, `scipy`, `soundfile`, optional `zimtohrli`) and is never linked into any distributed binary.
