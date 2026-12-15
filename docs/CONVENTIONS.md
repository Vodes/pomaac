# Development Conventions

## Toolchain & Formatting

- **Zig**: Pinned to **`0.17.1`** (`build.zig.zon` `.minimum_zig_version = "0.17.1"`).
- **ZLS**: **`0.17.0`**, configured via `zls.json`.
- **Formatting**: Enforced with `zig build fmt-check` (`zig fmt --check`). Run `zig build fmt` before validating. Never hand-format against `zig fmt`.
- **Licensing**: Repository-wide MPL-2.0 is declared in the top-level `LICENSE` file; do not add per-file SPDX header boilerplate.

## Idiomatic Zig `0.17` Style

- Prefer straightforward, explicit code over clever abstractions or unnecessary comptime gymnastics.
- **C interop**: Zig `0.17` removed `@cImport`. Use `b.addTranslateC(...)` -> `tc.createModule()` -> `mod.addImport(...)` for large C headers (`dr_wav`, `libFLAC`, `L-SMASH`), or small handwritten `extern "c"` declarations for thin shims (`pffft`, `r8brain_shim`).
- **Arrays & vectors**: Use `@splat(val)` (array `**` was removed in Zig `0.17`).
- **Executables**: Use `pub fn main(init: std.process.Init) !void` with `init.gpa`, `init.arena`, `init.io`, and `init.minimal.args`.
- **Explicit error sets & RAII**: Prefer `init` / `deinit` pairs with `errdefer` cleanup on every fallible initialization path.

## Allocator & Hot-Path Discipline

- `libpomaac` never uses hidden global allocators. All heap memory is owned via the `std.mem.Allocator` passed to `Encoder.init` (or `std.heap.c_allocator` behind the C ABI).
- **Zero hot-path allocations**: Once `Encoder.init` succeeds, `pushPcm*`, `pullPacket`, and `finish` must allocate **0 bytes**. Every new DSP stage must place its scratch buffers inside `Encoder`'s pre-allocated `Workspace`, verified by a `std.testing.FailingAllocator` unit test.
- Align FFT and SIMD-critical scratch buffers to **32 bytes** (`align(32)`).

## Numerical & Perceptual Contract

- **Perceptual quality over bit-exact cloning**:
  - `pomaac` draws heavy inspiration from how Apple's AAC encoder behaves perceptually (masking curves, tonality cues, rate-control heuristics, and TVBR quality scaling), alongside select techniques from Opus, Exhale, and NMR Viterbi trellis quantization.
  - Write clean, idiomatic Zig floating-point math rather than chasing bit-exact parity with any third-party binary (no platform CRT math workarounds, artificial FMA splitting, heap-alignment quirks, or opaque struct offsets).
  - Simplify psychoacoustic formulas and lookup tables wherever perceptual metrics (`Zimtohrli`, Bark LSD, SegSNR, bitrate) remain equivalent or better.
  - Prefer `comptime` table generation over large hand-maintained static blobs when formulas are deterministic and exact.
- **TVBR quality scale (`0.0..10.0`)**:
  - `libpomaac` and the `pomaac` CLI use a continuous `f32` TVBR quality scale from `0.0` to `10.0` (default **`7.0`**), mapped piecewise-linearly onto the normalized `0..127` CoreAudio / `qaac -V` scale (`<= 7.0 ? q * 13 : 91 + (q - 7) * 12`, divided by `127`).
  - Key anchor equivalences: **`7.0` = `91` (default)**, **`10.0` = `127` (max)**, `5.0` = `65`, `0.0` = `0`. When comparing against Apple/`qaac` `-V` settings, pair `--vbr 7.0` with `-V 91` and `--vbr 10.0` with `-V 127`. The Windows compat DLL (`src/compat/at/root.zig`) applies the exact inverse mapping for `0..127`.

## SIMD & Performance Policy

- Start with portable `@Vector` kernels in `src/core/simd/ops.zig` wired through `src/core/simd/dispatch.zig`.
- Benchmark kernels with `zig build bench -Doptimize=ReleaseFast` and inspect generated assembly (`objdump` / LLVM disasm) **before** introducing target-specific SIMD paths or evaluating external libraries (Highway, SLEEF).

## C ABI Stability (`include/pomaac.h`)

- Prefix all exported C symbols with `pomaac_` and enum/macro constants with `POMAAC_`.
- Use opaque handles (`pomaac_encoder *`), fixed-width `<stdint.h>` types, explicit struct versioning/sizing (`pomaac_config_init_default`), and negative integer status codes (`pomaac_status_t`).
- Keep `include/pomaac.h` strictly valid C99 (verified by `tests/c_abi_smoke.c` compiled with `-std=c99 -Wall -Wextra -Werror`).
