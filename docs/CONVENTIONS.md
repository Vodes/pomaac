# Development Conventions

## Getting started

Use Zig **0.17.1** and, if you're using a language server, ZLS **0.17.0**. The editor settings are in [zls.json](../zls.json).

Run `zig build fmt` to format your changes and `zig build fmt-check` to check them. The top-level `LICENSE` covers the project, so omit per-file SPDX headers.

## Idiomatic Zig `0.17` Style

- Prefer straightforward, explicit code over clever abstractions or unnecessary comptime gymnastics.
- **C interop**: Zig `0.17` removed `@cImport`. Use `b.addTranslateC(...)` -> `tc.createModule()` -> `mod.addImport(...)` for large C headers (`dr_wav`, `libFLAC`, `L-SMASH`), or small handwritten `extern "c"` declarations for thin shims (`pffft`, `r8brain_shim`).
- **Arrays & vectors**: Use `@splat(val)` (array `**` was removed in Zig `0.17`).
- **Executables**: Use `pub fn main(init: std.process.Init) !void` with `init.gpa`, `init.arena`, `init.io`, and `init.minimal.args`.
- **Explicit error sets & RAII**: Prefer `init` / `deinit` pairs with `errdefer` cleanup on every fallible initialization path.

## Memory and the encode loop

Allocate scratch space up front in `Encoder.init` and release it in `deinit`. Use the caller's allocator for Zig allocations. The C API passes `std.heap.c_allocator` and PFFFT manages its own plans and aligned work buffers.

After initialization, `pushInterleavedF32`, `pushPlanarF32`, `pullPacket`, `flush` and `finishStats` must run without allocating. Put new DSP scratch buffers in `Workspace`, keep FFT and SIMD scratch aligned to 32 bytes and check the hot path with `std.testing.FailingAllocator`. Give concurrent jobs separate scratch space.

## Comparing encodes

When tuning the encoder, compare perceptual quality and bitrate using the [evaluation scripts](TESTING.md). Simplify the math where the measurements show equivalent or better results. Prefer `comptime` for tables you can generate from a formula.

With the same backend and encoder settings, changing the thread count must produce identical packets. Keep reductions in a fixed order so the result doesn't depend on which worker finishes first.

### TVBR quality

For a quality value `q` from 0 to 7, the equivalent qaac setting is `q * 13`. Above 7, use `91 + (q - 7) * 12`. Divide by 127 for the normalized value. The [Windows wrapper](../src/compat/at/root.zig) does the inverse. See the [comparison table](TESTING.md#matching-tvbr-settings) for common settings.

## SIMD and performance

Start with portable `@Vector` kernels in [ops.zig](../src/core/simd/ops.zig). Use `mulAdd` there to avoid software FMA calls on targets without hardware support.

Before adding architecture-specific code or another math library, run `zig build bench -Doptimize=ReleaseFast` and check the generated assembly.

## C ABI Stability (`include/pomaac.h`)

- Prefix all exported C symbols with `pomaac_` and enum/macro constants with `POMAAC_`.
- Use opaque handles (`pomaac_encoder *`), fixed-width `<stdint.h>` types, and initialize `struct_size` via `pomaac_config_init_default`. In `pomaac_status`, zero means success, positive values signal that the encoder needs more input or has reached the end of the stream, and errors are negative.
- Keep `include/pomaac.h` strictly valid C99 (verified by `tests/c_abi_smoke.c` compiled with `-std=c99 -Wall -Wextra -Werror`).
