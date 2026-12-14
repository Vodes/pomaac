//! DSP kernel microbenchmarks for `libpomaac`.
//!
//! Run with:
//!   zig build bench -Doptimize=ReleaseFast

const std = @import("std");
const Io = std.Io;
const libpomaac = @import("libpomaac");

fn runBench(
    io_ctx: Io,
    out: *Io.Writer,
    name: []const u8,
    iterations: usize,
    comptime func: anytype,
    args: anytype,
) !void {
    // Warmup
    const warmup = @min(iterations / 10, 500);
    for (0..warmup) |_| {
        @call(.auto, func, args);
    }

    const t0 = Io.Clock.awake.now(io_ctx);
    for (0..iterations) |_| {
        @call(.auto, func, args);
    }
    const t1 = Io.Clock.awake.now(io_ctx);

    const elapsed_ns: f64 = @floatFromInt(t0.durationTo(t1).nanoseconds);
    const ns_per_op = elapsed_ns / @as(f64, @floatFromInt(iterations));
    const ops_per_sec = if (ns_per_op > 0.0) 1.0e9 / ns_per_op else 0.0;

    try out.print(
        "{s:<34} {d:>10.1} ns/op  ({d:>10.0} ops/s, {d} iters)\n",
        .{ name, ns_per_op, ops_per_sec, iterations },
    );
}

fn benchPffftStep(plan: *libpomaac.fft.pffft.Plan, input: []align(32) const f32, output: []align(32) f32) void {
    plan.transformOrdered(input, output, .forward);
    std.mem.doNotOptimizeAway(output[0]);
}

fn benchMulWindowScalar(dst: []f32, src: []const f32, win: []const f32) void {
    libpomaac.simd.ops.mulWindowScalar(dst, src, win);
    std.mem.doNotOptimizeAway(dst[0]);
}

fn benchMulWindowVector(dst: []f32, src: []const f32, win: []const f32) void {
    libpomaac.simd.ops.mulWindowVector(dst, src, win);
    std.mem.doNotOptimizeAway(dst[0]);
}

fn benchDotScalar(a: []const f32, b: []const f32) void {
    std.mem.doNotOptimizeAway(libpomaac.simd.ops.dotProductScalar(a, b));
}

fn benchDotVector(a: []const f32, b: []const f32) void {
    std.mem.doNotOptimizeAway(libpomaac.simd.ops.dotProductVector(a, b));
}

fn benchComplexPowerScalar(dst: []f32, re: []const f32, im: []const f32) void {
    libpomaac.simd.ops.complexPowerScalar(dst, re, im);
    std.mem.doNotOptimizeAway(dst[0]);
}

fn benchComplexPowerVector(dst: []f32, re: []const f32, im: []const f32) void {
    libpomaac.simd.ops.complexPowerVector(dst, re, im);
    std.mem.doNotOptimizeAway(dst[0]);
}

pub fn main(init: std.process.Init) !void {
    const io_ctx = init.io;

    var stdout_buf: [4096]u8 = undefined;
    var stdout_fw: Io.File.Writer = .init(.stdout(), io_ctx, &stdout_buf);
    const out = &stdout_fw.interface;

    const features = libpomaac.simd.dispatch.detectCpuFeatures();
    try out.print(
        "libpomaac {s} DSP microbenchmarks\nCPU SIMD tier: {s} (sse2={}, avx2={}, fma={}, avx512f={}, neon={})\n\n",
        .{
            libpomaac.version_string,
            features.tier.name(),
            features.sse2,
            features.avx2,
            features.fma,
            features.avx512f,
            features.neon,
        },
    );

    // 1. PFFFT 64-pt and 512-pt complex forward transforms
    var fft_plans = try libpomaac.fft.pffft.AacFftPlans.init();
    defer fft_plans.deinit();

    var in64: [64 * 2]f32 align(32) = undefined;
    var out64: [64 * 2]f32 align(32) = undefined;
    for (0..in64.len) |i| in64[i] = @sin(@as(f32, @floatFromInt(i)) * 0.17);

    var in512: [512 * 2]f32 align(32) = undefined;
    var out512: [512 * 2]f32 align(32) = undefined;
    for (0..in512.len) |i| in512[i] = @sin(@as(f32, @floatFromInt(i)) * 0.13);

    try runBench(io_ctx, out, "pffft complex-64 forward", 200_000, benchPffftStep, .{ &fft_plans.complex_64, &in64, &out64 });
    try runBench(io_ctx, out, "pffft complex-512 forward", 50_000, benchPffftStep, .{ &fft_plans.complex_512, &in512, &out512 });

    // 2. Portable @Vector vs scalar DSP kernels (1024-sample AAC frame size)
    var src: [1024]f32 align(32) = undefined;
    var win: [1024]f32 align(32) = undefined;
    var im: [1024]f32 align(32) = undefined;
    var dst: [1024]f32 align(32) = undefined;
    for (0..1024) |i| {
        const x: f32 = @floatFromInt(i);
        src[i] = @sin(x * 0.05);
        win[i] = @cos(x * 0.03);
        im[i] = @sin(x * 0.11 + 0.4);
    }

    try runBench(io_ctx, out, "mulWindow (1024) scalar", 200_000, benchMulWindowScalar, .{ &dst, &src, &win });
    try runBench(io_ctx, out, "mulWindow (1024) @Vector(8)", 200_000, benchMulWindowVector, .{ &dst, &src, &win });

    try runBench(io_ctx, out, "dotProduct (1024) scalar", 200_000, benchDotScalar, .{ &src, &win });
    try runBench(io_ctx, out, "dotProduct (1024) @Vector(8)", 200_000, benchDotVector, .{ &src, &win });

    try runBench(io_ctx, out, "complexPower (1024) scalar", 200_000, benchComplexPowerScalar, .{ &dst, &src, &im });
    try runBench(io_ctx, out, "complexPower (1024) @Vector(8)", 200_000, benchComplexPowerVector, .{ &dst, &src, &im });

    try out.flush();
}
