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

fn benchEncodeThroughput(
    allocator: std.mem.Allocator,
    io_ctx: Io,
    out: *Io.Writer,
    name: []const u8,
    cfg: libpomaac.Config,
    num_frames: usize,
) !void {
    var enc = try libpomaac.Encoder.init(allocator, cfg);
    defer enc.deinit();

    // Synthesize a realistic multi-tone + broadband PCM frame (1024 frames × channels).
    const ch: usize = cfg.channels;
    const pcm = try allocator.alloc(f32, 1024 * ch);
    defer allocator.free(pcm);
    var rng = std.Random.DefaultPrng.init(0x504f4d414143);
    const rand = rng.random();
    for (0..1024) |i| {
        const t: f32 = @as(f32, @floatFromInt(i)) / 48000.0;
        const base = 0.25 * @sin(2.0 * std.math.pi * 440.0 * t) +
            0.15 * @sin(2.0 * std.math.pi * 1760.0 * t) +
            0.10 * @sin(2.0 * std.math.pi * 6200.0 * t);
        const side = 0.08 * @cos(2.0 * std.math.pi * 980.0 * t);
        for (0..ch) |c| {
            const sign: f32 = if ((c & 1) == 0) 1.0 else -1.0;
            const noise = 0.06 * (rand.float(f32) * 2.0 - 1.0);
            pcm[i * ch + c] = base + sign * side + noise;
        }
    }

    const pkt_buf = try allocator.alloc(u8, enc.streamInfo().max_packet_bytes);
    defer allocator.free(pkt_buf);
    // Warmup 32 frames.
    for (0..32) |_| {
        _ = try enc.pushInterleavedF32(pcm);
        while (true) {
            switch (try enc.pullPacket(pkt_buf)) {
                .packet => |p| std.mem.doNotOptimizeAway(p.bytes.len),
                .need_more_input, .end_of_stream => break,
            }
        }
    }

    const t0 = Io.Clock.awake.now(io_ctx);
    var total_bytes: usize = 0;
    var coded_packets: usize = 0;
    for (0..num_frames) |_| {
        _ = try enc.pushInterleavedF32(pcm);
        while (true) {
            switch (try enc.pullPacket(pkt_buf)) {
                .packet => |p| {
                    total_bytes += p.bytes.len;
                    coded_packets += 1;
                },
                .need_more_input, .end_of_stream => break,
            }
        }
    }
    const t1 = Io.Clock.awake.now(io_ctx);

    const elapsed_ns: f64 = @floatFromInt(t0.durationTo(t1).nanoseconds);
    const us_per_frame = (elapsed_ns / 1000.0) / @as(f64, @floatFromInt(@max(coded_packets, 1)));
    const audio_sec = @as(f64, @floatFromInt(coded_packets * 1024)) / 48000.0;
    const elapsed_sec = elapsed_ns / 1.0e9;
    const realtime_x = if (elapsed_sec > 0.0) audio_sec / elapsed_sec else 0.0;
    const kbps = if (audio_sec > 0.0) (@as(f64, @floatFromInt(total_bytes * 8)) / 1000.0) / audio_sec else 0.0;

    try out.print(
        "{s:<34} {d:>10.1} us/frm ({d:>6.1}x realtime, {d:.1} kbps, {d} frames)\n",
        .{ name, us_per_frame, realtime_x, kbps, coded_packets },
    );
}

pub fn main(init: std.process.Init) !void {
    const io_ctx = init.io;
    const allocator = init.gpa;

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

    // 3. End-to-end 48 kHz stereo AAC-LC encoder throughput (1000 frames ≈ 21.3 s audio)
    try out.print("\n", .{});
    try benchEncodeThroughput(allocator, io_ctx, out, "encode 48k stereo TVBR 7.0", .{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .tvbr,
        .vbr_quality = 7.0,
    }, 1000);
    try benchEncodeThroughput(allocator, io_ctx, out, "encode 48k stereo TVBR 7.0 (fast)", .{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .tvbr,
        .vbr_quality = 7.0,
        .fast = true,
    }, 1000);
    try benchEncodeThroughput(allocator, io_ctx, out, "encode 48k stereo CBR 128", .{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .cbr,
        .bitrate_bps = 128_000,
    }, 1000);
    try benchEncodeThroughput(allocator, io_ctx, out, "encode 48k stereo CBR 128 (fast)", .{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .cbr,
        .bitrate_bps = 128_000,
        .fast = true,
    }, 1000);
    try benchEncodeThroughput(allocator, io_ctx, out, "encode 48k 5.1 TVBR 7.0 (1T)", .{
        .sample_rate = 48000,
        .channels = 6,
        .bitrate_mode = .tvbr,
        .vbr_quality = 7.0,
        .threads = 1,
    }, 1000);
    try benchEncodeThroughput(allocator, io_ctx, out, "encode 48k 5.1 TVBR 7.0 (auto)", .{
        .sample_rate = 48000,
        .channels = 6,
        .bitrate_mode = .tvbr,
        .vbr_quality = 7.0,
        .threads = 0,
    }, 1000);
    try benchEncodeThroughput(allocator, io_ctx, out, "encode 48k 5.1 CBR 384 (1T)", .{
        .sample_rate = 48000,
        .channels = 6,
        .bitrate_mode = .cbr,
        .bitrate_bps = 384_000,
        .threads = 1,
    }, 1000);
    try benchEncodeThroughput(allocator, io_ctx, out, "encode 48k 5.1 CBR 384 (auto)", .{
        .sample_rate = 48000,
        .channels = 6,
        .bitrate_mode = .cbr,
        .bitrate_bps = 384_000,
        .threads = 0,
    }, 1000);
    try benchEncodeThroughput(allocator, io_ctx, out, "encode 48k 7.1 TVBR 7.0 (1T)", .{
        .sample_rate = 48000,
        .channels = 8,
        .bitrate_mode = .tvbr,
        .vbr_quality = 7.0,
        .threads = 1,
    }, 1000);
    try benchEncodeThroughput(allocator, io_ctx, out, "encode 48k 7.1 TVBR 7.0 (auto)", .{
        .sample_rate = 48000,
        .channels = 8,
        .bitrate_mode = .tvbr,
        .vbr_quality = 7.0,
        .threads = 0,
    }, 1000);

    try out.flush();
}
