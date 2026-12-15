//! Safe Zig wrapper around `r8brain-free-src` (via `r8brain_shim.cpp`).

const std = @import("std");

const Handle = opaque {};

extern "c" fn pomaac_r8b_create(src_rate: f64, dst_rate: f64, max_in_frames: usize, channels: u8) ?*Handle;
extern "c" fn pomaac_r8b_destroy(r: *Handle) void;
extern "c" fn pomaac_r8b_clear(r: *Handle) void;
extern "c" fn pomaac_r8b_latency_frac(r: *const Handle) f64;
extern "c" fn pomaac_r8b_latency_samples(r: *const Handle) usize;
extern "c" fn pomaac_r8b_in_len_before_out_start(r: *const Handle) usize;
extern "c" fn pomaac_r8b_max_out_frames(r: *const Handle, in_frames: usize) usize;
extern "c" fn pomaac_r8b_process_interleaved_f32(
    r: *Handle,
    in_pcm: [*]const f32,
    in_frames: usize,
    out_pcm: [*]f32,
    out_cap_frames: usize,
) i64;
extern "c" fn pomaac_r8b_process_zeros_interleaved_f32(
    r: *Handle,
    zero_in_frames: usize,
    out_pcm: [*]f32,
    out_cap_frames: usize,
) i64;

pub const Error = error{
    InitFailed,
    ProcessFailed,
};

pub const Resampler = struct {
    handle: *Handle,
    src_rate: u32,
    src_rate_f64: f64,
    dst_rate: u32,
    channels: u8,
    max_in_frames: usize,
    total_in_frames: u64 = 0,
    total_out_frames: u64 = 0,
    initial_skip_remaining: u64 = 0,

    pub fn init(src_rate: u32, dst_rate: u32, max_in_frames: usize, channels: u8) Error!Resampler {
        const src_f64: f64 = @floatFromInt(src_rate);
        const handle = pomaac_r8b_create(
            src_f64,
            @floatFromInt(dst_rate),
            max_in_frames,
            channels,
        ) orelse return error.InitFailed;
        return .{
            .handle = handle,
            .src_rate = src_rate,
            .src_rate_f64 = src_f64,
            .dst_rate = dst_rate,
            .channels = channels,
            .max_in_frames = max_in_frames,
            .initial_skip_remaining = pomaac_r8b_latency_samples(handle),
        };
    }

    pub fn initF64(src_rate: f64, dst_rate: u32, max_in_frames: usize, channels: u8) Error!Resampler {
        if (!std.math.isFinite(src_rate) or src_rate <= 0.0 or dst_rate == 0) return error.InitFailed;
        const rounded = @round(src_rate);
        if (@abs(src_rate - rounded) <= 1e-6 and rounded >= 1.0 and rounded <= @as(f64, std.math.maxInt(u32))) {
            return init(@intFromFloat(rounded), dst_rate, max_in_frames, channels);
        }
        const handle = pomaac_r8b_create(
            src_rate,
            @floatFromInt(dst_rate),
            max_in_frames,
            channels,
        ) orelse return error.InitFailed;
        return .{
            .handle = handle,
            .src_rate = 0,
            .src_rate_f64 = src_rate,
            .dst_rate = dst_rate,
            .channels = channels,
            .max_in_frames = max_in_frames,
            .initial_skip_remaining = pomaac_r8b_latency_samples(handle),
        };
    }

    pub fn deinit(self: *Resampler) void {
        pomaac_r8b_destroy(self.handle);
        self.* = undefined;
    }

    pub fn reset(self: *Resampler) void {
        pomaac_r8b_clear(self.handle);
        self.total_in_frames = 0;
        self.total_out_frames = 0;
        self.initial_skip_remaining = pomaac_r8b_latency_samples(self.handle);
    }

    pub fn latencyFrac(self: *const Resampler) f64 {
        return pomaac_r8b_latency_frac(self.handle);
    }

    /// Output-rate integer latency reported by `r8brain` (`0` for `CDSPResampler24`,
    /// which consumes its own integer filter priming delay internally).
    pub fn latencySamples(self: *const Resampler) usize {
        return pomaac_r8b_latency_samples(self.handle);
    }

    /// Number of input-rate samples consumed before output sample 0 is emitted.
    pub fn inLenBeforeOutStart(self: *const Resampler) usize {
        return pomaac_r8b_in_len_before_out_start(self.handle);
    }

    /// Upper bound on output frames produced for a single call with up to `in_frames` input frames.
    pub fn maxOutFrames(self: *const Resampler, in_frames: usize) usize {
        return pomaac_r8b_max_out_frames(self.handle, in_frames);
    }

    /// Exact rounded expected total output frame count for `in_frames` at `src_rate -> dst_rate`.
    pub fn expectedOutFramesFor(in_frames: u64, src_rate: u32, dst_rate: u32) u64 {
        if (in_frames == 0 or src_rate == 0 or dst_rate == 0) return 0;
        if (src_rate == dst_rate) return in_frames;
        const num: u128 = @as(u128, in_frames) * @as(u128, dst_rate) + @as(u128, src_rate) / 2;
        return @intCast(num / @as(u128, src_rate));
    }

    /// Expected total output frame count for all input frames processed so far.
    pub fn expectedOutFrames(self: *const Resampler) u64 {
        if (self.src_rate != 0) {
            return expectedOutFramesFor(self.total_in_frames, self.src_rate, self.dst_rate);
        }
        if (self.total_in_frames == 0 or self.src_rate_f64 <= 0.0 or self.dst_rate == 0) return 0;
        const expected = @round(@as(f64, @floatFromInt(self.total_in_frames)) * @as(f64, @floatFromInt(self.dst_rate)) / self.src_rate_f64);
        return if (expected > 0.0 and std.math.isFinite(expected)) @intFromFloat(expected) else 0;
    }

    fn applyInitialSkip(self: *Resampler, out_pcm: []f32, produced: usize) usize {
        if (self.initial_skip_remaining == 0 or produced == 0) return produced;
        const skip: usize = @intCast(@min(self.initial_skip_remaining, @as(u64, produced)));
        self.initial_skip_remaining -= skip;
        const kept = produced - skip;
        if (kept > 0 and skip > 0) {
            const ch: usize = self.channels;
            std.mem.copyForwards(f32, out_pcm[0 .. kept * ch], out_pcm[skip * ch .. produced * ch]);
        }
        return kept;
    }

    pub fn processInterleavedF32(self: *Resampler, in_pcm: []const f32, out_pcm: []f32) Error!usize {
        const ch: usize = self.channels;
        if (in_pcm.len % ch != 0 or out_pcm.len % ch != 0) return error.ProcessFailed;
        const in_frames = in_pcm.len / ch;
        const out_cap = out_pcm.len / ch;
        const produced = pomaac_r8b_process_interleaved_f32(
            self.handle,
            in_pcm.ptr,
            in_frames,
            out_pcm.ptr,
            out_cap,
        );
        if (produced < 0) return error.ProcessFailed;
        self.total_in_frames += in_frames;
        const emitted = self.applyInitialSkip(out_pcm, @intCast(produced));
        self.total_out_frames += emitted;
        return emitted;
    }

    /// Feeds zero-padding chunks at EOF to flush the resampler's internal filter tail
    /// until `total_out_frames == expectedOutFrames()`. Call repeatedly until it returns `0`.
    /// `out_pcm` must hold at least `maxOutFrames(max_in_frames) * channels` floats.
    pub fn drainInterleavedF32(self: *Resampler, out_pcm: []f32) Error!usize {
        const ch: usize = self.channels;
        if (out_pcm.len % ch != 0) return error.ProcessFailed;
        const target = self.expectedOutFrames();
        if (self.total_out_frames >= target) return 0;

        const out_cap = out_pcm.len / ch;
        if (out_cap == 0) return error.ProcessFailed;

        const remaining = target - self.total_out_frames;
        const src_ceil_u64: u64 = if (self.src_rate != 0)
            self.src_rate
        else
            @intFromFloat(@ceil(self.src_rate_f64));
        const ratio_ceil: usize = @intCast((src_ceil_u64 + @as(u64, self.dst_rate) - 1) / @as(u64, self.dst_rate));
        const priming_chunks: usize = (self.inLenBeforeOutStart() + self.max_in_frames - 1) / self.max_in_frames;
        const max_empty_iters: usize = priming_chunks + ratio_ceil + 16;

        var empty_iters: usize = 0;
        while (empty_iters < max_empty_iters) {
            const produced = pomaac_r8b_process_zeros_interleaved_f32(
                self.handle,
                self.max_in_frames,
                out_pcm.ptr,
                out_cap,
            );
            if (produced < 0) return error.ProcessFailed;
            const after_skip = self.applyInitialSkip(out_pcm, @intCast(produced));
            if (after_skip > 0) {
                const take: usize = @intCast(@min(@as(u64, after_skip), remaining));
                self.total_out_frames += take;
                return take;
            }
            empty_iters += 1;
        }
        return error.ProcessFailed;
    }
};

test "r8brain resamples 48kHz stereo stream to 44.1kHz cleanly" {
    var r = try Resampler.init(48000, 44100, 1024, 2);
    defer r.deinit();

    var in_buf: [1024 * 2]f32 = undefined;
    const out_cap = r.maxOutFrames(1024);
    const out_buf = try std.testing.allocator.alloc(f32, out_cap * 2);
    defer std.testing.allocator.free(out_buf);
    var total_out: u64 = 0;

    for (0..8) |block| {
        for (0..1024) |i| {
            const t: f32 = @floatFromInt(block * 1024 + i);
            const s = 0.5 * @sin(2.0 * std.math.pi * 1000.0 * t / 48000.0);
            in_buf[i * 2] = s;
            in_buf[i * 2 + 1] = -s;
        }
        const produced = try r.processInterleavedF32(&in_buf, out_buf);
        total_out += produced;
    }
    while (true) {
        const drained = try r.drainInterleavedF32(out_buf);
        if (drained == 0) break;
        total_out += drained;
    }

    try std.testing.expectEqual(Resampler.expectedOutFramesFor(8 * 1024, 48000, 44100), total_out);
}

test "r8brain upsamples 8kHz to 48kHz (6x) with dynamic buffer sizing and exact tail drain" {
    const alloc = std.testing.allocator;
    const chunk_frames: usize = 1024;
    const channels: usize = 2;

    var r = try Resampler.init(8000, 48000, chunk_frames, channels);
    defer r.deinit();

    const max_out = r.maxOutFrames(chunk_frames);
    try std.testing.expect(max_out >= chunk_frames * 6);
    try std.testing.expect(r.inLenBeforeOutStart() > 0);

    var in_buf: [chunk_frames * channels]f32 = undefined;
    const out_buf = try alloc.alloc(f32, max_out * channels);
    defer alloc.free(out_buf);

    const total_in: u64 = 4 * chunk_frames + 123;
    var fed: u64 = 0;
    var total_out: u64 = 0;
    var energy: f64 = 0.0;

    while (fed < total_in) {
        const n: usize = @intCast(@min(@as(u64, chunk_frames), total_in - fed));
        for (0..n) |i| {
            const t: f32 = @floatFromInt(fed + @as(u64, i));
            const s = 0.5 * @sin(2.0 * std.math.pi * 1000.0 * t / 8000.0);
            in_buf[i * 2] = s;
            in_buf[i * 2 + 1] = -s;
        }
        const produced = try r.processInterleavedF32(in_buf[0 .. n * channels], out_buf);
        for (out_buf[0 .. produced * channels]) |sample| {
            energy += @as(f64, sample) * @as(f64, sample);
        }
        total_out += produced;
        fed += n;
    }

    while (true) {
        const drained = try r.drainInterleavedF32(out_buf);
        if (drained == 0) break;
        for (out_buf[0 .. drained * channels]) |sample| {
            energy += @as(f64, sample) * @as(f64, sample);
        }
        total_out += drained;
    }

    try std.testing.expectEqual(total_in * 6, total_out);
    try std.testing.expectEqual(r.expectedOutFrames(), total_out);
    try std.testing.expect(energy > 100.0);
}

test "r8brain resamples 44.1kHz to 48kHz with exact tail drain including short clips" {
    const alloc = std.testing.allocator;
    const chunk_frames: usize = 1024;
    const channels: usize = 2;

    var r = try Resampler.init(44100, 48000, chunk_frames, channels);
    defer r.deinit();

    const max_out = r.maxOutFrames(chunk_frames);
    const out_buf = try alloc.alloc(f32, max_out * channels);
    defer alloc.free(out_buf);

    // 1. Multi-block stream
    var in_buf: [chunk_frames * channels]f32 = undefined;
    const stream_in: u64 = 10_000;
    var fed: u64 = 0;
    var total_out: u64 = 0;
    while (fed < stream_in) {
        const n: usize = @intCast(@min(@as(u64, chunk_frames), stream_in - fed));
        for (0..n) |i| {
            const t: f32 = @floatFromInt(fed + @as(u64, i));
            const s = 0.25 * @sin(2.0 * std.math.pi * 440.0 * t / 44100.0);
            in_buf[i * 2] = s;
            in_buf[i * 2 + 1] = s;
        }
        total_out += try r.processInterleavedF32(in_buf[0 .. n * channels], out_buf);
        fed += n;
    }
    while (true) {
        const drained = try r.drainInterleavedF32(out_buf);
        if (drained == 0) break;
        total_out += drained;
    }
    try std.testing.expectEqual(Resampler.expectedOutFramesFor(stream_in, 44100, 48000), total_out);

    // 2. Short clip shorter than filter priming length (all output emitted during drain)
    r.reset();
    const short_in: usize = 256;
    @memset(in_buf[0 .. short_in * channels], 0.25);
    var short_out: u64 = try r.processInterleavedF32(in_buf[0 .. short_in * channels], out_buf);
    while (true) {
        const drained = try r.drainInterleavedF32(out_buf);
        if (drained == 0) break;
        short_out += drained;
    }
    try std.testing.expectEqual(Resampler.expectedOutFramesFor(short_in, 44100, 48000), short_out);
}
