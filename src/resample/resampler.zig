//! Safe Zig wrapper around `r8brain-free-src` (via `r8brain_shim.cpp`).

const std = @import("std");

const Handle = opaque {};

extern "c" fn pomaac_r8b_create(src_rate: f64, dst_rate: f64, max_in_frames: usize, channels: u8) ?*Handle;
extern "c" fn pomaac_r8b_destroy(r: *Handle) void;
extern "c" fn pomaac_r8b_clear(r: *Handle) void;
extern "c" fn pomaac_r8b_latency_frac(r: *const Handle) f64;
extern "c" fn pomaac_r8b_process_interleaved_f32(
    r: *Handle,
    in_pcm: [*]const f32,
    in_frames: usize,
    out_pcm: [*]f32,
    out_cap_frames: usize,
) i64;

pub const Error = error{
    InitFailed,
    ProcessFailed,
};

pub const Resampler = struct {
    handle: *Handle,
    channels: u8,
    max_in_frames: usize,

    pub fn init(src_rate: u32, dst_rate: u32, max_in_frames: usize, channels: u8) Error!Resampler {
        const handle = pomaac_r8b_create(
            @floatFromInt(src_rate),
            @floatFromInt(dst_rate),
            max_in_frames,
            channels,
        ) orelse return error.InitFailed;
        return .{
            .handle = handle,
            .channels = channels,
            .max_in_frames = max_in_frames,
        };
    }

    pub fn deinit(self: *Resampler) void {
        pomaac_r8b_destroy(self.handle);
        self.* = undefined;
    }

    pub fn reset(self: *Resampler) void {
        pomaac_r8b_clear(self.handle);
    }

    pub fn latencyFrac(self: *const Resampler) f64 {
        return pomaac_r8b_latency_frac(self.handle);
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
        return @intCast(produced);
    }
};

test "r8brain resamples 48kHz stereo stream to 44.1kHz cleanly" {
    var r = try Resampler.init(48000, 44100, 1024, 2);
    defer r.deinit();

    var in_buf: [1024 * 2]f32 = undefined;
    var out_buf: [2048 * 2]f32 = undefined;
    var total_out: usize = 0;

    for (0..8) |block| {
        for (0..1024) |i| {
            const t: f32 = @floatFromInt(block * 1024 + i);
            const s = 0.5 * @sin(2.0 * std.math.pi * 1000.0 * t / 48000.0);
            in_buf[i * 2] = s;
            in_buf[i * 2 + 1] = -s;
        }
        const produced = try r.processInterleavedF32(&in_buf, &out_buf);
        total_out += produced;
    }

    try std.testing.expect(total_out > 4000);
}
