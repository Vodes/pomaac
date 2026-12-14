//! Unified audio input layer (`dr_wav`, `libFLAC`, raw PCM).

const std = @import("std");
const meta = @import("meta");

pub const wav = @import("wav.zig");
pub const flac = @import("flac.zig");
pub const raw = @import("raw.zig");

pub const SourceInfo = struct {
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
    total_frames: ?u64,
    format_name: []const u8,
};

pub const AudioSource = union(enum) {
    wav_file: wav.WavReader,
    flac_file: flac.FlacReader,

    pub fn openPath(allocator: std.mem.Allocator, path_z: [:0]const u8, tags: *meta.TagSet) !AudioSource {
        const path: []const u8 = path_z;
        if (std.ascii.endsWithIgnoreCase(path, ".flac")) {
            return .{ .flac_file = try flac.FlacReader.openFile(allocator, path_z, tags) };
        }
        return .{ .wav_file = try wav.WavReader.openFile(allocator, path_z) };
    }

    pub fn deinit(self: *AudioSource) void {
        switch (self.*) {
            .wav_file => |*r| r.deinit(),
            .flac_file => |*r| r.deinit(),
        }
    }

    pub fn info(self: *const AudioSource) SourceInfo {
        return switch (self.*) {
            .wav_file => |*r| blk: {
                const i = r.info();
                break :blk .{
                    .sample_rate = i.sample_rate,
                    .channels = i.channels,
                    .bits_per_sample = i.bits_per_sample,
                    .total_frames = if (i.total_pcm_frame_count > 0) i.total_pcm_frame_count else null,
                    .format_name = "WAV/RF64/W64",
                };
            },
            .flac_file => |*r| blk: {
                const i = r.info();
                break :blk .{
                    .sample_rate = i.sample_rate,
                    .channels = i.channels,
                    .bits_per_sample = i.bits_per_sample,
                    .total_frames = if (i.total_samples > 0) i.total_samples else null,
                    .format_name = "FLAC",
                };
            },
        };
    }

    pub fn readFramesF32(self: *AudioSource, out_interleaved: []f32) !usize {
        return switch (self.*) {
            .wav_file => |*r| r.readFramesF32(out_interleaved),
            .flac_file => |*r| try r.readFramesF32(out_interleaved),
        };
    }
};

test {
    std.testing.refAllDecls(@This());
    _ = wav;
    _ = flac;
    _ = raw;
}
