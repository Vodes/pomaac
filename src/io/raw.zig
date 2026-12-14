//! Raw interleaved little-endian float32/int16 PCM stream reader.

const std = @import("std");

pub const SampleFormat = enum {
    f32_le,
    i16_le,
};

pub const RawFormat = struct {
    sample_rate: u32 = 48000,
    channels: u16 = 2,
    sample_format: SampleFormat = .f32_le,
};

pub fn convertI16LeToF32(src_bytes: []const u8, dst: []f32) usize {
    const sample_count = @min(src_bytes.len / 2, dst.len);
    const inv: f32 = 1.0 / 32768.0;
    for (0..sample_count) |i| {
        const s = std.mem.readInt(i16, src_bytes[i * 2 ..][0..2], .little);
        dst[i] = @as(f32, @floatFromInt(s)) * inv;
    }
    return sample_count;
}

test "raw PCM i16 little-endian conversion normalizes accurately" {
    var bytes: [4]u8 = undefined;
    std.mem.writeInt(i16, bytes[0..2], 16384, .little);
    std.mem.writeInt(i16, bytes[2..4], -32768, .little);
    var out: [2]f32 = undefined;
    try std.testing.expectEqual(@as(usize, 2), convertI16LeToF32(&bytes, &out));
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), out[1], 1e-6);
}
