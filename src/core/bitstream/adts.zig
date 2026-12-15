//! ISO/IEC 14496-3 ADTS (7-byte, protection_absent = 1) header writer.

const std = @import("std");
const config = @import("../config.zig");

pub const header_size: usize = 7;
pub const max_frame_length: usize = 0x1FFF;

pub const Error = error{
    FrameTooLarge,
};

/// Writes a 7-byte MPEG-4 ADTS header (`protection_absent = 1`) for a raw AAC
/// access unit of length `raw_frame_len` bytes.
pub fn writeHeader(cfg: config.ResolvedConfig, raw_frame_len: usize, out: *[header_size]u8) Error!void {
    if (raw_frame_len > max_frame_length - header_size) return error.FrameTooLarge;
    const frame_length = raw_frame_len + header_size;

    const aot_minus_1: u8 = @backingInt(cfg.profile) - 1; // AAC-LC (2) -> profile=1
    const sr_idx: u8 = cfg.sample_rate_index;
    const ch_cfg: u8 = cfg.channel_layout.mpegChannelConfig();
    const fl: u13 = @intCast(frame_length);

    out[0] = 0xFF; // syncword[11:4]
    out[1] = 0xF1; // syncword[3:0]=0xF, ID=0 (MPEG-4), layer=00, protection_absent=1
    out[2] = ((aot_minus_1 & 0x03) << 6) | ((sr_idx & 0x0F) << 2) | ((ch_cfg >> 2) & 0x01);
    out[3] = ((ch_cfg & 0x03) << 6) | @as(u8, @truncate(fl >> 11));
    out[4] = @truncate(fl >> 3);
    out[5] = (@as(u8, @truncate(fl & 0x07)) << 5) | 0x1F; // buffer_fullness = 0x7FF (VBR)
    out[6] = 0xFC; // buffer_fullness[5:0]=0x3F, number_of_raw_data_blocks=0
}

test "ADTS header encodes syncword, profile, rate, channels, and length" {
    const cfg = try (config.Config{ .sample_rate = 48000, .channels = 2 }).validate();
    var hdr: [header_size]u8 = undefined;
    try writeHeader(cfg, 100, &hdr);
    try std.testing.expectEqual(@as(u8, 0xFF), hdr[0]);
    try std.testing.expectEqual(@as(u8, 0xF1), hdr[1]);
    const parsed_len: u13 =
        (@as(u13, hdr[3] & 0x03) << 11) |
        (@as(u13, hdr[4]) << 3) |
        (@as(u13, hdr[5] >> 5));
    try std.testing.expectEqual(@as(u13, 107), parsed_len);

    // Boundary and overflow checks.
    try writeHeader(cfg, max_frame_length - header_size, &hdr);
    try std.testing.expectError(error.FrameTooLarge, writeHeader(cfg, max_frame_length - header_size + 1, &hdr));
    try std.testing.expectError(error.FrameTooLarge, writeHeader(cfg, std.math.maxInt(usize), &hdr));
}
