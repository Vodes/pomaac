//! ISO/IEC 14496-3 AudioSpecificConfig (ASC) encoder with future SBR seam.

const std = @import("std");
const config = @import("../config.zig");
const writer = @import("writer.zig");

pub const max_asc_bytes: usize = 16;

/// Writes ISO/IEC 14496-3 AudioSpecificConfig into `out_buf` and returns the slice.
pub fn writeAudioSpecificConfig(cfg: config.ResolvedConfig, out_buf: []u8) writer.Error![]const u8 {
    var bw = writer.BitWriter.init(out_buf);

    // audioObjectType (5 bits): AAC-LC = 2
    try bw.writeBits(@backingInt(cfg.profile), 5);
    // samplingFrequencyIndex (4 bits)
    try bw.writeBits(cfg.sample_rate_index, 4);
    // channelConfiguration (4 bits; 0 signals explicit PCE in GASpecificConfig)
    try bw.writeBits(cfg.channel_layout.mpegChannelConfig(), 4);

    // GASpecificConfig:
    //   frameLengthFlag (1 bit) = 0 (1024 samples)
    //   dependsOnCoreCoder (1 bit) = 0
    //   extensionFlag (1 bit) = 0
    try bw.writeBits(0, 1);
    try bw.writeBits(0, 1);
    try bw.writeBits(0, 1);

    // Note: PCE writing for channelConfiguration == 0 and explicit SBR extension
    // signaling will be expanded here when PCE/HE-AAC milestones land.
    return bw.finish();
}

test "AudioSpecificConfig matches canonical 48kHz stereo AAC-LC bytes (0x11 0x90)" {
    const cfg = try (config.Config{
        .sample_rate = 48000,
        .channels = 2,
        .profile = .aac_lc,
    }).validate();
    var buf: [max_asc_bytes]u8 = undefined;
    const asc = try writeAudioSpecificConfig(cfg, &buf);
    // AOT=2 (00010), freqIdx=3 (0011), chCfg=2 (0010), GA=000 -> 00010001 10010000 = 0x11 0x90
    try std.testing.expectEqualSlices(u8, &.{ 0x11, 0x90 }, asc);
}

test "AudioSpecificConfig matches canonical 44.1kHz stereo AAC-LC bytes (0x12 0x10)" {
    const cfg = try (config.Config{
        .sample_rate = 44100,
        .channels = 2,
        .profile = .aac_lc,
    }).validate();
    var buf: [max_asc_bytes]u8 = undefined;
    const asc = try writeAudioSpecificConfig(cfg, &buf);
    // AOT=2 (00010), freqIdx=4 (0100), chCfg=2 (0010), GA=000 -> 00010010 00010000 = 0x12 0x10
    try std.testing.expectEqualSlices(u8, &.{ 0x12, 0x10 }, asc);
}
