//! Public encoder configuration types and validation for `libpomaac`.

const std = @import("std");

pub const version_string: [:0]const u8 = "0.1.0";

/// ISO/IEC 14496-3 Audio Object Types supported or reserved by `libpomaac`.
pub const Profile = enum(u8) {
    aac_lc = 2,
    /// Reserved future HE-AAC v1 (AAC-LC + SBR) extension seam.
    he_aac_v1 = 5,
    /// Reserved future HE-AAC v2 (AAC-LC + SBR + PS) extension seam.
    he_aac_v2 = 29,
};

pub const BitrateMode = enum(u8) {
    cbr = 0,
    abr = 1,
    cvbr = 2,
    tvbr = 3,
};

pub const OutputFormat = enum(u8) {
    raw = 0,
    adts = 1,
};

pub const ChannelLayout = enum(u8) {
    auto = 0,
    mono = 1,
    stereo = 2,
    ch_3_0 = 3,
    ch_4_0 = 4,
    ch_5_0 = 5,
    ch_5_1 = 6,
    ch_7_1_b = 7,
    quad = 8,
    ch_6_0 = 9,
    ch_6_1 = 10,
    ch_7_0 = 11,
    ch_7_1_rear = 12,
    octagonal = 13,

    pub fn channelCount(self: ChannelLayout) ?u8 {
        return switch (self) {
            .auto => null,
            .mono => 1,
            .stereo => 2,
            .ch_3_0 => 3,
            .ch_4_0, .quad => 4,
            .ch_5_0 => 5,
            .ch_5_1, .ch_6_0 => 6,
            .ch_6_1, .ch_7_0 => 7,
            .ch_7_1_b, .ch_7_1_rear, .octagonal => 8,
        };
    }

    pub fn defaultForChannels(channels: u8) ?ChannelLayout {
        return switch (channels) {
            1 => .mono,
            2 => .stereo,
            3 => .ch_3_0,
            4 => .ch_4_0,
            5 => .ch_5_0,
            6 => .ch_5_1,
            7 => .ch_6_1,
            8 => .ch_7_1_b,
            else => null,
        };
    }

    /// Returns true if this channel layout includes a dedicated LFE channel.
    pub fn hasLfe(self: ChannelLayout) bool {
        return switch (self) {
            .ch_5_1, .ch_6_1, .ch_7_1_b, .ch_7_1_rear => true,
            else => false,
        };
    }

    /// MPEG-4 AudioSpecificConfig `channelConfiguration` field (0 indicates PCE).
    pub fn mpegChannelConfig(self: ChannelLayout) u4 {
        return switch (self) {
            .mono => 1,
            .stereo => 2,
            .ch_3_0 => 3,
            .ch_4_0 => 4,
            .ch_5_0 => 5,
            .ch_5_1 => 6,
            .ch_7_1_b => 7,
            .auto, .quad, .ch_6_0, .ch_6_1, .ch_7_0, .ch_7_1_rear, .octagonal => 0,
        };
    }
};

/// Canonical AAC-LC sample rates (matching ISO/IEC 14496-3 & reference encoder domain).
pub const supported_lc_sample_rates = [_]u32{
    8000,
    11025,
    12000,
    16000,
    22050,
    24000,
    32000,
    44100,
    48000,
};

pub fn sampleRateIndex(sample_rate: u32) ?u4 {
    return switch (sample_rate) {
        96000 => 0,
        88200 => 1,
        64000 => 2,
        48000 => 3,
        44100 => 4,
        32000 => 5,
        24000 => 6,
        22050 => 7,
        16000 => 8,
        12000 => 9,
        11025 => 10,
        8000 => 11,
        7350 => 12,
        else => null,
    };
}

pub fn isSupportedLcSampleRate(sample_rate: u32) bool {
    for (supported_lc_sample_rates) |rate| {
        if (rate == sample_rate) return true;
    }
    return false;
}

pub const ConfigError = error{
    UnsupportedProfile,
    UnsupportedSampleRate,
    UnsupportedChannelCount,
    UnsupportedChannelLayout,
    ChannelLayoutMismatch,
    InvalidBitrate,
    InvalidVbrQuality,
    InvalidCutoff,
};

pub const Config = struct {
    sample_rate: u32 = 48000,
    channels: u8 = 2,
    channel_layout: ChannelLayout = .auto,
    profile: Profile = .aac_lc,
    bitrate_mode: BitrateMode = .tvbr,
    bitrate_bps: u32 = 128_000,
    vbr_quality: f32 = 7.0,
    /// Optional lowpass cutoff frequency in Hz (`0` = automatic bitrate-based policy;
    /// non-zero values must be `>= 1000` and are clamped to Nyquist).
    cutoff_hz: u32 = 0,
    fast: bool = false,
    output_format: OutputFormat = .raw,
    /// Intra-frame worker threads: `0` = auto (single-threaded for 1..3 non-LFE ch,
    /// multichannel parallel for 4+ non-LFE ch), `1` = single-threaded,
    /// `2+` = explicit thread count (clamped to `min(channels, 8)`).
    threads: u8 = 0,

    pub fn validate(self: Config) ConfigError!ResolvedConfig {
        if (self.profile != .aac_lc) {
            return error.UnsupportedProfile;
        }
        if (!isSupportedLcSampleRate(self.sample_rate)) {
            return error.UnsupportedSampleRate;
        }
        if (self.channels == 0 or self.channels > 8) {
            return error.UnsupportedChannelCount;
        }

        const resolved_layout: ChannelLayout = if (self.channel_layout == .auto)
            ChannelLayout.defaultForChannels(self.channels) orelse return error.UnsupportedChannelCount
        else blk: {
            const expected = self.channel_layout.channelCount() orelse return error.ChannelLayoutMismatch;
            if (expected != self.channels) return error.ChannelLayoutMismatch;
            break :blk self.channel_layout;
        };

        if (resolved_layout.mpegChannelConfig() == 0) {
            return error.UnsupportedChannelLayout;
        }

        if (self.bitrate_mode == .tvbr) {
            if (!std.math.isFinite(self.vbr_quality) or self.vbr_quality < 0.0 or self.vbr_quality > 10.0) {
                return error.InvalidVbrQuality;
            }
        } else {
            if (self.bitrate_bps < 8_000 or self.bitrate_bps > 1_536_000) {
                return error.InvalidBitrate;
            }
        }

        if (self.cutoff_hz != 0 and self.cutoff_hz < 1000) {
            return error.InvalidCutoff;
        }

        return .{
            .sample_rate = self.sample_rate,
            .sample_rate_index = sampleRateIndex(self.sample_rate).?,
            .channels = self.channels,
            .channel_layout = resolved_layout,
            .profile = self.profile,
            .bitrate_mode = self.bitrate_mode,
            .bitrate_bps = self.bitrate_bps,
            .vbr_quality = self.vbr_quality,
            .cutoff_hz = self.cutoff_hz,
            .fast = self.fast,
            .output_format = self.output_format,
            .threads = self.threads,
        };
    }
};

pub const ResolvedConfig = struct {
    sample_rate: u32,
    sample_rate_index: u4,
    channels: u8,
    channel_layout: ChannelLayout,
    profile: Profile,
    bitrate_mode: BitrateMode,
    bitrate_bps: u32,
    vbr_quality: f32,
    cutoff_hz: u32,
    fast: bool,
    output_format: OutputFormat,
    threads: u8,

    pub fn frameSizeSamples(self: ResolvedConfig) u32 {
        return switch (self.profile) {
            .aac_lc => 1024,
            .he_aac_v1, .he_aac_v2 => 2048,
        };
    }

    /// Standard AAC-LC priming delay (2112 samples per channel, matching Apple/iTunes convention).
    pub fn encoderDelaySamples(self: ResolvedConfig) u32 {
        return switch (self.profile) {
            .aac_lc => 2112,
            .he_aac_v1, .he_aac_v2 => 4224,
        };
    }

    /// Number of full-bandwidth channels excluding LFE (ISO/IEC 14496-3 LFE contributes 0 to bit buffer).
    pub fn effectiveChannels(self: ResolvedConfig) u8 {
        return self.channels - (if (self.channel_layout.hasLfe()) @as(u8, 1) else @as(u8, 0));
    }

    /// Upper bound on encoded AAC access unit size (ISO/IEC 14496-3: 6144 bits/ch + ADTS headroom).
    pub fn maxPacketBytes(self: ResolvedConfig) u32 {
        const raw_max: u32 = @as(u32, self.channels) * 768;
        const adts_overhead: u32 = if (self.output_format == .adts) 7 else 0;
        return raw_max + adts_overhead + 32;
    }
};

pub const StreamInfo = struct {
    encoder_delay_samples: u32,
    frame_size_samples: u32,
    max_packet_bytes: u32,
    sample_rate: u32,
    channels: u8,
    profile: Profile,
};

pub const FinishStats = struct {
    total_input_samples: u64,
    encoder_delay_samples: u32,
    padding_samples: u32,
    total_packets: u64,
};

test "config validates all 9 canonical AAC-LC rates and rejects unsupported profiles" {
    for (supported_lc_sample_rates) |rate| {
        const cfg: Config = .{ .sample_rate = rate, .channels = 2 };
        const resolved = try cfg.validate();
        try std.testing.expectEqual(rate, resolved.sample_rate);
        try std.testing.expectEqual(ChannelLayout.stereo, resolved.channel_layout);
        try std.testing.expectEqual(@as(u32, 2112), resolved.encoderDelaySamples());
    }

    try std.testing.expectError(error.UnsupportedSampleRate, (Config{ .sample_rate = 96000 }).validate());
    try std.testing.expectError(error.UnsupportedProfile, (Config{ .profile = .he_aac_v1 }).validate());
    try std.testing.expectError(error.ChannelLayoutMismatch, (Config{ .channels = 2, .channel_layout = .ch_5_1 }).validate());
    try std.testing.expectError(error.InvalidVbrQuality, (Config{ .bitrate_mode = .tvbr, .vbr_quality = -0.1 }).validate());
    try std.testing.expectError(error.InvalidVbrQuality, (Config{ .bitrate_mode = .tvbr, .vbr_quality = 10.1 }).validate());
    try std.testing.expectError(error.InvalidVbrQuality, (Config{ .bitrate_mode = .tvbr, .vbr_quality = std.math.nan(f32) }).validate());
    try std.testing.expectError(error.InvalidVbrQuality, (Config{ .bitrate_mode = .tvbr, .vbr_quality = std.math.inf(f32) }).validate());
    try std.testing.expectEqual(@as(f32, 0.0), (try (Config{ .bitrate_mode = .tvbr, .vbr_quality = 0.0 }).validate()).vbr_quality);
    try std.testing.expectEqual(@as(f32, 7.0), (try (Config{ .bitrate_mode = .tvbr }).validate()).vbr_quality);
    try std.testing.expectEqual(@as(f32, 10.0), (try (Config{ .bitrate_mode = .tvbr, .vbr_quality = 10.0 }).validate()).vbr_quality);
    try std.testing.expectError(error.InvalidCutoff, (Config{ .cutoff_hz = 1 }).validate());
    try std.testing.expectError(error.InvalidCutoff, (Config{ .cutoff_hz = 999 }).validate());
    try std.testing.expectEqual(@as(u32, 0), (try (Config{ .cutoff_hz = 0 }).validate()).cutoff_hz);
    try std.testing.expectEqual(@as(u32, 18000), (try (Config{ .cutoff_hz = 18000 }).validate()).cutoff_hz);
}

test "config validates all MPEG channel configs and rejects non-MPEG layouts" {
    const valid_cases = [_]struct { ch: u8, layout: ChannelLayout, mpeg_cfg: u4 }{
        .{ .ch = 1, .layout = .mono, .mpeg_cfg = 1 },
        .{ .ch = 2, .layout = .stereo, .mpeg_cfg = 2 },
        .{ .ch = 3, .layout = .ch_3_0, .mpeg_cfg = 3 },
        .{ .ch = 4, .layout = .ch_4_0, .mpeg_cfg = 4 },
        .{ .ch = 5, .layout = .ch_5_0, .mpeg_cfg = 5 },
        .{ .ch = 6, .layout = .ch_5_1, .mpeg_cfg = 6 },
        .{ .ch = 8, .layout = .ch_7_1_b, .mpeg_cfg = 7 },
    };

    for (valid_cases) |tc| {
        const auto_res = try (Config{ .channels = tc.ch, .channel_layout = .auto }).validate();
        try std.testing.expectEqual(tc.layout, auto_res.channel_layout);
        try std.testing.expectEqual(tc.mpeg_cfg, auto_res.channel_layout.mpegChannelConfig());

        const explicit_res = try (Config{ .channels = tc.ch, .channel_layout = tc.layout }).validate();
        try std.testing.expectEqual(tc.layout, explicit_res.channel_layout);
        try std.testing.expectEqual(tc.mpeg_cfg, explicit_res.channel_layout.mpegChannelConfig());
    }

    // Non-MPEG layouts (channelConfiguration == 0 / PCE) must be rejected cleanly.
    const invalid_cases = [_]struct { ch: u8, layout: ChannelLayout }{
        .{ .ch = 7, .layout = .auto },
        .{ .ch = 4, .layout = .quad },
        .{ .ch = 6, .layout = .ch_6_0 },
        .{ .ch = 7, .layout = .ch_6_1 },
        .{ .ch = 7, .layout = .ch_7_0 },
        .{ .ch = 8, .layout = .ch_7_1_rear },
        .{ .ch = 8, .layout = .octagonal },
    };

    for (invalid_cases) |tc| {
        try std.testing.expectError(
            error.UnsupportedChannelLayout,
            (Config{ .channels = tc.ch, .channel_layout = tc.layout }).validate(),
        );
    }
}

test "config hasLfe and effectiveChannels exclude LFE for multichannel layouts" {
    try std.testing.expect(!ChannelLayout.mono.hasLfe());
    try std.testing.expect(!ChannelLayout.stereo.hasLfe());
    try std.testing.expect(!ChannelLayout.ch_5_0.hasLfe());
    try std.testing.expect(ChannelLayout.ch_5_1.hasLfe());
    try std.testing.expect(ChannelLayout.ch_6_1.hasLfe());
    try std.testing.expect(ChannelLayout.ch_7_1_b.hasLfe());
    try std.testing.expect(ChannelLayout.ch_7_1_rear.hasLfe());

    const res_stereo = try (Config{ .channels = 2, .channel_layout = .stereo }).validate();
    try std.testing.expectEqual(@as(u8, 2), res_stereo.effectiveChannels());

    const res_5_0 = try (Config{ .channels = 5, .channel_layout = .ch_5_0 }).validate();
    try std.testing.expectEqual(@as(u8, 5), res_5_0.effectiveChannels());

    const res_5_1 = try (Config{ .channels = 6, .channel_layout = .ch_5_1 }).validate();
    try std.testing.expectEqual(@as(u8, 5), res_5_1.effectiveChannels());

    const res_7_1 = try (Config{ .channels = 8, .channel_layout = .ch_7_1_b }).validate();
    try std.testing.expectEqual(@as(u8, 7), res_7_1.effectiveChannels());
}
