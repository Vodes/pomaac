//! Rate control, bit reservoir, bandwidth cutoff policy, and TVBR quality mapping
//! for AAC-LC (`TVBR`, `CBR`, `ABR`, `CVBR`).

const std = @import("std");
const config = @import("../config.zig");
const sfb_tables = @import("../tables/sfb.zig");
const mdct = @import("../mdct/mdct.zig");

/// ISO/IEC 14496-3 maximum bit buffer capacity per channel (bits).
pub const max_bits_per_channel: u32 = 6144;

/// TVBR nominal per-channel rate buckets (bps) across the 15 quality classes (0..14).
const tvbr_per_ch_rate_48k = [15]u32{
    16000, 20000, 24000,  28000,  32000,
    40000, 48000, 56000,  64000,  72000,
    80000, 96000, 112000, 128000, 160000,
};

pub const BandwidthPolicy = struct {
    long_max_sfb: u8,
    short_max_sfb: u8,
    effective_per_ch_bps: u32,
    prefer_kbd: bool,
};

/// Maps TVBR quality `0.0..10.0` to normalized `[0.0, 1.0]` with exact anchors:
///   - `0.0`  -> `0 / 127`   (+11.0 dB, ~32-48 kbps stereo)
///   - `5.0`  -> `65 / 127`  (+0.25 dB, ~130-140 kbps stereo)
///   - `7.0`  -> `91 / 127`  (-4.05 dB, ~190-200 kbps stereo, transparent default)
///   - `10.0` -> `127 / 127` (-10.0 dB, ~260-320 kbps stereo, archival max)
pub fn tvbrQualityToNormalized(quality: f32) f32 {
    const q = if (std.math.isFinite(quality)) std.math.clamp(quality, 0.0, 10.0) else 7.0;
    const equiv_127: f32 = if (q <= 7.0)
        q * 13.0
    else
        91.0 + (q - 7.0) * 12.0;
    return equiv_127 / 127.0;
}

/// Maps TVBR quality `0.0..10.0` to a nominal per-channel bitrate (bps) scaled by sample rate.
pub fn tvbrNominalPerChannelBps(sample_rate: u32, quality: f32) u32 {
    const q_class_f = tvbrQualityToNormalized(quality) * 14.0;
    const lo_idx: usize = @min(@as(usize, @intFromFloat(@floor(q_class_f))), 14);
    const hi_idx: usize = @min(lo_idx + 1, 14);
    const frac = q_class_f - @floor(q_class_f);

    const base_lo: f32 = @floatFromInt(tvbr_per_ch_rate_48k[lo_idx]);
    const base_hi: f32 = @floatFromInt(tvbr_per_ch_rate_48k[hi_idx]);
    const rate_48k = base_lo + frac * (base_hi - base_lo);

    // Scale gently with sample rate below 44.1 kHz.
    const sr_scale: f32 = std.math.clamp(@as(f32, @floatFromInt(sample_rate)) / 44100.0, 0.25, 1.0);
    return @max(@as(u32, 8000), @as(u32, @intFromFloat(@round(rate_48k * std.math.pow(f32, sr_scale, 0.7)))));
}

/// Computes the AAC-LC bandwidth cutoff (`long_max_sfb`, `short_max_sfb`)
/// and default window shape preference for any canonical rate, channel layout, and rate mode.
pub fn bandwidthPolicyForConfig(cfg: config.ResolvedConfig) BandwidthPolicy {
    const eff_ch: u32 = @max(@as(u32, cfg.effectiveChannels()), 1);
    const eff_per_ch: u32 = switch (cfg.bitrate_mode) {
        .tvbr => tvbrNominalPerChannelBps(cfg.sample_rate, cfg.vbr_quality),
        .cbr, .abr, .cvbr => cfg.bitrate_bps / eff_ch,
    };

    const long_tbl = sfb_tables.longTableForRate(cfg.sample_rate);
    const short_tbl = sfb_tables.shortTableForRate(cfg.sample_rate);

    const max_sfb_pair: struct { long: u8, short: u8 } = blk: {
        // Stereo and multichannel layouts achieve wider usable bandwidth than mono
        // at the same per-channel bitrate thanks to M/S joint stereo coding.
        if (eff_ch >= 2 and cfg.sample_rate == 48000 and eff_per_ch >= 32000) {
            if (eff_per_ch >= 128000) break :blk .{ .long = 49, .short = 14 };
            if (eff_per_ch >= 112000) break :blk .{ .long = 47, .short = 13 };
            if (eff_per_ch >= 64000) break :blk .{ .long = 46, .short = 13 };
            if (eff_per_ch >= 56000) break :blk .{ .long = 41, .short = 12 };
            if (eff_per_ch >= 48000) break :blk .{ .long = 40, .short = 12 };
            if (eff_per_ch >= 40000) break :blk .{ .long = 39, .short = 11 };
            break :blk .{ .long = 38, .short = 11 };
        }
        if (eff_ch >= 2 and cfg.sample_rate == 44100 and eff_per_ch >= 32000) {
            if (eff_per_ch >= 112000) break :blk .{ .long = 49, .short = 14 };
            if (eff_per_ch >= 64000) break :blk .{ .long = 48, .short = 14 };
            if (eff_per_ch >= 56000) break :blk .{ .long = 43, .short = 12 };
            if (eff_per_ch >= 48000) break :blk .{ .long = 42, .short = 12 };
            if (eff_per_ch >= 40000) break :blk .{ .long = 41, .short = 12 };
            break :blk .{ .long = 39, .short = 11 };
        }

        // Smooth frequency-based cutoff for mono (all rates), low bitrates (< 32k/ch),
        // and canonical rates <= 32 kHz (with a +10% stereo/mch boost around 56–96k/ch).
        const nyquist: f32 = @as(f32, @floatFromInt(cfg.sample_rate)) * 0.5;
        var raw_cutoff_hz: f32 = cutoff: {
            if (eff_per_ch <= 16000) break :cutoff 8500.0;
            if (eff_per_ch <= 24000) break :cutoff 11500.0;
            if (eff_per_ch <= 32000) break :cutoff 14250.0;
            if (eff_per_ch <= 40000) break :cutoff 15200.0;
            if (eff_per_ch <= 48000) break :cutoff 15800.0;
            if (eff_per_ch <= 56000) break :cutoff 16400.0;
            if (eff_per_ch <= 68000) break :cutoff 17000.0;
            if (eff_per_ch <= 84000) break :cutoff 18500.0;
            if (eff_per_ch <= 112000) break :cutoff 19400.0;
            break :cutoff nyquist;
        };
        if (eff_ch >= 2 and eff_per_ch >= 56000 and eff_per_ch <= 96000) {
            raw_cutoff_hz *= 1.10;
        }
        const cutoff_hz = @min(raw_cutoff_hz, nyquist);
        break :blk .{
            .long = sfbCountForCutoff(long_tbl, cfg.sample_rate, 1024, cutoff_hz),
            .short = sfbCountForCutoff(short_tbl, cfg.sample_rate, 128, cutoff_hz),
        };
    };

    const long_max: u8 = @min(max_sfb_pair.long, @as(u8, @intCast(long_tbl.num_sfb)));
    const short_max: u8 = @min(max_sfb_pair.short, @as(u8, @intCast(short_tbl.num_sfb)));

    return .{
        .long_max_sfb = long_max,
        .short_max_sfb = short_max,
        .effective_per_ch_bps = eff_per_ch,
        .prefer_kbd = eff_per_ch <= 32000,
    };
}

fn sfbCountForCutoff(tbl: sfb_tables.BandTable, sample_rate: u32, num_lines: u32, cutoff_hz: f32) u8 {
    const nyquist: f32 = @as(f32, @floatFromInt(sample_rate)) * 0.5;
    if (cutoff_hz >= nyquist * 0.995) {
        return @intCast(tbl.num_sfb);
    }
    const target_line: f32 = (cutoff_hz / nyquist) * @as(f32, @floatFromInt(num_lines));
    var count: usize = 1;
    while (count < tbl.num_sfb) : (count += 1) {
        if (@as(f32, @floatFromInt(tbl.offsets[count])) >= target_line) {
            break;
        }
    }
    return @intCast(std.math.clamp(count, 1, tbl.num_sfb));
}

/// Bit-reservoir and frame-budget controller supporting `TVBR`, `CBR`, `ABR`, and `CVBR`.
pub const RateController = struct {
    mode: config.BitrateMode,
    effective_channels: u8,
    policy: BandwidthPolicy,
    /// Precomputed perceptual masking threshold multiplier (`10^(offset_db / 10)`).
    base_threshold_scale: f32,

    /// Nominal average bits per AAC frame (1024 samples).
    avg_frame_bits: f64,
    /// Hard ISO/IEC 14496-3 per-frame bit ceiling (`6144 * effective_channels`, minus safety margin).
    max_frame_bits: u32,
    /// Current bit reservoir level in bits (`0 .. max_reservoir_bits`).
    reservoir_bits: f64,
    max_reservoir_bits: f64,

    /// Running totals for ABR/CVBR/CBR long-term rate convergence.
    frames_coded: u64 = 0,
    total_bits_coded: u64 = 0,

    pub fn init(cfg: config.ResolvedConfig) RateController {
        const policy = bandwidthPolicyForConfig(cfg);
        const eff_ch: u8 = cfg.effectiveChannels();
        const eff_ch_u32: u32 = @max(@as(u32, eff_ch), 1);
        const hard_max: u32 = eff_ch_u32 * max_bits_per_channel - 32;

        const target_bps: f64 = switch (cfg.bitrate_mode) {
            .tvbr => @floatFromInt(policy.effective_per_ch_bps * eff_ch_u32),
            .cbr, .abr, .cvbr => @floatFromInt(cfg.bitrate_bps),
        };
        const avg_bits: f64 = target_bps * 1024.0 / @as(f64, @floatFromInt(cfg.sample_rate));

        // Full ISO/IEC 14496-3 bit reservoir capacity (`6144 * eff_ch - avg_bits`), initialized 90% full.
        const max_res: f64 = @max(0.0, @as(f64, @floatFromInt(hard_max)) - avg_bits);

        const offset_db: f32 = switch (cfg.bitrate_mode) {
            // Map TVBR quality `0.0..10.0` to a perceptual masking offset in dB:
            // q=0.0  -> +11.0 dB (coarser, ~32-48 kbps stereo)
            // q=5.0  -> +0.25 dB (~130-140 kbps stereo)
            // q=7.0  -> -4.05 dB (~190-200 kbps stereo, transparent default)
            // q=10.0 -> -10.0 dB (~260-320 kbps stereo, archival max)
            .tvbr => 11.0 - 21.0 * tvbrQualityToNormalized(cfg.vbr_quality),
            // Anchor `threshold_scale` near each bitrate's natural operating point so easy
            // frames bank bits into the reservoir and transients borrow freely (64k/ch -> +1.3 dB).
            .cbr, .abr, .cvbr => blk: {
                const eff_kbps: f32 = @as(f32, @floatFromInt(policy.effective_per_ch_bps)) / 1000.0;
                break :blk std.math.clamp(8.0 - 0.105 * eff_kbps, -10.5, 8.0);
            },
        };

        return .{
            .mode = cfg.bitrate_mode,
            .effective_channels = eff_ch,
            .policy = policy,
            .base_threshold_scale = std.math.pow(f32, 10.0, offset_db * 0.1),
            .avg_frame_bits = avg_bits,
            .max_frame_bits = hard_max,
            .reservoir_bits = max_res * 0.90,
            .max_reservoir_bits = max_res,
        };
    }

    pub fn reset(self: *RateController) void {
        self.reservoir_bits = self.max_reservoir_bits * 0.90;
        self.frames_coded = 0;
        self.total_bits_coded = 0;
    }

    pub const FrameBudget = struct {
        /// Perceptual masking threshold multiplier (< 1.0 = higher quality / lower noise).
        threshold_scale: f32,
        /// Lower bound of the acceptance bit band (`null` in pure TVBR quality mode).
        low_bits: ?u32,
        /// Upper bound of the acceptance bit band (`null` in pure TVBR quality mode).
        high_bits: ?u32,
        /// Hard maximum bits allowed for this frame.
        max_bits: u32,
    };

    /// Computes this frame's quantization acceptance band `[low_bits, high_bits]`
    /// from the bit-reservoir fill ratio and whether any channel uses short blocks.
    pub fn planFrame(self: *const RateController, pe: f32, has_short_window: bool) FrameBudget {
        _ = pe;
        switch (self.mode) {
            .tvbr => return .{
                .threshold_scale = self.base_threshold_scale,
                .low_bits = null,
                .high_bits = null,
                .max_bits = self.max_frame_bits,
            },
            .cbr, .abr, .cvbr => {
                const r: f64 = if (self.max_reservoir_bits > 1.0)
                    std.math.clamp(self.reservoir_bits / self.max_reservoir_bits, 0.0, 1.0)
                else
                    0.5;

                const low_frac: f64 = if (has_short_window) blk: {
                    const r_lo = std.math.clamp(r, 0.10, 0.75);
                    break :blk 0.60 - (r_lo - 0.10) * ((0.60 - 0.05) / (0.75 - 0.10));
                } else blk: {
                    const r_lo = std.math.clamp(r, 0.20, 0.95);
                    break :blk 0.70 - (r_lo - 0.20) * ((0.70 - 0.05) / (0.95 - 0.20));
                };

                const high_frac: f64 = if (has_short_window) blk: {
                    const r_hi = std.math.clamp(r, 0.05, 0.75);
                    break :blk -0.02 + (r_hi - 0.05) * ((0.50 - (-0.02)) / (0.75 - 0.05));
                } else blk: {
                    const r_hi = std.math.clamp(r, 0.10, 0.95);
                    break :blk -0.04 + (r_hi - 0.10) * ((0.40 - (-0.04)) / (0.95 - 0.10));
                };

                const high_allow = @min(high_frac * self.max_reservoir_bits, self.reservoir_bits * 0.90);
                const low_allow = @min(low_frac * self.max_reservoir_bits, @max(0.0, self.max_reservoir_bits - self.reservoir_bits));

                var available_bits: f64 = self.avg_frame_bits;
                if (self.mode == .abr or self.mode == .cvbr) {
                    // Gentle long-term drift correction in f64 keeps ABR/CVBR tightly on target.
                    if (self.frames_coded > 4) {
                        const expected_total = self.avg_frame_bits * @as(f64, @floatFromInt(self.frames_coded));
                        const actual_total: f64 = @floatFromInt(self.total_bits_coded);
                        const error_bits = expected_total - actual_total;
                        const drift_adj = std.math.clamp(
                            error_bits * 0.08,
                            -self.avg_frame_bits * 0.20,
                            self.avg_frame_bits * 0.20,
                        );
                        available_bits = @max(64.0, available_bits + drift_adj);
                    }
                }

                const max_frame_f64: f64 = @floatFromInt(self.max_frame_bits);
                const high_f64 = std.math.clamp(@round(available_bits + high_allow), 64.0, max_frame_f64);
                const low_f64 = std.math.clamp(@round(available_bits - low_allow), 0.0, high_f64);

                return .{
                    .threshold_scale = self.base_threshold_scale,
                    .low_bits = @intFromFloat(low_f64),
                    .high_bits = @intFromFloat(high_f64),
                    .max_bits = self.max_frame_bits,
                };
            },
        }
    }

    /// In `.cbr` mode, returns the number of fill bits needed so quiet/silent frames do not
    /// overflow the bit reservoir or sag below the target CBR bitrate. Always returns 0 in
    /// non-CBR modes or whenever the reservoir can absorb the surplus bits.
    pub fn cbrFillBitsNeeded(self: *const RateController, coded_bits: u32) u32 {
        if (self.mode != .cbr) return 0;
        const projected = self.reservoir_bits + (self.avg_frame_bits - @as(f64, @floatFromInt(coded_bits)));
        if (projected <= self.max_reservoir_bits) return 0;
        const overflow = projected - self.max_reservoir_bits;
        if (!std.math.isFinite(overflow) or overflow <= 0.0) return 0;
        const headroom = self.max_frame_bits -| coded_bits;
        const clamped = std.math.clamp(@ceil(overflow), 0.0, @as(f64, @floatFromInt(headroom)));
        return @min(@as(u32, @intFromFloat(clamped)), headroom);
    }

    /// Updates reservoir and long-term bitrate accounting after a frame is coded.
    pub fn recordFrameBits(self: *RateController, coded_bits: u32) void {
        self.frames_coded += 1;
        self.total_bits_coded += coded_bits;
        if (self.mode != .tvbr) {
            const delta = self.avg_frame_bits - @as(f64, @floatFromInt(coded_bits));
            self.reservoir_bits = std.math.clamp(self.reservoir_bits + delta, 0.0, self.max_reservoir_bits);
        }
    }

    pub fn defaultWindowShape(self: *const RateController) mdct.WindowShape {
        return if (self.policy.prefer_kbd) .kbd else .sine;
    }
};

test "bandwidth policy matches expected cutoffs across canonical rates and bitrates" {
    const cfg_48k_128 = try (config.Config{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .cbr,
        .bitrate_bps = 128_000,
    }).validate();
    const pol_48k_128 = bandwidthPolicyForConfig(cfg_48k_128);
    try std.testing.expectEqual(@as(u8, 46), pol_48k_128.long_max_sfb);
    try std.testing.expectEqual(@as(u8, 13), pol_48k_128.short_max_sfb);
    try std.testing.expect(!pol_48k_128.prefer_kbd);

    const cfg_44k_128 = try (config.Config{
        .sample_rate = 44100,
        .channels = 2,
        .bitrate_mode = .cbr,
        .bitrate_bps = 128_000,
    }).validate();
    const pol_44k_128 = bandwidthPolicyForConfig(cfg_44k_128);
    try std.testing.expectEqual(@as(u8, 48), pol_44k_128.long_max_sfb);
    try std.testing.expectEqual(@as(u8, 14), pol_44k_128.short_max_sfb);
    try std.testing.expect(!pol_44k_128.prefer_kbd);

    const cfg_64 = try (config.Config{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .cbr,
        .bitrate_bps = 64_000,
    }).validate();
    const pol_64 = bandwidthPolicyForConfig(cfg_64);
    try std.testing.expectEqual(@as(u8, 38), pol_64.long_max_sfb);
    try std.testing.expectEqual(@as(u8, 11), pol_64.short_max_sfb);
    try std.testing.expect(pol_64.prefer_kbd);

    const cfg_mono_64 = try (config.Config{
        .sample_rate = 48000,
        .channels = 1,
        .bitrate_mode = .cbr,
        .bitrate_bps = 64_000,
    }).validate();
    const pol_mono_64 = bandwidthPolicyForConfig(cfg_mono_64);
    try std.testing.expect(pol_mono_64.long_max_sfb < pol_48k_128.long_max_sfb);

    const cfg_tvbr = try (config.Config{
        .sample_rate = 44100,
        .channels = 2,
        .bitrate_mode = .tvbr,
        .vbr_quality = 7.0,
    }).validate();
    const pol_tvbr = bandwidthPolicyForConfig(cfg_tvbr);
    try std.testing.expectEqual(@as(u8, 48), pol_tvbr.long_max_sfb);
    try std.testing.expectEqual(@as(u8, 14), pol_tvbr.short_max_sfb);
}

test "tvbrQualityToNormalized anchors 0.0, 5.0, 7.0, 10.0 cleanly and increases monotonically" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), tvbrQualityToNormalized(0.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 65.0 / 127.0), tvbrQualityToNormalized(5.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 91.0 / 127.0), tvbrQualityToNormalized(7.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), tvbrQualityToNormalized(10.0), 1e-6);

    var prev_bps: u32 = 0;
    for (0..21) |step| {
        const q: f32 = @as(f32, @floatFromInt(step)) * 0.5;
        const bps = tvbrNominalPerChannelBps(48000, q);
        try std.testing.expect(bps >= prev_bps);
        prev_bps = bps;
    }
    try std.testing.expectEqual(@as(u32, 160_000), tvbrNominalPerChannelBps(48000, 10.0));
}

test "RateController excludes LFE from effective channels and ISO max_frame_bits on 5.1" {
    const cfg_5_1 = try (config.Config{
        .sample_rate = 48000,
        .channels = 6,
        .channel_layout = .ch_5_1,
        .bitrate_mode = .cbr,
        .bitrate_bps = 320_000,
    }).validate();
    try std.testing.expectEqual(@as(u8, 5), cfg_5_1.effectiveChannels());

    const rc = RateController.init(cfg_5_1);
    try std.testing.expectEqual(@as(u8, 5), rc.effective_channels);
    try std.testing.expectEqual(@as(u32, 64_000), rc.policy.effective_per_ch_bps);
    try std.testing.expect(rc.max_frame_bits <= 5 * max_bits_per_channel);
    try std.testing.expectEqual(@as(u32, 5 * max_bits_per_channel - 32), rc.max_frame_bits);
    try std.testing.expectEqual(@as(u8, 46), rc.policy.long_max_sfb);
    try std.testing.expectEqual(@as(u8, 13), rc.policy.short_max_sfb);
}

test "RateController tracks bit reservoir acceptance band and converges average bitrate in CBR/ABR" {
    const cfg = try (config.Config{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .cbr,
        .bitrate_bps = 128_000,
    }).validate();
    var rc = RateController.init(cfg);
    // Initialized 90% full of full ISO reservoir capacity.
    try std.testing.expectApproxEqRel(rc.max_reservoir_bits * 0.90, rc.reservoir_bits, 1e-6);

    // Short blocks receive wider upper allowance than long blocks at the same reservoir level.
    const long_b = rc.planFrame(1600.0, false);
    const short_b = rc.planFrame(2400.0, true);
    try std.testing.expect(short_b.high_bits.? > long_b.high_bits.?);

    for (0..80) |i| {
        const is_short = (i % 7 == 0);
        const budget = rc.planFrame(if (is_short) 2400.0 else 1600.0, is_short);
        try std.testing.expect(budget.low_bits != null and budget.high_bits != null);
        try std.testing.expect(budget.low_bits.? <= budget.high_bits.?);
        try std.testing.expect(budget.high_bits.? <= budget.max_bits);

        const raw_demand: u32 = if (is_short) 4200 else 2500;
        const coded = std.math.clamp(raw_demand, budget.low_bits.?, budget.high_bits.?);
        const fill = rc.cbrFillBitsNeeded(coded);
        rc.recordFrameBits(coded + fill);
    }
    const avg_coded = @as(f64, @floatFromInt(rc.total_bits_coded)) / 80.0;
    const expected = 128_000.0 * 1024.0 / 48000.0;
    try std.testing.expectApproxEqRel(expected, avg_coded, 0.05);
}

test "RateController computes CBR reservoir fill bits on quiet frames and preserves f64 multi-hour precision" {
    const cfg_cbr = try (config.Config{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .cbr,
        .bitrate_bps = 128_000,
    }).validate();
    var rc = RateController.init(cfg_cbr);

    // Fill reservoir with silent 48-bit frames; once full, cbrFillBitsNeeded requests fill padding.
    var saw_fill = false;
    for (0..12) |_| {
        const base_bits: u32 = 48;
        const fill = rc.cbrFillBitsNeeded(base_bits);
        if (fill > 0) saw_fill = true;
        const padded = base_bits + ((fill + 7) / 8) * 8;
        try std.testing.expect(padded <= rc.max_frame_bits);
        rc.recordFrameBits(padded);
        try std.testing.expect(rc.reservoir_bits <= rc.max_reservoir_bits + 1e-6);
    }
    try std.testing.expect(saw_fill);

    // Non-CBR modes never request CBR fill bits.
    const cfg_abr = try (config.Config{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .abr,
        .bitrate_bps = 128_000,
    }).validate();
    var rc_abr = RateController.init(cfg_abr);
    rc_abr.reservoir_bits = rc_abr.max_reservoir_bits;
    try std.testing.expectEqual(@as(u32, 0), rc_abr.cbrFillBitsNeeded(48));

    // Multi-hour f64 accumulator precision (~3 hours at 48 kHz = 506,250 frames > f32 exact bit limit).
    rc_abr.reset();
    rc_abr.frames_coded = 506_250;
    rc_abr.total_bits_coded = @intFromFloat(@round(rc_abr.avg_frame_bits * 506_250.0));
    const budget = rc_abr.planFrame(1800.0, false);
    try std.testing.expect(budget.low_bits != null and budget.high_bits != null);
    try std.testing.expect(budget.low_bits.? <= budget.high_bits.?);
    try std.testing.expect(budget.high_bits.? <= budget.max_bits);

    // Non-finite PE must never panic in planFrame.
    const nan_budget = rc.planFrame(std.math.nan(f32), false);
    try std.testing.expect(nan_budget.low_bits != null and nan_budget.high_bits != null);
    try std.testing.expect(nan_budget.low_bits.? <= nan_budget.high_bits.?);
    try std.testing.expect(nan_budget.high_bits.? <= nan_budget.max_bits);
}
