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
    cutoff_hz: f32,
    effective_per_ch_bps: u32,
    prefer_kbd: bool,
};

/// Maps TVBR quality `0..127` to a nominal per-channel bitrate (bps) scaled by sample rate.
pub fn tvbrNominalPerChannelBps(sample_rate: u32, quality: u8) u32 {
    const q_f: f32 = @floatFromInt(std.math.clamp(quality, 0, 127));
    const q_class_f = q_f / 9.0714283;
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

/// Computes the AAC-LC bandwidth cutoff (`long_max_sfb`, `short_max_sfb`, `cutoff_hz`)
/// and default window shape preference for any canonical rate, channel count, and rate mode.
pub fn bandwidthPolicyForConfig(cfg: config.ResolvedConfig) BandwidthPolicy {
    const ch: u32 = @max(@as(u32, cfg.channels), 1);
    const eff_per_ch: u32 = switch (cfg.bitrate_mode) {
        .tvbr => tvbrNominalPerChannelBps(cfg.sample_rate, cfg.vbr_quality),
        .cbr, .abr, .cvbr => cfg.bitrate_bps / ch,
    };

    // Piecewise acoustic bandwidth target vs per-channel bitrate (calibrated across 8–48 kHz).
    const nyquist: f32 = @as(f32, @floatFromInt(cfg.sample_rate)) * 0.5;
    const raw_cutoff_hz: f32 = blk: {
        if (eff_per_ch <= 16000) break :blk 8500.0;
        if (eff_per_ch <= 24000) break :blk 11500.0;
        if (eff_per_ch <= 32000) break :blk 14250.0;
        if (eff_per_ch <= 40000) break :blk 15200.0;
        if (eff_per_ch <= 48000) break :blk 15800.0;
        if (eff_per_ch <= 56000) break :blk 16400.0;
        if (eff_per_ch <= 68000) break :blk 17000.0;
        if (eff_per_ch <= 84000) break :blk 18500.0;
        if (eff_per_ch <= 112000) break :blk 19400.0;
        break :blk nyquist;
    };
    const cutoff_hz = @min(raw_cutoff_hz, nyquist);

    const long_tbl = sfb_tables.longTableForRate(cfg.sample_rate);
    const short_tbl = sfb_tables.shortTableForRate(cfg.sample_rate);

    const long_max = sfbCountForCutoff(long_tbl, cfg.sample_rate, 1024, cutoff_hz);
    const short_max = sfbCountForCutoff(short_tbl, cfg.sample_rate, 128, cutoff_hz);

    return .{
        .long_max_sfb = long_max,
        .short_max_sfb = short_max,
        .cutoff_hz = cutoff_hz,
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
    sample_rate: u32,
    channels: u8,
    tvbr_quality: u8,
    policy: BandwidthPolicy,

    /// Nominal average bits per AAC frame (1024 samples).
    avg_frame_bits: f32,
    /// Hard ISO/IEC 14496-3 per-frame bit ceiling (`6144 * channels`, minus safety margin).
    max_frame_bits: u32,
    /// Current bit reservoir level in bits (`0 .. max_reservoir_bits`).
    reservoir_bits: f32,
    max_reservoir_bits: f32,

    /// Running totals for ABR/CVBR long-term rate convergence.
    frames_coded: u64 = 0,
    total_bits_coded: u64 = 0,

    pub fn init(cfg: config.ResolvedConfig) RateController {
        const policy = bandwidthPolicyForConfig(cfg);
        const ch_u32: u32 = cfg.channels;
        const hard_max: u32 = ch_u32 * max_bits_per_channel - 32;

        const target_bps: f32 = switch (cfg.bitrate_mode) {
            .tvbr => @floatFromInt(policy.effective_per_ch_bps * ch_u32),
            .cbr, .abr, .cvbr => @floatFromInt(cfg.bitrate_bps),
        };
        const avg_bits: f32 = target_bps * 1024.0 / @as(f32, @floatFromInt(cfg.sample_rate));

        // ISO bit reservoir is up to `6144 * ch - avg_bits`, scaled by mode tightness.
        const iso_res = @max(0.0, @as(f32, @floatFromInt(hard_max)) - avg_bits);
        const max_res: f32 = switch (cfg.bitrate_mode) {
            .cbr => @min(iso_res, avg_bits * 3.0),
            .abr => @min(iso_res, avg_bits * 4.0),
            .cvbr => @min(iso_res, avg_bits * 3.5),
            .tvbr => iso_res,
        };

        return .{
            .mode = cfg.bitrate_mode,
            .sample_rate = cfg.sample_rate,
            .channels = cfg.channels,
            .tvbr_quality = cfg.vbr_quality,
            .policy = policy,
            .avg_frame_bits = avg_bits,
            .max_frame_bits = hard_max,
            .reservoir_bits = max_res * 0.5,
            .max_reservoir_bits = max_res,
        };
    }

    pub fn reset(self: *RateController) void {
        self.reservoir_bits = self.max_reservoir_bits * 0.5;
        self.frames_coded = 0;
        self.total_bits_coded = 0;
    }

    pub const FrameBudget = struct {
        /// Perceptual masking threshold multiplier (< 1.0 = higher quality / lower noise).
        threshold_scale: f32,
        /// Target frame bit budget (`null` in pure TVBR quality mode).
        target_bits: ?u32,
        /// Hard maximum bits allowed for this frame.
        max_bits: u32,
    };

    /// Computes this frame's quantization budget given perceptual entropy `pe`
    /// and whether any channel uses short blocks (transients need extra bits).
    pub fn planFrame(self: *const RateController, pe: f32, has_short_window: bool) FrameBudget {
        switch (self.mode) {
            .tvbr => {
                // Map TVBR quality `0..127` to a perceptual masking offset in dB:
                // q=0   -> +11.0 dB (coarser, ~32-48 kbps stereo)
                // q=64  -> +0.4 dB  (~130-140 kbps stereo)
                // q=91  -> -4.05 dB (~190 kbps stereo, transparent default)
                // q=127 -> -10.0 dB (~260-320 kbps stereo, archival transparency)
                const q_norm: f32 = @as(f32, @floatFromInt(self.tvbr_quality)) / 127.0;
                const offset_db: f32 = 11.0 - 21.0 * q_norm;
                const scale = std.math.pow(f32, 10.0, offset_db * 0.1);
                return .{
                    .threshold_scale = scale,
                    .target_bits = null,
                    .max_bits = self.max_frame_bits,
                };
            },
            .cbr, .abr, .cvbr => {
                // Demand factor from perceptual entropy (`pe` normalized around ~1000/ch) and short blocks.
                const nominal_pe: f32 = 900.0 * @as(f32, @floatFromInt(self.channels));
                const pe_ratio: f32 = std.math.clamp(pe / @max(nominal_pe, 1.0), 0.65, 1.75);
                const transient_boost: f32 = if (has_short_window) 1.35 else 1.0;

                // Reservoir fill fraction `[0, 1]`: donate spare bits when full, conserve when low.
                const fill: f32 = if (self.max_reservoir_bits > 1.0)
                    std.math.clamp(self.reservoir_bits / self.max_reservoir_bits, 0.0, 1.0)
                else
                    0.5;

                // Long-term drift correction for ABR/CVBR so overall file bitrate stays within ±2%.
                var drift_adj: f32 = 0.0;
                if (self.frames_coded > 4) {
                    const expected_total = self.avg_frame_bits * @as(f32, @floatFromInt(self.frames_coded));
                    const actual_total: f32 = @floatFromInt(self.total_bits_coded);
                    const error_bits = expected_total - actual_total;
                    drift_adj = std.math.clamp(error_bits * 0.12, -self.avg_frame_bits * 0.25, self.avg_frame_bits * 0.25);
                }

                const demand_factor: f32 = switch (self.mode) {
                    .cbr => 0.65 + 0.50 * std.math.clamp(pe_ratio * transient_boost, 0.55, 1.9),
                    .abr => 0.62 + 0.52 * std.math.clamp(pe_ratio * transient_boost, 0.55, 2.0),
                    .cvbr => 0.65 + 0.48 * std.math.clamp(pe_ratio * transient_boost, 0.55, 1.85),
                    .tvbr => 1.0,
                };

                var target = self.avg_frame_bits * demand_factor + drift_adj;
                // Blend reservoir pressure: avoid draining reservoir below 15% or overflowing above 85%.
                const res_bias = (fill - 0.5) * self.avg_frame_bits * 0.45;
                target += res_bias;

                // Clamp within mode-specific bounds and available reservoir + frame average.
                const min_target = self.avg_frame_bits * (if (self.mode == .cbr) @as(f32, 0.50) else @as(f32, 0.45));
                const max_avail = @min(
                    @as(f32, @floatFromInt(self.max_frame_bits)),
                    self.avg_frame_bits + self.reservoir_bits * 0.85,
                );
                const max_target = @min(
                    max_avail,
                    self.avg_frame_bits * (if (self.mode == .cbr) @as(f32, 1.80) else @as(f32, 1.90)),
                );
                target = std.math.clamp(target, min_target, @max(min_target, max_target));

                const hard_cap: u32 = @min(
                    self.max_frame_bits,
                    @as(u32, @intFromFloat(@ceil(@max(target * 1.12, max_avail)))),
                );

                // Anchor `threshold_scale` to per-channel bitrate so `prepareChannel` gates
                // masked bands appropriately (e.g. high bitrates preserve subtle high-freq detail
                // instead of prematurely zeroing bands at the 128k masking threshold).
                const eff_kbps: f32 = @as(f32, @floatFromInt(self.policy.effective_per_ch_bps)) / 1000.0;
                // 64 kbps/ch -> 0 dB, 160 kbps/ch -> -10 dB, 32 kbps/ch -> +4.5 dB.
                const cbr_offset_db: f32 = std.math.clamp(6.0 - 0.10 * eff_kbps, -11.0, 6.0);
                const cbr_thr_scale = std.math.pow(f32, 10.0, cbr_offset_db * 0.1);

                return .{
                    .threshold_scale = cbr_thr_scale,
                    .target_bits = @intFromFloat(@round(target)),
                    .max_bits = hard_cap,
                };
            },
        }
    }

    /// Updates reservoir and long-term bitrate accounting after a frame is coded.
    pub fn recordFrameBits(self: *RateController, coded_bits: u32) void {
        self.frames_coded += 1;
        self.total_bits_coded += coded_bits;
        if (self.mode != .tvbr) {
            const delta = self.avg_frame_bits - @as(f32, @floatFromInt(coded_bits));
            self.reservoir_bits = std.math.clamp(self.reservoir_bits + delta, 0.0, self.max_reservoir_bits);
        }
    }

    pub fn defaultWindowShape(self: *const RateController) mdct.WindowShape {
        return if (self.policy.prefer_kbd) .kbd else .sine;
    }
};

test "bandwidth policy matches expected cutoffs across canonical rates and bitrates" {
    const cfg_128 = try (config.Config{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .cbr,
        .bitrate_bps = 128_000,
    }).validate();
    const pol_128 = bandwidthPolicyForConfig(cfg_128);
    try std.testing.expectEqual(@as(u8, 42), pol_128.long_max_sfb);
    try std.testing.expectEqual(@as(u8, 12), pol_128.short_max_sfb);
    try std.testing.expect(!pol_128.prefer_kbd);

    const cfg_64 = try (config.Config{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .cbr,
        .bitrate_bps = 64_000,
    }).validate();
    const pol_64 = bandwidthPolicyForConfig(cfg_64);
    try std.testing.expectEqual(@as(u8, 38), pol_64.long_max_sfb);
    try std.testing.expect(pol_64.prefer_kbd);

    const cfg_tvbr = try (config.Config{
        .sample_rate = 44100,
        .channels = 2,
        .bitrate_mode = .tvbr,
        .vbr_quality = 91,
    }).validate();
    const pol_tvbr = bandwidthPolicyForConfig(cfg_tvbr);
    try std.testing.expect(pol_tvbr.long_max_sfb >= 46);
}

test "RateController tracks bit reservoir and converges average bitrate in CBR/ABR" {
    const cfg = try (config.Config{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .cbr,
        .bitrate_bps = 128_000,
    }).validate();
    var rc = RateController.init(cfg);
    for (0..50) |i| {
        const budget = rc.planFrame(if (i % 7 == 0) 2400.0 else 1600.0, i % 7 == 0);
        try std.testing.expect(budget.target_bits != null);
        try std.testing.expect(budget.target_bits.? <= budget.max_bits);
        rc.recordFrameBits(budget.target_bits.?);
    }
    const avg_coded = @as(f64, @floatFromInt(rc.total_bits_coded)) / 50.0;
    const expected = 128_000.0 * 1024.0 / 48000.0;
    try std.testing.expectApproxEqRel(expected, avg_coded, 0.05);
}
