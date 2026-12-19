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
    24000, 28000,  32000,  36000,  40000,
    48000, 56000,  64000,  72000,  80000,
    96000, 112000, 128000, 144000, 160000,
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
        // Explicit user cutoff override (`cutoff_hz > 0`, clamped to Nyquist).
        if (cfg.cutoff_hz != 0) {
            const nyquist: f32 = @as(f32, @floatFromInt(cfg.sample_rate)) * 0.5;
            const cutoff_hz = @min(@as(f32, @floatFromInt(cfg.cutoff_hz)), nyquist);
            break :blk .{
                .long = sfbCountForCutoff(long_tbl, cfg.sample_rate, 1024, cutoff_hz),
                .short = sfbCountForCutoff(short_tbl, cfg.sample_rate, 128, cutoff_hz),
            };
        }

        // Stereo and multichannel layouts achieve wider usable bandwidth than mono
        // at the same per-channel bitrate thanks to M/S joint stereo coding.
        // Anchors: ~18 kHz at 64k/ch (128k stereo / TVBR 5.0), ~19.5 kHz at 80–96k/ch
        // (160–192k stereo / TVBR 7.0), and >=21 kHz to Nyquist at archival rates.
        if (eff_ch >= 2 and cfg.sample_rate == 48000 and eff_per_ch >= 32000) {
            if (eff_per_ch >= 128000) break :blk .{ .long = 49, .short = 14 };
            if (eff_per_ch >= 112000) break :blk .{ .long = 47, .short = 13 };
            if (eff_per_ch >= 80000) break :blk .{ .long = 45, .short = 13 };
            if (eff_per_ch >= 72000) break :blk .{ .long = 44, .short = 13 };
            if (eff_per_ch >= 64000) break :blk .{ .long = 43, .short = 12 };
            if (eff_per_ch >= 48000) break :blk .{ .long = 42, .short = 12 };
            if (eff_per_ch >= 44000) break :blk .{ .long = 41, .short = 12 };
            if (eff_per_ch >= 40000) break :blk .{ .long = 40, .short = 12 };
            if (eff_per_ch >= 36000) break :blk .{ .long = 39, .short = 11 };
            break :blk .{ .long = 38, .short = 11 };
        }
        if (eff_ch >= 2 and cfg.sample_rate == 44100 and eff_per_ch >= 32000) {
            if (eff_per_ch >= 112000) break :blk .{ .long = 49, .short = 14 };
            if (eff_per_ch >= 80000) break :blk .{ .long = 47, .short = 13 };
            if (eff_per_ch >= 72000) break :blk .{ .long = 46, .short = 13 };
            if (eff_per_ch >= 64000) break :blk .{ .long = 45, .short = 13 };
            if (eff_per_ch >= 48000) break :blk .{ .long = 44, .short = 12 };
            if (eff_per_ch >= 44000) break :blk .{ .long = 43, .short = 12 };
            if (eff_per_ch >= 40000) break :blk .{ .long = 42, .short = 12 };
            if (eff_per_ch >= 36000) break :blk .{ .long = 41, .short = 12 };
            break :blk .{ .long = 39, .short = 11 };
        }

        // Smooth frequency-based cutoff for mono (all rates), low bitrates (< 32k/ch),
        // and canonical rates <= 32 kHz. Thresholds align with the 44.1/48 kHz stereo
        // anchor steps above so both mono and stereo cutoffs are monotonically
        // non-decreasing with bitrate and never invert (`mono <= stereo`).
        const nyquist: f32 = @as(f32, @floatFromInt(cfg.sample_rate)) * 0.5;
        const raw_cutoff_hz: f32 = cutoff: {
            if (eff_per_ch <= 16000) break :cutoff 8500.0;
            if (eff_per_ch <= 24000) break :cutoff 11500.0;
            if (eff_per_ch < 36000) break :cutoff 13750.0;
            if (eff_per_ch < 40000) break :cutoff 15000.0;
            if (eff_per_ch < 44000) break :cutoff 15750.0;
            if (eff_per_ch < 48000) break :cutoff 16400.0;
            if (eff_per_ch < 64000) break :cutoff 17000.0;
            if (eff_per_ch < 72000) break :cutoff 17600.0;
            if (eff_per_ch < 80000) break :cutoff 18200.0;
            if (eff_per_ch < 112000) break :cutoff 19200.0;
            if (eff_per_ch < 128000) break :cutoff 21000.0;
            break :cutoff nyquist;
        };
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
    var best_count: usize = 1;
    var best_diff: f32 = @abs(@as(f32, @floatFromInt(tbl.offsets[1])) - target_line);
    for (2..tbl.num_sfb + 1) |count| {
        const diff: f32 = @abs(@as(f32, @floatFromInt(tbl.offsets[count])) - target_line);
        if (diff <= best_diff) {
            best_diff = diff;
            best_count = count;
        }
    }
    return @intCast(std.math.clamp(best_count, 1, tbl.num_sfb));
}

/// Per-frame psychoacoustic and coding complexity features fed to `RateController`.
pub const FrameComplexity = struct {
    /// Total perceptual entropy across active channels.
    total_pe: f32 = 0.0,
    /// True when any channel uses `EIGHT_SHORT_SEQUENCE`.
    has_short_window: bool = false,
    /// Maximum temporal-masking attack estimate `[0.0, 1.0]` across active channels.
    tf_estimate: f32 = 0.0,
    /// Maximum pure-tone / LPC tonality `[0.0, 1.0]` across active channels.
    tonality: f32 = 0.0,
    /// Mean stereo bit-saving fraction `[0.0, 0.5]` from M/S + IS (`0.0` for mono).
    stereo_saving: f32 = 0.0,
    /// Fraction `[0.0, 1.0]` of active mid/high bands exhibiting flat broadband noise density.
    spectral_density: f32 = 0.0,
    /// True when the frame is effectively silent / below audible threshold.
    is_silent: bool = false,
};

/// Bit-reservoir and frame-budget controller supporting `TVBR`, `CBR`, `ABR`, and `CVBR`.
pub const RateController = struct {
    mode: config.BitrateMode,
    effective_channels: u8,
    vbr_quality: f32,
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
    /// Active (non-silent) frame/bit counters for the ABR/CVBR silence-guarded drift servo.
    abr_active_frames: u64 = 0,
    abr_active_bits: u64 = 0,

    /// Smoothed PE baseline, short-block run counter, and trellis warm-start predictors.
    pe_ema: f32 = 0.0,
    short_run_len: u16 = 0,
    last_lambda_long: f32 = 0.0,
    last_lambda_short: f32 = 0.0,
    side_bits_ema_long: f32 = 0.0,
    side_bits_ema_short: f32 = 0.0,
    has_side_ema_long: bool = false,
    has_side_ema_short: bool = false,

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
            .vbr_quality = if (std.math.isFinite(cfg.vbr_quality)) std.math.clamp(cfg.vbr_quality, 0.0, 10.0) else 7.0,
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
        self.abr_active_frames = 0;
        self.abr_active_bits = 0;
        self.pe_ema = 0.0;
        self.short_run_len = 0;
        self.last_lambda_long = 0.0;
        self.last_lambda_short = 0.0;
        self.side_bits_ema_long = 0.0;
        self.side_bits_ema_short = 0.0;
        self.has_side_ema_long = false;
        self.has_side_ema_short = false;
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
        /// Previous-frame Lagrangian multiplier hint for warm-starting the trellis (`0` = none).
        warm_lambda: f32 = 0.0,
        /// Predicted variable side-info residual bits (`null` until EMA is primed).
        side_bits_hint: ?i32 = null,
    };

    /// Backward-compatible wrapper around `planFrameComplex`.
    pub fn planFrame(self: *const RateController, pe: f32, has_short_window: bool) FrameBudget {
        return self.planFrameComplex(.{
            .total_pe = pe,
            .has_short_window = has_short_window,
        });
    }

    /// Computes this frame's perceptual threshold scale, quantization acceptance band
    /// `[low_bits, high_bits]`, and trellis warm-start hints from psychoacoustic complexity
    /// and bit-reservoir state.
    pub fn planFrameComplex(self: *const RateController, cx: FrameComplexity) FrameBudget {
        const pe: f32 = if (std.math.isFinite(cx.total_pe) and cx.total_pe >= 0.0) cx.total_pe else 0.0;
        const tf_est: f32 = if (std.math.isFinite(cx.tf_estimate)) std.math.clamp(cx.tf_estimate, 0.0, 1.0) else 0.0;
        const tonality: f32 = if (std.math.isFinite(cx.tonality)) std.math.clamp(cx.tonality, 0.0, 1.0) else 0.0;
        const density: f32 = if (std.math.isFinite(cx.spectral_density)) std.math.clamp(cx.spectral_density, 0.0, 1.0) else 0.0;
        const stereo_saving: f32 = if (std.math.isFinite(cx.stereo_saving)) std.math.clamp(cx.stereo_saving, 0.0, 0.5) else 0.0;

        const warm_lam: f32 = if (cx.has_short_window) self.last_lambda_short else self.last_lambda_long;
        const side_hint: ?i32 = if (cx.has_short_window)
            (if (self.has_side_ema_short) @as(i32, @intFromFloat(@round(self.side_bits_ema_short))) else null)
        else
            (if (self.has_side_ema_long) @as(i32, @intFromFloat(@round(self.side_bits_ema_long))) else null);

        switch (self.mode) {
            .tvbr => {
                // Near-zero-mean perceptual complexity modulation:
                // - Tighten slightly on isolated transients (damped across sustained short runs)
                //   and high-tonality pure harmonic passages.
                // - Relax gently on dense broadband noise / applause and silent passages so
                //   corpus mean bitrate stays tightly calibrated without perceptual loss.
                var delta_db: f32 = 0.0;
                const transient_strength: f32 = @max(tf_est, if (cx.has_short_window) @as(f32, 0.65) else @as(f32, 0.0));
                if (transient_strength > 0.35) {
                    const run_damp: f32 = 1.0 / (1.0 + 0.5 * @as(f32, @floatFromInt(self.short_run_len)));
                    delta_db -= ((transient_strength - 0.35) / 0.65) * 0.60 * run_damp;
                }
                if (!cx.has_short_window and tonality > 0.78) {
                    delta_db -= ((tonality - 0.78) / 0.22) * 0.40;
                }
                if (density > 0.72 and tonality < 0.35) {
                    const archival_fade: f32 = std.math.clamp((10.0 - self.vbr_quality) / 2.5, 0.25, 1.0);
                    delta_db += ((density - 0.72) / 0.28) * 0.55 * archival_fade;
                }
                if (cx.is_silent) {
                    delta_db += 0.50;
                }
                delta_db = std.math.clamp(delta_db, -0.80, 0.75);
                const scale = self.base_threshold_scale * std.math.pow(f32, 10.0, delta_db * 0.1);
                return .{
                    .threshold_scale = scale,
                    .low_bits = null,
                    .high_bits = null,
                    .max_bits = self.max_frame_bits,
                    .warm_lambda = warm_lam,
                    .side_bits_hint = side_hint,
                };
            },
            .cbr, .abr, .cvbr => {
                const r: f64 = if (self.max_reservoir_bits > 1.0)
                    std.math.clamp(self.reservoir_bits / self.max_reservoir_bits, 0.0, 1.0)
                else
                    0.5;

                var low_frac: f64 = if (cx.has_short_window) blk: {
                    const r_lo = std.math.clamp(r, 0.10, 0.75);
                    break :blk 0.60 - (r_lo - 0.10) * ((0.60 - 0.05) / (0.75 - 0.10));
                } else blk: {
                    const r_lo = std.math.clamp(r, 0.20, 0.95);
                    break :blk 0.70 - (r_lo - 0.20) * ((0.70 - 0.05) / (0.95 - 0.20));
                };

                var high_frac: f64 = if (cx.has_short_window) blk: {
                    const r_hi = std.math.clamp(r, 0.05, 0.75);
                    break :blk -0.02 + (r_hi - 0.05) * ((0.50 - (-0.02)) / (0.75 - 0.05));
                } else blk: {
                    const r_hi = std.math.clamp(r, 0.10, 0.95);
                    break :blk -0.04 + (r_hi - 0.10) * ((0.40 - (-0.04)) / (0.95 - 0.10));
                };

                const pe_ratio: f64 = if (self.pe_ema > 50.0 and pe > 0.0)
                    std.math.clamp(@as(f64, pe / self.pe_ema), 0.55, 1.65)
                else
                    1.0;
                const is_dense_noise = density > 0.84 and tonality < 0.25;

                // Isolated transient reservoir boost (damped on sustained short-block runs).
                if ((cx.has_short_window or tf_est > 0.45) and r > 0.25 and self.short_run_len <= 2 and !is_dense_noise) {
                    const damp: f64 = 1.0 - 0.30 * @as(f64, @floatFromInt(self.short_run_len));
                    high_frac = @min(high_frac + 0.08 * damp, 0.58);
                } else if (!cx.has_short_window and pe_ratio > 1.15 and r > 0.30 and !is_dense_noise) {
                    high_frac = @min(high_frac + (pe_ratio - 1.15) * 0.08, 0.45);
                }

                // Easy / silent / strong-M/S-collapse frames relax the lower floor so the
                // reservoir refills naturally for upcoming transients.
                if (cx.is_silent or pe_ratio < 0.78) {
                    const easy_boost: f64 = if (cx.is_silent) 0.10 else (0.78 - pe_ratio) * 0.12;
                    low_frac = @min(low_frac + easy_boost, 0.80);
                }
                if (self.policy.effective_per_ch_bps < 56000 and stereo_saving > 0.18) {
                    low_frac = @min(low_frac + 0.04, 0.80);
                }

                // Dense broadband noise / applause guard: only trim reservoir borrowing once
                // the reservoir dips below 45% so true applause preserves emergency transient headroom
                // without starving dense music when the reservoir is healthy.
                if (is_dense_noise and r < 0.45 and high_frac > 0.0) {
                    high_frac *= 0.82;
                }

                const high_allow = @min(high_frac * self.max_reservoir_bits, self.reservoir_bits * 0.90);
                const low_allow = @min(low_frac * self.max_reservoir_bits, @max(0.0, self.max_reservoir_bits - self.reservoir_bits));

                var available_bits: f64 = self.avg_frame_bits;
                if (self.mode == .abr or self.mode == .cvbr) {
                    // Silence-guarded long-term drift correction in f64 keeps ABR/CVBR tightly
                    // on target without creating post-silence bitrate overshoot spikes.
                    const ref_frames = if (self.abr_active_frames > 4) self.abr_active_frames else self.frames_coded;
                    const ref_bits = if (self.abr_active_frames > 4) self.abr_active_bits else self.total_bits_coded;
                    if (ref_frames > 4) {
                        const expected_total = self.avg_frame_bits * @as(f64, @floatFromInt(ref_frames));
                        const actual_total: f64 = @floatFromInt(ref_bits);
                        const error_bits = expected_total - actual_total;
                        const drift_adj = std.math.clamp(
                            error_bits * 0.08,
                            -self.avg_frame_bits * 0.20,
                            self.avg_frame_bits * 0.20,
                        );
                        available_bits = @max(64.0, available_bits + drift_adj);
                    }
                }

                // Keep `threshold_scale` anchored to `base_threshold_scale` in CBR/ABR/CVBR so
                // M/S, IS, and band-activity gating stay rock-steady while `available_bits` and
                // reservoir corridors handle rate adaptation cleanly.
                const scale: f32 = self.base_threshold_scale;

                const max_frame_f64: f64 = @floatFromInt(self.max_frame_bits);
                const high_f64 = std.math.clamp(@round(available_bits + high_allow), 64.0, max_frame_f64);
                const low_f64 = std.math.clamp(@round(available_bits - low_allow), 0.0, high_f64);

                return .{
                    .threshold_scale = scale,
                    .low_bits = @intFromFloat(low_f64),
                    .high_bits = @intFromFloat(high_f64),
                    .max_bits = self.max_frame_bits,
                    .warm_lambda = warm_lam,
                    .side_bits_hint = side_hint,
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

    /// Backward-compatible wrapper around `recordFrameOutcome`.
    pub fn recordFrameBits(self: *RateController, coded_bits: u32) void {
        self.recordFrameOutcome(coded_bits, .{}, 0.0, null);
    }

    /// Updates bit reservoir, long-term rate servo, complexity baselines, and trellis warm-start
    /// predictors after a frame is coded.
    pub fn recordFrameOutcome(
        self: *RateController,
        coded_bits: u32,
        cx: FrameComplexity,
        final_lambda: f32,
        side_bits: ?i32,
    ) void {
        self.frames_coded += 1;
        self.total_bits_coded += coded_bits;
        if (self.mode != .tvbr) {
            const delta = self.avg_frame_bits - @as(f64, @floatFromInt(coded_bits));
            self.reservoir_bits = std.math.clamp(self.reservoir_bits + delta, 0.0, self.max_reservoir_bits);
        }

        // Update active ABR/CVBR counters (silence-guarded).
        const coded_f64: f64 = @floatFromInt(coded_bits);
        const active_frame = !cx.is_silent or (coded_f64 >= self.avg_frame_bits * 0.25);
        if (active_frame) {
            self.abr_active_frames += 1;
            self.abr_active_bits += coded_bits;
        }

        // Update smoothed PE baseline on active frames.
        const pe: f32 = if (std.math.isFinite(cx.total_pe) and cx.total_pe > 0.0) cx.total_pe else 0.0;
        if (!cx.is_silent and pe > 0.0) {
            self.pe_ema = if (self.pe_ema <= 0.0) pe else self.pe_ema * 0.92 + pe * 0.08;
        }

        // Track consecutive short-block run length.
        if (cx.has_short_window) {
            self.short_run_len = @min(self.short_run_len + 1, 64);
        } else {
            self.short_run_len = 0;
        }

        // Update trellis warm-start lambda and side-bits EMAs per window type.
        if (final_lambda > 0.0 and std.math.isFinite(final_lambda)) {
            if (cx.has_short_window) {
                self.last_lambda_short = final_lambda;
            } else {
                self.last_lambda_long = final_lambda;
            }
        }
        if (side_bits) |sb| {
            const sb_f: f32 = @floatFromInt(std.math.clamp(sb, -128, 2048));
            if (cx.has_short_window) {
                self.side_bits_ema_short = if (!self.has_side_ema_short) sb_f else self.side_bits_ema_short * 0.75 + sb_f * 0.25;
                self.has_side_ema_short = true;
            } else {
                self.side_bits_ema_long = if (!self.has_side_ema_long) sb_f else self.side_bits_ema_long * 0.75 + sb_f * 0.25;
                self.has_side_ema_long = true;
            }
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
    try std.testing.expectEqual(@as(u8, 43), pol_48k_128.long_max_sfb);
    try std.testing.expectEqual(@as(u8, 12), pol_48k_128.short_max_sfb);
    try std.testing.expect(!pol_48k_128.prefer_kbd);

    const cfg_44k_128 = try (config.Config{
        .sample_rate = 44100,
        .channels = 2,
        .bitrate_mode = .cbr,
        .bitrate_bps = 128_000,
    }).validate();
    const pol_44k_128 = bandwidthPolicyForConfig(cfg_44k_128);
    try std.testing.expectEqual(@as(u8, 45), pol_44k_128.long_max_sfb);
    try std.testing.expectEqual(@as(u8, 13), pol_44k_128.short_max_sfb);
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
    try std.testing.expect(pol_mono_64.long_max_sfb <= pol_48k_128.long_max_sfb);

    const cfg_tvbr = try (config.Config{
        .sample_rate = 44100,
        .channels = 2,
        .bitrate_mode = .tvbr,
        .vbr_quality = 7.0,
    }).validate();
    const pol_tvbr = bandwidthPolicyForConfig(cfg_tvbr);
    try std.testing.expectEqual(@as(u8, 47), pol_tvbr.long_max_sfb);
    try std.testing.expectEqual(@as(u8, 13), pol_tvbr.short_max_sfb);

    // TVBR 5.0 (~128-140 kbps stereo) targets ~18 kHz just like 128k CBR.
    const cfg_tvbr5_44 = try (config.Config{
        .sample_rate = 44100,
        .channels = 2,
        .bitrate_mode = .tvbr,
        .vbr_quality = 5.0,
    }).validate();
    const pol_tvbr5_44 = bandwidthPolicyForConfig(cfg_tvbr5_44);
    try std.testing.expect(pol_tvbr5_44.effective_per_ch_bps >= 64_000);
    try std.testing.expectEqual(@as(u8, 45), pol_tvbr5_44.long_max_sfb);
    try std.testing.expectEqual(@as(u8, 13), pol_tvbr5_44.short_max_sfb);

    const cfg_tvbr5_48 = try (config.Config{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .tvbr,
        .vbr_quality = 5.0,
    }).validate();
    const pol_tvbr5_48 = bandwidthPolicyForConfig(cfg_tvbr5_48);
    try std.testing.expect(pol_tvbr5_48.effective_per_ch_bps >= 64_000);
    try std.testing.expectEqual(@as(u8, 43), pol_tvbr5_48.long_max_sfb);
    try std.testing.expectEqual(@as(u8, 12), pol_tvbr5_48.short_max_sfb);

    // Explicit cutoff override snaps to nearest SFB boundary and clamps above Nyquist.
    const cfg_cut_18k_44 = try (config.Config{
        .sample_rate = 44100,
        .channels = 2,
        .bitrate_mode = .tvbr,
        .vbr_quality = 7.0,
        .cutoff_hz = 18_000,
    }).validate();
    const pol_cut_18k_44 = bandwidthPolicyForConfig(cfg_cut_18k_44);
    try std.testing.expectEqual(@as(u8, 45), pol_cut_18k_44.long_max_sfb);
    try std.testing.expectEqual(@as(u8, 13), pol_cut_18k_44.short_max_sfb);

    const cfg_cut_20k_44 = try (config.Config{
        .sample_rate = 44100,
        .channels = 2,
        .bitrate_mode = .cbr,
        .bitrate_bps = 96_000,
        .cutoff_hz = 20_000,
    }).validate();
    const pol_cut_20k_44 = bandwidthPolicyForConfig(cfg_cut_20k_44);
    try std.testing.expectEqual(@as(u8, 48), pol_cut_20k_44.long_max_sfb);

    const cfg_cut_nyq = try (config.Config{
        .sample_rate = 44100,
        .channels = 2,
        .bitrate_mode = .cbr,
        .bitrate_bps = 96_000,
        .cutoff_hz = 30_000,
    }).validate();
    const pol_cut_nyq = bandwidthPolicyForConfig(cfg_cut_nyq);
    try std.testing.expectEqual(@as(u8, 49), pol_cut_nyq.long_max_sfb);
    try std.testing.expectEqual(@as(u8, 14), pol_cut_nyq.short_max_sfb);
}

test "bandwidthPolicyForConfig is monotonic with bitrate and satisfies mono <= stereo across all canonical rates" {
    const rates = [_]u32{ 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000 };
    const per_ch_bps = [_]u32{
        12_000,  16_000,  20_000, 24_000, 28_000, 31_999, 32_000,  35_999,  36_000,
        39_999,  40_000,  43_999, 44_000, 47_999, 48_000, 55_999,  56_000,  63_999,
        64_000,  71_999,  72_000, 79_999, 80_000, 96_000, 111_999, 112_000, 127_999,
        128_000, 160_000,
    };

    for (rates) |sr| {
        var prev_mono_long: u8 = 0;
        var prev_mono_short: u8 = 0;
        var prev_st_long: u8 = 0;
        var prev_st_short: u8 = 0;

        for (per_ch_bps) |bps| {
            const sr_idx = config.sampleRateIndex(sr).?;
            const mono_cfg: config.ResolvedConfig = .{
                .sample_rate = sr,
                .sample_rate_index = sr_idx,
                .channels = 1,
                .channel_layout = .mono,
                .profile = .aac_lc,
                .bitrate_mode = .cbr,
                .bitrate_bps = bps,
                .vbr_quality = 7.0,
                .cutoff_hz = 0,
                .fast = false,
                .output_format = .raw,
                .threads = 1,
            };
            const st_cfg: config.ResolvedConfig = .{
                .sample_rate = sr,
                .sample_rate_index = sr_idx,
                .channels = 2,
                .channel_layout = .stereo,
                .profile = .aac_lc,
                .bitrate_mode = .cbr,
                .bitrate_bps = bps * 2,
                .vbr_quality = 7.0,
                .cutoff_hz = 0,
                .fast = false,
                .output_format = .raw,
                .threads = 1,
            };
            const pm = bandwidthPolicyForConfig(mono_cfg);
            const ps = bandwidthPolicyForConfig(st_cfg);

            try std.testing.expect(pm.long_max_sfb >= prev_mono_long);
            try std.testing.expect(pm.short_max_sfb >= prev_mono_short);
            try std.testing.expect(ps.long_max_sfb >= prev_st_long);
            try std.testing.expect(ps.short_max_sfb >= prev_st_short);
            try std.testing.expect(pm.long_max_sfb <= ps.long_max_sfb);
            try std.testing.expect(pm.short_max_sfb <= ps.short_max_sfb);

            prev_mono_long = pm.long_max_sfb;
            prev_mono_short = pm.short_max_sfb;
            prev_st_long = ps.long_max_sfb;
            prev_st_short = ps.short_max_sfb;
        }
    }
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
    try std.testing.expectEqual(@as(u8, 43), rc.policy.long_max_sfb);
    try std.testing.expectEqual(@as(u8, 12), rc.policy.short_max_sfb);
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

test "RateController Phase 7 complexity modulation, applause guard, ABR silence guard, and warm-start hints" {
    // 1. TVBR complexity modulation: isolated transient & pure tone tighten; dense noise relaxes.
    const cfg_tvbr = try (config.Config{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .tvbr,
        .vbr_quality = 7.0,
    }).validate();
    var rc_tvbr = RateController.init(cfg_tvbr);
    const neutral = rc_tvbr.planFrameComplex(.{ .total_pe = 1500.0 });
    const transient = rc_tvbr.planFrameComplex(.{ .total_pe = 2200.0, .has_short_window = true, .tf_estimate = 0.85 });
    const tonal = rc_tvbr.planFrameComplex(.{ .total_pe = 1400.0, .tonality = 0.95 });
    const applause = rc_tvbr.planFrameComplex(.{ .total_pe = 2000.0, .spectral_density = 0.92, .tonality = 0.10 });
    try std.testing.expect(transient.threshold_scale < neutral.threshold_scale);
    try std.testing.expect(tonal.threshold_scale < neutral.threshold_scale);
    try std.testing.expect(applause.threshold_scale > neutral.threshold_scale);

    // Sustained short-block runs damp the transient tightening.
    rc_tvbr.short_run_len = 4;
    const sustained_short = rc_tvbr.planFrameComplex(.{ .total_pe = 2200.0, .has_short_window = true, .tf_estimate = 0.85 });
    try std.testing.expect(sustained_short.threshold_scale > transient.threshold_scale);

    // 2. CBR dense-noise applause guard trims reservoir spending when reservoir is below 45%.
    const cfg_cbr = try (config.Config{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .cbr,
        .bitrate_bps = 96_000,
    }).validate();
    var rc_cbr = RateController.init(cfg_cbr);
    rc_cbr.reservoir_bits = rc_cbr.max_reservoir_bits * 0.35;
    const cbr_music = rc_cbr.planFrameComplex(.{ .total_pe = 2000.0, .spectral_density = 0.30, .tonality = 0.60 });
    const cbr_applause = rc_cbr.planFrameComplex(.{ .total_pe = 2000.0, .spectral_density = 0.92, .tonality = 0.12 });
    try std.testing.expect(cbr_applause.high_bits.? < cbr_music.high_bits.?);

    // 3. ABR silence guard prevents silent frames from corrupting active-frame servo counters.
    const cfg_abr = try (config.Config{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .abr,
        .bitrate_bps = 128_000,
    }).validate();
    var rc_abr = RateController.init(cfg_abr);
    for (0..10) |_| {
        rc_abr.recordFrameOutcome(48, .{ .total_pe = 0.0, .is_silent = true }, 0.0, null);
    }
    try std.testing.expectEqual(@as(u64, 10), rc_abr.frames_coded);
    try std.testing.expectEqual(@as(u64, 0), rc_abr.abr_active_frames);
    try std.testing.expectEqual(@as(u64, 0), rc_abr.abr_active_bits);

    // 4. Warm-start lambda and side-bits EMA track separately for long and short windows and clear on reset.
    rc_abr.recordFrameOutcome(2700, .{ .total_pe = 1600.0, .has_short_window = false }, 0.42, 84);
    rc_abr.recordFrameOutcome(3200, .{ .total_pe = 2100.0, .has_short_window = true }, 0.88, 120);
    const b_long = rc_abr.planFrameComplex(.{ .total_pe = 1600.0, .has_short_window = false });
    const b_short = rc_abr.planFrameComplex(.{ .total_pe = 2100.0, .has_short_window = true });
    try std.testing.expectApproxEqAbs(@as(f32, 0.42), b_long.warm_lambda, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.88), b_short.warm_lambda, 1e-6);
    try std.testing.expectEqual(@as(?i32, 84), b_long.side_bits_hint);
    try std.testing.expectEqual(@as(?i32, 120), b_short.side_bits_hint);

    rc_abr.reset();
    const b_reset = rc_abr.planFrameComplex(.{ .total_pe = 1600.0, .has_short_window = false });
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), b_reset.warm_lambda, 1e-6);
    try std.testing.expectEqual(@as(?i32, null), b_reset.side_bits_hint);
}
