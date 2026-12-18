//! Bark-domain psychoacoustic model for AAC-LC (long and short blocks).
//!
//! Computes per-band masking thresholds using:
//! - Complex MDCT + MDST energy per scalefactor band
//! - Asymmetric Bark-domain spreading
//! - Multi-cue tonality (SFM + inter-frame MCLT magnitude correlation + 8-frame stationarity)
//! - Bidirectional spectral leakage protection (`leak_boost`) and median-5 peak prominence
//! - Intra-SFB order-4 spectral ParCor micro-transient pre-echo tightening on wide long bands
//! - Bitrate-adaptive ATH floor, signal-relative floor, and high-bitrate tightening
//! - Bounded cross-transition (`LONG_START -> w0`) + 2-window short pre-echo clamping and
//!   parallel long-MDCT tonal floor on `EIGHT_SHORT` frames
//!
//! Zero heap allocations after `init`.

const std = @import("std");
const frame = @import("../bitstream/frame.zig");
const sfb_tables = @import("../tables/sfb.zig");
const simd = @import("../simd/ops.zig");
pub const block_switch = @import("block_switch.zig");
pub const heuristics = @import("heuristics.zig");

pub const max_channels: usize = 8;
pub const max_sfb_long: usize = frame.max_sfb_long; // 51
pub const max_sfb_short: usize = frame.max_sfb_short; // 15
const stationarity_frames: usize = 8;

/// Full-scale 16-bit sine wave (`A = 32768`, `96 dB SPL`) long-block MDCT energy:
/// `E_FS_long = 2 * 1024^2 * (32768^2 / 2) = 1.1259e15` -> `150.515 dB`.
/// Therefore `0 dB SPL` corresponds to `150.515 - 96.0 = 54.515 dB`.
const zero_spl_long_db: f64 = 54.515;
/// Short-block Parseval energy is `(128 / 1024)^2 = 1 / 64` (`-18.0618 dB`) of long-block energy.
const short_energy_shift_db: f64 = -18.0618;
const short_parseval_scale: f64 = 1.0 / 64.0;
/// Conservative ATH headroom below nominal SPL floor so quiet classical harmonics
/// and low-level reverb tails stay cleanly above threshold.
const ath_headroom_db: f64 = 26.0;

/// Zwicker & Terhardt frequency (Hz) to Bark critical-band rate conversion.
pub fn hzToBark(freq_hz: f64) f64 {
    const f = @max(freq_hz, 0.0);
    const t = f / 7500.0;
    return 13.0 * std.math.atan(0.00076 * f) + 3.5 * std.math.atan(t * t);
}

/// Bitrate-adaptive absolute threshold of hearing (dB SPL) at `freq_hz`.
/// Flat `22 dB SPL` floor across `500 Hz .. 10 kHz`, rising quadratically in
/// log-frequency below `500 Hz` and above `10 kHz`, relaxing at higher bitrates.
pub fn athFloorDbSpl(freq_hz: f64, sample_rate: u32, stereo_equiv_bps: u32) f64 {
    const base_floor: f64 = 22.0;
    const max_floor: f64 = 250.0;
    const low_ref_hz: f64 = 500.0;
    const high_log_scale_hz: f64 = 10000.0;

    var low_coeff: f64 = 70.0;
    var high_coeff: f64 = 50.0;
    var upper_ref_hz: f64 = 24000.0;

    if (sample_rate < 50000) {
        upper_ref_hz = 20000.0;
        if (stereo_equiv_bps > 77000) {
            const interp = @min(@as(f64, @floatFromInt(stereo_equiv_bps - 77000)) / 51000.0, 1.0);
            low_coeff = 70.0 - interp * 30.0;
            upper_ref_hz = 20000.0 + interp * 4000.0;
            high_coeff = 50.0 - interp * 14.0;
        }
    }

    const f = @max(freq_hz, 10.0);
    var floor = base_floor;
    if (f < low_ref_hz) {
        const low_log = std.math.log10(@as(f64, 0.02));
        const r = std.math.log10(f / low_ref_hz) / low_log;
        floor += low_coeff * r * r;
    } else if (f > high_log_scale_hz) {
        const high_ref_log = std.math.log10(upper_ref_hz / high_log_scale_hz);
        const r = std.math.log10(f / high_log_scale_hz) / high_ref_log;
        floor += high_coeff * r * r;
    }
    return @min(floor, max_floor);
}

/// Asymmetric Bark-domain spreading weight from masker at `src_bark` to maskee at `dst_bark`.
fn barkSpreadWeight(dst_bark: f64, src_bark: f64) f64 {
    const dz = dst_bark - src_bark;
    if (dz >= 0.0) {
        // Upward masking (low frequency masking higher frequency): -15.5 dB / Bark.
        return std.math.pow(f64, 10.0, -1.55 * dz);
    } else {
        // Downward masking (high frequency masking lower frequency): -27.0 dB / Bark.
        return std.math.pow(f64, 10.0, 2.70 * dz);
    }
}

fn piecewiseLinear(x: f64, xs: []const f64, ys: []const f64) f64 {
    std.debug.assert(xs.len == ys.len and xs.len >= 2);
    if (x <= xs[0]) return ys[0];
    if (x >= xs[xs.len - 1]) return ys[ys.len - 1];
    for (0..xs.len - 1) |i| {
        if (x <= xs[i + 1]) {
            const t = (x - xs[i]) / (xs[i + 1] - xs[i]);
            return ys[i] + t * (ys[i + 1] - ys[i]);
        }
    }
    return ys[ys.len - 1];
}

fn buildSpreadMatrix(
    comptime max_sfb: usize,
    num_sfb: usize,
    bark: *const [max_sfb]f64,
    width: *const [max_sfb]f64,
    out: *[max_sfb][max_sfb]f32,
    out_start: *[max_sfb]u8,
    out_end: *[max_sfb]u8,
) void {
    for (0..num_sfb) |dst| {
        var norm: f64 = 0.0;
        for (0..num_sfb) |src| {
            const w = barkSpreadWeight(bark[dst], bark[src]);
            norm += w * (width[src] / width[dst]);
        }
        const inv_norm = if (norm > 0.0) 1.0 / norm else 1.0;
        var first: usize = num_sfb;
        var last: usize = 0;
        for (0..num_sfb) |src| {
            const w = barkSpreadWeight(bark[dst], bark[src]) * inv_norm;
            const wf: f32 = @floatCast(if (w >= 1e-7) w else 0.0);
            out[dst][src] = wf;
            if (wf != 0.0) {
                if (first == num_sfb) first = src;
                last = src + 1;
            }
        }
        out_start[dst] = @intCast(if (first < last) first else 0);
        out_end[dst] = @intCast(if (first < last) last else 0);
    }
}

pub const PsyModel = struct {
    num_long_sfb: usize,
    num_short_sfb: usize,
    effective_per_ch_bps: u32,

    /// Per-band geometry, TMN/NMT offsets (dB), and ATH floor (MDCT power units).
    long_bark: [max_sfb_long]f32 = @splat(0.0),
    long_freq_hz: [max_sfb_long]f32 = @splat(0.0),
    long_ath_db: [max_sfb_long]f32 = @splat(50.0),
    long_tmn_db: [max_sfb_long]f32 = @splat(24.0),
    long_nmt_db: [max_sfb_long]f32 = @splat(11.0),
    short_offset_lin: [max_sfb_short]f32 = @splat(0.03),
    ath_long: [max_sfb_long]f32 = @splat(1e5),
    ath_short: [max_sfb_short]f32 = @splat(1e3),

    /// Overlapping long-SFB index range `[start, end)` and long MDCT bin range for each short SFB,
    /// used for exact Parseval `LONG_START -> w0` pre-echo clamping and parallel long-MDCT tonal floor.
    short_to_long_start: [max_sfb_short]u8 = @splat(0),
    short_to_long_end: [max_sfb_short]u8 = @splat(1),
    short_long_bin_start: [max_sfb_short]u16 = @splat(0),
    short_long_bin_end: [max_sfb_short]u16 = @splat(8),

    /// Width-normalized Bark spreading matrices: `spread[dst][src]` gives the exact
    /// linear multiplier from `src` band energy to `dst` band spread energy, along with
    /// tight per-row non-zero `[start, end)` bounds.
    spread_long: [max_sfb_long][max_sfb_long]f32 = @splat(@splat(0.0)),
    spread_long_start: [max_sfb_long]u8 = @splat(0),
    spread_long_end: [max_sfb_long]u8 = @splat(0),
    spread_short: [max_sfb_short][max_sfb_short]f32 = @splat(@splat(0.0)),
    spread_short_start: [max_sfb_short]u8 = @splat(0),
    spread_short_end: [max_sfb_short]u8 = @splat(0),

    /// Per-channel previous-frame long-block state for temporal pre-echo protection,
    /// inter-frame MCLT magnitude correlation, and 8-frame band stationarity (stored as `sqrt(E)`
    /// transposed to `[ch][sfb][8]` for single-instruction `F32x8` stationarity loads).
    prev_long_energy: [max_channels][max_sfb_long]f32 = @splat(@splat(0.0)),
    last_long_mdct_energy: [max_channels][max_sfb_long]f32 = @splat(@splat(0.0)),
    prev_long_thr: [max_channels][max_sfb_long]f32 = @splat(@splat(1e12)),
    prev_was_long: [max_channels]bool = @splat(false),
    prev_long_mag: [max_channels][1024]f32 = @splat(@splat(0.0)),
    energy_hist_sqrt: [max_channels][max_sfb_long][stationarity_frames]f32 = @splat(@splat(@splat(0.0))),
    energy_hist_pos: [max_channels]u8 = @splat(0),
    energy_hist_len: [max_channels]u8 = @splat(0),
    prev_band_tonality: [max_channels][max_sfb_long]f32 = @splat(@splat(0.0)),

    /// Per-channel telemetry exported for adaptive window-shape (`KBD` vs `SINE`) switching.
    last_max_leak_boost_db: [max_channels]f32 = @splat(0.0),

    /// Pre-allocated short-window scratch per channel (`8 x 15`).
    short_band_energy: [max_channels][frame.max_short_windows][max_sfb_short]f32 = @splat(@splat(@splat(0.0))),
    short_win_thr: [max_channels][frame.max_short_windows][max_sfb_short]f32 = @splat(@splat(@splat(1.0))),

    pub fn init(sample_rate: u32, effective_per_ch_bps: u32) PsyModel {
        const long_tbl = sfb_tables.longTableForRate(sample_rate);
        const short_tbl = sfb_tables.shortTableForRate(sample_rate);
        const stereo_equiv_bps: u32 = effective_per_ch_bps *| 2;

        var model: PsyModel = .{
            .num_long_sfb = long_tbl.num_sfb,
            .num_short_sfb = short_tbl.num_sfb,
            .effective_per_ch_bps = effective_per_ch_bps,
        };

        const fs: f64 = @floatFromInt(sample_rate);

        // 1. Precompute long SFB Bark geometry, ATH floor, TMN curve, and spreading matrix.
        var bark_long: [max_sfb_long]f64 = @splat(0.0);
        var width_long: [max_sfb_long]f64 = @splat(1.0);
        const long_bin_hz = fs / 2048.0;

        // Smooth low-rate spectral tilt (`0.0` at >= 56k/ch, `1.0` at <= 24k/ch):
        // At constrained bitrates (< 112 kbps stereo), flatten the steep LF-to-HF
        // TMN/NMT slope so excess low-frequency precision funds midrange/treble clarity
        // while keeping TVBR bitrate neutral (and leaving >= 128 kbps untouched).
        const low_rate_tilt_t: f64 = std.math.clamp(
            (56_000.0 - @as(f64, @floatFromInt(effective_per_ch_bps))) / 32_000.0,
            0.0,
            1.0,
        );

        for (0..long_tbl.num_sfb) |b| {
            const start: usize = long_tbl.offsets[b];
            const end: usize = long_tbl.offsets[b + 1];
            const width_f: f64 = @floatFromInt(end - start);
            width_long[b] = width_f;

            const f_lo = (@as(f64, @floatFromInt(start)) + 0.5) * long_bin_hz;
            const f_hi = (@as(f64, @floatFromInt(end)) - 0.5) * long_bin_hz;
            const f_mid = 0.5 * (f_lo + f_hi);
            const z_lo = hzToBark(f_lo);
            const z_hi = hzToBark(f_hi);
            const dz = @max(z_hi - z_lo, 0.25);
            bark_long[b] = 0.5 * (z_lo + z_hi);
            model.long_bark[b] = @floatCast(bark_long[b]);
            model.long_freq_hz[b] = @floatCast(f_mid);

            // Minimum ATH across lines in this SFB (matching psychoacoustic floor convention).
            var min_ath_db: f64 = 250.0;
            for (start..end) |line| {
                const freq = (@as(f64, @floatFromInt(line)) + 0.5) * long_bin_hz;
                min_ath_db = @min(min_ath_db, athFloorDbSpl(freq, sample_rate, stereo_equiv_bps));
            }
            const ath_power_db = zero_spl_long_db + min_ath_db - ath_headroom_db;
            const ath_val = std.math.pow(f64, 10.0, ath_power_db * 0.1) * dz;
            model.ath_long[b] = @floatCast(ath_val);
            model.long_ath_db[b] = @floatCast(10.0 * std.math.log10(@max(ath_val, 1.0)));

            const tilt_db = low_rate_tilt_t * piecewiseLinear(
                f_mid,
                &.{ 0.0, 500.0, 1000.0, 2000.0, 3500.0, 6000.0, 10000.0, 14000.0, 20000.0 },
                &.{ -10.5, -10.0, -7.8, -4.0, -0.5, 1.5, 0.5, 0.5, 0.5 },
            );

            // Frequency-dependent tone-masking-noise (TMN) and noise-masking-tone (NMT) offsets:
            // High precision on narrow low/mid auditory filters (0..1 kHz), smoothly relaxing
            // above 3 kHz where critical bands widen and broadband masking dominates.
            model.long_tmn_db[b] = @floatCast(piecewiseLinear(
                f_mid,
                &.{ 0.0, 250.0, 1000.0, 3000.0, 6000.0, 12000.0, 16000.0, 20000.0 },
                &.{ 32.5, 32.0, 26.0, 19.0, 14.5, 11.8, 9.5, 5.5 },
            ) + tilt_db);
            model.long_nmt_db[b] = @floatCast(piecewiseLinear(
                f_mid,
                &.{ 0.0, 250.0, 1000.0, 3000.0, 6000.0, 12000.0, 16000.0, 20000.0 },
                &.{ 25.5, 25.0, 18.5, 11.5, 8.0, 6.2, 4.8, 2.5 },
            ) + tilt_db);
        }

        buildSpreadMatrix(
            max_sfb_long,
            long_tbl.num_sfb,
            &bark_long,
            &width_long,
            &model.spread_long,
            &model.spread_long_start,
            &model.spread_long_end,
        );

        // 2. Precompute short SFB Bark geometry, ATH floor, s2l map, and spreading matrix.
        var bark_short: [max_sfb_short]f64 = @splat(0.0);
        var width_short: [max_sfb_short]f64 = @splat(1.0);
        const short_bin_hz = fs / 256.0;

        for (0..short_tbl.num_sfb) |b| {
            const start: usize = short_tbl.offsets[b];
            const end: usize = short_tbl.offsets[b + 1];
            const width_f: f64 = @floatFromInt(end - start);
            width_short[b] = width_f;

            const f_lo = (@as(f64, @floatFromInt(start)) + 0.5) * short_bin_hz;
            const f_hi = (@as(f64, @floatFromInt(end)) - 0.5) * short_bin_hz;
            const f_mid = 0.5 * (f_lo + f_hi);
            const z_lo = hzToBark(f_lo);
            const z_hi = hzToBark(f_hi);
            const dz = @max(z_hi - z_lo, 0.35);
            bark_short[b] = 0.5 * (z_lo + z_hi);

            var min_ath_db: f64 = 250.0;
            for (start..end) |line| {
                const freq = (@as(f64, @floatFromInt(line)) + 0.5) * short_bin_hz;
                min_ath_db = @min(min_ath_db, athFloorDbSpl(freq, sample_rate, stereo_equiv_bps));
            }
            const ath_power_db = zero_spl_long_db + short_energy_shift_db + min_ath_db - ath_headroom_db;
            model.ath_short[b] = @floatCast(std.math.pow(f64, 10.0, ath_power_db * 0.1) * dz);

            // Frequency-weighted short-block masking offset (+ 3.01 dB complex-to-MDCT conversion).
            const short_tilt_db = low_rate_tilt_t * piecewiseLinear(
                f_mid,
                &.{ 0.0, 500.0, 2000.0, 4000.0, 8000.0, 14000.0, 20000.0 },
                &.{ -6.0, -5.5, -2.5, 0.0, 1.0, 1.2, 1.0 },
            );
            const short_db = piecewiseLinear(
                f_mid,
                &.{ 0.0, 500.0, 2000.0, 6000.0, 12000.0, 20000.0 },
                &.{ 22.0, 20.0, 15.0, 11.5, 9.0, 6.0 },
            ) + short_tilt_db + 3.0103;
            model.short_offset_lin[b] = @floatCast(std.math.pow(f64, 10.0, -short_db * 0.1));

            // Map short SFB to its exact overlapping long SFB range `[l_start, l_end)`
            // covering long MDCT bins `[ls, le) = [start * 8, end * 8)`.
            const ls: usize = @min(start * 8, 1024);
            const le: usize = @min(end * 8, 1024);
            var l_start: usize = long_tbl.num_sfb;
            var l_end: usize = 0;
            for (0..long_tbl.num_sfb) |lb| {
                const l_lo: usize = long_tbl.offsets[lb];
                const l_hi: usize = long_tbl.offsets[lb + 1];
                if (l_hi > ls and l_lo < le) {
                    if (l_start == long_tbl.num_sfb) l_start = lb;
                    l_end = lb + 1;
                }
            }
            if (l_start >= l_end) {
                l_start = 0;
                l_end = @min(@as(usize, 1), long_tbl.num_sfb);
            }
            model.short_to_long_start[b] = @intCast(l_start);
            model.short_to_long_end[b] = @intCast(l_end);
            model.short_long_bin_start[b] = @intCast(ls);
            model.short_long_bin_end[b] = @intCast(le);
        }

        buildSpreadMatrix(
            max_sfb_short,
            short_tbl.num_sfb,
            &bark_short,
            &width_short,
            &model.spread_short,
            &model.spread_short_start,
            &model.spread_short_end,
        );

        for (&model.prev_long_thr) |*row| {
            @memcpy(row, &model.ath_long);
        }

        return model;
    }

    pub fn reset(self: *PsyModel) void {
        for (&self.prev_long_energy) |*row| @memset(row, 0.0);
        for (&self.last_long_mdct_energy) |*row| @memset(row, 0.0);
        for (&self.prev_long_thr) |*row| @memcpy(row, &self.ath_long);
        @memset(&self.prev_was_long, false);
        for (&self.prev_long_mag) |*row| @memset(row, 0.0);
        for (&self.energy_hist_sqrt) |*ch_h| {
            for (ch_h) |*b_h| @memset(b_h, 0.0);
        }
        @memset(&self.energy_hist_pos, 0);
        @memset(&self.energy_hist_len, 0);
        for (&self.prev_band_tonality) |*row| @memset(row, 0.0);
        @memset(&self.last_max_leak_boost_db, 0.0);
    }

    /// Analyzes a long-block channel (`only_long`, `long_start`, or `long_stop`),
    /// writes MDCT-domain masking thresholds into `out_thresholds[0..max_sfb]`,
    /// and returns the channel's estimated perceptual entropy (PE).
    pub fn analyzeLong(
        self: *PsyModel,
        ch: usize,
        mdct_spec: *const [1024]f32,
        mdst_spec: ?*const [1024]f32,
        swb_offsets: []const u16,
        max_sfb: usize,
        out_thresholds: *[frame.max_grouped_sfb]f32,
    ) f32 {
        const n_sfb = @min(max_sfb, self.num_long_sfb);
        var complex_energy: [max_sfb_long]f32 = @splat(0.0);
        var mdct_energy: [max_sfb_long]f32 = @splat(0.0);
        var tonal_energy: [max_sfb_long]f32 = @splat(0.0);
        var band_db: [max_sfb_long]f32 = @splat(0.0);
        var leak_boost_db: [max_sfb_long]f32 = @splat(0.0);
        var peak_prom_db: [max_sfb_long]f32 = @splat(0.0);

        const is_full_mode = (mdst_spec != null);
        const hist_pos: usize = self.energy_hist_pos[ch];
        const hist_len: usize = @min(@as(usize, self.energy_hist_len[ch]) + 1, stationarity_frames);
        const prev_long = self.prev_was_long[ch];

        const eps: f32 = 1.0;
        const eps8: simd.F32x8 = @splat(eps);
        const eps4: simd.F32x4 = @splat(eps);
        const log10_scale: f32 = 3.010299956639812; // 10 / log2(10)

        // 1. Per-SFB complex power, MDCT power, SFM, inter-frame MCLT magnitude correlation,
        //    and 8-frame band stationarity.
        for (0..n_sfb) |b| {
            const start: usize = swb_offsets[b];
            const end: usize = swb_offsets[b + 1];
            std.debug.assert((end - start) % 4 == 0);
            const width_f: f32 = @floatFromInt(end - start);

            var sum_p: f32 = 0.0;
            var sum_m: f32 = 0.0;
            var sum_log_p: f32 = 0.0;
            var sfm: f32 = 1.0;
            var mag_corr_sq: f32 = 0.0;

            if (mdst_spec) |mdst| {
                var acc_m8: simd.F32x8 = @splat(0.0);
                var acc_p8: simd.F32x8 = @splat(0.0);
                var acc_l8: simd.F32x8 = @splat(0.0);
                var acc_c8: simd.F32x8 = @splat(0.0);
                var acc_prev8: simd.F32x8 = @splat(0.0);
                var acc_cp8: simd.F32x8 = @splat(0.0);
                var acc_pp8: simd.F32x8 = @splat(0.0);

                var k: usize = start;
                while (k + 8 <= end) : (k += 8) {
                    const r = simd.sanitizeFiniteVector(8, mdct_spec[k..][0..8].*);
                    const im = simd.sanitizeFiniteVector(8, mdst[k..][0..8].*);
                    const m2 = simd.sanitizeFiniteVector(8, r * r);
                    const p = simd.sanitizeFiniteVector(8, simd.mulAdd(simd.F32x8, im, im, m2));
                    const mag = @sqrt(p);
                    const pmag: simd.F32x8 = self.prev_long_mag[ch][k..][0..8].*;
                    self.prev_long_mag[ch][k..][0..8].* = mag;

                    acc_m8 += m2;
                    acc_p8 += p;
                    acc_l8 += simd.fastLnVector(8, p + eps8);
                    acc_c8 += mag;
                    acc_prev8 += pmag;
                    acc_cp8 = simd.mulAdd(simd.F32x8, mag, pmag, acc_cp8);
                    acc_pp8 = simd.mulAdd(simd.F32x8, pmag, pmag, acc_pp8);
                }
                sum_m = @reduce(.Add, acc_m8);
                sum_p = @reduce(.Add, acc_p8);
                sum_log_p = @reduce(.Add, acc_l8);
                var sum_c: f32 = @reduce(.Add, acc_c8);
                var sum_prev: f32 = @reduce(.Add, acc_prev8);
                var sum_cp: f32 = @reduce(.Add, acc_cp8);
                var sum_pp: f32 = @reduce(.Add, acc_pp8);

                if (k + 4 <= end) {
                    const r = simd.sanitizeFiniteVector(4, mdct_spec[k..][0..4].*);
                    const im = simd.sanitizeFiniteVector(4, mdst[k..][0..4].*);
                    const m2 = simd.sanitizeFiniteVector(4, r * r);
                    const p = simd.sanitizeFiniteVector(4, simd.mulAdd(simd.F32x4, im, im, m2));
                    const mag = @sqrt(p);
                    const pmag: simd.F32x4 = self.prev_long_mag[ch][k..][0..4].*;
                    self.prev_long_mag[ch][k..][0..4].* = mag;

                    sum_m += @reduce(.Add, m2);
                    sum_p += @reduce(.Add, p);
                    sum_log_p += @reduce(.Add, simd.fastLnVector(4, p + eps4));
                    sum_c += @reduce(.Add, mag);
                    sum_prev += @reduce(.Add, pmag);
                    sum_cp += @reduce(.Add, mag * pmag);
                    sum_pp += @reduce(.Add, pmag * pmag);
                }
                if (!std.math.isFinite(sum_p)) sum_p = 0.0;
                if (!std.math.isFinite(sum_m)) sum_m = 0.0;
                sfm = computeBandSfm(sum_p, sum_log_p, width_f, eps);

                // Inter-frame MCLT magnitude Pearson correlation squared (r^2 in [0, 1]).
                if (prev_long and sum_p > self.ath_long[b] and sum_pp > 1.0) {
                    const cov = width_f * sum_cp - sum_c * sum_prev;
                    if (cov > 0.0) {
                        const var_c = width_f * sum_p - sum_c * sum_c;
                        const var_p = width_f * sum_pp - sum_prev * sum_prev;
                        const denom = var_c * var_p;
                        if (std.math.isFinite(denom) and denom > 1e-6) {
                            mag_corr_sq = std.math.clamp((cov * cov) / denom, 0.0, 1.0);
                        }
                    }
                }
            } else {
                // Single-plane (MDCT-only) fast path.
                const pairs_f: f32 = width_f * 0.5;
                var acc_m4: simd.F32x4 = @splat(0.0);
                var acc_l4: simd.F32x4 = @splat(0.0);
                var k: usize = start;
                while (k + 8 <= end) : (k += 8) {
                    const r = simd.sanitizeFiniteVector(8, mdct_spec[k..][0..8].*);
                    const sq = r * r;
                    const ev = @shuffle(f32, sq, undefined, [4]i32{ 0, 2, 4, 6 });
                    const od = @shuffle(f32, sq, undefined, [4]i32{ 1, 3, 5, 7 });
                    const pair_e = simd.sanitizeFiniteVector(4, ev + od);
                    acc_m4 += pair_e;
                    acc_l4 += simd.fastLnVector(4, pair_e + eps4);
                }
                sum_m = @reduce(.Add, acc_m4);
                sum_log_p = @reduce(.Add, acc_l4);

                if (k + 4 <= end) {
                    const r = simd.sanitizeFiniteVector(4, mdct_spec[k..][0..4].*);
                    const sq = r * r;
                    const pair_e = simd.sanitizeFiniteVector(2, @Vector(2, f32){ sq[0] + sq[1], sq[2] + sq[3] });
                    sum_m += pair_e[0] + pair_e[1];
                    const l2 = simd.fastLnVector(2, pair_e + @as(@Vector(2, f32), @splat(eps)));
                    sum_log_p += l2[0] + l2[1];
                }
                if (!std.math.isFinite(sum_m)) sum_m = 0.0;
                sum_p = 2.0 * sum_m;
                if (!std.math.isFinite(sum_p)) sum_p = 0.0;
                sfm = computeBandSfm(sum_m, sum_log_p, pairs_f, eps);
            }

            complex_energy[b] = sum_p;
            mdct_energy[b] = sum_m;
            self.last_long_mdct_energy[ch][b] = sum_m;

            // Narrow 4-line low-frequency bands have wider main-lobe leakage, so adjust SFM cutoff.
            const sfm_ceil: f32 = if (end - start <= 4) 0.72 else if (end - start <= 8) 0.65 else 0.58;
            var t_est = std.math.clamp(1.0 - (sfm / sfm_ceil), 0.0, 1.0);

            if (is_full_mode) {
                // 8-frame band stationarity: `(sum sqrt(E))^4 / (N * sum E)^2`.
                // Unused history slots (`hist_len..8`) are zero-initialized so one `F32x8`
                // load computes the exact `l1`/`l2` sums for any `hist_len in 2..8`.
                self.energy_hist_sqrt[ch][b][hist_pos] = @sqrt(sum_p);
                var stationarity: f32 = 0.0;
                if (hist_len >= 2 and sum_p > self.ath_long[b]) {
                    const hv: simd.F32x8 = self.energy_hist_sqrt[ch][b];
                    const l1: f32 = @reduce(.Add, hv);
                    const l2: f32 = @reduce(.Add, hv * hv);
                    const nf: f32 = @floatFromInt(hist_len);
                    if (l2 > 1.0) {
                        const ratio = @min(0.99, l1 / @sqrt(nf * l2 + 1e-12));
                        const r2 = ratio * ratio;
                        stationarity = r2 * r2;
                    }
                }
                // Fuse SFM, inter-frame MCLT magnitude correlation, and 8-frame stationarity.
                const corr_tonal = 0.55 * mag_corr_sq;
                const stat_tonal = stationarity * self.prev_band_tonality[ch][b];
                t_est = std.math.clamp(@max(t_est, @max(corr_tonal, stat_tonal)), 0.0, 1.0);
                self.prev_band_tonality[ch][b] = t_est;
            } else if (prev_long and sum_p > self.ath_long[b]) {
                const prev_e = self.prev_long_energy[ch][b];
                if (prev_e > 0.5 * sum_p and prev_e < 2.0 * sum_p) {
                    t_est = @min(1.0, t_est + 0.15);
                }
            }

            tonal_energy[b] = sum_p * t_est;
        }

        // Batch-vectorized `band_db` log2 conversion (`10 * log10(max(E, 1))`) for heuristics.
        if (is_full_mode) {
            const ones8: simd.F32x8 = @splat(1.0);
            const scale8: simd.F32x8 = @splat(log10_scale);
            var b_idx: usize = 0;
            while (b_idx + 8 <= n_sfb) : (b_idx += 8) {
                const ev: simd.F32x8 = complex_energy[b_idx..][0..8].*;
                band_db[b_idx..][0..8].* = simd.fastLog2Vector(8, @max(ev, ones8)) * scale8;
            }
            if (b_idx + 4 <= n_sfb) {
                const ev: simd.F32x4 = complex_energy[b_idx..][0..4].*;
                band_db[b_idx..][0..4].* = simd.fastLog2Vector(4, @max(ev, @as(simd.F32x4, @splat(1.0)))) * @as(simd.F32x4, @splat(log10_scale));
                b_idx += 4;
            }
            while (b_idx < n_sfb) : (b_idx += 1) {
                band_db[b_idx] = @log2(@max(complex_energy[b_idx], 1.0)) * log10_scale;
            }
        }

        if (is_full_mode) {
            self.energy_hist_pos[ch] = @intCast((hist_pos + 1) % stationarity_frames);
            self.energy_hist_len[ch] = @intCast(hist_len);
            self.last_max_leak_boost_db[ch] = heuristics.computeLeakBoostDb(
                n_sfb,
                &band_db,
                &self.long_freq_hz,
                &leak_boost_db,
            );
            heuristics.computePeakProminenceDb(
                n_sfb,
                &band_db,
                &self.long_bark,
                &self.long_freq_hz,
                &self.long_ath_db,
                &peak_prom_db,
            );
        } else {
            self.last_max_leak_boost_db[ch] = 0.0;
        }

        // Scale fine-detail threshold boosts smoothly with per-channel bitrate so
        // bit-starved rates (e.g. 64 kbps stereo) don't skew waterfilling away from
        // the core spectrum, while >= 64 kbps/ch gets full precision protection.
        const detail_scale: f32 = if (is_full_mode)
            std.math.clamp((@as(f32, @floatFromInt(self.effective_per_ch_bps)) - 24_000.0) / 40_000.0, 0.20, 1.0)
        else
            0.0;
        const hi_rate_t: f32 = if (is_full_mode and self.effective_per_ch_bps >= 110_000)
            std.math.clamp((@as(f32, @floatFromInt(self.effective_per_ch_bps)) - 110_000.0) / 50_000.0, 0.0, 1.0)
        else
            0.0;
        const low_rate_starved = self.effective_per_ch_bps < 28_000;
        const mid_low_rate = self.effective_per_ch_bps < 40_000;

        // 2. Convolve complex band energies with sparse Bark spreading matrix, then batch-
        //    evaluate masking exponentials & PE logs with portable SIMD `fastExp2Vector`/`fastLog2Vector`.
        const complex_to_mdct_db: f32 = 3.0103; // MDCT carries half of complex (MDCT^2 + MDST^2) power
        const db_to_log2_pow: f32 = -0.33219280948873623; // -log2(10) / 10

        var spread_e_arr: [max_sfb_long]f32 = @splat(0.0);
        var exp_arg_arr: [max_sfb_long]f32 = @splat(0.0);

        for (0..n_sfb) |dst| {
            const row = &self.spread_long[dst];
            const src_start: usize = self.spread_long_start[dst];
            const src_end: usize = @min(@as(usize, self.spread_long_end[dst]), n_sfb);

            var acc_e8: simd.F32x8 = @splat(0.0);
            var acc_t8: simd.F32x8 = @splat(0.0);
            var src: usize = src_start;
            while (src + 8 <= src_end) : (src += 8) {
                const wv: simd.F32x8 = row[src..][0..8].*;
                const ev: simd.F32x8 = complex_energy[src..][0..8].*;
                const tv: simd.F32x8 = tonal_energy[src..][0..8].*;
                acc_e8 = simd.mulAdd(simd.F32x8, wv, ev, acc_e8);
                acc_t8 = simd.mulAdd(simd.F32x8, wv, tv, acc_t8);
            }
            var spread_e: f32 = @reduce(.Add, acc_e8);
            var spread_tonal_num: f32 = @reduce(.Add, acc_t8);
            while (src < src_end) : (src += 1) {
                const w = row[src];
                spread_e += w * complex_energy[src];
                spread_tonal_num += w * tonal_energy[src];
            }

            const eff_tonal = if (spread_e > 1.0)
                std.math.clamp(spread_tonal_num / spread_e, 0.0, 1.0)
            else
                0.0;

            // Order-4 intra-SFB spectral ParCor micro-transient tightening on wide long bands.
            const start: usize = swb_offsets[dst];
            const end: usize = swb_offsets[dst + 1];
            const micro_db: f32 = if (is_full_mode and (end - start) >= 12 and mdct_energy[dst] > self.ath_long[dst])
                heuristics.computeMicroTransientTightenDb(mdct_spec[start..end])
            else
                0.0;

            const raw_boost_db = 0.65 * leak_boost_db[dst] + 0.70 * peak_prom_db[dst] + 0.65 * micro_db;
            const extra_db: f32 = if (is_full_mode)
                (@min(4.5, raw_boost_db) - 0.60) * detail_scale + hi_rate_t * 0.55
            else
                0.0;

            const offset_db = eff_tonal * self.long_tmn_db[dst] +
                (1.0 - eff_tonal) * self.long_nmt_db[dst] +
                complex_to_mdct_db + extra_db;
            spread_e_arr[dst] = spread_e;
            exp_arg_arr[dst] = offset_db * db_to_log2_pow;
        }

        // Batch-vectorized `spread_e * 2^(offset_db * db_to_log2_pow)`.
        var raw_thr_arr: [max_sfb_long]f32 = @splat(0.0);
        {
            var b_idx: usize = 0;
            while (b_idx + 8 <= n_sfb) : (b_idx += 8) {
                const se: simd.F32x8 = spread_e_arr[b_idx..][0..8].*;
                const ea: simd.F32x8 = exp_arg_arr[b_idx..][0..8].*;
                raw_thr_arr[b_idx..][0..8].* = se * simd.fastExp2Vector(8, ea);
            }
            if (b_idx + 4 <= n_sfb) {
                const se: simd.F32x4 = spread_e_arr[b_idx..][0..4].*;
                const ea: simd.F32x4 = exp_arg_arr[b_idx..][0..4].*;
                raw_thr_arr[b_idx..][0..4].* = se * simd.fastExp2Vector(4, ea);
                b_idx += 4;
            }
            while (b_idx < n_sfb) : (b_idx += 1) {
                raw_thr_arr[b_idx] = spread_e_arr[b_idx] * @exp2(exp_arg_arr[b_idx]);
            }
        }

        var pe_ratio_arr: [max_sfb_long]f32 = @splat(1.0);
        var pe_weight_arr: [max_sfb_long]f32 = @splat(0.0);

        for (0..n_sfb) |dst| {
            var thr = raw_thr_arr[dst];

            // Long-block pre-echo control: on sudden energy increases (> +4 dB), limit
            // threshold growth to at most +3 dB above the previous frame's threshold,
            // bounded to at most -9 dB tightening so one onset band never starves a frame.
            if (prev_long and complex_energy[dst] > 2.5 * self.prev_long_energy[ch][dst]) {
                thr = @max(thr * 0.125, @min(thr, 2.0 * self.prev_long_thr[ch][dst]));
            }

            // Signal-relative mask floor: prevents excessive upward spreading from masking
            // an active band below its own local SNR floor (disabled when bit-starved).
            const e_m = mdct_energy[dst];
            if (is_full_mode and !low_rate_starved and e_m > self.ath_long[dst]) {
                // -5 dB (`10^-0.5`) below 8 kHz, -3 dB (`10^-0.3`) above 8 kHz at >= 40k/ch;
                // gently relaxed (-4 dB / -2.5 dB) at 28..40k/ch instead of turning off abruptly.
                const rel_mul: f32 = if (mid_low_rate)
                    (if (self.long_freq_hz[dst] < 8000.0) 0.39810717 else 0.56234132)
                else
                    (if (self.long_freq_hz[dst] < 8000.0) 0.316227766 else 0.501187234);
                const rel_cap = @max(self.ath_long[dst], e_m * rel_mul);
                thr = @min(thr, rel_cap);
            }

            thr = if (std.math.isFinite(thr)) @max(thr, self.ath_long[dst]) else self.ath_long[dst];
            out_thresholds[dst] = thr;

            // Update history for next frame.
            self.prev_long_energy[ch][dst] = complex_energy[dst];
            self.prev_long_thr[ch][dst] = thr;

            // Prepare perceptual entropy ratio (`log2(1.0) == 0.0` for masked bands).
            if (std.math.isFinite(e_m) and e_m > thr) {
                const width_f: f32 = @floatFromInt(swb_offsets[dst + 1] - swb_offsets[dst]);
                pe_ratio_arr[dst] = e_m / thr;
                pe_weight_arr[dst] = 0.5 * width_f;
            }
        }

        // Batch-vectorized perceptual entropy reduction.
        var pe: f32 = 0.0;
        {
            var pe_v8: simd.F32x8 = @splat(0.0);
            var b_idx: usize = 0;
            while (b_idx + 8 <= n_sfb) : (b_idx += 8) {
                const rv: simd.F32x8 = pe_ratio_arr[b_idx..][0..8].*;
                const wv: simd.F32x8 = pe_weight_arr[b_idx..][0..8].*;
                pe_v8 = simd.mulAdd(simd.F32x8, wv, simd.fastLog2Vector(8, rv), pe_v8);
            }
            pe = @reduce(.Add, pe_v8);
            if (b_idx + 4 <= n_sfb) {
                const rv: simd.F32x4 = pe_ratio_arr[b_idx..][0..4].*;
                const wv: simd.F32x4 = pe_weight_arr[b_idx..][0..4].*;
                pe += @reduce(.Add, wv * simd.fastLog2Vector(4, rv));
                b_idx += 4;
            }
            while (b_idx < n_sfb) : (b_idx += 1) {
                if (pe_weight_arr[b_idx] > 0.0) {
                    pe += pe_weight_arr[b_idx] * @log2(pe_ratio_arr[b_idx]);
                }
            }
        }

        for (n_sfb..self.num_long_sfb) |dst| {
            self.prev_long_energy[ch][dst] = 0.0;
            self.last_long_mdct_energy[ch][dst] = 0.0;
            self.prev_long_thr[ch][dst] = self.ath_long[dst];
            if (is_full_mode) {
                self.energy_hist_sqrt[ch][dst][hist_pos] = 0.0;
            }
        }
        self.prev_was_long[ch] = true;
        return pe;
    }

    /// Computes per-window short-block energies and masking thresholds for channel `ch`
    /// BEFORE window grouping, storing results inside `self.short_band_energy[ch]` and
    /// `self.short_win_thr[ch]`. Call `finalizeShortChannel` after determining `grouping`.
    ///
    /// When `aux_long_mdct` is supplied (parallel long-MDCT on `EIGHT_SHORT` frames),
    /// narrowband tonal components detected in the long spectrum tighten the corresponding
    /// short SFB threshold to prevent short-window frequency smearing from masking tones.
    pub fn prepareShortChannel(
        self: *PsyModel,
        ch: usize,
        mdct_spec: *const [1024]f32,
        mdst_spec: ?*const [1024]f32,
        aux_long_mdct: ?*const [1024]f32,
        swb_offsets: []const u16,
        max_sfb: usize,
    ) void {
        const n_sfb = @min(max_sfb, self.num_short_sfb);
        const is_full_mode = (mdst_spec != null);
        const prev_was_long = self.prev_was_long[ch];

        var complex_e: [frame.max_short_windows][max_sfb_short]f32 = @splat(@splat(0.0));

        // Optional parallel long-MDCT tonal protection factor per short SFB (`<= 1.0`).
        var tonal_short_mul: [max_sfb_short]f32 = @splat(1.0);
        if (aux_long_mdct) |long_m| {
            for (0..n_sfb) |b| {
                const ls: usize = self.short_long_bin_start[b];
                const le: usize = self.short_long_bin_end[b];
                if (le <= ls) continue;
                var sum_v8: simd.F32x8 = @splat(0.0);
                var peak_v8: simd.F32x8 = @splat(0.0);
                var k: usize = ls;
                while (k + 8 <= le) : (k += 8) {
                    const x = simd.sanitizeFiniteVector(8, long_m[k..][0..8].*);
                    const p = simd.sanitizeFiniteVector(8, x * x);
                    sum_v8 += p;
                    peak_v8 = @max(peak_v8, p);
                }
                var e_long: f32 = @reduce(.Add, sum_v8);
                var peak_long: f32 = @reduce(.Max, peak_v8);
                while (k < le) : (k += 1) {
                    const x = long_m[k];
                    const sq = if (std.math.isFinite(x)) x * x else 0.0;
                    const p = if (std.math.isFinite(sq)) sq else 0.0;
                    e_long += p;
                    if (p > peak_long) peak_long = p;
                }
                if (!std.math.isFinite(e_long) or e_long <= 0.0) continue;
                var ath_sum: f32 = 0.0;
                const l_start: usize = self.short_to_long_start[b];
                const l_end: usize = self.short_to_long_end[b];
                for (l_start..l_end) |lb| ath_sum += self.ath_long[lb];
                if (e_long > ath_sum * 4.0 and peak_long > 0.25 * e_long) {
                    // Sharp tonal peak present during a short frame: tighten short threshold
                    // up to -3.5 dB (`0.45x`) proportional to spectral peak concentration.
                    const conc = std.math.clamp((peak_long / e_long - 0.25) / 0.50, 0.0, 1.0);
                    tonal_short_mul[b] = 1.0 - 0.55 * conc;
                }
            }
        }

        for (0..frame.max_short_windows) |w| {
            const base = w * 128;
            for (0..n_sfb) |b| {
                const start: usize = swb_offsets[b];
                const end: usize = swb_offsets[b + 1];
                std.debug.assert((end - start) % 4 == 0);
                var sum_m: f32 = 0.0;
                var sum_p: f32 = 0.0;
                if (mdst_spec) |mdst| {
                    var acc_m4: simd.F32x4 = @splat(0.0);
                    var acc_p4: simd.F32x4 = @splat(0.0);
                    var k: usize = start;
                    while (k + 4 <= end) : (k += 4) {
                        const r = simd.sanitizeFiniteVector(4, mdct_spec[base + k ..][0..4].*);
                        const im = simd.sanitizeFiniteVector(4, mdst[base + k ..][0..4].*);
                        const m2 = simd.sanitizeFiniteVector(4, r * r);
                        const p = simd.sanitizeFiniteVector(4, simd.mulAdd(simd.F32x4, im, im, m2));
                        acc_m4 += m2;
                        acc_p4 += p;
                    }
                    sum_m = @reduce(.Add, acc_m4);
                    sum_p = @reduce(.Add, acc_p4);
                } else {
                    var acc_m4: simd.F32x4 = @splat(0.0);
                    var k: usize = start;
                    while (k + 4 <= end) : (k += 4) {
                        const r = simd.sanitizeFiniteVector(4, mdct_spec[base + k ..][0..4].*);
                        acc_m4 += simd.sanitizeFiniteVector(4, r * r);
                    }
                    sum_m = @reduce(.Add, acc_m4);
                    sum_p = 2.0 * sum_m;
                }
                self.short_band_energy[ch][w][b] = if (std.math.isFinite(sum_m)) sum_m else 0.0;
                complex_e[w][b] = if (std.math.isFinite(sum_p)) sum_p else 0.0;
            }
        }

        // Bark spreading + bounded cross-transition (`LONG_START -> w0`) & within-frame
        // 2-window pre-echo clamping + forward post-masking + signal-relative & ATH floors.
        for (0..frame.max_short_windows) |w| {
            for (0..n_sfb) |dst| {
                const row = &self.spread_short[dst];
                const src_start: usize = self.spread_short_start[dst];
                const src_end: usize = @min(@as(usize, self.spread_short_end[dst]), n_sfb);
                var acc8: simd.F32x8 = @splat(0.0);
                var src: usize = src_start;
                while (src + 8 <= src_end) : (src += 8) {
                    const wv: simd.F32x8 = row[src..][0..8].*;
                    const ev: simd.F32x8 = complex_e[w][src..][0..8].*;
                    acc8 = simd.mulAdd(simd.F32x8, wv, ev, acc8);
                }
                var spread_e: f32 = @reduce(.Add, acc8);
                if (src + 4 <= src_end) {
                    const wv: simd.F32x4 = row[src..][0..4].*;
                    const ev: simd.F32x4 = complex_e[w][src..][0..4].*;
                    spread_e += @reduce(.Add, wv * ev);
                    src += 4;
                }
                while (src < src_end) : (src += 1) {
                    spread_e += row[src] * complex_e[w][src];
                }

                var thr = spread_e * self.short_offset_lin[dst] * tonal_short_mul[dst];
                const pe_floor = thr * 0.25; // cap short-window pre-echo tightening at -6 dB

                // Cross-transition `LONG_START -> w0` pre-echo clamp using exact Parseval sum
                // over all overlapping long SFBs (`1/64` long-to-short power scale).
                if (w == 0 and is_full_mode and prev_was_long) {
                    const l_start: usize = self.short_to_long_start[dst];
                    const l_end: usize = self.short_to_long_end[dst];
                    var prev_e_sum: f32 = 0.0;
                    var prev_thr_sum: f32 = 0.0;
                    for (l_start..l_end) |lb| {
                        prev_e_sum += self.prev_long_energy[ch][lb];
                        prev_thr_sum += self.prev_long_thr[ch][lb];
                    }
                    const pscale: f32 = @floatCast(short_parseval_scale);
                    const prev_e_eq = prev_e_sum * pscale;
                    const prev_thr_eq = prev_thr_sum * pscale;
                    if (complex_e[0][dst] > 2.5 * prev_e_eq) {
                        thr = @max(pe_floor, @min(thr, 2.0 * prev_thr_eq));
                    }
                }

                if (w > 0) {
                    // Within-frame 2-window short pre-echo clamp on sudden attack jumps.
                    if (is_full_mode) {
                        if (complex_e[w][dst] > 2.5 * complex_e[w - 1][dst]) {
                            thr = @max(pe_floor, @min(thr, 2.0 * self.short_win_thr[ch][w - 1][dst]));
                        }
                        if (w >= 2 and complex_e[w][dst] > 4.0 * complex_e[w - 2][dst]) {
                            thr = @max(pe_floor, @min(thr, 4.0 * self.short_win_thr[ch][w - 2][dst]));
                        }
                    }
                    // Post-masking (forward in time only, never pre-masking): decay ~ -9 dB / 2.7 ms.
                    thr = @max(thr, 0.12 * self.short_win_thr[ch][w - 1][dst]);
                }

                // Signal-relative short floor (-6 dB at >=40k/ch, -5 dB at 28..40k/ch).
                const e_m = self.short_band_energy[ch][w][dst];
                if (is_full_mode and self.effective_per_ch_bps >= 28_000 and e_m > self.ath_short[dst]) {
                    const s_rel_mul: f32 = if (self.effective_per_ch_bps >= 40_000) 0.25 else 0.316227766;
                    thr = @min(thr, @max(self.ath_short[dst], e_m * s_rel_mul));
                }

                thr = if (std.math.isFinite(thr)) @max(thr, self.ath_short[dst]) else self.ath_short[dst];
                self.short_win_thr[ch][w][dst] = thr;
            }
        }
        self.prev_was_long[ch] = false;
        self.energy_hist_pos[ch] = 0;
        self.energy_hist_len[ch] = 0;
        for (&self.energy_hist_sqrt[ch]) |*band_hist| @memset(band_hist, 0.0);
        @memset(&self.prev_band_tonality[ch], 0.0);
        self.last_max_leak_boost_db[ch] = 0.0;
    }

    /// Combines per-window short thresholds according to `grouping` into
    /// `out_thresholds[0 .. grouping.num_groups * max_sfb]`, using the minimum
    /// sub-window threshold in each group (`g_len * min_thr`) with extra protection for
    /// isolated length-1 attack groups to eliminate pre-echo.
    /// Returns estimated perceptual entropy (PE) for this short-block channel.
    pub fn finalizeShortChannel(
        self: *const PsyModel,
        ch: usize,
        grouping: block_switch.ShortGrouping,
        swb_offsets: []const u16,
        max_sfb: usize,
        out_thresholds: *[frame.max_grouped_sfb]f32,
    ) f32 {
        const n_sfb = @min(max_sfb, self.num_short_sfb);
        var pe: f32 = 0.0;
        var win_base: usize = 0;

        for (0..grouping.num_groups) |g| {
            const g_len: usize = grouping.group_lengths[g];
            const g_len_f: f32 = @floatFromInt(g_len);
            // Protect length-1 isolated attack groups slightly tighter than multi-window groups.
            const len_scale: f32 = if (g_len == 1) 0.85 else 1.0;

            for (0..n_sfb) |b| {
                var min_thr: f32 = std.math.inf(f32);
                var group_e: f32 = 0.0;
                for (0..g_len) |w| {
                    min_thr = @min(min_thr, self.short_win_thr[ch][win_base + w][b]);
                    group_e += self.short_band_energy[ch][win_base + w][b];
                }
                const group_thr = if (std.math.isFinite(min_thr))
                    @max(g_len_f * min_thr * len_scale, self.ath_short[b] * g_len_f)
                else
                    self.ath_short[b] * g_len_f;
                out_thresholds[g * max_sfb + b] = group_thr;

                if (std.math.isFinite(group_e) and std.math.isFinite(group_thr) and group_e > group_thr and group_thr > 0.0) {
                    const lines_f: f32 = @floatFromInt((swb_offsets[b + 1] - swb_offsets[b]) * g_len);
                    pe += 0.5 * lines_f * @log2(group_e / group_thr);
                }
            }
            win_base += g_len;
        }
        return pe;
    }
};

inline fn computeBandSfm(sum_energy: f32, sum_log: f32, count: f32, eps: f32) f32 {
    const am = (sum_energy / count) + eps;
    const gm = @exp(sum_log / count);
    const raw_sfm = if (std.math.isFinite(gm) and std.math.isFinite(am) and am > 0.0) gm / am else 1.0;
    return std.math.clamp(raw_sfm, 0.0, 1.0);
}

test "PsyModel ATH rises at low/high extremes and Bark spreading protects tonal peaks without crushing highs" {
    const ath_mid = athFloorDbSpl(2000.0, 48000, 128000);
    const ath_low = athFloorDbSpl(40.0, 48000, 128000);
    const ath_hi = athFloorDbSpl(18000.0, 48000, 128000);
    try std.testing.expectApproxEqAbs(@as(f64, 22.0), ath_mid, 1e-6);
    try std.testing.expect(ath_low > ath_mid + 10.0);
    try std.testing.expect(ath_hi > ath_mid + 10.0);

    var psy_m = PsyModel.init(48000, 64_000);
    const long_tbl = sfb_tables.longTableForRate(48000);

    // Strong 100 Hz bass + quiet 10 kHz cymbal tone: bass must NOT mask 10 kHz!
    var mdct_spec: [1024]f32 = @splat(0.0);
    var mdst_spec: [1024]f32 = @splat(0.0);
    mdct_spec[4] = 8.0e6; // ~100 Hz (SFB 1)
    mdst_spec[4] = 8.0e6;
    mdct_spec[426] = 2.0e5; // ~10 kHz (SFB 39, -32 dB below bass)
    mdst_spec[426] = 2.0e5;

    var thr: [frame.max_grouped_sfb]f32 = @splat(0.0);
    const pe = psy_m.analyzeLong(0, &mdct_spec, &mdst_spec, long_tbl.offsets, 46, &thr);
    try std.testing.expect(pe > 50.0);

    // 100 Hz band (SFB 1) should have high SNR (> 20 dB below tone energy).
    const bass_e = mdct_spec[4] * mdct_spec[4];
    try std.testing.expect(thr[1] < bass_e * 0.02);

    // 10 kHz band (SFB 39) must remain unmasked (`thr[39] < cymbal_e * 0.05`) despite strong bass!
    const cymbal_e = mdct_spec[426] * mdct_spec[426];
    try std.testing.expect(thr[39] < cymbal_e * 0.05);
    try std.testing.expect(psy_m.last_max_leak_boost_db[0] > 3.0);
}

test "PsyModel short pre-echo clamp tightens sudden attack window and respects parallel long tone floor" {
    var psy_m = PsyModel.init(48000, 64_000);
    const short_tbl = sfb_tables.shortTableForRate(48000);

    var mdct_short: [1024]f32 = @splat(0.0);
    var mdst_short: [1024]f32 = @splat(0.0);
    // Quiet windows 0..2, sudden loud attack on window 3 in SFB 4 (~+9.5 dB energy jump).
    const s4 = short_tbl.offsets[4];
    const e4 = short_tbl.offsets[5];
    for (0..3) |w| {
        for (s4..e4) |k| {
            mdct_short[w * 128 + k] = 7000.0;
            mdst_short[w * 128 + k] = 7000.0;
        }
    }
    for (s4..e4) |k| {
        mdct_short[3 * 128 + k] = 15000.0;
        mdst_short[3 * 128 + k] = 15000.0;
    }

    psy_m.prepareShortChannel(0, &mdct_short, &mdst_short, null, short_tbl.offsets, 14);
    const thr_w2 = psy_m.short_win_thr[0][2][4];
    const thr_w3 = psy_m.short_win_thr[0][3][4];
    // Within-frame pre-echo clamp must tighten w=3 to <= 2x prev window's threshold on moderate attacks.
    try std.testing.expect(thr_w3 <= thr_w2 * 2.01);

    // Extreme +40 dB jump must remain bounded at the -6 dB pre-echo floor (not collapse to ATH).
    for (s4..e4) |k| {
        mdct_short[3 * 128 + k] = 500000.0;
        mdst_short[3 * 128 + k] = 500000.0;
    }
    psy_m.reset();
    psy_m.prepareShortChannel(0, &mdct_short, &mdst_short, null, short_tbl.offsets, 14);
    try std.testing.expect(psy_m.short_win_thr[0][3][4] > thr_w2 * 100.0);

    // Parallel long MDCT carrying a sharp narrowband tone inside SFB 4 tightens w=2 threshold.
    var aux_long: [1024]f32 = @splat(0.0);
    const l_bin = psy_m.short_long_bin_start[4] + 2;
    aux_long[l_bin] = 2.0e6;
    psy_m.reset();
    psy_m.prepareShortChannel(0, &mdct_short, &mdst_short, &aux_long, short_tbl.offsets, 14);
    try std.testing.expect(psy_m.short_win_thr[0][2][4] < thr_w2);

    // prev_long_thr initializes and resets to ath_long (not 1e12), including bands above n_sfb.
    psy_m.reset();
    for (0..psy_m.num_long_sfb) |b| {
        try std.testing.expectEqual(psy_m.ath_long[b], psy_m.prev_long_thr[0][b]);
    }
    var long_mdct: [1024]f32 = @splat(0.0);
    var long_mdst: [1024]f32 = @splat(0.0);
    var long_thr: [frame.max_grouped_sfb]f32 = undefined;
    const long_tbl = sfb_tables.longTableForRate(48000);
    _ = psy_m.analyzeLong(0, &long_mdct, &long_mdst, long_tbl.offsets, 20, &long_thr);
    for (20..psy_m.num_long_sfb) |b| {
        try std.testing.expectEqual(psy_m.ath_long[b], psy_m.prev_long_thr[0][b]);
    }
}

test "PsyModel clears energy_hist_sqrt after short blocks and above active max_sfb" {
    var psy_m = PsyModel.init(48000, 64_000);
    const long_tbl = sfb_tables.longTableForRate(48000);
    const short_tbl = sfb_tables.shortTableForRate(48000);

    var long_mdct: [1024]f32 = @splat(0.0);
    var long_mdst: [1024]f32 = @splat(0.0);
    var long_thr: [frame.max_grouped_sfb]f32 = @splat(0.0);
    for (0..1024) |k| {
        long_mdct[k] = 10000.0;
        long_mdst[k] = 10000.0;
    }

    // Fill all 8 history slots across all long bands.
    for (0..stationarity_frames) |_| {
        _ = psy_m.analyzeLong(0, &long_mdct, &long_mdst, long_tbl.offsets, long_tbl.num_sfb, &long_thr);
    }
    try std.testing.expectEqual(@as(u8, stationarity_frames), psy_m.energy_hist_len[0]);
    try std.testing.expect(psy_m.energy_hist_sqrt[0][5][7] > 0.0);

    // A short block must zero the entire per-channel stationarity history so the 8-wide
    // SIMD load in subsequent long frames never reads pre-transient slots [hist_len..8].
    var short_mdct: [1024]f32 = @splat(0.0);
    var short_mdst: [1024]f32 = @splat(0.0);
    psy_m.prepareShortChannel(0, &short_mdct, &short_mdst, null, short_tbl.offsets, short_tbl.num_sfb);
    try std.testing.expectEqual(@as(u8, 0), psy_m.energy_hist_len[0]);
    try std.testing.expectEqual(@as(u8, 0), psy_m.energy_hist_pos[0]);
    for (0..psy_m.num_long_sfb) |b| {
        for (0..stationarity_frames) |h| {
            try std.testing.expectEqual(@as(f32, 0.0), psy_m.energy_hist_sqrt[0][b][h]);
        }
    }

    // Shrinking max_sfb must zero the current history slot in tail bands above n_sfb.
    _ = psy_m.analyzeLong(0, &long_mdct, &long_mdst, long_tbl.offsets, long_tbl.num_sfb, &long_thr);
    const tail_band = long_tbl.num_sfb - 1;
    try std.testing.expect(psy_m.energy_hist_sqrt[0][tail_band][0] > 0.0);
    const next_pos: usize = psy_m.energy_hist_pos[0];
    psy_m.energy_hist_sqrt[0][tail_band][next_pos] = 999.0;
    _ = psy_m.analyzeLong(0, &long_mdct, &long_mdst, long_tbl.offsets, 20, &long_thr);
    try std.testing.expectEqual(@as(f32, 0.0), psy_m.energy_hist_sqrt[0][tail_band][next_pos]);
}

test {
    _ = heuristics;
}
