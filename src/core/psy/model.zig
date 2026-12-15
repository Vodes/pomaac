//! Bark-domain psychoacoustic model for AAC-LC (long and short blocks).
//!
//! Computes per-band masking thresholds using:
//! - Complex MDCT + MDST energy per scalefactor band
//! - Asymmetric Bark-domain spreading (width-normalized for zero SFB-step bias)
//! - Spectral-flatness tonality estimation (interpolating TMN and NMT offsets)
//! - Bitrate-adaptive absolute threshold of hearing (ATH) anchored to 16-bit full scale
//! - Temporal pre-echo protection on long blocks and per-group minimum thresholds on short blocks
//!
//! Zero heap allocations after `init`.

const std = @import("std");
const frame = @import("../bitstream/frame.zig");
const sfb_tables = @import("../tables/sfb.zig");
const simd = @import("../simd/ops.zig");
pub const block_switch = @import("block_switch.zig");

pub const max_channels: usize = 8;
pub const max_sfb_long: usize = frame.max_sfb_long; // 51
pub const max_sfb_short: usize = frame.max_sfb_short; // 15

/// Full-scale 16-bit sine wave (`A = 32768`, `96 dB SPL`) long-block MDCT energy:
/// `E_FS_long = 2 * 1024^2 * (32768^2 / 2) = 1.1259e15` -> `150.515 dB`.
/// Therefore `0 dB SPL` corresponds to `150.515 - 96.0 = 54.515 dB`.
const zero_spl_long_db: f64 = 54.515;
/// Short-block Parseval energy is `(128 / 1024)^2 = 1 / 64` (`-18.0618 dB`) of long-block energy.
const short_energy_shift_db: f64 = -18.0618;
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

    /// Per-band center Bark, TMN/NMT offsets (dB), and ATH floor (MDCT power units).
    long_tmn_db: [max_sfb_long]f32 = @splat(24.0),
    long_nmt_db: [max_sfb_long]f32 = @splat(11.0),
    short_offset_lin: [max_sfb_short]f32 = @splat(0.03),
    ath_long: [max_sfb_long]f32 = @splat(1e5),
    ath_short: [max_sfb_short]f32 = @splat(1e3),

    /// Width-normalized Bark spreading matrices: `spread[dst][src]` gives the exact
    /// linear multiplier from `src` band energy to `dst` band spread energy, along with
    /// tight per-row non-zero `[start, end)` bounds.
    spread_long: [max_sfb_long][max_sfb_long]f32 = @splat(@splat(0.0)),
    spread_long_start: [max_sfb_long]u8 = @splat(0),
    spread_long_end: [max_sfb_long]u8 = @splat(0),
    spread_short: [max_sfb_short][max_sfb_short]f32 = @splat(@splat(0.0)),
    spread_short_start: [max_sfb_short]u8 = @splat(0),
    spread_short_end: [max_sfb_short]u8 = @splat(0),

    /// Per-channel previous-frame long-block state for temporal pre-echo protection.
    prev_long_energy: [max_channels][max_sfb_long]f32 = @splat(@splat(0.0)),
    prev_long_thr: [max_channels][max_sfb_long]f32 = @splat(@splat(1e12)),
    prev_was_long: [max_channels]bool = @splat(false),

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
        };

        const fs: f64 = @floatFromInt(sample_rate);

        // 1. Precompute long SFB Bark geometry, ATH floor, TMN curve, and spreading matrix.
        var bark_long: [max_sfb_long]f64 = @splat(0.0);
        var width_long: [max_sfb_long]f64 = @splat(1.0);
        const long_bin_hz = fs / 2048.0;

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

            // Minimum ATH across lines in this SFB (matching psychoacoustic floor convention).
            var min_ath_db: f64 = 250.0;
            for (start..end) |line| {
                const freq = (@as(f64, @floatFromInt(line)) + 0.5) * long_bin_hz;
                min_ath_db = @min(min_ath_db, athFloorDbSpl(freq, sample_rate, stereo_equiv_bps));
            }
            const ath_power_db = zero_spl_long_db + min_ath_db - ath_headroom_db;
            model.ath_long[b] = @floatCast(std.math.pow(f64, 10.0, ath_power_db * 0.1) * dz);

            // Frequency-dependent tone-masking-noise (TMN) and noise-masking-tone (NMT) offsets:
            // High precision on narrow low/mid auditory filters (0..1 kHz), smoothly relaxing
            // above 3 kHz where critical bands widen and broadband masking dominates.
            model.long_tmn_db[b] = @floatCast(piecewiseLinear(
                f_mid,
                &.{ 0.0, 250.0, 1000.0, 3000.0, 6000.0, 12000.0, 16000.0, 20000.0 },
                &.{ 32.5, 32.0, 26.0, 19.0, 14.5, 11.8, 9.5, 5.5 },
            ));
            model.long_nmt_db[b] = @floatCast(piecewiseLinear(
                f_mid,
                &.{ 0.0, 250.0, 1000.0, 3000.0, 6000.0, 12000.0, 16000.0, 20000.0 },
                &.{ 25.5, 25.0, 18.5, 11.5, 8.0, 6.2, 4.8, 2.5 },
            ));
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

        // 2. Precompute short SFB Bark geometry, ATH floor, and spreading matrix.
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
            const short_db = piecewiseLinear(
                f_mid,
                &.{ 0.0, 500.0, 2000.0, 6000.0, 12000.0, 20000.0 },
                &.{ 22.0, 20.0, 15.0, 11.5, 9.0, 6.0 },
            ) + 3.0103;
            model.short_offset_lin[b] = @floatCast(std.math.pow(f64, 10.0, -short_db * 0.1));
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

        return model;
    }

    pub fn reset(self: *PsyModel) void {
        for (&self.prev_long_energy) |*row| @memset(row, 0.0);
        for (&self.prev_long_thr) |*row| @memset(row, 1e12);
        @memset(&self.prev_was_long, false);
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
        var tonality: [max_sfb_long]f32 = @splat(0.0);

        // 1. Compute per-SFB complex power, MDCT power, and spectral-flatness tonality using SIMD.
        var tonal_energy: [max_sfb_long]f32 = @splat(0.0);
        const eps: f32 = 1.0;
        const eps8: simd.F32x8 = @splat(eps);
        const eps4: simd.F32x4 = @splat(eps);

        for (0..n_sfb) |b| {
            const start: usize = swb_offsets[b];
            const end: usize = swb_offsets[b + 1];
            const width_f: f32 = @floatFromInt(end - start);

            var sum_p: f32 = 0.0;
            var sum_m: f32 = 0.0;
            var sum_log_p: f32 = 0.0;

            var sfm: f32 = 1.0;
            if (mdst_spec) |mdst| {
                var acc_m8: simd.F32x8 = @splat(0.0);
                var acc_p8: simd.F32x8 = @splat(0.0);
                var acc_l8: simd.F32x8 = @splat(0.0);
                var k: usize = start;
                while (k + 8 <= end) : (k += 8) {
                    const r = simd.sanitizeFiniteVector(8, mdct_spec[k..][0..8].*);
                    const im = simd.sanitizeFiniteVector(8, mdst[k..][0..8].*);
                    const m2 = r * r;
                    const p = simd.sanitizeFiniteVector(8, @mulAdd(simd.F32x8, im, im, m2));
                    acc_m8 += m2;
                    acc_p8 += p;
                    acc_l8 += simd.fastLnVector(8, p + eps8);
                }
                sum_m = @reduce(.Add, acc_m8);
                sum_p = @reduce(.Add, acc_p8);
                sum_log_p = @reduce(.Add, acc_l8);

                if (k + 4 <= end) {
                    const r = simd.sanitizeFiniteVector(4, mdct_spec[k..][0..4].*);
                    const im = simd.sanitizeFiniteVector(4, mdst[k..][0..4].*);
                    const m2 = r * r;
                    const p = simd.sanitizeFiniteVector(4, @mulAdd(simd.F32x4, im, im, m2));
                    sum_m += @reduce(.Add, m2);
                    sum_p += @reduce(.Add, p);
                    sum_log_p += @reduce(.Add, simd.fastLnVector(4, p + eps4));
                    k += 4;
                }
                while (k < end) : (k += 1) {
                    const raw_r = mdct_spec[k];
                    const raw_im = mdst[k];
                    const r: f32 = if (std.math.isFinite(raw_r)) raw_r else 0.0;
                    const im: f32 = if (std.math.isFinite(raw_im)) raw_im else 0.0;
                    const m2 = r * r;
                    const p = m2 + im * im;
                    if (!std.math.isFinite(p)) continue;
                    sum_m += m2;
                    sum_p += p;
                    sum_log_p += @log(p + eps);
                }
                if (!std.math.isFinite(sum_p)) sum_p = 0.0;
                if (!std.math.isFinite(sum_m)) sum_m = 0.0;
                const am = (sum_p / width_f) + eps;
                const gm = @exp(sum_log_p / width_f);
                const raw_sfm = if (std.math.isFinite(gm) and std.math.isFinite(am) and am > 0.0) gm / am else 1.0;
                sfm = std.math.clamp(raw_sfm, 0.0, 1.0);
            } else {
                // Single-plane (MDCT-only) fast path: pair adjacent MDCT lines `r[2j]^2 + r[2j+1]^2`
                // so noise follows the same chi-squared(2) flatness distribution as `MDCT^2 + MDST^2`
                // without phase-crossing zero-dips inflating tonality, while halving log calls.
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
                    k += 4;
                }
                while (k + 1 < end) : (k += 2) {
                    const raw0 = mdct_spec[k];
                    const raw1 = mdct_spec[k + 1];
                    const r0: f32 = if (std.math.isFinite(raw0)) raw0 else 0.0;
                    const r1: f32 = if (std.math.isFinite(raw1)) raw1 else 0.0;
                    const pair_e = r0 * r0 + r1 * r1;
                    if (!std.math.isFinite(pair_e)) continue;
                    sum_m += pair_e;
                    sum_log_p += @log(pair_e + eps);
                }
                if (!std.math.isFinite(sum_m)) sum_m = 0.0;
                sum_p = 2.0 * sum_m;
                const am = (sum_m / pairs_f) + eps;
                const gm = @exp(sum_log_p / pairs_f);
                const raw_sfm = if (std.math.isFinite(gm) and std.math.isFinite(am) and am > 0.0) gm / am else 1.0;
                sfm = std.math.clamp(raw_sfm, 0.0, 1.0);
            }

            complex_energy[b] = sum_p;
            mdct_energy[b] = sum_m;
            // Narrow 4-line low-frequency bands have wider main-lobe leakage, so adjust SFM cutoff.
            const sfm_ceil: f32 = if (end - start <= 4) 0.72 else if (end - start <= 8) 0.65 else 0.58;
            var t_est = std.math.clamp(1.0 - (sfm / sfm_ceil), 0.0, 1.0);
            // Stationary harmonic bands across consecutive long frames are more tonal.
            if (self.prev_was_long[ch] and sum_p > self.ath_long[b]) {
                const prev_e = self.prev_long_energy[ch][b];
                if (prev_e > 0.5 * sum_p and prev_e < 2.0 * sum_p) {
                    t_est = @min(1.0, t_est + 0.15);
                }
            }
            tonality[b] = t_est;
            tonal_energy[b] = sum_p * t_est;
        }

        // 2. Convolve complex band energies with sparse width-normalized Bark spreading matrix
        //    and apply tonality-interpolated masking offset + pre-echo guard + ATH floor.
        var pe: f32 = 0.0;
        const complex_to_mdct_db: f32 = 3.0103; // MDCT carries half of complex (MDCT^2 + MDST^2) power
        const db_to_log2_pow: f32 = -0.33219280948873623; // -log2(10) / 10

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
                acc_e8 = @mulAdd(simd.F32x8, wv, ev, acc_e8);
                acc_t8 = @mulAdd(simd.F32x8, wv, tv, acc_t8);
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

            const offset_db = eff_tonal * self.long_tmn_db[dst] +
                (1.0 - eff_tonal) * self.long_nmt_db[dst] +
                complex_to_mdct_db;
            var thr = spread_e * @exp2(offset_db * db_to_log2_pow);

            // Long-block pre-echo control: on sudden energy increases (> +4 dB), limit
            // threshold growth to at most +3 dB above the previous frame's threshold.
            if (self.prev_was_long[ch] and complex_energy[dst] > 2.5 * self.prev_long_energy[ch][dst]) {
                thr = @min(thr, 2.0 * self.prev_long_thr[ch][dst]);
            }

            thr = if (std.math.isFinite(thr)) @max(thr, self.ath_long[dst]) else self.ath_long[dst];
            out_thresholds[dst] = thr;

            // Update history for next frame.
            self.prev_long_energy[ch][dst] = complex_energy[dst];
            self.prev_long_thr[ch][dst] = thr;

            // Perceptual entropy contribution (in bits-like log2 units).
            const e_m = mdct_energy[dst];
            if (std.math.isFinite(e_m) and e_m > thr) {
                const width_f: f32 = @floatFromInt(swb_offsets[dst + 1] - swb_offsets[dst]);
                pe += 0.5 * width_f * @log2(e_m / thr);
            }
        }
        self.prev_was_long[ch] = true;
        return pe;
    }

    /// Computes per-window short-block energies and masking thresholds for channel `ch`
    /// BEFORE window grouping, storing results inside `self.short_band_energy[ch]` and
    /// `self.short_win_thr[ch]`. Call `finalizeShortChannel` after determining `grouping`.
    pub fn prepareShortChannel(
        self: *PsyModel,
        ch: usize,
        mdct_spec: *const [1024]f32,
        mdst_spec: ?*const [1024]f32,
        swb_offsets: []const u16,
        max_sfb: usize,
    ) void {
        const n_sfb = @min(max_sfb, self.num_short_sfb);

        var complex_e: [frame.max_short_windows][max_sfb_short]f32 = @splat(@splat(0.0));

        for (0..frame.max_short_windows) |w| {
            const base = w * 128;
            for (0..n_sfb) |b| {
                const start: usize = swb_offsets[b];
                const end: usize = swb_offsets[b + 1];
                var sum_m: f32 = 0.0;
                var sum_p: f32 = 0.0;
                if (mdst_spec) |mdst| {
                    var acc_m4: simd.F32x4 = @splat(0.0);
                    var acc_p4: simd.F32x4 = @splat(0.0);
                    var k: usize = start;
                    while (k + 4 <= end) : (k += 4) {
                        const r = simd.sanitizeFiniteVector(4, mdct_spec[base + k ..][0..4].*);
                        const im = simd.sanitizeFiniteVector(4, mdst[base + k ..][0..4].*);
                        const m2 = r * r;
                        const p = simd.sanitizeFiniteVector(4, @mulAdd(simd.F32x4, im, im, m2));
                        acc_m4 += m2;
                        acc_p4 += p;
                    }
                    sum_m = @reduce(.Add, acc_m4);
                    sum_p = @reduce(.Add, acc_p4);
                    while (k < end) : (k += 1) {
                        const raw_r = mdct_spec[base + k];
                        const raw_im = mdst[base + k];
                        const r: f32 = if (std.math.isFinite(raw_r)) raw_r else 0.0;
                        const im: f32 = if (std.math.isFinite(raw_im)) raw_im else 0.0;
                        const m2 = r * r;
                        const p = m2 + im * im;
                        if (!std.math.isFinite(p)) continue;
                        sum_m += m2;
                        sum_p += p;
                    }
                } else {
                    var acc_m4: simd.F32x4 = @splat(0.0);
                    var k: usize = start;
                    while (k + 4 <= end) : (k += 4) {
                        const r = simd.sanitizeFiniteVector(4, mdct_spec[base + k ..][0..4].*);
                        acc_m4 = @mulAdd(simd.F32x4, r, r, acc_m4);
                    }
                    sum_m = @reduce(.Add, acc_m4);
                    while (k < end) : (k += 1) {
                        const raw_r = mdct_spec[base + k];
                        const r: f32 = if (std.math.isFinite(raw_r)) raw_r else 0.0;
                        sum_m += r * r;
                    }
                    sum_p = 2.0 * sum_m;
                }
                self.short_band_energy[ch][w][b] = if (std.math.isFinite(sum_m)) sum_m else 0.0;
                complex_e[w][b] = if (std.math.isFinite(sum_p)) sum_p else 0.0;
            }
        }

        // Bark spreading + forward post-masking across windows 0..7 + ATH floor.
        for (0..frame.max_short_windows) |w| {
            for (0..n_sfb) |dst| {
                const row = &self.spread_short[dst];
                const src_start: usize = self.spread_short_start[dst];
                const src_end: usize = @min(@as(usize, self.spread_short_end[dst]), n_sfb);
                var acc4: simd.F32x4 = @splat(0.0);
                var src: usize = src_start;
                while (src + 4 <= src_end) : (src += 4) {
                    const wv: simd.F32x4 = row[src..][0..4].*;
                    const ev: simd.F32x4 = complex_e[w][src..][0..4].*;
                    acc4 = @mulAdd(simd.F32x4, wv, ev, acc4);
                }
                var spread_e: f32 = @reduce(.Add, acc4);
                while (src < src_end) : (src += 1) {
                    spread_e += row[src] * complex_e[w][src];
                }
                var thr = spread_e * self.short_offset_lin[dst];
                if (w > 0) {
                    // Post-masking (forward in time only, never pre-masking): decay ~ -9 dB / 2.7 ms.
                    thr = @max(thr, 0.12 * self.short_win_thr[ch][w - 1][dst]);
                }
                thr = if (std.math.isFinite(thr)) @max(thr, self.ath_short[dst]) else self.ath_short[dst];
                self.short_win_thr[ch][w][dst] = thr;
            }
        }
        self.prev_was_long[ch] = false;
    }

    /// Combines per-window short thresholds according to `grouping` into
    /// `out_thresholds[0 .. grouping.num_groups * max_sfb]`, using the minimum
    /// sub-window threshold in each group (`g_len * min_thr`) to eliminate pre-echo.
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

            for (0..n_sfb) |b| {
                var min_thr: f32 = std.math.inf(f32);
                var group_e: f32 = 0.0;
                for (0..g_len) |w| {
                    min_thr = @min(min_thr, self.short_win_thr[ch][win_base + w][b]);
                    group_e += self.short_band_energy[ch][win_base + w][b];
                }
                const group_thr = if (std.math.isFinite(min_thr)) g_len_f * min_thr else self.ath_short[b];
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
}
