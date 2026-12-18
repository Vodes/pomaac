//! Pooled multi-channel NMR scalefactor Viterbi trellis & targeted inner RDO.
//!
//! - Low-bitrate CBR/ABR (`<= 36 kbps/ch`): uses loudness-weighted NMR allocation
//!   (`E^a_e * thr^a_t` + quadratic HF taper) and coarse->fine Viterbi DP up to `max_nz_sf`.
//! - High-bitrate CBR/ABR (`>= 64 kbps/ch`) and TVBR: smoothly transitions to pure
//!   perceptual masking (`thr_eff = thr_real`), with TVBR using a single-pass direct
//!   fine trellis around the analytical `sum(|X|^0.5)` scalefactor seed.
//! - Post-trellis commit applies per-level MSE quantization borders, CB-boundary peak
//!   clipping, marginal `±1 -> 0` deadzone pruning, RMS-recovery guard, and gain-only
//!   1-band plateau assimilation.

const std = @import("std");
const quant_tables = @import("../tables/quant.zig");
const huffman = @import("../tables/huffman.zig");
const frame = @import("../bitstream/frame.zig");
const sections = @import("sections.zig");
const simd = @import("../simd/ops.zig");
const quantizer = @import("quantizer.zig");
const pns = @import("pns.zig");
const pool = @import("../pool.zig");

const max_grouped_sfb = quantizer.max_grouped_sfb;
const nmr_max_cand = quantizer.nmr_max_cand;
const ChannelQuantScratch = quantizer.ChannelQuantScratch;
const ChannelQuantInput = quantizer.ChannelQuantInput;

const NmrSlot = struct {
    wg: frame.WindowGroups = .{},
    max_sfb: usize = 0,
    is_short: bool = false,
    has_is: bool = false,
    has_pns: bool = false,
    n_bnd: usize = 0,
    n_act: usize = 0,
    bidx: [max_grouped_sfb]u8 = @splat(0),
    bwin: [max_grouped_sfb]u8 = @splat(0),
    bglen: [max_grouped_sfb]u8 = @splat(1),
    bsfb: [max_grouped_sfb]u8 = @splat(0),
    hftx: [max_grouped_sfb]bool = @splat(false),
    blo: [max_grouped_sfb]u8 = @splat(0),
    bnc: [max_grouped_sfb]u8 = @splat(0),
    chosen: [max_grouped_sfb]u8 = @splat(0),
    act: [max_grouped_sfb]u8 = @splat(0),
};

fn nmrHfTaperDb(start_bin: usize, is_short: bool, sample_rate: u32, per_ch_bps: u32, has_rate_band: bool) f32 {
    if (!has_rate_band) return 0.0;
    const block_len: f32 = if (is_short) 128.0 else 1024.0;
    const nyquist: f32 = @as(f32, @floatFromInt(sample_rate)) * 0.5;
    const bfreq: f32 = @as(f32, @floatFromInt(start_bin)) * (nyquist / block_len);
    const k: f32 = @max(0.0, bfreq - 8000.0) / 1000.0;
    if (k <= 0.0) return 0.0;
    // Ramp quadratic taper from 0.08 (<=32 kbps/ch, 64k stereo) to 0.00 (>=64 kbps/ch, 128k+ stereo).
    const bps_f: f32 = @floatFromInt(per_ch_bps);
    const t: f32 = std.math.clamp((bps_f - 32000.0) / 32000.0, 0.0, 1.0);
    const coeff: f32 = 0.08 * (1.0 - t);
    return coeff * k * k;
}

/// Drops the quieter band of any consecutive pair whose candidate scalefactor intervals
/// cannot connect within `|delta_sf| <= 60` on grid `step`, guaranteeing a finite Viterbi path.
fn nmrChainRepair(slot: *NmrSlot, scratch: *ChannelQuantScratch, step: i32) void {
    var rlo: [max_grouped_sfb]i32 = undefined;
    var rhi: [max_grouped_sfb]i32 = undefined;
    var n: usize = 0;

    for (0..slot.n_act) |k| {
        const b = slot.act[k];
        const lo: i32 = slot.blo[b];
        const hi: i32 = lo + (@as(i32, slot.bnc[b]) - 1) * step;
        var clo: i32 = lo;
        var chi: i32 = hi;
        var keep = true;

        while (n > 0) {
            const p = slot.act[n - 1];
            clo = @max(lo, rlo[n - 1] - 60);
            chi = @min(hi, rhi[n - 1] + 60);
            clo = lo + @divTrunc(clo - lo + step - 1, step) * step;
            if (clo <= chi) {
                chi = lo + @divTrunc(chi - lo, step) * step;
                break;
            }
            if (scratch.band_peak_pow34[slot.bidx[p]] > scratch.band_peak_pow34[slot.bidx[b]]) {
                keep = false;
                break;
            }
            scratch.band_active[slot.bidx[p]] = false;
            n -= 1;
        }
        if (!keep) {
            scratch.band_active[slot.bidx[b]] = false;
            continue;
        }
        if (n == 0) {
            clo = lo;
            chi = hi;
        }
        slot.act[n] = b;
        rlo[n] = clo;
        rhi[n] = chi;
        n += 1;
    }
    slot.n_act = n;
}

inline fn geomMeanF32(a: f32, b: f32) f32 {
    return @floatCast(@sqrt(@as(f64, a) * @as(f64, b)));
}

fn buildNmrBandCurve(
    scratch: *ChannelQuantScratch,
    slot_band: usize,
    band_idx: usize,
    win_base: usize,
    g_len: usize,
    start: usize,
    end: usize,
    lo_sf: u8,
    max_nz_sf: u8,
    step: u8,
    inv_thr_eff: f32,
    reuse_sf: ?u8,
    reuse_nd: f32,
    reuse_nb: u16,
) u8 {
    const peak_pow34 = scratch.band_peak_pow34[band_idx];
    const band_energy = scratch.band_energy[band_idx];
    var n_cand: usize = 0;
    var sf_i: u32 = lo_sf;
    while (sf_i <= max_nz_sf and n_cand < nmr_max_cand) : (sf_i += step) {
        const sf_u8: u8 = @intCast(sf_i);
        if (reuse_sf) |rsf| {
            if (sf_u8 == rsf) {
                scratch.cand_nd[slot_band][n_cand] = reuse_nd;
                scratch.cand_nb[slot_band][n_cand] = reuse_nb;
                n_cand += 1;
                continue;
            }
        }
        const rd = quantizer.evalBandRateDistortionWithPeak(
            scratch,
            win_base,
            g_len,
            start,
            end,
            sf_u8,
            peak_pow34,
            band_energy,
        );
        if (rd.max_abs == 0 and n_cand > 0) break;
        const nd = rd.dist * inv_thr_eff;
        scratch.cand_nd[slot_band][n_cand] = if (std.math.isFinite(nd)) @min(nd, 1e30) else 1e30;
        scratch.cand_nb[slot_band][n_cand] = @intCast(@min(rd.spec_bits, std.math.maxInt(u16)));
        n_cand += 1;
    }
    return @intCast(n_cand);
}

fn nmrSetupChannel(
    ch: *frame.ChannelStream,
    input: ChannelQuantInput,
    scratch: *ChannelQuantScratch,
    slot: *NmrSlot,
    threshold_scale: f32,
    has_rate_band: bool,
    direct_fine: bool,
    step: u8,
) bool {
    const max_sfb: usize = input.max_sfb;
    ch.max_sfb = input.max_sfb;
    const wg = ch.windowGroups();
    const is_short = ch.isShort();

    slot.* = .{
        .wg = wg,
        .max_sfb = max_sfb,
        .is_short = is_short,
    };

    // Low bitrates (<=36 kbps/ch, e.g. 64k stereo) use loudness-weighted NMR compression
    // so starved bits fund loud LF/mid clarity. High bitrates (>=64 kbps/ch) and TVBR
    // blend cleanly to pure perceptual masking (`a_e = 0, a_t = 1`).
    const law_blend: f32 = if (!has_rate_band)
        1.0
    else
        std.math.clamp((@as(f32, @floatFromInt(input.per_ch_bps)) - 36000.0) / 28000.0, 0.0, 1.0);
    const base_ae: f32 = if (is_short) 0.42 else 0.50;
    const base_at: f32 = if (is_short) 0.24 else 0.18;
    const a_e: f32 = base_ae * (1.0 - law_blend);
    const a_t: f32 = base_at + (1.0 - base_at) * law_blend;

    var win_base: usize = 0;
    for (wg.slice(), 0..) |g_len_u8, g| {
        const g_len: usize = g_len_u8;
        for (0..max_sfb) |b| {
            const idx = g * max_sfb + b;
            const existing_cb = ch.codebooks[idx];
            if (existing_cb == 14 or existing_cb == 15) {
                scratch.band_active[idx] = false;
                scratch.band_energy[idx] = 0.0;
                scratch.band_peak_pow34[idx] = 0.0;
                scratch.band_min_sf[idx] = 0;
                scratch.band_zero_sf[idx] = 0;
                slot.has_is = true;
                continue;
            }

            const start: usize = input.swb_offsets[b];
            const end: usize = input.swb_offsets[b + 1];
            const width: usize = end - start;
            std.debug.assert(width % 4 == 0);
            scratch.band_lines[idx] = @intCast(width * g_len);

            const stats = quantizer.prepareBandSpectrum(input.spectrum, scratch, win_base, g_len, start, end);
            const energy = stats.energy;
            const sum_sqrt = stats.sum_sqrt;
            const peak_pow34 = stats.peak_pow34;
            scratch.band_energy[idx] = energy;
            scratch.band_peak_pow34[idx] = peak_pow34;

            const min_sf = quant_tables.minScalefactorForPeakPow34(peak_pow34);
            const zero_sf = quant_tables.zeroScalefactorForPeakPow34(peak_pow34);
            scratch.band_min_sf[idx] = min_sf;
            scratch.band_zero_sf[idx] = zero_sf;

            const raw_thr_unscaled: f32 = if (std.math.isFinite(input.thresholds[idx]))
                @max(input.thresholds[idx], 1e-12)
            else
                1e-12;
            const thr_scaled: f32 = if (std.math.isFinite(raw_thr_unscaled * threshold_scale))
                @max(raw_thr_unscaled * threshold_scale, 1e-12)
            else
                1e-12;
            scratch.band_thr_real[idx] = thr_scaled;

            const gate_thr = (if (has_rate_band and law_blend >= 0.5) @min(thr_scaled, raw_thr_unscaled) else thr_scaled) * 0.65;
            if (energy <= gate_thr or peak_pow34 <= 1e-6 or zero_sf <= min_sf) {
                scratch.band_active[idx] = false;
                scratch.band_thr_eff[idx] = thr_scaled;
                continue;
            }

            const hf_db = nmrHfTaperDb(start, is_short, input.sample_rate, input.per_ch_bps, has_rate_band);
            const hf_mul: f32 = if (hf_db > 0.0) @exp2(hf_db * 0.33219280948873623) else 1.0;
            // Waterfilling width correction: in `sum(w_b * D_b/T_b + lam * R_b)`, since
            // `dD_b/dR_b = -(2*ln2 / N_b) * D_b`, weighting by `N_b` makes every band
            // converge to uniform `D_b / T_b = lam / (2*ln2)` regardless of SFB width (4..32 lines).
            const n_lines_f: f32 = @floatFromInt(scratch.band_lines[idx]);
            const width_w: f32 = if (law_blend >= 1.0)
                n_lines_f
            else if (law_blend <= 0.0)
                1.0
            else
                @exp2(law_blend * @log2(n_lines_f));
            const thr_eff_raw: f32 = if (law_blend >= 1.0)
                @max(thr_scaled * hf_mul, 1e-12)
            else blk: {
                const log_eff = a_e * @log(@max(energy, 1e-12)) + a_t * @log(raw_thr_unscaled);
                break :blk @max(@exp(std.math.clamp(log_eff, -60.0, 80.0)) * hf_mul, 1e-12);
            };
            const thr_eff: f32 = @max(thr_eff_raw / width_w, 1e-12);
            scratch.band_thr_eff[idx] = thr_eff;

            const max_nz_sf: u8 = @intCast(@min(zero_sf - 1, 255));
            // Exact companded-quantization noise inversion (`E_noise ≈ (4/27) * g^(3/2) * sum(|X|^0.5)`).
            const thr_ref: f32 = if (has_rate_band) @min(raw_thr_unscaled, thr_scaled) else thr_scaled * 0.68;
            const denom = @max(0.14815 * sum_sqrt, 1e-12);
            const log2_g = (2.0 / 3.0) * @log2(@max(thr_ref / denom, 1e-18));
            const sf_est_i: i32 = if (std.math.isFinite(log2_g))
                @intFromFloat(std.math.clamp(@round(100.0 + 4.0 * log2_g), @as(f32, @floatFromInt(min_sf)), @as(f32, @floatFromInt(max_nz_sf))))
            else
                @as(i32, min_sf);

            // TVBR (`direct_fine`): single fine window `[sf_est - 2, sf_est + 4]` (<= 7 candidates).
            // Low-bitrate CBR/ABR (`<= 40k/ch`): bass/mid (< 4 kHz) reaches `min_sf` for the
            // loudness-weighted allocation law while capping the unreachable coarse tail at
            // `sf_est + 24`, and HF (>= 4 kHz) anchors at `[sf_est - 6, max_nz_sf]`.
            // Mid/high-bitrate CBR/ABR (`> 40k/ch`): tight asymmetric brackets around `sf_est`.
            const band_freq_hz: f32 = @as(f32, @floatFromInt(start)) *
                (@as(f32, @floatFromInt(input.sample_rate)) * 0.5 / (if (is_short) @as(f32, 128.0) else @as(f32, 1024.0)));
            const pass1_lo_i: i32 = if (direct_fine)
                @max(@as(i32, min_sf), sf_est_i - 2)
            else if (input.per_ch_bps <= 40000 and band_freq_hz < 4000.0)
                @as(i32, min_sf)
            else if (input.per_ch_bps <= 40000)
                @max(@as(i32, min_sf), sf_est_i - 6)
            else if (law_blend < 0.5 and band_freq_hz < 4000.0)
                @max(@as(i32, min_sf), sf_est_i - 20)
            else if (law_blend < 0.5)
                @max(@as(i32, min_sf), sf_est_i - 10)
            else
                @max(@as(i32, min_sf), sf_est_i - 12);
            const pass1_hi_i: i32 = if (direct_fine)
                @min(@as(i32, max_nz_sf), sf_est_i + 4)
            else if (input.per_ch_bps <= 40000 and band_freq_hz < 4000.0)
                @min(@as(i32, max_nz_sf), sf_est_i + 24)
            else if (input.per_ch_bps <= 40000)
                @as(i32, max_nz_sf)
            else if (band_freq_hz < 4000.0)
                @min(@as(i32, max_nz_sf), sf_est_i + 24)
            else
                @min(@as(i32, max_nz_sf), sf_est_i + 30);
            const pass1_lo: u8 = @intCast(@min(pass1_lo_i, pass1_hi_i));
            const pass1_hi: u8 = @intCast(@max(pass1_lo_i, pass1_hi_i));

            const sb = slot.n_bnd;
            const n_cand = buildNmrBandCurve(
                scratch,
                sb,
                idx,
                win_base,
                g_len,
                start,
                end,
                pass1_lo,
                pass1_hi,
                step,
                1.0 / thr_eff,
                null,
                0.0,
                0,
            );
            if (n_cand == 0) {
                scratch.band_active[idx] = false;
                continue;
            }

            scratch.band_active[idx] = true;
            slot.bidx[sb] = @intCast(idx);
            slot.bwin[sb] = @intCast(win_base);
            slot.bglen[sb] = @intCast(g_len);
            slot.bsfb[sb] = @intCast(b);
            slot.hftx[sb] = hf_db > 2.0;
            slot.blo[sb] = pass1_lo;
            slot.bnc[sb] = n_cand;
            slot.chosen[sb] = 0;
            slot.act[slot.n_act] = @intCast(sb);
            slot.n_bnd += 1;
            slot.n_act += 1;
        }
        win_base += g_len;
    }

    if (slot.n_act > 1) {
        nmrChainRepair(slot, scratch, step);
    }

    if (slot.n_act == 0 and !slot.has_is) {
        ch.global_gain = 104;
        @memset(&ch.quantized, 0);
        for (0..wg.count * max_sfb) |i| {
            ch.codebooks[i] = 0;
            ch.scalefactors[i] = 104;
        }
        return false;
    }
    return true;
}

const sf_len_f32: [121]f32 = blk: {
    var tbl: [121]f32 = undefined;
    for (0..121) |i| tbl[i] = @floatFromInt(huffman.scalefactor_lengths[i]);
    break :blk tbl;
};

const sf_len_rev_f32: [121]f32 = blk: {
    var tbl: [121]f32 = undefined;
    for (0..121) |i| tbl[120 - i] = @floatFromInt(huffman.scalefactor_lengths[i]);
    break :blk tbl;
};

const sf_len_s6_rev_f32: [6][21]f32 = blk: {
    var rev: [6][21]f32 = @splat(@splat(0.0));
    for (0..6) |r| {
        const max_j: usize = if (r == 0) 20 else 19;
        var j: usize = 0;
        while (j <= max_j) : (j += 1) {
            rev[r][20 - j] = @floatFromInt(huffman.scalefactor_lengths[j * 6 + r]);
        }
    }
    break :blk rev;
};

fn nmrEvalSlots(
    slots: []NmrSlot,
    scratches: []const ChannelQuantScratch,
    step: i32,
    lam: f32,
) u32 {
    const lam8: simd.F32x8 = @splat(lam);
    var lamsf: [121]f32 = undefined;
    var lamsf_rev: [121]f32 = undefined;
    var lamsf_s6_rev: [6][21]f32 = undefined;

    if (step == 6) {
        // Scale only the 6x21 comptime residue-reversed table (avoids building full 121-entry tables).
        inline for (0..6) |r| {
            const v0: simd.F32x8 = sf_len_s6_rev_f32[r][0..8].*;
            const v1: simd.F32x8 = sf_len_s6_rev_f32[r][8..16].*;
            const v2: simd.F32x4 = sf_len_s6_rev_f32[r][16..20].*;
            lamsf_s6_rev[r][0..8].* = v0 * lam8;
            lamsf_s6_rev[r][8..16].* = v1 * lam8;
            lamsf_s6_rev[r][16..20].* = v2 * @as(simd.F32x4, @splat(lam));
            lamsf_s6_rev[r][20] = sf_len_s6_rev_f32[r][20] * lam;
        }
    } else if (step == 1) {
        // `nmrTrellisStep(..., step = 1)` reads only `lamsf_rev`.
        var idx_l: usize = 0;
        while (idx_l + 8 <= 121) : (idx_l += 8) {
            const vr: simd.F32x8 = sf_len_rev_f32[idx_l..][0..8].*;
            lamsf_rev[idx_l..][0..8].* = vr * lam8;
        }
        lamsf_rev[120] = sf_len_rev_f32[120] * lam;
    } else {
        var idx_l: usize = 0;
        while (idx_l + 8 <= 121) : (idx_l += 8) {
            const v: simd.F32x8 = sf_len_f32[idx_l..][0..8].*;
            lamsf[idx_l..][0..8].* = v * lam8;
        }
        lamsf[120] = sf_len_f32[120] * lam;
    }

    var total_bits: u32 = 0;
    var dp_buf: [2][nmr_max_cand]f32 = undefined;
    var node: [nmr_max_cand]f32 = undefined;
    var bp: [max_grouped_sfb][nmr_max_cand]u8 = undefined;

    for (slots, scratches) |*slot, *sc| {
        if (slot.n_act == 0) continue;

        var cur_buf: usize = 0;
        const b0 = slot.act[0];
        const nc0: usize = slot.bnc[b0];
        {
            var o0: usize = 0;
            while (o0 + 8 <= nc0) : (o0 += 8) {
                const nd_v: simd.F32x8 = sc.cand_nd[b0][o0..][0..8].*;
                const nb_u16: @Vector(8, u16) = sc.cand_nb[b0][o0..][0..8].*;
                const nb_f: simd.F32x8 = @floatFromInt(nb_u16);
                dp_buf[0][o0..][0..8].* = simd.mulAdd(simd.F32x8, lam8, nb_f, nd_v);
            }
            while (o0 < nc0) : (o0 += 1) {
                dp_buf[0][o0] = simd.mulAdd(f32, lam, @floatFromInt(sc.cand_nb[b0][o0]), sc.cand_nd[b0][o0]);
            }
        }

        for (1..slot.n_act) |k| {
            const b = slot.act[k];
            const pb = slot.act[k - 1];
            const nc: usize = slot.bnc[b];
            const pnc: usize = slot.bnc[pb];
            const prev_buf = cur_buf;
            cur_buf ^= 1;
            var o_idx: usize = 0;
            while (o_idx + 8 <= nc) : (o_idx += 8) {
                const nd_v: simd.F32x8 = sc.cand_nd[b][o_idx..][0..8].*;
                const nb_u16: @Vector(8, u16) = sc.cand_nb[b][o_idx..][0..8].*;
                const nb_f: simd.F32x8 = @floatFromInt(nb_u16);
                node[o_idx..][0..8].* = simd.mulAdd(simd.F32x8, lam8, nb_f, nd_v);
            }
            while (o_idx < nc) : (o_idx += 1) {
                node[o_idx] = simd.mulAdd(f32, lam, @floatFromInt(sc.cand_nb[b][o_idx]), sc.cand_nd[b][o_idx]);
            }
            const base: i32 = @as(i32, slot.blo[b]) - @as(i32, slot.blo[pb]);
            if (step == 6) {
                simd.nmrTrellisStep6(
                    dp_buf[cur_buf][0..nc],
                    bp[k][0..nc],
                    dp_buf[prev_buf][0..pnc],
                    node[0..nc],
                    &lamsf_s6_rev,
                    nc,
                    pnc,
                    base,
                );
            } else {
                simd.nmrTrellisStep(
                    dp_buf[cur_buf][0..nc],
                    bp[k][0..nc],
                    dp_buf[prev_buf][0..pnc],
                    node[0..nc],
                    &lamsf,
                    &lamsf_rev,
                    nc,
                    pnc,
                    base,
                    step,
                );
            }
        }

        const dp_final = &dp_buf[cur_buf];
        const blast = slot.act[slot.n_act - 1];
        const nclast: usize = slot.bnc[blast];
        var best_o: usize = 0;
        var best_c: f32 = std.math.floatMax(f32);
        for (0..nclast) |o| {
            if (dp_final[o] < best_c) {
                best_c = dp_final[o];
                best_o = o;
            }
        }
        slot.chosen[blast] = @intCast(best_o);
        var k: usize = slot.n_act - 1;
        while (k > 0) : (k -= 1) {
            const b_cur = slot.act[k];
            const b_prev = slot.act[k - 1];
            slot.chosen[b_prev] = bp[k][slot.chosen[b_cur]];
        }

        for (0..slot.n_act) |m| {
            const b = slot.act[m];
            total_bits += sc.cand_nb[b][slot.chosen[b]];
            if (m > 0) {
                const pb = slot.act[m - 1];
                const sf_cur: i32 = @as(i32, slot.blo[b]) + @as(i32, slot.chosen[b]) * step;
                const sf_prev: i32 = @as(i32, slot.blo[pb]) + @as(i32, slot.chosen[pb]) * step;
                const diff = std.math.clamp(sf_cur - sf_prev, -60, 60);
                total_bits += huffman.scalefactorDeltaBits(diff);
            }
        }
    }
    return total_bits;
}

fn nmrNdStat(slots: []const NmrSlot, scratches: []const ChannelQuantScratch) ?f32 {
    var sum_main: f32 = 0.0;
    var n_main: usize = 0;
    var sum_all: f32 = 0.0;
    var n_all: usize = 0;

    var ratio_batch: [8]f32 = undefined;
    var main_mask: [8]bool = undefined;
    var batch_len: usize = 0;
    const floor8: simd.F32x8 = @splat(-4.0);

    for (slots, scratches) |*slot, *sc| {
        for (0..slot.n_act) |k| {
            const b = slot.act[k];
            const bi = slot.bidx[b];
            const thr_real = sc.band_thr_real[bi];
            const thr_eff = sc.band_thr_eff[bi];
            if (!(thr_real > 0.0 and thr_eff > 0.0)) continue;
            const dist = sc.cand_nd[b][slot.chosen[b]] * thr_eff;
            ratio_batch[batch_len] = @max(dist / thr_real, 1e-6);
            main_mask[batch_len] = !slot.hftx[b];
            batch_len += 1;

            if (batch_len == 8) {
                const nd_v = @max(simd.fastLog2Vector(8, ratio_batch), floor8);
                sum_all += @reduce(.Add, nd_v);
                n_all += 8;
                const nd_arr: [8]f32 = nd_v;
                inline for (0..8) |j| {
                    if (main_mask[j]) {
                        sum_main += nd_arr[j];
                        n_main += 1;
                    }
                }
                batch_len = 0;
            }
        }
    }
    if (batch_len > 0) {
        for (batch_len..8) |j| {
            ratio_batch[j] = 1.0;
        }
        const nd_arr: [8]f32 = @max(simd.fastLog2Vector(8, ratio_batch), floor8);
        for (0..batch_len) |j| {
            sum_all += nd_arr[j];
            n_all += 1;
            if (main_mask[j]) {
                sum_main += nd_arr[j];
                n_main += 1;
            }
        }
    }
    if (n_main > 0) return sum_main / @as(f32, @floatFromInt(n_main));
    if (n_all > 0) return sum_all / @as(f32, @floatFromInt(n_all));
    return null;
}

fn nmrSolveSlotsNd(
    slots: []NmrSlot,
    scratches: []const ChannelQuantScratch,
    step: i32,
    target_nd: f32,
    lo_init: f32,
    hi_init: f32,
    iters: usize,
) struct { lam: f32, trellis_bits: u32 } {
    var lo_l: f32 = @max(lo_init, 1e-12);
    var hi_l: f32 = @max(hi_init, lo_l * 1.01);
    var lam: f32 = geomMeanF32(lo_l, hi_l);
    var bits: u32 = 0;

    for (0..iters) |it| {
        lam = geomMeanF32(lo_l, hi_l);
        bits = nmrEvalSlots(slots, scratches, step, lam);
        const st = nmrNdStat(slots, scratches) orelse break;
        if (it + 1 == iters) break;
        if (st > target_nd) {
            hi_l = lam;
        } else {
            lo_l = lam;
        }
    }
    return .{ .lam = lam, .trellis_bits = bits };
}

fn nmrSolveSlotsBits(
    slots: []NmrSlot,
    scratches: []const ChannelQuantScratch,
    step: i32,
    dest_bits: u32,
    lo_init: f32,
    hi_init: f32,
    iters: usize,
    tol_bits: u32,
) struct { lam: f32, trellis_bits: u32 } {
    var lo_l: f32 = @max(lo_init, 1e-12);
    var hi_l: f32 = @max(hi_init, lo_l * 1.01);
    var lam: f32 = geomMeanF32(lo_l, hi_l);
    var bits: u32 = 0;

    for (0..iters) |it| {
        lam = geomMeanF32(lo_l, hi_l);
        bits = nmrEvalSlots(slots, scratches, step, lam);
        if (bits <= dest_bits and bits + tol_bits >= dest_bits) break;
        if (it + 1 == iters) break;
        if (bits > dest_bits) {
            lo_l = lam;
        } else {
            hi_l = lam;
        }
    }
    if (bits > dest_bits) {
        const hi_bits = nmrEvalSlots(slots, scratches, step, hi_l);
        if (hi_bits < bits) {
            lam = hi_l;
            bits = hi_bits;
        } else {
            _ = nmrEvalSlots(slots, scratches, step, lam);
        }
    }
    return .{ .lam = lam, .trellis_bits = bits };
}

fn isCodebookBoundaryPeak(max_abs: i16) bool {
    return switch (max_abs) {
        2, 3, 5, 8, 13, 16 => true,
        else => false,
    };
}

/// Targeted single-pass inner RDO on a committed band:
/// 1) Codebook-boundary peak clipping (`max_abs in {2,3,5,8,13,16}` with <= 2 peak lines)
/// 2) Marginal `±1 -> 0` deadzone pruning (`scaled < 0.78`)
fn refineCommittedBandRdo(
    scratch: *const ChannelQuantScratch,
    quantized: *[1024]i16,
    win_base: usize,
    g_len: usize,
    start: usize,
    end: usize,
    sf: u8,
    max_abs_in: i16,
    band_orig_e: f32,
    band_recon_e: f32,
    inv_thr_eff: f32,
    lam: f32,
) struct { max_abs: i16, modified: bool, delta_dist: f32, delta_recon_e: f32 } {
    var max_abs = max_abs_in;
    var modified = false;
    var total_delta_dist: f32 = 0.0;
    var total_delta_recon_e: f32 = 0.0;
    if (max_abs <= 0) return .{ .max_abs = 0, .modified = false, .delta_dist = 0.0, .delta_recon_e = 0.0 };

    const try_peak_clip = isCodebookBoundaryPeak(max_abs);
    const try_deadzone = max_abs <= 4;
    if (!try_peak_clip and !try_deadzone) return .{ .max_abs = max_abs, .modified = false, .delta_dist = 0.0, .delta_recon_e = 0.0 };

    const gain = quant_tables.gain_table[sf];
    const inv_gain = quant_tables.inv_gain_pow34_table[sf];
    var q_buf: [256]i16 = undefined;
    const width = end - start;
    std.debug.assert(width * g_len <= q_buf.len);
    var count: usize = 0;
    for (0..g_len) |w| {
        const base = (win_base + w) * 128;
        @memcpy(q_buf[count .. count + width], quantized[base + start .. base + end]);
        count += width;
    }

    if (try_peak_clip) {
        var peak_pos: [2]usize = undefined;
        var peak_cnt: usize = 0;
        var too_many = false;
        for (0..count) |i| {
            if (@abs(q_buf[i]) == max_abs) {
                if (peak_cnt < 2) {
                    peak_pos[peak_cnt] = i;
                    peak_cnt += 1;
                } else {
                    too_many = true;
                    break;
                }
            }
        }
        if (!too_many and peak_cnt > 0) {
            const old_bits = huffman.bestSpectralBandBitsNear(true, q_buf[0..count], @intCast(max_abs));
            var q_try: [256]i16 = undefined;
            @memcpy(q_try[0..count], q_buf[0..count]);
            var delta_dist: f32 = 0.0;
            var delta_re: f32 = 0.0;
            for (peak_pos[0..peak_cnt]) |pos| {
                const q_old = q_buf[pos];
                const q_new: i16 = if (q_old > 0) q_old - 1 else q_old + 1;
                q_try[pos] = q_new;
                const w = pos / width;
                const k = start + (pos % width);
                const abs_x = scratch.abs_spec[(win_base + w) * 128 + k];
                const r_old = quant_tables.pow43_table[@intCast(@abs(q_old))] * gain;
                const r_new = quant_tables.pow43_table[@intCast(@abs(q_new))] * gain;
                const d_old = abs_x - r_old;
                const d_new = abs_x - r_new;
                delta_dist += d_new * d_new - d_old * d_old;
                delta_re += r_new * r_new - r_old * r_old;
            }
            const new_max: u32 = @intCast(max_abs - 1);
            const new_bits = huffman.bestSpectralBandBitsNear(true, q_try[0..count], new_max);
            if (new_bits < old_bits) {
                const saved: f32 = @floatFromInt(old_bits - new_bits);
                if (delta_dist * inv_thr_eff < lam * saved) {
                    @memcpy(q_buf[0..count], q_try[0..count]);
                    max_abs -= 1;
                    modified = true;
                    total_delta_dist += delta_dist;
                    total_delta_recon_e += delta_re;
                    for (0..g_len) |w| {
                        const base = (win_base + w) * 128;
                        @memcpy(quantized[base + start .. base + end], q_buf[w * width .. (w + 1) * width]);
                    }
                }
            }
        }
    }

    if (try_deadzone and max_abs >= 1) {
        var q_try: [256]i16 = undefined;
        @memcpy(q_try[0..count], q_buf[0..count]);
        var n_pruned: usize = 0;
        var n_remaining_nz: usize = 0;
        var delta_dist: f32 = 0.0;

        for (0..g_len) |w| {
            const base = (win_base + w) * 128 + start;
            const row = w * width;
            for (0..width) |j| {
                const i = row + j;
                const q = q_buf[i];
                if (q == 0) continue;
                if (q == 1 or q == -1) {
                    const idx_line = base + j;
                    const scaled = scratch.abs_pow34[idx_line] * inv_gain;
                    if (scaled < 0.78) {
                        const abs_x = scratch.abs_spec[idx_line];
                        const d_old = abs_x - gain;
                        const dd = abs_x * abs_x - d_old * d_old;
                        if (dd * inv_thr_eff < lam * 2.5) {
                            q_try[i] = 0;
                            delta_dist += dd;
                            n_pruned += 1;
                            continue;
                        }
                    }
                }
                n_remaining_nz += 1;
            }
        }

        if (n_pruned > 0 and n_remaining_nz > 0) {
            const pruned_e = @as(f32, @floatFromInt(n_pruned)) * (gain * gain);
            const post_recon_e = band_recon_e + total_delta_recon_e - pruned_e;
            // Never strip ±1 lines if doing so leaves the band's RMS energy under-represented.
            if (band_orig_e <= 0.0 or post_recon_e >= 0.85 * band_orig_e) {
                const old_bits = huffman.bestSpectralBandBitsNear(true, q_buf[0..count], @intCast(max_abs));
                const new_bits = huffman.bestSpectralBandBitsNear(true, q_try[0..count], @intCast(max_abs));
                if (new_bits < old_bits) {
                    const saved: f32 = @floatFromInt(old_bits - new_bits);
                    if (delta_dist * inv_thr_eff < lam * saved) {
                        modified = true;
                        total_delta_dist += delta_dist;
                        total_delta_recon_e -= pruned_e;
                        for (0..g_len) |w| {
                            const base = (win_base + w) * 128;
                            @memcpy(quantized[base + start .. base + end], q_try[w * width .. (w + 1) * width]);
                        }
                    }
                }
            }
        }
    }

    return .{
        .max_abs = max_abs,
        .modified = modified,
        .delta_dist = total_delta_dist,
        .delta_recon_e = total_delta_recon_e,
    };
}

inline fn commitSmallBandVec(
    comptime N: usize,
    comptime max_level: u8,
    abs_p34: @Vector(N, f32),
    abs_spec: @Vector(N, f32),
    neg: @Vector(N, i16),
    inv_gain: f32,
    gain: f32,
) struct { q: @Vector(N, i16), dist_sq: @Vector(N, f32), recon_sq: @Vector(N, f32) } {
    const F = @Vector(N, f32);
    const I16 = @Vector(N, i16);
    const scaled = abs_p34 * @as(F, @splat(inv_gain));
    const is_one = (scaled + @as(F, @splat(quant_tables.mse_magic_zero))) >= @as(F, @splat(1.0));
    var mag: I16 = @select(i16, is_one, @as(I16, @splat(1)), @as(I16, @splat(0)));
    var recon: F = @select(f32, is_one, @as(F, @splat(gain)), @as(F, @splat(0.0)));
    if (max_level >= 2) {
        const is_two = (scaled + @as(F, @splat(quant_tables.mse_magic_one))) >= @as(F, @splat(2.0));
        mag = @select(i16, is_two, @as(I16, @splat(2)), mag);
        recon = @select(f32, is_two, @as(F, @splat(quant_tables.pow43_table[2] * gain)), recon);
    }
    if (max_level >= 4) {
        const is_three = (scaled + @as(F, @splat(quant_tables.mse_magic_two))) >= @as(F, @splat(3.0));
        const is_four = (scaled + @as(F, @splat(quant_tables.mse_magic_34))) >= @as(F, @splat(4.0));
        mag = @select(i16, is_three, @as(I16, @splat(3)), mag);
        mag = @select(i16, is_four, @as(I16, @splat(4)), mag);
        recon = @select(f32, is_three, @as(F, @splat(quant_tables.pow43_table[3] * gain)), recon);
        recon = @select(f32, is_four, @as(F, @splat(quant_tables.pow43_table[4] * gain)), recon);
    }
    const q = (mag ^ neg) -% neg;
    const d = abs_spec - recon;
    return .{ .q = q, .dist_sq = d * d, .recon_sq = recon * recon };
}

fn nmrCommitChannel(
    ch: *frame.ChannelStream,
    input: ChannelQuantInput,
    scratch: *const ChannelQuantScratch,
    slot: *const NmrSlot,
    step: i32,
    include_ics_info: bool,
    lam: f32,
) u32 {
    const max_sfb = slot.max_sfb;
    ch.max_sfb = input.max_sfb;
    const wg = slot.wg;

    @memset(&ch.quantized, 0);

    var planned_sf: [max_grouped_sfb]u8 = @splat(104);
    var is_planned: [max_grouped_sfb]bool = @splat(false);
    for (0..slot.n_act) |k| {
        const b = slot.act[k];
        const idx = slot.bidx[b];
        const sf_i: i32 = @as(i32, slot.blo[b]) + @as(i32, slot.chosen[b]) * step;
        planned_sf[idx] = @intCast(std.math.clamp(sf_i, @as(i32, scratch.band_min_sf[idx]), 255));
        is_planned[idx] = true;
    }

    var nonzero_indices: [max_grouped_sfb]usize = undefined;
    var nonzero_sfs: [max_grouped_sfb]i32 = undefined;
    var nonzero_max_q: [max_grouped_sfb]i16 = undefined;
    var nonzero_dist: [max_grouped_sfb]f32 = undefined;
    var nonzero_recon_e: [max_grouped_sfb]f32 = undefined;
    var nonzero_count: usize = 0;

    var win_base: usize = 0;
    for (wg.slice(), 0..) |g_len_u8, g| {
        const g_len: usize = g_len_u8;
        for (0..max_sfb) |b| {
            const idx = g * max_sfb + b;
            const existing_cb = ch.codebooks[idx];
            if (existing_cb == frame.noise_hcb or existing_cb == 14 or existing_cb == 15) continue;
            if (!is_planned[idx]) {
                ch.codebooks[idx] = 0;
                continue;
            }

            const sf_u8 = planned_sf[idx];
            const start: usize = input.swb_offsets[b];
            const end: usize = input.swb_offsets[b + 1];
            const inv_thr_eff = 1.0 / @max(scratch.band_thr_eff[idx], 1e-12);

            // Fused SIMD quantization + distortion + recon-energy pass with gather-free
            // specialization for `max_abs <= 4` (mirrors `evalBandRateDistortionWithPeak`).
            const inv_gain = quant_tables.inv_gain_pow34_table[sf_u8];
            const gain = quant_tables.gain_table[sf_u8];
            const scaled_peak = scratch.band_peak_pow34[idx] * inv_gain;
            if (scaled_peak + quant_tables.mse_magic_zero < 1.0) {
                ch.codebooks[idx] = 0;
                continue;
            }

            var dist_v8: simd.F32x8 = @splat(0.0);
            var dist_v4: simd.F32x4 = @splat(0.0);
            var re_v8: simd.F32x8 = @splat(0.0);
            var re_v4: simd.F32x4 = @splat(0.0);
            var max_abs_q: i16 = 0;

            if (scaled_peak + quant_tables.mse_magic_one < 2.0) {
                max_abs_q = 1;
                for (0..g_len) |w| {
                    const base = (win_base + w) * 128;
                    var k: usize = start;
                    while (k + 8 <= end) : (k += 8) {
                        const st = commitSmallBandVec(8, 1, scratch.abs_pow34[base + k ..][0..8].*, scratch.abs_spec[base + k ..][0..8].*, scratch.neg_mask[base + k ..][0..8].*, inv_gain, gain);
                        ch.quantized[base + k ..][0..8].* = st.q;
                        dist_v8 += st.dist_sq;
                        re_v8 += st.recon_sq;
                    }
                    if (k + 4 <= end) {
                        const st = commitSmallBandVec(4, 1, scratch.abs_pow34[base + k ..][0..4].*, scratch.abs_spec[base + k ..][0..4].*, scratch.neg_mask[base + k ..][0..4].*, inv_gain, gain);
                        ch.quantized[base + k ..][0..4].* = st.q;
                        dist_v4 += st.dist_sq;
                        re_v4 += st.recon_sq;
                    }
                }
            } else if (scaled_peak + quant_tables.mse_magic_two < 3.0) {
                max_abs_q = 2;
                for (0..g_len) |w| {
                    const base = (win_base + w) * 128;
                    var k: usize = start;
                    while (k + 8 <= end) : (k += 8) {
                        const st = commitSmallBandVec(8, 2, scratch.abs_pow34[base + k ..][0..8].*, scratch.abs_spec[base + k ..][0..8].*, scratch.neg_mask[base + k ..][0..8].*, inv_gain, gain);
                        ch.quantized[base + k ..][0..8].* = st.q;
                        dist_v8 += st.dist_sq;
                        re_v8 += st.recon_sq;
                    }
                    if (k + 4 <= end) {
                        const st = commitSmallBandVec(4, 2, scratch.abs_pow34[base + k ..][0..4].*, scratch.abs_spec[base + k ..][0..4].*, scratch.neg_mask[base + k ..][0..4].*, inv_gain, gain);
                        ch.quantized[base + k ..][0..4].* = st.q;
                        dist_v4 += st.dist_sq;
                        re_v4 += st.recon_sq;
                    }
                }
            } else if (scaled_peak + quant_tables.mse_magic_34 < 5.0) {
                max_abs_q = if (scaled_peak + quant_tables.mse_magic_34 < 4.0) 3 else 4;
                for (0..g_len) |w| {
                    const base = (win_base + w) * 128;
                    var k: usize = start;
                    while (k + 8 <= end) : (k += 8) {
                        const st = commitSmallBandVec(8, 4, scratch.abs_pow34[base + k ..][0..8].*, scratch.abs_spec[base + k ..][0..8].*, scratch.neg_mask[base + k ..][0..8].*, inv_gain, gain);
                        ch.quantized[base + k ..][0..8].* = st.q;
                        dist_v8 += st.dist_sq;
                        re_v8 += st.recon_sq;
                    }
                    if (k + 4 <= end) {
                        const st = commitSmallBandVec(4, 4, scratch.abs_pow34[base + k ..][0..4].*, scratch.abs_spec[base + k ..][0..4].*, scratch.neg_mask[base + k ..][0..4].*, inv_gain, gain);
                        ch.quantized[base + k ..][0..4].* = st.q;
                        dist_v4 += st.dist_sq;
                        re_v4 += st.recon_sq;
                    }
                }
            } else {
                const gain8: simd.F32x8 = @splat(gain);
                const gain4: simd.F32x4 = @splat(gain);
                var max_mag8: @Vector(8, i16) = @splat(0);
                var max_mag4: @Vector(4, i16) = @splat(0);
                for (0..g_len) |w| {
                    const base = (win_base + w) * 128;
                    var k: usize = start;
                    while (k + 8 <= end) : (k += 8) {
                        const res = quantizer.quantizeVec(8, true, scratch.abs_pow34[base + k ..][0..8].*, scratch.neg_mask[base + k ..][0..8].*, inv_gain);
                        ch.quantized[base + k ..][0..8].* = res.q;
                        max_mag8 = @max(max_mag8, res.mag);
                        const mag_arr: [8]i16 = res.mag;
                        var p43_arr: [8]f32 = undefined;
                        inline for (0..8) |j| p43_arr[j] = quant_tables.pow43_table[@intCast(mag_arr[j])];
                        const recon = @as(simd.F32x8, p43_arr) * gain8;
                        const d = scratch.abs_spec[base + k ..][0..8].* - recon;
                        dist_v8 = simd.mulAdd(simd.F32x8, d, d, dist_v8);
                        re_v8 = simd.mulAdd(simd.F32x8, recon, recon, re_v8);
                    }
                    if (k + 4 <= end) {
                        const res = quantizer.quantizeVec(4, true, scratch.abs_pow34[base + k ..][0..4].*, scratch.neg_mask[base + k ..][0..4].*, inv_gain);
                        ch.quantized[base + k ..][0..4].* = res.q;
                        max_mag4 = @max(max_mag4, res.mag);
                        const mag_arr: [4]i16 = res.mag;
                        var p43_arr: [4]f32 = undefined;
                        inline for (0..4) |j| p43_arr[j] = quant_tables.pow43_table[@intCast(mag_arr[j])];
                        const recon = @as(simd.F32x4, p43_arr) * gain4;
                        const d = scratch.abs_spec[base + k ..][0..4].* - recon;
                        dist_v4 = simd.mulAdd(simd.F32x4, d, d, dist_v4);
                        re_v4 = simd.mulAdd(simd.F32x4, recon, recon, re_v4);
                    }
                }
                max_abs_q = @max(@reduce(.Max, max_mag8), @reduce(.Max, max_mag4));
            }
            var band_dist: f32 = @reduce(.Add, dist_v8) + @reduce(.Add, dist_v4);
            var band_re: f32 = @reduce(.Add, re_v8) + @reduce(.Add, re_v4);

            if (max_abs_q > 0) {
                const rdo = refineCommittedBandRdo(
                    scratch,
                    &ch.quantized,
                    win_base,
                    g_len,
                    start,
                    end,
                    sf_u8,
                    max_abs_q,
                    scratch.band_energy[idx],
                    band_re,
                    inv_thr_eff,
                    lam,
                );
                if (rdo.modified) {
                    max_abs_q = rdo.max_abs;
                    band_dist = @max(@as(f32, 0.0), band_dist + rdo.delta_dist);
                    band_re = @max(@as(f32, 0.0), band_re + rdo.delta_recon_e);
                }
            }

            if (max_abs_q > 0) {
                ch.scalefactors[idx] = sf_u8;
                ch.codebooks[idx] = 1;
                nonzero_indices[nonzero_count] = idx;
                nonzero_sfs[nonzero_count] = sf_u8;
                nonzero_max_q[nonzero_count] = max_abs_q;
                nonzero_dist[nonzero_count] = band_dist;
                nonzero_recon_e[nonzero_count] = band_re;
                nonzero_count += 1;
            } else {
                ch.codebooks[idx] = 0;
            }
        }
        win_base += g_len;
    }

    // Marginal-band zeroing (< 0.22 dB SNR on sparse ±1 bands).
    if (nonzero_count > 0) {
        var keep_count: usize = 0;
        for (0..nonzero_count) |k| {
            const idx = nonzero_indices[k];
            const g = idx / max_sfb;
            const b = idx % max_sfb;
            var drop = false;
            if (nonzero_max_q[k] == 1) {
                const chain_ok = (keep_count == 0) or (k + 1 == nonzero_count) or
                    (@abs(nonzero_sfs[k + 1] - nonzero_sfs[keep_count - 1]) <= 60);
                if (chain_ok and nonzero_dist[k] >= 0.95 * scratch.band_energy[idx]) {
                    drop = true;
                }
            }

            if (drop) {
                quantizer.zeroBand(&ch.quantized, wg.winBase(g), wg.lengths[g], input.swb_offsets[b], input.swb_offsets[b + 1]);
                ch.codebooks[idx] = 0;
            } else {
                nonzero_indices[keep_count] = idx;
                nonzero_sfs[keep_count] = nonzero_sfs[k];
                nonzero_max_q[keep_count] = nonzero_max_q[k];
                nonzero_dist[keep_count] = nonzero_dist[k];
                nonzero_recon_e[keep_count] = nonzero_recon_e[k];
                keep_count += 1;
            }
        }
        nonzero_count = keep_count;
    }

    // Fixed-point SF delta legality safety net.
    nonzero_count = quantizer.repairNonZeroSfDeltas(
        true,
        ch,
        scratch,
        input.swb_offsets,
        wg,
        max_sfb,
        &nonzero_indices,
        &nonzero_sfs,
        &nonzero_dist,
        &nonzero_recon_e,
        nonzero_count,
    );

    // RMS-recovery guard + gain-only 1-band plateau assimilation.
    // Exact algebraic identity for gain-only scaling by `alpha = gain(new_sf) / gain(old_sf)`:
    //   `dist(new) = E - alpha * (E + R - D) + alpha^2 * R`,  `recon_e(new) = alpha^2 * R`.
    for (0..nonzero_count) |k| {
        const idx = nonzero_indices[k];
        const sf = nonzero_sfs[k];
        const orig_e = scratch.band_energy[idx];
        const cur_d = nonzero_dist[k];
        const cur_r = nonzero_recon_e[k];
        const two_cross = orig_e + cur_r - cur_d;
        const inv_thr_eff = 1.0 / @max(scratch.band_thr_eff[idx], 1e-12);

        if (orig_e > 0.0 and cur_r > 0.0 and cur_r < 0.78 * orig_e) {
            // Gain-only RMS energy restoration (zero extra spectral bits):
            // Under MSE quantization, deadzone shrinkage at low SNR makes `cur_r < orig_e`,
            // causing audible HF dulling/droop. Stepping `sf += 1` (up to 2 steps, +1.5 dB/step)
            // restores band loudness toward `orig_e` while keeping distortion tightly bounded.
            const dist_limit = @max(cur_d * 1.25, scratch.band_thr_real[idx] * 1.25);
            var cur_sf_rms = sf;
            var cur_d_rms = cur_d;
            var cur_r_rms = cur_r;
            var cur_tc_rms = two_cross;
            var rms_improved = false;
            var step_i: usize = 0;
            while (step_i < 2 and cur_sf_rms < 255 and cur_r_rms < 0.78 * orig_e) : (step_i += 1) {
                const cand_sf = cur_sf_rms + 1;
                const ok_prev = (k == 0) or (@abs(cand_sf - nonzero_sfs[k - 1]) <= 60);
                const ok_next = (k + 1 == nonzero_count) or (@abs(nonzero_sfs[k + 1] - cand_sf) <= 60);
                if (!ok_prev or !ok_next) break;
                const alpha: f32 = 1.189207115; // 2^(+1/4)
                const alpha2: f32 = 1.414213562; // 2^(+1/2)
                const nxt_r = alpha2 * cur_r_rms;
                if (nxt_r > 1.15 * orig_e) break;
                const nxt_dist = @max(0.0, orig_e - alpha * cur_tc_rms + nxt_r);
                const d_bits = sfDeltaBitDiff(nonzero_sfs[0..nonzero_count], k, cur_sf_rms, cand_sf);
                const max_d_bits: i32 = if (lam > 24.0)
                    0
                else if (cur_r_rms < 0.65 * orig_e)
                    3
                else
                    2;
                if (d_bits <= max_d_bits and nxt_dist <= dist_limit) {
                    cur_sf_rms = cand_sf;
                    cur_d_rms = nxt_dist;
                    cur_r_rms = nxt_r;
                    cur_tc_rms = orig_e + cur_r_rms - cur_d_rms;
                    nonzero_sfs[k] = cand_sf;
                    nonzero_dist[k] = nxt_dist;
                    nonzero_recon_e[k] = nxt_r;
                    ch.scalefactors[idx] = @intCast(cand_sf);
                    rms_improved = true;
                } else {
                    break;
                }
            }
            if (rms_improved) continue;
        }

        if (nonzero_count >= 2) {
            const cur_sf = nonzero_sfs[k];
            const prev_cand: ?i32 = if (k > 0 and @abs(cur_sf - nonzero_sfs[k - 1]) == 1) nonzero_sfs[k - 1] else null;
            const next_raw: ?i32 = if (k + 1 < nonzero_count and @abs(cur_sf - nonzero_sfs[k + 1]) == 1) nonzero_sfs[k + 1] else null;
            const cand_targets = [2]?i32{
                prev_cand,
                if (next_raw != null and next_raw == prev_cand) null else next_raw,
            };
            for (cand_targets) |maybe_t| {
                const t_sf = maybe_t orelse continue;
                if (t_sf < 0 or t_sf > 255) continue;
                const ok_prev = (k == 0) or (@abs(t_sf - nonzero_sfs[k - 1]) <= 60);
                const ok_next = (k + 1 == nonzero_count) or (@abs(nonzero_sfs[k + 1] - t_sf) <= 60);
                if (!ok_prev or !ok_next) continue;

                const delta_sf_bits = sfDeltaBitDiff(nonzero_sfs[0..nonzero_count], k, cur_sf, t_sf);
                if (delta_sf_bits >= 0) continue;

                const alpha: f32 = if (t_sf > cur_sf) 1.189207115 else 0.840896415; // 2^(±1/4)
                const alpha2: f32 = if (t_sf > cur_sf) 1.414213562 else 0.707106781; // 2^(±1/2)
                const s1_dist = @max(0.0, orig_e - alpha * two_cross + alpha2 * cur_r);
                const saved: f32 = @floatFromInt(-delta_sf_bits);
                // Guard against large amplitude-shift distortion on high-SNR bands: only accept
                // gain-only snapping when distortion stays within masking threshold (or <= +25%).
                const dist_ok = s1_dist <= @max(cur_d * 1.25, scratch.band_thr_real[idx]);
                if (dist_ok and (s1_dist - cur_d) * inv_thr_eff < lam * saved) {
                    nonzero_sfs[k] = t_sf;
                    nonzero_dist[k] = s1_dist;
                    nonzero_recon_e[k] = alpha2 * cur_r;
                    ch.scalefactors[idx] = @intCast(t_sf);
                    break;
                }
            }
        }
    }

    ch.global_gain = if (nonzero_count > 0) @intCast(nonzero_sfs[0]) else 104;
    if (slot.has_pns) {
        pns.clampChannelNoiseEnergies(ch, wg.count);
    }
    var had_nonzero: [max_grouped_sfb]bool = @splat(false);
    for (nonzero_indices[0..nonzero_count]) |idx| {
        had_nonzero[idx] = true;
    }

    var sect_res = sections.optimizeChannelSections(ch, input.swb_offsets, false);
    if (nonzero_count > 0 and lam > 0.0 and std.math.isFinite(lam)) {
        const nudge_res = nudgeIsolatedSections(
            ch,
            input,
            scratch,
            wg,
            max_sfb,
            nonzero_indices[0..nonzero_count],
            nonzero_sfs[0..nonzero_count],
            nonzero_dist[0..nonzero_count],
            nonzero_recon_e[0..nonzero_count],
            &had_nonzero,
            lam,
        );
        if (nudge_res.first_sf_changed) {
            ch.global_gain = @intCast(nonzero_sfs[0]);
            if (slot.has_pns) {
                pns.clampChannelNoiseEnergies(ch, wg.count);
            }
        }
        const tuple_res = refinePostSectionTupleRdo(
            ch,
            input,
            scratch,
            wg,
            max_sfb,
            nonzero_indices[0..nonzero_count],
            nonzero_sfs[0..nonzero_count],
            nonzero_dist[0..nonzero_count],
            nonzero_recon_e[0..nonzero_count],
            lam,
        );
        if (nudge_res.modified or tuple_res.crossed_cb_boundary) {
            sect_res = sections.optimizeChannelSections(ch, input.swb_offsets, false);
        } else {
            sect_res.spectral_bits -= tuple_res.bits_saved;
        }
    }
    quantizer.syncMergedZeroScalefactors(ch, &had_nonzero, wg.count);

    const total_bits = frame.countChannelStreamBitsWithSections(
        ch,
        include_ics_info,
        sect_res.section_bits,
        sect_res.spectral_bits,
    );
    std.debug.assert(total_bits == frame.countChannelStreamBits(ch, input.swb_offsets, include_ics_info));
    return total_bits;
}

inline fn sectionHeaderBits(run_len: usize, is_short: bool) i32 {
    if (run_len == 0) return 0;
    const esc_bits: i32 = if (is_short) 3 else 5;
    const esc_val: usize = if (is_short) 7 else 31;
    return 4 + esc_bits + @as(i32, @intCast(run_len / esc_val)) * esc_bits;
}

/// Post-section-DP isolated 1-band section merger:
/// When a single nonzero band sits between neighbors coded with a narrower codebook
/// (`1..10`), nudging its scalefactor upward by `+1..+4` steps can bring its peak inside
/// the neighbor's LAV and eliminate 1–2 section headers (9–18 bits long / 7–14 bits short).
/// Accepted strictly under the trellis Lagrangian (`delta_dist * inv_thr_eff < lam * net_saved_bits`)
/// with RMS loudness and distortion-jump guards.
fn nudgeIsolatedSections(
    ch: *frame.ChannelStream,
    input: ChannelQuantInput,
    scratch: *const ChannelQuantScratch,
    wg: frame.WindowGroups,
    max_sfb: usize,
    nonzero_indices: []const usize,
    nonzero_sfs: []i32,
    nonzero_dist: []f32,
    nonzero_recon_e: []f32,
    had_nonzero: *const [max_grouped_sfb]bool,
    lam: f32,
) struct { modified: bool, first_sf_changed: bool } {
    var idx_to_nz: [max_grouped_sfb]i16 = @splat(-1);
    for (nonzero_indices, 0..) |idx, k| {
        idx_to_nz[idx] = @intCast(k);
    }

    const is_short = ch.isShort();
    const single_hdr = sectionHeaderBits(1, is_short);
    var modified = false;
    var first_sf_changed = false;

    var win_base: usize = 0;
    for (wg.slice(), 0..) |g_len_u8, g| {
        const g_len: usize = g_len_u8;
        const cb_base = g * max_sfb;
        for (0..max_sfb) |b| {
            const idx = cb_base + b;
            if (!had_nonzero[idx]) continue;
            const cb = ch.codebooks[idx];
            if (cb < 1 or cb > 11) continue;

            const prev_cb: u4 = if (b > 0) ch.codebooks[idx - 1] else 0;
            const next_cb: u4 = if (b + 1 < max_sfb) ch.codebooks[idx + 1] else 0;
            if (cb == prev_cb or cb == next_cb) continue;

            var cand_cbs: [2]u4 = .{ 0, 0 };
            var n_cand_cb: usize = 0;
            if (prev_cb >= 1 and prev_cb <= 10 and prev_cb < cb) {
                cand_cbs[n_cand_cb] = prev_cb;
                n_cand_cb += 1;
            }
            if (next_cb >= 1 and next_cb <= 10 and next_cb < cb and next_cb != prev_cb) {
                cand_cbs[n_cand_cb] = next_cb;
                n_cand_cb += 1;
            }
            if (n_cand_cb == 0) continue;

            const k_signed = idx_to_nz[idx];
            if (k_signed < 0) continue;
            const k: usize = @intCast(k_signed);

            const cur_sf = nonzero_sfs[k];
            const cur_d = nonzero_dist[k];
            const orig_e = scratch.band_energy[idx];
            const inv_thr_eff = 1.0 / @max(scratch.band_thr_eff[idx], 1e-12);
            const start: usize = input.swb_offsets[b];
            const end: usize = input.swb_offsets[b + 1];
            const width = end - start;
            const count = width * g_len;

            var q_old: [256]i16 = undefined;
            std.debug.assert(count <= q_old.len);
            for (0..g_len) |w| {
                const base = (win_base + w) * 128;
                @memcpy(q_old[w * width .. (w + 1) * width], ch.quantized[base + start .. base + end]);
            }
            const old_spec_bits: i32 = @intCast(huffman.spectralBandBits(cb, q_old[0..count]) orelse continue);

            var best_gain: f32 = 0.0;
            var best_sf: i32 = cur_sf;
            var best_cb: u4 = cb;
            var best_dist: f32 = cur_d;
            var best_re: f32 = nonzero_recon_e[k];
            var best_q: [256]i16 = undefined;
            var found = false;

            for (cand_cbs[0..n_cand_cb]) |target_cb| {
                const target_lav: i16 = @intCast(huffman.codebook_meta[target_cb].largest_abs_value);
                if (target_lav == 0) continue;

                var len_l: usize = 0;
                if (prev_cb == target_cb) {
                    var p = b;
                    while (p > 0 and ch.codebooks[cb_base + p - 1] == target_cb) : (p -= 1) {
                        len_l += 1;
                    }
                }
                var len_r: usize = 0;
                if (next_cb == target_cb) {
                    var p = b + 1;
                    while (p < max_sfb and ch.codebooks[cb_base + p] == target_cb) : (p += 1) {
                        len_r += 1;
                    }
                }
                const old_hdr = sectionHeaderBits(len_l, is_short) + single_hdr + sectionHeaderBits(len_r, is_short);
                const new_hdr = sectionHeaderBits(len_l + 1 + len_r, is_short);
                const hdr_saved = old_hdr - new_hdr;
                if (hdr_saved <= 0) continue;

                // Find the smallest `sf` increase (`+1..+4`) that brings the band peak within `target_lav`.
                const max_target_f: f32 = @floatFromInt(target_lav + 1);
                var step_sf: i32 = 1;
                while (step_sf <= 4) : (step_sf += 1) {
                    const cand_sf = cur_sf + step_sf;
                    if (cand_sf > 255) break;
                    const ok_prev = (k == 0) or (@abs(cand_sf - nonzero_sfs[k - 1]) <= 60);
                    const ok_next = (k + 1 == nonzero_sfs.len) or (@abs(nonzero_sfs[k + 1] - cand_sf) <= 60);
                    if (!ok_prev or !ok_next) continue;

                    const cand_sf_u8: u8 = @intCast(cand_sf);
                    const inv_gain = quant_tables.inv_gain_pow34_table[cand_sf_u8];
                    const scaled_peak = scratch.band_peak_pow34[idx] * inv_gain;
                    if (scaled_peak + quant_tables.mse_magic_zero < 1.0) break;
                    const target_magic: f32 = switch (target_lav) {
                        1 => quant_tables.mse_magic_one,
                        2 => quant_tables.mse_magic_two,
                        4 => quant_tables.mse_magic_34,
                        else => quant_tables.mse_magic_hi,
                    };
                    if (scaled_peak + target_magic >= max_target_f) continue;

                    const gain = quant_tables.gain_table[cand_sf_u8];
                    const gain8: simd.F32x8 = @splat(gain);
                    const gain4: simd.F32x4 = @splat(gain);
                    var q_cand: [256]i16 = undefined;
                    var dist_v8: simd.F32x8 = @splat(0.0);
                    var dist_v4: simd.F32x4 = @splat(0.0);
                    var re_v8: simd.F32x8 = @splat(0.0);
                    var re_v4: simd.F32x4 = @splat(0.0);
                    var max_mag8: @Vector(8, i16) = @splat(0);
                    var max_mag4: @Vector(4, i16) = @splat(0);

                    for (0..g_len) |w| {
                        const base = (win_base + w) * 128;
                        const row = w * width;
                        var pos: usize = 0;
                        while (pos + 8 <= width) : (pos += 8) {
                            const line = base + start + pos;
                            const res = quantizer.quantizeVec(8, true, scratch.abs_pow34[line..][0..8].*, scratch.neg_mask[line..][0..8].*, inv_gain);
                            q_cand[row + pos ..][0..8].* = res.q;
                            max_mag8 = @max(max_mag8, res.mag);
                            const mag_arr: [8]i16 = res.mag;
                            var p43_arr: [8]f32 = undefined;
                            inline for (0..8) |j| p43_arr[j] = quant_tables.pow43_table[@intCast(mag_arr[j])];
                            const recon = @as(simd.F32x8, p43_arr) * gain8;
                            const d = scratch.abs_spec[line..][0..8].* - recon;
                            dist_v8 = simd.mulAdd(simd.F32x8, d, d, dist_v8);
                            re_v8 = simd.mulAdd(simd.F32x8, recon, recon, re_v8);
                        }
                        if (pos + 4 <= width) {
                            const line = base + start + pos;
                            const res = quantizer.quantizeVec(4, true, scratch.abs_pow34[line..][0..4].*, scratch.neg_mask[line..][0..4].*, inv_gain);
                            q_cand[row + pos ..][0..4].* = res.q;
                            max_mag4 = @max(max_mag4, res.mag);
                            const mag_arr: [4]i16 = res.mag;
                            var p43_arr: [4]f32 = undefined;
                            inline for (0..4) |j| p43_arr[j] = quant_tables.pow43_table[@intCast(mag_arr[j])];
                            const recon = @as(simd.F32x4, p43_arr) * gain4;
                            const d = scratch.abs_spec[line..][0..4].* - recon;
                            dist_v4 = simd.mulAdd(simd.F32x4, d, d, dist_v4);
                            re_v4 = simd.mulAdd(simd.F32x4, recon, recon, re_v4);
                        }
                    }

                    const new_max_abs = @max(@reduce(.Max, max_mag8), @reduce(.Max, max_mag4));
                    if (new_max_abs <= 0) break;
                    if (new_max_abs > target_lav) continue;

                    const new_re: f32 = @reduce(.Add, re_v8) + @reduce(.Add, re_v4);
                    if (orig_e > 0.0 and new_re < 0.84 * orig_e) break;

                    const new_dist: f32 = @reduce(.Add, dist_v8) + @reduce(.Add, dist_v4);
                    const dist_limit = @max(cur_d * 1.25, scratch.band_thr_real[idx] * 0.90);
                    if (new_dist > dist_limit) break;

                    const new_spec_bits: i32 = @intCast(huffman.spectralBandBits(target_cb, q_cand[0..count]) orelse break);
                    const delta_sf_bits = sfDeltaBitDiff(nonzero_sfs, k, cur_sf, cand_sf);
                    const net_saved = old_spec_bits - new_spec_bits - delta_sf_bits + hdr_saved;
                    if (net_saved > 0) {
                        const delta_d = new_dist - cur_d;
                        const rd_gain = lam * @as(f32, @floatFromInt(net_saved)) - delta_d * inv_thr_eff;
                        if (rd_gain > best_gain) {
                            best_gain = rd_gain;
                            best_sf = cand_sf;
                            best_cb = target_cb;
                            best_dist = new_dist;
                            best_re = new_re;
                            @memcpy(best_q[0..count], q_cand[0..count]);
                            found = true;
                        }
                    }
                    // The smallest feasible `cand_sf` has the lowest distortion for this `target_cb`.
                    break;
                }
            }

            if (found) {
                for (0..g_len) |w| {
                    const base = (win_base + w) * 128;
                    @memcpy(ch.quantized[base + start .. base + end], best_q[w * width .. (w + 1) * width]);
                }
                ch.scalefactors[idx] = @intCast(best_sf);
                ch.codebooks[idx] = best_cb;
                nonzero_sfs[k] = best_sf;
                nonzero_dist[k] = best_dist;
                nonzero_recon_e[k] = best_re;
                modified = true;
                if (k == 0) first_sf_changed = true;
            }
        }
        win_base += g_len;
    }

    return .{ .modified = modified, .first_sf_changed = first_sf_changed };
}

/// Post-section exact tuple-level `|q| -> |q| - 1` RDO pass across all active bands
/// (`cb 1..11`) using each band's assigned Huffman codebook.
/// Steps down borderline coefficients (including CB-11 escape boundaries like `16->15`,
/// `32->31`, `64->63`) strictly when `delta_dist * inv_thr_eff < lam * bits_saved`,
/// while guarding band RMS loudness (`>= 0.88 * orig_e`) and keeping every nonzero band active.
fn refinePostSectionTupleRdo(
    ch: *frame.ChannelStream,
    input: ChannelQuantInput,
    scratch: *const ChannelQuantScratch,
    wg: frame.WindowGroups,
    max_sfb: usize,
    nonzero_indices: []const usize,
    nonzero_sfs: []const i32,
    nonzero_dist: []f32,
    nonzero_recon_e: []f32,
    lam: f32,
) struct { bits_saved: u32, crossed_cb_boundary: bool } {
    var total_bits_saved: u32 = 0;
    var crossed_cb_boundary = false;

    for (nonzero_indices, 0..) |idx, k| {
        const cb = ch.codebooks[idx];
        if (cb < 1 or cb > 11) continue;

        const orig_e = scratch.band_energy[idx];
        var cur_r = nonzero_recon_e[k];
        const min_recon_e = 0.88 * orig_e;
        if (orig_e > 0.0 and cur_r <= min_recon_e) continue;

        const g = idx / max_sfb;
        const b = idx % max_sfb;
        const win_base = wg.winBase(g);
        const g_len: usize = wg.lengths[g];
        const start: usize = input.swb_offsets[b];
        const end: usize = input.swb_offsets[b + 1];

        var nz_in_band: usize = 0;
        for (0..g_len) |w| {
            const base = (win_base + w) * 128;
            for (ch.quantized[base + start .. base + end]) |v| {
                if (v != 0) nz_in_band += 1;
            }
        }
        if (nz_in_band == 0) continue;

        const gain = quant_tables.gain_table[@intCast(nonzero_sfs[k])];
        const inv_thr_eff = 1.0 / @max(scratch.band_thr_eff[idx], 1e-12);
        var cur_d = nonzero_dist[k];
        // Tight per-band distortion ceiling (+0.33 dB max, or <= 0.75 * masking threshold)
        // and strict RD slope (0.70 * lam): harvests borderline and escape-cliff bit savings
        // without shifting the TVBR quality floor.
        const dist_limit = @max(cur_d * 1.08, scratch.band_thr_real[idx] * 0.75);
        const eff_lam = lam * 0.70;

        if (cb <= 4) {
            for (0..g_len) |w| {
                const base = (win_base + w) * 128;
                var pos: usize = start;
                while (pos < end) : (pos += 4) {
                    var q: [4]i16 = ch.quantized[base + pos ..][0..4].*;
                    if ((q[0] | q[1] | q[2] | q[3]) == 0) continue;
                    var cur_bits = huffman.quadBits(cb, q[0], q[1], q[2], q[3]);
                    inline for (0..4) |lane| {
                        const qv = q[lane];
                        if (qv != 0) {
                            const mag: u32 = @abs(qv);
                            if (mag > 1 or nz_in_band > 1) {
                                const q_new: i16 = if (qv > 0) qv - 1 else qv + 1;
                                const cand_bits = huffman.quadBits(
                                    cb,
                                    if (lane == 0) q_new else q[0],
                                    if (lane == 1) q_new else q[1],
                                    if (lane == 2) q_new else q[2],
                                    if (lane == 3) q_new else q[3],
                                );
                                if (cand_bits < cur_bits) {
                                    const abs_x = scratch.abs_spec[base + pos + lane];
                                    const r_old = quant_tables.pow43_table[mag] * gain;
                                    const r_new = quant_tables.pow43_table[mag - 1] * gain;
                                    const dre = r_old * r_old - r_new * r_new;
                                    if (orig_e <= 0.0 or cur_r - dre >= min_recon_e) {
                                        const d_old = abs_x - r_old;
                                        const d_new = abs_x - r_new;
                                        const dd = d_new * d_new - d_old * d_old;
                                        const saved: f32 = @floatFromInt(cur_bits - cand_bits);
                                        if (cur_d + dd <= dist_limit and dd * inv_thr_eff < eff_lam * saved) {
                                            q[lane] = q_new;
                                            ch.quantized[base + pos + lane] = q_new;
                                            total_bits_saved += cur_bits - cand_bits;
                                            cur_bits = cand_bits;
                                            cur_r -= dre;
                                            cur_d = @max(0.0, cur_d + dd);
                                            if (mag == 1) nz_in_band -= 1;
                                            if (mag == 2) {
                                                crossed_cb_boundary = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for (0..g_len) |w| {
                const base = (win_base + w) * 128;
                var pos: usize = start;
                while (pos < end) : (pos += 2) {
                    var q: [2]i16 = ch.quantized[base + pos ..][0..2].*;
                    if ((q[0] | q[1]) == 0) continue;
                    var cur_bits = huffman.pairBits(cb, q[0], q[1]);
                    inline for (0..2) |lane| {
                        const qv = q[lane];
                        if (qv != 0) {
                            const mag: u32 = @abs(qv);
                            if (mag > 1 or nz_in_band > 1) {
                                const q_new: i16 = if (qv > 0) qv - 1 else qv + 1;
                                const cand_bits = huffman.pairBits(
                                    cb,
                                    if (lane == 0) q_new else q[0],
                                    if (lane == 1) q_new else q[1],
                                );
                                if (cand_bits < cur_bits) {
                                    const abs_x = scratch.abs_spec[base + pos + lane];
                                    const r_old = quant_tables.pow43_table[mag] * gain;
                                    const r_new = quant_tables.pow43_table[mag - 1] * gain;
                                    const dre = r_old * r_old - r_new * r_new;
                                    if (orig_e <= 0.0 or cur_r - dre >= min_recon_e) {
                                        const d_old = abs_x - r_old;
                                        const d_new = abs_x - r_new;
                                        const dd = d_new * d_new - d_old * d_old;
                                        const saved: f32 = @floatFromInt(cur_bits - cand_bits);
                                        if (cur_d + dd <= dist_limit and dd * inv_thr_eff < eff_lam * saved) {
                                            q[lane] = q_new;
                                            ch.quantized[base + pos + lane] = q_new;
                                            total_bits_saved += cur_bits - cand_bits;
                                            cur_bits = cand_bits;
                                            cur_r -= dre;
                                            cur_d = @max(0.0, cur_d + dd);
                                            if (mag == 1) nz_in_band -= 1;
                                            if (mag == 3 or mag == 5 or mag == 8 or mag == 13) {
                                                crossed_cb_boundary = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        nonzero_dist[k] = cur_d;
        nonzero_recon_e[k] = cur_r;
    }

    return .{ .bits_saved = total_bits_saved, .crossed_cb_boundary = crossed_cb_boundary };
}

fn sfDeltaBitDiff(nonzero_sfs: []const i32, k: usize, old_sf: i32, new_sf: i32) i32 {
    var old_bits: i32 = 0;
    var new_bits: i32 = 0;
    if (k > 0) {
        old_bits += @intCast(huffman.scalefactorDeltaBits(old_sf - nonzero_sfs[k - 1]));
        new_bits += @intCast(huffman.scalefactorDeltaBits(new_sf - nonzero_sfs[k - 1]));
    }
    if (k + 1 < nonzero_sfs.len) {
        old_bits += @intCast(huffman.scalefactorDeltaBits(nonzero_sfs[k + 1] - old_sf));
        new_bits += @intCast(huffman.scalefactorDeltaBits(nonzero_sfs[k + 1] - new_sf));
    }
    return new_bits - old_bits;
}

fn shouldWantPns(
    force_exit: bool,
    was: bool,
    has_rate_band: bool,
    dist_frac: f32,
    spread: f32,
    dist_tot: f32,
    thr_tot: f32,
    cost_keep: f32,
    cost_pns: f32,
) bool {
    if (force_exit) return false;
    const hole_frac: f32 = if (was) 0.35 else 0.50;
    if (dist_frac > hole_frac and spread >= pns.pns_min_spread) {
        return true;
    }
    if (has_rate_band and dist_tot > thr_tot * (if (was) @as(f32, 2.0) else @as(f32, 4.0))) {
        const bias: f32 = if (was) 1.35 else 0.70;
        return cost_pns < cost_keep * bias;
    }
    return false;
}

fn nmrCommitAll(
    channels: []*frame.ChannelStream,
    inputs: []const ChannelQuantInput,
    scratches: []const ChannelQuantScratch,
    include_ics_info: []const bool,
    slots: []const NmrSlot,
    step: i32,
    fixed_overhead_bits: u32,
    lam: f32,
    channel_pool: ?*pool.ChannelPool,
) u32 {
    if (channel_pool) |cp| {
        const Ctx = struct {
            channels: []*frame.ChannelStream,
            inputs: []const ChannelQuantInput,
            scratches: []const ChannelQuantScratch,
            include_ics_info: []const bool,
            slots: []const NmrSlot,
            step: i32,
            lam: f32,
            ch_bits: [8]u32 = @splat(0),

            fn run(self: *@This(), c: usize, _: usize) void {
                const slot = &self.slots[c];
                self.ch_bits[c] = if (slot.n_act == 0 and !slot.has_is and !slot.has_pns)
                    frame.countChannelStreamBits(self.channels[c], self.inputs[c].swb_offsets, self.include_ics_info[c])
                else
                    nmrCommitChannel(
                        self.channels[c],
                        self.inputs[c],
                        &self.scratches[c],
                        slot,
                        self.step,
                        self.include_ics_info[c],
                        self.lam,
                    );
            }
        };
        var ctx: Ctx = .{
            .channels = channels,
            .inputs = inputs,
            .scratches = scratches,
            .include_ics_info = include_ics_info,
            .slots = slots,
            .step = step,
            .lam = lam,
        };
        cp.parallelFor(channels.len, &ctx, Ctx.run);
        var total: u32 = fixed_overhead_bits;
        for (0..channels.len) |c| total += ctx.ch_bits[c];
        return total;
    }
    var total: u32 = fixed_overhead_bits;
    for (channels, inputs, scratches, include_ics_info, slots) |ch, inp, *sc, inc, *slot| {
        if (slot.n_act == 0 and !slot.has_is and !slot.has_pns) {
            total += frame.countChannelStreamBits(ch, inp.swb_offsets, inc);
            continue;
        }
        total += nmrCommitChannel(ch, inp, sc, slot, step, inc, lam);
    }
    return total;
}

fn estimateLambdaCenter(active_slots: []const NmrSlot, scratches: []const ChannelQuantScratch) f32 {
    var sum_d_nd: f32 = 0.0;
    var sum_d_nb: f32 = 0.0;
    for (active_slots, scratches) |*slot, *sc| {
        for (0..slot.n_act) |k| {
            const b = slot.act[k];
            const nc: usize = slot.bnc[b];
            if (nc < 2) continue;
            const d_nd = @max(sc.cand_nd[b][nc - 1] - sc.cand_nd[b][0], 0.0);
            const nb_lo: f32 = @floatFromInt(sc.cand_nb[b][0]);
            const nb_hi: f32 = @floatFromInt(sc.cand_nb[b][nc - 1]);
            const d_nb = @max(nb_lo - nb_hi, 1.0);
            sum_d_nd += d_nd;
            sum_d_nb += d_nb;
        }
    }
    return if (sum_d_nb > 0.0 and sum_d_nd > 0.0)
        std.math.clamp(sum_d_nd / sum_d_nb, 1e-8, 1e8)
    else
        1.0;
}

fn runWideCoarseFallback(
    channels: []*frame.ChannelStream,
    inputs: []const ChannelQuantInput,
    scratches: []ChannelQuantScratch,
    include_ics_info: []const bool,
    active_slots: []NmrSlot,
    fixed_overhead_bits: u32,
    upper: u32,
    total_bits: u32,
    trellis_bits: u32,
    lam_in: f32,
    hi_base: f32,
) u32 {
    const wide_step: u8 = 4;
    for (active_slots, inputs, scratches) |*slot, inp, *sc| {
        for (0..slot.n_act) |k| {
            const b = slot.act[k];
            const bi = slot.bidx[b];
            const min_sf = sc.band_min_sf[bi];
            const max_nz_sf: u8 = @intCast(@min(sc.band_zero_sf[bi] - 1, 255));
            const sfb = slot.bsfb[b];
            const n_cand = buildNmrBandCurve(
                sc,
                b,
                bi,
                slot.bwin[b],
                slot.bglen[b],
                inp.swb_offsets[sfb],
                inp.swb_offsets[sfb + 1],
                min_sf,
                max_nz_sf,
                wide_step,
                1.0 / @max(sc.band_thr_eff[bi], 1e-12),
                null,
                0.0,
                0,
            );
            slot.blo[b] = min_sf;
            slot.bnc[b] = @max(n_cand, 1);
            slot.chosen[b] = 0;
        }
        if (slot.n_act > 1) {
            nmrChainRepair(slot, sc, wide_step);
        }
    }
    const actual_delta: i32 = @as(i32, @intCast(total_bits)) - @as(i32, @intCast(trellis_bits));
    const new_target_i: i32 = @as(i32, @intCast(upper)) - actual_delta - 16;
    const new_target: u32 = if (new_target_i > 0) @intCast(new_target_i) else 0;
    const lam_hi = @max(hi_base * 1000.0, lam_in * 1000.0);
    const res = nmrSolveSlotsBits(active_slots, scratches, wide_step, new_target, lam_in, lam_hi, 10, 12);
    return nmrCommitAll(channels, inputs, scratches, include_ics_info, active_slots, wide_step, fixed_overhead_bits, res.lam, null);
}

fn removePnsFromSlot(slot: *NmrSlot, sc: *ChannelQuantScratch, is_pns_slot: *const [max_grouped_sfb]bool) void {
    var n: usize = 0;
    for (0..slot.n_act) |k| {
        const sb = slot.act[k];
        if (is_pns_slot[sb]) {
            sc.band_active[slot.bidx[sb]] = false;
        } else {
            slot.act[n] = sb;
            n += 1;
        }
    }
    slot.n_act = n;
    if (slot.n_act > 1) {
        nmrChainRepair(slot, sc, 1);
    }
}

/// Evaluates conservative dual-trigger RDO PNS (hole-fill + rate-pressure RDO) across
/// all channels (handling CPE pairs jointly so M/S + PNS legality is strictly preserved).
/// Returns the total number of channel-bands newly converted to ISO Codebook 13 (`NOISE_HCB`).
fn applyRdoPns(
    channels: []*frame.ChannelStream,
    inputs: []const ChannelQuantInput,
    scratches: []ChannelQuantScratch,
    slots: []NmrSlot,
    pns_ctx: pns.QuantPnsContext,
    has_rate_band: bool,
    threshold_scale: f32,
    lam: f32,
) u32 {
    const n_ch = channels.len;
    const inv_thr_scale = 1.0 / @max(threshold_scale, 1e-6);

    // Map each active `(channel, bi)` -> slot band index (`0xFF` if inactive/zeroed).
    var band_to_slot: [8][max_grouped_sfb]u8 = @splat(@splat(0xFF));
    var ch_in_pair: [8]bool = @splat(false);
    var slot_is_pns: [8][max_grouped_sfb]bool = @splat(@splat(false));
    var ch_pns_added: [8]u32 = @splat(0);

    for (0..n_ch) |c| {
        for (0..slots[c].n_act) |k| {
            const sb = slots[c].act[k];
            band_to_slot[c][slots[c].bidx[sb]] = sb;
        }
    }

    var total_added: u32 = 0;

    // 1. Evaluate CPE pairs jointly (preserving strict ISO M/S + PNS semantics).
    for (pns_ctx.pairs) |pair| {
        const cl: usize = pair.left_ch;
        const cr: usize = pair.right_ch;
        if (cl >= n_ch or cr >= n_ch) continue;
        ch_in_pair[cl] = true;
        ch_in_pair[cr] = true;

        const info_l = &pns_ctx.infos[cl];
        const info_r = &pns_ctx.infos[cr];
        if (!info_l.has_any or !info_r.has_any) continue;
        if (inputs[cl].per_ch_bps > pns.pns_max_bitrate_per_ch_bps) continue;

        const gch_l: usize = pns_ctx.global_ch[cl];
        const gch_r: usize = pns_ctx.global_ch[cr];
        const is_short = slots[cl].is_short;
        const grid: usize = if (is_short) 1 else 0;
        const bands = slots[cl].max_sfb;
        const n_groups = slots[cl].wg.count;
        const ms_info = pair.ms_info;

        var rem_act_l = slots[cl].n_act;
        var rem_act_r = slots[cr].n_act;

        for (0..n_groups) |g| {
            for (1..bands) |b| {
                const bi = g * bands + b;
                if (channels[cr].codebooks[bi] == 14 or channels[cr].codebooks[bi] == 15) continue;
                if (!info_l.can_pns[bi] or !info_r.can_pns[bi]) {
                    pns_ctx.state.run_on[gch_l][grid][bi] = 0;
                    pns_ctx.state.run_on[gch_r][grid][bi] = 0;
                    continue;
                }

                const sb_l = band_to_slot[cl][bi];
                const sb_r = band_to_slot[cr][bi];
                // Need at least one active channel in this band, and never drop the last SF anchor.
                if (sb_l == 0xFF and sb_r == 0xFF) continue;
                if (sb_l != 0xFF and rem_act_l <= 1) continue;
                if (sb_r != 0xFF and rem_act_r <= 1) continue;

                // Keep `ms_mask_present` exact without inflating frame overhead:
                // - mask_present == 2 (MS_ALL): every dual-PNS band is correlated (`ms_used = 1`).
                // - mask_present == 0 (MS_NONE): every dual-PNS band is decorrelated (`ms_used = 0`).
                // - mask_present == 1 (per-band): freely set `ms_used[bi]` at 0 extra bits.
                const want_corr = info_l.want_correlated[bi];
                if (ms_info.mask_present == 2 and !want_corr) continue;
                if (ms_info.mask_present == 0 and want_corr) continue;

                const e_l = scratches[cl].band_energy[bi];
                const e_r = scratches[cr].band_energy[bi];
                const thr_l = scratches[cl].band_thr_real[bi] * inv_thr_scale;
                const thr_r = scratches[cr].band_thr_real[bi] * inv_thr_scale;
                const eff_l = @max(scratches[cl].band_thr_eff[bi], 1e-12);
                const eff_r = @max(scratches[cr].band_thr_eff[bi], 1e-12);

                const nd_l: f32 = if (sb_l != 0xFF) scratches[cl].cand_nd[sb_l][slots[cl].chosen[sb_l]] else e_l / eff_l;
                const nd_r: f32 = if (sb_r != 0xFF) scratches[cr].cand_nd[sb_r][slots[cr].chosen[sb_r]] else e_r / eff_r;
                const nb_l: f32 = if (sb_l != 0xFF) @floatFromInt(scratches[cl].cand_nb[sb_l][slots[cl].chosen[sb_l]]) else 0.0;
                const nb_r: f32 = if (sb_r != 0xFF) @floatFromInt(scratches[cr].cand_nb[sb_r][slots[cr].chosen[sb_r]]) else 0.0;

                const dist_l = nd_l * eff_l;
                const dist_r = nd_r * eff_r;
                const dist_tot = dist_l + dist_r;
                const e_tot = e_l + e_r;
                const thr_tot = thr_l + thr_r;
                const spread = @min(info_l.spread[bi], info_r.spread[bi]);

                const was = pns_ctx.state.was_pns[gch_l][grid][bi] and pns_ctx.state.was_pns[gch_r][grid][bi];
                const force_exit = (e_l > pns.pns_max_energy_to_thr * thr_l) or (e_r > pns.pns_max_energy_to_thr * thr_r);
                const near_mask = e_tot < 2.0 * thr_tot;
                const dist_frac = dist_tot / @max(e_tot, 1e-9);
                const severe_hole = !force_exit and dist_frac > 0.72 and spread >= pns.pns_min_spread;

                const nmr_pns_l = (e_l * @max(0.0, 1.0 - info_l.spread[bi] * info_l.spread[bi])) / eff_l;
                const nmr_pns_r = (e_r * @max(0.0, 1.0 - info_r.spread[bi] * info_r.spread[bi])) / eff_r;
                const want = shouldWantPns(
                    force_exit,
                    was,
                    has_rate_band,
                    dist_frac,
                    spread,
                    dist_tot,
                    thr_tot,
                    (nd_l + nd_r) + lam * (nb_l + nb_r),
                    (nmr_pns_l + nmr_pns_r) + lam * (2.0 * pns.pns_signal_bits),
                );

                const accept = pns_ctx.state.updateDebounce(gch_l, is_short, bi, want, force_exit, near_mask, severe_hole);
                _ = pns_ctx.state.updateDebounce(gch_r, is_short, bi, want, force_exit, near_mask, severe_hole);
                if (!accept) continue;

                const nrg_l = pns_ctx.state.quantizeNoiseEnergy(gch_l, is_short, bi, info_l.pns_energy_per_win[bi]);
                const nrg_r = pns_ctx.state.quantizeNoiseEnergy(gch_r, is_short, bi, info_r.pns_energy_per_win[bi]);
                channels[cl].codebooks[bi] = frame.noise_hcb;
                channels[cl].noise_energies[bi] = nrg_l;
                channels[cr].codebooks[bi] = frame.noise_hcb;
                channels[cr].noise_energies[bi] = nrg_r;
                slots[cl].has_pns = true;
                slots[cr].has_pns = true;

                if (ms_info.mask_present == 1) {
                    ms_info.used[bi] = if (want_corr) 1 else 0;
                }

                if (sb_l != 0xFF) {
                    slot_is_pns[cl][sb_l] = true;
                    rem_act_l -= 1;
                }
                if (sb_r != 0xFF) {
                    slot_is_pns[cr][sb_r] = true;
                    rem_act_r -= 1;
                }
                ch_pns_added[cl] += 1;
                ch_pns_added[cr] += 1;
                total_added += 2;
            }
        }
    }

    // 2. Evaluate solo (SCE) channels independently.
    for (0..n_ch) |c| {
        if (ch_in_pair[c]) continue;
        const info = &pns_ctx.infos[c];
        if (!info.has_any or inputs[c].per_ch_bps > pns.pns_max_bitrate_per_ch_bps) continue;

        const gch: usize = pns_ctx.global_ch[c];
        const is_short = slots[c].is_short;
        const grid: usize = if (is_short) 1 else 0;
        const bands = slots[c].max_sfb;
        var rem_act = slots[c].n_act;

        for (0..slots[c].n_act) |k| {
            if (rem_act <= 1) break;
            const sb = slots[c].act[k];
            const bi = slots[c].bidx[sb];
            const sfb = bi % bands;
            if (sfb == 0 or !info.can_pns[bi]) {
                pns_ctx.state.run_on[gch][grid][bi] = 0;
                continue;
            }

            const e = scratches[c].band_energy[bi];
            const thr = scratches[c].band_thr_real[bi] * inv_thr_scale;
            const eff = @max(scratches[c].band_thr_eff[bi], 1e-12);
            const nd = scratches[c].cand_nd[sb][slots[c].chosen[sb]];
            const nb: f32 = @floatFromInt(scratches[c].cand_nb[sb][slots[c].chosen[sb]]);
            const dist = nd * eff;
            const spread = info.spread[bi];

            const was = pns_ctx.state.was_pns[gch][grid][bi];
            const force_exit = e > pns.pns_max_energy_to_thr * thr;
            const near_mask = e < 2.0 * thr;
            const dist_frac = dist / @max(e, 1e-9);
            const severe_hole = !force_exit and dist_frac > 0.72 and spread >= pns.pns_min_spread;

            const nmr_pns = (e * @max(0.0, 1.0 - spread * spread)) / eff;
            const want = shouldWantPns(
                force_exit,
                was,
                has_rate_band,
                dist_frac,
                spread,
                dist,
                thr,
                nd + lam * nb,
                nmr_pns + lam * pns.pns_signal_bits,
            );

            if (!pns_ctx.state.updateDebounce(gch, is_short, bi, want, force_exit, near_mask, severe_hole)) {
                continue;
            }

            const nrg = pns_ctx.state.quantizeNoiseEnergy(gch, is_short, bi, info.pns_energy_per_win[bi]);
            channels[c].codebooks[bi] = frame.noise_hcb;
            channels[c].noise_energies[bi] = nrg;
            slots[c].has_pns = true;
            slot_is_pns[c][sb] = true;
            rem_act -= 1;
            ch_pns_added[c] += 1;
            total_added += 1;
        }
    }

    if (total_added > 0) {
        for (0..n_ch) |c| {
            if (ch_pns_added[c] > 0) {
                removePnsFromSlot(&slots[c], &scratches[c], &slot_is_pns[c]);
            }
        }
    }
    return total_added;
}

fn commitPnsState(channels: []*frame.ChannelStream, pns_ctx: ?pns.QuantPnsContext) void {
    const ctx = pns_ctx orelse return;
    for (channels, 0..) |ch, c| {
        ctx.state.commitChannelState(ctx.global_ch[c], ch.isShort(), ch);
    }
}

pub fn quantizeChannelsJointNmr(
    channels: []*frame.ChannelStream,
    inputs: []const ChannelQuantInput,
    scratches: []ChannelQuantScratch,
    include_ics_info: []const bool,
    fixed_overhead_bits: u32,
    threshold_scale: f32,
    low_bits: ?u32,
    high_bits: ?u32,
    max_bits: u32,
    pns_ctx: ?pns.QuantPnsContext,
) u32 {
    return quantizeChannelsJointNmrWithHints(
        channels,
        inputs,
        scratches,
        include_ics_info,
        fixed_overhead_bits,
        threshold_scale,
        low_bits,
        high_bits,
        max_bits,
        pns_ctx,
        .{},
        null,
    );
}

pub fn quantizeChannelsJointNmrWithHints(
    channels: []*frame.ChannelStream,
    inputs: []const ChannelQuantInput,
    scratches: []ChannelQuantScratch,
    include_ics_info: []const bool,
    fixed_overhead_bits: u32,
    threshold_scale: f32,
    low_bits: ?u32,
    high_bits: ?u32,
    max_bits: u32,
    pns_ctx: ?pns.QuantPnsContext,
    hint: quantizer.QuantizeHint,
    out_feedback: ?*quantizer.QuantizeFeedback,
) u32 {
    std.debug.assert(channels.len <= 8);
    if (out_feedback) |fb| fb.* = .{};
    const has_rate_band = (low_bits != null and high_bits != null);
    const direct_fine = !has_rate_band;
    const low_rate_law = has_rate_band and inputs[0].per_ch_bps <= 40000;
    const init_step: u8 = if (direct_fine) 1 else 6;
    // With width-normalized waterfilling (`cand_nd = N_b * dist / thr_scaled`), every band
    // converges to uniform `dist / thr_scaled`. Use `-0.55` (`~0.68 * thr_scaled`) for normal
    // modes and `-0.75` (`~0.59 * thr_scaled`) at archival TVBR (`> 110 kbps/ch`) to match
    // the expected high-quality bitrate envelope.
    const target_nd: f32 = if (!has_rate_band and inputs[0].per_ch_bps > 110000) -0.75 else -0.55;

    var slots: [8]NmrSlot = @splat(.{});
    var any_active = false;
    var any_coded_band = false;
    var known_overhead: u32 = fixed_overhead_bits;
    var var_side_heur: u32 = 0;

    var ch_active: [8]bool = @splat(false);
    if (hint.channel_pool) |cp| {
        const SetupCtx = struct {
            channels: []*frame.ChannelStream,
            inputs: []const ChannelQuantInput,
            scratches: []ChannelQuantScratch,
            slots: *[8]NmrSlot,
            ch_active: *[8]bool,
            threshold_scale: f32,
            has_rate_band: bool,
            direct_fine: bool,
            init_step: u8,

            fn run(self: *@This(), c: usize, _: usize) void {
                self.ch_active[c] = nmrSetupChannel(
                    self.channels[c],
                    self.inputs[c],
                    &self.scratches[c],
                    &self.slots[c],
                    self.threshold_scale,
                    self.has_rate_band,
                    self.direct_fine,
                    self.init_step,
                );
            }
        };
        var sctx: SetupCtx = .{
            .channels = channels,
            .inputs = inputs,
            .scratches = scratches,
            .slots = &slots,
            .ch_active = &ch_active,
            .threshold_scale = threshold_scale,
            .has_rate_band = has_rate_band,
            .direct_fine = direct_fine,
            .init_step = init_step,
        };
        cp.parallelFor(channels.len, &sctx, SetupCtx.run);
    } else {
        for (channels, inputs, scratches, 0..) |ch, inp, *sc, c| {
            ch_active[c] = nmrSetupChannel(ch, inp, sc, &slots[c], threshold_scale, has_rate_band, direct_fine, init_step);
        }
    }

    for (channels, include_ics_info, 0..) |ch, inc, c| {
        if (ch_active[c]) any_active = true;
        if (slots[c].n_act > 0) any_coded_band = true;
        const is_short = ch.isShort();
        known_overhead += 8 + 2 + frame.countTnsBits(&ch.tns, is_short);
        if (inc) known_overhead += frame.countIcsInfoBits(is_short);
        var_side_heur += (@as(u32, @intCast(slots[c].n_act)) * 13) / 10 + 14;
    }

    const overhead_est: u32 = if (hint.side_bits_hint) |sb_hint| blk: {
        const min_side: i32 = -@as(i32, @intCast(var_side_heur * 2 + 128));
        const max_side: i32 = @intCast(var_side_heur * 3 + 64);
        const clamped_side = std.math.clamp(sb_hint, min_side, max_side);
        const est_i: i32 = @as(i32, @intCast(known_overhead)) + clamped_side;
        break :blk @intCast(@max(est_i, @as(i32, @intCast(fixed_overhead_bits))));
    } else known_overhead + var_side_heur;

    if (!any_active) {
        var total = fixed_overhead_bits;
        for (channels, inputs, include_ics_info) |ch, inp, inc| {
            ch.max_sfb = 0;
            total += frame.countChannelStreamBits(ch, inp.swb_offsets, inc);
        }
        commitPnsState(channels, pns_ctx);
        return total;
    }

    const pairs: []const pns.PairLink = if (hint.pairs.len > 0)
        hint.pairs
    else if (pns_ctx) |ctx|
        ctx.pairs
    else
        &.{};

    if (!any_coded_band) {
        const total = nmrCommitAll(channels, inputs, scratches, include_ics_info, slots[0..channels.len], 1, fixed_overhead_bits, 1.0, hint.channel_pool);
        if (total > max_bits) {
            const capped = quantizer.enforceMaxBitsFallback(channels, inputs, include_ics_info, fixed_overhead_bits, max_bits, pairs);
            commitPnsState(channels, pns_ctx);
            return capped;
        }
        commitPnsState(channels, pns_ctx);
        return total;
    }

    const active_slots = slots[0..channels.len];
    const lam_center = estimateLambdaCenter(active_slots, scratches);

    // TVBR single-pass direct fine trellis (`step = 1`, `[sf_est - 2, sf_est + 4]`).
    // Under width-normalized waterfilling (`cand_nd = N_b * dist / thr_scaled`), the exact
    // optimality condition `d(cand_nd)/dR = -lam` gives a dimensionless theoretical
    // `lam_theory = 2 * ln(2) * 2^target_nd`; a tight bracket prevents runaway flattening.
    if (direct_fine) {
        const lam_theory: f32 = 1.38629436 * @exp2(target_nd);
        var tvbr_lo: f32 = lam_theory * 0.25;
        var tvbr_hi: f32 = lam_theory * 4.0;
        var lam: f32 = lam_theory;
        var trellis_bits: u32 = 0;

        if (hint.warm_lambda >= tvbr_lo and hint.warm_lambda <= tvbr_hi and std.math.isFinite(hint.warm_lambda)) {
            lam = hint.warm_lambda;
            trellis_bits = nmrEvalSlots(active_slots, scratches, 1, lam);
            const st = nmrNdStat(active_slots, scratches) orelse target_nd;
            if (@abs(st - target_nd) > 0.04) {
                if (st > target_nd) {
                    tvbr_hi = lam;
                } else {
                    tvbr_lo = lam;
                }
                const res = nmrSolveSlotsNd(active_slots, scratches, 1, target_nd, tvbr_lo, tvbr_hi, 2);
                lam = res.lam;
                trellis_bits = res.trellis_bits;
            }
        } else {
            const res = nmrSolveSlotsNd(active_slots, scratches, 1, target_nd, tvbr_lo, tvbr_hi, 4);
            lam = res.lam;
            trellis_bits = res.trellis_bits;
        }

        if (pns_ctx) |ctx| {
            const pns_added = applyRdoPns(channels, inputs, scratches, active_slots, ctx, false, threshold_scale, lam);
            if (pns_added > 0) {
                trellis_bits = nmrEvalSlots(active_slots, scratches, 1, lam);
            }
        }

        var total_bits = nmrCommitAll(channels, inputs, scratches, include_ics_info, active_slots, 1, fixed_overhead_bits, lam, hint.channel_pool);
        var used_fallback = false;

        const lam_pre_cap = lam;
        if (total_bits > max_bits) {
            const actual_delta: i32 = @as(i32, @intCast(total_bits)) - @as(i32, @intCast(trellis_bits));
            const new_target: u32 = @intCast(@max(@as(i32, 0), @as(i32, @intCast(max_bits)) - actual_delta - 12));
            const cap_res = nmrSolveSlotsBits(active_slots, scratches, 1, new_target, lam, lam * 128.0, 6, 8);
            lam = cap_res.lam;
            trellis_bits = cap_res.trellis_bits;
            total_bits = nmrCommitAll(channels, inputs, scratches, include_ics_info, active_slots, 1, fixed_overhead_bits, lam, hint.channel_pool);
        }
        if (total_bits > max_bits) {
            used_fallback = true;
            total_bits = runWideCoarseFallback(
                channels,
                inputs,
                scratches,
                include_ics_info,
                active_slots,
                fixed_overhead_bits,
                max_bits,
                total_bits,
                trellis_bits,
                lam_pre_cap,
                lam_center * 1e4,
            );
        }
        if (total_bits > max_bits) {
            used_fallback = true;
            total_bits = quantizer.enforceMaxBitsFallback(channels, inputs, include_ics_info, fixed_overhead_bits, max_bits, pairs);
        }
        if (!used_fallback) {
            if (out_feedback) |fb| {
                fb.final_lambda = lam;
                fb.side_bits = @as(i32, @intCast(total_bits)) - @as(i32, @intCast(known_overhead + trellis_bits));
            }
        }
        commitPnsState(channels, pns_ctx);
        return total_bits;
    }

    // CBR / ABR / CVBR: Pass 1 coarse (`step = 6/8`) -> Pass 2 fine (`step = 1`).
    const cstep: u8 = init_step;
    const lo_base: f32 = @max(lam_center * 1e-3, 1e-12);
    const hi_base: f32 = @min(lam_center * 1e3, 1e12);
    const upper: u32 = @min(high_bits.?, max_bits);
    const lower: u32 = @min(low_bits.?, upper);

    var solve_mode: enum { natural, target_bits } = .natural;
    var target_trellis_bits: u32 = 0;

    // Bracket the natural `nd` probe around `lam_theory` when using pure perceptual
    // width-normalized waterfilling (`per_ch_bps >= 64k`), preventing runaway flattening.
    // Warm-start from previous frame's `lambda` (or `lam_center` on low-rate frames) to skip
    // or tighten the natural-NMR search when the frame is clearly rate-constrained or steady.
    const lam_theory: f32 = 1.38629436 * @exp2(target_nd);
    var nd_lo: f32 = if (inputs[0].per_ch_bps >= 64000) lam_theory * 0.125 else lo_base;
    var nd_hi: f32 = if (inputs[0].per_ch_bps >= 64000) lam_theory * 8.0 else hi_base;

    var lam: f32 = lam_center;
    var trellis_bits: u32 = 0;
    var resolved_coarse = false;
    var nd_iters: usize = 7;

    const probe_lam: f32 = if (hint.warm_lambda > 0.0 and std.math.isFinite(hint.warm_lambda))
        std.math.clamp(hint.warm_lambda, lo_base, hi_base)
    else if (low_rate_law)
        lam_center
    else
        0.0;

    if (probe_lam > 0.0) {
        const probe_bits = nmrEvalSlots(active_slots, scratches, cstep, probe_lam);
        const probe_st = nmrNdStat(active_slots, scratches) orelse target_nd;
        const probe_total = overhead_est + probe_bits;
        if (probe_st >= target_nd and probe_total > upper) {
            // Natural quality (`lam_nat <= probe_lam`) provably exceeds `upper`:
            // jump straight to bit-target bisection using an adaptive bracket above `probe_lam`.
            solve_mode = .target_bits;
            target_trellis_bits = upper -| (overhead_est + 12);
            const tight_hi: f32 = @min(probe_lam * 8.0, hi_base * 100.0);
            const tight_bits = nmrEvalSlots(active_slots, scratches, cstep, tight_hi);
            const res = if (tight_bits <= target_trellis_bits)
                nmrSolveSlotsBits(active_slots, scratches, cstep, target_trellis_bits, probe_lam, tight_hi, 4, 24)
            else
                nmrSolveSlotsBits(active_slots, scratches, cstep, target_trellis_bits, tight_hi, hi_base * 100.0, 7, 24);
            lam = res.lam;
            trellis_bits = res.trellis_bits;
            resolved_coarse = true;
        } else if (probe_st > target_nd + 0.15 and probe_total <= upper) {
            // Rate-constrained frame whose warm-start `probe_lam` already lands below `upper`
            // with distortion above `target_nd`: either accept an immediate hit or step down
            // once to bracket `target_bits` directly without a full ND + wide-Bits round-trip.
            const dest_bits = upper -| (overhead_est + 12);
            if (probe_bits <= dest_bits and probe_bits + 24 >= dest_bits) {
                solve_mode = .target_bits;
                target_trellis_bits = dest_bits;
                lam = probe_lam;
                trellis_bits = probe_bits;
                resolved_coarse = true;
            } else {
                const step_lo: f32 = @max(probe_lam * 0.125, lo_base * 0.01);
                const lo_bits = nmrEvalSlots(active_slots, scratches, cstep, step_lo);
                const lo_st = nmrNdStat(active_slots, scratches) orelse target_nd;
                if (lo_st >= target_nd and overhead_est + lo_bits > upper) {
                    solve_mode = .target_bits;
                    target_trellis_bits = dest_bits;
                    const res = nmrSolveSlotsBits(active_slots, scratches, cstep, dest_bits, step_lo, probe_lam, 4, 24);
                    lam = res.lam;
                    trellis_bits = res.trellis_bits;
                    resolved_coarse = true;
                } else {
                    if (lo_st < target_nd) {
                        if (step_lo > nd_lo and step_lo < nd_hi) nd_lo = step_lo;
                        if (probe_lam > nd_lo and probe_lam < nd_hi) nd_hi = probe_lam;
                        nd_iters = 4;
                    } else if (step_lo > nd_lo and step_lo < nd_hi) {
                        nd_hi = step_lo;
                        nd_iters = 5;
                    }
                }
            }
        } else if (probe_st <= target_nd and probe_total + 192 < lower) {
            // Natural quality provably falls below `lower - 192`: jump straight to bit-target bisection.
            solve_mode = .target_bits;
            const aim_total = @min(upper -| 16, lower + @min((upper - lower) / 2, 40));
            target_trellis_bits = aim_total -| overhead_est;
            const tight_lo: f32 = @max(probe_lam * 0.125, lo_base * 0.01);
            const tight_bits = nmrEvalSlots(active_slots, scratches, cstep, tight_lo);
            const res = if (tight_bits >= target_trellis_bits)
                nmrSolveSlotsBits(active_slots, scratches, cstep, target_trellis_bits, tight_lo, probe_lam, 4, 24)
            else
                nmrSolveSlotsBits(active_slots, scratches, cstep, target_trellis_bits, lo_base * 0.01, tight_lo, 7, 24);
            lam = res.lam;
            trellis_bits = res.trellis_bits;
            resolved_coarse = true;
        } else if (@abs(probe_st - target_nd) <= 0.03 and probe_total >= lower and probe_total <= upper) {
            // Steady-state natural hit inside `[lower, upper]` in a single probe.
            lam = probe_lam;
            trellis_bits = probe_bits;
            resolved_coarse = true;
        } else {
            // Narrow the ND bracket using the probe result and save iterations.
            if (probe_lam > nd_lo and probe_lam < nd_hi) {
                if (probe_st > target_nd) {
                    nd_hi = probe_lam;
                } else {
                    nd_lo = probe_lam;
                }
                nd_iters = 5;
            }
        }
    }

    if (!resolved_coarse) {
        const coarse_res = nmrSolveSlotsNd(active_slots, scratches, cstep, target_nd, nd_lo, nd_hi, nd_iters);
        lam = coarse_res.lam;
        trellis_bits = coarse_res.trellis_bits;
        const coarse_total_est = overhead_est + trellis_bits;

        if (coarse_total_est > upper + 256) {
            solve_mode = .target_bits;
            target_trellis_bits = upper -| (overhead_est + 12);
            const res = nmrSolveSlotsBits(active_slots, scratches, cstep, target_trellis_bits, lam, hi_base * 100.0, 8, 24);
            lam = res.lam;
            trellis_bits = res.trellis_bits;
        } else if (coarse_total_est + 192 < lower) {
            solve_mode = .target_bits;
            const aim_total = @min(upper -| 16, lower + @min((upper - lower) / 2, 40));
            target_trellis_bits = aim_total -| overhead_est;
            const res = nmrSolveSlotsBits(active_slots, scratches, cstep, target_trellis_bits, lo_base * 0.01, lam, 8, 24);
            lam = res.lam;
            trellis_bits = res.trellis_bits;
        }
    }

    // PASS 2: Fine grid refinement (`step = 1`, contiguous coverage of `cstep`).
    // When Pass 1's coarse `cstep` grid undershoots `target_trellis_bits`, widen `down_reach`
    // to `cstep - 1` so Pass 2 can recover the full `[coarse_sf - (cstep - 1), coarse_sf]` gap.
    const pass2_down_reach: u8 = if (solve_mode == .target_bits and trellis_bits + 64 < target_trellis_bits)
        cstep - 1
    else if (cstep > 6)
        4
    else
        3;
    const Pass2Refiner = struct {
        active_slots: []NmrSlot,
        inputs: []const ChannelQuantInput,
        scratches: []ChannelQuantScratch,
        cstep: u8,
        down_reach: u8,

        fn run(self: *@This(), c: usize, _: usize) void {
            const slot = &self.active_slots[c];
            const inp = self.inputs[c];
            const sc = &self.scratches[c];
            const step_c = self.cstep;
            for (0..slot.n_act) |k| {
                const b = slot.act[k];
                const bi = slot.bidx[b];
                const c_idx = slot.chosen[b];
                const coarse_sf: u8 = @intCast(@min(@as(u32, slot.blo[b]) + @as(u32, c_idx) * step_c, 255));
                const coarse_nd = sc.cand_nd[b][c_idx];
                const coarse_nb = sc.cand_nb[b][c_idx];

                const min_sf = sc.band_min_sf[bi];
                const max_nz_sf: u8 = @intCast(@min(sc.band_zero_sf[bi] - 1, 255));
                const down_reach: u8 = self.down_reach;
                const flo: u8 = @max(min_sf, coarse_sf -| down_reach);
                const up_reach: u32 = if (c_idx + 1 >= slot.bnc[b])
                    @as(u32, step_c - 1)
                else if (step_c > 6)
                    3
                else
                    2;
                const fhi: u8 = @min(max_nz_sf, @as(u8, @intCast(@min(@as(u32, coarse_sf) + up_reach, 255))));

                const sfb = slot.bsfb[b];
                const n_cand = buildNmrBandCurve(
                    sc,
                    b,
                    bi,
                    slot.bwin[b],
                    slot.bglen[b],
                    inp.swb_offsets[sfb],
                    inp.swb_offsets[sfb + 1],
                    flo,
                    fhi,
                    1,
                    1.0 / @max(sc.band_thr_eff[bi], 1e-12),
                    coarse_sf,
                    coarse_nd,
                    coarse_nb,
                );
                slot.blo[b] = flo;
                slot.bnc[b] = @max(n_cand, 1);
                slot.chosen[b] = @min(coarse_sf - flo, slot.bnc[b] - 1);
            }
            if (slot.n_act > 1) {
                nmrChainRepair(slot, sc, 1);
            }
        }
    };
    var p2_ctx: Pass2Refiner = .{
        .active_slots = active_slots,
        .inputs = inputs,
        .scratches = scratches,
        .cstep = cstep,
        .down_reach = pass2_down_reach,
    };
    if (hint.channel_pool) |cp| {
        cp.parallelFor(active_slots.len, &p2_ctx, Pass2Refiner.run);
    } else {
        for (0..active_slots.len) |c| p2_ctx.run(c, 0);
    }

    const pass2_span: f32 = if (inputs[0].per_ch_bps >= 50000) 12.0 else 8.0;
    const pass2_iters: usize = if (inputs[0].per_ch_bps >= 50000) 5 else 4;
    const pass2_tol: u32 = if (inputs[0].per_ch_bps >= 50000) 8 else 12;
    if (solve_mode == .natural) {
        const res = nmrSolveSlotsNd(active_slots, scratches, 1, target_nd, lam / pass2_span, lam * pass2_span, pass2_iters);
        lam = res.lam;
        trellis_bits = res.trellis_bits;
    } else {
        const res = nmrSolveSlotsBits(active_slots, scratches, 1, target_trellis_bits, lam / pass2_span, lam * pass2_span, pass2_iters, pass2_tol);
        lam = res.lam;
        trellis_bits = res.trellis_bits;
    }

    // Conservative dual-trigger RDO PNS: replace starved/hole-ridden noise bands and
    // re-spend the freed bits on surviving tonal/core bands.
    if (pns_ctx) |ctx| {
        const pns_added = applyRdoPns(channels, inputs, scratches, active_slots, ctx, true, threshold_scale, lam);
        if (pns_added > 0) {
            const pns_bits_est: u32 = pns_added * @as(u32, @intFromFloat(pns.pns_signal_bits));
            if (solve_mode == .target_bits) {
                const res = nmrSolveSlotsBits(
                    active_slots,
                    scratches,
                    1,
                    target_trellis_bits -| pns_bits_est,
                    lam / 8.0,
                    lam * 1.5,
                    4,
                    12,
                );
                lam = res.lam;
                trellis_bits = res.trellis_bits;
            } else {
                trellis_bits = nmrEvalSlots(active_slots, scratches, 1, lam);
            }
        }
    }

    var total_bits = nmrCommitAll(channels, inputs, scratches, include_ics_info, active_slots, 1, fixed_overhead_bits, lam, hint.channel_pool);
    var used_fallback = false;

    if (total_bits < lower) {
        const actual_delta: i32 = @as(i32, @intCast(total_bits)) - @as(i32, @intCast(trellis_bits));
        const aim_total = @min(upper, lower + @min((upper - lower) / 2, 32));
        const nudge_target: u32 = @intCast(@max(@as(i32, 0), @as(i32, @intCast(aim_total)) - actual_delta));
        const res = nmrSolveSlotsBits(active_slots, scratches, 1, nudge_target, lam / 16.0, lam, 4, 8);
        lam = res.lam;
        trellis_bits = res.trellis_bits;
        total_bits = nmrCommitAll(channels, inputs, scratches, include_ics_info, active_slots, 1, fixed_overhead_bits, lam, hint.channel_pool);
    }

    const lam_pre_retry = lam;
    var retry: usize = 0;
    while (total_bits > upper and retry < 2) : (retry += 1) {
        const actual_delta: i32 = @as(i32, @intCast(total_bits)) - @as(i32, @intCast(trellis_bits));
        const new_target: u32 = @intCast(@max(@as(i32, 0), @as(i32, @intCast(upper)) - actual_delta - 12));
        const near_hi = lam * 4.0;
        const near_bits = nmrEvalSlots(active_slots, scratches, 1, near_hi);
        const res = if (near_bits <= new_target)
            nmrSolveSlotsBits(active_slots, scratches, 1, new_target, lam, near_hi, 3, 8)
        else
            nmrSolveSlotsBits(active_slots, scratches, 1, new_target, near_hi, lam * 64.0, 5, 8);
        lam = res.lam;
        trellis_bits = res.trellis_bits;
        total_bits = nmrCommitAll(channels, inputs, scratches, include_ics_info, active_slots, 1, fixed_overhead_bits, lam, hint.channel_pool);
    }

    if (total_bits > upper) {
        used_fallback = true;
        total_bits = runWideCoarseFallback(
            channels,
            inputs,
            scratches,
            include_ics_info,
            active_slots,
            fixed_overhead_bits,
            upper,
            total_bits,
            trellis_bits,
            lam_pre_retry,
            hi_base,
        );
    }

    if (total_bits > upper) {
        used_fallback = true;
        total_bits = quantizer.enforceMaxBitsFallback(channels, inputs, include_ics_info, fixed_overhead_bits, upper, pairs);
    }
    if (!used_fallback) {
        if (out_feedback) |fb| {
            fb.final_lambda = lam;
            fb.side_bits = @as(i32, @intCast(total_bits)) - @as(i32, @intCast(known_overhead + trellis_bits));
        }
    }
    commitPnsState(channels, pns_ctx);
    return total_bits;
}

test "nmrChainRepair drops unreachable quiet band while preserving loud neighbors" {
    var sc: ChannelQuantScratch = .{};
    var slot: NmrSlot = .{
        .n_bnd = 3,
        .n_act = 3,
    };
    slot.bidx[0] = 0;
    slot.bidx[1] = 1;
    slot.bidx[2] = 2;
    slot.blo[0] = 140;
    slot.bnc[0] = 3;
    slot.blo[1] = 40;
    slot.bnc[1] = 3;
    slot.blo[2] = 144;
    slot.bnc[2] = 3;
    slot.act[0] = 0;
    slot.act[1] = 1;
    slot.act[2] = 2;
    sc.band_peak_pow34[0] = 5000.0;
    sc.band_peak_pow34[1] = 5.0;
    sc.band_peak_pow34[2] = 6000.0;
    sc.band_active[0] = true;
    sc.band_active[1] = true;
    sc.band_active[2] = true;

    nmrChainRepair(&slot, &sc, 6);
    try std.testing.expectEqual(@as(usize, 2), slot.n_act);
    try std.testing.expectEqual(@as(u8, 0), slot.act[0]);
    try std.testing.expectEqual(@as(u8, 2), slot.act[1]);
    try std.testing.expect(!sc.band_active[1]);
}

test "pooled CPE trellis allocates more bits to complex channel under shared lambda" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48000);

    var spec_loud: [1024]f32 = @splat(0.0);
    var spec_quiet: [1024]f32 = @splat(0.0);
    for (0..384) |k| {
        const kf: f32 = @floatFromInt(k);
        spec_loud[k] = 20000.0 * @sin(kf * 0.19) / (1.0 + kf * 0.01);
        if (k < 64) {
            spec_quiet[k] = 600.0 * @cos(kf * 0.23);
        }
    }

    var thr_loud: [max_grouped_sfb]f32 = @splat(1.0);
    var thr_quiet: [max_grouped_sfb]f32 = @splat(1.0);
    for (0..long_tbl.num_sfb) |b| {
        const s = long_tbl.offsets[b];
        const e = long_tbl.offsets[b + 1];
        var el: f32 = 0.0;
        var eq: f32 = 0.0;
        for (s..e) |k| {
            el += spec_loud[k] * spec_loud[k];
            eq += spec_quiet[k] * spec_quiet[k];
        }
        thr_loud[b] = @max(el * 0.004, 1.0);
        thr_quiet[b] = @max(eq * 0.004, 1.0);
    }

    var ch0: frame.ChannelStream = .{};
    var ch1: frame.ChannelStream = .{};
    var chs = [_]*frame.ChannelStream{ &ch0, &ch1 };
    const inps = [_]ChannelQuantInput{
        .{ .spectrum = &spec_loud, .thresholds = &thr_loud, .swb_offsets = long_tbl.offsets, .max_sfb = 40, .sample_rate = 48000, .per_ch_bps = 48000 },
        .{ .spectrum = &spec_quiet, .thresholds = &thr_quiet, .swb_offsets = long_tbl.offsets, .max_sfb = 40, .sample_rate = 48000, .per_ch_bps = 48000 },
    };
    var scs = [_]ChannelQuantScratch{ .{}, .{} };
    const incs = [_]bool{ false, false };

    const total = quantizeChannelsJointNmr(&chs, &inps, &scs, &incs, 40, 1.0, 1800, 2100, 12000, null);
    try std.testing.expect(total <= 2100);
    const bits0 = frame.countChannelStreamBits(&ch0, long_tbl.offsets, false);
    const bits1 = frame.countChannelStreamBits(&ch1, long_tbl.offsets, false);
    try std.testing.expectEqual(total, 40 + bits0 + bits1);
    try std.testing.expect(bits0 > bits1 * 2);
}

test "refinePostSectionTupleRdo steps down borderline CB-11 escape cliff and keeps band nonzero" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48000);

    var ch: frame.ChannelStream = .{};
    ch.max_sfb = 1;
    ch.codebooks[0] = 11;
    const sf: u8 = 100; // gain = 1.0
    const gain = quant_tables.gain_table[sf];

    // Band 0 has 4 lines: one borderline `16` just above the 15.5 rounding edge,
    // plus three solid coefficients so RMS energy stays well above 0.88 * orig_e.
    var spec: [1024]f32 = @splat(0.0);
    spec[0] = (quant_tables.pow43_table[15] + 0.55 * (quant_tables.pow43_table[16] - quant_tables.pow43_table[15])) * gain;
    spec[1] = quant_tables.pow43_table[14] * gain;
    spec[2] = -quant_tables.pow43_table[13] * gain;
    spec[3] = quant_tables.pow43_table[12] * gain;

    var sc: ChannelQuantScratch = .{};
    const stats = quantizer.prepareBandSpectrum(&spec, &sc, 0, 1, 0, 4);
    sc.band_energy[0] = stats.energy;
    sc.band_thr_eff[0] = stats.energy * 0.01;
    sc.band_thr_real[0] = stats.energy * 0.04;

    ch.quantized[0] = 16;
    ch.quantized[1] = 14;
    ch.quantized[2] = -13;
    ch.quantized[3] = 12;

    const r0 = quant_tables.pow43_table[16] * gain;
    const r1 = quant_tables.pow43_table[14] * gain;
    const r2 = quant_tables.pow43_table[13] * gain;
    const r3 = quant_tables.pow43_table[12] * gain;
    const d0 = spec[0] - r0;
    var nz_idx = [_]usize{0};
    var nz_sf = [_]i32{sf};
    var nz_dist = [_]f32{d0 * d0};
    var nz_re = [_]f32{r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3};

    const bits_before = huffman.spectralBandBits(11, ch.quantized[0..4]).?;
    const thr: [max_grouped_sfb]f32 = @splat(1.0);
    const inp = ChannelQuantInput{
        .spectrum = &spec,
        .thresholds = &thr,
        .swb_offsets = long_tbl.offsets,
        .max_sfb = 1,
        .sample_rate = 48000,
        .per_ch_bps = 96000,
    };
    const rdo_res = refinePostSectionTupleRdo(&ch, inp, &sc, ch.windowGroups(), 1, &nz_idx, &nz_sf, &nz_dist, &nz_re, 1.0);
    const bits_after = huffman.spectralBandBits(11, ch.quantized[0..4]).?;

    try std.testing.expect(rdo_res.bits_saved >= 2);
    // Stepping 16 -> 15 saves escape bits inside CB-11 without unlocking a narrower codebook (CB-9/10 LAV = 12).
    try std.testing.expect(!rdo_res.crossed_cb_boundary);
    try std.testing.expectEqual(@as(i16, 15), ch.quantized[0]);
    try std.testing.expectEqual(bits_before - bits_after, rdo_res.bits_saved);
}

test "nudgeIsolatedSections collapses 1-band CB-5 island into surrounding CB-3/4 sections" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48000);

    var ch: frame.ChannelStream = .{};
    ch.max_sfb = 34;
    const sf: u8 = 100; // gain = 1.0
    const gain = quant_tables.gain_table[sf];

    // SFBs 27..29 and 31..33 (32 lines each) are sparse peak-2 bands (4-tuple CB 3/4 codes
    // zero quads in 1 bit/4 lines vs 2 bits/4 lines in 2-tuple CB 5+), while band 30 has a
    // single peak 3 (isolated 1-band CB 5+ island). Nudging band 30's SF +1 scales 3 -> 2,
    // collapsing 3 sections into 1 (-18 hdr bits).
    var spec: [1024]f32 = @splat(0.0);
    const active_bands = [_]usize{ 27, 28, 29, 30, 31, 32, 33 };
    for (active_bands) |b| {
        const s = long_tbl.offsets[b];
        const e = long_tbl.offsets[b + 1];
        for (s..e, 0..) |k, j| {
            const q_val: i16 = if (b == 30 and j == 0)
                3
            else if (j < 8 and (j & 1) == 0)
                2
            else if (j < 8)
                -1
            else
                0;
            const sign: f32 = if (q_val < 0) -1.0 else 1.0;
            // Place band 30's sole `3` near the lower rounding edge so `sf + 1` maps `3 -> 2` cleanly.
            spec[k] = if (b == 30 and j == 0)
                quant_tables.pow43_table[2] * gain + 0.60 * (quant_tables.pow43_table[3] - quant_tables.pow43_table[2]) * gain
            else
                sign * quant_tables.pow43_table[@intCast(@abs(q_val))] * gain;
        }
    }

    var sc: ChannelQuantScratch = .{};
    var nz_idx: [7]usize = active_bands;
    var nz_sf: [7]i32 = @splat(sf);
    var nz_dist: [7]f32 = @splat(0.0);
    var nz_re: [7]f32 = undefined;
    var had_nz: [max_grouped_sfb]bool = @splat(false);

    for (active_bands, 0..) |b, bi| {
        const s = long_tbl.offsets[b];
        const e = long_tbl.offsets[b + 1];
        const st = quantizer.prepareBandSpectrum(&spec, &sc, 0, 1, s, e);
        sc.band_energy[b] = st.energy;
        sc.band_peak_pow34[b] = st.peak_pow34;
        sc.band_thr_real[b] = st.energy * 0.25;
        sc.band_thr_eff[b] = st.energy * 0.008;
        ch.scalefactors[b] = sf;
        for (s..e, 0..) |k, j| {
            ch.quantized[k] = if (b == 30 and j == 0)
                3
            else if (j < 8 and (j & 1) == 0)
                2
            else if (j < 8)
                -1
            else
                0;
        }
        nz_re[bi] = st.energy;
        had_nz[b] = true;
    }
    ch.global_gain = sf;
    const before_sect = sections.optimizeChannelSections(&ch, long_tbl.offsets, false);
    try std.testing.expect(ch.codebooks[29] == 3 or ch.codebooks[29] == 4);
    try std.testing.expect(ch.codebooks[30] >= 5);
    try std.testing.expect(ch.codebooks[31] == 3 or ch.codebooks[31] == 4);

    const thr: [max_grouped_sfb]f32 = @splat(1.0);
    const inp = ChannelQuantInput{
        .spectrum = &spec,
        .thresholds = &thr,
        .swb_offsets = long_tbl.offsets,
        .max_sfb = 34,
        .sample_rate = 48000,
        .per_ch_bps = 64000,
    };
    const res = nudgeIsolatedSections(&ch, inp, &sc, ch.windowGroups(), 34, &nz_idx, &nz_sf, &nz_dist, &nz_re, &had_nz, 1.0);
    try std.testing.expect(res.modified);
    try std.testing.expect(ch.codebooks[30] == 3 or ch.codebooks[30] == 4);
    const after_sect = sections.optimizeChannelSections(&ch, long_tbl.offsets, false);
    try std.testing.expect(after_sect.totalBits() < before_sect.totalBits());
}
