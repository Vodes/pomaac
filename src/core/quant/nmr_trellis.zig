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

const max_grouped_sfb = quantizer.max_grouped_sfb;
const nmr_max_cand = quantizer.nmr_max_cand;
const ChannelQuantScratch = quantizer.ChannelQuantScratch;
const ChannelQuantInput = quantizer.ChannelQuantInput;

const NmrSlot = struct {
    wg: frame.WindowGroups = .{},
    max_sfb: usize = 0,
    is_short: bool = false,
    has_is: bool = false,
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
        const rd = quantizer.evalBandRateDistortion(true, true, scratch, win_base, g_len, start, end, sf_u8);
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
            const hf_mul: f32 = if (hf_db > 0.0) std.math.pow(f32, 10.0, hf_db * 0.1) else 1.0;
            // Waterfilling width correction: in `sum(w_b * D_b/T_b + lam * R_b)`, since
            // `dD_b/dR_b = -(2*ln2 / N_b) * D_b`, weighting by `N_b` makes every band
            // converge to uniform `D_b / T_b = lam / (2*ln2)` regardless of SFB width (4..32 lines).
            const n_lines_f: f32 = @floatFromInt(scratch.band_lines[idx]);
            const width_w: f32 = if (law_blend >= 1.0)
                n_lines_f
            else if (law_blend <= 0.0)
                1.0
            else
                std.math.pow(f32, n_lines_f, law_blend);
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

            // TVBR (`direct_fine`): single fine window `[sf_est - 3, sf_est + 4]` (<= 8 candidates).
            // Low-bitrate CBR/ABR (`law_blend < 0.5`): low/mid bands (< 4 kHz) reach `min_sf` so
            // loudness-weighted allocation can fund full bass/mid clarity, while HF bands stay
            // anchored near `[sf_est - 12, max_nz_sf]` to avoid evaluating unreachable fine SFs.
            const band_freq_hz: f32 = @as(f32, @floatFromInt(start)) *
                (@as(f32, @floatFromInt(input.sample_rate)) * 0.5 / (if (is_short) @as(f32, 128.0) else @as(f32, 1024.0)));
            const pass1_lo_i: i32 = if (direct_fine)
                @max(@as(i32, min_sf), sf_est_i - 3)
            else if (law_blend < 0.5 and band_freq_hz < 4000.0)
                @as(i32, min_sf)
            else
                @max(@as(i32, min_sf), sf_est_i - 12);
            const pass1_hi_i: i32 = if (direct_fine)
                @min(@as(i32, max_nz_sf), sf_est_i + 4)
            else
                @as(i32, max_nz_sf);
            const pass1_lo: u8 = @intCast(@min(pass1_lo_i, pass1_hi_i));
            const pass1_hi: u8 = @intCast(@max(pass1_lo_i, pass1_hi_i));

            const sb = slot.n_bnd;
            const n_cand = buildNmrBandCurve(
                scratch,
                sb,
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

fn nmrEvalSlots(
    slots: []NmrSlot,
    scratches: []const ChannelQuantScratch,
    step: i32,
    lam: f32,
) u32 {
    var lamsf: [121]f32 = undefined;
    var lamsf_rev: [121]f32 = undefined;
    for (0..121) |i| {
        const c = lam * @as(f32, @floatFromInt(huffman.scalefactor_lengths[i]));
        lamsf[i] = c;
        lamsf_rev[120 - i] = c;
    }

    var total_bits: u32 = 0;
    var dp: [nmr_max_cand]f32 = undefined;
    var dpp: [nmr_max_cand]f32 = undefined;
    var node: [nmr_max_cand]f32 = undefined;
    var bp: [max_grouped_sfb][nmr_max_cand]u8 = undefined;

    for (slots, scratches) |*slot, *sc| {
        if (slot.n_act == 0) continue;

        const b0 = slot.act[0];
        const nc0: usize = slot.bnc[b0];
        for (0..nc0) |o| {
            dp[o] = sc.cand_nd[b0][o] + lam * @as(f32, @floatFromInt(sc.cand_nb[b0][o]));
        }

        for (1..slot.n_act) |k| {
            const b = slot.act[k];
            const pb = slot.act[k - 1];
            const nc: usize = slot.bnc[b];
            const pnc: usize = slot.bnc[pb];
            @memcpy(dpp[0..pnc], dp[0..pnc]);
            for (0..nc) |o| {
                node[o] = sc.cand_nd[b][o] + lam * @as(f32, @floatFromInt(sc.cand_nb[b][o]));
            }
            const base: i32 = @as(i32, slot.blo[b]) - @as(i32, slot.blo[pb]);
            simd.nmrTrellisStep(
                dp[0..nc],
                bp[k][0..nc],
                dpp[0..pnc],
                node[0..nc],
                &lamsf,
                &lamsf_rev,
                nc,
                pnc,
                base,
                step,
            );
        }

        const blast = slot.act[slot.n_act - 1];
        const nclast: usize = slot.bnc[blast];
        var best_o: usize = 0;
        var best_c: f32 = std.math.floatMax(f32);
        for (0..nclast) |o| {
            if (dp[o] < best_c) {
                best_c = dp[o];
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

    for (slots, scratches) |*slot, *sc| {
        for (0..slot.n_act) |k| {
            const b = slot.act[k];
            const bi = slot.bidx[b];
            const thr_real = sc.band_thr_real[bi];
            const thr_eff = sc.band_thr_eff[bi];
            if (!(thr_real > 0.0 and thr_eff > 0.0)) continue;
            const dist = sc.cand_nd[b][slot.chosen[b]] * thr_eff;
            const nd_val = @max(@log2(@max(dist / thr_real, 1e-6)), -4.0);
            sum_all += nd_val;
            n_all += 1;
            if (!slot.hftx[b]) {
                sum_main += nd_val;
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
) struct { lam: f32, trellis_bits: u32 } {
    var lo_l: f32 = @max(lo_init, 1e-12);
    var hi_l: f32 = @max(hi_init, lo_l * 1.01);
    var lam: f32 = geomMeanF32(lo_l, hi_l);
    var bits: u32 = 0;

    for (0..iters) |it| {
        lam = geomMeanF32(lo_l, hi_l);
        bits = nmrEvalSlots(slots, scratches, step, lam);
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
    inv_thr_eff: f32,
    lam: f32,
) struct { max_abs: i16, modified: bool } {
    var max_abs = max_abs_in;
    var modified = false;
    if (max_abs <= 0) return .{ .max_abs = 0, .modified = false };

    const try_peak_clip = isCodebookBoundaryPeak(max_abs);
    const try_deadzone = max_abs <= 4;
    if (!try_peak_clip and !try_deadzone) return .{ .max_abs = max_abs, .modified = false };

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
            }
            const new_max: u32 = @intCast(max_abs - 1);
            const new_bits = huffman.bestSpectralBandBitsNear(true, q_try[0..count], new_max);
            if (new_bits < old_bits) {
                const saved: f32 = @floatFromInt(old_bits - new_bits);
                if (delta_dist * inv_thr_eff < lam * saved) {
                    @memcpy(q_buf[0..count], q_try[0..count]);
                    max_abs -= 1;
                    modified = true;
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

        for (0..count) |i| {
            const q = q_buf[i];
            if (q == 0) continue;
            if (q == 1 or q == -1) {
                const w = i / width;
                const k = start + (i % width);
                const idx_line = (win_base + w) * 128 + k;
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

        if (n_pruned > 0 and n_remaining_nz > 0) {
            const old_bits = huffman.bestSpectralBandBitsNear(true, q_buf[0..count], @intCast(max_abs));
            const new_bits = huffman.bestSpectralBandBitsNear(true, q_try[0..count], @intCast(max_abs));
            if (new_bits < old_bits) {
                const saved: f32 = @floatFromInt(old_bits - new_bits);
                if (delta_dist * inv_thr_eff < lam * saved) {
                    modified = true;
                    for (0..g_len) |w| {
                        const base = (win_base + w) * 128;
                        @memcpy(quantized[base + start .. base + end], q_try[w * width .. (w + 1) * width]);
                    }
                }
            }
        }
    }

    return .{ .max_abs = max_abs, .modified = modified };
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
            if (existing_cb == 14 or existing_cb == 15) continue;
            if (!is_planned[idx]) {
                ch.codebooks[idx] = 0;
                continue;
            }

            const sf_u8 = planned_sf[idx];
            const start: usize = input.swb_offsets[b];
            const end: usize = input.swb_offsets[b + 1];
            const inv_thr_eff = 1.0 / @max(scratch.band_thr_eff[idx], 1e-12);

            // Fused SIMD quantization + distortion + recon-energy pass.
            const inv_gain = quant_tables.inv_gain_pow34_table[sf_u8];
            const gain = quant_tables.gain_table[sf_u8];
            const gain8: simd.F32x8 = @splat(gain);
            const gain4: simd.F32x4 = @splat(gain);
            var max_mag8: @Vector(8, i16) = @splat(0);
            var max_mag4: @Vector(4, i16) = @splat(0);
            var dist_v8: simd.F32x8 = @splat(0.0);
            var dist_v4: simd.F32x4 = @splat(0.0);
            var re_v8: simd.F32x8 = @splat(0.0);
            var re_v4: simd.F32x4 = @splat(0.0);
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
                    dist_v8 = @mulAdd(simd.F32x8, d, d, dist_v8);
                    re_v8 = @mulAdd(simd.F32x8, recon, recon, re_v8);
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
                    dist_v4 = @mulAdd(simd.F32x4, d, d, dist_v4);
                    re_v4 = @mulAdd(simd.F32x4, recon, recon, re_v4);
                }
            }
            var max_abs_q = @max(@reduce(.Max, max_mag8), @reduce(.Max, max_mag4));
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
                    inv_thr_eff,
                    lam,
                );
                if (rdo.modified) {
                    max_abs_q = rdo.max_abs;
                    const st = quantizer.bandDistortionAndReconEnergy(scratch, &ch.quantized, win_base, g_len, start, end, sf_u8);
                    band_dist = st.dist;
                    band_re = st.recon_energy;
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
    for (0..nonzero_count) |k| {
        const idx = nonzero_indices[k];
        const g = idx / max_sfb;
        const b = idx % max_sfb;
        const wb = wg.winBase(g);
        const g_len: usize = wg.lengths[g];
        const start: usize = input.swb_offsets[b];
        const end: usize = input.swb_offsets[b + 1];
        const sf = nonzero_sfs[k];
        const orig_e = scratch.band_energy[idx];
        const inv_thr_eff = 1.0 / @max(scratch.band_thr_eff[idx], 1e-12);

        if (sf < 255 and orig_e > 0.0 and nonzero_recon_e[k] < 0.7071 * orig_e) {
            const cand_sf = sf + 1;
            const ok_prev = (k == 0) or (@abs(cand_sf - nonzero_sfs[k - 1]) <= 60);
            const ok_next = (k + 1 == nonzero_count) or (@abs(nonzero_sfs[k + 1] - cand_sf) <= 60);
            if (ok_prev and ok_next) {
                const nxt = quantizer.bandDistortionAndReconEnergy(scratch, &ch.quantized, wb, g_len, start, end, @intCast(cand_sf));
                var old_sf_bits: i32 = 0;
                var new_sf_bits: i32 = 0;
                if (k > 0) {
                    old_sf_bits += @intCast(huffman.scalefactorDeltaBits(sf - nonzero_sfs[k - 1]));
                    new_sf_bits += @intCast(huffman.scalefactorDeltaBits(cand_sf - nonzero_sfs[k - 1]));
                }
                if (k + 1 < nonzero_count) {
                    old_sf_bits += @intCast(huffman.scalefactorDeltaBits(nonzero_sfs[k + 1] - sf));
                    new_sf_bits += @intCast(huffman.scalefactorDeltaBits(nonzero_sfs[k + 1] - cand_sf));
                }
                const d_bits: f32 = @floatFromInt(new_sf_bits - old_sf_bits);
                if (nxt.dist < nonzero_dist[k] and ((nxt.dist - nonzero_dist[k]) * inv_thr_eff + lam * d_bits) < 0.0) {
                    nonzero_sfs[k] = cand_sf;
                    nonzero_dist[k] = nxt.dist;
                    ch.scalefactors[idx] = @intCast(cand_sf);
                    continue;
                }
            }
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

                var old_sf_bits: i32 = 0;
                var new_sf_bits: i32 = 0;
                if (k > 0) {
                    old_sf_bits += @intCast(huffman.scalefactorDeltaBits(cur_sf - nonzero_sfs[k - 1]));
                    new_sf_bits += @intCast(huffman.scalefactorDeltaBits(t_sf - nonzero_sfs[k - 1]));
                }
                if (k + 1 < nonzero_count) {
                    old_sf_bits += @intCast(huffman.scalefactorDeltaBits(nonzero_sfs[k + 1] - cur_sf));
                    new_sf_bits += @intCast(huffman.scalefactorDeltaBits(nonzero_sfs[k + 1] - t_sf));
                }
                if (new_sf_bits >= old_sf_bits) continue;

                const s1 = quantizer.bandDistortionAndReconEnergy(scratch, &ch.quantized, wb, g_len, start, end, @intCast(t_sf));
                const saved: f32 = @floatFromInt(old_sf_bits - new_sf_bits);
                // Guard against large amplitude-shift distortion on high-SNR bands: only accept
                // gain-only snapping when distortion stays within masking threshold (or <= +25%).
                const dist_ok = s1.dist <= @max(nonzero_dist[k] * 1.25, scratch.band_thr_real[idx]);
                if (dist_ok and (s1.dist - nonzero_dist[k]) * inv_thr_eff < lam * saved) {
                    nonzero_sfs[k] = t_sf;
                    nonzero_dist[k] = s1.dist;
                    ch.scalefactors[idx] = @intCast(t_sf);
                    break;
                }
            }
        }
    }

    ch.global_gain = if (nonzero_count > 0) @intCast(nonzero_sfs[0]) else 104;
    var had_nonzero: [max_grouped_sfb]bool = @splat(false);
    for (nonzero_indices[0..nonzero_count]) |idx| {
        had_nonzero[idx] = true;
    }

    const sect_res = sections.optimizeChannelSections(ch, input.swb_offsets, false);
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

fn nmrCommitAll(
    channels: []*frame.ChannelStream,
    inputs: []const ChannelQuantInput,
    scratches: []const ChannelQuantScratch,
    include_ics_info: []const bool,
    slots: []const NmrSlot,
    step: i32,
    fixed_overhead_bits: u32,
    lam: f32,
) u32 {
    var total: u32 = fixed_overhead_bits;
    for (channels, inputs, scratches, include_ics_info, slots) |ch, inp, *sc, inc, *slot| {
        if (slot.n_act == 0 and !slot.has_is) {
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
    const actual_overhead = total_bits -| trellis_bits;
    const new_target = upper -| (actual_overhead + 16);
    const res = nmrSolveSlotsBits(active_slots, scratches, wide_step, new_target, lam_in, hi_base * 1000.0, 10);
    return nmrCommitAll(channels, inputs, scratches, include_ics_info, active_slots, wide_step, fixed_overhead_bits, res.lam);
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
) u32 {
    std.debug.assert(channels.len <= 8);
    const has_rate_band = (low_bits != null and high_bits != null);
    const direct_fine = !has_rate_band;
    const low_rate_law = has_rate_band and inputs[0].per_ch_bps < 50000;
    const init_step: u8 = if (direct_fine) 1 else if (low_rate_law) 8 else 6;
    // With width-normalized waterfilling (`cand_nd = N_b * dist / thr_scaled`), every band
    // converges to uniform `dist / thr_scaled`. Use `-0.55` (`~0.68 * thr_scaled`) for normal
    // modes and `-0.75` (`~0.59 * thr_scaled`) at archival TVBR (`> 110 kbps/ch`) to match
    // the expected high-quality bitrate envelope.
    const target_nd: f32 = if (!has_rate_band and inputs[0].per_ch_bps > 110000) -0.75 else -0.55;

    var slots: [8]NmrSlot = @splat(.{});
    var any_active = false;
    var any_coded_band = false;
    var overhead_est: u32 = fixed_overhead_bits;

    for (channels, inputs, scratches, include_ics_info, 0..) |ch, inp, *sc, inc, c| {
        if (nmrSetupChannel(ch, inp, sc, &slots[c], threshold_scale, has_rate_band, direct_fine, init_step)) {
            any_active = true;
        }
        if (slots[c].n_act > 0) {
            any_coded_band = true;
        }
        const is_short = ch.isShort();
        overhead_est += 8 + 2 + frame.countTnsBits(&ch.tns, is_short);
        if (inc) overhead_est += frame.countIcsInfoBits(is_short);
        overhead_est += (@as(u32, @intCast(slots[c].n_act)) * 13) / 10 + 14;
    }

    if (!any_active) {
        var total = fixed_overhead_bits;
        for (channels, inputs, include_ics_info) |ch, inp, inc| {
            ch.max_sfb = 0;
            total += frame.countChannelStreamBits(ch, inp.swb_offsets, inc);
        }
        return total;
    }

    if (!any_coded_band) {
        const total = nmrCommitAll(channels, inputs, scratches, include_ics_info, slots[0..channels.len], 1, fixed_overhead_bits, 1.0);
        if (total > max_bits) {
            return quantizer.enforceMaxBitsFallback(channels, inputs, include_ics_info, fixed_overhead_bits, max_bits);
        }
        return total;
    }

    const active_slots = slots[0..channels.len];
    const lam_center = estimateLambdaCenter(active_slots, scratches);

    // TVBR single-pass direct fine trellis (`step = 1`, `[sf_est - 3, sf_est + 4]`).
    // Under width-normalized waterfilling (`cand_nd = N_b * dist / thr_scaled`), the exact
    // optimality condition `d(cand_nd)/dR = -lam` gives a dimensionless theoretical
    // `lam_theory = 2 * ln(2) * 2^target_nd`; a tight bracket prevents runaway flattening.
    if (direct_fine) {
        const lam_theory: f32 = 1.38629436 * @exp2(target_nd);
        const res = nmrSolveSlotsNd(active_slots, scratches, 1, target_nd, lam_theory * 0.25, lam_theory * 4.0, 4);
        var lam = res.lam;
        var trellis_bits = res.trellis_bits;
        var total_bits = nmrCommitAll(channels, inputs, scratches, include_ics_info, active_slots, 1, fixed_overhead_bits, lam);

        const lam_pre_cap = lam;
        if (total_bits > max_bits) {
            const actual_overhead = total_bits -| trellis_bits;
            const new_target = max_bits -| (actual_overhead + 12);
            const cap_res = nmrSolveSlotsBits(active_slots, scratches, 1, new_target, lam, lam * 128.0, 7);
            lam = cap_res.lam;
            trellis_bits = cap_res.trellis_bits;
            total_bits = nmrCommitAll(channels, inputs, scratches, include_ics_info, active_slots, 1, fixed_overhead_bits, lam);
        }
        if (total_bits > max_bits) {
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
            return quantizer.enforceMaxBitsFallback(channels, inputs, include_ics_info, fixed_overhead_bits, max_bits);
        }
        return total_bits;
    }

    // CBR / ABR / CVBR: Pass 1 coarse (`step = 6`, full coarse reach to `max_nz_sf`) -> Pass 2 fine (`step = 1`).
    const cstep: u8 = init_step;
    const lo_base: f32 = @max(lam_center * 1e-3, 1e-12);
    const hi_base: f32 = @min(lam_center * 1e3, 1e12);
    const upper: u32 = @min(high_bits.?, max_bits);
    const lower: u32 = @min(low_bits.?, upper);

    var solve_mode: enum { natural, target_bits } = .natural;
    var target_trellis_bits: u32 = 0;

    // Bracket the natural `nd` probe around `lam_theory` when using pure perceptual
    // width-normalized waterfilling (`per_ch_bps >= 64k`), preventing runaway flattening.
    // On low-bitrate frames, check `lam_center` first so obviously starved frames jump
    // straight to bit-target bisection without spending 7 natural-NMR iterations.
    const lam_theory: f32 = 1.38629436 * @exp2(target_nd);
    const nd_lo: f32 = if (inputs[0].per_ch_bps >= 64000) lam_theory * 0.125 else lo_base;
    const nd_hi: f32 = if (inputs[0].per_ch_bps >= 64000) lam_theory * 8.0 else hi_base;

    var lam: f32 = lam_center;
    var trellis_bits: u32 = 0;
    var skipped_nd = false;
    if (low_rate_law) {
        const probe_bits = nmrEvalSlots(active_slots, scratches, cstep, lam_center);
        const probe_st = nmrNdStat(active_slots, scratches) orelse target_nd;
        if (probe_st >= target_nd and overhead_est + probe_bits > upper) {
            lam = lam_center;
            trellis_bits = probe_bits;
            skipped_nd = true;
        }
    }
    if (!skipped_nd) {
        const coarse_res = nmrSolveSlotsNd(active_slots, scratches, cstep, target_nd, nd_lo, nd_hi, 7);
        lam = coarse_res.lam;
        trellis_bits = coarse_res.trellis_bits;
    }
    const coarse_total_est = overhead_est + trellis_bits;

    if (coarse_total_est > upper + 256) {
        solve_mode = .target_bits;
        target_trellis_bits = upper -| (overhead_est + 12);
        const res = nmrSolveSlotsBits(active_slots, scratches, cstep, target_trellis_bits, lam, hi_base * 100.0, 8);
        lam = res.lam;
        trellis_bits = res.trellis_bits;
    } else if (coarse_total_est + 192 < lower) {
        solve_mode = .target_bits;
        const aim_total = @min(upper -| 16, lower + @min((upper - lower) / 2, 40));
        target_trellis_bits = aim_total -| overhead_est;
        const res = nmrSolveSlotsBits(active_slots, scratches, cstep, target_trellis_bits, lo_base * 0.01, lam, 8);
        lam = res.lam;
        trellis_bits = res.trellis_bits;
    }

    // PASS 2: Fine grid refinement (`step = 1`, `[coarse_sf - 3, coarse_sf + 2]`).
    for (active_slots, inputs, scratches) |*slot, inp, *sc| {
        for (0..slot.n_act) |k| {
            const b = slot.act[k];
            const bi = slot.bidx[b];
            const c_idx = slot.chosen[b];
            const coarse_sf: u8 = @intCast(@min(@as(u32, slot.blo[b]) + @as(u32, c_idx) * cstep, 255));
            const coarse_nd = sc.cand_nd[b][c_idx];
            const coarse_nb = sc.cand_nb[b][c_idx];

            const min_sf = sc.band_min_sf[bi];
            const max_nz_sf: u8 = @intCast(@min(sc.band_zero_sf[bi] - 1, 255));
            const down_reach: u8 = if (cstep > 6) 4 else 3;
            const flo: u8 = @max(min_sf, coarse_sf -| down_reach);
            const up_reach: u32 = if (c_idx + 1 >= slot.bnc[b])
                @as(u32, cstep - 1)
            else if (cstep > 6)
                3
            else
                2;
            const fhi: u8 = @min(max_nz_sf, @as(u8, @intCast(@min(@as(u32, coarse_sf) + up_reach, 255))));

            const sfb = slot.bsfb[b];
            const n_cand = buildNmrBandCurve(
                sc,
                b,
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

    if (solve_mode == .natural) {
        const res = nmrSolveSlotsNd(active_slots, scratches, 1, target_nd, lam / 16.0, lam * 16.0, 5);
        lam = res.lam;
        trellis_bits = res.trellis_bits;
    } else {
        const res = nmrSolveSlotsBits(active_slots, scratches, 1, target_trellis_bits, lam / 16.0, lam * 16.0, 5);
        lam = res.lam;
        trellis_bits = res.trellis_bits;
    }

    var total_bits = nmrCommitAll(channels, inputs, scratches, include_ics_info, active_slots, 1, fixed_overhead_bits, lam);

    if (total_bits < lower) {
        const actual_overhead = total_bits -| trellis_bits;
        const aim_total = @min(upper, lower + @min((upper - lower) / 2, 32));
        const nudge_target = aim_total -| actual_overhead;
        const res = nmrSolveSlotsBits(active_slots, scratches, 1, nudge_target, lam / 16.0, lam, 5);
        lam = res.lam;
        trellis_bits = res.trellis_bits;
        total_bits = nmrCommitAll(channels, inputs, scratches, include_ics_info, active_slots, 1, fixed_overhead_bits, lam);
    }

    const lam_pre_retry = lam;
    var retry: usize = 0;
    while (total_bits > upper and retry < 2) : (retry += 1) {
        const actual_overhead = total_bits -| trellis_bits;
        const new_target = upper -| (actual_overhead + 12);
        const res = nmrSolveSlotsBits(active_slots, scratches, 1, new_target, lam, lam * 64.0, 7);
        lam = res.lam;
        trellis_bits = res.trellis_bits;
        total_bits = nmrCommitAll(channels, inputs, scratches, include_ics_info, active_slots, 1, fixed_overhead_bits, lam);
    }

    if (total_bits > upper) {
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
        return quantizer.enforceMaxBitsFallback(channels, inputs, include_ics_info, fixed_overhead_bits, upper);
    }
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

    const total = quantizeChannelsJointNmr(&chs, &inps, &scs, &incs, 40, 1.0, 1800, 2100, 12000);
    try std.testing.expect(total <= 2100);
    const bits0 = frame.countChannelStreamBits(&ch0, long_tbl.offsets, false);
    const bits1 = frame.countChannelStreamBits(&ch1, long_tbl.offsets, false);
    try std.testing.expectEqual(total, 40 + bits0 + bits1);
    try std.testing.expect(bits0 > bits1 * 2);
}
