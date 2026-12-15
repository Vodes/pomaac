//! ISO/IEC 14496-3 AAC-LC Mid/Side (M/S) and Intensity Stereo (IS) joint stereo coding.
//! Operates strictly in place with zero heap allocations on both long blocks and
//! grouped short blocks.

const std = @import("std");
const frame = @import("../bitstream/frame.zig");
const tns = @import("../tns/tns.zig");
const simd = @import("../simd/ops.zig");

/// Maximum per-channel bitrate (bps) at which Intensity Stereo is permitted.
/// Higher bitrates (>= 56 kbps/ch) stay pure M/S or L/R for spatial transparency.
pub const is_max_bitrate_per_ch_bps: u32 = 48_000;

/// Minimum band start frequency (Hz) for Intensity Stereo eligibility.
pub const is_min_freq_hz: u32 = 6_000;

/// Minimum normalized inter-channel correlation `|dot(L, R)| / sqrt(E_L * E_R)` for IS.
pub const is_min_correlation: f32 = 0.75;

/// Legal ISO/IEC 14496-3 differential scalefactor / IS position delta bound `[-60, +60]`.
pub const is_max_delta: i32 = 60;

/// Maximum relative L/R band energy imbalance `|E_L - E_R| / max(E_L, E_R)` allowed for M/S.
pub const ms_energy_agreement: f32 = 0.9;

const min_energy: f64 = 1e-12;
const min_threshold: f32 = 1e-12;

const ActiveBandTns = struct {
    coef_res: u4,
    start_band: usize,
    end_band: usize,
    order: u5,
    direction: bool,
    coefs: [20]i8,

    fn eql(a: ActiveBandTns, b: ActiveBandTns) bool {
        if (a.coef_res != b.coef_res or
            a.start_band != b.start_band or
            a.end_band != b.end_band or
            a.order != b.order or
            a.direction != b.direction)
        {
            return false;
        }
        return std.mem.eql(i8, a.coefs[0..a.order], b.coefs[0..b.order]);
    }
};

fn activeTnsForWindowBand(
    tns_data: *const frame.TnsData,
    w: usize,
    band: usize,
    num_swb: usize,
    mmm: usize,
) ?ActiveBandTns {
    if (!tns_data.present) return null;
    const n_filt = tns_data.num_filters[w];
    if (n_filt == 0) return null;

    var bottom: usize = num_swb;
    for (0..n_filt) |f| {
        const flt = &tns_data.filters[w][f];
        const top = bottom;
        bottom = top -| @as(usize, flt.length);
        if (flt.order == 0) continue;
        const start_band = @min(bottom, mmm);
        const end_band = @min(top, mmm);
        if (band >= start_band and band < end_band) {
            return .{
                .coef_res = tns_data.coef_res[w],
                .start_band = start_band,
                .end_band = end_band,
                .order = flt.order,
                .direction = flt.direction,
                .coefs = flt.coefs,
            };
        }
    }
    return null;
}

/// Returns true iff left and right channels have identical active TNS filter parameters
/// (or both have no active TNS filter) covering `band` across every window in
/// `[win_base .. win_base + g_len)`. Intensity Stereo must only be enabled when this
/// holds so decoder `IS -> TNS IIR` applies matching inverse filters to both channels.
pub fn tnsCompatibleForBand(
    left_tns: *const frame.TnsData,
    right_tns: *const frame.TnsData,
    is_short: bool,
    win_base: usize,
    g_len: usize,
    band: usize,
    num_swb: usize,
    max_sfb: u8,
    sample_rate: u32,
) bool {
    if (!left_tns.present and !right_tns.present) return true;
    const mmm = @min(tns.tnsMaxBands(sample_rate, is_short), @as(usize, max_sfb));
    if (band >= mmm) return true;

    const w_start: usize = if (is_short) win_base else 0;
    const w_count: usize = if (is_short) g_len else 1;
    for (w_start..w_start + w_count) |w| {
        const lt = activeTnsForWindowBand(left_tns, w, band, num_swb, mmm);
        const rt = activeTnsForWindowBand(right_tns, w, band, num_swb, mmm);
        if (lt == null and rt == null) continue;
        if (lt == null or rt == null) return false;
        if (!lt.?.eql(rt.?)) return false;
    }
    return true;
}

/// Applies AAC-LC joint stereo (Intensity Stereo on eligible high-frequency bands at low
/// bitrates, followed by perceptual Mid/Side stereo) in place on a common-window CPE.
///
/// - Modifies `left_spec`, `right_spec`, `left_thr`, and `right_thr` in place for bands
///   converted to IS or M/S.
/// - Marks IS bands on `right_ch` with codebook `15` (in-phase) or `14` (out-of-phase)
///   and differential-legal `intensity_positions`, while keeping `ms_used = 0` on IS bands.
/// - Returns compacted `frame.MidSideInfo` (`mask_present` in `{0, 1, 2}`).
pub fn applyJointStereo(
    left_spec: *[1024]f32,
    right_spec: *[1024]f32,
    left_thr: *[frame.max_grouped_sfb]f32,
    right_thr: *[frame.max_grouped_sfb]f32,
    left_ch: *frame.ChannelStream,
    right_ch: *frame.ChannelStream,
    swb_offsets: []const u16,
    max_sfb: u8,
    sample_rate: u32,
    effective_per_ch_bps: u32,
    threshold_scale: f32,
) frame.MidSideInfo {
    const is_short = left_ch.isShort();
    std.debug.assert(is_short == right_ch.isShort());
    if (is_short) {
        std.debug.assert(left_ch.scale_factor_grouping == right_ch.scale_factor_grouping);
    }

    const bands: usize = max_sfb;
    if (bands == 0) return .{};
    std.debug.assert(swb_offsets.len > bands);

    const wg = left_ch.windowGroups();
    const total_bands = wg.count * bands;
    std.debug.assert(total_bands <= frame.max_grouped_sfb);

    var ms_flags: [frame.max_grouped_sfb]u1 = @splat(0);
    var thr_m_buf: [frame.max_grouped_sfb]f32 = @splat(min_threshold);
    var thr_s_buf: [frame.max_grouped_sfb]f32 = @splat(min_threshold);
    var is_used: [frame.max_grouped_sfb]bool = @splat(false);

    const is_allowed_rate = effective_per_ch_bps <= is_max_bitrate_per_ch_bps;
    const nyquist_bins: u64 = if (is_short) 256 else 2048;
    const is_freq_limit: u64 = @as(u64, is_min_freq_hz) * nyquist_bins;
    const bmld_freq_limit: u64 = 2000 * nyquist_bins;

    var any_is = false;
    var any_ms_preferred = false;
    var total_cost_lr: f32 = 0.0;
    var total_cost_ms_all: f32 = 0.0;
    var total_cost_mixed: f32 = 0.0;
    var prev_is: i32 = 0;
    const thr_scale = @max(threshold_scale, 1e-6);

    // Pass 1: Evaluate per-(group, band) energies, select & apply IS on eligible HF bands,
    // and compute L/R vs M/S perceptual bit demand on remaining bands.
    var win_base: usize = 0;
    for (wg.slice(), 0..) |g_len_u8, g| {
        const g_len: usize = g_len_u8;
        for (0..bands) |b| {
            const idx = g * bands + b;
            const start: usize = swb_offsets[b];
            const end: usize = swb_offsets[b + 1];

            // Clear any stale IS marker on left (IS is only legal on the right CPE channel)
            // and reset right IS marker before making this frame's decision.
            if (left_ch.codebooks[idx] == 14 or left_ch.codebooks[idx] == 15) {
                left_ch.codebooks[idx] = 0;
            }
            if (right_ch.codebooks[idx] == 14 or right_ch.codebooks[idx] == 15) {
                right_ch.codebooks[idx] = 0;
                right_ch.intensity_positions[idx] = 0;
            }

            const stats = computeBandStats(left_spec, right_spec, win_base, g_len, start, end);
            const thr_l = @max(left_thr[idx], min_threshold);
            const thr_r = @max(right_thr[idx], min_threshold);
            const thr_l_eff = @max(thr_l * thr_scale, min_threshold);
            const thr_r_eff = @max(thr_r * thr_scale, min_threshold);
            const is_audible = (stats.e_l > @as(f64, thr_l_eff) * 0.92) or (stats.e_r > @as(f64, thr_r_eff) * 0.92);

            // 1. Intensity Stereo on correlated high-frequency bands at low bitrates,
            //    only when L and R TNS filters match (or are inactive) on this band.
            const band_above_is_freq = (@as(u64, start) * @as(u64, sample_rate)) >= is_freq_limit;
            if (is_allowed_rate and band_above_is_freq and is_audible and
                stats.e_l > min_energy and stats.e_r > min_energy and
                tnsCompatibleForBand(
                    &left_ch.tns,
                    &right_ch.tns,
                    is_short,
                    win_base,
                    g_len,
                    b,
                    swb_offsets.len - 1,
                    max_sfb,
                    sample_rate,
                ))
            {
                const denom = @sqrt(stats.e_l * stats.e_r);
                const corr: f32 = if (denom > 0.0) @floatCast(@abs(stats.dot) / denom) else 0.0;
                if (corr >= is_min_correlation) {
                    const in_phase = stats.dot >= 0.0;
                    const invert: f64 = if (in_phase) 1.0 else -1.0;

                    // ISO/IEC 14496-3 §4.6.8.2:
                    //   R_hat = invert * L_hat * 0.5^(0.25 * is_pos)
                    //   => is_pos = round(2 * log2(E_L / E_R))
                    const raw_pos_f64 = 2.0 * @log2(stats.e_l / stats.e_r);
                    const bounded_f64 = if (std.math.isFinite(raw_pos_f64))
                        std.math.clamp(raw_pos_f64, -120.0, 120.0)
                    else
                        0.0;
                    var is_pos: i32 = @intFromFloat(@round(bounded_f64));
                    is_pos = std.math.clamp(is_pos, prev_is - is_max_delta, prev_is + is_max_delta);
                    prev_is = is_pos;

                    // Fold correlated energy cleanly into left channel and zero right channel:
                    //   L_is = (L + invert * R) * sqrt(E_L / E_sum), with E_sum = E_L + E_R + 2*|dot|.
                    const e_sum = stats.e_l + stats.e_r + 2.0 * @abs(stats.dot);
                    const fold_scale: f64 = @sqrt(stats.e_l / @max(e_sum, min_energy));
                    foldIntensityBand(
                        left_spec,
                        right_spec,
                        win_base,
                        g_len,
                        start,
                        end,
                        invert,
                        fold_scale,
                    );

                    // Protect both channels from quantization noise amplification when scale > 1.
                    const is_scale_sq: f32 = @exp2(-0.5 * @as(f32, @floatFromInt(is_pos)));
                    left_thr[idx] = @max(@min(thr_l, thr_r / @max(is_scale_sq, min_threshold)), min_threshold);
                    right_thr[idx] = 1.0;

                    right_ch.codebooks[idx] = if (in_phase) 15 else 14;
                    right_ch.intensity_positions[idx] = @intCast(is_pos);
                    ms_flags[idx] = 0;
                    is_used[idx] = true;
                    any_is = true;
                    continue;
                }
            }

            // 2. Perceptual M/S bit-demand comparison with smooth correlation-weighted
            //    threshold scaling. Decoder reconstructs L = M + S, R = M - S, so
            //    var(e_L) = var(e_M) + var(e_S). Below 2 kHz enforce strict BMLD protection
            //    on panned bands (`min(thr_L, thr_R)`), while allowing gentle geometric
            //    averaging on well-balanced bands; above 2 kHz allow averaging capped at
            //    `1.6 * min(thr_L, thr_R)`.
            //    Scale the shared M/S noise threshold smoothly by `1 / (1 + min_ms / (max_ms + 1))`
            //    so correlated/mono-like bands retain nearly the full budget (0 dB penalty)
            //    while uncorrelated bands (`e_m == e_s`) conserve exact L/R noise power (-3 dB).
            const max_e = @max(stats.e_l, stats.e_r);
            const close_balance = (max_e <= min_energy) or (@abs(stats.e_l - stats.e_r) < max_e * 0.5);
            const min_thr = @min(thr_l, thr_r);
            const band_above_bmld = (@as(u64, start) * @as(u64, sample_rate)) >= bmld_freq_limit;
            const t_budget: f32 = @max(
                if (band_above_bmld)
                    @min(1.6 * min_thr, 0.5 * (thr_l + thr_r))
                else if (close_balance)
                    @min(1.25 * min_thr, @sqrt(thr_l * thr_r))
                else
                    min_thr,
                min_threshold,
            );
            const min_ms = @min(stats.e_m, stats.e_s);
            const max_ms = @max(stats.e_m, stats.e_s);
            const t_budget_f64: f64 = t_budget;
            // Smoothly scale from 0.7071 (-1.5 dB) for correlated/mono-like bands
            // to 0.5000 (-3.0 dB) for uncorrelated bands (`e_m == e_s`), preserving
            // exact L/R noise power invariance while avoiding unnecessary bit inflation.
            const ms_thr: f32 = @max(
                @as(f32, @floatCast(t_budget_f64 * (0.70710678 / (1.0 + 0.41421356 * (min_ms / (max_ms + 1.0)))))),
                min_threshold,
            );
            const thr_m = ms_thr;
            const thr_s = ms_thr;
            thr_m_buf[idx] = thr_m;
            thr_s_buf[idx] = thr_s;

            const thr_m_eff = @max(thr_m * thr_scale, min_threshold);
            const thr_s_eff = @max(thr_s * thr_scale, min_threshold);
            const n_lines: f32 = @floatFromInt((end - start) * g_len);
            const cost_lr = bandPeBits(stats.e_l, thr_l_eff, n_lines) + bandPeBits(stats.e_r, thr_r_eff, n_lines);
            const cost_ms = bandPeBits(stats.e_m, thr_m_eff, n_lines) + bandPeBits(stats.e_s, thr_s_eff, n_lines);

            const balanced = (max_e <= min_energy) or (@abs(stats.e_l - stats.e_r) < max_e * @as(f64, ms_energy_agreement));
            const prefer_ms = balanced and (cost_ms + 1e-3 < cost_lr);
            if (prefer_ms) {
                ms_flags[idx] = 1;
                any_ms_preferred = true;
            }

            total_cost_lr += cost_lr;
            total_cost_ms_all += cost_ms;
            total_cost_mixed += if (prefer_ms) cost_ms else cost_lr;
        }
        win_base += g_len;
    }

    // Frame-level mode arbitration across mask_present = 0 (all L/R), 1 (per-band mask),
    // and 2 (all M/S, saving `total_bands` mask bits when no IS band is active).
    // Hard-panned bands naturally carry a large `cost_ms` penalty (from `min_thr`), so
    // `total_cost_ms_all` beats `mixed_with_overhead` only when forcing all-M/S genuinely
    // saves more mask bits than any per-band penalty.
    const mask_overhead: f32 = @floatFromInt(total_bands);
    const mixed_with_overhead = total_cost_mixed + mask_overhead;

    if (!any_ms_preferred) {
        @memset(ms_flags[0..total_bands], 0);
    } else if (!any_is and total_cost_ms_all <= mixed_with_overhead and total_cost_ms_all + 1e-3 < total_cost_lr) {
        @memset(ms_flags[0..total_bands], 1);
    } else if (mixed_with_overhead >= total_cost_lr) {
        @memset(ms_flags[0..total_bands], 0);
    }

    // Pass 2: Apply M/S transform and updated thresholds to all selected bands.
    win_base = 0;
    for (wg.slice(), 0..) |g_len_u8, g| {
        const g_len: usize = g_len_u8;
        for (0..bands) |b| {
            const idx = g * bands + b;
            if (ms_flags[idx] == 0) continue;
            std.debug.assert(!is_used[idx]);

            const start: usize = swb_offsets[b];
            const end: usize = swb_offsets[b + 1];
            applyMidSideBand(left_spec, right_spec, win_base, g_len, start, end);

            left_thr[idx] = thr_m_buf[idx];
            right_thr[idx] = thr_s_buf[idx];
        }
        win_base += g_len;
    }

    return frame.MidSideInfo.fromFlags(ms_flags[0..total_bands]);
}

/// Compacts a `MidSideInfo` mask in place after trailing zero SFBs are trimmed from
/// `old_max_sfb` down to `new_max_sfb` across `num_groups` window groups.
pub fn compactMidSideInfo(
    ms: *frame.MidSideInfo,
    old_max_sfb: u8,
    new_max_sfb: u8,
    num_groups: usize,
) void {
    const new_max: usize = new_max_sfb;
    const old_max: usize = old_max_sfb;
    if (new_max == 0 or num_groups == 0) {
        ms.* = .{};
        return;
    }
    if (ms.mask_present != 1 or new_max == old_max) return;
    std.debug.assert(new_max < old_max);
    std.debug.assert(num_groups * old_max <= frame.max_grouped_sfb);

    var flags: [frame.max_grouped_sfb]u1 = @splat(0);
    for (0..num_groups) |g| {
        for (0..new_max) |b| {
            flags[g * new_max + b] = ms.used[g * old_max + b];
        }
    }
    ms.* = frame.MidSideInfo.fromFlags(flags[0 .. num_groups * new_max]);
}

const BandStats = struct {
    e_l: f64,
    e_r: f64,
    e_m: f64,
    e_s: f64,
    dot: f64,
};

fn computeBandStats(
    left_spec: *const [1024]f32,
    right_spec: *const [1024]f32,
    win_base: usize,
    g_len: usize,
    start: usize,
    end: usize,
) BandStats {
    var e_l_v: simd.F64x4 = @splat(0.0);
    var e_r_v: simd.F64x4 = @splat(0.0);
    var e_m_v: simd.F64x4 = @splat(0.0);
    var e_s_v: simd.F64x4 = @splat(0.0);
    var dot_v: simd.F64x4 = @splat(0.0);
    const half_v: simd.F64x4 = @splat(0.5);

    var e_l: f64 = 0.0;
    var e_r: f64 = 0.0;
    var e_m: f64 = 0.0;
    var e_s: f64 = 0.0;
    var dot: f64 = 0.0;

    for (0..g_len) |w| {
        const base = (win_base + w) * 128;
        var k: usize = start;
        while (k + 4 <= end) : (k += 4) {
            const lf: simd.F32x4 = left_spec[base + k ..][0..4].*;
            const rf: simd.F32x4 = right_spec[base + k ..][0..4].*;
            const l: simd.F64x4 = @floatCast(lf);
            const r: simd.F64x4 = @floatCast(rf);
            const m = half_v * (l + r);
            const s = half_v * (l - r);
            e_l_v = @mulAdd(simd.F64x4, l, l, e_l_v);
            e_r_v = @mulAdd(simd.F64x4, r, r, e_r_v);
            e_m_v = @mulAdd(simd.F64x4, m, m, e_m_v);
            e_s_v = @mulAdd(simd.F64x4, s, s, e_s_v);
            dot_v = @mulAdd(simd.F64x4, l, r, dot_v);
        }
        while (k < end) : (k += 1) {
            const l: f64 = left_spec[base + k];
            const r: f64 = right_spec[base + k];
            const m = 0.5 * (l + r);
            const s = 0.5 * (l - r);
            e_l += l * l;
            e_r += r * r;
            e_m += m * m;
            e_s += s * s;
            dot += l * r;
        }
    }

    return .{
        .e_l = e_l + @reduce(.Add, e_l_v),
        .e_r = e_r + @reduce(.Add, e_r_v),
        .e_m = e_m + @reduce(.Add, e_m_v),
        .e_s = e_s + @reduce(.Add, e_s_v),
        .dot = dot + @reduce(.Add, dot_v),
    };
}

fn applyMidSideBand(
    left_spec: *[1024]f32,
    right_spec: *[1024]f32,
    win_base: usize,
    g_len: usize,
    start: usize,
    end: usize,
) void {
    const half8: simd.F32x8 = @splat(0.5);
    const half4: simd.F32x4 = @splat(0.5);
    for (0..g_len) |w| {
        const base = (win_base + w) * 128;
        var k: usize = start;
        while (k + 8 <= end) : (k += 8) {
            const l: simd.F32x8 = left_spec[base + k ..][0..8].*;
            const r: simd.F32x8 = right_spec[base + k ..][0..8].*;
            left_spec[base + k ..][0..8].* = half8 * (l + r);
            right_spec[base + k ..][0..8].* = half8 * (l - r);
        }
        while (k + 4 <= end) : (k += 4) {
            const l: simd.F32x4 = left_spec[base + k ..][0..4].*;
            const r: simd.F32x4 = right_spec[base + k ..][0..4].*;
            left_spec[base + k ..][0..4].* = half4 * (l + r);
            right_spec[base + k ..][0..4].* = half4 * (l - r);
        }
        while (k < end) : (k += 1) {
            const l = left_spec[base + k];
            const r = right_spec[base + k];
            left_spec[base + k] = 0.5 * (l + r);
            right_spec[base + k] = 0.5 * (l - r);
        }
    }
}

fn foldIntensityBand(
    left_spec: *[1024]f32,
    right_spec: *[1024]f32,
    win_base: usize,
    g_len: usize,
    start: usize,
    end: usize,
    invert: f64,
    fold_scale: f64,
) void {
    const inv_v: simd.F64x4 = @splat(invert);
    const scale_v: simd.F64x4 = @splat(fold_scale);
    for (0..g_len) |w| {
        const base = (win_base + w) * 128;
        var k: usize = start;
        while (k + 4 <= end) : (k += 4) {
            const lf: simd.F32x4 = left_spec[base + k ..][0..4].*;
            const rf: simd.F32x4 = right_spec[base + k ..][0..4].*;
            const l: simd.F64x4 = @floatCast(lf);
            const r: simd.F64x4 = @floatCast(rf);
            const out_d = @mulAdd(simd.F64x4, inv_v, r, l) * scale_v;
            const out_f: simd.F32x4 = @floatCast(out_d);
            left_spec[base + k ..][0..4].* = out_f;
            right_spec[base + k ..][0..4].* = @splat(0.0);
        }
        while (k < end) : (k += 1) {
            const l: f64 = left_spec[base + k];
            const r: f64 = right_spec[base + k];
            left_spec[base + k] = @floatCast((l + invert * r) * fold_scale);
            right_spec[base + k] = 0.0;
        }
    }
}

/// Perceptual entropy bit-demand proxy for a single band (`0.5 * N * log2(max(E / thr, 1))`),
/// matching Gaussian rate-distortion scaling of ~6.02 dB per bit per spectral line.
fn bandPeBits(energy: f64, threshold: f32, num_lines: f32) f32 {
    const thr_f64: f64 = @max(@as(f64, threshold), min_energy);
    if (!(energy > thr_f64) or !(energy > min_energy)) return 0.0;
    const ratio = energy / thr_f64;
    if (!(ratio > 1.0)) return 0.0;
    return 0.5 * num_lines * @as(f32, @floatCast(@log2(ratio)));
}

test "M/S stereo long block: exact ISO round-trip and bit-demand reduction on correlated stereo" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48_000);
    const max_sfb: u8 = 40;

    var left_orig: [1024]f32 = @splat(0.0);
    var right_orig: [1024]f32 = @splat(0.0);
    for (0..long_tbl.offsets[max_sfb]) |k| {
        const kf: f32 = @floatFromInt(k);
        const env = 1.0 / (1.0 + kf * 0.01);
        const common = 12000.0 * @sin(kf * 0.17 + 0.3) * env;
        const diff = 400.0 * @cos(kf * 0.29) * env;
        left_orig[k] = common + diff;
        right_orig[k] = common - diff;
    }

    var left_spec = left_orig;
    var right_spec = right_orig;
    var left_thr: [frame.max_grouped_sfb]f32 = @splat(1.0);
    var right_thr: [frame.max_grouped_sfb]f32 = @splat(1.0);

    var pe_before: f32 = 0.0;
    for (0..max_sfb) |b| {
        const start = long_tbl.offsets[b];
        const end = long_tbl.offsets[b + 1];
        const stats = computeBandStats(&left_orig, &right_orig, 0, 1, start, end);
        left_thr[b] = @max(@as(f32, @floatCast(stats.e_l * 0.002)), 1.0);
        right_thr[b] = @max(@as(f32, @floatCast(stats.e_r * 0.002)), 1.0);
        const n_lines: f32 = @floatFromInt(end - start);
        pe_before += bandPeBits(stats.e_l, left_thr[b], n_lines) + bandPeBits(stats.e_r, right_thr[b], n_lines);
    }

    var left_ch: frame.ChannelStream = .{};
    var right_ch: frame.ChannelStream = .{};
    left_ch.window_sequence = .only_long;
    right_ch.window_sequence = .only_long;

    const ms = applyJointStereo(
        &left_spec,
        &right_spec,
        &left_thr,
        &right_thr,
        &left_ch,
        &right_ch,
        long_tbl.offsets,
        max_sfb,
        48_000,
        64_000,
        1.0,
    );

    // Every band is correlated and balanced -> compacted to mask_present = 2 (all M/S).
    try std.testing.expectEqual(@as(u2, 2), ms.mask_present);

    // Verify PE reduction and exact ISO inverse reconstruction (L = M + S, R = M - S).
    var pe_after: f32 = 0.0;
    for (0..max_sfb) |b| {
        const start = long_tbl.offsets[b];
        const end = long_tbl.offsets[b + 1];
        const stats = computeBandStats(&left_spec, &right_spec, 0, 1, start, end);
        const n_lines: f32 = @floatFromInt(end - start);
        pe_after += bandPeBits(stats.e_l, left_thr[b], n_lines) + bandPeBits(stats.e_r, right_thr[b], n_lines);

        for (start..end) |k| {
            const recon_l = left_spec[k] + right_spec[k];
            const recon_r = left_spec[k] - right_spec[k];
            try std.testing.expectApproxEqAbs(left_orig[k], recon_l, 1e-2);
            try std.testing.expectApproxEqAbs(right_orig[k], recon_r, 1e-2);
        }
    }
    try std.testing.expect(pe_after < pe_before * 0.75);
}

test "M/S stereo mixed long block selects per-band mask and protects hard-panned bands" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48_000);
    const max_sfb: u8 = 30;

    var left_orig: [1024]f32 = @splat(0.0);
    var right_orig: [1024]f32 = @splat(0.0);
    for (0..max_sfb) |b| {
        const start = long_tbl.offsets[b];
        const end = long_tbl.offsets[b + 1];
        for (start..end) |k| {
            const kf: f32 = @floatFromInt(k);
            const sig = 8000.0 * @sin(kf * 0.21 + 0.5);
            if (b < 20) {
                // Strongly correlated low/mid bands.
                left_orig[k] = sig;
                right_orig[k] = sig * 0.98;
            } else {
                // Hard-panned high bands (L only, R = 0).
                left_orig[k] = sig;
                right_orig[k] = 0.0;
            }
        }
    }

    var left_spec = left_orig;
    var right_spec = right_orig;
    var left_thr: [frame.max_grouped_sfb]f32 = @splat(1.0);
    var right_thr: [frame.max_grouped_sfb]f32 = @splat(1.0);
    for (0..max_sfb) |b| {
        const stats = computeBandStats(&left_orig, &right_orig, 0, 1, long_tbl.offsets[b], long_tbl.offsets[b + 1]);
        left_thr[b] = @max(@as(f32, @floatCast(stats.e_l * 0.003)), 1.0);
        right_thr[b] = @max(@as(f32, @floatCast(stats.e_r * 0.003)), 1.0);
    }

    var left_ch: frame.ChannelStream = .{};
    var right_ch: frame.ChannelStream = .{};
    const ms = applyJointStereo(
        &left_spec,
        &right_spec,
        &left_thr,
        &right_thr,
        &left_ch,
        &right_ch,
        long_tbl.offsets,
        max_sfb,
        48_000,
        64_000,
        1.0,
    );

    try std.testing.expectEqual(@as(u2, 1), ms.mask_present);
    for (0..20) |b| try std.testing.expectEqual(@as(u1, 1), ms.used[b]);
    for (20..max_sfb) |b| try std.testing.expectEqual(@as(u1, 0), ms.used[b]);

    // Verify exact reconstruction across both M/S and L/R bands.
    for (0..max_sfb) |b| {
        const is_ms = ms.used[b] != 0;
        for (long_tbl.offsets[b]..long_tbl.offsets[b + 1]) |k| {
            const recon_l = if (is_ms) left_spec[k] + right_spec[k] else left_spec[k];
            const recon_r = if (is_ms) left_spec[k] - right_spec[k] else right_spec[k];
            try std.testing.expectApproxEqAbs(left_orig[k], recon_l, 1e-2);
            try std.testing.expectApproxEqAbs(right_orig[k], recon_r, 1e-2);
        }
    }
}

test "M/S stereo grouped short blocks: exact round-trip, bit reduction, and mask compaction" {
    const sfb = @import("../tables/sfb.zig");
    const short_tbl = sfb.shortTableForRate(48_000);
    const max_sfb: u8 = 12;
    const grouping = frame.encodeGroupLengths(&.{ 2, 3, 3 });

    var group_lens: [frame.max_short_windows]u8 = @splat(1);
    const num_groups = frame.decodeGroupLengths(grouping, &group_lens);
    try std.testing.expectEqual(@as(usize, 3), num_groups);

    var left_orig: [1024]f32 = @splat(0.0);
    var right_orig: [1024]f32 = @splat(0.0);
    var win_base: usize = 0;
    for (0..num_groups) |g| {
        for (0..group_lens[g]) |w| {
            const base = (win_base + w) * 128;
            for (0..max_sfb) |b| {
                for (short_tbl.offsets[b]..short_tbl.offsets[b + 1]) |k| {
                    const kf: f32 = @floatFromInt(k + w * 7 + g * 13);
                    const sig = 9000.0 * @sin(kf * 0.37);
                    if (g != 1) {
                        // Groups 0 and 2: strongly correlated stereo.
                        left_orig[base + k] = sig;
                        right_orig[base + k] = sig * 0.96;
                    } else {
                        // Group 1: hard-panned stereo (stays L/R).
                        left_orig[base + k] = sig;
                        right_orig[base + k] = 0.0;
                    }
                }
            }
        }
        win_base += group_lens[g];
    }

    var left_spec = left_orig;
    var right_spec = right_orig;
    var left_thr: [frame.max_grouped_sfb]f32 = @splat(1.0);
    var right_thr: [frame.max_grouped_sfb]f32 = @splat(1.0);

    var pe_before: f32 = 0.0;
    win_base = 0;
    for (0..num_groups) |g| {
        for (0..max_sfb) |b| {
            const idx = g * max_sfb + b;
            const start = short_tbl.offsets[b];
            const end = short_tbl.offsets[b + 1];
            const stats = computeBandStats(&left_orig, &right_orig, win_base, group_lens[g], start, end);
            left_thr[idx] = @max(@as(f32, @floatCast(stats.e_l * 0.002)), 1.0);
            right_thr[idx] = @max(@as(f32, @floatCast(stats.e_r * 0.002)), 1.0);
            const n_lines: f32 = @floatFromInt((end - start) * group_lens[g]);
            pe_before += bandPeBits(stats.e_l, left_thr[idx], n_lines) + bandPeBits(stats.e_r, right_thr[idx], n_lines);
        }
        win_base += group_lens[g];
    }

    var left_ch: frame.ChannelStream = .{};
    var right_ch: frame.ChannelStream = .{};
    left_ch.window_sequence = .eight_short;
    right_ch.window_sequence = .eight_short;
    left_ch.scale_factor_grouping = grouping;
    right_ch.scale_factor_grouping = grouping;

    var ms = applyJointStereo(
        &left_spec,
        &right_spec,
        &left_thr,
        &right_thr,
        &left_ch,
        &right_ch,
        short_tbl.offsets,
        max_sfb,
        48_000,
        64_000,
        1.0,
    );

    try std.testing.expectEqual(@as(u2, 1), ms.mask_present);
    for (0..max_sfb) |b| {
        try std.testing.expectEqual(@as(u1, 1), ms.used[0 * max_sfb + b]);
        try std.testing.expectEqual(@as(u1, 0), ms.used[1 * max_sfb + b]);
        try std.testing.expectEqual(@as(u1, 1), ms.used[2 * max_sfb + b]);
    }

    var pe_after: f32 = 0.0;
    win_base = 0;
    for (0..num_groups) |g| {
        for (0..max_sfb) |b| {
            const idx = g * max_sfb + b;
            const start = short_tbl.offsets[b];
            const end = short_tbl.offsets[b + 1];
            const stats = computeBandStats(&left_spec, &right_spec, win_base, group_lens[g], start, end);
            const n_lines: f32 = @floatFromInt((end - start) * group_lens[g]);
            pe_after += bandPeBits(stats.e_l, left_thr[idx], n_lines) + bandPeBits(stats.e_r, right_thr[idx], n_lines);

            const is_ms = ms.used[idx] != 0;
            for (0..group_lens[g]) |w| {
                const base = (win_base + w) * 128;
                for (start..end) |k| {
                    const recon_l = if (is_ms) left_spec[base + k] + right_spec[base + k] else left_spec[base + k];
                    const recon_r = if (is_ms) left_spec[base + k] - right_spec[base + k] else right_spec[base + k];
                    try std.testing.expectApproxEqAbs(left_orig[base + k], recon_l, 1e-2);
                    try std.testing.expectApproxEqAbs(right_orig[base + k], recon_r, 1e-2);
                }
            }
        }
        win_base += group_lens[g];
    }
    try std.testing.expect(pe_after < pe_before * 0.85);

    // Verify compactMidSideInfo preserves group-major indexing when max_sfb shrinks to 8.
    compactMidSideInfo(&ms, max_sfb, 8, num_groups);
    try std.testing.expectEqual(@as(u2, 1), ms.mask_present);
    for (0..8) |b| {
        try std.testing.expectEqual(@as(u1, 1), ms.used[0 * 8 + b]);
        try std.testing.expectEqual(@as(u1, 0), ms.used[1 * 8 + b]);
        try std.testing.expectEqual(@as(u1, 1), ms.used[2 * 8 + b]);
    }
}

test "uncorrelated stereo stays pure L/R (mask_present == 0)" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48_000);
    const max_sfb: u8 = 40;

    // Construct strictly orthogonal (zero-dot-product) equal-energy L and R bands.
    var left_orig: [1024]f32 = @splat(0.0);
    var right_orig: [1024]f32 = @splat(0.0);
    for (0..max_sfb) |b| {
        const start = long_tbl.offsets[b];
        const end = long_tbl.offsets[b + 1];
        for (start..end) |k| {
            const pos = k - start;
            const amp: f32 = 5000.0;
            // Walsh-orthogonal pattern inside every 4-line multiple:
            // L = (+, +, +, +), R = (+, -, +, -) => dot(L, R) == 0, E_L == E_R.
            left_orig[k] = if ((pos & 2) == 0) amp else -amp;
            right_orig[k] = if ((pos & 1) == 0) amp else -amp;
        }
    }

    var left_spec = left_orig;
    var right_spec = right_orig;
    var left_thr: [frame.max_grouped_sfb]f32 = @splat(1.0);
    var right_thr: [frame.max_grouped_sfb]f32 = @splat(1.0);
    for (0..max_sfb) |b| {
        const stats = computeBandStats(&left_orig, &right_orig, 0, 1, long_tbl.offsets[b], long_tbl.offsets[b + 1]);
        left_thr[b] = @max(@as(f32, @floatCast(stats.e_l * 0.005)), 1.0);
        right_thr[b] = @max(@as(f32, @floatCast(stats.e_r * 0.005)), 1.0);
    }

    var left_ch: frame.ChannelStream = .{};
    var right_ch: frame.ChannelStream = .{};
    const ms = applyJointStereo(
        &left_spec,
        &right_spec,
        &left_thr,
        &right_thr,
        &left_ch,
        &right_ch,
        long_tbl.offsets,
        max_sfb,
        48_000,
        32_000,
        1.0,
    );

    try std.testing.expectEqual(@as(u2, 0), ms.mask_present);
    try std.testing.expectEqualSlices(f32, &left_orig, &left_spec);
    try std.testing.expectEqualSlices(f32, &right_orig, &right_spec);
    for (0..max_sfb) |b| {
        try std.testing.expect(right_ch.codebooks[b] != 14 and right_ch.codebooks[b] != 15);
    }
}

test "Intensity Stereo triggers at <= 48 kbps/ch above 6 kHz, matches ISO §4.6.8.2 energy & delta bounds, and stays off at 64+ kbps/ch" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48_000);
    const max_sfb: u8 = 44;

    var left_orig: [1024]f32 = @splat(0.0);
    var right_orig: [1024]f32 = @splat(0.0);
    for (0..max_sfb) |b| {
        const start = long_tbl.offsets[b];
        const end = long_tbl.offsets[b + 1];
        // Vary L/R gain ratios and polarities across bands (including extreme swing to test clamping).
        const r_scale: f32 = if (b == 35)
            0.00001
        else if (b == 36)
            1000.0
        else if ((b % 3) == 0)
            0.5
        else if ((b % 3) == 1)
            -0.25
        else
            2.0;

        for (start..end) |k| {
            const kf: f32 = @floatFromInt(k);
            const base = 4000.0 * @sin(kf * 0.23 + 0.1);
            left_orig[k] = if (b == 36) base * 0.001 else base;
            right_orig[k] = left_orig[k] * r_scale;
        }
    }

    var left_thr_orig: [frame.max_grouped_sfb]f32 = @splat(1.0);
    var right_thr_orig: [frame.max_grouped_sfb]f32 = @splat(1.0);
    for (0..max_sfb) |b| {
        const stats = computeBandStats(&left_orig, &right_orig, 0, 1, long_tbl.offsets[b], long_tbl.offsets[b + 1]);
        left_thr_orig[b] = @max(@as(f32, @floatCast(stats.e_l * 0.005)), 1e-6);
        right_thr_orig[b] = @max(@as(f32, @floatCast(stats.e_r * 0.005)), 1e-6);
    }

    // 1. Low bitrate (48 kbps/ch): IS must engage above 6 kHz and stay off below 6 kHz.
    {
        var left_spec = left_orig;
        var right_spec = right_orig;
        var left_thr = left_thr_orig;
        var right_thr = right_thr_orig;
        var left_ch: frame.ChannelStream = .{};
        var right_ch: frame.ChannelStream = .{};

        const ms = applyJointStereo(
            &left_spec,
            &right_spec,
            &left_thr,
            &right_thr,
            &left_ch,
            &right_ch,
            long_tbl.offsets,
            max_sfb,
            48_000,
            48_000,
            1.0,
        );

        try std.testing.expect(ms.mask_present != 2);

        var is_count: usize = 0;
        var prev_is: i32 = 0;
        for (0..max_sfb) |b| {
            const start = long_tbl.offsets[b];
            const end = long_tbl.offsets[b + 1];
            const above_6k = (@as(u64, start) * 48_000) >= (6_000 * 2048);
            const cb = right_ch.codebooks[b];

            if (!above_6k) {
                try std.testing.expect(cb != 14 and cb != 15);
                continue;
            }

            try std.testing.expect(cb == 14 or cb == 15);
            is_count += 1;

            // IS bands must always have ms_used == 0 and zeroed right spectrum.
            try std.testing.expectEqual(@as(u1, 0), ms.used[b]);
            for (start..end) |k| {
                try std.testing.expectEqual(@as(f32, 0.0), right_spec[k]);
            }

            // Differential IS position must always satisfy ISO [-60, +60] bound.
            const pos: i32 = right_ch.intensity_positions[b];
            const delta = pos - prev_is;
            try std.testing.expect(delta >= -60 and delta <= 60);
            prev_is = pos;

            // On non-clamped bands, verify exact ISO §4.6.8.2 reconstructed energy & polarity.
            if (b != 35 and b != 36) {
                const orig_stats = computeBandStats(&left_orig, &right_orig, 0, 1, start, end);
                const expected_cb: u4 = if (orig_stats.dot >= 0.0) 15 else 14;
                try std.testing.expectEqual(expected_cb, cb);

                const invert: f64 = if (cb == 15) 1.0 else -1.0;
                const scale: f64 = @exp2(-0.25 * @as(f64, @floatFromInt(pos)));
                var recon_el: f64 = 0.0;
                var recon_er: f64 = 0.0;
                var recon_dot_r: f64 = 0.0;
                for (start..end) |k| {
                    const l_hat: f64 = left_spec[k];
                    const r_hat: f64 = invert * l_hat * scale;
                    recon_el += l_hat * l_hat;
                    recon_er += r_hat * r_hat;
                    recon_dot_r += r_hat * @as(f64, right_orig[k]);
                }
                // Folded L energy equals original E_L.
                try std.testing.expectApproxEqRel(orig_stats.e_l, recon_el, 1e-4);
                // Reconstructed R energy matches E_R exactly here (power-of-two ratios -> exact is_pos).
                try std.testing.expectApproxEqRel(orig_stats.e_r, recon_er, 1e-4);
                // Polarity matches original R.
                try std.testing.expect(recon_dot_r > 0.0);
            }
        }
        try std.testing.expect(is_count > 10);
    }

    // 2. Higher bitrate (64 kbps/ch): IS must stay completely OFF.
    {
        var left_spec = left_orig;
        var right_spec = right_orig;
        var left_thr = left_thr_orig;
        var right_thr = right_thr_orig;
        var left_ch: frame.ChannelStream = .{};
        var right_ch: frame.ChannelStream = .{};

        _ = applyJointStereo(
            &left_spec,
            &right_spec,
            &left_thr,
            &right_thr,
            &left_ch,
            &right_ch,
            long_tbl.offsets,
            max_sfb,
            48_000,
            64_000,
            1.0,
        );

        for (0..max_sfb) |b| {
            try std.testing.expect(right_ch.codebooks[b] != 14 and right_ch.codebooks[b] != 15);
        }
    }
}

test "Intensity Stereo works on grouped short blocks at low bitrate" {
    const sfb = @import("../tables/sfb.zig");
    const short_tbl = sfb.shortTableForRate(48_000);
    const max_sfb: u8 = 12;
    const grouping = frame.encodeGroupLengths(&.{ 4, 4 });

    var group_lens: [frame.max_short_windows]u8 = @splat(1);
    const num_groups = frame.decodeGroupLengths(grouping, &group_lens);
    try std.testing.expectEqual(@as(usize, 2), num_groups);

    var left_orig: [1024]f32 = @splat(0.0);
    var right_orig: [1024]f32 = @splat(0.0);
    for (0..8) |w| {
        const base = w * 128;
        for (0..max_sfb) |b| {
            const sign: f32 = if ((b % 2) == 0) 0.5 else -0.5;
            for (short_tbl.offsets[b]..short_tbl.offsets[b + 1]) |k| {
                const kf: f32 = @floatFromInt(k + w * 11);
                left_orig[base + k] = 5000.0 * @sin(kf * 0.31);
                right_orig[base + k] = left_orig[base + k] * sign;
            }
        }
    }

    var left_spec = left_orig;
    var right_spec = right_orig;
    var left_thr: [frame.max_grouped_sfb]f32 = @splat(1.0);
    var right_thr: [frame.max_grouped_sfb]f32 = @splat(1.0);
    var win_base: usize = 0;
    for (0..num_groups) |g| {
        for (0..max_sfb) |b| {
            const idx = g * max_sfb + b;
            const stats = computeBandStats(&left_orig, &right_orig, win_base, group_lens[g], short_tbl.offsets[b], short_tbl.offsets[b + 1]);
            left_thr[idx] = @max(@as(f32, @floatCast(stats.e_l * 0.004)), 1.0);
            right_thr[idx] = @max(@as(f32, @floatCast(stats.e_r * 0.004)), 1.0);
        }
        win_base += group_lens[g];
    }

    var left_ch: frame.ChannelStream = .{};
    var right_ch: frame.ChannelStream = .{};
    left_ch.window_sequence = .eight_short;
    right_ch.window_sequence = .eight_short;
    left_ch.scale_factor_grouping = grouping;
    right_ch.scale_factor_grouping = grouping;

    const ms = applyJointStereo(
        &left_spec,
        &right_spec,
        &left_thr,
        &right_thr,
        &left_ch,
        &right_ch,
        short_tbl.offsets,
        max_sfb,
        48_000,
        32_000,
        1.0,
    );

    try std.testing.expect(ms.mask_present != 2);

    var is_bands: usize = 0;
    var prev_is: i32 = 0;
    win_base = 0;
    for (0..num_groups) |g| {
        for (0..max_sfb) |b| {
            const idx = g * max_sfb + b;
            const start = short_tbl.offsets[b];
            const end = short_tbl.offsets[b + 1];
            const above_6k = (@as(u64, start) * 48_000) >= (6_000 * 256);
            const cb = right_ch.codebooks[idx];

            if (!above_6k) {
                try std.testing.expect(cb != 14 and cb != 15);
                continue;
            }

            const expected_cb: u4 = if ((b % 2) == 0) 15 else 14;
            try std.testing.expectEqual(expected_cb, cb);
            try std.testing.expectEqual(@as(u1, 0), ms.used[idx]);
            is_bands += 1;

            const pos: i32 = right_ch.intensity_positions[idx];
            try std.testing.expectEqual(@as(i32, 4), pos);
            try std.testing.expect(@abs(pos - prev_is) <= 60);
            prev_is = pos;

            for (0..group_lens[g]) |w| {
                const base = (win_base + w) * 128;
                for (start..end) |k| {
                    try std.testing.expectEqual(@as(f32, 0.0), right_spec[base + k]);
                }
            }
        }
        win_base += group_lens[g];
    }
    try std.testing.expect(is_bands >= 8);
}

test "Intensity Stereo is suppressed when L and R TNS filters differ and allowed when they match" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48_000);
    const max_sfb: u8 = 44;

    var left_orig: [1024]f32 = @splat(0.0);
    var right_orig: [1024]f32 = @splat(0.0);
    for (0..max_sfb) |b| {
        for (long_tbl.offsets[b]..long_tbl.offsets[b + 1]) |k| {
            const kf: f32 = @floatFromInt(k);
            left_orig[k] = 4000.0 * @sin(kf * 0.23 + 0.1);
            right_orig[k] = left_orig[k] * 0.5;
        }
    }

    var left_thr_orig: [frame.max_grouped_sfb]f32 = @splat(1.0);
    var right_thr_orig: [frame.max_grouped_sfb]f32 = @splat(1.0);
    for (0..max_sfb) |b| {
        const stats = computeBandStats(&left_orig, &right_orig, 0, 1, long_tbl.offsets[b], long_tbl.offsets[b + 1]);
        left_thr_orig[b] = @max(@as(f32, @floatCast(stats.e_l * 0.005)), 1.0);
        right_thr_orig[b] = @max(@as(f32, @floatCast(stats.e_r * 0.005)), 1.0);
    }

    const filter_a: frame.TnsFilter = .{
        .length = @intCast(long_tbl.num_sfb - 24), // covers SFBs 24..min(40, 44) = 24..40
        .order = 4,
        .direction = false,
        .coefs = .{ 3, -2, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    };
    const filter_b: frame.TnsFilter = .{
        .length = @intCast(long_tbl.num_sfb - 24),
        .order = 4,
        .direction = false,
        .coefs = .{ -4, 2, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    };

    // 1. L has active TNS on SFBs 24..40, R has none -> IS suppressed on 24..40, still allowed on 40..44.
    {
        var left_spec = left_orig;
        var right_spec = right_orig;
        var left_thr = left_thr_orig;
        var right_thr = right_thr_orig;
        var left_ch: frame.ChannelStream = .{};
        var right_ch: frame.ChannelStream = .{};
        left_ch.tns.present = true;
        left_ch.tns.num_filters[0] = 1;
        left_ch.tns.coef_res[0] = 4;
        left_ch.tns.filters[0][0] = filter_a;

        _ = applyJointStereo(
            &left_spec,
            &right_spec,
            &left_thr,
            &right_thr,
            &left_ch,
            &right_ch,
            long_tbl.offsets,
            max_sfb,
            48_000,
            32_000,
            1.0,
        );

        for (24..40) |b| {
            try std.testing.expect(right_ch.codebooks[b] != 14 and right_ch.codebooks[b] != 15);
        }
        for (40..max_sfb) |b| {
            try std.testing.expect(right_ch.codebooks[b] == 15);
        }
    }

    // 2. L and R have differing TNS coefficients -> IS suppressed on 24..40.
    {
        var left_spec = left_orig;
        var right_spec = right_orig;
        var left_thr = left_thr_orig;
        var right_thr = right_thr_orig;
        var left_ch: frame.ChannelStream = .{};
        var right_ch: frame.ChannelStream = .{};
        left_ch.tns.present = true;
        left_ch.tns.num_filters[0] = 1;
        left_ch.tns.coef_res[0] = 4;
        left_ch.tns.filters[0][0] = filter_a;
        right_ch.tns.present = true;
        right_ch.tns.num_filters[0] = 1;
        right_ch.tns.coef_res[0] = 4;
        right_ch.tns.filters[0][0] = filter_b;

        _ = applyJointStereo(
            &left_spec,
            &right_spec,
            &left_thr,
            &right_thr,
            &left_ch,
            &right_ch,
            long_tbl.offsets,
            max_sfb,
            48_000,
            32_000,
            1.0,
        );

        for (24..40) |b| {
            try std.testing.expect(right_ch.codebooks[b] != 14 and right_ch.codebooks[b] != 15);
        }
        for (40..max_sfb) |b| {
            try std.testing.expect(right_ch.codebooks[b] == 15);
        }
    }

    // 3. L and R have identical TNS filters -> IS remains allowed across all >= 6 kHz bands.
    {
        var left_spec = left_orig;
        var right_spec = right_orig;
        var left_thr = left_thr_orig;
        var right_thr = right_thr_orig;
        var left_ch: frame.ChannelStream = .{};
        var right_ch: frame.ChannelStream = .{};
        left_ch.tns.present = true;
        left_ch.tns.num_filters[0] = 1;
        left_ch.tns.coef_res[0] = 4;
        left_ch.tns.filters[0][0] = filter_a;
        right_ch.tns.present = true;
        right_ch.tns.num_filters[0] = 1;
        right_ch.tns.coef_res[0] = 4;
        right_ch.tns.filters[0][0] = filter_a;

        _ = applyJointStereo(
            &left_spec,
            &right_spec,
            &left_thr,
            &right_thr,
            &left_ch,
            &right_ch,
            long_tbl.offsets,
            max_sfb,
            48_000,
            32_000,
            1.0,
        );

        var active_is_in_tns: usize = 0;
        for (24..40) |b| {
            const above_6k = (@as(u64, long_tbl.offsets[b]) * 48_000) >= (6_000 * 2048);
            if (above_6k) {
                try std.testing.expectEqual(@as(u4, 15), right_ch.codebooks[b]);
                active_is_in_tns += 1;
            }
        }
        try std.testing.expect(active_is_in_tns >= 8);
    }
}
