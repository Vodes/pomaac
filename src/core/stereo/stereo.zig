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
pub const ms_energy_agreement: f32 = 0.90;

/// Persistent per-CPE stereo hysteresis state (separate long vs. short band grids, zero allocs).
pub const StereoState = struct {
    is_active_long: [frame.max_sfb_long]bool = @splat(false),
    is_active_short: [frame.max_sfb_short]bool = @splat(false),
    /// Smoothed fraction `[0.0, 0.5]` of stereo bit demand saved by M/S + IS.
    last_stereo_saving: f32 = 0.0,

    pub fn reset(self: *StereoState) void {
        self.* = .{};
    }
};

const min_energy: f64 = 1e-12;
const min_threshold: f32 = 1e-12;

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
        const lt = tns.activeFilterForBand(left_tns, w, band, num_swb, mmm);
        const rt = tns.activeFilterForBand(right_tns, w, band, num_swb, mmm);
        if (lt == null and rt == null) continue;
        if (lt == null or rt == null) return false;
        if (!lt.?.eql(rt.?)) return false;
    }
    return true;
}

/// Applies AAC-LC joint stereo (Intensity Stereo on eligible high-frequency bands at low
/// bitrates, followed by perceptual Mid/Side stereo) in place on a common-window CPE.
/// Stateless convenience wrapper around `applyJointStereoWithState`.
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
    return applyJointStereoWithState(
        left_spec,
        right_spec,
        left_thr,
        right_thr,
        left_ch,
        right_ch,
        swb_offsets,
        max_sfb,
        sample_rate,
        effective_per_ch_bps,
        threshold_scale,
        null,
        null,
        null,
    );
}

/// Applies AAC-LC joint stereo with optional persistent `StereoState` (for M/S and IS
/// temporal hysteresis across frames) and optional pre-M/S PNS candidacy masks.
pub fn applyJointStereoWithState(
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
    state: ?*StereoState,
    pns_can_left: ?*const [frame.max_grouped_sfb]bool,
    pns_can_right: ?*const [frame.max_grouped_sfb]bool,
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
    var ms_thr_buf: [frame.max_grouped_sfb]f32 = @splat(min_threshold);
    var is_used: [frame.max_grouped_sfb]bool = @splat(false);
    var band_cost_lr: [frame.max_grouped_sfb]f32 = @splat(0.0);
    var band_cost_ms: [frame.max_grouped_sfb]f32 = @splat(0.0);
    var band_cost_is: [frame.max_grouped_sfb]f32 = @splat(0.0);

    const sr_scale: f64 = std.math.clamp(@as(f64, @floatFromInt(sample_rate)) / 44_100.0, 0.25, 1.0);
    const norm_per_ch_bps: u32 = @intFromFloat(@round(@as(f64, @floatFromInt(effective_per_ch_bps)) / std.math.pow(f64, sr_scale, 0.7)));
    const is_allowed_rate = norm_per_ch_bps <= is_max_bitrate_per_ch_bps;
    const is_pressure_rate = norm_per_ch_bps <= 42_000;
    const nyquist_bins: u64 = if (is_short) 256 else 2048;
    const is_freq_limit: u64 = @as(u64, is_min_freq_hz) * nyquist_bins;
    // Opus-inspired rate-adaptive unconditional Intensity Stereo crossover:
    // above this frequency at constrained bitrates, interaural level difference (ILD,
    // preserved by `is_pos`) dominates over interaural phase, so folding HF Side into
    // IS halves HF coding cost and funds Mid clarity without stereo-image collapse.
    const is_uncond_hz: u64 = if (norm_per_ch_bps <= 41_000)
        8_500
    else if (norm_per_ch_bps <= 44_000)
        9_600
    else if (norm_per_ch_bps <= 48_000)
        12_000
    else
        96_000;
    const is_uncond_freq_limit: u64 = is_uncond_hz * nyquist_bins;
    const bmld_freq_limit: u64 = 2_000 * nyquist_bins;

    // Per-band IS activity flags for updating persistent StereoState once per frame.
    const max_grid_bands: usize = if (is_short) frame.max_sfb_short else frame.max_sfb_long;
    var next_is_active: [frame.max_sfb_long]bool = @splat(false);

    var any_is = false;
    var any_ms_preferred = false;
    var has_hard_panned_audible = false;
    var total_cost_lr: f32 = 0.0;
    var total_cost_ms_all: f32 = 0.0;
    var total_cost_mixed: f32 = 0.0;
    var total_is_lr: f32 = 0.0;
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
            const n_lines: f32 = @floatFromInt((end - start) * g_len);

            const denom = @sqrt(stats.e_l * stats.e_r);
            const corr: f32 = if (denom > 0.0) @floatCast(@abs(stats.dot) / denom) else 0.0;

            // 1. Dual-path Intensity Stereo on correlated high-frequency bands at low bitrates,
            //    with sticky hysteresis, stereo image-error gating, and MRC amplitude-weighted downmix.
            const band_freq_num = @as(u64, start) * @as(u64, sample_rate);
            const band_above_is_freq = band_freq_num >= is_freq_limit;
            const band_above_uncond_is = band_freq_num >= is_uncond_freq_limit;
            const is_audible_for_is = is_audible or
                (band_above_uncond_is and
                    ((stats.e_l > @as(f64, thr_l_eff) * 0.55) or (stats.e_r > @as(f64, thr_r_eff) * 0.55)));
            if (is_allowed_rate and band_above_is_freq and is_audible_for_is and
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
                const prev_is_on: bool = if (state) |st|
                    (if (is_short) st.is_active_short[b] else st.is_active_long[b])
                else
                    false;
                const band_uncond_is = band_freq_num >= is_uncond_freq_limit and
                    (stats.e_r <= 32.0 * stats.e_l) and
                    (stats.e_l <= 32.0 * stats.e_r);

                // Below the unconditional HF crossover, keep strict correlation + orthogonal-error
                // gating with sticky hysteresis to preserve mid/upper-mid stereo phase cues.
                const enter_corr: f32 = if (norm_per_ch_bps <= 36_000)
                    0.78
                else if (is_pressure_rate)
                    0.84
                else
                    0.92;
                const stay_corr: f32 = if (norm_per_ch_bps <= 36_000)
                    is_min_correlation
                else if (is_pressure_rate)
                    0.78
                else
                    0.86;
                const max_err_frac: f64 = if (norm_per_ch_bps <= 36_000)
                    0.30
                else if (is_pressure_rate)
                    0.18
                else
                    0.08;

                const corr_thr = if (prev_is_on) stay_corr else enter_corr;
                // Symmetric orthogonal stereo residual fraction (invariant to L/R swap under MRC folding):
                // the quieter channel carries at most `min(E_L, E_R)` of the total band energy.
                const err_frac = @max(0.0, 1.0 - @as(f64, corr) * @as(f64, corr)) *
                    (@min(stats.e_l, stats.e_r) / @max(stats.e_l + stats.e_r, min_energy));

                if (band_uncond_is or (corr >= corr_thr and err_frac <= max_err_frac)) {
                    // Default to in-phase (`cb 15`) on uncorrelated HF bands to prevent random
                    // frame-to-frame `+1/-1` phase flips and allow adjacent IS sections to merge;
                    // invert (`cb 14`) only when genuinely anti-correlated (`corr < -0.25`).
                    const in_phase = stats.dot >= -0.25 * denom;
                    const invert: f64 = if (in_phase) 1.0 else -1.0;

                    // ISO/IEC 14496-3 §4.6.8.2:
                    //   R_hat = invert * L_hat * 0.5^(0.25 * is_pos)
                    //   => is_pos = round(2 * log2(E_L / E_R))
                    // Clamp to [-100, +100] to stay inside strict decoder limits (FFmpeg clips > +100).
                    const raw_pos_f64 = 2.0 * @log2(stats.e_l / stats.e_r);
                    const bounded_f64 = if (std.math.isFinite(raw_pos_f64))
                        std.math.clamp(raw_pos_f64, -100.0, 100.0)
                    else
                        0.0;
                    const raw_is_pos: i32 = @intFromFloat(@round(bounded_f64));
                    const is_pos = std.math.clamp(raw_is_pos, prev_is - is_max_delta, prev_is + is_max_delta);
                    if (@abs(is_pos - raw_is_pos) <= 4) {
                        prev_is = is_pos;

                        // Opus amplitude-weighted Maximum Ratio Combining downmix normalized to exact E_L:
                        //   dir = (sqrt(E_L) * L + invert * sqrt(E_R) * R) / max(sqrt(E_L), sqrt(E_R))
                        //   L_is = dir * sqrt(E_L / E_dir)
                        const amp_l = @sqrt(stats.e_l);
                        const amp_r = @sqrt(stats.e_r);
                        const max_amp = @max(amp_l, amp_r);
                        const a_l = amp_l / max_amp;
                        const a_r = invert * (amp_r / max_amp);
                        const e_comb = a_l * a_l * stats.e_l + a_r * a_r * stats.e_r + 2.0 * a_l * a_r * stats.dot;
                        const fold_scale: f64 = @sqrt(stats.e_l / @max(e_comb, min_energy));
                        foldIntensityBand(
                            left_spec,
                            right_spec,
                            win_base,
                            g_len,
                            start,
                            end,
                            a_l * fold_scale,
                            a_r * fold_scale,
                        );

                        // Exact Lagrangian perceptual distortion weight for Intensity Stereo:
                        // quantization error `e` on `L_is` induces `e` on L and `s * e` on R
                        // (`s^2 = is_scale_sq`), so total normalized NMR distortion is
                        // `|e|^2 * (1/T_L + s^2/T_R)` -> `T_eff = 1 / (1/T_L + s^2/T_R)`.
                        // On centered stereo (`T_L = T_R, s = 1`), this tightens `L_is` by -3.01 dB,
                        // automatically reinvesting saved Side bits into sharper Mid reconstruction
                        // while approaching `T_L` on left-panned and `T_R/s^2` on right-panned bands.
                        const is_scale_sq: f64 = @exp2(-0.5 * @as(f64, @floatFromInt(is_pos)));
                        const inv_is_thr: f64 = (1.0 / @as(f64, thr_l)) + (is_scale_sq / @as(f64, thr_r));
                        const is_thr_l: f32 = @max(@as(f32, @floatCast(1.0 / inv_is_thr)), min_threshold);
                        left_thr[idx] = is_thr_l;
                        right_thr[idx] = 1.0;

                        const c_lr = bandPeBits(stats.e_l, thr_l_eff, n_lines) + bandPeBits(stats.e_r, thr_r_eff, n_lines);
                        const c_is = bandPeBits(stats.e_l, @max(is_thr_l * thr_scale, min_threshold), n_lines);
                        band_cost_lr[idx] = c_lr;
                        band_cost_is[idx] = c_is;
                        total_is_lr += c_lr;

                        right_ch.codebooks[idx] = if (in_phase) 15 else 14;
                        right_ch.intensity_positions[idx] = @intCast(is_pos);
                        ms_flags[idx] = 0;
                        is_used[idx] = true;
                        if (b < max_grid_bands) next_is_active[b] = true;
                        any_is = true;
                        continue;
                    }
                }
            }

            // 2. Perceptual M/S bit-demand comparison with xHE-AAC BMLD guard,
            //    correlation-gated L1 compaction bonus, and temporal EMA hysteresis.
            const max_e = @max(stats.e_l, stats.e_r);
            const min_ms = @min(stats.e_m, stats.e_s);
            const max_ms = @max(stats.e_m, stats.e_s);
            const close_balance = (max_e <= min_energy) or (@abs(stats.e_l - stats.e_r) < max_e * 0.5);
            const min_thr = @min(thr_l, thr_r);
            const band_above_bmld = band_freq_num >= bmld_freq_limit;
            const t_budget: f32 = @max(
                if (band_above_bmld)
                    @min(1.6 * min_thr, 0.5 * (thr_l + thr_r))
                else if (close_balance)
                    @min(1.25 * min_thr, @sqrt(thr_l * thr_r))
                else
                    min_thr,
                min_threshold,
            );

            const t_budget_f64: f64 = t_budget;
            // Smoothly scale from 0.7071 (-1.5 dB) for correlated/mono-like bands
            // to 0.5000 (-3.0 dB) for uncorrelated bands (`e_m == e_s`).
            const ms_thr: f32 = @max(
                @as(f32, @floatCast(t_budget_f64 * (0.70710678 / (1.0 + 0.41421356 * (min_ms / (max_ms + 1.0)))))),
                min_threshold,
            );
            ms_thr_buf[idx] = ms_thr;

            const ms_thr_eff = @max(ms_thr * thr_scale, min_threshold);
            const cost_lr = bandPeBits(stats.e_l, thr_l_eff, n_lines) + bandPeBits(stats.e_r, thr_r_eff, n_lines);
            const raw_cost_ms = bandPeBits(stats.e_m, ms_thr_eff, n_lines) + bandPeBits(stats.e_s, ms_thr_eff, n_lines);
            const cost_ms = raw_cost_ms;

            const balanced = (max_e <= min_energy) or (@abs(stats.e_l - stats.e_r) < max_e * @as(f64, ms_energy_agreement));

            const pns_reserved = (pns_can_left != null and pns_can_right != null and
                pns_can_left.?[idx] and pns_can_right.?[idx]);

            const prefer_ms = balanced and (cost_ms + 1e-3 < cost_lr);
            if (prefer_ms) {
                ms_flags[idx] = 1;
                any_ms_preferred = true;
            } else if (!balanced and is_audible and !pns_reserved and raw_cost_ms > cost_lr + @as(f32, @floatFromInt(total_bands)) * 0.6) {
                has_hard_panned_audible = true;
            }

            band_cost_lr[idx] = cost_lr;
            band_cost_ms[idx] = raw_cost_ms;
            total_cost_lr += cost_lr;
            total_cost_ms_all += raw_cost_ms;
            total_cost_mixed += if (prefer_ms) raw_cost_ms else cost_lr;
        }
        win_base += g_len;
    }

    // Frame-level mode arbitration across mask_present = 0 (all L/R), 1 (per-band mask),
    // and 2 (all M/S, saving `total_bands` mask bits when no IS or hard-panned band is active).
    const mask_overhead: f32 = @floatFromInt(total_bands);
    const mixed_with_overhead = total_cost_mixed + mask_overhead;

    if (!any_ms_preferred) {
        @memset(ms_flags[0..total_bands], 0);
    } else if (!any_is and !has_hard_panned_audible and
        total_cost_ms_all <= mixed_with_overhead and total_cost_ms_all + 1e-3 < total_cost_lr)
    {
        @memset(ms_flags[0..total_bands], 1);
    } else if (mixed_with_overhead >= total_cost_lr) {
        @memset(ms_flags[0..total_bands], 0);
    }

    // Pass 2: Apply M/S transform and updated thresholds to all selected bands.
    var final_cost: f32 = 0.0;
    win_base = 0;
    for (wg.slice(), 0..) |g_len_u8, g| {
        const g_len: usize = g_len_u8;
        for (0..bands) |b| {
            const idx = g * bands + b;
            if (is_used[idx]) {
                final_cost += band_cost_is[idx];
                continue;
            }
            if (ms_flags[idx] == 0) {
                final_cost += band_cost_lr[idx];
                continue;
            }
            final_cost += band_cost_ms[idx];

            const start: usize = swb_offsets[b];
            const end: usize = swb_offsets[b + 1];
            applyMidSideBand(left_spec, right_spec, win_base, g_len, start, end);

            left_thr[idx] = ms_thr_buf[idx];
            right_thr[idx] = ms_thr_buf[idx];
        }
        win_base += g_len;
    }

    // Update persistent per-grid StereoState (IS hysteresis & smoothed stereo saving).
    if (state) |st| {
        const is_act = if (is_short) st.is_active_short[0..frame.max_sfb_short] else st.is_active_long[0..frame.max_sfb_long];
        const limit = @min(bands, is_act.len);
        for (0..limit) |b| {
            is_act[b] = next_is_active[b];
        }
        @memset(is_act[limit..], false);
        const all_lr_cost = total_cost_lr + total_is_lr;
        const saving = std.math.clamp((all_lr_cost - final_cost) / @max(all_lr_cost, 1.0), 0.0, 0.50);
        st.last_stereo_saving = 0.5 * st.last_stereo_saving + 0.5 * saving;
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
    std.debug.assert((end - start) % 4 == 0);
    var e_l_v: simd.F64x4 = @splat(0.0);
    var e_r_v: simd.F64x4 = @splat(0.0);
    var dot_v: simd.F64x4 = @splat(0.0);

    for (0..g_len) |w| {
        const base = (win_base + w) * 128;
        var k: usize = start;
        while (k + 4 <= end) : (k += 4) {
            const lf: simd.F32x4 = left_spec[base + k ..][0..4].*;
            const rf: simd.F32x4 = right_spec[base + k ..][0..4].*;
            const l: simd.F64x4 = @floatCast(lf);
            const r: simd.F64x4 = @floatCast(rf);
            e_l_v = simd.mulAdd(simd.F64x4, l, l, e_l_v);
            e_r_v = simd.mulAdd(simd.F64x4, r, r, e_r_v);
            dot_v = simd.mulAdd(simd.F64x4, l, r, dot_v);
        }
    }

    const e_l = @reduce(.Add, e_l_v);
    const e_r = @reduce(.Add, e_r_v);
    const dot = @reduce(.Add, dot_v);
    // Parallelogram identity: sum((0.5*(L +/- R))^2) = 0.25 * (E_L + E_R +/- 2*dot).
    const e_m = @max(@as(f64, 0.0), 0.25 * (e_l + e_r + 2.0 * dot));
    const e_s = @max(@as(f64, 0.0), 0.25 * (e_l + e_r - 2.0 * dot));
    return .{
        .e_l = e_l,
        .e_r = e_r,
        .e_m = e_m,
        .e_s = e_s,
        .dot = dot,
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
    std.debug.assert((end - start) % 4 == 0);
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
        if (k + 4 <= end) {
            const l: simd.F32x4 = left_spec[base + k ..][0..4].*;
            const r: simd.F32x4 = right_spec[base + k ..][0..4].*;
            left_spec[base + k ..][0..4].* = half4 * (l + r);
            right_spec[base + k ..][0..4].* = half4 * (l - r);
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
    weight_l: f64,
    weight_r: f64,
) void {
    std.debug.assert((end - start) % 4 == 0);
    const wl_v: simd.F64x4 = @splat(weight_l);
    const wr_v: simd.F64x4 = @splat(weight_r);
    for (0..g_len) |w| {
        const base = (win_base + w) * 128;
        var k: usize = start;
        while (k + 4 <= end) : (k += 4) {
            const lf: simd.F32x4 = left_spec[base + k ..][0..4].*;
            const rf: simd.F32x4 = right_spec[base + k ..][0..4].*;
            const l: simd.F64x4 = @floatCast(lf);
            const r: simd.F64x4 = @floatCast(rf);
            const out_d = simd.mulAdd(simd.F64x4, wl_v, l, wr_v * r);
            const out_f: simd.F32x4 = @floatCast(out_d);
            left_spec[base + k ..][0..4].* = out_f;
            right_spec[base + k ..][0..4].* = @splat(0.0);
        }
    }
}

/// Enforces strict ISO/IEC 14496-3 Intensity Stereo position bounds (`[-100, +100]`
/// and differential `delta in [-60, +60]` from implicit initial `prev_is = 0`) across
/// all surviving `cb == 14 / 15` bands after band zeroing or orphan pruning.
pub fn clampChannelIntensityPositions(ch: *frame.ChannelStream, num_groups: usize) void {
    const bands: usize = ch.max_sfb;
    var prev_is: i32 = 0;
    for (0..num_groups) |g| {
        for (0..bands) |b| {
            const idx = g * bands + b;
            const cb = ch.codebooks[idx];
            if (cb == 14 or cb == 15) {
                const pos = std.math.clamp(
                    @as(i32, ch.intensity_positions[idx]),
                    @max(-100, prev_is - is_max_delta),
                    @min(100, prev_is + is_max_delta),
                );
                ch.intensity_positions[idx] = @intCast(pos);
                prev_is = pos;
            }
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

    var left_thr: [frame.max_grouped_sfb]f32 = @splat(1.0);
    var right_thr: [frame.max_grouped_sfb]f32 = @splat(1.0);
    for (0..max_sfb) |b| {
        const stats = computeBandStats(&left_orig, &right_orig, 0, 1, long_tbl.offsets[b], long_tbl.offsets[b + 1]);
        left_thr[b] = @max(@as(f32, @floatCast(stats.e_l * 0.005)), 1.0);
        right_thr[b] = @max(@as(f32, @floatCast(stats.e_r * 0.005)), 1.0);
    }

    // At >= 64 kbps/ch (transparent stereo): uncorrelated stereo stays pure L/R everywhere.
    {
        var left_spec = left_orig;
        var right_spec = right_orig;
        var lt = left_thr;
        var rt = right_thr;
        var left_ch: frame.ChannelStream = .{};
        var right_ch: frame.ChannelStream = .{};
        const ms = applyJointStereo(
            &left_spec,
            &right_spec,
            &lt,
            &rt,
            &left_ch,
            &right_ch,
            long_tbl.offsets,
            max_sfb,
            48_000,
            64_000,
            1.0,
        );

        try std.testing.expectEqual(@as(u2, 0), ms.mask_present);
        try std.testing.expectEqualSlices(f32, &left_orig, &left_spec);
        try std.testing.expectEqualSlices(f32, &right_orig, &right_spec);
        for (0..max_sfb) |b| {
            try std.testing.expect(right_ch.codebooks[b] != 14 and right_ch.codebooks[b] != 15);
        }
    }

    // At 32 kbps/ch (constrained low-rate stereo): stays pure L/R below the 8.5 kHz
    // unconditional IS crossover and folds uncorrelated HF bands into in-phase IS (cb 15).
    {
        var left_spec = left_orig;
        var right_spec = right_orig;
        var lt = left_thr;
        var rt = right_thr;
        var left_ch: frame.ChannelStream = .{};
        var right_ch: frame.ChannelStream = .{};
        const ms = applyJointStereo(
            &left_spec,
            &right_spec,
            &lt,
            &rt,
            &left_ch,
            &right_ch,
            long_tbl.offsets,
            max_sfb,
            48_000,
            32_000,
            1.0,
        );

        try std.testing.expectEqual(@as(u2, 0), ms.mask_present);
        for (0..max_sfb) |b| {
            const start: usize = long_tbl.offsets[b];
            const end: usize = long_tbl.offsets[b + 1];
            const band_hz = @as(u64, start) * 48_000;
            if (band_hz < 8_500 * 2048) {
                try std.testing.expect(right_ch.codebooks[b] != 14 and right_ch.codebooks[b] != 15);
                try std.testing.expectEqualSlices(f32, left_orig[start..end], left_spec[start..end]);
                try std.testing.expectEqualSlices(f32, right_orig[start..end], right_spec[start..end]);
            } else {
                try std.testing.expectEqual(@as(u4, 15), right_ch.codebooks[b]);
            }
        }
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

            // Band 36 has an extreme -106 IS-position jump from band 35 (+66 -> -40):
            // clamping would introduce a > 6 dB panning error, so IS must reject it and fall back.
            if (b == 36) {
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

test "StereoState sticky IS hysteresis, MRC amplitude weighting, and hard-panned MS_ALL veto" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48_000);
    const max_sfb: u8 = 40;

    // 1. Hard-panned audible band prevents MS_ALL sweep even when 38/40 bands are correlated.
    {
        var left_spec: [1024]f32 = @splat(0.0);
        var right_spec: [1024]f32 = @splat(0.0);
        var left_thr: [frame.max_grouped_sfb]f32 = @splat(1.0);
        var right_thr: [frame.max_grouped_sfb]f32 = @splat(1.0);
        for (0..max_sfb) |b| {
            const start = long_tbl.offsets[b];
            const end = long_tbl.offsets[b + 1];
            for (start..end) |k| {
                const kf: f32 = @floatFromInt(k);
                const sig = 6000.0 * @sin(kf * 0.19 + 0.2);
                left_spec[k] = sig;
                right_spec[k] = if (b == 10 or b == 11) 0.0 else sig * 0.99;
            }
            const st = computeBandStats(&left_spec, &right_spec, 0, 1, start, end);
            left_thr[b] = @max(@as(f32, @floatCast(st.e_l * 0.002)), 1.0);
            right_thr[b] = @max(@as(f32, @floatCast(st.e_r * 0.002)), 1.0);
        }
        var left_ch: frame.ChannelStream = .{};
        var right_ch: frame.ChannelStream = .{};
        var state: StereoState = .{};
        const ms = applyJointStereoWithState(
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
            &state,
            null,
            null,
        );
        try std.testing.expectEqual(@as(u2, 1), ms.mask_present);
        try std.testing.expectEqual(@as(u1, 0), ms.used[10]);
        try std.testing.expectEqual(@as(u1, 0), ms.used[11]);
        try std.testing.expect(state.last_stereo_saving > 0.15);
    }

    // 2. Sticky IS hysteresis keeps borderline corr ~0.765 active after entering at corr ~0.99
    //    on correlation-gated bands (6–8.5 kHz, below the unconditional HF IS crossover).
    {
        var state: StereoState = .{};
        const b_hf: usize = 30; // ~6.75 kHz at 48 kHz (inside 6..8.5 kHz hysteresis zone)
        const start = long_tbl.offsets[b_hf];
        const end = long_tbl.offsets[b_hf + 1];

        // Frame 1: highly correlated (corr ~ 0.99) -> activates IS in state.
        var l1: [1024]f32 = @splat(0.0);
        var r1: [1024]f32 = @splat(0.0);
        var tl1: [frame.max_grouped_sfb]f32 = @splat(1.0);
        var tr1: [frame.max_grouped_sfb]f32 = @splat(1.0);
        for (start..end) |k| {
            const kf: f32 = @floatFromInt(k);
            l1[k] = 5000.0 * @sin(kf * 0.33);
            r1[k] = l1[k] * 0.8;
        }
        var lc1: frame.ChannelStream = .{};
        var rc1: frame.ChannelStream = .{};
        _ = applyJointStereoWithState(&l1, &r1, &tl1, &tr1, &lc1, &rc1, long_tbl.offsets, max_sfb, 48_000, 32_000, 1.0, &state, null, null);
        try std.testing.expectEqual(@as(u4, 15), rc1.codebooks[b_hf]);
        try std.testing.expect(state.is_active_long[b_hf]);

        // Frame 2: borderline correlation (~0.765, between stay_corr 0.75 and enter_corr 0.78).
        var l2: [1024]f32 = @splat(0.0);
        var r2: [1024]f32 = @splat(0.0);
        for (start..end) |k| {
            const pos = k - start;
            const s_l: f32 = if ((pos & 2) == 0) 5000.0 else -5000.0;
            const s_orth: f32 = if ((pos & 1) == 0) 5000.0 else -5000.0;
            l2[k] = s_l;
            // dot(l, r) / (|l| |r|) = 0.765 / sqrt(0.765^2 + 0.644^2) ~= 0.765
            r2[k] = 0.765 * s_l + 0.644 * s_orth;
        }
        var l2_stateless = l2;
        var r2_stateless = r2;
        var tl2: [frame.max_grouped_sfb]f32 = @splat(1.0);
        var tr2: [frame.max_grouped_sfb]f32 = @splat(1.0);
        var tl2_s = tl2;
        var tr2_s = tr2;
        var lc2: frame.ChannelStream = .{};
        var rc2: frame.ChannelStream = .{};
        var lc2_s: frame.ChannelStream = .{};
        var rc2_s: frame.ChannelStream = .{};

        // Stateless rejects ~0.765 (< 0.78), stateful stays ON (>= 0.75).
        _ = applyJointStereo(&l2_stateless, &r2_stateless, &tl2_s, &tr2_s, &lc2_s, &rc2_s, long_tbl.offsets, max_sfb, 48_000, 32_000, 1.0);
        try std.testing.expect(rc2_s.codebooks[b_hf] != 14 and rc2_s.codebooks[b_hf] != 15);

        _ = applyJointStereoWithState(&l2, &r2, &tl2, &tr2, &lc2, &rc2, long_tbl.offsets, max_sfb, 48_000, 32_000, 1.0, &state, null, null);
        try std.testing.expectEqual(@as(u4, 15), rc2.codebooks[b_hf]);
    }
}

test "intensity stereo clamps extreme energy ratios to [-100, +100]" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48_000);
    const max_sfb: u8 = 40;
    const b_prev: usize = 33; // > 8 kHz at 48 kHz
    const b_hf: usize = 34;

    // 1. Two adjacent left-heavy HF bands: b_prev ~= +50, b_hf unclamped ~= +133 (delta <= +60 allows 110),
    //    so the [-100, +100] absolute clamp pins b_hf to exactly +100.
    {
        var l: [1024]f32 = @splat(0.0);
        var r: [1024]f32 = @splat(0.0);
        var tl: [frame.max_grouped_sfb]f32 = @splat(1.0);
        var tr: [frame.max_grouped_sfb]f32 = @splat(1.0);
        for (long_tbl.offsets[b_prev]..long_tbl.offsets[b_prev + 1]) |k| {
            const s = @sin(@as(f32, @floatFromInt(k)) * 0.37);
            l[k] = 500_000.0 * s;
            r[k] = 86.0 * s; // 2 * log2((500000/86)^2) ~= 50
        }
        for (long_tbl.offsets[b_hf]..long_tbl.offsets[b_hf + 1]) |k| {
            const s = @sin(@as(f32, @floatFromInt(k)) * 0.37);
            l[k] = 500_000.0 * s;
            r[k] = 5.0e-5 * s;
        }
        var lc: frame.ChannelStream = .{};
        var rc: frame.ChannelStream = .{};
        _ = applyJointStereo(&l, &r, &tl, &tr, &lc, &rc, long_tbl.offsets, max_sfb, 48_000, 32_000, 1.0);
        try std.testing.expectEqual(@as(u4, 15), rc.codebooks[b_prev]);
        try std.testing.expectEqual(@as(u4, 15), rc.codebooks[b_hf]);
        try std.testing.expect(rc.intensity_positions[b_prev] >= 45 and rc.intensity_positions[b_prev] <= 55);
        try std.testing.expectEqual(@as(i8, 100), rc.intensity_positions[b_hf]);
    }

    // 2. Symmetric right-heavy HF bands: b_prev ~= -50, b_hf clamped to exactly -100.
    {
        var l: [1024]f32 = @splat(0.0);
        var r: [1024]f32 = @splat(0.0);
        var tl: [frame.max_grouped_sfb]f32 = @splat(1.0);
        var tr: [frame.max_grouped_sfb]f32 = @splat(1.0);
        for (long_tbl.offsets[b_prev]..long_tbl.offsets[b_prev + 1]) |k| {
            const s = @sin(@as(f32, @floatFromInt(k)) * 0.37);
            l[k] = 86.0 * s;
            r[k] = 500_000.0 * s;
        }
        for (long_tbl.offsets[b_hf]..long_tbl.offsets[b_hf + 1]) |k| {
            const s = @sin(@as(f32, @floatFromInt(k)) * 0.37);
            l[k] = 5.0e-5 * s;
            r[k] = 500_000.0 * s;
        }
        var lc: frame.ChannelStream = .{};
        var rc: frame.ChannelStream = .{};
        _ = applyJointStereo(&l, &r, &tl, &tr, &lc, &rc, long_tbl.offsets, max_sfb, 48_000, 32_000, 1.0);
        try std.testing.expectEqual(@as(u4, 15), rc.codebooks[b_prev]);
        try std.testing.expectEqual(@as(u4, 15), rc.codebooks[b_hf]);
        try std.testing.expect(rc.intensity_positions[b_prev] <= -45 and rc.intensity_positions[b_prev] >= -55);
        try std.testing.expectEqual(@as(i8, -100), rc.intensity_positions[b_hf]);
    }
}

test "unconditional HF intensity stereo uses harmonic-sum threshold and stable phase selection" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48_000);
    const max_sfb: u8 = 40;
    const b_uncond: usize = 35; // > 10 kHz at 48 kHz
    const b_inv: usize = 36;

    // 1. At 40 kbps/ch (80k stereo): uncorrelated/mildly negative band stays in-phase (cb 15),
    //    strongly anti-correlated band inverts (cb 14), and centered stereo halves T_eff (-3 dB).
    {
        var l: [1024]f32 = @splat(0.0);
        var r: [1024]f32 = @splat(0.0);
        var tl: [frame.max_grouped_sfb]f32 = @splat(100.0);
        var tr: [frame.max_grouped_sfb]f32 = @splat(100.0);

        for (long_tbl.offsets[b_uncond]..long_tbl.offsets[b_uncond + 1]) |k| {
            const pos = k - long_tbl.offsets[b_uncond];
            const s_l: f32 = if ((pos & 2) == 0) 4000.0 else -4000.0;
            const s_orth: f32 = if ((pos & 1) == 0) 4000.0 else -4000.0;
            l[k] = s_l;
            // Mildly negative correlation (-0.10): must stay in-phase (cb 15) to avoid phase flips.
            r[k] = -0.10 * s_l + 0.995 * s_orth;
        }
        for (long_tbl.offsets[b_inv]..long_tbl.offsets[b_inv + 1]) |k| {
            const s = 4000.0 * @sin(@as(f32, @floatFromInt(k)) * 0.41);
            l[k] = s;
            r[k] = -0.95 * s; // Strongly anti-correlated -> out-of-phase IS (cb 14).
        }

        var lc: frame.ChannelStream = .{};
        var rc: frame.ChannelStream = .{};
        _ = applyJointStereo(&l, &r, &tl, &tr, &lc, &rc, long_tbl.offsets, max_sfb, 48_000, 40_000, 1.0);
        try std.testing.expectEqual(@as(u4, 15), rc.codebooks[b_uncond]);
        try std.testing.expectEqual(@as(u4, 14), rc.codebooks[b_inv]);
        // Harmonic-sum Lagrangian threshold: 1 / (1/100 + 1/100) = 50.0.
        try std.testing.expectApproxEqAbs(@as(f32, 50.0), tl[b_uncond], 1.0);
    }

    // 2. At 64 kbps/ch (128k stereo): IS remains completely disabled.
    {
        var l: [1024]f32 = @splat(0.0);
        var r: [1024]f32 = @splat(0.0);
        var tl: [frame.max_grouped_sfb]f32 = @splat(100.0);
        var tr: [frame.max_grouped_sfb]f32 = @splat(100.0);
        for (long_tbl.offsets[b_uncond]..long_tbl.offsets[b_uncond + 1]) |k| {
            const s = 4000.0 * @sin(@as(f32, @floatFromInt(k)) * 0.37);
            l[k] = s;
            r[k] = s;
        }
        var lc: frame.ChannelStream = .{};
        var rc: frame.ChannelStream = .{};
        _ = applyJointStereo(&l, &r, &tl, &tr, &lc, &rc, long_tbl.offsets, max_sfb, 48_000, 64_000, 1.0);
        try std.testing.expect(rc.codebooks[b_uncond] != 14 and rc.codebooks[b_uncond] != 15);
    }
}

test "IS symmetric panning guard, clamp-error rejection, DPCM reclamping, and low-SR normalization" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48_000);
    const max_sfb: u8 = 42;
    const b_hard_left: usize = 36; // >= 8.5 kHz at 48 kHz
    const b_centered: usize = 37;

    // 1. Hard-left HF band (E_L >> 32 * E_R) must NOT enter unconditional IS and must NOT
    //    drag `prev_is` up to attenuate an adjacent centered band.
    {
        var l: [1024]f32 = @splat(0.0);
        var r: [1024]f32 = @splat(0.0);
        var tl: [frame.max_grouped_sfb]f32 = @splat(10.0);
        var tr: [frame.max_grouped_sfb]f32 = @splat(10.0);

        for (long_tbl.offsets[b_hard_left]..long_tbl.offsets[b_hard_left + 1]) |k| {
            const s = 4000.0 * @sin(@as(f32, @floatFromInt(k)) * 0.23);
            l[k] = s;
            r[k] = 0.001 * s; // E_L / E_R = 1e6 -> raw_pos ~ +40 (> 32x imbalance)
        }
        for (long_tbl.offsets[b_centered]..long_tbl.offsets[b_centered + 1]) |k| {
            const s = 4000.0 * @sin(@as(f32, @floatFromInt(k)) * 0.31);
            l[k] = s;
            r[k] = s; // Centered: raw_pos = 0
        }

        var lc: frame.ChannelStream = .{};
        var rc: frame.ChannelStream = .{};
        _ = applyJointStereo(&l, &r, &tl, &tr, &lc, &rc, long_tbl.offsets, max_sfb, 48_000, 40_000, 1.0);
        try std.testing.expectEqual(@as(u4, 15), rc.codebooks[b_centered]);
        try std.testing.expectEqual(@as(i16, 0), rc.intensity_positions[b_centered]);
    }

    // 2. clampChannelIntensityPositions repairs |delta| > 60 and [-100, +100] bounds.
    {
        var ch: frame.ChannelStream = .{};
        ch.max_sfb = max_sfb;
        ch.codebooks[36] = 15;
        ch.intensity_positions[36] = 100; // Orphaned predecessor removed: delta +100 -> clamped to +60
        ch.codebooks[37] = 15;
        ch.intensity_positions[37] = -80; // delta -140 from +60 -> clamped to 0
        clampChannelIntensityPositions(&ch, 1);
        try std.testing.expectEqual(@as(i16, 60), ch.intensity_positions[36]);
        try std.testing.expectEqual(@as(i16, 0), ch.intensity_positions[37]);
        _ = frame.countScalefactorDataBits(&ch, 1);
    }

    // 3. Low sample rate (16 kHz) at 32 kbps/ch normalizes above is_max_bitrate_per_ch_bps (no IS).
    {
        const tbl_16 = sfb.longTableForRate(16_000);
        const max_sfb_16: u8 = @intCast(tbl_16.num_sfb);
        const b_hf: usize = max_sfb_16 - 2; // > 6 kHz at 16 kHz
        var l: [1024]f32 = @splat(0.0);
        var r: [1024]f32 = @splat(0.0);
        var tl: [frame.max_grouped_sfb]f32 = @splat(10.0);
        var tr: [frame.max_grouped_sfb]f32 = @splat(10.0);
        for (tbl_16.offsets[b_hf]..tbl_16.offsets[b_hf + 1]) |k| {
            const s = 4000.0 * @sin(@as(f32, @floatFromInt(k)) * 0.29);
            l[k] = s;
            r[k] = s;
        }
        var lc: frame.ChannelStream = .{};
        var rc: frame.ChannelStream = .{};
        _ = applyJointStereo(&l, &r, &tl, &tr, &lc, &rc, tbl_16.offsets, max_sfb_16, 16_000, 32_000, 1.0);
        for (0..max_sfb_16) |b| {
            try std.testing.expect(rc.codebooks[b] != 14 and rc.codebooks[b] != 15);
        }
    }
}
