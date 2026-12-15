//! Zero-allocation AAC-LC psychoacoustic quantizer, perceptual scalefactor shaper,
//! and joint inner/outer rate-distortion loop.

const std = @import("std");
const quant_tables = @import("../tables/quant.zig");
const huffman = @import("../tables/huffman.zig");
const frame = @import("../bitstream/frame.zig");
const sections = @import("sections.zig");

pub const max_grouped_sfb = frame.max_grouped_sfb;

/// Pre-allocated per-channel quantization scratch (lives inside `Workspace`).
pub const ChannelQuantScratch = struct {
    /// Precomputed `|X[k]|^(3/4)` for every spectral line.
    abs_pow34: [1024]f32 = @splat(0.0),
    /// True if `X[k] < 0`.
    is_neg: [1024]bool = @splat(false),
    /// Per-(group, band) total spectral energy `sum(X[k]^2)`.
    band_energy: [max_grouped_sfb]f32 = @splat(0.0),
    /// Per-(group, band) sum of `sqrt(|X[k]|)` used for analytical noise seeding.
    band_sum_sqrt: [max_grouped_sfb]f32 = @splat(0.0),
    /// Per-(group, band) minimum legal scalefactor preventing `|q| > 8191`.
    band_min_sf: [max_grouped_sfb]u8 = @splat(0),
    /// Per-(group, band) base psychoacoustic scalefactor before global offset.
    base_sf: [max_grouped_sfb]i16 = @splat(104),
    /// Per-(group, band) flag indicating whether band has unmasked energy above threshold.
    band_active: [max_grouped_sfb]bool = @splat(false),
    /// Per-(group, band) count of spectral lines in band (including group multiplier).
    band_lines: [max_grouped_sfb]u16 = @splat(0),
};

pub const ChannelQuantInput = struct {
    /// MDCT spectrum (`1024` lines; for short blocks, `window * 128 + k`).
    spectrum: *const [1024]f32,
    /// Per-(group, band) allowed quantization noise energy (masking threshold).
    /// Indexed `g * max_sfb + sfb` (for long blocks, `g = 0`).
    thresholds: *const [max_grouped_sfb]f32,
    /// ISO SFB offset table for the channel's window length (long or short).
    swb_offsets: []const u16,
    /// Maximum allowed SFB from bandwidth policy.
    max_sfb: u8,
};

/// Prepares `scratch` and computes initial psychoacoustic scalefactor seeds for a channel.
/// Returns true if the channel has any unmasked active bands (false => silent channel).
pub fn prepareChannel(
    ch: *frame.ChannelStream,
    input: ChannelQuantInput,
    scratch: *ChannelQuantScratch,
    threshold_scale: f32,
) bool {
    const is_short = ch.isShort();
    const max_sfb: usize = input.max_sfb;
    ch.max_sfb = input.max_sfb;

    var group_lens: [frame.max_short_windows]u8 = @splat(1);
    const num_groups: usize = if (is_short)
        frame.decodeGroupLengths(ch.scale_factor_grouping, &group_lens)
    else
        1;

    // Precompute |X|^(3/4) and sign once per line (up to highest active line).
    const max_line: usize = if (max_sfb > 0) input.swb_offsets[max_sfb] else 0;
    if (is_short) {
        for (0..8) |w| {
            const base = w * 128;
            for (0..max_line) |k| {
                const raw_x = input.spectrum[base + k];
                const x: f32 = if (std.math.isFinite(raw_x)) raw_x else 0.0;
                scratch.is_neg[base + k] = x < 0.0;
                scratch.abs_pow34[base + k] = quant_tables.pow34(@abs(x));
            }
        }
    } else {
        for (0..max_line) |k| {
            const raw_x = input.spectrum[k];
            const x: f32 = if (std.math.isFinite(raw_x)) raw_x else 0.0;
            scratch.is_neg[k] = x < 0.0;
            scratch.abs_pow34[k] = quant_tables.pow34(@abs(x));
        }
    }

    var any_active = false;
    var win_base: usize = 0;

    for (0..num_groups) |g| {
        const g_len: usize = if (is_short) group_lens[g] else 1;
        for (0..max_sfb) |b| {
            const idx = g * max_sfb + b;
            const existing_cb = ch.codebooks[idx];
            if (existing_cb == 14 or existing_cb == 15) {
                // Intensity stereo band: coded via IS position, not spectral quantization.
                scratch.band_active[idx] = false;
                scratch.band_energy[idx] = 0.0;
                scratch.band_min_sf[idx] = 0;
                scratch.base_sf[idx] = 104;
                any_active = true;
                continue;
            }

            const start: usize = input.swb_offsets[b];
            const end: usize = input.swb_offsets[b + 1];
            const width: usize = end - start;
            scratch.band_lines[idx] = @intCast(width * g_len);

            var energy: f32 = 0.0;
            var sum_sqrt: f32 = 0.0;
            var peak_pow34: f32 = 0.0;

            if (is_short) {
                for (0..g_len) |w| {
                    const base = (win_base + w) * 128;
                    for (start..end) |k| {
                        const raw_x = input.spectrum[base + k];
                        const x: f32 = if (std.math.isFinite(raw_x)) raw_x else 0.0;
                        const ax = @abs(x);
                        energy += x * x;
                        sum_sqrt += @sqrt(ax);
                        peak_pow34 = @max(peak_pow34, scratch.abs_pow34[base + k]);
                    }
                }
            } else {
                for (start..end) |k| {
                    const raw_x = input.spectrum[k];
                    const x: f32 = if (std.math.isFinite(raw_x)) raw_x else 0.0;
                    const ax = @abs(x);
                    energy += x * x;
                    sum_sqrt += @sqrt(ax);
                    peak_pow34 = @max(peak_pow34, scratch.abs_pow34[k]);
                }
            }

            if (!std.math.isFinite(energy)) energy = std.math.floatMax(f32);
            if (!std.math.isFinite(sum_sqrt)) sum_sqrt = std.math.floatMax(f32);
            scratch.band_energy[idx] = energy;
            scratch.band_sum_sqrt[idx] = sum_sqrt;
            const min_sf = quant_tables.minScalefactorForPeakPow34(peak_pow34);
            scratch.band_min_sf[idx] = min_sf;

            const raw_thr = input.thresholds[idx] * threshold_scale;
            const thr: f32 = if (std.math.isFinite(raw_thr)) @max(raw_thr, 1e-12) else 1e-12;
            // If the band's entire energy is below the masking threshold (or negligible),
            // zeroing the band is perceptually transparent and saves bits.
            if (energy <= thr * 0.92 or peak_pow34 <= 1e-6) {
                scratch.band_active[idx] = false;
                scratch.base_sf[idx] = 255;
            } else {
                scratch.band_active[idx] = true;
                any_active = true;

                // Analytical AAC companded quantization noise inversion:
                // E_noise ≈ (4/27) * g^(3/2) * sum(|X|^0.5)  (with slight margin for deadzone).
                const denom = @max(0.14815 * sum_sqrt, 1e-12);
                const g_target = std.math.pow(f32, thr / denom, 2.0 / 3.0);
                const sf_raw = 100.0 + 4.0 * @log2(@max(g_target, 1e-12));
                const sf_est: i32 = if (std.math.isFinite(sf_raw))
                    @intFromFloat(std.math.clamp(@round(sf_raw), @as(f32, @floatFromInt(min_sf)), 255.0))
                else if (sf_raw > 0.0)
                    255
                else
                    @as(i32, min_sf);

                // Quick local refinement (up to 4 steps) against exact quantized noise energy
                // so the seed matches the masking threshold closely before global rate search.
                var best_sf: u8 = @intCast(sf_est);
                var err = bandDistortion(input.spectrum, scratch, is_short, win_base, g_len, start, end, best_sf);
                var step: usize = 0;
                while (step < 5) : (step += 1) {
                    if (err > thr and best_sf > min_sf) {
                        const cand = best_sf - 1;
                        const cand_err = bandDistortion(input.spectrum, scratch, is_short, win_base, g_len, start, end, cand);
                        best_sf = cand;
                        err = cand_err;
                        if (err <= thr) break;
                    } else if (err < thr * 0.72 and best_sf < 255) {
                        const cand = best_sf + 1;
                        const cand_err = bandDistortion(input.spectrum, scratch, is_short, win_base, g_len, start, end, cand);
                        if (cand_err <= thr) {
                            best_sf = cand;
                            err = cand_err;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                scratch.base_sf[idx] = best_sf;
            }
        }
        win_base += g_len;
    }

    if (!any_active) {
        ch.max_sfb = 0;
        ch.global_gain = 104;
        @memset(&ch.quantized, 0);
        // Preserve any IS bands only if present (otherwise empty channel).
        for (0..num_groups * max_sfb) |i| {
            if (ch.codebooks[i] != 14 and ch.codebooks[i] != 15) {
                ch.codebooks[i] = 0;
                ch.scalefactors[i] = 104;
            }
        }
        return false;
    }

    // Joint Viterbi scalefactor RD trellis across active bands:
    // balances spectral Huffman bits, differential scalefactor bits, and perceptual
    // distortion so codebook jumps and sawtooth scalefactor deltas are smoothed away.
    smoothBaseScalefactors(input, scratch, is_short, &group_lens, num_groups, threshold_scale);
    return true;
}

/// Evaluates quantized distortion and best single-band spectral Huffman bit cost for a
/// `(group, band)` at scalefactor `sf`, using zero heap allocations.
fn evalBandRateDistortion(
    spectrum: *const [1024]f32,
    scratch: *const ChannelQuantScratch,
    is_short: bool,
    win_base: usize,
    g_len: usize,
    start: usize,
    end: usize,
    sf: u8,
) struct { dist: f32, spec_bits: u32 } {
    var q_buf: [256]i16 = undefined;
    var count: usize = 0;
    var dist: f32 = 0.0;
    var max_abs: u32 = 0;

    if (is_short) {
        for (0..g_len) |w| {
            const base = (win_base + w) * 128;
            for (start..end) |k| {
                const q = quant_tables.quantizeLine(scratch.abs_pow34[base + k], scratch.is_neg[base + k], sf);
                q_buf[count] = q;
                count += 1;
                const aq: u32 = @abs(q);
                if (aq > max_abs) max_abs = aq;
                const d = spectrum[base + k] - quant_tables.dequantizeLine(q, sf);
                dist += d * d;
            }
        }
    } else {
        for (start..end) |k| {
            const q = quant_tables.quantizeLine(scratch.abs_pow34[k], scratch.is_neg[k], sf);
            q_buf[count] = q;
            count += 1;
            const aq: u32 = @abs(q);
            if (aq > max_abs) max_abs = aq;
            const d = spectrum[k] - quant_tables.dequantizeLine(q, sf);
            dist += d * d;
        }
    }

    if (max_abs == 0) {
        return .{ .dist = dist, .spec_bits = 0 };
    }

    const min_cb = huffman.minCodebookForMaxAbs(max_abs);
    const max_try: u4 = @min(@as(u4, 11), min_cb + 2);
    var best_bits: u32 = 0x1FFF_FFFF;
    var cb: u4 = min_cb;
    while (cb <= max_try) : (cb += 1) {
        if (huffman.spectralBandBits(cb, q_buf[0..count])) |b| {
            if (b < best_bits) best_bits = b;
        }
        if (cb == 11) break;
    }
    return .{ .dist = dist, .spec_bits = best_bits };
}

/// 5-state Viterbi trellis over per-band scalefactor candidates `base_sf + {-2, -1, 0, +1, +2}`.
/// Jointly minimizes `spectral_bits + scalefactor_delta_bits + perceptual_distortion_cost`.
fn smoothBaseScalefactors(
    input: ChannelQuantInput,
    scratch: *ChannelQuantScratch,
    is_short: bool,
    group_lens: *const [frame.max_short_windows]u8,
    num_groups: usize,
    threshold_scale: f32,
) void {
    const max_sfb: usize = input.max_sfb;
    const offsets = [_]i32{ -2, -1, 0, 1, 2 };
    const num_states = offsets.len;

    var active_idx: [max_grouped_sfb]usize = undefined;
    var active_win_base: [max_grouped_sfb]usize = undefined;
    var active_g_len: [max_grouped_sfb]usize = undefined;
    var n_active: usize = 0;

    var win_base: usize = 0;
    for (0..num_groups) |g| {
        const g_len: usize = if (is_short) group_lens[g] else 1;
        for (0..max_sfb) |b| {
            const idx = g * max_sfb + b;
            if (!scratch.band_active[idx]) continue;
            active_idx[n_active] = idx;
            active_win_base[n_active] = win_base;
            active_g_len[n_active] = g_len;
            n_active += 1;
        }
        win_base += g_len;
    }
    if (n_active < 2) return;

    var cand_sf: [max_grouped_sfb][num_states]u8 = undefined;
    var dp_prev: [num_states]f32 = @splat(0.0);
    var dp_curr: [num_states]f32 = @splat(0.0);
    var backptr: [max_grouped_sfb][num_states]u8 = undefined;

    for (0..n_active) |a| {
        const idx = active_idx[a];
        const b = idx % max_sfb;
        const start: usize = input.swb_offsets[b];
        const end: usize = input.swb_offsets[b + 1];
        const min_sf: i32 = scratch.band_min_sf[idx];
        const base_sf: i32 = scratch.base_sf[idx];
        const thr = @max(input.thresholds[idx] * threshold_scale, 1e-12);
        const n_lines: f32 = @floatFromInt(scratch.band_lines[idx]);
        // Exact Gaussian RD slope: 0.5 * N / ln(2) bits per nat of distortion.
        const rd_slope: f32 = 0.7213475 * n_lines;

        var node_cost: [num_states]f32 = undefined;
        for (0..num_states) |k| {
            const sf_u8: u8 = @intCast(std.math.clamp(base_sf + offsets[k], min_sf, 255));
            cand_sf[a][k] = sf_u8;

            const rd = evalBandRateDistortion(
                input.spectrum,
                scratch,
                is_short,
                active_win_base[a],
                active_g_len[a],
                start,
                end,
                sf_u8,
            );
            const ratio = @max(rd.dist, 1e-12) / thr;
            const dist_pen: f32 = if (ratio > 1.0)
                1.60 * rd_slope * @log(ratio)
            else
                0.35 * rd_slope * @log(ratio);
            node_cost[k] = @as(f32, @floatFromInt(rd.spec_bits)) + dist_pen;
        }

        if (a == 0) {
            dp_prev = node_cost;
            for (0..num_states) |k| backptr[0][k] = @intCast(k);
        } else {
            for (0..num_states) |k| {
                const cur_sf: i32 = cand_sf[a][k];
                var best_cost: f32 = 1e30;
                var best_p: u8 = 2;
                for (0..num_states) |p| {
                    const prev_sf: i32 = cand_sf[a - 1][p];
                    const diff = cur_sf - prev_sf;
                    const sf_bits: f32 = if (diff >= -60 and diff <= 60)
                        @floatFromInt(huffman.scalefactorDeltaBits(diff))
                    else
                        1000.0;
                    const total = dp_prev[p] + sf_bits + node_cost[k];
                    if (total < best_cost) {
                        best_cost = total;
                        best_p = @intCast(p);
                    }
                }
                dp_curr[k] = best_cost;
                backptr[a][k] = best_p;
            }
            dp_prev = dp_curr;
        }
    }

    var best_last: usize = 2;
    var best_total: f32 = dp_prev[best_last];
    for (0..num_states) |k| {
        if (dp_prev[k] < best_total) {
            best_total = dp_prev[k];
            best_last = k;
        }
    }

    var state: usize = best_last;
    var a: usize = n_active;
    while (a > 0) {
        a -= 1;
        scratch.base_sf[active_idx[a]] = cand_sf[a][state];
        state = backptr[a][state];
    }
}

/// Computes exact squared quantization distortion for a single (group, band) at scalefactor `sf`.
fn bandDistortion(
    spectrum: *const [1024]f32,
    scratch: *const ChannelQuantScratch,
    is_short: bool,
    win_base: usize,
    g_len: usize,
    start: usize,
    end: usize,
    sf: u8,
) f32 {
    var dist: f32 = 0.0;
    if (is_short) {
        for (0..g_len) |w| {
            const base = (win_base + w) * 128;
            for (start..end) |k| {
                const q = quant_tables.quantizeLine(scratch.abs_pow34[base + k], scratch.is_neg[base + k], sf);
                const recon = quant_tables.dequantizeLine(q, sf);
                const d = spectrum[base + k] - recon;
                dist += d * d;
            }
        }
    } else {
        for (start..end) |k| {
            const q = quant_tables.quantizeLine(scratch.abs_pow34[k], scratch.is_neg[k], sf);
            const recon = quant_tables.dequantizeLine(q, sf);
            const d = spectrum[k] - recon;
            dist += d * d;
        }
    }
    return dist;
}

/// Quantizes `ch` at global offset `delta_sf` applied to `scratch.base_sf`,
/// enforces ISO `[-60, +60]` scalefactor delta constraints, optimizes Huffman
/// sections via DP, and returns exact channel stream bit count (excluding `ics_info`
/// if `include_ics_info == false`).
pub fn quantizeChannelAtOffset(
    ch: *frame.ChannelStream,
    input: ChannelQuantInput,
    scratch: *const ChannelQuantScratch,
    delta_sf: i32,
    include_ics_info: bool,
) u32 {
    const is_short = ch.isShort();
    const max_sfb: usize = input.max_sfb;
    ch.max_sfb = input.max_sfb;

    var group_lens: [frame.max_short_windows]u8 = @splat(1);
    const num_groups: usize = if (is_short)
        frame.decodeGroupLengths(ch.scale_factor_grouping, &group_lens)
    else
        1;

    @memset(&ch.quantized, 0);

    // 1. Compute legal target scalefactors for all active bands BEFORE quantizing.
    //    Forward + backward passes strictly raise overly-low bands so EVERY consecutive
    //    pair satisfies `|sf[i] - sf[i-1]| <= 60` while NEVER dropping below `band_min_sf`.
    var active_indices: [max_grouped_sfb]usize = undefined;
    var active_sfs: [max_grouped_sfb]i32 = undefined;
    var active_count: usize = 0;

    for (0..num_groups) |g| {
        for (0..max_sfb) |b| {
            const idx = g * max_sfb + b;
            const existing_cb = ch.codebooks[idx];
            if (existing_cb == 14 or existing_cb == 15) continue;
            if (!scratch.band_active[idx]) continue;

            const min_sf: i32 = scratch.band_min_sf[idx];
            const sf = std.math.clamp(@as(i32, scratch.base_sf[idx]) + delta_sf, min_sf, 255);
            active_indices[active_count] = idx;
            active_sfs[active_count] = sf;
            active_count += 1;
        }
    }

    if (active_count > 1) {
        // Backward pass: lift earlier bands so we never clamp a later loud band below its `min_sf`.
        var i: usize = active_count - 1;
        while (i > 0) : (i -= 1) {
            if (active_sfs[i - 1] < active_sfs[i] - 60) {
                active_sfs[i - 1] = active_sfs[i] - 60;
            }
        }
        // Forward pass: lift later quiet bands within 60 of an earlier loud band.
        for (1..active_count) |j| {
            if (active_sfs[j] < active_sfs[j - 1] - 60) {
                active_sfs[j] = active_sfs[j - 1] - 60;
            }
        }
    }

    // Write target scalefactors back into a lookup array for quantization.
    var planned_sf: [max_grouped_sfb]u8 = @splat(104);
    var is_planned: [max_grouped_sfb]bool = @splat(false);
    for (0..active_count) |k| {
        planned_sf[active_indices[k]] = @intCast(std.math.clamp(active_sfs[k], 0, 255));
        is_planned[active_indices[k]] = true;
    }

    // 2. Quantize bands using the guaranteed-legal scalefactors.
    //    Re-run the 2-pass delta check if any band quantized completely to zero,
    //    because dropping an intermediate band could widen the gap between its neighbors.
    var nonzero_indices: [max_grouped_sfb]usize = undefined;
    var nonzero_sfs: [max_grouped_sfb]i32 = undefined;
    var nonzero_count: usize = 0;

    var win_base: usize = 0;
    for (0..num_groups) |g| {
        const g_len: usize = if (is_short) group_lens[g] else 1;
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

            var any_nonzero = false;
            var max_abs_q: i32 = 0;
            var band_dist: f32 = 0.0;
            if (is_short) {
                for (0..g_len) |w| {
                    const base = (win_base + w) * 128;
                    for (start..end) |k| {
                        const q = quant_tables.quantizeLine(scratch.abs_pow34[base + k], scratch.is_neg[base + k], sf_u8);
                        ch.quantized[base + k] = q;
                        if (q != 0) {
                            any_nonzero = true;
                            const aq: i32 = @abs(q);
                            if (aq > max_abs_q) max_abs_q = aq;
                        }
                        const d = input.spectrum[base + k] - quant_tables.dequantizeLine(q, sf_u8);
                        band_dist += d * d;
                    }
                }
            } else {
                for (start..end) |k| {
                    const q = quant_tables.quantizeLine(scratch.abs_pow34[k], scratch.is_neg[k], sf_u8);
                    ch.quantized[k] = q;
                    if (q != 0) {
                        any_nonzero = true;
                        const aq: i32 = @abs(q);
                        if (aq > max_abs_q) max_abs_q = aq;
                    }
                    const d = input.spectrum[k] - quant_tables.dequantizeLine(q, sf_u8);
                    band_dist += d * d;
                }
            }

            // Marginal-band zeroing: if a band only produces sparse ±1 lines whose
            // quantized distortion is >= 95% of the band's total energy (< 0.22 dB SNR),
            // zeroing saves spectral + scalefactor + section bits without creating HF holes.
            if (any_nonzero and max_abs_q <= 1 and band_dist >= 0.95 * scratch.band_energy[idx]) {
                if (is_short) {
                    for (0..g_len) |w| {
                        const base = (win_base + w) * 128;
                        @memset(ch.quantized[base + start .. base + end], 0);
                    }
                } else {
                    @memset(ch.quantized[start..end], 0);
                }
                any_nonzero = false;
            }

            if (any_nonzero) {
                ch.scalefactors[idx] = sf_u8;
                ch.codebooks[idx] = 1; // placeholder; overwritten by section DP
                nonzero_indices[nonzero_count] = idx;
                nonzero_sfs[nonzero_count] = sf_u8;
                nonzero_count += 1;
            } else {
                ch.codebooks[idx] = 0;
            }
        }
        win_base += g_len;
    }

    // Fixed-point compaction + backward/forward lifting + requantization loop:
    // If zeroed intermediate bands created a >60 jump between surviving non-zero bands,
    // lift the lower neighbor and re-quantize lifted bands. Lifting a band can zero it out,
    // making its neighbors newly adjacent, so iterate until a pass zeros no further bands
    // (converges in <= initial nonzero_count iterations).
    while (nonzero_count > 1) {
        var needs_requant = false;
        var orig_sfs: [max_grouped_sfb]i32 = undefined;
        @memcpy(orig_sfs[0..nonzero_count], nonzero_sfs[0..nonzero_count]);

        var i: usize = nonzero_count - 1;
        while (i > 0) : (i -= 1) {
            if (nonzero_sfs[i - 1] < nonzero_sfs[i] - 60) {
                nonzero_sfs[i - 1] = nonzero_sfs[i] - 60;
                needs_requant = true;
            }
        }
        for (1..nonzero_count) |j| {
            if (nonzero_sfs[j] < nonzero_sfs[j - 1] - 60) {
                nonzero_sfs[j] = nonzero_sfs[j - 1] - 60;
                needs_requant = true;
            }
        }

        if (!needs_requant) break;

        var new_nonzero_count: usize = 0;
        var any_zeroed = false;

        for (0..nonzero_count) |k| {
            const idx = nonzero_indices[k];
            if (nonzero_sfs[k] == orig_sfs[k]) {
                nonzero_indices[new_nonzero_count] = idx;
                nonzero_sfs[new_nonzero_count] = nonzero_sfs[k];
                new_nonzero_count += 1;
                continue;
            }

            const g = idx / max_sfb;
            const b = idx % max_sfb;
            const sf_u8: u8 = @intCast(std.math.clamp(nonzero_sfs[k], 0, 255));
            ch.scalefactors[idx] = sf_u8;

            var wb: usize = 0;
            for (0..g) |gg| wb += if (is_short) group_lens[gg] else 1;
            const g_len: usize = if (is_short) group_lens[g] else 1;
            const start: usize = input.swb_offsets[b];
            const end: usize = input.swb_offsets[b + 1];

            var any_nz = false;
            if (is_short) {
                for (0..g_len) |w| {
                    const base = (wb + w) * 128;
                    for (start..end) |line| {
                        const q = quant_tables.quantizeLine(scratch.abs_pow34[base + line], scratch.is_neg[base + line], sf_u8);
                        ch.quantized[base + line] = q;
                        if (q != 0) any_nz = true;
                    }
                }
            } else {
                for (start..end) |line| {
                    const q = quant_tables.quantizeLine(scratch.abs_pow34[line], scratch.is_neg[line], sf_u8);
                    ch.quantized[line] = q;
                    if (q != 0) any_nz = true;
                }
            }

            if (any_nz) {
                nonzero_indices[new_nonzero_count] = idx;
                nonzero_sfs[new_nonzero_count] = sf_u8;
                new_nonzero_count += 1;
            } else {
                ch.codebooks[idx] = 0;
                any_zeroed = true;
            }
        }

        nonzero_count = new_nonzero_count;
        if (!any_zeroed) break;
    }

    // Set `global_gain` to the first surviving non-zero band's scalefactor.
    var first_sf: ?u8 = null;
    for (0..num_groups * max_sfb) |idx| {
        const cb = ch.codebooks[idx];
        if (cb != 0 and cb != 14 and cb != 15) {
            first_sf = ch.scalefactors[idx];
            break;
        }
    }
    ch.global_gain = first_sf orelse 104;

    // Remember which bands genuinely had non-zero lines BEFORE section DP.
    var had_nonzero: [max_grouped_sfb]bool = @splat(false);
    for (0..num_groups * max_sfb) |idx| {
        const cb = ch.codebooks[idx];
        had_nonzero[idx] = (cb != 0 and cb != 14 and cb != 15);
    }

    // Run exact section + codebook DP.
    _ = sections.optimizeChannelSections(ch, input.swb_offsets);

    // Sync scalefactors ONLY for zero-coefficient bands that DP merged into a non-zero
    // section (setting their sf == prev_sf costs 1 bit and has zero effect on decoded audio).
    syncMergedZeroScalefactors(ch, &had_nonzero, num_groups);

    return frame.countChannelStreamBits(ch, input.swb_offsets, include_ics_info);
}

/// Sets `scalefactors[idx] = prev_sf` for zero-energy bands merged into a non-zero
/// Huffman section (costs 1 bit, keeps decoded values identically zero, preserves `prev_sf`).
fn syncMergedZeroScalefactors(
    ch: *frame.ChannelStream,
    had_nonzero: *const [max_grouped_sfb]bool,
    num_groups: usize,
) void {
    const bands: usize = ch.max_sfb;
    var prev_sf: u8 = ch.global_gain;
    for (0..num_groups) |g| {
        for (0..bands) |b| {
            const idx = g * bands + b;
            const cb = ch.codebooks[idx];
            if (cb == 0 or cb == 14 or cb == 15) {
                ch.scalefactors[idx] = prev_sf;
                continue;
            }
            if (!had_nonzero[idx]) {
                // Zero-line band merged into a non-zero codebook: keep delta == 0!
                ch.scalefactors[idx] = prev_sf;
            } else {
                prev_sf = ch.scalefactors[idx];
            }
        }
    }
}

/// Solves a single channel (SCE/LFE) or a set of channels jointly to meet
/// `target_bits` (for CBR/ABR/CVBR) or `delta_sf = 0` capped by `max_bits` (for TVBR).
///
/// Uses a fast bracketed binary search over integer global `delta_sf` so all
/// channels in a frame share a uniform perceptual SNR shift!
pub fn quantizeChannelsJoint(
    channels: []*frame.ChannelStream,
    inputs: []const ChannelQuantInput,
    scratches: []ChannelQuantScratch,
    include_ics_info: []const bool,
    fixed_overhead_bits: u32,
    threshold_scale: f32,
    target_bits: ?u32,
    max_bits: u32,
) u32 {
    std.debug.assert(channels.len == inputs.len);
    std.debug.assert(channels.len == scratches.len);
    std.debug.assert(channels.len == include_ics_info.len);

    var any_active = false;
    for (channels, inputs, scratches) |ch, inp, *sc| {
        if (prepareChannel(ch, inp, sc, threshold_scale)) {
            any_active = true;
        }
    }
    if (!any_active) {
        var total = fixed_overhead_bits;
        for (channels, inputs, include_ics_info) |ch, inp, inc| {
            total += frame.countChannelStreamBits(ch, inp.swb_offsets, inc);
        }
        return total;
    }

    const evalAt = struct {
        fn eval(
            chs: []*frame.ChannelStream,
            inps: []const ChannelQuantInput,
            scs: []const ChannelQuantScratch,
            incs: []const bool,
            overhead: u32,
            delta: i32,
        ) u32 {
            var bits: u32 = overhead;
            for (chs, inps, scs, incs) |ch, inp, *sc, inc| {
                bits += quantizeChannelAtOffset(ch, inp, sc, delta, inc);
            }
            return bits;
        }
    }.eval;

    // 1. TVBR mode (`target_bits == null`): evaluate at `delta = 0`, only coarsen if > `max_bits`.
    if (target_bits == null) {
        const bits0 = evalAt(channels, inputs, scratches, include_ics_info, fixed_overhead_bits, 0);
        if (bits0 <= max_bits) {
            return bits0;
        }
        // Exceeded hard AAC frame cap: binary search `delta > 0` up to 255 to fit `<= max_bits`.
        var lo: i32 = 0;
        var hi: i32 = 255;
        while (lo + 1 < hi) {
            const mid = @divFloor(lo + hi, 2);
            const b = evalAt(channels, inputs, scratches, include_ics_info, fixed_overhead_bits, mid);
            if (b <= max_bits) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        const capped_bits = evalAt(channels, inputs, scratches, include_ics_info, fixed_overhead_bits, hi);
        if (capped_bits > max_bits) {
            return enforceMaxBitsFallback(channels, inputs, include_ics_info, fixed_overhead_bits, max_bits);
        }
        return capped_bits;
    }

    // 2. Bitrate-targeted mode (`CBR` / `ABR` / `CVBR`):
    // Find the smallest `delta_sf` (finest quantization) whose bit count fits within `goal`.
    const goal = @min(target_bits.?, max_bits);

    // Evaluate at `delta = 0` first to pick search direction quickly.
    const bits0 = evalAt(channels, inputs, scratches, include_ics_info, fixed_overhead_bits, 0);

    var lo: i32 = -64;
    var hi: i32 = 255;

    if (bits0 <= goal) {
        // Under budget: search negative `delta` (finer quality) down to `-64` (or until bits > goal).
        hi = 0;
        lo = -8;
        while (lo > -64) {
            const b = evalAt(channels, inputs, scratches, include_ics_info, fixed_overhead_bits, lo);
            if (b > goal) break;
            hi = lo;
            lo *= 2;
        }
        if (lo <= -64) lo = -64;
    } else {
        // Over budget: search positive `delta` (coarser quantization) up to `255`.
        lo = 0;
        hi = 8;
        while (hi < 255) {
            const b = evalAt(channels, inputs, scratches, include_ics_info, fixed_overhead_bits, hi);
            if (b <= goal) break;
            lo = hi;
            hi = @min(hi * 2, 255);
        }
    }

    // Binary search invariant: `hi` is feasible (`<= goal` if possible), `lo` is finer (`> goal`).
    while (lo + 1 < hi) {
        const mid = @divFloor(lo + hi, 2);
        const b = evalAt(channels, inputs, scratches, include_ics_info, fixed_overhead_bits, mid);
        if (b <= goal) {
            hi = mid;
        } else {
            lo = mid;
        }
    }

    // Check if `lo` fits within `max_bits` and is closer to `goal` (allowed slight overshoot within reservoir).
    var chosen = hi;
    var final_bits = evalAt(channels, inputs, scratches, include_ics_info, fixed_overhead_bits, chosen);
    if (final_bits > max_bits and chosen < 255) {
        // Safety fallback to strictly enforce hard ISO frame bit cap.
        var cap_hi: i32 = 255;
        var cap_lo: i32 = chosen;
        while (cap_lo + 1 < cap_hi) {
            const mid = @divFloor(cap_lo + cap_hi, 2);
            const b = evalAt(channels, inputs, scratches, include_ics_info, fixed_overhead_bits, mid);
            if (b <= max_bits) {
                cap_hi = mid;
            } else {
                cap_lo = mid;
            }
        }
        chosen = cap_hi;
        final_bits = evalAt(channels, inputs, scratches, include_ics_info, fixed_overhead_bits, chosen);
    }

    if (final_bits > max_bits) {
        return enforceMaxBitsFallback(channels, inputs, include_ics_info, fixed_overhead_bits, max_bits);
    }

    // One-step perceptual polish: if `chosen - 1` is still within `max_bits` and within 3% of `goal`,
    // prefer the finer quantization to avoid wasting reservoir slack.
    if (chosen > -64 and final_bits < goal) {
        const finer_bits = evalAt(channels, inputs, scratches, include_ics_info, fixed_overhead_bits, chosen - 1);
        if (finer_bits <= max_bits and finer_bits <= goal + goal / 32) {
            return finer_bits;
        }
        // Restore `chosen`
        final_bits = evalAt(channels, inputs, scratches, include_ics_info, fixed_overhead_bits, chosen);
    }

    return final_bits;
}

/// Deterministic hard-cap fallback: when even `delta_sf = 255` exceeds `max_bits`,
/// progressively zeros the highest active scalefactor bands (from the end of bitstream
/// scan order so earlier differential scalefactor/IS deltas remain strictly valid) until
/// total bits fit `<= max_bits` or all bands are zero.
fn enforceMaxBitsFallback(
    channels: []*frame.ChannelStream,
    inputs: []const ChannelQuantInput,
    include_ics_info: []const bool,
    fixed_overhead_bits: u32,
    max_bits: u32,
) u32 {
    std.debug.assert(channels.len <= 8);
    var ch_bits: [8]u32 = @splat(0);
    var ch_num_groups: [8]usize = @splat(1);
    var ch_group_lens: [8][frame.max_short_windows]u8 = @splat(@splat(1));
    var ch_cursor: [8]usize = @splat(0);

    var total_bits: u32 = fixed_overhead_bits;
    for (channels, inputs, include_ics_info, 0..) |ch, inp, inc, c| {
        const is_short = ch.isShort();
        ch_num_groups[c] = if (is_short)
            frame.decodeGroupLengths(ch.scale_factor_grouping, &ch_group_lens[c])
        else
            1;
        ch_cursor[c] = ch_num_groups[c] * @as(usize, ch.max_sfb);
        ch_bits[c] = frame.countChannelStreamBits(ch, inp.swb_offsets, inc);
        total_bits += ch_bits[c];
    }

    while (total_bits > max_bits) {
        var best_c: ?usize = null;
        var best_bits: u32 = 0;
        for (0..channels.len) |c| {
            if (ch_cursor[c] == 0) continue;
            if (best_c == null or ch_bits[c] > best_bits) {
                best_c = c;
                best_bits = ch_bits[c];
            }
        }
        const c = best_c orelse break;
        const ch = channels[c];
        const inp = inputs[c];
        const is_short = ch.isShort();
        const bands: usize = ch.max_sfb;
        const num_groups = ch_num_groups[c];
        if (bands == 0) {
            ch_cursor[c] = 0;
            continue;
        }

        var zeroed_any = false;
        while (ch_cursor[c] > 0) {
            ch_cursor[c] -= 1;
            const idx = ch_cursor[c];
            const g = idx / bands;
            const b = idx % bands;
            const cb = ch.codebooks[idx];
            const start: usize = inp.swb_offsets[b];
            const end: usize = inp.swb_offsets[b + 1];

            var wb: usize = 0;
            for (0..g) |gg| wb += if (is_short) ch_group_lens[c][gg] else 1;
            const g_len: usize = if (is_short) ch_group_lens[c][g] else 1;

            var has_nz = (cb == 14 or cb == 15);
            if (is_short) {
                for (0..g_len) |w| {
                    const base = (wb + w) * 128;
                    for (ch.quantized[base + start .. base + end]) |v| {
                        if (v != 0) has_nz = true;
                    }
                    @memset(ch.quantized[base + start .. base + end], 0);
                }
            } else {
                for (ch.quantized[start..end]) |v| {
                    if (v != 0) has_nz = true;
                }
                @memset(ch.quantized[start..end], 0);
            }

            if (has_nz) {
                ch.codebooks[idx] = 0;
                ch.intensity_positions[idx] = 0;
                zeroed_any = true;
                break;
            }
        }

        if (!zeroed_any) continue;

        var had_nonzero: [max_grouped_sfb]bool = @splat(false);
        var first_sf: ?u8 = null;
        var wb: usize = 0;
        for (0..num_groups) |g| {
            const g_len: usize = if (is_short) ch_group_lens[c][g] else 1;
            for (0..bands) |b| {
                const idx = g * bands + b;
                const cb = ch.codebooks[idx];
                if (cb == 14 or cb == 15) continue;
                const start: usize = inp.swb_offsets[b];
                const end: usize = inp.swb_offsets[b + 1];
                var any_nz = false;
                if (is_short) {
                    for (0..g_len) |w| {
                        const base = (wb + w) * 128;
                        for (ch.quantized[base + start .. base + end]) |v| {
                            if (v != 0) {
                                any_nz = true;
                                break;
                            }
                        }
                        if (any_nz) break;
                    }
                } else {
                    for (ch.quantized[start..end]) |v| {
                        if (v != 0) {
                            any_nz = true;
                            break;
                        }
                    }
                }
                had_nonzero[idx] = any_nz;
                if (any_nz and first_sf == null) {
                    first_sf = ch.scalefactors[idx];
                }
            }
            wb += g_len;
        }

        ch.global_gain = first_sf orelse 104;
        _ = sections.optimizeChannelSections(ch, inp.swb_offsets);
        syncMergedZeroScalefactors(ch, &had_nonzero, num_groups);

        const new_bits = frame.countChannelStreamBits(ch, inp.swb_offsets, include_ics_info[c]);
        total_bits = total_bits - ch_bits[c] + new_bits;
        ch_bits[c] = new_bits;
    }

    return total_bits;
}

test "quantizeChannelsJoint hits bitrate budget and reconstructs high-SNR spectrum" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48000);

    var spec: [1024]f32 = @splat(0.0);
    // Synthetic multi-tone harmonic MDCT spectrum scaled to AAC PCM domain (32768)
    for (0..400) |k| {
        const kf: f32 = @floatFromInt(k);
        spec[k] = 18000.0 * @sin(kf * 0.13) / (1.0 + kf * 0.02);
    }

    var thresholds: [max_grouped_sfb]f32 = @splat(1.0);
    for (0..long_tbl.num_sfb) |b| {
        const start = long_tbl.offsets[b];
        const end = long_tbl.offsets[b + 1];
        var e: f32 = 0.0;
        for (spec[start..end]) |v| e += v * v;
        // 25 dB target SMR
        thresholds[b] = @max(e * 0.003, 1.0);
    }

    var ch: frame.ChannelStream = .{};
    var chs = [_]*frame.ChannelStream{&ch};
    const inps = [_]ChannelQuantInput{.{
        .spectrum = &spec,
        .thresholds = &thresholds,
        .swb_offsets = long_tbl.offsets,
        .max_sfb = 46,
    }};
    var scs = [_]ChannelQuantScratch{.{}};
    const incs = [_]bool{true};

    const measureSnr = struct {
        fn snr(spec_in: *const [1024]f32, ch_in: *const frame.ChannelStream, offsets: []const u16) f64 {
            var sig_e: f64 = 0.0;
            var err_e: f64 = 0.0;
            for (0..ch_in.max_sfb) |b| {
                const sf = ch_in.scalefactors[b];
                const cb = ch_in.codebooks[b];
                for (offsets[b]..offsets[b + 1]) |k| {
                    const orig: f64 = spec_in[k];
                    const recon: f64 = if (cb == 0) 0.0 else quant_tables.dequantizeLine(ch_in.quantized[k], sf);
                    sig_e += orig * orig;
                    err_e += (orig - recon) * (orig - recon);
                }
            }
            return 10.0 * @log10(sig_e / @max(err_e, 1e-12));
        }
    }.snr;

    // 1. Target 1365 bits (~64 kbps mono @ 48 kHz) over 400 dense bins (~3.1 bits/bin)
    const bits_64 = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, 1365, 6144);
    try std.testing.expect(bits_64 <= 1450 and bits_64 >= 900);
    const snr_64 = measureSnr(&spec, &ch, long_tbl.offsets);
    try std.testing.expect(snr_64 > 14.0);

    // 2. Target 2730 bits (~128 kbps mono @ 48 kHz): strictly higher SNR
    const bits_128 = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, 2730, 6144);
    try std.testing.expect(bits_128 <= 2850 and bits_128 > bits_64);
    const snr_128 = measureSnr(&spec, &ch, long_tbl.offsets);
    try std.testing.expect(snr_128 > snr_64 + 8.0);
    try std.testing.expect(snr_128 > 25.0);

    // 3. TVBR mode (`target_bits = null`) meets 25 dB masking threshold directly
    const bits_vbr = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, null, 6144);
    try std.testing.expect(bits_vbr <= 6144);
    const snr_vbr = measureSnr(&spec, &ch, long_tbl.offsets);
    try std.testing.expect(snr_vbr > 24.5);
}

test "quantizeChannelAtOffset fixed-point loop maintains |delta| <= 60 when lifted bridge band zeros out" {
    const sfb = @import("../tables/sfb.zig");
    const bit_writer = @import("../bitstream/writer.zig");
    const long_tbl = sfb.longTableForRate(48000);

    var spec: [1024]f32 = @splat(0.0);
    // Band 0 (0..4): survives both sf=40 and lifted sf=100.
    for (0..4) |k| spec[k] = 3.0;
    // Band 1 (4..8): bridge band, nonzero at sf=75 (q=9) but zeros out when lifted to sf=100.
    for (4..8) |k| spec[k] = 0.25;
    // Band 2 (8..12): zeros out in initial quantization at sf=135, creating a >60 jump from band 1 to band 3.
    for (8..12) |k| spec[k] = 0.01;
    // Band 3 (12..16): loud band staying nonzero at sf=160 (q=4).
    for (12..16) |k| spec[k] = 200_000.0;

    var scratch: ChannelQuantScratch = .{};
    for (0..16) |k| {
        scratch.is_neg[k] = false;
        scratch.abs_pow34[k] = quant_tables.pow34(spec[k]);
    }
    const base_sfs = [_]i16{ 40, 75, 135, 160 };
    for (0..4) |b| {
        const start = long_tbl.offsets[b];
        const end = long_tbl.offsets[b + 1];
        var e: f32 = 0.0;
        var peak: f32 = 0.0;
        for (start..end) |k| {
            e += spec[k] * spec[k];
            peak = @max(peak, scratch.abs_pow34[k]);
        }
        scratch.band_energy[b] = e;
        scratch.band_min_sf[b] = quant_tables.minScalefactorForPeakPow34(peak);
        scratch.base_sf[b] = base_sfs[b];
        scratch.band_active[b] = true;
        scratch.band_lines[b] = @intCast(end - start);
    }

    var thresholds: [max_grouped_sfb]f32 = @splat(1.0);
    const inp: ChannelQuantInput = .{
        .spectrum = &spec,
        .thresholds = &thresholds,
        .swb_offsets = long_tbl.offsets,
        .max_sfb = 4,
    };

    var ch: frame.ChannelStream = .{};
    const bits = quantizeChannelAtOffset(&ch, inp, &scratch, 0, true);
    try std.testing.expect(bits > 0);

    // Bridge band 1 must have zeroed out when lifted, and all surviving active bands must obey |delta| <= 60.
    try std.testing.expectEqual(@as(i16, 0), ch.quantized[4]);
    var prev_sf: i32 = ch.global_gain;
    var active_count: usize = 0;
    for (0..ch.max_sfb) |b| {
        const cb = ch.codebooks[b];
        if (cb == 0 or cb == 14 or cb == 15) continue;
        const sf: i32 = ch.scalefactors[b];
        const delta = sf - prev_sf;
        try std.testing.expect(delta >= -60 and delta <= 60);
        prev_sf = sf;
        active_count += 1;
    }
    try std.testing.expect(active_count >= 2);

    // Must serialize cleanly via BitWriter without asserting or reading OOB.
    var buf: [256]u8 = undefined;
    var bw = bit_writer.BitWriter.init(&buf);
    try frame.writeChannelStream(&bw, &ch, long_tbl.offsets, true);
    try std.testing.expectEqual(@as(usize, bits), bw.totalBitsWritten());
}

test "quantizeChannelsJoint enforces tight max_bits cap on extreme high-energy spectra" {
    const sfb = @import("../tables/sfb.zig");
    const bit_writer = @import("../bitstream/writer.zig");
    const long_tbl = sfb.longTableForRate(48000);

    var spec: [1024]f32 = undefined;
    for (0..1024) |k| {
        const sign: f32 = if ((k & 1) == 0) 1.0 else -1.0;
        spec[k] = sign * 5.0e12;
    }
    var thresholds: [max_grouped_sfb]f32 = @splat(1.0);

    const inps = [_]ChannelQuantInput{.{
        .spectrum = &spec,
        .thresholds = &thresholds,
        .swb_offsets = long_tbl.offsets,
        .max_sfb = 46,
    }};
    const incs = [_]bool{true};
    const tight_cap: u32 = 300;

    // 1. TVBR mode (`target_bits == null`)
    {
        var ch: frame.ChannelStream = .{};
        var chs = [_]*frame.ChannelStream{&ch};
        var scs = [_]ChannelQuantScratch{.{}};
        const bits = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, null, tight_cap);
        try std.testing.expect(bits <= tight_cap);
        var buf: [256]u8 = undefined;
        var bw = bit_writer.BitWriter.init(&buf);
        try frame.writeChannelStream(&bw, &ch, long_tbl.offsets, true);
        try std.testing.expectEqual(@as(usize, bits - 10), bw.totalBitsWritten());
    }

    // 2. CBR/ABR mode (`target_bits != null`)
    {
        var ch: frame.ChannelStream = .{};
        var chs = [_]*frame.ChannelStream{&ch};
        var scs = [_]ChannelQuantScratch{.{}};
        const bits = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, 250, tight_cap);
        try std.testing.expect(bits <= tight_cap);
        var buf: [256]u8 = undefined;
        var bw = bit_writer.BitWriter.init(&buf);
        try frame.writeChannelStream(&bw, &ch, long_tbl.offsets, true);
        try std.testing.expectEqual(@as(usize, bits - 10), bw.totalBitsWritten());
    }
}
