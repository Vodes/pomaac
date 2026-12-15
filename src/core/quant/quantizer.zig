//! Zero-allocation AAC-LC psychoacoustic quantizer, perceptual scalefactor shaper,
//! and joint inner/outer rate-distortion loop.

const std = @import("std");
const quant_tables = @import("../tables/quant.zig");
const huffman = @import("../tables/huffman.zig");
const frame = @import("../bitstream/frame.zig");
const sections = @import("sections.zig");
const simd = @import("../simd/ops.zig");

pub const max_grouped_sfb = frame.max_grouped_sfb;

/// Pre-allocated per-channel quantization scratch (lives inside `Workspace`).
pub const ChannelQuantScratch = struct {
    /// Precomputed `|X[k]|^(3/4)` for every spectral line.
    abs_pow34: [1024]f32 = @splat(0.0),
    /// Sign mask: `-1` if `X[k] < 0`, `0` otherwise (enables branchless SIMD negation).
    neg_mask: [1024]i16 = @splat(0),
    /// Per-(group, band) total spectral energy `sum(X[k]^2)`.
    band_energy: [max_grouped_sfb]f32 = @splat(0.0),
    /// Per-(group, band) minimum legal scalefactor preventing `|q| > 8191`.
    band_min_sf: [max_grouped_sfb]u8 = @splat(0),
    /// Per-(group, band) base psychoacoustic scalefactor before global offset.
    base_sf: [max_grouped_sfb]i16 = @splat(104),
    /// Per-(group, band) flag indicating whether band has unmasked energy above threshold.
    band_active: [max_grouped_sfb]bool = @splat(false),
    /// Per-(group, band) count of spectral lines in band (including group multiplier).
    band_lines: [max_grouped_sfb]u16 = @splat(0),
};

inline fn finiteOrZero(x: f32) f32 {
    return if (std.math.isFinite(x)) x else 0.0;
}

fn zeroBand(quantized: *[1024]i16, win_base: usize, g_len: usize, start: usize, end: usize) void {
    for (0..g_len) |w| {
        const base = (win_base + w) * 128;
        @memset(quantized[base + start .. base + end], 0);
    }
}

fn bandHasNonZero(quantized: *const [1024]i16, win_base: usize, g_len: usize, start: usize, end: usize) bool {
    for (0..g_len) |w| {
        const base = (win_base + w) * 128;
        for (quantized[base + start .. base + end]) |v| {
            if (v != 0) return true;
        }
    }
    return false;
}

inline fn quantizeVec(
    comptime N: usize,
    abs_p34: @Vector(N, f32),
    neg: @Vector(N, i16),
    inv_gain: f32,
) struct { q: @Vector(N, i16), mag: @Vector(N, i16) } {
    const F = @Vector(N, f32);
    const max_q: F = @splat(@as(f32, @floatFromInt(quant_tables.max_quant_val)));
    const scaled = @mulAdd(F, abs_p34, @as(F, @splat(inv_gain)), @as(F, @splat(quant_tables.quant_magic)));
    const clamped = @min(scaled, max_q);
    const mag_i32: @Vector(N, i32) = @intFromFloat(clamped);
    const mag: @Vector(N, i16) = @intCast(mag_i32);
    const q = (mag ^ neg) -% neg;
    return .{ .q = q, .mag = mag };
}

inline fn dequantDistortionVec(
    comptime N: usize,
    spec: @Vector(N, f32),
    mag: @Vector(N, i16),
    neg: @Vector(N, i16),
    gain: f32,
) @Vector(N, f32) {
    const F = @Vector(N, f32);
    const mag_arr: [N]i16 = mag;
    var p43_arr: [N]f32 = undefined;
    inline for (0..N) |j| {
        p43_arr[j] = quant_tables.pow43_table[@intCast(mag_arr[j])];
    }
    const p43: F = p43_arr;
    const signed_gain = @select(
        f32,
        neg < @as(@Vector(N, i16), @splat(0)),
        @as(F, @splat(-gain)),
        @as(F, @splat(gain)),
    );
    const d = @mulAdd(F, -p43, signed_gain, spec);
    return d * d;
}

fn requantizeBand(
    quantized: *[1024]i16,
    scratch: *const ChannelQuantScratch,
    win_base: usize,
    g_len: usize,
    start: usize,
    end: usize,
    sf: u8,
) bool {
    const inv_gain = quant_tables.inv_gain_pow34_table[sf];
    var max_mag8: @Vector(8, i16) = @splat(0);
    var max_mag4: @Vector(4, i16) = @splat(0);
    var any_nz = false;
    for (0..g_len) |w| {
        const base = (win_base + w) * 128;
        var k: usize = start;
        while (k + 8 <= end) : (k += 8) {
            const res = quantizeVec(8, scratch.abs_pow34[base + k ..][0..8].*, scratch.neg_mask[base + k ..][0..8].*, inv_gain);
            quantized[base + k ..][0..8].* = res.q;
            max_mag8 = @max(max_mag8, res.mag);
        }
        while (k + 4 <= end) : (k += 4) {
            const res = quantizeVec(4, scratch.abs_pow34[base + k ..][0..4].*, scratch.neg_mask[base + k ..][0..4].*, inv_gain);
            quantized[base + k ..][0..4].* = res.q;
            max_mag4 = @max(max_mag4, res.mag);
        }
        while (k < end) : (k += 1) {
            const q = quant_tables.quantizeLineWithInvGain(scratch.abs_pow34[base + k], scratch.neg_mask[base + k] < 0, inv_gain);
            quantized[base + k] = q;
            if (q != 0) any_nz = true;
        }
    }
    return any_nz or (@reduce(.Max, max_mag8) != 0) or (@reduce(.Max, max_mag4) != 0);
}

/// Enforces `|sfs[i] - sfs[i-1]| <= 60` by strictly lifting overly-low neighbors
/// so no band ever drops below its `band_min_sf`. Returns true if any entry changed.
fn enforceSfDeltaBounds(sfs: []i32) bool {
    if (sfs.len <= 1) return false;
    var changed = false;
    var i: usize = sfs.len - 1;
    while (i > 0) : (i -= 1) {
        if (sfs[i - 1] < sfs[i] - 60) {
            sfs[i - 1] = sfs[i] - 60;
            changed = true;
        }
    }
    for (1..sfs.len) |j| {
        if (sfs[j] < sfs[j - 1] - 60) {
            sfs[j] = sfs[j - 1] - 60;
            changed = true;
        }
    }
    return changed;
}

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
    fast: bool,
) bool {
    const max_sfb: usize = input.max_sfb;
    ch.max_sfb = input.max_sfb;

    const wg = ch.windowGroups();

    var any_active = false;
    var win_base: usize = 0;

    for (wg.slice(), 0..) |g_len_u8, g| {
        const g_len: usize = g_len_u8;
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

            var energy_v8: simd.F32x8 = @splat(0.0);
            var sqrt_v8: simd.F32x8 = @splat(0.0);
            var peak_v8: simd.F32x8 = @splat(0.0);
            var energy_v4: simd.F32x4 = @splat(0.0);
            var sqrt_v4: simd.F32x4 = @splat(0.0);
            var peak_v4: simd.F32x4 = @splat(0.0);
            var energy: f32 = 0.0;
            var sum_sqrt: f32 = 0.0;
            var peak_pow34: f32 = 0.0;
            const zero8: simd.F32x8 = @splat(0.0);
            const zero4: simd.F32x4 = @splat(0.0);

            for (0..g_len) |w| {
                const base = (win_base + w) * 128;
                var k: usize = start;
                while (k + 8 <= end) : (k += 8) {
                    const vx = simd.sanitizeFiniteVector(8, input.spectrum[base + k ..][0..8].*);
                    const ax = @abs(vx);
                    const s = @sqrt(ax);
                    const p34 = s * @sqrt(s);
                    scratch.neg_mask[base + k ..][0..8].* = @select(
                        i16,
                        vx < zero8,
                        @as(@Vector(8, i16), @splat(-1)),
                        @as(@Vector(8, i16), @splat(0)),
                    );
                    scratch.abs_pow34[base + k ..][0..8].* = p34;
                    energy_v8 = @mulAdd(simd.F32x8, vx, vx, energy_v8);
                    sqrt_v8 += s;
                    peak_v8 = @max(peak_v8, p34);
                }
                while (k + 4 <= end) : (k += 4) {
                    const vx = simd.sanitizeFiniteVector(4, input.spectrum[base + k ..][0..4].*);
                    const ax = @abs(vx);
                    const s = @sqrt(ax);
                    const p34 = s * @sqrt(s);
                    scratch.neg_mask[base + k ..][0..4].* = @select(
                        i16,
                        vx < zero4,
                        @as(@Vector(4, i16), @splat(-1)),
                        @as(@Vector(4, i16), @splat(0)),
                    );
                    scratch.abs_pow34[base + k ..][0..4].* = p34;
                    energy_v4 = @mulAdd(simd.F32x4, vx, vx, energy_v4);
                    sqrt_v4 += s;
                    peak_v4 = @max(peak_v4, p34);
                }
                while (k < end) : (k += 1) {
                    const x = finiteOrZero(input.spectrum[base + k]);
                    const ax = @abs(x);
                    const s = @sqrt(ax);
                    const p34 = s * @sqrt(s);
                    scratch.neg_mask[base + k] = if (x < 0.0) -1 else 0;
                    scratch.abs_pow34[base + k] = p34;
                    energy += x * x;
                    sum_sqrt += s;
                    peak_pow34 = @max(peak_pow34, p34);
                }
            }
            energy += @reduce(.Add, energy_v8) + @reduce(.Add, energy_v4);
            sum_sqrt += @reduce(.Add, sqrt_v8) + @reduce(.Add, sqrt_v4);
            peak_pow34 = @max(peak_pow34, @max(@reduce(.Max, peak_v8), @reduce(.Max, peak_v4)));

            if (!std.math.isFinite(energy)) energy = std.math.floatMax(f32);
            if (!std.math.isFinite(sum_sqrt)) sum_sqrt = std.math.floatMax(f32);
            scratch.band_energy[idx] = energy;
            const min_sf = quant_tables.minScalefactorForPeakPow34(peak_pow34);
            scratch.band_min_sf[idx] = min_sf;

            const raw_thr = input.thresholds[idx] * threshold_scale;
            const thr: f32 = if (std.math.isFinite(raw_thr)) @max(raw_thr, 1e-12) else 1e-12;
            // If the band's entire energy is below the masking threshold (or negligible),
            // zeroing the band is perceptually transparent and saves bits.
            if (energy <= thr * 0.65 or peak_pow34 <= 1e-6) {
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

                var best_sf: u8 = @intCast(sf_est);
                if (!fast) {
                    // Quick local refinement against exact quantized noise energy
                    // so the seed matches the masking threshold closely before global rate search.
                    var err = bandDistortion(input.spectrum, scratch, win_base, g_len, start, end, best_sf);
                    var step: usize = 0;
                    while (step < 5) : (step += 1) {
                        if (err > thr and best_sf > min_sf) {
                            const cand = best_sf - 1;
                            const cand_err = bandDistortion(input.spectrum, scratch, win_base, g_len, start, end, cand);
                            best_sf = cand;
                            err = cand_err;
                            if (err <= thr) break;
                        } else if (err < thr * 0.72 and best_sf < 255) {
                            const cand = best_sf + 1;
                            const cand_err = bandDistortion(input.spectrum, scratch, win_base, g_len, start, end, cand);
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
        for (0..wg.count * max_sfb) |i| {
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
    // Default uses a 5-state 3-codebook trellis; `--fast` uses a lighter 3-state 1-codebook trellis.
    if (fast) {
        smoothBaseScalefactors(3, input, scratch, wg, threshold_scale);
    } else {
        smoothBaseScalefactors(5, input, scratch, wg, threshold_scale);
    }
    return true;
}

/// Evaluates quantized distortion and spectral Huffman bit cost for a
/// `(group, band)` at scalefactor `sf`, using zero heap allocations.
fn evalBandRateDistortion(
    comptime fast_cb: bool,
    spectrum: *const [1024]f32,
    scratch: *const ChannelQuantScratch,
    win_base: usize,
    g_len: usize,
    start: usize,
    end: usize,
    sf: u8,
) struct { dist: f32, spec_bits: u32 } {
    const inv_gain = quant_tables.inv_gain_pow34_table[sf];
    const gain = quant_tables.gain_table[sf];
    var q_buf: [256]i16 = undefined;
    var count: usize = 0;
    var dist_v8: simd.F32x8 = @splat(0.0);
    var dist_v4: simd.F32x4 = @splat(0.0);
    var dist: f32 = 0.0;
    var max_mag8: @Vector(8, i16) = @splat(0);
    var max_mag4: @Vector(4, i16) = @splat(0);
    var max_abs: u32 = 0;

    for (0..g_len) |w| {
        const base = (win_base + w) * 128;
        var k: usize = start;
        while (k + 8 <= end) : (k += 8) {
            const neg: @Vector(8, i16) = scratch.neg_mask[base + k ..][0..8].*;
            const res = quantizeVec(8, scratch.abs_pow34[base + k ..][0..8].*, neg, inv_gain);
            q_buf[count..][0..8].* = res.q;
            count += 8;
            max_mag8 = @max(max_mag8, res.mag);
            dist_v8 += dequantDistortionVec(8, spectrum[base + k ..][0..8].*, res.mag, neg, gain);
        }
        while (k + 4 <= end) : (k += 4) {
            const neg: @Vector(4, i16) = scratch.neg_mask[base + k ..][0..4].*;
            const res = quantizeVec(4, scratch.abs_pow34[base + k ..][0..4].*, neg, inv_gain);
            q_buf[count..][0..4].* = res.q;
            count += 4;
            max_mag4 = @max(max_mag4, res.mag);
            dist_v4 += dequantDistortionVec(4, spectrum[base + k ..][0..4].*, res.mag, neg, gain);
        }
        while (k < end) : (k += 1) {
            const q = quant_tables.quantizeLineWithInvGain(scratch.abs_pow34[base + k], scratch.neg_mask[base + k] < 0, inv_gain);
            q_buf[count] = q;
            count += 1;
            const aq: u32 = @abs(q);
            if (aq > max_abs) max_abs = aq;
            const d = spectrum[base + k] - quant_tables.dequantizeLineWithGain(q, gain);
            dist += d * d;
        }
    }

    const vec_max: u32 = @intCast(@max(@reduce(.Max, max_mag8), @reduce(.Max, max_mag4)));
    if (vec_max > max_abs) max_abs = vec_max;
    dist += @reduce(.Add, dist_v8) + @reduce(.Add, dist_v4);

    const best_bits = huffman.bestSpectralBandBitsNear(fast_cb, q_buf[0..count], max_abs);
    return .{ .dist = dist, .spec_bits = best_bits };
}

/// Viterbi trellis over per-band scalefactor candidates (`num_states = 5` for default
/// `{-2,-1,0,+1,+2}`, `num_states = 3` for fast `{-1,0,+1}`).
/// Jointly minimizes `spectral_bits + scalefactor_delta_bits + perceptual_distortion_cost`.
fn smoothBaseScalefactors(
    comptime num_states: usize,
    input: ChannelQuantInput,
    scratch: *ChannelQuantScratch,
    wg: frame.WindowGroups,
    threshold_scale: f32,
) void {
    const max_sfb: usize = input.max_sfb;
    const offsets: [num_states]i32 = switch (num_states) {
        3 => .{ -1, 0, 1 },
        5 => .{ -2, -1, 0, 1, 2 },
        else => @compileError("unsupported trellis state count"),
    };
    const center_state: usize = num_states / 2;
    const fast_cb = num_states == 3;

    var active_idx: [max_grouped_sfb]usize = undefined;
    var active_win_base: [max_grouped_sfb]usize = undefined;
    var active_g_len: [max_grouped_sfb]usize = undefined;
    var n_active: usize = 0;

    var win_base: usize = 0;
    for (wg.slice(), 0..) |g_len_u8, g| {
        const g_len: usize = g_len_u8;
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
            if (k > 0 and sf_u8 == cand_sf[a][k - 1]) {
                node_cost[k] = node_cost[k - 1];
                continue;
            }

            const rd = evalBandRateDistortion(
                fast_cb,
                input.spectrum,
                scratch,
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
                var best_p: u8 = @intCast(center_state);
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

    var best_last: usize = center_state;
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
    win_base: usize,
    g_len: usize,
    start: usize,
    end: usize,
    sf: u8,
) f32 {
    const inv_gain = quant_tables.inv_gain_pow34_table[sf];
    const gain = quant_tables.gain_table[sf];
    var dist_v8: simd.F32x8 = @splat(0.0);
    var dist_v4: simd.F32x4 = @splat(0.0);
    var dist: f32 = 0.0;
    for (0..g_len) |w| {
        const base = (win_base + w) * 128;
        var k: usize = start;
        while (k + 8 <= end) : (k += 8) {
            const neg: @Vector(8, i16) = scratch.neg_mask[base + k ..][0..8].*;
            const res = quantizeVec(8, scratch.abs_pow34[base + k ..][0..8].*, neg, inv_gain);
            dist_v8 += dequantDistortionVec(8, spectrum[base + k ..][0..8].*, res.mag, neg, gain);
        }
        while (k + 4 <= end) : (k += 4) {
            const neg: @Vector(4, i16) = scratch.neg_mask[base + k ..][0..4].*;
            const res = quantizeVec(4, scratch.abs_pow34[base + k ..][0..4].*, neg, inv_gain);
            dist_v4 += dequantDistortionVec(4, spectrum[base + k ..][0..4].*, res.mag, neg, gain);
        }
        while (k < end) : (k += 1) {
            const q = quant_tables.quantizeLineWithInvGain(scratch.abs_pow34[base + k], scratch.neg_mask[base + k] < 0, inv_gain);
            const recon = quant_tables.dequantizeLineWithGain(q, gain);
            const d = spectrum[base + k] - recon;
            dist += d * d;
        }
    }
    return dist + @reduce(.Add, dist_v8) + @reduce(.Add, dist_v4);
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
    fast: bool,
) u32 {
    return quantizeChannelAtOffsetWithModes(ch, input, scratch, delta_sf, include_ics_info, fast, fast);
}

fn quantizeChannelAtOffsetWithModes(
    ch: *frame.ChannelStream,
    input: ChannelQuantInput,
    scratch: *const ChannelQuantScratch,
    delta_sf: i32,
    include_ics_info: bool,
    fast_quant: bool,
    fast_sections: bool,
) u32 {
    const max_sfb: usize = input.max_sfb;
    ch.max_sfb = input.max_sfb;

    const wg = ch.windowGroups();

    @memset(&ch.quantized, 0);

    // 1. Compute legal target scalefactors for all active bands BEFORE quantizing.
    //    Forward + backward passes strictly raise overly-low bands so EVERY consecutive
    //    pair satisfies `|sf[i] - sf[i-1]| <= 60` while NEVER dropping below `band_min_sf`.
    var active_indices: [max_grouped_sfb]usize = undefined;
    var active_sfs: [max_grouped_sfb]i32 = undefined;
    var active_count: usize = 0;

    for (0..wg.count) |g| {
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

    _ = enforceSfDeltaBounds(active_sfs[0..active_count]);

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
            const inv_gain = quant_tables.inv_gain_pow34_table[sf_u8];
            const start: usize = input.swb_offsets[b];
            const end: usize = input.swb_offsets[b + 1];

            var max_mag8: @Vector(8, i16) = @splat(0);
            var max_mag4: @Vector(4, i16) = @splat(0);
            var max_abs_q: i32 = 0;
            for (0..g_len) |w| {
                const base = (win_base + w) * 128;
                var k: usize = start;
                while (k + 8 <= end) : (k += 8) {
                    const res = quantizeVec(8, scratch.abs_pow34[base + k ..][0..8].*, scratch.neg_mask[base + k ..][0..8].*, inv_gain);
                    ch.quantized[base + k ..][0..8].* = res.q;
                    max_mag8 = @max(max_mag8, res.mag);
                }
                while (k + 4 <= end) : (k += 4) {
                    const res = quantizeVec(4, scratch.abs_pow34[base + k ..][0..4].*, scratch.neg_mask[base + k ..][0..4].*, inv_gain);
                    ch.quantized[base + k ..][0..4].* = res.q;
                    max_mag4 = @max(max_mag4, res.mag);
                }
                while (k < end) : (k += 1) {
                    const q = quant_tables.quantizeLineWithInvGain(scratch.abs_pow34[base + k], scratch.neg_mask[base + k] < 0, inv_gain);
                    ch.quantized[base + k] = q;
                    const aq: i32 = @abs(q);
                    if (aq > max_abs_q) max_abs_q = aq;
                }
            }
            const vec_max: i32 = @max(@reduce(.Max, max_mag8), @reduce(.Max, max_mag4));
            if (vec_max > max_abs_q) max_abs_q = vec_max;
            var any_nonzero = max_abs_q != 0;

            if (!fast_quant and max_abs_q == 1) {
                // Marginal-band zeroing: if a band only produces sparse ±1 lines whose
                // quantized distortion is >= 95% of the band's total energy (< 0.22 dB SNR),
                // zeroing saves spectral + scalefactor + section bits without creating HF holes.
                // Since |q| <= 1 here, |q|^(4/3) == |q|, so recon = float(q) * gain.
                const gain = quant_tables.gain_table[sf_u8];
                const neg_gain8: simd.F32x8 = @splat(-gain);
                const neg_gain4: simd.F32x4 = @splat(-gain);
                var dist_v8: simd.F32x8 = @splat(0.0);
                var dist_v4: simd.F32x4 = @splat(0.0);
                var band_dist: f32 = 0.0;
                for (0..g_len) |w| {
                    const base = (win_base + w) * 128;
                    var k: usize = start;
                    while (k + 8 <= end) : (k += 8) {
                        const qv: @Vector(8, i16) = ch.quantized[base + k ..][0..8].*;
                        const qf: simd.F32x8 = @floatFromInt(qv);
                        const sv: simd.F32x8 = input.spectrum[base + k ..][0..8].*;
                        const d = @mulAdd(simd.F32x8, qf, neg_gain8, sv);
                        dist_v8 = @mulAdd(simd.F32x8, d, d, dist_v8);
                    }
                    while (k + 4 <= end) : (k += 4) {
                        const qv: @Vector(4, i16) = ch.quantized[base + k ..][0..4].*;
                        const qf: simd.F32x4 = @floatFromInt(qv);
                        const sv: simd.F32x4 = input.spectrum[base + k ..][0..4].*;
                        const d = @mulAdd(simd.F32x4, qf, neg_gain4, sv);
                        dist_v4 = @mulAdd(simd.F32x4, d, d, dist_v4);
                    }
                    while (k < end) : (k += 1) {
                        const q: f32 = @floatFromInt(ch.quantized[base + k]);
                        const d = input.spectrum[base + k] - q * gain;
                        band_dist += d * d;
                    }
                }
                band_dist += @reduce(.Add, dist_v8) + @reduce(.Add, dist_v4);
                if (band_dist >= 0.95 * scratch.band_energy[idx]) {
                    zeroBand(&ch.quantized, win_base, g_len, start, end);
                    any_nonzero = false;
                }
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
        var orig_sfs: [max_grouped_sfb]i32 = undefined;
        @memcpy(orig_sfs[0..nonzero_count], nonzero_sfs[0..nonzero_count]);
        if (!enforceSfDeltaBounds(nonzero_sfs[0..nonzero_count])) break;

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

            const wb = wg.winBase(g);
            const g_len: usize = wg.lengths[g];
            const start: usize = input.swb_offsets[b];
            const end: usize = input.swb_offsets[b + 1];

            if (requantizeBand(&ch.quantized, scratch, wb, g_len, start, end, sf_u8)) {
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
    for (0..wg.count * max_sfb) |idx| {
        const cb = ch.codebooks[idx];
        if (cb != 0 and cb != 14 and cb != 15) {
            first_sf = ch.scalefactors[idx];
            break;
        }
    }
    ch.global_gain = first_sf orelse 104;

    // Remember which bands genuinely had non-zero lines BEFORE section DP.
    var had_nonzero: [max_grouped_sfb]bool = @splat(false);
    for (0..wg.count * max_sfb) |idx| {
        const cb = ch.codebooks[idx];
        had_nonzero[idx] = (cb != 0 and cb != 14 and cb != 15);
    }

    // Run section + codebook optimizer (full 11-CB DP or fast 3-CB DP).
    const sect_res = sections.optimizeChannelSections(ch, input.swb_offsets, fast_sections);

    // Sync scalefactors ONLY for zero-coefficient bands that DP merged into a non-zero
    // section (setting their sf == prev_sf costs 1 bit and has zero effect on decoded audio).
    syncMergedZeroScalefactors(ch, &had_nonzero, wg.count);

    const total_bits = frame.countChannelStreamBitsWithSections(
        ch,
        include_ics_info,
        sect_res.section_bits,
        sect_res.spectral_bits,
    );
    std.debug.assert(total_bits == frame.countChannelStreamBits(ch, input.swb_offsets, include_ics_info));
    return total_bits;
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

const JointEvalCtx = struct {
    channels: []*frame.ChannelStream,
    inputs: []const ChannelQuantInput,
    scratches: []const ChannelQuantScratch,
    include_ics_info: []const bool,
    fixed_overhead_bits: u32,
    fast: bool,
    last_delta: ?i32 = null,
    last_bits: u32 = 0,
    last_exact_sections: bool = false,

    fn evalWithSections(self: *JointEvalCtx, delta: i32, fast_sections: bool) u32 {
        const is_exact = !fast_sections or self.fast;
        if (self.last_delta) |prev| {
            if (prev == delta and (!is_exact or self.last_exact_sections)) {
                return self.last_bits;
            }
        }
        var bits: u32 = self.fixed_overhead_bits;
        for (self.channels, self.inputs, self.scratches, self.include_ics_info) |ch, inp, *sc, inc| {
            bits += quantizeChannelAtOffsetWithModes(ch, inp, sc, delta, inc, self.fast, fast_sections);
        }
        self.last_delta = delta;
        self.last_bits = bits;
        self.last_exact_sections = is_exact;
        return bits;
    }

    fn evalProbe(self: *JointEvalCtx, delta: i32) u32 {
        return self.evalWithSections(delta, true);
    }

    fn evalExact(self: *JointEvalCtx, delta: i32) u32 {
        return self.evalWithSections(delta, self.fast);
    }

    /// Binary search invariant: `hi` is feasible (`<= limit` if possible), `lo` is finer (`> limit`).
    fn searchDeltaProbe(self: *JointEvalCtx, lo_init: i32, hi_init: i32, lo_bits_init: u32, limit: u32) struct { hi: i32, lo_bits: u32 } {
        var lo = lo_init;
        var hi = hi_init;
        var lo_bits = lo_bits_init;
        while (lo + 1 < hi) {
            const mid = @divFloor(lo + hi, 2);
            const b = self.evalProbe(mid);
            if (b <= limit) {
                hi = mid;
            } else {
                lo = mid;
                lo_bits = b;
            }
        }
        return .{ .hi = hi, .lo_bits = lo_bits };
    }

    /// Enforces `<= max_bits` by searching coarsening offsets up to 255 and falling back
    /// to progressive high-band zeroing if even `delta = 255` exceeds `max_bits`.
    fn capToMaxBits(self: *JointEvalCtx, start_delta: i32, max_bits: u32) u32 {
        if (start_delta < 255) {
            const next_bits = self.evalExact(start_delta + 1);
            if (next_bits <= max_bits) return next_bits;
            if (start_delta + 1 < 255) {
                const res = self.searchDeltaProbe(start_delta + 1, 255, next_bits, max_bits);
                const chosen = res.hi;
                const capped_bits = self.evalExact(chosen);
                if (capped_bits <= max_bits) return capped_bits;
                if (chosen < 255) {
                    const step_bits = self.evalExact(chosen + 1);
                    if (step_bits <= max_bits) return step_bits;
                }
            }
        }
        _ = self.evalExact(255);
        return enforceMaxBitsFallback(
            self.channels,
            self.inputs,
            self.include_ics_info,
            self.fixed_overhead_bits,
            max_bits,
        );
    }
};

/// Solves a single channel (SCE/LFE) or a set of channels jointly to meet
/// the `[low_bits, high_bits]` acceptance band (for CBR/ABR/CVBR) or `delta_sf = 0`
/// capped by `max_bits` (for TVBR).
///
/// Uses a warm-started bracketed binary search over integer global `delta_sf` so all
/// channels in a frame share a uniform perceptual SNR shift!
pub fn quantizeChannelsJoint(
    channels: []*frame.ChannelStream,
    inputs: []const ChannelQuantInput,
    scratches: []ChannelQuantScratch,
    include_ics_info: []const bool,
    fixed_overhead_bits: u32,
    threshold_scale: f32,
    low_bits: ?u32,
    high_bits: ?u32,
    max_bits: u32,
    fast: bool,
) u32 {
    std.debug.assert(channels.len == inputs.len);
    std.debug.assert(channels.len == scratches.len);
    std.debug.assert(channels.len == include_ics_info.len);

    var any_active = false;
    for (channels, inputs, scratches) |ch, inp, *sc| {
        if (prepareChannel(ch, inp, sc, threshold_scale, fast)) {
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

    var ctx: JointEvalCtx = .{
        .channels = channels,
        .inputs = inputs,
        .scratches = scratches,
        .include_ics_info = include_ics_info,
        .fixed_overhead_bits = fixed_overhead_bits,
        .fast = fast,
    };

    // 1. TVBR mode (`low_bits == null` or `high_bits == null`): accept `delta = 0`, only coarsen if > `max_bits`.
    if (low_bits == null or high_bits == null) {
        const bits0 = ctx.evalExact(0);
        if (bits0 <= max_bits) return bits0;
        return ctx.capToMaxBits(0, max_bits);
    }

    // 2. Bitrate-targeted acceptance-band mode (`CBR` / `ABR` / `CVBR`):
    const upper = @min(high_bits.?, max_bits);
    const lower = @min(low_bits.?, upper);

    // Probe psychoacoustic target at `delta = 0` first using fast 3-CB DP.
    var bits0 = ctx.evalProbe(0);

    // Easy/normal frames that naturally land in `[lower, upper]` refine to exact DP and accept `delta = 0`.
    if (bits0 >= lower and bits0 <= upper) {
        bits0 = ctx.evalExact(0);
        if (bits0 >= lower and bits0 <= upper) {
            return bits0;
        }
    }

    // Estimate bits-per-scalefactor slope from active spectral line count for tight warm-start bracketing.
    var active_lines: u32 = 0;
    for (channels, inputs, scratches) |ch, inp, sc| {
        const n_bands = ch.windowGroups().count * @as(usize, inp.max_sfb);
        for (0..n_bands) |idx| {
            if (sc.band_active[idx]) {
                active_lines += sc.band_lines[idx];
            }
        }
    }
    const slope: f32 = @max(@as(f32, @floatFromInt(active_lines)) * 0.22, 16.0);

    if (bits0 > upper) {
        // Over upper bound: warm-start positive `delta` (`1..255`) to bring bits `<= upper`.
        const est_raw: i32 = @intFromFloat(@ceil(@as(f32, @floatFromInt(bits0 - upper)) / slope));
        const est: i32 = std.math.clamp(est_raw, 1, 255);

        var lo: i32 = 0;
        var hi: i32 = 255;
        var lo_bits: u32 = bits0;
        const b_est = ctx.evalProbe(est);
        if (b_est <= upper) {
            hi = est;
            var step: i32 = 4;
            while (hi > 1) {
                const cand = @max(@as(i32, 0), hi - step);
                if (cand == 0) {
                    lo = 0;
                    lo_bits = bits0;
                    break;
                }
                const b_cand = ctx.evalProbe(cand);
                if (b_cand > upper) {
                    lo = cand;
                    lo_bits = b_cand;
                    break;
                }
                hi = cand;
                step *= 2;
            }
        } else {
            lo = est;
            lo_bits = b_est;
            var step: i32 = 4;
            while (lo < 255) {
                const cand = @min(@as(i32, 255), lo + step);
                const b_cand = ctx.evalProbe(cand);
                if (b_cand <= upper) {
                    hi = cand;
                    break;
                }
                lo = cand;
                lo_bits = b_cand;
                if (cand == 255) {
                    hi = 255;
                    break;
                }
                step *= 2;
            }
        }

        const res = ctx.searchDeltaProbe(lo, hi, lo_bits, upper);
        const chosen = res.hi;
        // On borderline frames where the 3-CB probe at `chosen - 1` was only slightly
        // above `upper`, check if full 11-CB DP fits `chosen - 1` within `upper`.
        if (!fast and chosen > 0 and res.lo_bits <= upper + 64) {
            const finer_bits = ctx.evalExact(chosen - 1);
            if (finer_bits <= upper) return finer_bits;
        }
        const final_bits = ctx.evalExact(chosen);
        if (final_bits > upper) {
            return ctx.capToMaxBits(chosen, upper);
        }
        return final_bits;
    }

    // Under lower bound (`bits0 < lower`): warm-start negative `delta` (`-64..0`) to raise quality
    // toward `lower` (stopping before exceeding `upper`) rather than wasting bits on `ID_FIL`.
    const est_raw: i32 = @intFromFloat(@ceil(@as(f32, @floatFromInt(lower - bits0)) / slope));
    const est: i32 = -std.math.clamp(est_raw, 1, 64);

    var lo: i32 = -64;
    var hi: i32 = 0;
    if (ctx.evalProbe(est) >= lower) {
        lo = est;
        var step: i32 = 4;
        while (lo < -1) {
            const cand = @min(@as(i32, 0), lo + step);
            if (cand == 0) {
                hi = 0;
                break;
            }
            if (ctx.evalProbe(cand) < lower) {
                hi = cand;
                break;
            }
            lo = cand;
            step *= 2;
        }
    } else {
        if (est == -64) {
            const b_min = ctx.evalExact(-64);
            if (b_min <= upper) return b_min;
            return ctx.capToMaxBits(-64, upper);
        }
        hi = est;
        var step: i32 = 4;
        while (true) {
            const cand = @max(@as(i32, -64), hi - step);
            if (ctx.evalProbe(cand) >= lower) {
                lo = cand;
                break;
            }
            hi = cand;
            if (cand == -64) {
                const b_min = ctx.evalExact(-64);
                if (b_min <= upper) return b_min;
                return ctx.capToMaxBits(-64, upper);
            }
            step *= 2;
        }
    }

    // Invariant: `evalProbe(lo) >= lower`, `evalProbe(hi) < lower`.
    while (lo + 1 < hi) {
        const mid = @divFloor(lo + hi, 2);
        if (ctx.evalProbe(mid) >= lower) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const bits_lo = ctx.evalExact(lo);
    if (bits_lo <= upper) {
        return bits_lo;
    }
    // A single -1 step jumped past `upper`; keep `hi` (`< lower <= upper`).
    const bits_hi = ctx.evalExact(hi);
    if (bits_hi <= upper) {
        return bits_hi;
    }
    return ctx.capToMaxBits(hi, upper);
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
    var ch_wg: [8]frame.WindowGroups = @splat(.{});
    var ch_cursor: [8]usize = @splat(0);
    var ch_had_nonzero: [8][max_grouped_sfb]bool = @splat(@splat(false));

    var total_bits: u32 = fixed_overhead_bits;
    for (channels, inputs, include_ics_info, 0..) |ch, inp, inc, c| {
        const wg = ch.windowGroups();
        const bands: usize = ch.max_sfb;
        ch_wg[c] = wg;
        ch_cursor[c] = wg.count * bands;
        ch_bits[c] = frame.countChannelStreamBits(ch, inp.swb_offsets, inc);
        total_bits += ch_bits[c];

        var wb: usize = 0;
        for (wg.slice(), 0..) |g_len_u8, g| {
            const g_len: usize = g_len_u8;
            for (0..bands) |b| {
                const idx = g * bands + b;
                const cb = ch.codebooks[idx];
                if (cb == 14 or cb == 15) continue;
                ch_had_nonzero[c][idx] = bandHasNonZero(&ch.quantized, wb, g_len, inp.swb_offsets[b], inp.swb_offsets[b + 1]);
            }
            wb += g_len;
        }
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
        const bands: usize = ch.max_sfb;
        const wg = ch_wg[c];
        if (bands == 0) {
            ch_cursor[c] = 0;
            continue;
        }

        var zeroed_any = false;
        while (ch_cursor[c] > 0) {
            ch_cursor[c] -= 1;
            const idx = ch_cursor[c];
            const cb = ch.codebooks[idx];
            const has_nz = (cb == 14 or cb == 15) or ch_had_nonzero[c][idx];
            if (!has_nz) continue;

            const g = idx / bands;
            const b = idx % bands;
            zeroBand(&ch.quantized, wg.winBase(g), wg.lengths[g], inp.swb_offsets[b], inp.swb_offsets[b + 1]);
            ch_had_nonzero[c][idx] = false;
            ch.codebooks[idx] = 0;
            ch.intensity_positions[idx] = 0;
            zeroed_any = true;
            break;
        }

        if (!zeroed_any) continue;

        var first_sf: ?u8 = null;
        for (0..wg.count * bands) |idx| {
            if (ch_had_nonzero[c][idx]) {
                first_sf = ch.scalefactors[idx];
                break;
            }
        }

        ch.global_gain = first_sf orelse 104;
        const sect_res = sections.optimizeChannelSections(ch, inp.swb_offsets, false);
        syncMergedZeroScalefactors(ch, &ch_had_nonzero[c], wg.count);

        const new_bits = frame.countChannelStreamBitsWithSections(
            ch,
            include_ics_info[c],
            sect_res.section_bits,
            sect_res.spectral_bits,
        );
        std.debug.assert(new_bits == frame.countChannelStreamBits(ch, inp.swb_offsets, include_ics_info[c]));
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

    // 1. Target band [1200, 1365] bits (~64 kbps mono @ 48 kHz) over 400 dense bins (~3.1 bits/bin)
    const bits_64 = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, 1200, 1365, 6144, false);
    try std.testing.expect(bits_64 <= 1365 and bits_64 >= 900);
    const snr_64 = measureSnr(&spec, &ch, long_tbl.offsets);
    try std.testing.expect(snr_64 > 14.0);

    // 2. Target band [2600, 2730] bits (~128 kbps mono @ 48 kHz): strictly higher SNR
    const bits_128 = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, 2600, 2730, 6144, false);
    try std.testing.expect(bits_128 <= 2730 and bits_128 > bits_64);
    const snr_128 = measureSnr(&spec, &ch, long_tbl.offsets);
    try std.testing.expect(snr_128 > snr_64 + 8.0);
    try std.testing.expect(snr_128 > 25.0);

    // 3. TVBR mode (`low_bits = null, high_bits = null`) meets 25 dB masking threshold directly
    const bits_vbr = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, null, null, 6144, false);
    try std.testing.expect(bits_vbr <= 6144);
    const snr_vbr = measureSnr(&spec, &ch, long_tbl.offsets);
    try std.testing.expect(snr_vbr > 24.5);

    // 4. Wide acceptance band enclosing `bits_vbr` accepts `delta = 0` immediately without perturbation
    const bits_band = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, bits_vbr -| 200, bits_vbr + 200, 6144, false);
    try std.testing.expectEqual(bits_vbr, bits_band);

    // 5. Fast mode also satisfies the target budget and achieves high SNR
    const bits_fast = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, 2600, 2730, 6144, true);
    try std.testing.expect(bits_fast <= 2730);
    try std.testing.expect(measureSnr(&spec, &ch, long_tbl.offsets) > 22.0);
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
        scratch.neg_mask[k] = 0;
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
    const bits = quantizeChannelAtOffset(&ch, inp, &scratch, 0, true, false);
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

    // 1. TVBR mode (`low_bits == null, high_bits == null`)
    {
        var ch: frame.ChannelStream = .{};
        var chs = [_]*frame.ChannelStream{&ch};
        var scs = [_]ChannelQuantScratch{.{}};
        const bits = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, null, null, tight_cap, false);
        try std.testing.expect(bits <= tight_cap);
        var buf: [256]u8 = undefined;
        var bw = bit_writer.BitWriter.init(&buf);
        try frame.writeChannelStream(&bw, &ch, long_tbl.offsets, true);
        try std.testing.expectEqual(@as(usize, bits - 10), bw.totalBitsWritten());
    }

    // 2. CBR/ABR mode (`low_bits != null, high_bits != null`)
    {
        var ch: frame.ChannelStream = .{};
        var chs = [_]*frame.ChannelStream{&ch};
        var scs = [_]ChannelQuantScratch{.{}};
        const bits = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, 200, 250, tight_cap, false);
        try std.testing.expect(bits <= tight_cap);
        var buf: [256]u8 = undefined;
        var bw = bit_writer.BitWriter.init(&buf);
        try frame.writeChannelStream(&bw, &ch, long_tbl.offsets, true);
        try std.testing.expectEqual(@as(usize, bits - 10), bw.totalBitsWritten());
    }
}
