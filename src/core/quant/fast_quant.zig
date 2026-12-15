//! Lightweight `--fast` mode AAC-LC quantizer: analytical scalefactor seeds,
//! small-state Viterbi smoothing, and uniform-offset `JointEvalCtx` rate search.

const std = @import("std");
const quant_tables = @import("../tables/quant.zig");
const huffman = @import("../tables/huffman.zig");
const frame = @import("../bitstream/frame.zig");
const sections = @import("sections.zig");
const pns = @import("pns.zig");
const quantizer = @import("quantizer.zig");

const max_grouped_sfb = quantizer.max_grouped_sfb;
const ChannelQuantScratch = quantizer.ChannelQuantScratch;
const ChannelQuantInput = quantizer.ChannelQuantInput;

/// Prepares `scratch` and computes initial psychoacoustic scalefactor seeds for `--fast` mode.
/// Returns true if the channel has any unmasked active bands (false => silent channel).
pub fn prepareChannel(
    ch: *frame.ChannelStream,
    input: ChannelQuantInput,
    scratch: *ChannelQuantScratch,
    threshold_scale: f32,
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
            std.debug.assert(width % 4 == 0);
            scratch.band_lines[idx] = @intCast(width * g_len);

            const stats = quantizer.prepareBandSpectrum(input.spectrum, scratch, win_base, g_len, start, end);
            const energy = stats.energy;
            const sum_sqrt = stats.sum_sqrt;
            const peak_pow34 = stats.peak_pow34;

            scratch.band_energy[idx] = energy;
            scratch.band_peak_pow34[idx] = peak_pow34;
            const min_sf = quant_tables.minScalefactorForPeakPow34(peak_pow34);
            scratch.band_min_sf[idx] = min_sf;

            const raw_thr = input.thresholds[idx] * threshold_scale;
            const thr: f32 = if (std.math.isFinite(raw_thr)) @max(raw_thr, 1e-12) else 1e-12;
            if (energy <= thr * 0.65 or peak_pow34 <= 1e-6) {
                scratch.band_active[idx] = false;
                scratch.base_sf[idx] = 255;
            } else {
                scratch.band_active[idx] = true;
                any_active = true;

                // Analytical AAC companded quantization noise inversion:
                // E_noise ≈ (4/27) * g^(3/2) * sum(|X|^0.5) => log2(g) = (2/3) * log2(thr / denom).
                const denom = @max(0.14815 * sum_sqrt, 1e-12);
                const log2_g = (2.0 / 3.0) * @log2(@max(thr / denom, 1e-18));
                const sf_raw = 100.0 + 4.0 * log2_g;
                const sf_est: i32 = if (std.math.isFinite(sf_raw))
                    @intFromFloat(std.math.clamp(@round(sf_raw), @as(f32, @floatFromInt(min_sf)), 255.0))
                else if (sf_raw > 0.0)
                    255
                else
                    @as(i32, min_sf);

                scratch.base_sf[idx] = @intCast(sf_est);
            }
        }
        win_base += g_len;
    }

    if (!any_active) {
        ch.global_gain = 104;
        @memset(&ch.quantized, 0);
        for (0..wg.count * max_sfb) |i| {
            if (ch.codebooks[i] != 14 and ch.codebooks[i] != 15) {
                ch.codebooks[i] = 0;
                ch.scalefactors[i] = 104;
            }
        }
        return false;
    }

    smoothBaseScalefactors(input, scratch, wg, threshold_scale);
    return true;
}

/// 3-state (`{-1, 0, +1}`) Viterbi trellis smoothing over per-band scalefactor seeds.
fn smoothBaseScalefactors(
    input: ChannelQuantInput,
    scratch: *ChannelQuantScratch,
    wg: frame.WindowGroups,
    threshold_scale: f32,
) void {
    const num_states: usize = 3;
    const offsets = [num_states]i32{ -1, 0, 1 };
    const center_state: usize = 1;
    const max_sfb: usize = input.max_sfb;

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
        const raw_thr = input.thresholds[idx] * threshold_scale;
        const thr: f32 = if (std.math.isFinite(raw_thr)) @max(raw_thr, 1e-12) else 1e-12;
        const n_lines: f32 = @floatFromInt(scratch.band_lines[idx]);
        const rd_slope: f32 = 0.7213475 * n_lines;

        const peak_pow34 = scratch.band_peak_pow34[idx];
        const band_energy = scratch.band_energy[idx];
        var node_cost: [num_states]f32 = undefined;
        for (0..num_states) |k| {
            const sf_u8: u8 = @intCast(std.math.clamp(base_sf + offsets[k], min_sf, 255));
            cand_sf[a][k] = sf_u8;
            if (k > 0 and sf_u8 == cand_sf[a][k - 1]) {
                node_cost[k] = node_cost[k - 1];
                continue;
            }

            const inv_gain = quant_tables.inv_gain_pow34_table[sf_u8];
            var rd_dist: f32 = band_energy;
            var rd_bits: u32 = 0;
            if (peak_pow34 * inv_gain + quant_tables.quant_magic >= 1.0) {
                const rd = quantizer.evalBandRateDistortion(
                    true,
                    false,
                    scratch,
                    active_win_base[a],
                    active_g_len[a],
                    start,
                    end,
                    sf_u8,
                );
                rd_dist = rd.dist;
                rd_bits = rd.spec_bits;
            }
            const ratio = @max(rd_dist, 1e-12) / thr;
            const dist_pen: f32 = if (ratio > 1.0)
                1.60 * rd_slope * @log(ratio)
            else
                0.35 * rd_slope * @log(ratio);
            node_cost[k] = @as(f32, @floatFromInt(rd_bits)) + dist_pen;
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

/// Quantizes `ch` at global offset `delta_sf` applied to `scratch.base_sf`,
/// enforces ISO `[-60, +60]` scalefactor delta constraints, optimizes Huffman
/// sections via fast DP, and returns exact channel stream bit count.
pub fn quantizeChannelAtOffset(
    ch: *frame.ChannelStream,
    input: ChannelQuantInput,
    scratch: *const ChannelQuantScratch,
    delta_sf: i32,
    include_ics_info: bool,
) u32 {
    const max_sfb: usize = input.max_sfb;
    ch.max_sfb = input.max_sfb;

    const wg = ch.windowGroups();

    @memset(&ch.quantized, 0);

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

    _ = quantizer.enforceSfDeltaBounds(active_sfs[0..active_count]);

    var planned_sf: [max_grouped_sfb]u8 = @splat(104);
    var is_planned: [max_grouped_sfb]bool = @splat(false);
    for (0..active_count) |k| {
        planned_sf[active_indices[k]] = @intCast(std.math.clamp(active_sfs[k], 0, 255));
        is_planned[active_indices[k]] = true;
    }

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
            const start: usize = input.swb_offsets[b];
            const end: usize = input.swb_offsets[b + 1];

            if (quantizer.quantizeBand(false, &ch.quantized, scratch, win_base, g_len, start, end, sf_u8) != 0) {
                ch.scalefactors[idx] = sf_u8;
                ch.codebooks[idx] = 1;
                nonzero_indices[nonzero_count] = idx;
                nonzero_sfs[nonzero_count] = sf_u8;
                nonzero_count += 1;
            } else {
                ch.codebooks[idx] = 0;
            }
        }
        win_base += g_len;
    }

    nonzero_count = quantizer.repairNonZeroSfDeltas(
        false,
        ch,
        scratch,
        input.swb_offsets,
        wg,
        max_sfb,
        &nonzero_indices,
        &nonzero_sfs,
        null,
        null,
        nonzero_count,
    );

    ch.global_gain = if (nonzero_count > 0) @intCast(nonzero_sfs[0]) else 104;
    var had_nonzero: [max_grouped_sfb]bool = @splat(false);
    for (nonzero_indices[0..nonzero_count]) |idx| {
        had_nonzero[idx] = true;
    }

    const sect_res = sections.optimizeChannelSections(ch, input.swb_offsets, true);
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

const min_delta_sf: i32 = -128;

const JointEvalCtx = struct {
    channels: []*frame.ChannelStream,
    inputs: []const ChannelQuantInput,
    scratches: []const ChannelQuantScratch,
    include_ics_info: []const bool,
    fixed_overhead_bits: u32,
    pairs: []const pns.PairLink,
    last_delta: ?i32 = null,
    last_bits: u32 = 0,

    fn eval(self: *JointEvalCtx, delta: i32) u32 {
        if (self.last_delta) |prev| {
            if (prev == delta) return self.last_bits;
        }
        var bits: u32 = self.fixed_overhead_bits;
        for (self.channels, self.inputs, self.scratches, self.include_ics_info) |ch, inp, *sc, inc| {
            bits += quantizeChannelAtOffset(ch, inp, sc, delta, inc);
        }
        self.last_delta = delta;
        self.last_bits = bits;
        return bits;
    }

    fn bracketAndBisect(
        self: *JointEvalCtx,
        comptime search_up: bool,
        est: i32,
        bits0: u32,
        limit: u32,
    ) struct { lo: i32, hi: i32, lo_bits: u32, reached_min: bool } {
        const pred = struct {
            inline fn isAbove(b: u32, lim: u32) bool {
                return if (search_up) b > lim else b >= lim;
            }
        }.isAbove;

        var lo: i32 = if (search_up) 0 else min_delta_sf;
        var hi: i32 = if (search_up) 255 else 0;
        var lo_bits: u32 = bits0;

        const b_est = self.eval(est);
        if (search_up) {
            if (!pred(b_est, limit)) {
                hi = est;
                var step: i32 = 4;
                while (hi > 1) {
                    const cand = @max(@as(i32, 0), hi - step);
                    if (cand == 0) {
                        lo = 0;
                        lo_bits = bits0;
                        break;
                    }
                    const b_cand = self.eval(cand);
                    if (pred(b_cand, limit)) {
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
                    const b_cand = self.eval(cand);
                    if (!pred(b_cand, limit)) {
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
        } else {
            if (pred(b_est, limit)) {
                lo = est;
                lo_bits = b_est;
                var step: i32 = 4;
                while (lo < -1) {
                    const cand = @min(@as(i32, 0), lo + step);
                    if (cand == 0) {
                        hi = 0;
                        break;
                    }
                    const b_cand = self.eval(cand);
                    if (!pred(b_cand, limit)) {
                        hi = cand;
                        break;
                    }
                    lo = cand;
                    lo_bits = b_cand;
                    step *= 2;
                }
            } else {
                if (est == min_delta_sf) {
                    return .{ .lo = min_delta_sf, .hi = min_delta_sf, .lo_bits = b_est, .reached_min = true };
                }
                hi = est;
                var step: i32 = 4;
                while (true) {
                    const cand = @max(min_delta_sf, hi - step);
                    const b_cand = self.eval(cand);
                    if (pred(b_cand, limit)) {
                        lo = cand;
                        lo_bits = b_cand;
                        break;
                    }
                    hi = cand;
                    if (cand == min_delta_sf) {
                        return .{ .lo = min_delta_sf, .hi = min_delta_sf, .lo_bits = b_cand, .reached_min = true };
                    }
                    step *= 2;
                }
            }
        }

        while (lo + 1 < hi) {
            const mid = @divFloor(lo + hi, 2);
            const b = self.eval(mid);
            if (pred(b, limit)) {
                lo = mid;
                lo_bits = b;
            } else {
                hi = mid;
            }
        }
        return .{ .lo = lo, .hi = hi, .lo_bits = lo_bits, .reached_min = false };
    }

    fn capToMaxBits(self: *JointEvalCtx, start_delta: i32, max_bits: u32) u32 {
        if (start_delta < 255) {
            const next_bits = self.eval(start_delta + 1);
            if (next_bits <= max_bits) return next_bits;
            if (start_delta + 1 < 255) {
                var lo: i32 = start_delta + 1;
                var hi: i32 = 255;
                while (lo + 1 < hi) {
                    const mid = @divFloor(lo + hi, 2);
                    if (self.eval(mid) <= max_bits) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                const capped_bits = self.eval(hi);
                if (capped_bits <= max_bits) return capped_bits;
            }
        }
        _ = self.eval(255);
        return quantizer.enforceMaxBitsFallback(
            self.channels,
            self.inputs,
            self.include_ics_info,
            self.fixed_overhead_bits,
            max_bits,
            self.pairs,
        );
    }
};

pub fn quantizeChannelsJointFast(
    channels: []*frame.ChannelStream,
    inputs: []const ChannelQuantInput,
    scratches: []ChannelQuantScratch,
    include_ics_info: []const bool,
    fixed_overhead_bits: u32,
    threshold_scale: f32,
    low_bits: ?u32,
    high_bits: ?u32,
    max_bits: u32,
    pairs: []const pns.PairLink,
) u32 {
    var any_active = false;
    for (channels, inputs, scratches) |ch, inp, *sc| {
        if (prepareChannel(ch, inp, sc, threshold_scale)) {
            any_active = true;
        }
    }
    if (!any_active) {
        var total = fixed_overhead_bits;
        for (channels, inputs, include_ics_info) |ch, inp, inc| {
            ch.max_sfb = 0;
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
        .pairs = pairs,
    };

    if (low_bits == null or high_bits == null) {
        const bits0 = ctx.eval(0);
        if (bits0 <= max_bits) return bits0;
        return ctx.capToMaxBits(0, max_bits);
    }

    const upper = @min(high_bits.?, max_bits);
    const lower = @min(low_bits.?, upper);

    const bits0 = ctx.eval(0);
    if (bits0 >= lower and bits0 <= upper) {
        return bits0;
    }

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
        const est_raw: i32 = @intFromFloat(@ceil(@as(f32, @floatFromInt(bits0 - upper)) / slope));
        const est: i32 = std.math.clamp(est_raw, 1, 255);
        const res = ctx.bracketAndBisect(true, est, bits0, upper);
        const final_bits = ctx.eval(res.hi);
        if (final_bits > upper) {
            return ctx.capToMaxBits(res.hi, upper);
        }
        return final_bits;
    }

    const est_raw: i32 = @intFromFloat(@ceil(@as(f32, @floatFromInt(lower - bits0)) / slope));
    const est: i32 = -std.math.clamp(est_raw, 1, -min_delta_sf);
    const res = ctx.bracketAndBisect(false, est, bits0, lower);
    if (res.reached_min) {
        const b_min = ctx.eval(min_delta_sf);
        if (b_min <= upper) return b_min;
        return ctx.capToMaxBits(min_delta_sf, upper);
    }
    const bits_lo = ctx.eval(res.lo);
    if (bits_lo <= upper) {
        return bits_lo;
    }
    const bits_hi = ctx.eval(res.hi);
    if (bits_hi <= upper) {
        return bits_hi;
    }
    return ctx.capToMaxBits(res.hi, upper);
}

test "quantizeChannelAtOffset fixed-point loop maintains |delta| <= 60 when lifted bridge band zeros out" {
    const sfb = @import("../tables/sfb.zig");
    const bit_writer = @import("../bitstream/writer.zig");
    const long_tbl = sfb.longTableForRate(48000);

    var spec: [1024]f32 = @splat(0.0);
    for (0..4) |k| spec[k] = 3.0;
    for (4..8) |k| spec[k] = 0.25;
    for (8..12) |k| spec[k] = 0.01;
    for (12..16) |k| spec[k] = 200_000.0;

    var scratch: ChannelQuantScratch = .{};
    const base_sfs = [_]i16{ 40, 75, 135, 160 };
    for (0..4) |b| {
        const start = long_tbl.offsets[b];
        const end = long_tbl.offsets[b + 1];
        const stats = quantizer.prepareBandSpectrum(&spec, &scratch, 0, 1, start, end);
        scratch.band_energy[b] = stats.energy;
        scratch.band_min_sf[b] = quant_tables.minScalefactorForPeakPow34(stats.peak_pow34);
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

    var buf: [256]u8 = undefined;
    var bw = bit_writer.BitWriter.init(&buf);
    try frame.writeChannelStream(&bw, &ch, long_tbl.offsets, true);
    try std.testing.expectEqual(@as(usize, bits), bw.totalBitsWritten());
}
