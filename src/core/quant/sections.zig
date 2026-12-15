//! Optimal ISO/IEC 14496-3 Huffman codebook and sectioning dynamic-programming
//! solver (zero heap allocations).

const std = @import("std");
const huffman = @import("../tables/huffman.zig");
const frame = @import("../bitstream/frame.zig");

const inf_bits: u32 = 0x1FFF_FFFF;

pub const SectionResult = struct {
    spectral_bits: u32,
    section_bits: u32,

    pub fn totalBits(self: SectionResult) u32 {
        return self.spectral_bits + self.section_bits;
    }
};

fn makeSectionHeaderBits(comptime max_sfb: usize, comptime esc_bits: u8, comptime esc_val: usize) [max_sfb + 1]u8 {
    var tbl: [max_sfb + 1]u8 = undefined;
    tbl[0] = 0;
    for (1..tbl.len) |run_len| {
        var bits: u8 = 4 + esc_bits;
        var rem = run_len;
        while (rem >= esc_val) {
            bits += esc_bits;
            rem -= esc_val;
        }
        tbl[run_len] = bits;
    }
    return tbl;
}

const long_section_header_bits = makeSectionHeaderBits(frame.max_sfb_long, 5, 31);
const short_section_header_bits = makeSectionHeaderBits(frame.max_sfb_short, 3, 7);

/// Computes the section header bit cost for a run of `run_len` bands.
inline fn sectionHeaderBits(run_len: usize, is_short: bool) u32 {
    return if (is_short) short_section_header_bits[run_len] else long_section_header_bits[run_len];
}

/// Optimizes spectral Huffman codebooks (`0..11`) across all bands and window
/// groups of `ch` using exact dynamic programming minimizing `section_bits + spectral_bits`.
/// When `fast` is true, evaluates only the nearest 3 legal codebooks per band (`min_cb..min_cb+2`)
/// instead of all 11 while preserving optimal DP section merging.
///
/// Bands already assigned PNS (`13`) or Intensity Stereo (`14` or `15`) in `ch.codebooks`
/// are preserved verbatim and act as fixed section constraints.
pub fn optimizeChannelSections(
    ch: *frame.ChannelStream,
    swb_offsets: []const u16,
    fast: bool,
) SectionResult {
    const is_short = ch.isShort();
    const max_sfb: usize = ch.max_sfb;
    if (max_sfb == 0) {
        return .{ .spectral_bits = 0, .section_bits = 0 };
    }

    const wg = ch.windowGroups();

    var total_spectral: u32 = 0;
    var total_section: u32 = 0;

    // DP buffers sized for the maximum possible single-group SFB count (51).
    var band_cost: [frame.max_sfb_long][12]u32 = undefined;
    var band_fixed_is: [frame.max_sfb_long]u4 = undefined;
    var band_is_zero: [frame.max_sfb_long]bool = undefined;
    // `best_prefix[b]` = exact lower bound on total bits for bands `0..b` (sum of per-band min costs).
    var best_prefix: [frame.max_sfb_long + 1]u32 = undefined;
    const min_hdr: u32 = if (is_short) 7 else 9;

    // `dp[b]` = optimal total cost (section + spectral) covering bands `0..b`.
    var dp: [frame.max_sfb_long + 1]u32 = undefined;
    var prev_start: [frame.max_sfb_long + 1]u8 = undefined;
    var chosen_cb: [frame.max_sfb_long + 1]u4 = undefined;

    var win_base: usize = 0;
    for (wg.slice(), 0..) |g_len_u8, g| {
        const g_len: usize = g_len_u8;
        const cb_base = g * max_sfb;

        // 1. Precompute spectral bit cost per (band, codebook 0..11) and prefix lower bounds.
        best_prefix[0] = 0;
        for (0..max_sfb) |b| {
            const existing_cb = ch.codebooks[cb_base + b];
            if (existing_cb == frame.noise_hcb or existing_cb == 14 or existing_cb == 15) {
                band_fixed_is[b] = existing_cb;
                band_is_zero[b] = false;
                @memset(&band_cost[b], inf_bits);
                best_prefix[b + 1] = best_prefix[b];
                continue;
            }
            band_fixed_is[b] = 0;

            const start: usize = swb_offsets[b];
            const end: usize = swb_offsets[b + 1];

            // Find max magnitude across all windows in this group for this band.
            var max_abs: u32 = 0;
            for (0..g_len) |w| {
                const base = (win_base + w) * 128;
                for (ch.quantized[base + start .. base + end]) |v| {
                    max_abs = @max(max_abs, @abs(v));
                }
            }

            if (max_abs == 0) {
                band_is_zero[b] = true;
                band_cost[b][0] = 0;
                const max_cb: usize = if (fast) 2 else 11;
                const line_count = (end - start) * g_len;
                for (1..12) |cb_idx| {
                    // Merging an all-zero band into a non-zero section also emits a
                    // 1-bit `sf_delta = 0` codeword in `scalefactor_data`.
                    band_cost[b][cb_idx] = if (cb_idx <= max_cb)
                        huffman.zeroBandBits(@intCast(cb_idx), line_count) + 1
                    else
                        inf_bits;
                }
                best_prefix[b + 1] = best_prefix[b];
            } else {
                band_is_zero[b] = false;
                band_cost[b][0] = inf_bits;
                const min_cb = huffman.minCodebookForMaxAbs(max_abs);
                const max_cb: u4 = if (fast) @min(@as(u4, 11), min_cb + 2) else 11;
                for (1..12) |cb_idx| {
                    const cb: u4 = @intCast(cb_idx);
                    band_cost[b][cb_idx] = if (cb >= min_cb and cb <= max_cb) 0 else inf_bits;
                }
                if (fast) {
                    for (0..g_len) |w| {
                        const base = (win_base + w) * 128;
                        huffman.accumulateSpectralBandBits(true, ch.quantized[base + start .. base + end], max_abs, &band_cost[b]);
                    }
                } else {
                    for (0..g_len) |w| {
                        const base = (win_base + w) * 128;
                        huffman.accumulateSpectralBandBits(false, ch.quantized[base + start .. base + end], max_abs, &band_cost[b]);
                    }
                }
                var min_b: u32 = inf_bits;
                var cb_i: usize = min_cb;
                while (cb_i <= max_cb) : (cb_i += 1) {
                    if (band_cost[b][cb_i] < min_b) min_b = band_cost[b][cb_i];
                }
                best_prefix[b + 1] = best_prefix[b] + min_b;
            }
        }

        // 2. Exact segment DP: choose optimal partitioning into sections `[s..e)` with codebook `cb`.
        dp[0] = 0;
        prev_start[0] = 0;
        chosen_cb[0] = 0;

        for (1..max_sfb + 1) |end_b| {
            dp[end_b] = inf_bits;

            const last_is = band_fixed_is[end_b - 1];
            if (last_is != 0) {
                // Only runs of the exact same IS codebook (14 or 15) can end here.
                var start_b = end_b - 1;
                while (true) {
                    const hdr = sectionHeaderBits(end_b - start_b, is_short);
                    const cand = dp[start_b] + hdr;
                    if (cand < dp[end_b]) {
                        dp[end_b] = cand;
                        prev_start[end_b] = @intCast(start_b);
                        chosen_cb[end_b] = last_is;
                    }
                    if (start_b == 0 or band_fixed_is[start_b - 1] != last_is) break;
                    start_b -= 1;
                }
            } else {
                // Try all spectral codebooks 0..11 extending backwards from `end_b - 1`,
                // tracking surviving codebooks in a 12-bit mask to skip dead codebooks immediately.
                var run_spec: [12]u32 = @splat(0);
                var active_mask: u12 = 0xFFF;
                var start_b = end_b - 1;
                while (true) {
                    if (band_fixed_is[start_b] != 0) break;
                    const hdr = sectionHeaderBits(end_b - start_b, is_short);
                    const base_dp = dp[start_b];
                    var m = active_mask;
                    while (m != 0) {
                        const cb_idx: usize = @ctz(m);
                        const bit = @as(u12, 1) << @intCast(cb_idx);
                        m &= ~bit;
                        const b_cost = band_cost[start_b][cb_idx];
                        if (b_cost >= inf_bits) {
                            active_mask &= ~bit;
                            continue;
                        }
                        run_spec[cb_idx] += b_cost;
                        const cand = base_dp + hdr + run_spec[cb_idx];
                        if (cand < dp[end_b]) {
                            dp[end_b] = cand;
                            prev_start[end_b] = @intCast(start_b);
                            chosen_cb[end_b] = @intCast(cb_idx);
                        }
                        // Exact branch-and-bound: for any `s < start_b`, `dp[s] >= best_prefix[s]`
                        // and `sum(band_cost[s..start_b][cb]) >= best_prefix[start_b] - best_prefix[s]`,
                        // so total cost is strictly `>= best_prefix[start_b] + min_hdr + run_spec[cb]`.
                        if (best_prefix[start_b] + min_hdr + run_spec[cb_idx] >= dp[end_b]) {
                            active_mask &= ~bit;
                        }
                    }
                    if (active_mask == 0 or start_b == 0) break;
                    start_b -= 1;
                }
            }
        }

        // 3. Backtrack optimal section assignment and accumulate spectral vs section bit counts.
        var cur = max_sfb;
        while (cur > 0) {
            const start_b: usize = prev_start[cur];
            const cb = chosen_cb[cur];
            total_section += sectionHeaderBits(cur - start_b, is_short);
            for (start_b..cur) |b| {
                ch.codebooks[cb_base + b] = cb;
                if (cb <= 11) {
                    const sf_merge_bit: u32 = @intFromBool(cb != 0 and band_is_zero[b]);
                    total_spectral += band_cost[b][cb] - sf_merge_bit;
                }
            }
            cur = start_b;
        }

        win_base += g_len;
    }

    return .{
        .spectral_bits = total_spectral,
        .section_bits = total_section,
    };
}

/// Trims trailing zero-codebook SFBs jointly across `channels` (1 for SCE/LFE, 2 for
/// common-window CPE), preserving identical `max_sfb` and group-major stride on all channels.
fn trimTrailingZeroBandsSlice(channels: []const *frame.ChannelStream) void {
    const first = channels[0];
    const old_max: usize = first.max_sfb;
    if (old_max == 0) return;

    const num_groups = first.windowGroups().count;

    var new_max = old_max;
    while (new_max > 0) {
        const b = new_max - 1;
        var all_zero = true;
        outer: for (0..num_groups) |g| {
            const idx = g * old_max + b;
            for (channels) |ch| {
                if (ch.codebooks[idx] != 0) {
                    all_zero = false;
                    break :outer;
                }
            }
        }
        if (!all_zero) break;
        new_max -= 1;
    }

    if (new_max == old_max) return;

    for (channels) |ch| {
        compactGroupedArrays(ch, old_max, new_max, num_groups);
        ch.max_sfb = @intCast(new_max);
    }
}

/// Trims trailing zero-codebook SFBs to reduce `max_sfb` and save section/MS header bits.
/// For short blocks, trims only bands that are zero across ALL window groups.
pub fn trimTrailingZeroBands(ch: *frame.ChannelStream) void {
    const single = [_]*frame.ChannelStream{ch};
    trimTrailingZeroBandsSlice(&single);
}

/// Trims trailing zero-codebook SFBs jointly for a common-window CPE pair (`left`, `right`),
/// preserving identical `max_sfb` and group-major stride on both channels (including multi-group short blocks).
pub fn trimTrailingZeroBandsPair(left: *frame.ChannelStream, right: *frame.ChannelStream) void {
    std.debug.assert(left.max_sfb == right.max_sfb);
    std.debug.assert(left.window_sequence == right.window_sequence);
    const pair = [_]*frame.ChannelStream{ left, right };
    trimTrailingZeroBandsSlice(&pair);
}

fn compactGroupedArrays(ch: *frame.ChannelStream, old_max: usize, new_max: usize, num_groups: usize) void {
    if (num_groups <= 1 or new_max == 0 or new_max == old_max) return;
    for (1..num_groups) |g| {
        for (0..new_max) |b| {
            const src = g * old_max + b;
            const dst = g * new_max + b;
            ch.codebooks[dst] = ch.codebooks[src];
            ch.scalefactors[dst] = ch.scalefactors[src];
            ch.intensity_positions[dst] = ch.intensity_positions[src];
            ch.noise_energies[dst] = ch.noise_energies[src];
        }
    }
}

test "DP section optimizer beats or equals naive per-band codebook selection" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48000);

    var ch: frame.ChannelStream = .{};
    ch.window_sequence = .only_long;
    ch.max_sfb = 16;
    // Alternating small magnitudes where merging adjacent bands into a shared codebook saves section headers.
    for (0..16) |b| {
        const start = long_tbl.offsets[b];
        const end = long_tbl.offsets[b + 1];
        for (start..end) |k| {
            ch.quantized[k] = if ((b % 3) == 0) 2 else if ((k % 2) == 0) 1 else -1;
        }
    }

    // Naive per-band optimal codebook cost
    var naive_spec: u32 = 0;
    var naive_cbs: [frame.max_grouped_sfb]u4 = @splat(0);
    for (0..16) |b| {
        const vals = ch.quantized[long_tbl.offsets[b]..long_tbl.offsets[b + 1]];
        var best_cb: u4 = 11;
        var best_bits: u32 = inf_bits;
        for (1..12) |cb_i| {
            if (huffman.spectralBandBits(@intCast(cb_i), vals)) |bits| {
                if (bits < best_bits) {
                    best_bits = bits;
                    best_cb = @intCast(cb_i);
                }
            }
        }
        naive_cbs[b] = best_cb;
        naive_spec += best_bits;
    }
    const naive_sect = frame.countSectionDataBits(&naive_cbs, 1, 16, false);
    const naive_total = naive_spec + naive_sect;

    const res = optimizeChannelSections(&ch, long_tbl.offsets, false);
    try std.testing.expect(res.totalBits() <= naive_total);

    // Exact match against bitstream counter
    const sect_verify = frame.countSectionDataBits(&ch.codebooks, 1, 16, false);
    try std.testing.expectEqual(sect_verify, res.section_bits);
}

test "DP section optimizer charges merged zero-band scalefactor bit and matches or beats split/merged layouts" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48000);

    // Sweep zero-run lengths between two CB 3 active bands across the merge/split crossover.
    for (1..10) |zero_run| {
        const n_sfb: u8 = @intCast(zero_run + 2);
        var ch: frame.ChannelStream = .{};
        ch.window_sequence = .only_long;
        ch.max_sfb = n_sfb;
        ch.global_gain = 150;
        @memset(ch.scalefactors[0..n_sfb], 150);

        // First and last bands have magnitude 2 (unsigned 4-tuple CB 3 optimal).
        for (long_tbl.offsets[0]..long_tbl.offsets[1]) |k| ch.quantized[k] = 2;
        for (long_tbl.offsets[n_sfb - 1]..long_tbl.offsets[n_sfb]) |k| ch.quantized[k] = 2;

        // Baseline A: split with CB 0 over the zero run.
        var split_ch = ch;
        split_ch.codebooks[0] = 3;
        for (1..n_sfb - 1) |b| split_ch.codebooks[b] = 0;
        split_ch.codebooks[n_sfb - 1] = 3;
        const split_bits = frame.countChannelStreamBits(&split_ch, long_tbl.offsets, true);

        // Baseline B: single merged CB 3 section covering the zero run (incurs +1 sf bit per zero band).
        var merged_ch = ch;
        for (0..n_sfb) |b| merged_ch.codebooks[b] = 3;
        const merged_bits = frame.countChannelStreamBits(&merged_ch, long_tbl.offsets, true);

        // Full DP must achieve <= min(split_bits, merged_bits) on total bitstream bits.
        var dp_ch = ch;
        const dp_res = optimizeChannelSections(&dp_ch, long_tbl.offsets, false);
        const dp_bits = frame.countChannelStreamBits(&dp_ch, long_tbl.offsets, true);
        try std.testing.expectEqual(
            dp_bits,
            frame.countChannelStreamBitsWithSections(&dp_ch, true, dp_res.section_bits, dp_res.spectral_bits),
        );
        try std.testing.expect(dp_bits <= @min(split_bits, merged_bits));

        // Full 11-CB DP must never exceed fast 3-CB DP on total bitstream bits.
        var fast_ch = ch;
        _ = optimizeChannelSections(&fast_ch, long_tbl.offsets, true);
        const fast_bits = frame.countChannelStreamBits(&fast_ch, long_tbl.offsets, true);
        try std.testing.expect(dp_bits <= fast_bits);
    }
}
