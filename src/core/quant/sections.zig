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

/// Computes the section header bit cost for a run of `run_len` bands.
fn sectionHeaderBits(run_len: usize, is_short: bool) u32 {
    const len_bits: u32 = if (is_short) 3 else 5;
    const esc: usize = if (is_short) 7 else 31;
    var bits: u32 = 4 + len_bits;
    var rem = run_len;
    while (rem >= esc) {
        bits += len_bits;
        rem -= esc;
    }
    return bits;
}

/// Optimizes spectral Huffman codebooks (`0..11`) across all bands and window
/// groups of `ch` using exact dynamic programming minimizing `section_bits + spectral_bits`.
///
/// Bands already assigned Intensity Stereo (`14` or `15`) in `ch.codebooks` are
/// preserved verbatim and act as fixed section constraints.
pub fn optimizeChannelSections(
    ch: *frame.ChannelStream,
    swb_offsets: []const u16,
) SectionResult {
    const is_short = ch.isShort();
    const max_sfb: usize = ch.max_sfb;
    if (max_sfb == 0) {
        return .{ .spectral_bits = 0, .section_bits = 0 };
    }

    var group_lens: [frame.max_short_windows]u8 = @splat(1);
    const num_groups: usize = if (is_short)
        frame.decodeGroupLengths(ch.scale_factor_grouping, &group_lens)
    else
        1;

    var total_spectral: u32 = 0;
    var total_section: u32 = 0;

    // DP buffers sized for the maximum possible single-group SFB count (51).
    var band_cost: [frame.max_sfb_long][12]u32 = undefined;
    var band_fixed_is: [frame.max_sfb_long]u4 = undefined;

    // `dp[b]` = optimal total cost (section + spectral) covering bands `0..b`.
    var dp: [frame.max_sfb_long + 1]u32 = undefined;
    var prev_start: [frame.max_sfb_long + 1]u8 = undefined;
    var chosen_cb: [frame.max_sfb_long + 1]u4 = undefined;

    var win_base: usize = 0;
    for (0..num_groups) |g| {
        const g_len: usize = if (is_short) group_lens[g] else 1;
        const cb_base = g * max_sfb;

        // 1. Precompute exact spectral bit cost per (band, codebook 0..11).
        for (0..max_sfb) |b| {
            const existing_cb = ch.codebooks[cb_base + b];
            if (existing_cb == 14 or existing_cb == 15) {
                band_fixed_is[b] = existing_cb;
                @memset(&band_cost[b], inf_bits);
                continue;
            }
            band_fixed_is[b] = 0;

            const start: usize = swb_offsets[b];
            const end: usize = swb_offsets[b + 1];

            // Find max magnitude across all windows in this group for this band.
            var max_abs: u32 = 0;
            if (is_short) {
                for (0..g_len) |w| {
                    const base = (win_base + w) * 128;
                    for (ch.quantized[base + start .. base + end]) |v| {
                        max_abs = @max(max_abs, @abs(v));
                    }
                }
            } else {
                for (ch.quantized[start..end]) |v| {
                    max_abs = @max(max_abs, @abs(v));
                }
            }

            if (max_abs == 0) {
                band_cost[b][0] = 0;
            } else {
                band_cost[b][0] = inf_bits;
            }

            const min_cb = huffman.minCodebookForMaxAbs(max_abs);
            for (1..12) |cb_idx| {
                const cb: u4 = @intCast(cb_idx);
                if (cb < min_cb) {
                    band_cost[b][cb_idx] = inf_bits;
                    continue;
                }
                var bits: u32 = 0;
                if (is_short) {
                    for (0..g_len) |w| {
                        const base = (win_base + w) * 128;
                        bits += huffman.spectralBandBits(cb, ch.quantized[base + start .. base + end]).?;
                    }
                } else {
                    bits = huffman.spectralBandBits(cb, ch.quantized[start..end]).?;
                }
                band_cost[b][cb_idx] = bits;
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
                // Try all spectral codebooks 0..11 extending backwards from `end_b - 1`.
                var run_spec: [12]u32 = @splat(0);
                var start_b = end_b - 1;
                while (true) {
                    if (band_fixed_is[start_b] != 0) break;
                    const hdr = sectionHeaderBits(end_b - start_b, is_short);
                    const base_dp = dp[start_b];
                    var any_valid = false;
                    for (0..12) |cb_idx| {
                        const b_cost = band_cost[start_b][cb_idx];
                        if (b_cost >= inf_bits or run_spec[cb_idx] >= inf_bits) {
                            run_spec[cb_idx] = inf_bits;
                            continue;
                        }
                        any_valid = true;
                        run_spec[cb_idx] += b_cost;
                        const cand = base_dp + hdr + run_spec[cb_idx];
                        if (cand < dp[end_b]) {
                            dp[end_b] = cand;
                            prev_start[end_b] = @intCast(start_b);
                            chosen_cb[end_b] = @intCast(cb_idx);
                        }
                    }
                    if (!any_valid or start_b == 0) break;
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
                    total_spectral += band_cost[b][cb];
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

/// Trims trailing zero-codebook SFBs to reduce `max_sfb` and save section/MS header bits.
/// For short blocks, trims only bands that are zero across ALL window groups.
pub fn trimTrailingZeroBands(ch: *frame.ChannelStream) void {
    const is_short = ch.isShort();
    const old_max: usize = ch.max_sfb;
    if (old_max == 0) return;

    var group_lens: [frame.max_short_windows]u8 = @splat(1);
    const num_groups: usize = if (is_short)
        frame.decodeGroupLengths(ch.scale_factor_grouping, &group_lens)
    else
        1;

    var new_max = old_max;
    while (new_max > 0) {
        const b = new_max - 1;
        var all_zero = true;
        for (0..num_groups) |g| {
            if (ch.codebooks[g * old_max + b] != 0) {
                all_zero = false;
                break;
            }
        }
        if (!all_zero) break;
        new_max -= 1;
    }

    if (new_max == old_max) return;

    // Compact group-major arrays if multi-group short block.
    compactGroupedArrays(ch, old_max, new_max, num_groups);
    ch.max_sfb = @intCast(new_max);
}

/// Trims trailing zero-codebook SFBs jointly for a common-window CPE pair (`left`, `right`),
/// preserving identical `max_sfb` and group-major stride on both channels (including multi-group short blocks).
pub fn trimTrailingZeroBandsPair(left: *frame.ChannelStream, right: *frame.ChannelStream) void {
    std.debug.assert(left.max_sfb == right.max_sfb);
    std.debug.assert(left.window_sequence == right.window_sequence);
    const is_short = left.isShort();
    const old_max: usize = left.max_sfb;
    if (old_max == 0) return;

    var group_lens: [frame.max_short_windows]u8 = @splat(1);
    const num_groups: usize = if (is_short)
        frame.decodeGroupLengths(left.scale_factor_grouping, &group_lens)
    else
        1;

    var new_max = old_max;
    while (new_max > 0) {
        const b = new_max - 1;
        var all_zero = true;
        for (0..num_groups) |g| {
            const idx = g * old_max + b;
            if (left.codebooks[idx] != 0 or right.codebooks[idx] != 0) {
                all_zero = false;
                break;
            }
        }
        if (!all_zero) break;
        new_max -= 1;
    }

    if (new_max == old_max) return;
    compactGroupedArrays(left, old_max, new_max, num_groups);
    compactGroupedArrays(right, old_max, new_max, num_groups);
    left.max_sfb = @intCast(new_max);
    right.max_sfb = @intCast(new_max);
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

    const res = optimizeChannelSections(&ch, long_tbl.offsets);
    try std.testing.expect(res.totalBits() <= naive_total);

    // Exact match against bitstream counter
    const sect_verify = frame.countSectionDataBits(&ch.codebooks, 1, 16, false);
    try std.testing.expectEqual(sect_verify, res.section_bits);
}
