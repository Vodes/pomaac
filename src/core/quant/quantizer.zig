//! Zero-allocation AAC-LC psychoacoustic quantizer: shared SIMD band primitives,
//! ISO legality helpers, and joint rate-distortion dispatcher.
//!
//! Default mode (`fast == false`) dispatches to `nmr_trellis.zig` (pooled multi-channel
//! NMR Viterbi trellis + per-level MSE quantization borders + targeted inner RDO).
//! Fast mode (`fast == true`) dispatches to `fast_quant.zig` (uniform-offset solver).

const std = @import("std");
const quant_tables = @import("../tables/quant.zig");
const huffman = @import("../tables/huffman.zig");
const frame = @import("../bitstream/frame.zig");
const sections = @import("sections.zig");
const simd = @import("../simd/ops.zig");

pub const nmr_trellis = @import("nmr_trellis.zig");
pub const fast_quant = @import("fast_quant.zig");

pub const max_grouped_sfb = frame.max_grouped_sfb;
pub const nmr_max_cand: usize = 20;

/// Pre-allocated per-channel quantization scratch (lives inside `Workspace`).
pub const ChannelQuantScratch = struct {
    /// Sanitized `|X[k]|` for every spectral line (eliminates redundant sanitize/sign ops in RD loops).
    abs_spec: [1024]f32 = @splat(0.0),
    /// Precomputed `|X[k]|^(3/4)` for every spectral line.
    abs_pow34: [1024]f32 = @splat(0.0),
    /// Sign mask: `-1` if `X[k] < 0`, `0` otherwise (enables branchless SIMD negation).
    neg_mask: [1024]i16 = @splat(0),
    /// Per-(group, band) total spectral energy `sum(X[k]^2)`.
    band_energy: [max_grouped_sfb]f32 = @splat(0.0),
    /// Per-(group, band) peak `|X[k]|^(3/4)` for exact `min_sf` / `zero_sf` bounds and chain repair.
    band_peak_pow34: [max_grouped_sfb]f32 = @splat(0.0),
    /// Per-(group, band) minimum legal scalefactor preventing `|q| > 8191`.
    band_min_sf: [max_grouped_sfb]u8 = @splat(0),
    /// Per-(group, band) smallest scalefactor (`0..256`) at which the band quantizes all-zero.
    band_zero_sf: [max_grouped_sfb]u16 = @splat(0),
    /// Per-(group, band) real scaled masking threshold `thr_real * threshold_scale` for scale-invariant `nd_stat`.
    band_thr_real: [max_grouped_sfb]f32 = @splat(1e-12),
    /// Per-(group, band) allocation-law effective threshold.
    band_thr_eff: [max_grouped_sfb]f32 = @splat(1e-12),
    /// Per-(group, band) base psychoacoustic scalefactor before global offset (fast mode).
    base_sf: [max_grouped_sfb]i16 = @splat(104),
    /// Per-(group, band) flag indicating whether band has unmasked energy above threshold.
    band_active: [max_grouped_sfb]bool = @splat(false),
    /// Per-(group, band) count of spectral lines in band (including group multiplier).
    band_lines: [max_grouped_sfb]u16 = @splat(0),
    /// Trellis candidate normalized distortion `dist / thr_eff` (default NMR mode).
    cand_nd: [max_grouped_sfb][nmr_max_cand]f32 = @splat(@splat(0.0)),
    /// Trellis candidate spectral Huffman bit cost (default NMR mode).
    cand_nb: [max_grouped_sfb][nmr_max_cand]u16 = @splat(@splat(0)),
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
    /// Audio sample rate in Hz (used for frequency-dependent HF precision taper).
    sample_rate: u32 = 48000,
    /// Effective per-channel bitrate in bps (used for rate-adaptive allocation law & HF taper).
    per_ch_bps: u32 = 64000,
};

/// Precomputes sanitized `abs_spec`, `neg_mask`, and `abs_pow34` for a `(group, band)`
/// span in a single SIMD pass and returns `{ energy, sum_sqrt, peak_pow34 }`.
pub fn prepareBandSpectrum(
    spectrum: *const [1024]f32,
    scratch: *ChannelQuantScratch,
    win_base: usize,
    g_len: usize,
    start: usize,
    end: usize,
) struct { energy: f32, sum_sqrt: f32, peak_pow34: f32 } {
    std.debug.assert((end - start) % 4 == 0);
    var energy_v8: simd.F32x8 = @splat(0.0);
    var sqrt_v8: simd.F32x8 = @splat(0.0);
    var peak_v8: simd.F32x8 = @splat(0.0);
    var energy_v4: simd.F32x4 = @splat(0.0);
    var sqrt_v4: simd.F32x4 = @splat(0.0);
    var peak_v4: simd.F32x4 = @splat(0.0);
    const zero8: simd.F32x8 = @splat(0.0);
    const zero4: simd.F32x4 = @splat(0.0);

    for (0..g_len) |w| {
        const base = (win_base + w) * 128;
        var k: usize = start;
        while (k + 8 <= end) : (k += 8) {
            const vx = simd.sanitizeFiniteVector(8, spectrum[base + k ..][0..8].*);
            const ax = @abs(vx);
            const s = @sqrt(ax);
            const p34 = s * @sqrt(s);
            scratch.abs_spec[base + k ..][0..8].* = ax;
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
        if (k + 4 <= end) {
            const vx = simd.sanitizeFiniteVector(4, spectrum[base + k ..][0..4].*);
            const ax = @abs(vx);
            const s = @sqrt(ax);
            const p34 = s * @sqrt(s);
            scratch.abs_spec[base + k ..][0..4].* = ax;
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
    }

    var energy: f32 = @reduce(.Add, energy_v8) + @reduce(.Add, energy_v4);
    var sum_sqrt: f32 = @reduce(.Add, sqrt_v8) + @reduce(.Add, sqrt_v4);
    const peak_pow34: f32 = @max(@reduce(.Max, peak_v8), @reduce(.Max, peak_v4));
    if (!std.math.isFinite(energy)) energy = std.math.floatMax(f32);
    if (!std.math.isFinite(sum_sqrt)) sum_sqrt = std.math.floatMax(f32);
    return .{ .energy = energy, .sum_sqrt = sum_sqrt, .peak_pow34 = peak_pow34 };
}

pub fn zeroBand(quantized: *[1024]i16, win_base: usize, g_len: usize, start: usize, end: usize) void {
    for (0..g_len) |w| {
        const base = (win_base + w) * 128;
        @memset(quantized[base + start .. base + end], 0);
    }
}

pub fn bandHasNonZero(quantized: *const [1024]i16, win_base: usize, g_len: usize, start: usize, end: usize) bool {
    for (0..g_len) |w| {
        const base = (win_base + w) * 128;
        for (quantized[base + start .. base + end]) |v| {
            if (v != 0) return true;
        }
    }
    return false;
}

pub inline fn quantizeVec(
    comptime N: usize,
    comptime use_mse_borders: bool,
    abs_p34: @Vector(N, f32),
    neg: @Vector(N, i16),
    inv_gain: f32,
) struct { q: @Vector(N, i16), mag: @Vector(N, i16) } {
    const F = @Vector(N, f32);
    const max_q: F = @splat(@as(f32, @floatFromInt(quant_tables.max_quant_val)));
    const scaled = abs_p34 * @as(F, @splat(inv_gain));
    const rounded = if (use_mse_borders)
        scaled + quant_tables.mseMagicVec(N, scaled)
    else
        scaled + @as(F, @splat(quant_tables.quant_magic));
    const clamped = @min(rounded, max_q);
    const mag_i32: @Vector(N, i32) = @intFromFloat(clamped);
    const mag: @Vector(N, i16) = @intCast(mag_i32);
    const q = (mag ^ neg) -% neg;
    return .{ .q = q, .mag = mag };
}

pub inline fn dequantDistortionAbsVec(
    comptime N: usize,
    abs_spec: @Vector(N, f32),
    mag: @Vector(N, i16),
    gain: f32,
) @Vector(N, f32) {
    const F = @Vector(N, f32);
    const mag_arr: [N]i16 = mag;
    var p43_arr: [N]f32 = undefined;
    inline for (0..N) |j| {
        p43_arr[j] = quant_tables.pow43_table[@intCast(mag_arr[j])];
    }
    const p43: F = p43_arr;
    const d = @mulAdd(F, -p43, @as(F, @splat(gain)), abs_spec);
    return d * d;
}

/// Quantizes every spectral line in one `(group, band)` span and returns `max(|q|)`.
pub fn quantizeBand(
    comptime use_mse_borders: bool,
    quantized: *[1024]i16,
    scratch: *const ChannelQuantScratch,
    win_base: usize,
    g_len: usize,
    start: usize,
    end: usize,
    sf: u8,
) i16 {
    std.debug.assert((end - start) % 4 == 0);
    const inv_gain = quant_tables.inv_gain_pow34_table[sf];
    var max_mag8: @Vector(8, i16) = @splat(0);
    var max_mag4: @Vector(4, i16) = @splat(0);
    for (0..g_len) |w| {
        const base = (win_base + w) * 128;
        var k: usize = start;
        while (k + 8 <= end) : (k += 8) {
            const res = quantizeVec(8, use_mse_borders, scratch.abs_pow34[base + k ..][0..8].*, scratch.neg_mask[base + k ..][0..8].*, inv_gain);
            quantized[base + k ..][0..8].* = res.q;
            max_mag8 = @max(max_mag8, res.mag);
        }
        if (k + 4 <= end) {
            const res = quantizeVec(4, use_mse_borders, scratch.abs_pow34[base + k ..][0..4].*, scratch.neg_mask[base + k ..][0..4].*, inv_gain);
            quantized[base + k ..][0..4].* = res.q;
            max_mag4 = @max(max_mag4, res.mag);
        }
    }
    return @max(@reduce(.Max, max_mag8), @reduce(.Max, max_mag4));
}

/// Evaluates quantized distortion and spectral Huffman bit cost for a
/// `(group, band)` at scalefactor `sf`, using zero heap allocations.
pub fn evalBandRateDistortion(
    comptime fast_cb: bool,
    comptime use_mse_borders: bool,
    scratch: *const ChannelQuantScratch,
    win_base: usize,
    g_len: usize,
    start: usize,
    end: usize,
    sf: u8,
) struct { dist: f32, spec_bits: u32, max_abs: u32 } {
    std.debug.assert((end - start) % 4 == 0);
    var q_buf: [256]i16 = undefined;
    std.debug.assert((end - start) * g_len <= q_buf.len);
    const inv_gain = quant_tables.inv_gain_pow34_table[sf];
    const gain = quant_tables.gain_table[sf];
    var count: usize = 0;
    var dist_v8: simd.F32x8 = @splat(0.0);
    var dist_v4: simd.F32x4 = @splat(0.0);
    var max_mag8: @Vector(8, i16) = @splat(0);
    var max_mag4: @Vector(4, i16) = @splat(0);

    for (0..g_len) |w| {
        const base = (win_base + w) * 128;
        var k: usize = start;
        while (k + 8 <= end) : (k += 8) {
            const neg: @Vector(8, i16) = scratch.neg_mask[base + k ..][0..8].*;
            const res = quantizeVec(8, use_mse_borders, scratch.abs_pow34[base + k ..][0..8].*, neg, inv_gain);
            q_buf[count..][0..8].* = res.q;
            count += 8;
            max_mag8 = @max(max_mag8, res.mag);
            dist_v8 += dequantDistortionAbsVec(8, scratch.abs_spec[base + k ..][0..8].*, res.mag, gain);
        }
        if (k + 4 <= end) {
            const neg: @Vector(4, i16) = scratch.neg_mask[base + k ..][0..4].*;
            const res = quantizeVec(4, use_mse_borders, scratch.abs_pow34[base + k ..][0..4].*, neg, inv_gain);
            q_buf[count..][0..4].* = res.q;
            count += 4;
            max_mag4 = @max(max_mag4, res.mag);
            dist_v4 += dequantDistortionAbsVec(4, scratch.abs_spec[base + k ..][0..4].*, res.mag, gain);
        }
    }

    const max_abs: u32 = @intCast(@max(@reduce(.Max, max_mag8), @reduce(.Max, max_mag4)));
    const dist: f32 = @reduce(.Add, dist_v8) + @reduce(.Add, dist_v4);
    const best_bits = huffman.bestSpectralBandBitsNear(fast_cb, q_buf[0..count], max_abs);
    return .{ .dist = dist, .spec_bits = best_bits, .max_abs = max_abs };
}

/// Vectorized squared distortion and reconstructed energy for an already-quantized band
/// (assumes `quantized[k]` shares the sign of `spectrum[k]` or is zero).
pub fn bandDistortionAndReconEnergy(
    scratch: *const ChannelQuantScratch,
    quantized: *const [1024]i16,
    win_base: usize,
    g_len: usize,
    start: usize,
    end: usize,
    sf: u8,
) struct { dist: f32, recon_energy: f32 } {
    std.debug.assert((end - start) % 4 == 0);
    const gain = quant_tables.gain_table[sf];
    const gain8: simd.F32x8 = @splat(gain);
    const gain4: simd.F32x4 = @splat(gain);
    var dist_v8: simd.F32x8 = @splat(0.0);
    var dist_v4: simd.F32x4 = @splat(0.0);
    var re_v8: simd.F32x8 = @splat(0.0);
    var re_v4: simd.F32x4 = @splat(0.0);

    for (0..g_len) |w| {
        const base = (win_base + w) * 128;
        var k: usize = start;
        while (k + 8 <= end) : (k += 8) {
            const qv: @Vector(8, i16) = quantized[base + k ..][0..8].*;
            const mag_arr: [8]u16 = @abs(qv);
            var p43_arr: [8]f32 = undefined;
            inline for (0..8) |j| p43_arr[j] = quant_tables.pow43_table[mag_arr[j]];
            const recon = @as(simd.F32x8, p43_arr) * gain8;
            const d = scratch.abs_spec[base + k ..][0..8].* - recon;
            dist_v8 = @mulAdd(simd.F32x8, d, d, dist_v8);
            re_v8 = @mulAdd(simd.F32x8, recon, recon, re_v8);
        }
        if (k + 4 <= end) {
            const qv: @Vector(4, i16) = quantized[base + k ..][0..4].*;
            const mag_arr: [4]u16 = @abs(qv);
            var p43_arr: [4]f32 = undefined;
            inline for (0..4) |j| p43_arr[j] = quant_tables.pow43_table[mag_arr[j]];
            const recon = @as(simd.F32x4, p43_arr) * gain4;
            const d = scratch.abs_spec[base + k ..][0..4].* - recon;
            dist_v4 = @mulAdd(simd.F32x4, d, d, dist_v4);
            re_v4 = @mulAdd(simd.F32x4, recon, recon, re_v4);
        }
    }
    return .{
        .dist = @reduce(.Add, dist_v8) + @reduce(.Add, dist_v4),
        .recon_energy = @reduce(.Add, re_v8) + @reduce(.Add, re_v4),
    };
}

/// Fixed-point ISO `|delta_sf| <= 60` repair loop: lifts any non-zero band violating the
/// differential scalefactor bound, re-quantizes lifted bands, drops any band that zeros out,
/// and repeats until the remaining non-zero chain is strictly legal.
pub fn repairNonZeroSfDeltas(
    comptime use_mse_borders: bool,
    ch: *frame.ChannelStream,
    scratch: *const ChannelQuantScratch,
    swb_offsets: []const u16,
    wg: frame.WindowGroups,
    max_sfb: usize,
    nonzero_indices: *[max_grouped_sfb]usize,
    nonzero_sfs: *[max_grouped_sfb]i32,
    nonzero_dist: ?*[max_grouped_sfb]f32,
    nonzero_recon_e: ?*[max_grouped_sfb]f32,
    nonzero_count_in: usize,
) usize {
    var nonzero_count = nonzero_count_in;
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
                if (nonzero_dist) |d| d[new_nonzero_count] = d[k];
                if (nonzero_recon_e) |r| r[new_nonzero_count] = r[k];
                new_nonzero_count += 1;
                continue;
            }
            const g = idx / max_sfb;
            const b = idx % max_sfb;
            const sf_u8: u8 = @intCast(std.math.clamp(nonzero_sfs[k], 0, 255));
            ch.scalefactors[idx] = sf_u8;
            const wb = wg.winBase(g);
            const g_len: usize = wg.lengths[g];
            const start: usize = swb_offsets[b];
            const end: usize = swb_offsets[b + 1];
            if (quantizeBand(use_mse_borders, &ch.quantized, scratch, wb, g_len, start, end, sf_u8) != 0) {
                if (nonzero_dist != null or nonzero_recon_e != null) {
                    const st = bandDistortionAndReconEnergy(scratch, &ch.quantized, wb, g_len, start, end, sf_u8);
                    if (nonzero_dist) |d| d[new_nonzero_count] = st.dist;
                    if (nonzero_recon_e) |r| r[new_nonzero_count] = st.recon_energy;
                }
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
    return nonzero_count;
}

/// Enforces `|sfs[i] - sfs[i-1]| <= 60` by strictly lifting overly-low neighbors
/// so no band ever drops below its `band_min_sf`. Returns true if any entry changed.
pub fn enforceSfDeltaBounds(sfs: []i32) bool {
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

/// Sets `scalefactors[idx] = prev_sf` for zero-energy bands merged into a non-zero
/// Huffman section (costs 1 bit, keeps decoded values identically zero, preserves `prev_sf`).
pub fn syncMergedZeroScalefactors(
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
                ch.scalefactors[idx] = prev_sf;
            } else {
                prev_sf = ch.scalefactors[idx];
            }
        }
    }
}

/// Deterministic hard-cap fallback: when even `sf = 255` exceeds `max_bits`,
/// progressively zeros the highest active scalefactor bands (from the end of bitstream
/// scan order so earlier differential scalefactor/IS deltas remain strictly valid) until
/// total bits fit `<= max_bits` or all bands are zero.
pub fn enforceMaxBitsFallback(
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

/// Solves a single channel (SCE/LFE) or a set of channels jointly to meet
/// the `[low_bits, high_bits]` acceptance band (for CBR/ABR/CVBR) or quality target
/// capped by `max_bits` (for TVBR).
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
    if (channels.len == 0) return fixed_overhead_bits;

    if (!fast) {
        return nmr_trellis.quantizeChannelsJointNmr(
            channels,
            inputs,
            scratches,
            include_ics_info,
            fixed_overhead_bits,
            threshold_scale,
            low_bits,
            high_bits,
            max_bits,
        );
    }

    return fast_quant.quantizeChannelsJointFast(
        channels,
        inputs,
        scratches,
        include_ics_info,
        fixed_overhead_bits,
        threshold_scale,
        low_bits,
        high_bits,
        max_bits,
    );
}

test {
    _ = nmr_trellis;
    _ = fast_quant;
}

test "quantizeChannelsJoint hits bitrate budget and reconstructs high-SNR spectrum" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48000);

    var spec: [1024]f32 = @splat(0.0);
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

    // 1. Target band [1200, 1365] bits (~64 kbps mono @ 48 kHz) over 400 dense bins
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

    // 4. Wide acceptance band enclosing `bits_vbr` lands cleanly in-band without rate perturbation
    const bits_band = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, bits_vbr -| 200, bits_vbr + 200, 6144, false);
    try std.testing.expect(bits_band >= bits_vbr -| 200 and bits_band <= bits_vbr + 200);
    try std.testing.expect(measureSnr(&spec, &ch, long_tbl.offsets) > 24.5);

    // 5. Fast mode also satisfies the target budget and achieves high SNR
    const bits_fast = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, 2600, 2730, 6144, true);
    try std.testing.expect(bits_fast <= 2730);
    try std.testing.expect(measureSnr(&spec, &ch, long_tbl.offsets) > 22.0);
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

test "capToMaxBits finds non-muted delta via exact search and sanitizes non-finite spectrum lines" {
    const sfb = @import("../tables/sfb.zig");
    const bit_writer = @import("../bitstream/writer.zig");
    const long_tbl = sfb.longTableForRate(48000);

    var spec: [1024]f32 = @splat(0.0);
    for (0..320) |k| {
        const kf: f32 = @floatFromInt(k);
        spec[k] = 16000.0 * @sin(kf * 0.17) / (1.0 + kf * 0.015);
    }
    spec[8] = std.math.nan(f32);
    spec[9] = std.math.inf(f32);
    spec[10] = -std.math.inf(f32);

    var thresholds: [max_grouped_sfb]f32 = @splat(100.0);
    const inps = [_]ChannelQuantInput{.{
        .spectrum = &spec,
        .thresholds = &thresholds,
        .swb_offsets = long_tbl.offsets,
        .max_sfb = 40,
    }};
    const incs = [_]bool{true};

    var ch: frame.ChannelStream = .{};
    var chs = [_]*frame.ChannelStream{&ch};
    var scs = [_]ChannelQuantScratch{.{}};
    const cap_bits: u32 = 700;
    const bits = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, null, null, cap_bits, false);
    try std.testing.expect(bits <= cap_bits);
    try std.testing.expect(bits >= 450);

    var nonzero: usize = 0;
    for (ch.quantized[0..320]) |q| {
        if (q != 0) nonzero += 1;
    }
    try std.testing.expect(nonzero > 40);
    try std.testing.expectEqual(@as(i16, 0), ch.quantized[8]);
    try std.testing.expectEqual(@as(i16, 0), ch.quantized[9]);
    try std.testing.expectEqual(@as(i16, 0), ch.quantized[10]);

    var buf: [256]u8 = undefined;
    var bw = bit_writer.BitWriter.init(&buf);
    try frame.writeChannelStream(&bw, &ch, long_tbl.offsets, true);
    try std.testing.expectEqual(@as(usize, bits - 10), bw.totalBitsWritten());
}
