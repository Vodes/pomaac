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
const stereo = @import("../stereo/stereo.zig");
const simd = @import("../simd/ops.zig");
const pool = @import("../pool.zig");

pub const nmr_trellis = @import("nmr_trellis.zig");
pub const fast_quant = @import("fast_quant.zig");
pub const pns = @import("pns.zig");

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
            energy_v8 = simd.mulAdd(simd.F32x8, vx, vx, energy_v8);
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
            energy_v4 = simd.mulAdd(simd.F32x4, vx, vx, energy_v4);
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
    const d = simd.mulAdd(F, -p43, @as(F, @splat(gain)), abs_spec);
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

inline fn evalSmallPeakStep1(
    comptime N: usize,
    abs_p34: @Vector(N, f32),
    abs_spec: @Vector(N, f32),
    neg: @Vector(N, i16),
    inv_gain: f32,
    gain1: f32,
) struct { dist_sq: @Vector(N, f32), d_u8: @Vector(N, u8) } {
    const F = @Vector(N, f32);
    const U8 = @Vector(N, u8);
    const I16 = @Vector(N, i16);
    const scaled = abs_p34 * @as(F, @splat(inv_gain));
    const is_one = (scaled + @as(F, @splat(quant_tables.mse_magic_zero))) >= @as(F, @splat(1.0));
    const recon = @select(f32, is_one, @as(F, @splat(gain1)), @as(F, @splat(0.0)));
    const diff = abs_spec - recon;
    const signed_d = @select(u8, neg < @as(I16, @splat(0)), @as(U8, @splat(0)), @as(U8, @splat(2)));
    const d_u8 = @select(u8, is_one, signed_d, @as(U8, @splat(1)));
    return .{ .dist_sq = diff * diff, .d_u8 = d_u8 };
}

inline fn evalSmallPeakStep2(
    comptime N: usize,
    abs_p34: @Vector(N, f32),
    abs_spec: @Vector(N, f32),
    inv_gain: f32,
    gain1: f32,
    gain2: f32,
) struct { dist_sq: @Vector(N, f32), m_u8: @Vector(N, u8) } {
    const F = @Vector(N, f32);
    const U8 = @Vector(N, u8);
    const scaled = abs_p34 * @as(F, @splat(inv_gain));
    const is_one = (scaled + @as(F, @splat(quant_tables.mse_magic_zero))) >= @as(F, @splat(1.0));
    const is_two = (scaled + @as(F, @splat(quant_tables.mse_magic_one))) >= @as(F, @splat(2.0));
    const recon = @select(f32, is_two, @as(F, @splat(gain2)), @select(f32, is_one, @as(F, @splat(gain1)), @as(F, @splat(0.0))));
    const diff = abs_spec - recon;
    const m_u8 = @select(u8, is_two, @as(U8, @splat(2)), @select(u8, is_one, @as(U8, @splat(1)), @as(U8, @splat(0))));
    return .{ .dist_sq = diff * diff, .m_u8 = m_u8 };
}

inline fn evalSmallPeakStep34(
    comptime N: usize,
    abs_p34: @Vector(N, f32),
    abs_spec: @Vector(N, f32),
    neg: @Vector(N, i16),
    inv_gain: f32,
    gain1: f32,
    gain2: f32,
    gain3: f32,
    gain4: f32,
) struct { dist_sq: @Vector(N, f32), d_u8: @Vector(N, u8) } {
    const F = @Vector(N, f32);
    const U8 = @Vector(N, u8);
    const I16 = @Vector(N, i16);
    const scaled = abs_p34 * @as(F, @splat(inv_gain));
    const is_one = (scaled + @as(F, @splat(quant_tables.mse_magic_zero))) >= @as(F, @splat(1.0));
    const is_two = (scaled + @as(F, @splat(quant_tables.mse_magic_one))) >= @as(F, @splat(2.0));
    const is_three = (scaled + @as(F, @splat(quant_tables.mse_magic_two))) >= @as(F, @splat(3.0));
    const is_four = (scaled + @as(F, @splat(quant_tables.mse_magic_34))) >= @as(F, @splat(4.0));
    var recon = @select(f32, is_one, @as(F, @splat(gain1)), @as(F, @splat(0.0)));
    recon = @select(f32, is_two, @as(F, @splat(gain2)), recon);
    recon = @select(f32, is_three, @as(F, @splat(gain3)), recon);
    recon = @select(f32, is_four, @as(F, @splat(gain4)), recon);
    const diff = abs_spec - recon;
    var mag = @select(u8, is_one, @as(U8, @splat(1)), @as(U8, @splat(0)));
    mag = @select(u8, is_two, @as(U8, @splat(2)), mag);
    mag = @select(u8, is_three, @as(U8, @splat(3)), mag);
    mag = @select(u8, is_four, @as(U8, @splat(4)), mag);
    const four: U8 = @splat(4);
    const d_u8 = @select(u8, neg < @as(I16, @splat(0)), four - mag, four + mag);
    return .{ .dist_sq = diff * diff, .d_u8 = d_u8 };
}

/// Fast gather-free specialization of `evalBandRateDistortion(true, true, ...)` when the
/// exact band `peak_pow34 = max(|X|^(3/4))` and `band_energy = sum(|X|^2)` are known
/// (from `prepareBandSpectrum`). Produces bit-identical `max_abs` and `spec_bits` and
/// equivalent squared distortion while eliminating `pow43_table` gathers and `@intFromFloat`
/// for all `max_abs <= 4` evaluations and skipping sign reconstruction for `max_abs >= 5`.
pub fn evalBandRateDistortionWithPeak(
    scratch: *const ChannelQuantScratch,
    win_base: usize,
    g_len: usize,
    start: usize,
    end: usize,
    sf: u8,
    peak_pow34: f32,
    band_energy: f32,
) struct { dist: f32, spec_bits: u32, max_abs: u32 } {
    std.debug.assert((end - start) % 4 == 0);
    const inv_gain = quant_tables.inv_gain_pow34_table[sf];
    const scaled_peak = peak_pow34 * inv_gain;

    // 0: All lines quantize to zero.
    if (scaled_peak + quant_tables.mse_magic_zero < 1.0) {
        return .{ .dist = band_energy, .spec_bits = 0, .max_abs = 0 };
    }

    const gain = quant_tables.gain_table[sf];
    var dist_v8: simd.F32x8 = @splat(0.0);
    var dist_v4: simd.F32x4 = @splat(0.0);

    // 1: Exact `max_abs == 1` -> signed codebook 1, zero table gathers.
    if (scaled_peak + quant_tables.mse_magic_one < 2.0) {
        var d_buf: [256]u8 = undefined;
        std.debug.assert((end - start) * g_len <= d_buf.len);
        var count: usize = 0;
        for (0..g_len) |w| {
            const base = (win_base + w) * 128;
            var k: usize = start;
            while (k + 8 <= end) : (k += 8) {
                const st = evalSmallPeakStep1(
                    8,
                    scratch.abs_pow34[base + k ..][0..8].*,
                    scratch.abs_spec[base + k ..][0..8].*,
                    scratch.neg_mask[base + k ..][0..8].*,
                    inv_gain,
                    gain,
                );
                d_buf[count..][0..8].* = st.d_u8;
                count += 8;
                dist_v8 += st.dist_sq;
            }
            if (k + 4 <= end) {
                const st = evalSmallPeakStep1(
                    4,
                    scratch.abs_pow34[base + k ..][0..4].*,
                    scratch.abs_spec[base + k ..][0..4].*,
                    scratch.neg_mask[base + k ..][0..4].*,
                    inv_gain,
                    gain,
                );
                d_buf[count..][0..4].* = st.d_u8;
                count += 4;
                dist_v4 += st.dist_sq;
            }
        }
        return .{
            .dist = @reduce(.Add, dist_v8) + @reduce(.Add, dist_v4),
            .spec_bits = huffman.spectralBandBitsSigned1Offset(d_buf[0..count]),
            .max_abs = 1,
        };
    }

    // 2: Exact `max_abs == 2` -> unsigned codebook 3, zero table gathers, zero sign loads.
    if (scaled_peak + quant_tables.mse_magic_two < 3.0) {
        var m_buf: [256]u8 = undefined;
        std.debug.assert((end - start) * g_len <= m_buf.len);
        const gain2 = quant_tables.pow43_table[2] * gain;
        var count: usize = 0;
        for (0..g_len) |w| {
            const base = (win_base + w) * 128;
            var k: usize = start;
            while (k + 8 <= end) : (k += 8) {
                const st = evalSmallPeakStep2(
                    8,
                    scratch.abs_pow34[base + k ..][0..8].*,
                    scratch.abs_spec[base + k ..][0..8].*,
                    inv_gain,
                    gain,
                    gain2,
                );
                m_buf[count..][0..8].* = st.m_u8;
                count += 8;
                dist_v8 += st.dist_sq;
            }
            if (k + 4 <= end) {
                const st = evalSmallPeakStep2(
                    4,
                    scratch.abs_pow34[base + k ..][0..4].*,
                    scratch.abs_spec[base + k ..][0..4].*,
                    inv_gain,
                    gain,
                    gain2,
                );
                m_buf[count..][0..4].* = st.m_u8;
                count += 4;
                dist_v4 += st.dist_sq;
            }
        }
        return .{
            .dist = @reduce(.Add, dist_v8) + @reduce(.Add, dist_v4),
            .spec_bits = huffman.spectralBandBitsUnsigned3Mag(m_buf[0..count]),
            .max_abs = 2,
        };
    }

    // 3..4: Exact `max_abs in {3, 4}` -> signed codebook 5, zero table gathers.
    if (scaled_peak + quant_tables.mse_magic_34 < 5.0) {
        var d_buf: [256]u8 = undefined;
        std.debug.assert((end - start) * g_len <= d_buf.len);
        const gain2 = quant_tables.pow43_table[2] * gain;
        const gain3 = quant_tables.pow43_table[3] * gain;
        const gain4 = quant_tables.pow43_table[4] * gain;
        var count: usize = 0;
        for (0..g_len) |w| {
            const base = (win_base + w) * 128;
            var k: usize = start;
            while (k + 8 <= end) : (k += 8) {
                const st = evalSmallPeakStep34(
                    8,
                    scratch.abs_pow34[base + k ..][0..8].*,
                    scratch.abs_spec[base + k ..][0..8].*,
                    scratch.neg_mask[base + k ..][0..8].*,
                    inv_gain,
                    gain,
                    gain2,
                    gain3,
                    gain4,
                );
                d_buf[count..][0..8].* = st.d_u8;
                count += 8;
                dist_v8 += st.dist_sq;
            }
            if (k + 4 <= end) {
                const st = evalSmallPeakStep34(
                    4,
                    scratch.abs_pow34[base + k ..][0..4].*,
                    scratch.abs_spec[base + k ..][0..4].*,
                    scratch.neg_mask[base + k ..][0..4].*,
                    inv_gain,
                    gain,
                    gain2,
                    gain3,
                    gain4,
                );
                d_buf[count..][0..4].* = st.d_u8;
                count += 4;
                dist_v4 += st.dist_sq;
            }
        }
        const max_abs: u32 = if (scaled_peak + quant_tables.mse_magic_34 >= 4.0) 4 else 3;
        return .{
            .dist = @reduce(.Add, dist_v8) + @reduce(.Add, dist_v4),
            .spec_bits = huffman.spectralBandBitsSigned5Offset(d_buf[0..count]),
            .max_abs = max_abs,
        };
    }

    // >= 5: Unsigned codebooks 7 / 9 / 11 -> skip `neg_mask` loads and sign reconstruction.
    var mag_buf: [256]i16 = undefined;
    std.debug.assert((end - start) * g_len <= mag_buf.len);
    const max_q8: simd.F32x8 = @splat(@as(f32, @floatFromInt(quant_tables.max_quant_val)));
    const max_q4: simd.F32x4 = @splat(@as(f32, @floatFromInt(quant_tables.max_quant_val)));
    const inv_gain8: simd.F32x8 = @splat(inv_gain);
    const inv_gain4: simd.F32x4 = @splat(inv_gain);
    var max_mag8: @Vector(8, i16) = @splat(0);
    var max_mag4: @Vector(4, i16) = @splat(0);
    var count: usize = 0;

    for (0..g_len) |w| {
        const base = (win_base + w) * 128;
        var k: usize = start;
        while (k + 8 <= end) : (k += 8) {
            const scaled = @as(simd.F32x8, scratch.abs_pow34[base + k ..][0..8].*) * inv_gain8;
            const rounded = scaled + quant_tables.mseMagicVec(8, scaled);
            const mag_i32: @Vector(8, i32) = @intFromFloat(@min(rounded, max_q8));
            const mag: @Vector(8, i16) = @intCast(mag_i32);
            mag_buf[count..][0..8].* = mag;
            count += 8;
            max_mag8 = @max(max_mag8, mag);
            dist_v8 += dequantDistortionAbsVec(8, scratch.abs_spec[base + k ..][0..8].*, mag, gain);
        }
        if (k + 4 <= end) {
            const scaled = @as(simd.F32x4, scratch.abs_pow34[base + k ..][0..4].*) * inv_gain4;
            const rounded = scaled + quant_tables.mseMagicVec(4, scaled);
            const mag_i32: @Vector(4, i32) = @intFromFloat(@min(rounded, max_q4));
            const mag: @Vector(4, i16) = @intCast(mag_i32);
            mag_buf[count..][0..4].* = mag;
            count += 4;
            max_mag4 = @max(max_mag4, mag);
            dist_v4 += dequantDistortionAbsVec(4, scratch.abs_spec[base + k ..][0..4].*, mag, gain);
        }
    }

    const max_abs: u32 = @intCast(@max(@reduce(.Max, max_mag8), @reduce(.Max, max_mag4)));
    return .{
        .dist = @reduce(.Add, dist_v8) + @reduce(.Add, dist_v4),
        .spec_bits = huffman.bestSpectralBandBitsNear(true, mag_buf[0..count], max_abs),
        .max_abs = max_abs,
    };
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
            dist_v8 = simd.mulAdd(simd.F32x8, d, d, dist_v8);
            re_v8 = simd.mulAdd(simd.F32x8, recon, recon, re_v8);
        }
        if (k + 4 <= end) {
            const qv: @Vector(4, i16) = quantized[base + k ..][0..4].*;
            const mag_arr: [4]u16 = @abs(qv);
            var p43_arr: [4]f32 = undefined;
            inline for (0..4) |j| p43_arr[j] = quant_tables.pow43_table[mag_arr[j]];
            const recon = @as(simd.F32x4, p43_arr) * gain4;
            const d = scratch.abs_spec[base + k ..][0..4].* - recon;
            dist_v4 = simd.mulAdd(simd.F32x4, d, d, dist_v4);
            re_v4 = simd.mulAdd(simd.F32x4, recon, recon, re_v4);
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
            if (cb == 0 or cb == frame.noise_hcb or cb == 14 or cb == 15) {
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
///
/// When `pairs` is provided, zeroing a dual-PNS band (`L=13, R=13`) or the left channel of
/// an Intensity Stereo band (`R=14/15`) zeroes its CPE partner atomically so neither
/// half-PNS nor orphaned IS bands can be emitted.
pub fn enforceMaxBitsFallback(
    channels: []*frame.ChannelStream,
    inputs: []const ChannelQuantInput,
    include_ics_info: []const bool,
    fixed_overhead_bits: u32,
    max_bits: u32,
    pairs: []const pns.PairLink,
) u32 {
    std.debug.assert(channels.len <= 8);
    var ch_bits: [8]u32 = @splat(0);
    var ch_wg: [8]frame.WindowGroups = @splat(.{});
    var ch_cursor: [8]usize = @splat(0);
    var ch_had_nonzero: [8][max_grouped_sfb]bool = @splat(@splat(false));
    var cpe_partner: [8]?usize = @splat(null);
    var cpe_is_left: [8]bool = @splat(false);

    for (pairs) |pair| {
        const l: usize = pair.left_ch;
        const r: usize = pair.right_ch;
        if (l < channels.len and r < channels.len and l != r) {
            cpe_partner[l] = r;
            cpe_partner[r] = l;
            cpe_is_left[l] = true;
        }
    }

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
                if (cb == frame.noise_hcb or cb == 14 or cb == 15) continue;
                ch_had_nonzero[c][idx] = bandHasNonZero(&ch.quantized, wb, g_len, inp.swb_offsets[b], inp.swb_offsets[b + 1]);
            }
            wb += g_len;
        }
    }

    const recomputeChannel = struct {
        fn run(
            ch: *frame.ChannelStream,
            inp: ChannelQuantInput,
            inc: bool,
            wg: frame.WindowGroups,
            had_nz: *[max_grouped_sfb]bool,
        ) u32 {
            const bands: usize = ch.max_sfb;
            var first_sf: ?u8 = null;
            for (0..wg.count * bands) |idx| {
                if (had_nz[idx]) {
                    first_sf = ch.scalefactors[idx];
                    break;
                }
            }
            ch.global_gain = first_sf orelse 104;
            pns.clampChannelNoiseEnergies(ch, wg.count);
            stereo.clampChannelIntensityPositions(ch, wg.count);
            const sect_res = sections.optimizeChannelSections(ch, inp.swb_offsets, false);
            syncMergedZeroScalefactors(ch, had_nz, wg.count);
            const new_bits = frame.countChannelStreamBitsWithSections(
                ch,
                inc,
                sect_res.section_bits,
                sect_res.spectral_bits,
            );
            std.debug.assert(new_bits == frame.countChannelStreamBits(ch, inp.swb_offsets, inc));
            return new_bits;
        }
    }.run;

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

        var zeroed_idx: ?usize = null;
        var zeroed_cb: u4 = 0;
        while (ch_cursor[c] > 0) {
            ch_cursor[c] -= 1;
            const idx = ch_cursor[c];
            const cb = ch.codebooks[idx];
            const has_nz = (cb == frame.noise_hcb or cb == 14 or cb == 15) or ch_had_nonzero[c][idx];
            if (!has_nz) continue;

            const g = idx / bands;
            const b = idx % bands;
            zeroBand(&ch.quantized, wg.winBase(g), wg.lengths[g], inp.swb_offsets[b], inp.swb_offsets[b + 1]);
            ch_had_nonzero[c][idx] = false;
            ch.codebooks[idx] = 0;
            ch.intensity_positions[idx] = 0;
            ch.noise_energies[idx] = 0;
            zeroed_idx = idx;
            zeroed_cb = cb;
            break;
        }

        const z_idx = zeroed_idx orelse continue;

        const new_bits = recomputeChannel(ch, inp, include_ics_info[c], wg, &ch_had_nonzero[c]);
        total_bits = total_bits - ch_bits[c] + new_bits;
        ch_bits[c] = new_bits;

        if (cpe_partner[c]) |p| {
            const p_ch = channels[p];
            const p_wg = ch_wg[p];
            const p_bands: usize = p_ch.max_sfb;
            if (p_bands == bands and z_idx < p_wg.count * p_bands) {
                const p_cb = p_ch.codebooks[z_idx];
                const split_dual_pns = (zeroed_cb == frame.noise_hcb and p_cb == frame.noise_hcb);
                const orphan_is = (cpe_is_left[c] and (p_cb == 14 or p_cb == 15));
                if (split_dual_pns or orphan_is) {
                    const g = z_idx / p_bands;
                    const b = z_idx % p_bands;
                    zeroBand(&p_ch.quantized, p_wg.winBase(g), p_wg.lengths[g], inputs[p].swb_offsets[b], inputs[p].swb_offsets[b + 1]);
                    ch_had_nonzero[p][z_idx] = false;
                    p_ch.codebooks[z_idx] = 0;
                    p_ch.intensity_positions[z_idx] = 0;
                    p_ch.noise_energies[z_idx] = 0;
                    const p_new_bits = recomputeChannel(p_ch, inputs[p], include_ics_info[p], p_wg, &ch_had_nonzero[p]);
                    total_bits = total_bits - ch_bits[p] + p_new_bits;
                    ch_bits[p] = p_new_bits;
                }
            }
        }
    }

    return total_bits;
}

/// Clears any right-channel Intensity Stereo band (`cb == 14 / 15`) whose paired left
/// band quantized to `ZERO_HCB` (`0`), then re-clamps remaining IS differential deltas
/// and re-optimizes right-channel sections so no orphaned IS markers or `|delta| > 60`
/// chains reach the bitstream.
pub fn pruneOrphanedIntensityBands(
    left_ch: *const frame.ChannelStream,
    right_ch: *frame.ChannelStream,
    swb_offsets: []const u16,
) bool {
    const bands: usize = @min(left_ch.max_sfb, right_ch.max_sfb);
    if (bands == 0) return false;
    const wg = right_ch.windowGroups();
    var pruned = false;

    for (0..wg.count) |g| {
        for (0..bands) |b| {
            const idx = g * bands + b;
            const r_cb = right_ch.codebooks[idx];
            if ((r_cb == 14 or r_cb == 15) and left_ch.codebooks[idx] == 0) {
                right_ch.codebooks[idx] = 0;
                right_ch.intensity_positions[idx] = 0;
                pruned = true;
            }
        }
    }
    if (!pruned) return false;

    var had_nz: [max_grouped_sfb]bool = @splat(false);
    var wb: usize = 0;
    for (wg.slice(), 0..) |g_len_u8, g| {
        const g_len: usize = g_len_u8;
        for (0..right_ch.max_sfb) |b| {
            const idx = g * right_ch.max_sfb + b;
            const cb = right_ch.codebooks[idx];
            if (cb == 0 or cb == frame.noise_hcb or cb == 14 or cb == 15) continue;
            had_nz[idx] = bandHasNonZero(&right_ch.quantized, wb, g_len, swb_offsets[b], swb_offsets[b + 1]);
        }
        wb += g_len;
    }

    stereo.clampChannelIntensityPositions(right_ch, wg.count);
    _ = sections.optimizeChannelSections(right_ch, swb_offsets, false);
    syncMergedZeroScalefactors(right_ch, &had_nz, wg.count);
    return true;
}

/// Optional warm-start predictors and element topology supplied to the joint quantizer.
pub const QuantizeHint = struct {
    /// Previous-frame Lagrangian multiplier (`0.0` = no warm-start).
    warm_lambda: f32 = 0.0,
    /// Predicted variable side-info residual bits (`null` = use heuristic).
    side_bits_hint: ?i32 = null,
    /// CPE channel pairs for synchronized hard-cap fallback zeroing (PNS/IS).
    pairs: []const pns.PairLink = &.{},
    /// Optional intra-frame worker pool for per-channel curve building and commit.
    channel_pool: ?*pool.ChannelPool = null,
};

/// Post-quantization telemetry fed back to `RateController` for next-frame warm-starting.
pub const QuantizeFeedback = struct {
    /// Converged Lagrangian multiplier (`0.0` if skipped or fallback ran).
    final_lambda: f32 = 0.0,
    /// Measured variable side-info residual bits (`null` if fallback ran or inactive).
    side_bits: ?i32 = null,
};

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
    pns_ctx: ?pns.QuantPnsContext,
) u32 {
    return quantizeChannelsJointWithHints(
        channels,
        inputs,
        scratches,
        include_ics_info,
        fixed_overhead_bits,
        threshold_scale,
        low_bits,
        high_bits,
        max_bits,
        fast,
        pns_ctx,
        .{},
        null,
    );
}

/// Same as `quantizeChannelsJoint`, with optional warm-start hints and telemetry feedback.
pub fn quantizeChannelsJointWithHints(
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
    pns_ctx: ?pns.QuantPnsContext,
    hint: QuantizeHint,
    out_feedback: ?*QuantizeFeedback,
) u32 {
    std.debug.assert(channels.len == inputs.len);
    std.debug.assert(channels.len == scratches.len);
    std.debug.assert(channels.len == include_ics_info.len);
    if (out_feedback) |fb| fb.* = .{};
    if (channels.len == 0) return fixed_overhead_bits;

    if (!fast) {
        return nmr_trellis.quantizeChannelsJointNmrWithHints(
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
            hint,
            out_feedback,
        );
    }

    const pairs: []const pns.PairLink = if (hint.pairs.len > 0)
        hint.pairs
    else if (pns_ctx) |ctx|
        ctx.pairs
    else
        &.{};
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
        pairs,
    );
}

test {
    _ = nmr_trellis;
    _ = fast_quant;
    _ = pns;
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
    const bits_64 = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, 1200, 1365, 6144, false, null);
    try std.testing.expect(bits_64 <= 1365 and bits_64 >= 900);
    const snr_64 = measureSnr(&spec, &ch, long_tbl.offsets);
    try std.testing.expect(snr_64 > 14.0);

    // 2. Target band [2600, 2730] bits (~128 kbps mono @ 48 kHz): strictly higher SNR
    const bits_128 = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, 2600, 2730, 6144, false, null);
    try std.testing.expect(bits_128 <= 2730 and bits_128 > bits_64);
    const snr_128 = measureSnr(&spec, &ch, long_tbl.offsets);
    try std.testing.expect(snr_128 > snr_64 + 8.0);
    try std.testing.expect(snr_128 > 25.0);

    // 3. TVBR mode (`low_bits = null, high_bits = null`) meets 25 dB masking threshold directly
    const bits_vbr = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, null, null, 6144, false, null);
    try std.testing.expect(bits_vbr <= 6144);
    const snr_vbr = measureSnr(&spec, &ch, long_tbl.offsets);
    try std.testing.expect(snr_vbr > 24.5);

    // 4. Wide acceptance band enclosing `bits_vbr` lands cleanly in-band without rate perturbation
    const bits_band = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, bits_vbr -| 200, bits_vbr + 200, 6144, false, null);
    try std.testing.expect(bits_band >= bits_vbr -| 200 and bits_band <= bits_vbr + 200);
    try std.testing.expect(measureSnr(&spec, &ch, long_tbl.offsets) > 24.5);

    // 5. Fast mode also satisfies the target budget and achieves high SNR
    const bits_fast = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, 2600, 2730, 6144, true, null);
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
        const bits = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, null, null, tight_cap, false, null);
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
        const bits = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, 200, 250, tight_cap, false, null);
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
    const bits = quantizeChannelsJoint(&chs, &inps, &scs, &incs, 10, 1.0, null, null, cap_bits, false, null);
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

test "evalBandRateDistortionWithPeak matches general evalBandRateDistortion across all peak regimes" {
    var spec: [1024]f32 = @splat(0.0);
    // Construct a varied signed spectrum covering 2 grouped short windows of width 12 (8 + 4 remainder)
    // and a long band of width 24.
    for (0..2) |w| {
        const base = w * 128;
        for (0..24) |k| {
            const kf: f32 = @floatFromInt(w * 24 + k + 1);
            const sign: f32 = if ((k + w) % 3 == 0) -1.0 else 1.0;
            spec[base + k] = sign * (0.25 + 1.9 * @abs(@sin(kf * 0.73)) * kf);
        }
    }

    var sc: ChannelQuantScratch = .{};
    const spans = [_]struct { win_base: usize, g_len: usize, start: usize, end: usize }{
        .{ .win_base = 0, .g_len = 1, .start = 0, .end = 24 },
        .{ .win_base = 0, .g_len = 2, .start = 0, .end = 12 },
    };

    var saw_0 = false;
    var saw_1 = false;
    var saw_2 = false;
    var saw_34 = false;
    var saw_ge5 = false;

    for (spans) |sp| {
        const stats = prepareBandSpectrum(&spec, &sc, sp.win_base, sp.g_len, sp.start, sp.end);
        const min_sf = quant_tables.minScalefactorForPeakPow34(stats.peak_pow34);
        const zero_sf = @min(quant_tables.zeroScalefactorForPeakPow34(stats.peak_pow34) + 2, 255);
        var sf: u32 = min_sf;
        while (sf <= zero_sf) : (sf += 1) {
            const sf_u8: u8 = @intCast(sf);
            const ref = evalBandRateDistortion(true, true, &sc, sp.win_base, sp.g_len, sp.start, sp.end, sf_u8);
            const fast = evalBandRateDistortionWithPeak(&sc, sp.win_base, sp.g_len, sp.start, sp.end, sf_u8, stats.peak_pow34, stats.energy);
            try std.testing.expectEqual(ref.max_abs, fast.max_abs);
            try std.testing.expectEqual(ref.spec_bits, fast.spec_bits);
            const tol: f32 = @max(1e-4, ref.dist * 1e-5);
            try std.testing.expect(@abs(ref.dist - fast.dist) <= tol);
            if (ref.max_abs == 0) saw_0 = true;
            if (ref.max_abs == 1) saw_1 = true;
            if (ref.max_abs == 2) saw_2 = true;
            if (ref.max_abs == 3 or ref.max_abs == 4) saw_34 = true;
            if (ref.max_abs >= 5) saw_ge5 = true;
        }
    }
    try std.testing.expect(saw_0 and saw_1 and saw_2 and saw_34 and saw_ge5);
}

test "enforceMaxBitsFallback keeps CPE dual-PNS and IS partner invariants atomic" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48_000);
    const max_sfb: u8 = 16;

    var spec_l: [1024]f32 = @splat(0.0);
    var spec_r: [1024]f32 = @splat(0.0);
    var thr_l: [max_grouped_sfb]f32 = @splat(1.0);
    var thr_r: [max_grouped_sfb]f32 = @splat(1.0);
    var ch_l: frame.ChannelStream = .{};
    var ch_r: frame.ChannelStream = .{};
    ch_l.window_sequence = .only_long;
    ch_r.window_sequence = .only_long;
    ch_l.max_sfb = max_sfb;
    ch_r.max_sfb = max_sfb;
    ch_l.global_gain = 104;
    ch_r.global_gain = 104;

    // Populate bands 0..9 on both channels with quantized values, band 10 with dual-PNS,
    // and band 12 with Intensity Stereo (L quantized, R cb=15).
    for (0..10) |b| {
        const s = long_tbl.offsets[b];
        const e = long_tbl.offsets[b + 1];
        for (s..e) |k| {
            ch_l.quantized[k] = 5;
            ch_r.quantized[k] = 4;
            spec_l[k] = 50.0;
            spec_r[k] = 40.0;
        }
        ch_l.codebooks[b] = 5;
        ch_r.codebooks[b] = 5;
        ch_l.scalefactors[b] = 104;
        ch_r.scalefactors[b] = 104;
    }
    ch_l.codebooks[10] = frame.noise_hcb;
    ch_r.codebooks[10] = frame.noise_hcb;
    ch_l.scalefactors[10] = 60;
    ch_r.scalefactors[10] = 60;

    for (long_tbl.offsets[12]..long_tbl.offsets[13]) |k| {
        ch_l.quantized[k] = 7;
        spec_l[k] = 70.0;
    }
    ch_l.codebooks[12] = 7;
    ch_l.scalefactors[12] = 104;
    ch_r.codebooks[12] = 15;
    ch_r.intensity_positions[12] = 2;

    _ = sections.optimizeChannelSections(&ch_l, long_tbl.offsets, false);
    _ = sections.optimizeChannelSections(&ch_r, long_tbl.offsets, false);

    var chs = [_]*frame.ChannelStream{ &ch_l, &ch_r };
    const inps = [_]ChannelQuantInput{
        .{ .spectrum = &spec_l, .thresholds = &thr_l, .swb_offsets = long_tbl.offsets, .max_sfb = max_sfb },
        .{ .spectrum = &spec_r, .thresholds = &thr_r, .swb_offsets = long_tbl.offsets, .max_sfb = max_sfb },
    };
    const incs = [_]bool{ true, false };
    var ms_info: frame.MidSideInfo = .{};
    const pairs = [_]pns.PairLink{.{ .left_ch = 0, .right_ch = 1, .ms_info = &ms_info }};

    // Tight cap forces fallback to zero down past band 12 (IS) and band 10 (dual-PNS).
    const initial_bits = 16 +
        frame.countChannelStreamBits(&ch_l, long_tbl.offsets, true) +
        frame.countChannelStreamBits(&ch_r, long_tbl.offsets, false);
    const cap_bits: u32 = initial_bits / 2;
    const final_bits = enforceMaxBitsFallback(&chs, &inps, &incs, 16, cap_bits, &pairs);
    try std.testing.expect(final_bits <= cap_bits);

    for (0..max_sfb) |b| {
        const l_cb = ch_l.codebooks[b];
        const r_cb = ch_r.codebooks[b];
        // Never leave half-PNS on a CPE band.
        try std.testing.expectEqual(l_cb == frame.noise_hcb, r_cb == frame.noise_hcb);
        // Never leave an orphaned IS band when left channel was zeroed.
        if (r_cb == 14 or r_cb == 15) {
            try std.testing.expect(l_cb != 0);
        }
    }
}

test "pruneOrphanedIntensityBands and enforceMaxBitsFallback keep IS deltas within +/-60" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48000);
    const max_sfb: u8 = 20;

    // 1. pruneOrphanedIntensityBands clears band 10 (left == 0) and reclamps band 12 (+100 -> +60).
    {
        var ch_l: frame.ChannelStream = .{};
        var ch_r: frame.ChannelStream = .{};
        ch_l.max_sfb = max_sfb;
        ch_r.max_sfb = max_sfb;

        // Band 10: left quantized to zero, right has stale IS pos +50.
        ch_l.codebooks[10] = 0;
        ch_r.codebooks[10] = 15;
        ch_r.intensity_positions[10] = 50;

        // Band 12: left active, right chained IS pos +100 (delta +50 from band 10, but +100 from 0!).
        for (long_tbl.offsets[12]..long_tbl.offsets[13]) |k| {
            ch_l.quantized[k] = 3;
        }
        ch_l.codebooks[12] = 5;
        ch_l.scalefactors[12] = 104;
        ch_r.codebooks[12] = 15;
        ch_r.intensity_positions[12] = 100;

        try std.testing.expect(pruneOrphanedIntensityBands(&ch_l, &ch_r, long_tbl.offsets));
        try std.testing.expectEqual(@as(u4, 0), ch_r.codebooks[10]);
        try std.testing.expectEqual(@as(u4, 15), ch_r.codebooks[12]);
        try std.testing.expectEqual(@as(i16, 60), ch_r.intensity_positions[12]);
        _ = frame.countChannelStreamBits(&ch_r, long_tbl.offsets, false);
    }

    // 2. enforceMaxBitsFallback with chained IS (+50 on band 10, +100 on band 12) when band 10 is cleared
    //    (e.g. if band 10 had high bit cost on left or right gets pruned) never exceeds +/-60.
    {
        var ch_l: frame.ChannelStream = .{};
        var ch_r: frame.ChannelStream = .{};
        ch_l.max_sfb = max_sfb;
        ch_r.max_sfb = max_sfb;
        var spec_l: [1024]f32 = @splat(0.0);
        var spec_r: [1024]f32 = @splat(0.0);
        var thr_l: [max_grouped_sfb]f32 = @splat(1.0);
        var thr_r: [max_grouped_sfb]f32 = @splat(1.0);

        for (0..10) |b| {
            for (long_tbl.offsets[b]..long_tbl.offsets[b + 1]) |k| {
                ch_l.quantized[k] = 5;
                ch_r.quantized[k] = 5;
                spec_l[k] = 50.0;
                spec_r[k] = 50.0;
            }
            ch_l.codebooks[b] = 7;
            ch_r.codebooks[b] = 7;
            ch_l.scalefactors[b] = 104;
            ch_r.scalefactors[b] = 104;
        }
        // Chained IS bands on right: +50 (band 10), +100 (band 12).
        for (long_tbl.offsets[10]..long_tbl.offsets[11]) |k| ch_l.quantized[k] = 4;
        ch_l.codebooks[10] = 5;
        ch_l.scalefactors[10] = 104;
        ch_r.codebooks[10] = 15;
        ch_r.intensity_positions[10] = 50;

        for (long_tbl.offsets[12]..long_tbl.offsets[13]) |k| ch_l.quantized[k] = 4;
        ch_l.codebooks[12] = 5;
        ch_l.scalefactors[12] = 104;
        ch_r.codebooks[12] = 15;
        ch_r.intensity_positions[12] = 100;

        _ = sections.optimizeChannelSections(&ch_l, long_tbl.offsets, false);
        _ = sections.optimizeChannelSections(&ch_r, long_tbl.offsets, false);

        var chs = [_]*frame.ChannelStream{ &ch_l, &ch_r };
        const inps = [_]ChannelQuantInput{
            .{ .spectrum = &spec_l, .thresholds = &thr_l, .swb_offsets = long_tbl.offsets, .max_sfb = max_sfb },
            .{ .spectrum = &spec_r, .thresholds = &thr_r, .swb_offsets = long_tbl.offsets, .max_sfb = max_sfb },
        };
        const incs = [_]bool{ true, false };
        var ms_info: frame.MidSideInfo = .{};
        const pairs = [_]pns.PairLink{.{ .left_ch = 0, .right_ch = 1, .ms_info = &ms_info }};

        const init_bits = 16 +
            frame.countChannelStreamBits(&ch_l, long_tbl.offsets, true) +
            frame.countChannelStreamBits(&ch_r, long_tbl.offsets, false);
        const cap_bits = init_bits - 20;
        const out_bits = enforceMaxBitsFallback(&chs, &inps, &incs, 16, cap_bits, &pairs);
        try std.testing.expect(out_bits <= cap_bits);
        // Must survive bit counting (which asserts |delta| <= 60).
        _ = frame.countChannelStreamBits(&ch_r, long_tbl.offsets, false);
    }
}
