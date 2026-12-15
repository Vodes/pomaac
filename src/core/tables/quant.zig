//! Compile-time quantization and dequantization lookup tables for ISO/IEC 14496-3 AAC-LC.
//!
//! ISO/IEC 14496-3 dequantization:
//!   `X_hat = sign(q) * |q|^(4/3) * 2^((sf - 100) / 4)`
//!
//! Forward quantization with precomputed `|X|^(3/4)`:
//!   `q = floor(|X|^(3/4) * 2^(-3 * (sf - 100) / 16) + magic)`

const std = @import("std");
const huffman = @import("huffman.zig");

pub const max_quant_val: usize = @intCast(huffman.max_quantized_magnitude); // 8191
pub const quant_magic: f32 = 0.4054;
/// Exact MSE-optimal decision boundaries in `|X|^(3/4)` space.
pub const mse_magic_zero: f32 = 0.4053964425;
pub const mse_magic_one: f32 = 0.471989;
pub const mse_magic_two: f32 = 0.483281;
pub const mse_magic_34: f32 = 0.4893;
pub const mse_magic_hi: f32 = 0.4960;
pub const sf_offset: i32 = 100;
pub const sf_count: usize = 256;

/// Branchless zero-division SIMD MSE-optimal rounding offset in `|X|^(3/4)` space.
/// Exact (`0.40539644`, `0.471989`, `0.483281`) for `q = 0, 1, 2` and within `< 0.004`
/// of exact MSE-optimal borders across `q = 3..8191` with zero divisions or gathers.
pub inline fn mseMagicVec(comptime N: usize, scaled: @Vector(N, f32)) @Vector(N, f32) {
    const F = @Vector(N, f32);
    var m: F = @select(f32, scaled < @as(F, @splat(5.0)), @as(F, @splat(mse_magic_34)), @as(F, @splat(mse_magic_hi)));
    m = @select(f32, scaled < @as(F, @splat(3.0)), @as(F, @splat(mse_magic_two)), m);
    m = @select(f32, scaled < @as(F, @splat(2.0)), @as(F, @splat(mse_magic_one)), m);
    return @select(f32, scaled < @as(F, @splat(1.0)), @as(F, @splat(mse_magic_zero)), m);
}

/// `i^(4/3)` for `i in 0..8191`, generated at comptime.
pub const pow43_table: [max_quant_val + 1]f32 = blk: {
    @setEvalBranchQuota(100_000);
    var tbl: [max_quant_val + 1]f32 = undefined;
    tbl[0] = 0.0;
    for (1..max_quant_val + 1) |i| {
        const x: f64 = @floatFromInt(i);
        // x^(4/3) = x * cbrt(x)
        tbl[i] = @floatCast(x * std.math.cbrt(x));
    }
    break :blk tbl;
};

/// `2^((sf - 100) / 4)` for `sf in 0..255`.
pub const gain_table: [sf_count]f32 = blk: {
    @setEvalBranchQuota(20_000);
    var tbl: [sf_count]f32 = undefined;
    for (0..sf_count) |sf| {
        const exp: f64 = @as(f64, @floatFromInt(@as(i32, @intCast(sf)) - sf_offset)) * 0.25;
        tbl[sf] = @floatCast(@exp2(exp));
    }
    break :blk tbl;
};

/// `2^(-3 * (sf - 100) / 16)` = `gain(sf)^(-3/4)` for `sf in 0..255`.
pub const inv_gain_pow34_table: [sf_count]f32 = blk: {
    @setEvalBranchQuota(20_000);
    var tbl: [sf_count]f32 = undefined;
    for (0..sf_count) |sf| {
        const exp: f64 = @as(f64, @floatFromInt(@as(i32, @intCast(sf)) - sf_offset)) * (-3.0 / 16.0);
        tbl[sf] = @floatCast(@exp2(exp));
    }
    break :blk tbl;
};

/// Fast, overflow-free `x^(3/4)` = `sqrt(x) * sqrt(sqrt(x))` for nonnegative finite `x`.
pub inline fn pow34(abs_x: f32) f32 {
    if (!std.math.isFinite(abs_x) or abs_x <= 0.0) return 0.0;
    const s = @sqrt(abs_x);
    return s * @sqrt(s);
}

/// Computes the smallest legal scalefactor `sf in 0..255` such that a coefficient
/// with `peak_pow34 = |X_max|^(3/4)` quantizes to `<= 8191` under both standard
/// (`0.4054`) and per-level MSE-optimal rounding (`<= 0.5`).
pub fn minScalefactorForPeakPow34(peak_pow34: f32) u8 {
    if (!(peak_pow34 > 0.0)) return 0;
    if (!std.math.isFinite(peak_pow34)) return 255;
    // Need: peak_pow34 * 2^(-3*(sf-100)/16) + 0.5 < 8192.0  =>  peak_pow34 * inv_gain < 8191.5
    const limit: f32 = @as(f32, @floatFromInt(max_quant_val)) + 0.5;
    if (peak_pow34 * inv_gain_pow34_table[0] < limit) return 0;
    const sf_f = @as(f32, @floatFromInt(sf_offset)) + (16.0 / 3.0) * @log2(peak_pow34 / limit);
    var sf: i32 = @intFromFloat(std.math.clamp(@ceil(sf_f), 0.0, 255.0));
    // Double-check against actual table multiplication to guard against rounding at the edge.
    while (sf < 255 and (peak_pow34 * inv_gain_pow34_table[@intCast(sf)] + 0.5) >= @as(f32, @floatFromInt(max_quant_val + 1))) {
        sf += 1;
    }
    return @intCast(sf);
}

/// Computes the smallest scalefactor `sf in 0..256` at which a band with peak
/// `peak_pow34` quantizes completely to zero (`scaled + mse_magic_zero < 1.0`).
/// Returns `256` if even `sf = 255` produces a non-zero coefficient.
pub fn zeroScalefactorForPeakPow34(peak_pow34: f32) u16 {
    if (!(peak_pow34 > 0.0)) return 0;
    if (!std.math.isFinite(peak_pow34)) return 256;
    const zero_thresh: f32 = 1.0 - mse_magic_zero;
    if (peak_pow34 * inv_gain_pow34_table[0] < zero_thresh) return 0;
    const sf_f = @as(f32, @floatFromInt(sf_offset)) + (16.0 / 3.0) * @log2(peak_pow34 / zero_thresh);
    if (!std.math.isFinite(sf_f) or sf_f >= 256.0) return 256;
    var sf: i32 = @intFromFloat(std.math.clamp(@floor(sf_f), 0.0, 256.0));
    while (sf > 0 and (peak_pow34 * inv_gain_pow34_table[@intCast(sf - 1)] + mse_magic_zero) < 1.0) {
        sf -= 1;
    }
    while (sf < 256 and (peak_pow34 * inv_gain_pow34_table[@intCast(sf)] + mse_magic_zero) >= 1.0) {
        sf += 1;
    }
    return @intCast(sf);
}

/// Quantizes a single coefficient given its precomputed `|X|^(3/4)`, original sign, and `sf`.
pub inline fn quantizeLine(abs_pow34: f32, negative: bool, sf: u8) i16 {
    if (!std.math.isFinite(abs_pow34) or abs_pow34 <= 0.0) return 0;
    return quantizeLineWithInvGain(abs_pow34, negative, inv_gain_pow34_table[sf]);
}

/// Fast quantization helper for callers that already sanitized `abs_pow34 >= 0`
/// (finite) and preloaded `inv_gain = inv_gain_pow34_table[sf]`.
pub inline fn quantizeLineWithInvGain(abs_pow34: f32, negative: bool, inv_gain: f32) i16 {
    std.debug.assert(std.math.isFinite(abs_pow34) and abs_pow34 >= 0.0);
    const scaled = abs_pow34 * inv_gain;
    const mag_i: i32 = @intFromFloat(@min(scaled + quant_magic, @as(f32, @floatFromInt(max_quant_val))));
    return @intCast(if (negative) -mag_i else mag_i);
}

/// Dequantizes a single quantized integer line at scalefactor `sf`.
pub inline fn dequantizeLine(q: i16, sf: u8) f32 {
    return dequantizeLineWithGain(q, gain_table[sf]);
}

/// Fast dequantization helper for callers that preloaded `gain = gain_table[sf]`.
pub inline fn dequantizeLineWithGain(q: i16, gain: f32) f32 {
    const mag: usize = @intCast(@abs(q));
    const val = pow43_table[mag] * gain;
    return if (q < 0) -val else val;
}

test "comptime quantizer LUTs satisfy round-trip and overflow-protection invariants" {
    try std.testing.expectApproxEqRel(@as(f32, 1.0), gain_table[100], 1e-6);
    try std.testing.expectApproxEqRel(@as(f32, 2.0), gain_table[104], 1e-6);
    try std.testing.expectApproxEqRel(@as(f32, 1.0), inv_gain_pow34_table[100], 1e-6);
    try std.testing.expectApproxEqRel(@as(f32, 16.0), pow43_table[8], 1e-5);
    try std.testing.expectApproxEqRel(@as(f32, 8.0), pow34(16.0), 1e-5);

    // Round-trip accuracy check for typical MDCT magnitudes
    const samples = [_]f32{ 12.5, -250.0, 4096.0, -32768.0, 250000.0 };
    for (samples) |x| {
        const p34 = pow34(@abs(x));
        const sf = minScalefactorForPeakPow34(p34);
        const q = quantizeLine(p34, x < 0.0, sf);
        try std.testing.expect(@abs(q) <= max_quant_val);
        const recon = dequantizeLine(q, sf);
        try std.testing.expectApproxEqRel(x, recon, 0.01);
    }

    // Pure ISO 0.4054 rounding threshold (`1.0 - 0.4054 = 0.5946`) at `sf = 100` (`inv_gain = 1.0`).
    try std.testing.expectEqual(@as(i16, 0), quantizeLine(0.59, false, 100));
    try std.testing.expectEqual(@as(i16, 1), quantizeLine(0.60, false, 100));
    try std.testing.expectEqual(@as(i16, -1), quantizeLine(0.60, true, 100));

    // Non-finite and extreme inputs must never panic or produce out-of-range outputs.
    try std.testing.expectEqual(@as(f32, 0.0), pow34(std.math.nan(f32)));
    try std.testing.expectEqual(@as(f32, 0.0), pow34(std.math.inf(f32)));
    try std.testing.expect(std.math.isFinite(pow34(1e30)));
    try std.testing.expectEqual(@as(u8, 0), minScalefactorForPeakPow34(std.math.nan(f32)));
    try std.testing.expectEqual(@as(u8, 255), minScalefactorForPeakPow34(std.math.inf(f32)));
    try std.testing.expectEqual(@as(i16, 0), quantizeLine(std.math.nan(f32), false, 100));
    try std.testing.expectEqual(@as(i16, 0), quantizeLine(std.math.inf(f32), false, 100));
    try std.testing.expectEqual(@as(i16, 8191), quantizeLine(1e30, false, 0));
    try std.testing.expectEqual(@as(i16, -8191), quantizeLine(1e30, true, 0));

    // Verify branchless zero-division MSE border approximation accuracy across q = 0..63.
    for (0..64) |q| {
        const q0: f64 = @floatFromInt(q);
        const q1: f64 = @floatFromInt(q + 1);
        const mid = 0.5 * (q0 * std.math.cbrt(q0) + q1 * std.math.cbrt(q1));
        const s = @sqrt(mid);
        const exact_magic: f32 = @floatCast(q1 - s * @sqrt(s));
        const border: f32 = @as(f32, @floatFromInt(q + 1)) - exact_magic;
        const approx = mseMagicVec(1, @as(@Vector(1, f32), .{border}))[0];
        const tol: f32 = if (q <= 2) 1e-4 else 4.5e-3;
        try std.testing.expectApproxEqAbs(exact_magic, approx, tol);
    }

    // Verify zeroScalefactorForPeakPow34 boundary exactness and non-finite edge cases.
    try std.testing.expectEqual(@as(u16, 0), zeroScalefactorForPeakPow34(std.math.nan(f32)));
    try std.testing.expectEqual(@as(u16, 256), zeroScalefactorForPeakPow34(std.math.inf(f32)));
    const zsf = zeroScalefactorForPeakPow34(pow34(100.0));
    try std.testing.expect(zsf > 0 and zsf < 256);
    try std.testing.expectEqual(@as(i16, 0), quantizeLine(pow34(100.0), false, @intCast(zsf)));
    try std.testing.expect(quantizeLine(pow34(100.0), false, @intCast(zsf - 1)) >= 1);
}
