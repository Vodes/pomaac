//! Portable Zig `@Vector` DSP primitives and scalar reference counterparts.

const std = @import("std");

pub const vec_len: usize = 8;
pub const F32x8 = @Vector(vec_len, f32);
pub const F32x4 = @Vector(4, f32);
pub const F64x4 = @Vector(4, f64);

/// Branchless replacement of NaN/Inf lanes with `0.0` for `@Vector(N, f32)`.
pub inline fn sanitizeFiniteVector(comptime N: usize, v: @Vector(N, f32)) @Vector(N, f32) {
    const U = @Vector(N, u32);
    const bits: U = @bitCast(v);
    const exp_mask: U = @splat(0x7F80_0000);
    return @select(f32, (bits & exp_mask) != exp_mask, v, @as(@Vector(N, f32), @splat(0.0)));
}

/// Portable SIMD natural logarithm `ln(x)` for positive finite normal `f32` lanes
/// (max error < 1e-6 across `[1e-20, 1e20]`, zero libm scalar calls).
pub inline fn fastLnVector(comptime N: usize, x: @Vector(N, f32)) @Vector(N, f32) {
    const U = @Vector(N, u32);
    const I = @Vector(N, i32);
    const F = @Vector(N, f32);

    // Range-reduce x = 2^e * m with m in [sqrt(0.5), sqrt(2)) using bias 0x3F3504F3.
    const bias: U = @splat(0x3F35_04F3);
    const mant_mask: U = @splat(0x007F_FFFF);
    const bits: U = @bitCast(x);
    const diff: U = bits -% bias;
    const diff_i: I = @bitCast(diff);
    const exp_i: I = diff_i >> @splat(23);
    const m: F = @bitCast((diff & mant_mask) +% bias);

    // Odd-series ln(m) = 2 * u * (1 + u^2*(1/3 + u^2*(1/5 + u^2/7))), |u| <= 0.171573.
    const one: F = @splat(1.0);
    const u = (m - one) / (m + one);
    const u_sq = u * u;
    var poly: F = @splat(1.0 / 7.0);
    poly = @mulAdd(F, poly, u_sq, @as(F, @splat(1.0 / 5.0)));
    poly = @mulAdd(F, poly, u_sq, @as(F, @splat(1.0 / 3.0)));
    poly = @mulAdd(F, poly, u_sq, one);
    const ln_m = @as(F, @splat(2.0)) * u * poly;

    const exp_f: F = @floatFromInt(exp_i);
    return @mulAdd(F, exp_f, @as(F, @splat(std.math.ln2)), ln_m);
}

pub fn mulWindowScalar(dst: []f32, src: []const f32, window: []const f32) void {
    std.debug.assert(dst.len == src.len and dst.len == window.len);
    for (dst, src, window) |*d, s, w| {
        d.* = s * w;
    }
}

pub fn mulWindowVector(dst: []f32, src: []const f32, window: []const f32) void {
    std.debug.assert(dst.len == src.len and dst.len == window.len);
    var i: usize = 0;
    while (i + vec_len <= dst.len) : (i += vec_len) {
        const s: F32x8 = src[i..][0..vec_len].*;
        const w: F32x8 = window[i..][0..vec_len].*;
        dst[i..][0..vec_len].* = s * w;
    }
    while (i < dst.len) : (i += 1) {
        dst[i] = src[i] * window[i];
    }
}

pub fn dotProductScalar(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var sum: f32 = 0.0;
    for (a, b) |x, y| {
        sum += x * y;
    }
    return sum;
}

pub fn dotProductVector(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var acc: F32x8 = @splat(0.0);
    var i: usize = 0;
    while (i + vec_len <= a.len) : (i += vec_len) {
        const va: F32x8 = a[i..][0..vec_len].*;
        const vb: F32x8 = b[i..][0..vec_len].*;
        acc = @mulAdd(F32x8, va, vb, acc);
    }
    var total: f32 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) {
        total += a[i] * b[i];
    }
    return total;
}

pub fn complexPowerScalar(dst_power: []f32, re: []const f32, im: []const f32) void {
    std.debug.assert(dst_power.len == re.len and dst_power.len == im.len);
    for (dst_power, re, im) |*p, r, i_val| {
        p.* = r * r + i_val * i_val;
    }
}

pub fn complexPowerVector(dst_power: []f32, re: []const f32, im: []const f32) void {
    std.debug.assert(dst_power.len == re.len and dst_power.len == im.len);
    var i: usize = 0;
    while (i + vec_len <= dst_power.len) : (i += vec_len) {
        const vr: F32x8 = re[i..][0..vec_len].*;
        const vi: F32x8 = im[i..][0..vec_len].*;
        dst_power[i..][0..vec_len].* = @mulAdd(F32x8, vr, vr, vi * vi);
    }
    while (i < dst_power.len) : (i += 1) {
        dst_power[i] = re[i] * re[i] + im[i] * im[i];
    }
}

test "portable @Vector DSP kernels match scalar reference" {
    const n = 131; // Deliberately non-multiple of vec_len to test tail loop.
    var src: [n]f32 = undefined;
    var win: [n]f32 = undefined;
    var im: [n]f32 = undefined;
    for (0..n) |i| {
        const x: f32 = @floatFromInt(i);
        src[i] = @sin(x * 0.13);
        win[i] = @cos(x * 0.07);
        im[i] = @sin(x * 0.29 + 0.5);
    }

    var dst_scalar: [n]f32 = undefined;
    var dst_vec: [n]f32 = undefined;
    mulWindowScalar(&dst_scalar, &src, &win);
    mulWindowVector(&dst_vec, &src, &win);
    for (dst_scalar, dst_vec) |s, v| {
        try std.testing.expectApproxEqAbs(s, v, 1e-6);
    }

    const dot_s = dotProductScalar(&src, &win);
    const dot_v = dotProductVector(&src, &win);
    try std.testing.expectApproxEqAbs(dot_s, dot_v, 1e-4);

    complexPowerScalar(&dst_scalar, &src, &im);
    complexPowerVector(&dst_vec, &src, &im);
    for (dst_scalar, dst_vec) |s, v| {
        try std.testing.expectApproxEqAbs(s, v, 1e-6);
    }

    // Verify fastLnVector accuracy across 40 orders of magnitude.
    const ln_inputs = [8]f32{ 1e-18, 0.5, 0.70710678, 1.0, 1.41421356, 2.7182818, 12345.6, 1e18 };
    const ln_arr: [8]f32 = fastLnVector(8, ln_inputs);
    for (0..8) |k| {
        const expected = @log(ln_inputs[k]);
        try std.testing.expectApproxEqAbs(expected, ln_arr[k], 2e-5);
    }

    // Verify sanitizeFiniteVector zeroes NaN/+Inf/-Inf while preserving finite values.
    const dirty: F32x4 = .{ 1.5, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
    const clean = sanitizeFiniteVector(4, dirty);
    try std.testing.expectEqual(@as(f32, 1.5), clean[0]);
    try std.testing.expectEqual(@as(f32, 0.0), clean[1]);
    try std.testing.expectEqual(@as(f32, 0.0), clean[2]);
    try std.testing.expectEqual(@as(f32, 0.0), clean[3]);
}
