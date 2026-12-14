//! Portable Zig `@Vector` DSP primitives and scalar reference counterparts.

const std = @import("std");

pub const vec_len: usize = 8;
pub const F32x8 = @Vector(vec_len, f32);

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
}
