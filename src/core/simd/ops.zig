//! Portable Zig `@Vector` DSP primitives and scalar reference counterparts.

const std = @import("std");
const builtin = @import("builtin");

pub const vec_len: usize = 8;
pub const F32x8 = @Vector(vec_len, f32);
pub const F32x4 = @Vector(4, f32);
pub const F64x4 = @Vector(4, f64);

/// True when the compile target provides native hardware FMA instructions and
/// does not scalarize `@mulAdd` into libm `fma()`/`fmaf()` calls.
pub const has_fast_fma: bool = switch (builtin.cpu.arch) {
    .x86, .x86_64 => std.Target.x86.featureSetHas(builtin.cpu.features, .fma) or
        std.Target.x86.featureSetHas(builtin.cpu.features, .fma4),
    .aarch64, .aarch64_be => true,
    .powerpc64, .powerpc64le => true,
    .riscv64 => std.Target.riscv.featureSetHas(builtin.cpu.features, .d),
    else => false,
};

/// Fast multiply-add (`a * b + c`). Uses hardware `@mulAdd` when the compile
/// target has native FMA instructions, and falls back to `a * b + c` otherwise
/// so portable targets (e.g. `x86_64` baseline SSE2) never scalarize SIMD loops
/// into software `fma()`/`fmaf()` libm calls.
pub inline fn mulAdd(comptime T: type, a: T, b: T, c: T) T {
    if (has_fast_fma) return @mulAdd(T, a, b, c);
    return a * b + c;
}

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
    poly = mulAdd(F, poly, u_sq, @as(F, @splat(1.0 / 5.0)));
    poly = mulAdd(F, poly, u_sq, @as(F, @splat(1.0 / 3.0)));
    poly = mulAdd(F, poly, u_sq, one);
    const ln_m = @as(F, @splat(2.0)) * u * poly;

    const exp_f: F = @floatFromInt(exp_i);
    return mulAdd(F, exp_f, @as(F, @splat(std.math.ln2)), ln_m);
}

/// Portable SIMD base-2 logarithm `log2(x)` for positive finite normal `f32` lanes
/// (max error < 2e-6 across `[1e-20, 1e20]`, zero libm scalar calls).
pub inline fn fastLog2Vector(comptime N: usize, x: @Vector(N, f32)) @Vector(N, f32) {
    const U = @Vector(N, u32);
    const I = @Vector(N, i32);
    const F = @Vector(N, f32);

    const bias: U = @splat(0x3F35_04F3);
    const mant_mask: U = @splat(0x007F_FFFF);
    const bits: U = @bitCast(x);
    const diff: U = bits -% bias;
    const diff_i: I = @bitCast(diff);
    const exp_i: I = diff_i >> @splat(23);
    const m: F = @bitCast((diff & mant_mask) +% bias);

    const one: F = @splat(1.0);
    const u = (m - one) / (m + one);
    const u_sq = u * u;
    var poly: F = @splat(1.0 / 7.0);
    poly = mulAdd(F, poly, u_sq, @as(F, @splat(1.0 / 5.0)));
    poly = mulAdd(F, poly, u_sq, @as(F, @splat(1.0 / 3.0)));
    poly = mulAdd(F, poly, u_sq, one);
    const log2_m = @as(F, @splat(2.0 * std.math.log2e)) * u * poly;

    const exp_f: F = @floatFromInt(exp_i);
    return exp_f + log2_m;
}

/// Portable SIMD base-2 exponential `2^x` for finite `f32` lanes clamped to `[-126, 127]`
/// (max relative error < 5e-7, exact at integer inputs, zero libm scalar calls).
pub inline fn fastExp2Vector(comptime N: usize, x: @Vector(N, f32)) @Vector(N, f32) {
    const I = @Vector(N, i32);
    const U = @Vector(N, u32);
    const F = @Vector(N, f32);

    const xc = @min(@max(x, @as(F, @splat(-126.0))), @as(F, @splat(127.0)));
    // Branchless nearest-integer rounding in [-126, 127] using only baseline
    // vector bit-ops and float<->int conversions (avoids scalar `roundf` calls
    // on targets without SSE4.1 `roundps`).
    const sign_mask: U = @splat(0x8000_0000);
    const half_bits: U = @splat(@bitCast(@as(f32, 0.5)));
    const xc_bits: U = @bitCast(xc);
    const signed_half: F = @bitCast((xc_bits & sign_mask) | half_bits);
    const ki: I = @intFromFloat(xc + signed_half);
    const kf: F = @floatFromInt(ki);
    const f = xc - kf; // f in [-0.5, 0.5]
    const u = f * @as(F, @splat(std.math.ln2)); // |u| <= 0.346574

    // Degree-6 Taylor polynomial for exp(u): truncation error <= 0.3466^7 / 5040 < 1.2e-7.
    var poly: F = @splat(1.0 / 720.0);
    poly = mulAdd(F, poly, u, @as(F, @splat(1.0 / 120.0)));
    poly = mulAdd(F, poly, u, @as(F, @splat(1.0 / 24.0)));
    poly = mulAdd(F, poly, u, @as(F, @splat(1.0 / 6.0)));
    poly = mulAdd(F, poly, u, @as(F, @splat(0.5)));
    poly = mulAdd(F, poly, u, @as(F, @splat(1.0)));
    poly = mulAdd(F, poly, u, @as(F, @splat(1.0)));

    const scale_bits: U = @bitCast((ki +% @as(I, @splat(127))) << @splat(23));
    const scale: F = @bitCast(scale_bits);
    return poly * scale;
}

/// Vectorized maximum absolute value over an `i16` slice.
pub fn absMaxI16(slice: []const i16) u16 {
    var i: usize = 0;
    var max_val: u16 = 0;
    if (slice.len >= 8) {
        var acc: @Vector(8, u16) = @splat(0);
        while (i + 8 <= slice.len) : (i += 8) {
            const v: @Vector(8, i16) = slice[i..][0..8].*;
            acc = @max(acc, @abs(v));
        }
        max_val = @reduce(.Max, acc);
    }
    if (i + 4 <= slice.len) {
        const v: @Vector(4, i16) = slice[i..][0..4].*;
        max_val = @max(max_val, @reduce(.Max, @abs(v)));
        i += 4;
    }
    while (i < slice.len) : (i += 1) {
        max_val = @max(max_val, @abs(slice[i]));
    }
    return max_val;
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
        acc = mulAdd(F32x8, va, vb, acc);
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
        dst_power[i..][0..vec_len].* = mulAdd(F32x8, vr, vr, vi * vi);
    }
    while (i < dst_power.len) : (i += 1) {
        dst_power[i] = re[i] * re[i] + im[i] * im[i];
    }
}

/// Scalar reference Viterbi trellis transition step for scalefactor DP (`|delta| <= 60`):
/// For each `o in 0..n_cur`, finds `op in 0..n_prev` with `|base + (o - op) * step| <= 60`
/// minimizing `dpp[op] + lamsf[base + (o - op) * step + 60]`, then sets
/// `dp[o] = node[o] + best_cost` and `bp[o] = best_op`.
pub fn nmrTrellisStepScalar(
    dp: []f32,
    bp: []u8,
    dpp: []const f32,
    node: []const f32,
    lamsf: *const [121]f32,
    n_cur: usize,
    n_prev: usize,
    base: i32,
    step: i32,
) void {
    std.debug.assert(step >= 1);
    const mdiff: i32 = 60;
    const big: f32 = std.math.floatMax(f32);
    for (0..n_cur) |o| {
        const edge: i32 = base + @as(i32, @intCast(o)) * step + mdiff;
        // Require 0 <= edge - op * step <= 2*mdiff (120).
        const op_lo_i: i32 = @max(@as(i32, 0), @divFloor(edge - 2 * mdiff + step - 1, step));
        const op_hi_i: i32 = @min(@as(i32, @intCast(n_prev)) - 1, @divFloor(edge, step));
        var best_c: f32 = big;
        var best_op: usize = 0;
        var found = false;
        if (op_lo_i <= op_hi_i) {
            var op: usize = @intCast(op_lo_i);
            const op_end: usize = @intCast(op_hi_i + 1);
            while (op < op_end) : (op += 1) {
                const idx: usize = @intCast(edge - @as(i32, @intCast(op)) * step);
                const c = dpp[op] + lamsf[idx];
                if (c < best_c) {
                    best_c = c;
                    best_op = op;
                    found = true;
                }
            }
        }
        bp[o] = @intCast(best_op);
        dp[o] = if (found) node[o] + best_c else big;
    }
}

/// Precomputes the 6 residue-reversed `lamsf` lookup tables for unit-stride SIMD
/// Viterbi transitions on coarse grid `step == 6`.
/// Entry `rev[r][20 - j] = lamsf[j * 6 + r]` for `j * 6 + r <= 120`.
pub fn buildLamsfStep6Rev(lamsf: *const [121]f32) [6][21]f32 {
    var rev: [6][21]f32 = @splat(@splat(std.math.floatMax(f32)));
    inline for (0..6) |r| {
        const max_j: usize = if (r == 0) 20 else 19;
        var j: usize = 0;
        while (j <= max_j) : (j += 1) {
            rev[r][20 - j] = lamsf[j * 6 + r];
        }
    }
    return rev;
}

inline fn nmrTrellisReduceRow(
    dpp: []const f32,
    rev_tbl: []const f32,
    op_start: usize,
    op_end: usize,
    rev_base: i32,
    node_cost: f32,
) struct { dp: f32, bp: u8 } {
    const big: f32 = std.math.floatMax(f32);
    const lane8: @Vector(8, i32) = .{ 0, 1, 2, 3, 4, 5, 6, 7 };

    var op = op_start;
    var best_c: f32 = big;
    var best_op: usize = 0;
    var found = false;

    if (op + 8 <= op_end) {
        var best_v: F32x8 = @splat(big);
        var best_idx_v: @Vector(8, i32) = @splat(0);
        while (op + 8 <= op_end) : (op += 8) {
            const d_vec: F32x8 = dpp[op..][0..8].*;
            const rev_off: usize = @intCast(rev_base + @as(i32, @intCast(op)));
            const l_vec: F32x8 = rev_tbl[rev_off..][0..8].*;
            const c_vec = d_vec + l_vec;
            const op_vec = @as(@Vector(8, i32), @splat(@intCast(op))) + lane8;
            const better = c_vec < best_v;
            best_v = @select(f32, better, c_vec, best_v);
            best_idx_v = @select(i32, better, op_vec, best_idx_v);
        }
        const c_arr: [8]f32 = best_v;
        const idx_arr: [8]i32 = best_idx_v;
        for (0..8) |j| {
            if (c_arr[j] < best_c or (c_arr[j] == best_c and found and @as(usize, @intCast(idx_arr[j])) < best_op)) {
                best_c = c_arr[j];
                best_op = @intCast(idx_arr[j]);
                found = true;
            }
        }
    }
    if (op + 4 <= op_end) {
        const d_vec: F32x4 = dpp[op..][0..4].*;
        const rev_off: usize = @intCast(rev_base + @as(i32, @intCast(op)));
        const l_vec: F32x4 = rev_tbl[rev_off..][0..4].*;
        const c_arr: [4]f32 = d_vec + l_vec;
        for (0..4) |j| {
            if (c_arr[j] < best_c) {
                best_c = c_arr[j];
                best_op = op + j;
                found = true;
            }
        }
        op += 4;
    }
    while (op < op_end) : (op += 1) {
        const rev_off: usize = @intCast(rev_base + @as(i32, @intCast(op)));
        const c = dpp[op] + rev_tbl[rev_off];
        if (c < best_c) {
            best_c = c;
            best_op = op;
            found = true;
        }
    }
    return .{
        .dp = if (found) node_cost + best_c else big,
        .bp = @intCast(best_op),
    };
}

/// Vectorized `@Vector(8, f32)` / `@Vector(4, f32)` Viterbi trellis transition step
/// for coarse grid `step == 6`, bit-exact with `nmrTrellisStepScalar(..., step = 6)`.
pub fn nmrTrellisStep6(
    dp: []f32,
    bp: []u8,
    dpp: []const f32,
    node: []const f32,
    lamsf_s6_rev: *const [6][21]f32,
    n_cur: usize,
    n_prev: usize,
    base: i32,
) void {
    const big: f32 = std.math.floatMax(f32);
    const base_shifted: i32 = base + 60;
    const r: usize = @intCast(@mod(base_shifted, 6));
    const max_j: i32 = if (r == 0) 20 else 19;
    const q_base: i32 = @divFloor(base_shifted, 6);
    const tbl = &lamsf_s6_rev[r];

    for (0..n_cur) |o| {
        const q_edge: i32 = q_base + @as(i32, @intCast(o));
        const op_lo_i: i32 = @max(@as(i32, 0), q_edge - max_j);
        const op_hi_i: i32 = @min(@as(i32, @intCast(n_prev)) - 1, q_edge);
        if (op_lo_i > op_hi_i) {
            bp[o] = 0;
            dp[o] = big;
            continue;
        }
        const row = nmrTrellisReduceRow(dpp, tbl, @intCast(op_lo_i), @intCast(op_hi_i + 1), 20 - q_edge, node[o]);
        bp[o] = row.bp;
        dp[o] = row.dp;
    }
}

/// Vectorized `@Vector(8, f32)` / `@Vector(4, f32)` Viterbi trellis transition step for scalefactor DP.
/// `lamsf_rev[j] = lamsf[120 - j]` enables unit-stride contiguous vector loads when `step == 1`.
pub fn nmrTrellisStep(
    dp: []f32,
    bp: []u8,
    dpp: []const f32,
    node: []const f32,
    lamsf: *const [121]f32,
    lamsf_rev: *const [121]f32,
    n_cur: usize,
    n_prev: usize,
    base: i32,
    step: i32,
) void {
    std.debug.assert(step >= 1);
    if (step != 1) {
        nmrTrellisStepScalar(dp, bp, dpp, node, lamsf, n_cur, n_prev, base, step);
        return;
    }
    const big: f32 = std.math.floatMax(f32);
    for (0..n_cur) |o| {
        const edge: i32 = base + @as(i32, @intCast(o)) + 60;
        const op_lo_i: i32 = @max(@as(i32, 0), edge - 120);
        const op_hi_i: i32 = @min(@as(i32, @intCast(n_prev)) - 1, edge);
        if (op_lo_i > op_hi_i) {
            bp[o] = 0;
            dp[o] = big;
            continue;
        }
        const row = nmrTrellisReduceRow(dpp, lamsf_rev, @intCast(op_lo_i), @intCast(op_hi_i + 1), 120 - edge, node[o]);
        bp[o] = row.bp;
        dp[o] = row.dp;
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

    // Verify fastLnVector, fastLog2Vector, fastExp2Vector, and absMaxI16.
    const ln_inputs = [8]f32{ 1e-18, 0.5, 0.70710678, 1.0, 1.41421356, 2.7182818, 12345.6, 1e18 };
    const ln_arr: [8]f32 = fastLnVector(8, ln_inputs);
    const log2_arr: [8]f32 = fastLog2Vector(8, ln_inputs);
    for (0..8) |k| {
        const expected_ln = @log(ln_inputs[k]);
        try std.testing.expectApproxEqAbs(expected_ln, ln_arr[k], 2e-5);
        const expected_log2 = @log2(ln_inputs[k]);
        try std.testing.expectApproxEqAbs(expected_log2, log2_arr[k], 2e-5);
    }

    const exp2_inputs = [8]f32{ -40.3, -3.5, -1.0, -0.25, 0.0, 0.37, 5.75, 42.1 };
    const exp2_arr: [8]f32 = fastExp2Vector(8, exp2_inputs);
    for (0..8) |k| {
        const expected = @exp2(exp2_inputs[k]);
        try std.testing.expectApproxEqRel(expected, exp2_arr[k], 2e-6);
    }
    // Exact integer exponents, negative/half-integer rounding, and clamp bounds.
    const exp2_edges = [8]f32{ -150.0, -126.0, -0.5, -0.0, 0.0, 0.5, 10.0, 150.0 };
    const exp2_edge_out: [8]f32 = fastExp2Vector(8, exp2_edges);
    try std.testing.expect(std.math.isFinite(exp2_edge_out[0]) and exp2_edge_out[0] > 0.0);
    try std.testing.expectApproxEqRel(@exp2(@as(f32, -126.0)), exp2_edge_out[1], 1e-6);
    try std.testing.expectApproxEqRel(@exp2(@as(f32, -0.5)), exp2_edge_out[2], 2e-6);
    try std.testing.expectEqual(@as(f32, 1.0), exp2_edge_out[3]);
    try std.testing.expectEqual(@as(f32, 1.0), exp2_edge_out[4]);
    try std.testing.expectApproxEqRel(@exp2(@as(f32, 0.5)), exp2_edge_out[5], 2e-6);
    try std.testing.expectEqual(@as(f32, 1024.0), exp2_edge_out[6]);
    try std.testing.expect(std.math.isFinite(exp2_edge_out[7]) and exp2_edge_out[7] > 1e37);

    // Verify mulAdd for both scalar and SIMD vector types.
    try std.testing.expectApproxEqAbs(@as(f32, 11.0), mulAdd(f32, 2.5, 4.0, 1.0), 1e-6);
    const ma_v: [4]f32 = mulAdd(F32x4, .{ 1.5, -2.0, 3.0, 0.5 }, .{ 2.0, 3.0, -4.0, 8.0 }, .{ 0.25, 1.0, 2.0, -1.0 });
    try std.testing.expectApproxEqAbs(@as(f32, 3.25), ma_v[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -5.0), ma_v[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -10.0), ma_v[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), ma_v[3], 1e-6);

    const i16_vals = [_]i16{ -12, 34, -500, 123, 0, -42, 8191, -7, 19, -8192, 5, 3, -1 };
    try std.testing.expectEqual(@as(u16, 8192), absMaxI16(&i16_vals));
    try std.testing.expectEqual(@as(u16, 500), absMaxI16(i16_vals[0..5]));
    try std.testing.expectEqual(@as(u16, 0), absMaxI16(&[_]i16{}));

    // Verify sanitizeFiniteVector zeroes NaN/+Inf/-Inf while preserving finite values.
    const dirty: F32x4 = .{ 1.5, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
    const clean = sanitizeFiniteVector(4, dirty);
    try std.testing.expectEqual(@as(f32, 1.5), clean[0]);
    try std.testing.expectEqual(@as(f32, 0.0), clean[1]);
    try std.testing.expectEqual(@as(f32, 0.0), clean[2]);
    try std.testing.expectEqual(@as(f32, 0.0), clean[3]);

    // Verify nmrTrellisStep matches scalar reference across step=1 and step=6.
    var lamsf: [121]f32 = undefined;
    var lamsf_rev: [121]f32 = undefined;
    for (0..121) |k| {
        const d: f32 = @floatFromInt(@as(i32, @intCast(k)) - 60);
        lamsf[k] = 1.0 + 0.35 * @abs(d);
    }
    for (0..121) |k| lamsf_rev[k] = lamsf[120 - k];

    var dpp: [24]f32 = undefined;
    var node: [24]f32 = undefined;
    for (0..24) |k| {
        const kf: f32 = @floatFromInt(k);
        dpp[k] = 5.0 + @sin(kf * 0.7) * 3.0;
        node[k] = 2.0 + @cos(kf * 0.5) * 1.5;
    }
    var dp_s: [24]f32 = undefined;
    var dp_v: [24]f32 = undefined;
    var bp_s: [24]u8 = undefined;
    var bp_v: [24]u8 = undefined;
    for ([_]i32{ -55, -7, 0, 12, 52 }) |base| {
        nmrTrellisStepScalar(&dp_s, &bp_s, &dpp, &node, &lamsf, 19, 21, base, 1);
        nmrTrellisStep(&dp_v, &bp_v, &dpp, &node, &lamsf, &lamsf_rev, 19, 21, base, 1);
        for (0..19) |o| {
            try std.testing.expectApproxEqAbs(dp_s[o], dp_v[o], 1e-5);
            try std.testing.expectEqual(bp_s[o], bp_v[o]);
        }
        // Also verify small Pass 2 window (`n_cur = 6, n_prev = 6`) hitting the F32x4 path.
        nmrTrellisStepScalar(&dp_s, &bp_s, &dpp, &node, &lamsf, 6, 6, base, 1);
        nmrTrellisStep(&dp_v, &bp_v, &dpp, &node, &lamsf, &lamsf_rev, 6, 6, base, 1);
        for (0..6) |o| {
            try std.testing.expectApproxEqAbs(dp_s[o], dp_v[o], 1e-5);
            try std.testing.expectEqual(bp_s[o], bp_v[o]);
        }
    }

    // Verify nmrTrellisStep6 matches scalar reference across all 6 residue classes mod 6.
    const lamsf_s6_rev = buildLamsfStep6Rev(&lamsf);
    for ([_]i32{ -66, -65, -64, -63, -62, -61, -60, -13, -6, 0, 1, 2, 3, 4, 5, 17, 54, 60 }) |base| {
        nmrTrellisStepScalar(&dp_s, &bp_s, &dpp, &node, &lamsf, 15, 18, base, 6);
        nmrTrellisStep6(&dp_v, &bp_v, &dpp, &node, &lamsf_s6_rev, 15, 18, base);
        for (0..15) |o| {
            try std.testing.expectApproxEqAbs(dp_s[o], dp_v[o], 1e-5);
            try std.testing.expectEqual(bp_s[o], bp_v[o]);
        }
    }
}
