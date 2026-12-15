//! Compile-time AAC-LC Sine and Kaiser-Bessel Derived (KBD) half-window tables.

const std = @import("std");

/// Generates a half-window (length `n`) for a symmetric `2*n` sine MDCT window:
///   w[i] = sin(pi / (2*n) * (i + 0.5))
pub fn makeSineHalfWindow(comptime n: usize) [n]f32 {
    @setEvalBranchQuota(n * 32);
    var out: [n]f32 = undefined;
    const scale: f64 = std.math.pi / @as(f64, @floatFromInt(2 * n));
    for (0..n) |i| {
        const angle = scale * (@as(f64, @floatFromInt(i)) + 0.5);
        out[i] = @floatCast(@sin(angle));
    }
    return out;
}

/// Evaluates the modified Bessel function of the first kind I_0(x) via power series.
fn besselI0(x: f64) f64 {
    var sum: f64 = 1.0;
    var term: f64 = 1.0;
    const half_x = 0.5 * x;
    const half_x_sq = half_x * half_x;
    var k: usize = 1;
    while (k <= 32) : (k += 1) {
        const kf: f64 = @floatFromInt(k);
        term *= half_x_sq / (kf * kf);
        sum += term;
        if (term < sum * 1e-16) break;
    }
    return sum;
}

/// Generates a half-window (length `n`) for a symmetric `2*n` KBD MDCT window
/// per ISO/IEC 14496-3 (alpha = 4.0 for long 2048, alpha = 6.0 for short 256).
pub fn makeKbdHalfWindow(comptime n: usize, comptime alpha: f64) [n]f32 {
    @setEvalBranchQuota(n * 256);
    var cumsum: [n + 1]f64 = undefined;
    const denom_bessel = besselI0(std.math.pi * alpha);
    const nf: f64 = @floatFromInt(n);

    var acc: f64 = 0.0;
    for (0..n + 1) |i| {
        const ratio = 2.0 * @as(f64, @floatFromInt(i)) / nf - 1.0;
        const rad = @max(0.0, 1.0 - ratio * ratio);
        const w = besselI0(std.math.pi * alpha * @sqrt(rad)) / denom_bessel;
        acc += w;
        cumsum[i] = acc;
    }

    var out: [n]f32 = undefined;
    const total = cumsum[n];
    for (0..n) |i| {
        out[i] = @floatCast(@sqrt(cumsum[i] / total));
    }
    return out;
}

fn reverseHalfWindow(comptime n: usize, w: [n]f32) [n]f32 {
    @setEvalBranchQuota(n * 8);
    var out: [n]f32 = undefined;
    for (0..n) |i| {
        out[i] = w[n - 1 - i];
    }
    return out;
}

pub const sine_long_half: [1024]f32 = makeSineHalfWindow(1024);
pub const sine_short_half: [128]f32 = makeSineHalfWindow(128);
pub const kbd_long_half: [1024]f32 = makeKbdHalfWindow(1024, 4.0);
pub const kbd_short_half: [128]f32 = makeKbdHalfWindow(128, 6.0);

pub const sine_long_half_rev: [1024]f32 = reverseHalfWindow(1024, sine_long_half);
pub const sine_short_half_rev: [128]f32 = reverseHalfWindow(128, sine_short_half);
pub const kbd_long_half_rev: [1024]f32 = reverseHalfWindow(1024, kbd_long_half);
pub const kbd_short_half_rev: [128]f32 = reverseHalfWindow(128, kbd_short_half);

test "comptime sine and KBD windows satisfy Princen-Bradley perfect reconstruction" {
    // For symmetric windows of length 2*N stored as half-window w[0..N]:
    // w[i]^2 + w[N - 1 - i]^2 == 1.0 for all i in 0..N.
    inline for (.{
        .{ sine_long_half, 1024 },
        .{ sine_short_half, 128 },
        .{ kbd_long_half, 1024 },
        .{ kbd_short_half, 128 },
    }) |entry| {
        const w = entry[0];
        const n = entry[1];
        for (0..n) |i| {
            const a = w[i];
            const b = w[n - 1 - i];
            try std.testing.expectApproxEqAbs(@as(f32, 1.0), a * a + b * b, 1e-5);
        }
    }
}
