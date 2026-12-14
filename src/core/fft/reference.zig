//! Pure-Zig O(N^2) reference DFT for unit-testing SIMD FFT backends.

const std = @import("std");

/// Interleaved complex forward DFT:
///   X[k] = sum_{n=0}^{N-1} x[n] * exp(-i * 2*pi*k*n / N)
pub fn dftComplexForward(comptime n: usize, input: *const [n * 2]f32, output: *[n * 2]f32) void {
    const two_pi_over_n: f64 = -2.0 * std.math.pi / @as(f64, @floatFromInt(n));
    for (0..n) |k| {
        var sum_re: f64 = 0.0;
        var sum_im: f64 = 0.0;
        const kf: f64 = @floatFromInt(k);
        for (0..n) |idx| {
            const angle = two_pi_over_n * kf * @as(f64, @floatFromInt(idx));
            const c = @cos(angle);
            const s = @sin(angle);
            const xr: f64 = input[2 * idx];
            const xi: f64 = input[2 * idx + 1];
            sum_re += xr * c - xi * s;
            sum_im += xr * s + xi * c;
        }
        output[2 * k] = @floatCast(sum_re);
        output[2 * k + 1] = @floatCast(sum_im);
    }
}
