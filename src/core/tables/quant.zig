//! Compile-time quantization and inverse-quantization (`i^(4/3)`) power tables.

const std = @import("std");

/// Table of `i^(4/3)` for quantized spectral magnitudes `0..8191`.
pub const max_quant_val: usize = 8192;

pub const iquant_pow43: [max_quant_val]f32 = blk: {
    @setEvalBranchQuota(max_quant_val * 32);
    var table: [max_quant_val]f32 = undefined;
    for (0..max_quant_val) |i| {
        const x: f64 = @floatFromInt(i);
        // i^(4/3) = i * cbrt(i)
        table[i] = @floatCast(x * std.math.cbrt(x));
    }
    break :blk table;
};

/// Table of `2^(0.25 * (sf - 100))` for MPEG-4 AAC scalefactors `0..255`.
pub const scalefactor_gain: [256]f32 = blk: {
    @setEvalBranchQuota(4096);
    var table: [256]f32 = undefined;
    for (0..256) |sf| {
        const exp: f64 = 0.25 * (@as(f64, @floatFromInt(sf)) - 100.0);
        table[sf] = @floatCast(std.math.exp2(exp));
    }
    break :blk table;
};

test "comptime quantization tables evaluate exact anchor points" {
    try std.testing.expectEqual(@as(f32, 0.0), iquant_pow43[0]);
    try std.testing.expectEqual(@as(f32, 1.0), iquant_pow43[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), iquant_pow43[8], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), scalefactor_gain[100], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), scalefactor_gain[104], 1e-6);
}
