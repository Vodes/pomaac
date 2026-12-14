//! MPEG-4 AAC Huffman codebook metadata and structure.
//! Full ISO/IEC 14496-3 codebooks (HCB 1..11 + scalefactor HCB) will be added
//! with the quantization and bitstream-coding milestone.

const std = @import("std");

pub const CodebookKind = enum(u4) {
    zero = 0,
    quad_signed_1 = 1,
    quad_signed_2 = 2,
    quad_unsigned_3 = 3,
    quad_unsigned_4 = 4,
    pair_signed_5 = 5,
    pair_signed_6 = 6,
    pair_unsigned_7 = 7,
    pair_unsigned_8 = 8,
    pair_unsigned_9 = 9,
    pair_unsigned_10 = 10,
    pair_escape_11 = 11,
    intensity_2 = 14,
    intensity = 15,
};

pub const CodebookMeta = struct {
    dimension: u8,
    largest_abs_value: u8,
    unsigned_values: bool,
};

pub const codebook_meta = [12]CodebookMeta{
    .{ .dimension = 4, .largest_abs_value = 0, .unsigned_values = true },
    .{ .dimension = 4, .largest_abs_value = 1, .unsigned_values = false },
    .{ .dimension = 4, .largest_abs_value = 1, .unsigned_values = false },
    .{ .dimension = 4, .largest_abs_value = 2, .unsigned_values = true },
    .{ .dimension = 4, .largest_abs_value = 2, .unsigned_values = true },
    .{ .dimension = 2, .largest_abs_value = 4, .unsigned_values = false },
    .{ .dimension = 2, .largest_abs_value = 4, .unsigned_values = false },
    .{ .dimension = 2, .largest_abs_value = 7, .unsigned_values = true },
    .{ .dimension = 2, .largest_abs_value = 7, .unsigned_values = true },
    .{ .dimension = 2, .largest_abs_value = 12, .unsigned_values = true },
    .{ .dimension = 2, .largest_abs_value = 12, .unsigned_values = true },
    .{ .dimension = 2, .largest_abs_value = 16, .unsigned_values = true },
};

test "codebook metadata matches MPEG-4 AAC dimensions" {
    try std.testing.expectEqual(@as(u8, 4), codebook_meta[1].dimension);
    try std.testing.expectEqual(@as(u8, 2), codebook_meta[11].dimension);
    try std.testing.expectEqual(@as(u8, 16), codebook_meta[11].largest_abs_value);
}
