//! ISO/IEC 14496-3 AAC-LC scalefactor band (SFB) width and offset tables
//! covering all canonical AAC-LC sample rates (8000–48000 Hz).

const std = @import("std");

pub const BandTable = struct {
    num_sfb: usize,
    offsets: []const u16,
};

/// Generates cumulative spectral-line offset tables from SFB widths at comptime
/// and statically asserts the exact total spectral width (1024 long, 128 short).
fn offsetsFromWidths(comptime widths: []const u16, comptime expected_total: u16) [widths.len + 1]u16 {
    var out: [widths.len + 1]u16 = undefined;
    var acc: u16 = 0;
    out[0] = 0;
    for (widths, 0..) |w, i| {
        if (w == 0 or (w % 4) != 0) {
            @compileError("ISO/IEC 14496-3 AAC-LC SFB widths must be non-zero multiples of 4");
        }
        acc += w;
        out[i + 1] = acc;
    }
    if (acc != expected_total) {
        @compileError("SFB widths do not sum to expected AAC-LC spectral width");
    }
    return out;
}

// Long-window SFB widths (ISO/IEC 14496-3 Tables 4.111–4.122).
const swb_long_48_44_widths = [_]u16{
    4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  8,  8,  8,  8,  8,  8,
    8,  12, 12, 12, 12, 16, 16, 20, 20, 24, 24, 28, 28, 32, 32, 32,
    32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
    96,
};

const swb_long_32_widths = [_]u16{
    4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  8,  8,  8,  8,  8,  8,
    8,  12, 12, 12, 12, 16, 16, 20, 20, 24, 24, 28, 28, 32, 32, 32,
    32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
    32, 32, 32,
};

const swb_long_24_22_widths = [_]u16{
    4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  8,  8,  8,  8,  8,
    8,  8,  8,  8,  8,  12, 12, 12, 12, 16, 16, 16, 20, 20, 24, 24,
    28, 28, 32, 36, 36, 40, 44, 48, 52, 52, 64, 64, 64, 64, 64,
};

const swb_long_16_12_11_widths = [_]u16{
    8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  12, 12, 12, 12, 12,
    12, 12, 12, 12, 16, 16, 16, 16, 20, 20, 20, 24, 24, 28, 28, 32,
    36, 40, 40, 44, 48, 52, 56, 60, 64, 64, 64,
};

const swb_long_8_widths = [_]u16{
    12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 16, 16, 16,
    16, 16, 16, 16, 20, 20, 20, 20, 24, 24, 24, 28, 28, 32, 36, 36,
    40, 44, 48, 52, 56, 60, 64, 80,
};

// Short-window SFB widths (128 lines per short block).
const swb_short_48_32_widths = [_]u16{
    4, 4, 4, 4, 4, 8, 8, 8, 12, 12, 12, 16, 16, 16,
};

const swb_short_24_22_widths = [_]u16{
    4, 4, 4, 4, 4, 4, 4, 8, 8, 8, 12, 12, 16, 16, 20,
};

const swb_short_16_11_widths = [_]u16{
    4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 12, 12, 16, 20, 20,
};

const swb_short_8_widths = [_]u16{
    4, 4, 4, 4, 4, 4, 4, 8, 8, 8, 8, 12, 16, 20, 20,
};

pub const long_48_44_offsets = offsetsFromWidths(&swb_long_48_44_widths, 1024);
pub const long_32_offsets = offsetsFromWidths(&swb_long_32_widths, 1024);
pub const long_24_22_offsets = offsetsFromWidths(&swb_long_24_22_widths, 1024);
pub const long_16_11_offsets = offsetsFromWidths(&swb_long_16_12_11_widths, 1024);
pub const long_8_offsets = offsetsFromWidths(&swb_long_8_widths, 1024);

pub const short_48_32_offsets = offsetsFromWidths(&swb_short_48_32_widths, 128);
pub const short_24_22_offsets = offsetsFromWidths(&swb_short_24_22_widths, 128);
pub const short_16_11_offsets = offsetsFromWidths(&swb_short_16_11_widths, 128);
pub const short_8_offsets = offsetsFromWidths(&swb_short_8_widths, 128);

pub fn longTableForRate(sample_rate: u32) BandTable {
    return switch (sample_rate) {
        48000, 44100 => .{ .num_sfb = swb_long_48_44_widths.len, .offsets = &long_48_44_offsets },
        32000 => .{ .num_sfb = swb_long_32_widths.len, .offsets = &long_32_offsets },
        24000, 22050 => .{ .num_sfb = swb_long_24_22_widths.len, .offsets = &long_24_22_offsets },
        16000, 12000, 11025 => .{ .num_sfb = swb_long_16_12_11_widths.len, .offsets = &long_16_11_offsets },
        8000 => .{ .num_sfb = swb_long_8_widths.len, .offsets = &long_8_offsets },
        else => .{ .num_sfb = swb_long_48_44_widths.len, .offsets = &long_48_44_offsets },
    };
}

pub fn shortTableForRate(sample_rate: u32) BandTable {
    return switch (sample_rate) {
        48000, 44100, 32000 => .{ .num_sfb = swb_short_48_32_widths.len, .offsets = &short_48_32_offsets },
        24000, 22050 => .{ .num_sfb = swb_short_24_22_widths.len, .offsets = &short_24_22_offsets },
        16000, 12000, 11025 => .{ .num_sfb = swb_short_16_11_widths.len, .offsets = &short_16_11_offsets },
        8000 => .{ .num_sfb = swb_short_8_widths.len, .offsets = &short_8_offsets },
        else => .{ .num_sfb = swb_short_48_32_widths.len, .offsets = &short_48_32_offsets },
    };
}

test "comptime SFB offset tables span exact AAC-LC spectral widths across all canonical rates" {
    const rates = [_]u32{ 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000 };
    for (rates) |sr| {
        const long_tbl = longTableForRate(sr);
        try std.testing.expectEqual(@as(u16, 0), long_tbl.offsets[0]);
        try std.testing.expectEqual(@as(u16, 1024), long_tbl.offsets[long_tbl.num_sfb]);

        const short_tbl = shortTableForRate(sr);
        try std.testing.expectEqual(@as(u16, 0), short_tbl.offsets[0]);
        try std.testing.expectEqual(@as(u16, 128), short_tbl.offsets[short_tbl.num_sfb]);
    }
}
