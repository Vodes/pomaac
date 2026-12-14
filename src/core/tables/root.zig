//! Compile-time mathematical and MPEG-4 AAC specification tables.

pub const sfb = @import("sfb.zig");
pub const window = @import("window.zig");
pub const huffman = @import("huffman.zig");
pub const quant = @import("quant.zig");

test {
    @import("std").testing.refAllDecls(@This());
}
