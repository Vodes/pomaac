//! Zero-allocation MSB-first bitstream writer over caller-provided byte storage.

const std = @import("std");

pub const Error = error{
    BufferTooSmall,
};

pub const BitWriter = struct {
    buf: []u8,
    byte_pos: usize = 0,
    bit_buf: u64 = 0,
    bit_count: u6 = 0,

    pub fn init(buf: []u8) BitWriter {
        return .{ .buf = buf };
    }

    pub fn totalBitsWritten(self: *const BitWriter) usize {
        return self.byte_pos * 8 + self.bit_count;
    }

    pub fn writeBits(self: *BitWriter, value: u32, count: u6) Error!void {
        std.debug.assert(count <= 32);
        if (count == 0) return;

        const mask: u64 = if (count == 32) 0xFFFF_FFFF else (@as(u64, 1) << count) - 1;
        const masked: u64 = @as(u64, value) & mask;

        if (@as(u7, self.bit_count) + @as(u7, count) > 64) {
            try self.flushBytes();
        }

        self.bit_buf = (self.bit_buf << count) | masked;
        self.bit_count += count;

        if (self.bit_count >= 32) {
            try self.flushBytes();
        }
    }

    /// Zero-pads to the next byte boundary and returns the written byte slice.
    pub fn finish(self: *BitWriter) Error![]const u8 {
        try self.flushBytes();
        if (self.bit_count > 0) {
            if (self.byte_pos >= self.buf.len) return error.BufferTooSmall;
            const shift: u3 = @intCast(8 - self.bit_count);
            self.buf[self.byte_pos] = @truncate(self.bit_buf << shift);
            self.byte_pos += 1;
            self.bit_buf = 0;
            self.bit_count = 0;
        }
        return self.buf[0..self.byte_pos];
    }

    fn flushBytes(self: *BitWriter) Error!void {
        while (self.bit_count >= 8) {
            if (self.byte_pos >= self.buf.len) return error.BufferTooSmall;
            self.bit_count -= 8;
            self.buf[self.byte_pos] = @truncate(self.bit_buf >> self.bit_count);
            self.byte_pos += 1;
        }
        if (self.bit_count == 0) {
            self.bit_buf = 0;
        } else {
            self.bit_buf &= (@as(u64, 1) << self.bit_count) - 1;
        }
    }
};

test "BitWriter packs MSB-first bits accurately" {
    var buf: [8]u8 = undefined;
    var bw = BitWriter.init(&buf);
    try bw.writeBits(0b101, 3);
    try bw.writeBits(0b11001, 5);
    try bw.writeBits(0xAB, 8);
    try bw.writeBits(0b11, 2);
    const out = try bw.finish();
    try std.testing.expectEqualSlices(u8, &.{ 0b101_11001, 0xAB, 0b1100_0000 }, out);
}
