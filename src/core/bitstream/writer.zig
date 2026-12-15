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

        // Validate output capacity before mutating `bit_buf`/`bit_count` so a
        // `BufferTooSmall` error preserves the `self.bit_count < 32` invariant.
        const new_bit_count: usize = @as(usize, self.bit_count) + @as(usize, count);
        if (new_bit_count >= 32) {
            const flush_bytes = new_bit_count / 8;
            if (flush_bytes > self.buf.len - self.byte_pos) return error.BufferTooSmall;
        }

        const mask: u64 = if (count == 32) 0xFFFF_FFFF else (@as(u64, 1) << count) - 1;
        const masked: u64 = @as(u64, value) & mask;

        // Invariant: `self.bit_count < 32`, so `self.bit_count + count <= 63`.
        self.bit_buf = (self.bit_buf << count) | masked;
        self.bit_count += count;

        if (self.bit_count >= 32) {
            try self.flushWord();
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

    inline fn flushWord(self: *BitWriter) Error!void {
        if (self.byte_pos + 4 <= self.buf.len) {
            self.bit_count -= 32;
            const word: u32 = @truncate(self.bit_buf >> self.bit_count);
            std.mem.writeInt(u32, self.buf[self.byte_pos..][0..4], word, .big);
            self.byte_pos += 4;
            self.bit_buf &= (@as(u64, 1) << self.bit_count) - 1;
            return;
        }
        return self.flushBytes();
    }

    fn flushBytes(self: *BitWriter) Error!void {
        while (self.bit_count >= 8) {
            if (self.byte_pos >= self.buf.len) return error.BufferTooSmall;
            self.bit_count -= 8;
            self.buf[self.byte_pos] = @truncate(self.bit_buf >> self.bit_count);
            self.byte_pos += 1;
        }
        self.bit_buf &= (@as(u64, 1) << self.bit_count) - 1;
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

test "BitWriter 32-bit word flush matches byte-level packing and detects overflow" {
    // 1. Multi-word unaligned bit writes crossing 32-bit flush boundaries
    var buf: [16]u8 = undefined;
    var bw = BitWriter.init(&buf);
    try bw.writeBits(0x123, 12);
    try bw.writeBits(0x45678, 20); // hits 32 bits -> flushWord
    try bw.writeBits(0x9A, 8);
    try bw.writeBits(0xBCDEF01, 28); // hits 36 bits -> flushWord, 4 bits remain
    try bw.writeBits(0x2, 4);
    const out = try bw.finish();
    try std.testing.expectEqualSlices(
        u8,
        &.{ 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, 0x12 },
        out,
    );

    // 2. Exact 4-byte buffer with 32-bit write succeeds
    var exact_buf: [4]u8 = undefined;
    var bw_exact = BitWriter.init(&exact_buf);
    try bw_exact.writeBits(0xDEAD_BEEF, 32);
    try std.testing.expectEqualSlices(u8, &.{ 0xDE, 0xAD, 0xBE, 0xEF }, try bw_exact.finish());

    // 3. Undersized 3-byte buffer returns BufferTooSmall on 32-bit write without corrupting bit_count.
    var small_buf: [3]u8 = undefined;
    var bw_small = BitWriter.init(&small_buf);
    try std.testing.expectError(error.BufferTooSmall, bw_small.writeBits(0xDEAD_BEEF, 32));
    try std.testing.expect(bw_small.bit_count < 32);
    try std.testing.expectEqual(@as(usize, 0), bw_small.totalBitsWritten());
    try bw_small.writeBits(0xAB, 8);
    try std.testing.expectEqualSlices(u8, &.{0xAB}, try bw_small.finish());
}
