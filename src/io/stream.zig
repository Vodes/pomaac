//! Buffered forward-only byte stream for stdin/pipe decoding and format sniffing.

const std = @import("std");
const Io = std.Io;

pub const BufferedInputStream = struct {
    backend: Backend,
    buf: [16 * 1024]u8 = undefined,
    buf_start: usize = 0,
    buf_end: usize = 0,
    pos: u64 = 0,
    eof: bool = false,
    had_io_error: bool = false,

    const Backend = union(enum) {
        file: struct {
            io: Io,
            file: Io.File,
        },
        memory: struct {
            data: []const u8,
            pos: usize = 0,
            max_chunk: usize = std.math.maxInt(usize),
        },
    };

    pub fn initFile(io: Io, file: Io.File) BufferedInputStream {
        return .{
            .backend = .{ .file = .{ .io = io, .file = file } },
        };
    }

    pub fn initStdin(io: Io) BufferedInputStream {
        return initFile(io, .stdin());
    }

    pub fn initMemory(data: []const u8, max_chunk: usize) BufferedInputStream {
        return .{
            .backend = .{ .memory = .{
                .data = data,
                .pos = 0,
                .max_chunk = @max(max_chunk, 1),
            } },
        };
    }

    /// Buffers up to `min_bytes` (capped at internal buffer capacity) without advancing `pos`.
    /// Returns fewer than `min_bytes` only if EOF is reached first.
    pub fn peek(self: *BufferedInputStream, min_bytes: usize) ![]const u8 {
        const want = @min(min_bytes, self.buf.len);
        if (self.buf_end - self.buf_start < want and !self.eof) {
            self.compact();
            while (self.buf_end - self.buf_start < want and !self.eof) {
                const n = try self.readBackendOnce(self.buf[self.buf_end..]);
                self.buf_end += n;
            }
        }
        return self.buf[self.buf_start..self.buf_end];
    }

    /// Reads at least 1 byte into `dst`, returning `0` only at EOF (or when `dst.len == 0`).
    pub fn readSome(self: *BufferedInputStream, dst: []u8) !usize {
        if (dst.len == 0) return 0;

        const avail = self.buf_end - self.buf_start;
        if (avail > 0) {
            const take = @min(avail, dst.len);
            @memcpy(dst[0..take], self.buf[self.buf_start .. self.buf_start + take]);
            self.consume(take);
            return take;
        }

        if (self.eof) return 0;

        if (dst.len >= self.buf.len) {
            while (!self.eof) {
                const n = try self.readBackendOnce(dst);
                if (n > 0) {
                    self.pos += n;
                    return n;
                }
            }
            return 0;
        }

        self.buf_start = 0;
        self.buf_end = 0;
        while (!self.eof) {
            const n = try self.readBackendOnce(&self.buf);
            if (n > 0) {
                self.buf_end = n;
                const take = @min(n, dst.len);
                @memcpy(dst[0..take], self.buf[0..take]);
                self.consume(take);
                return take;
            }
        }
        return 0;
    }

    /// Reads until `dst` is completely filled or EOF is reached.
    /// Returns fewer than `dst.len` bytes only at EOF.
    pub fn readFull(self: *BufferedInputStream, dst: []u8) !usize {
        var total: usize = 0;
        while (total < dst.len) {
            const n = try self.readSome(dst[total..]);
            if (n == 0) break;
            total += n;
        }
        return total;
    }

    /// Advances forward by `count` bytes, discarding data. Returns `false` on premature EOF.
    pub fn skipForward(self: *BufferedInputStream, count: u64) !bool {
        var remaining = count;
        while (remaining > 0) {
            const avail = self.buf_end - self.buf_start;
            if (avail > 0) {
                const take: usize = @intCast(@min(remaining, @as(u64, avail)));
                self.consume(take);
                remaining -= take;
                continue;
            }
            if (self.eof) return false;

            self.buf_start = 0;
            self.buf_end = 0;
            const n = try self.readBackendOnce(&self.buf);
            if (n == 0 and self.eof) return false;
            self.buf_end = n;
        }
        return true;
    }

    fn consume(self: *BufferedInputStream, n: usize) void {
        self.buf_start += n;
        if (self.buf_start == self.buf_end) {
            self.buf_start = 0;
            self.buf_end = 0;
        }
        self.pos += n;
    }

    fn compact(self: *BufferedInputStream) void {
        if (self.buf_start == 0) return;
        const avail = self.buf_end - self.buf_start;
        if (avail > 0) {
            std.mem.copyForwards(u8, self.buf[0..avail], self.buf[self.buf_start..self.buf_end]);
        }
        self.buf_start = 0;
        self.buf_end = avail;
    }

    fn readBackendOnce(self: *BufferedInputStream, dst: []u8) !usize {
        if (dst.len == 0 or self.eof) return 0;
        switch (self.backend) {
            .file => |f| {
                const n = f.file.readStreaming(f.io, &.{dst}) catch |err| switch (err) {
                    error.EndOfStream => {
                        self.eof = true;
                        return 0;
                    },
                    else => {
                        self.had_io_error = true;
                        return err;
                    },
                };
                return n;
            },
            .memory => |*m| {
                if (m.pos >= m.data.len) {
                    self.eof = true;
                    return 0;
                }
                const take = @min(@min(dst.len, m.max_chunk), m.data.len - m.pos);
                @memcpy(dst[0..take], m.data[m.pos .. m.pos + take]);
                m.pos += take;
                return take;
            },
        }
    }
};

test "BufferedInputStream replays peeked header, handles 1-byte chunks, and skips forward" {
    const payload = "fLaC0123456789abcdefghij";
    var s = BufferedInputStream.initMemory(payload, 1);

    const magic = try s.peek(4);
    try std.testing.expectEqualStrings("fLaC", magic);
    try std.testing.expectEqual(@as(u64, 0), s.pos);

    var head: [6]u8 = undefined;
    try std.testing.expectEqual(@as(usize, 6), try s.readFull(&head));
    try std.testing.expectEqualStrings("fLaC01", &head);
    try std.testing.expectEqual(@as(u64, 6), s.pos);

    try std.testing.expect(try s.skipForward(8));
    try std.testing.expectEqual(@as(u64, 14), s.pos);

    var tail: [16]u8 = undefined;
    const got = try s.readFull(&tail);
    try std.testing.expectEqual(@as(usize, 10), got);
    try std.testing.expectEqualStrings("abcdefghij", tail[0..got]);
    try std.testing.expectEqual(@as(u64, payload.len), s.pos);
    try std.testing.expectEqual(@as(usize, 0), try s.readSome(&tail));
    try std.testing.expect(!(try s.skipForward(1)));
}
