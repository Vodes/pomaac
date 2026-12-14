//! Raw AAC / ADTS file output sink.

const std = @import("std");
const Io = std.Io;

pub const RawSink = struct {
    io: Io,
    file: Io.File,
    bytes_written: u64 = 0,

    pub fn create(io: Io, path: []const u8) !RawSink {
        const file = try Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
        return .{
            .io = io,
            .file = file,
        };
    }

    pub fn writePacket(self: *RawSink, bytes: []const u8) !void {
        try self.file.writeStreamingAll(self.io, bytes);
        self.bytes_written += bytes.len;
    }

    pub fn close(self: *RawSink) void {
        self.file.close(self.io);
        self.* = undefined;
    }
};
