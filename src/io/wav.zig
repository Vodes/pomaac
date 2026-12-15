//! WAV, RF64, and Wave64 streaming decoder backed by `dr_wav`.

const std = @import("std");
const builtin = @import("builtin");
const c = @import("c_dr_wav");

pub const Info = struct {
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
    total_pcm_frame_count: u64,
};

pub const Error = error{
    OpenFailed,
    OutOfMemory,
};

pub const WavReader = struct {
    allocator: std.mem.Allocator,
    handle: *c.drwav,

    pub fn openFile(allocator: std.mem.Allocator, path_z: [:0]const u8) Error!WavReader {
        // Heap-allocate `c.drwav` because dr_wav stores internal self-pointers
        // (e.g. `pUserData = &handle.memoryStream`), so the struct address must stay stable.
        const handle = try allocator.create(c.drwav);
        errdefer allocator.destroy(handle);
        const ok = if (builtin.os.tag == .windows) blk: {
            const wide_z = std.unicode.utf8ToUtf16LeAllocZ(allocator, path_z) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.OpenFailed,
            };
            defer allocator.free(wide_z);
            break :blk c.drwav_init_file_w(handle, wide_z.ptr, null);
        } else c.drwav_init_file(handle, path_z.ptr, null);
        if (ok == 0) {
            return error.OpenFailed;
        }
        return .{ .allocator = allocator, .handle = handle };
    }

    pub fn openMemory(allocator: std.mem.Allocator, bytes: []const u8) Error!WavReader {
        const handle = try allocator.create(c.drwav);
        errdefer allocator.destroy(handle);
        if (c.drwav_init_memory(handle, bytes.ptr, bytes.len, null) == 0) {
            return error.OpenFailed;
        }
        return .{ .allocator = allocator, .handle = handle };
    }

    pub fn deinit(self: *WavReader) void {
        _ = c.drwav_uninit(self.handle);
        self.allocator.destroy(self.handle);
        self.* = undefined;
    }

    pub fn info(self: *const WavReader) Info {
        return .{
            .sample_rate = self.handle.sampleRate,
            .channels = self.handle.channels,
            .bits_per_sample = self.handle.bitsPerSample,
            .total_pcm_frame_count = self.handle.totalPCMFrameCount,
        };
    }

    /// Reads up to `out_interleaved.len / channels` frames as normalized `[-1, 1]` f32 samples.
    pub fn readFramesF32(self: *WavReader, out_interleaved: []f32) usize {
        const ch: usize = self.handle.channels;
        if (ch == 0) return 0;
        const frames_to_read: u64 = @intCast(out_interleaved.len / ch);
        const frames_read = c.drwav_read_pcm_frames_f32(self.handle, frames_to_read, out_interleaved.ptr);
        return @intCast(frames_read);
    }
};

test "dr_wav decodes an in-memory 48kHz stereo PCM WAV accurately" {
    const sample_rate: u32 = 48000;
    const channels: u16 = 2;
    const num_frames: u32 = 8;
    const data_bytes: u32 = num_frames * channels * 2;
    const riff_size: u32 = 36 + data_bytes;

    var wav_buf: [44 + data_bytes]u8 = undefined;
    @memcpy(wav_buf[0..4], "RIFF");
    std.mem.writeInt(u32, wav_buf[4..8], riff_size, .little);
    @memcpy(wav_buf[8..12], "WAVE");
    @memcpy(wav_buf[12..16], "fmt ");
    std.mem.writeInt(u32, wav_buf[16..20], 16, .little);
    std.mem.writeInt(u16, wav_buf[20..22], 1, .little); // PCM
    std.mem.writeInt(u16, wav_buf[22..24], channels, .little);
    std.mem.writeInt(u32, wav_buf[24..28], sample_rate, .little);
    std.mem.writeInt(u32, wav_buf[28..32], sample_rate * channels * 2, .little);
    std.mem.writeInt(u16, wav_buf[32..34], channels * 2, .little);
    std.mem.writeInt(u16, wav_buf[34..36], 16, .little);
    @memcpy(wav_buf[36..40], "data");
    std.mem.writeInt(u32, wav_buf[40..44], data_bytes, .little);

    for (0..num_frames * channels) |i| {
        const sample: i16 = if (i % 2 == 0) 16384 else -16384;
        std.mem.writeInt(i16, wav_buf[44 + i * 2 ..][0..2], sample, .little);
    }

    var reader = try WavReader.openMemory(std.testing.allocator, &wav_buf);
    defer reader.deinit();

    const meta_info = reader.info();
    try std.testing.expectEqual(sample_rate, meta_info.sample_rate);
    try std.testing.expectEqual(channels, meta_info.channels);
    try std.testing.expectEqual(@as(u64, num_frames), meta_info.total_pcm_frame_count);

    var out: [num_frames * channels]f32 = undefined;
    const read = reader.readFramesF32(&out);
    try std.testing.expectEqual(@as(usize, num_frames), read);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), out[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, -0.5), out[1], 1e-4);

    // File-open round-trip with non-ASCII UTF-8 filename (verifies UTF-16LE path handling on Windows).
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const unicode_name = "caf\xC3\xA9_\xE3\x83\x86\xE3\x82\xB9\xE3\x83\x88.wav";
    try tmp.dir.writeFile(io, .{ .sub_path = unicode_name, .data = &wav_buf });
    const tmp_path = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(tmp_path);
    const full_path = try std.fmt.allocPrintSentinel(std.testing.allocator, "{s}/{s}", .{ tmp_path, unicode_name }, 0);
    defer std.testing.allocator.free(full_path);

    var file_reader = try WavReader.openFile(std.testing.allocator, full_path);
    defer file_reader.deinit();
    var file_out: [num_frames * channels]f32 = undefined;
    try std.testing.expectEqual(@as(usize, num_frames), file_reader.readFramesF32(&file_out));
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), file_out[0], 1e-4);
}
