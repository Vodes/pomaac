//! WAV, RF64, and Wave64 streaming decoder backed by `dr_wav`.

const std = @import("std");
const builtin = @import("builtin");
const c = @import("c_dr_wav");
const stream_mod = @import("stream.zig");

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
    stream: ?*stream_mod.BufferedInputStream = null,
    unknown_length: bool = false,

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

    /// Opens a forward-only WAV/RF64/W64 stream (e.g. stdin pipe).
    /// Transfers ownership of `input` (allocated with `allocator`) on success;
    /// on error the caller remains responsible for freeing `input`.
    pub fn openStream(allocator: std.mem.Allocator, input: *stream_mod.BufferedInputStream) Error!WavReader {
        const handle = try allocator.create(c.drwav);
        errdefer allocator.destroy(handle);

        const ok = c.drwav_init_ex(
            handle,
            onReadStream,
            onSeekStream,
            onTellStream,
            null,
            input,
            null,
            c.DRWAV_SEQUENTIAL,
            null,
        );
        if (ok == 0) {
            return error.OpenFailed;
        }

        var unknown_length = false;
        if (isStreamingUnknownSize(handle)) {
            unknown_length = true;
            const bytes_per_frame = pcmBytesPerFrame(handle);
            const aligned_max = if (bytes_per_frame > 0)
                std.math.maxInt(u64) - (std.math.maxInt(u64) % bytes_per_frame)
            else
                std.math.maxInt(u64);
            // Keep `drwav.totalPCMFrameCount` non-zero because dr_wav clamps reads against it;
            // `info()` reports 0 when `unknown_length` is set.
            handle.totalPCMFrameCount = if (bytes_per_frame > 0) aligned_max / bytes_per_frame else std.math.maxInt(u64);
            handle.dataChunkDataSize = aligned_max;
            handle.bytesRemaining = aligned_max;
        }

        return .{
            .allocator = allocator,
            .handle = handle,
            .stream = input,
            .unknown_length = unknown_length,
        };
    }

    pub fn deinit(self: *WavReader) void {
        _ = c.drwav_uninit(self.handle);
        self.allocator.destroy(self.handle);
        if (self.stream) |s| self.allocator.destroy(s);
        self.* = undefined;
    }

    pub fn hadReadError(self: *const WavReader) bool {
        if (self.stream) |s| return s.had_io_error;
        return false;
    }

    fn pcmBytesPerFrame(handle: *const c.drwav) u64 {
        if ((handle.bitsPerSample & 7) == 0) {
            return (@as(u64, handle.bitsPerSample) * @as(u64, handle.channels)) >> 3;
        }
        return handle.fmt.blockAlign;
    }

    fn matchesAlignedSentinel(sz: u64, sentinel: u64, bytes_per_frame: u64) bool {
        if (bytes_per_frame == 0) return sz == sentinel;
        return sz == sentinel - (sentinel % bytes_per_frame);
    }

    fn isStreamingUnknownSize(handle: *const c.drwav) bool {
        const sz = handle.dataChunkDataSize;
        if (sz == 0) return true;
        const bpf = pcmBytesPerFrame(handle);
        return switch (handle.container) {
            c.drwav_container_riff, c.drwav_container_rifx => sz >= 0xFFFF_FF00 or
                matchesAlignedSentinel(sz, 0x7FFF_FFFF, bpf) or
                matchesAlignedSentinel(sz, 0x7FFF_F000, bpf),
            c.drwav_container_rf64 => sz >= 0x7FFF_FFFF_FFFF_FF00 or
                matchesAlignedSentinel(sz, 0xFFFF_FFFF, bpf),
            c.drwav_container_w64 => sz >= 0x7FFF_FFFF_FFFF_FF00,
            else => false,
        };
    }

    fn onReadStream(user_data: ?*anyopaque, buf_out: ?*anyopaque, bytes_to_read: usize) callconv(.c) usize {
        if (bytes_to_read == 0) return 0;
        const stream: *stream_mod.BufferedInputStream = @ptrCast(@alignCast(user_data orelse return 0));
        const ptr: [*]u8 = @ptrCast(buf_out orelse return 0);
        return stream.readFull(ptr[0..bytes_to_read]) catch 0;
    }

    fn onSeekStream(user_data: ?*anyopaque, offset: c_int, origin: c.drwav_seek_origin) callconv(.c) c.drwav_bool32 {
        const stream: *stream_mod.BufferedInputStream = @ptrCast(@alignCast(user_data orelse return 0));
        switch (origin) {
            c.DRWAV_SEEK_CUR => {
                if (offset < 0) return 0;
                if (offset == 0) return 1;
                const ok = stream.skipForward(@intCast(offset)) catch return 0;
                return if (ok) 1 else 0;
            },
            c.DRWAV_SEEK_SET => {
                if (offset < 0) return 0;
                const target: u64 = @intCast(offset);
                if (target < stream.pos) return 0;
                if (target == stream.pos) return 1;
                const ok = stream.skipForward(target - stream.pos) catch return 0;
                return if (ok) 1 else 0;
            },
            else => return 0,
        }
    }

    fn onTellStream(user_data: ?*anyopaque, p_cursor: [*c]c.drwav_int64) callconv(.c) c.drwav_bool32 {
        const stream: *stream_mod.BufferedInputStream = @ptrCast(@alignCast(user_data orelse return 0));
        if (p_cursor == null) return 0;
        p_cursor.* = std.math.cast(c.drwav_int64, stream.pos) orelse return 0;
        return 1;
    }

    pub fn info(self: *const WavReader) Info {
        return .{
            .sample_rate = self.handle.sampleRate,
            .channels = self.handle.channels,
            .bits_per_sample = self.handle.bitsPerSample,
            .total_pcm_frame_count = if (self.unknown_length) 0 else self.handle.totalPCMFrameCount,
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

test "WavReader.openStream decodes streamed RIFF, RF64, W64 (unknown sizes) and finite WAV with trailing junk" {
    const alloc = std.testing.allocator;
    const sample_rate: u32 = 48000;
    const channels: u16 = 2;
    const num_frames: u32 = 8;
    const data_bytes: u32 = num_frames * channels * 2;

    var pcm_bytes: [data_bytes]u8 = undefined;
    for (0..num_frames * channels) |i| {
        const sample: i16 = if (i % 2 == 0) 16384 else -16384;
        std.mem.writeInt(i16, pcm_bytes[i * 2 ..][0..2], sample, .little);
    }

    // 1. Streamed RIFF with 0xFFFFFFFF sizes + LIST chunk before data, fed 1 byte at a time.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(alloc);
        try buf.appendSlice(alloc, "RIFF");
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, 0xFFFF_FFFF)));
        try buf.appendSlice(alloc, "WAVE");
        try buf.appendSlice(alloc, "fmt ");
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, 16)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, 1)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, channels)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, sample_rate)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, sample_rate * channels * 2)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, channels * 2)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, 16)));
        // LIST metadata chunk that must be skipped forward over the stream
        try buf.appendSlice(alloc, "LIST");
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, 12)));
        try buf.appendSlice(alloc, "INFOISFT\x00\x00\x00\x00");
        try buf.appendSlice(alloc, "data");
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, 0xFFFF_FFFF)));
        try buf.appendSlice(alloc, &pcm_bytes);

        const s = try alloc.create(stream_mod.BufferedInputStream);
        s.* = stream_mod.BufferedInputStream.initMemory(buf.items, 1);

        var r = WavReader.openStream(alloc, s) catch |err| {
            alloc.destroy(s);
            return err;
        };
        defer r.deinit();
        try std.testing.expectEqual(@as(u64, 0), r.info().total_pcm_frame_count);
        try std.testing.expectEqual(sample_rate, r.info().sample_rate);
        try std.testing.expectEqual(channels, r.info().channels);

        var out: [num_frames * channels + 8]f32 = undefined;
        try std.testing.expectEqual(@as(usize, num_frames), r.readFramesF32(&out));
        try std.testing.expectEqual(@as(usize, 0), r.readFramesF32(&out));
        try std.testing.expectApproxEqAbs(@as(f32, 0.5), out[0], 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, -0.5), out[1], 1e-4);
    }

    // 2. Streamed RF64 with ds64.dataSize == 0 (ffmpeg -rf64 always -f wav - layout), fed 3 bytes at a time.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(alloc);
        try buf.appendSlice(alloc, "RF64");
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, 0xFFFF_FFFF)));
        try buf.appendSlice(alloc, "WAVE");
        try buf.appendSlice(alloc, "ds64");
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, 28)));
        try buf.appendNTimes(alloc, 0, 28);
        try buf.appendSlice(alloc, "fmt ");
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, 16)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, 1)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, channels)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, sample_rate)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, sample_rate * channels * 2)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, channels * 2)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, 16)));
        try buf.appendSlice(alloc, "data");
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, 0xFFFF_FFFF)));
        try buf.appendSlice(alloc, &pcm_bytes);

        const s = try alloc.create(stream_mod.BufferedInputStream);
        s.* = stream_mod.BufferedInputStream.initMemory(buf.items, 3);

        var r = WavReader.openStream(alloc, s) catch |err| {
            alloc.destroy(s);
            return err;
        };
        defer r.deinit();
        try std.testing.expectEqual(@as(u64, 0), r.info().total_pcm_frame_count);

        var out: [num_frames * channels + 8]f32 = undefined;
        try std.testing.expectEqual(@as(usize, num_frames), r.readFramesF32(&out));
        try std.testing.expectApproxEqAbs(@as(f32, 0.5), out[0], 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, -0.5), out[1], 1e-4);
    }

    // 3. Streamed W64 with INT64_MAX data chunk size (ffmpeg -f w64 - layout), fed 5 bytes at a time.
    {
        const guid_riff = [_]u8{ 0x72, 0x69, 0x66, 0x66, 0x2e, 0x91, 0xcf, 0x11, 0xa5, 0xd6, 0x28, 0xdb, 0x04, 0xc1, 0x00, 0x00 };
        const guid_wave = [_]u8{ 0x77, 0x61, 0x76, 0x65, 0xf3, 0xac, 0xd3, 0x11, 0x8c, 0xd1, 0x00, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a };
        const guid_fmt = [_]u8{ 0x66, 0x6d, 0x74, 0x20, 0xf3, 0xac, 0xd3, 0x11, 0x8c, 0xd1, 0x00, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a };
        const guid_data = [_]u8{ 0x64, 0x61, 0x74, 0x61, 0xf3, 0xac, 0xd3, 0x11, 0x8c, 0xd1, 0x00, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a };

        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(alloc);
        try buf.appendSlice(alloc, &guid_riff);
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u64, 0xFFFF_FFFF_FFFF_FFFF)));
        try buf.appendSlice(alloc, &guid_wave);
        try buf.appendSlice(alloc, &guid_fmt);
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u64, 24 + 16)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, 1)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, channels)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, sample_rate)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, sample_rate * channels * 2)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, channels * 2)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, 16)));
        try buf.appendSlice(alloc, &guid_data);
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u64, 0x7FFF_FFFF_FFFF_FFFF)));
        try buf.appendSlice(alloc, &pcm_bytes);

        const s = try alloc.create(stream_mod.BufferedInputStream);
        s.* = stream_mod.BufferedInputStream.initMemory(buf.items, 5);

        var r = WavReader.openStream(alloc, s) catch |err| {
            alloc.destroy(s);
            return err;
        };
        defer r.deinit();
        try std.testing.expectEqual(@as(u64, 0), r.info().total_pcm_frame_count);

        var out: [num_frames * channels + 8]f32 = undefined;
        try std.testing.expectEqual(@as(usize, num_frames), r.readFramesF32(&out));
        try std.testing.expectApproxEqAbs(@as(f32, 0.5), out[0], 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, -0.5), out[1], 1e-4);
    }

    // 4. Finite RIFF WAV over a pipe preserves exact frame count and stops before trailing JUNK chunk.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(alloc);
        try buf.appendSlice(alloc, "RIFF");
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, 36 + data_bytes + 16)));
        try buf.appendSlice(alloc, "WAVE");
        try buf.appendSlice(alloc, "fmt ");
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, 16)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, 1)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, channels)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, sample_rate)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, sample_rate * channels * 2)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, channels * 2)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, 16)));
        try buf.appendSlice(alloc, "data");
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, data_bytes)));
        try buf.appendSlice(alloc, &pcm_bytes);
        try buf.appendSlice(alloc, "JUNK\x08\x00\x00\x00deadbeef");

        const s = try alloc.create(stream_mod.BufferedInputStream);
        s.* = stream_mod.BufferedInputStream.initMemory(buf.items, 7);

        var r = WavReader.openStream(alloc, s) catch |err| {
            alloc.destroy(s);
            return err;
        };
        defer r.deinit();
        try std.testing.expectEqual(@as(u64, num_frames), r.info().total_pcm_frame_count);

        var out: [(num_frames + 8) * channels]f32 = undefined;
        try std.testing.expectEqual(@as(usize, num_frames), r.readFramesF32(&out));
        try std.testing.expectEqual(@as(usize, 0), r.readFramesF32(&out));
    }

    // 5. Streamed 24-bit stereo RIFF with SoX 0x7FFF_F000 sentinel (not divisible by 6-byte frame).
    {
        const pcm24_bytes_len = num_frames * channels * 3;
        var pcm24: [pcm24_bytes_len]u8 = @splat(0);
        for (0..num_frames * channels) |i| {
            // +0.5 -> +0x400000, -0.5 -> -0x400000 (little-endian 24-bit signed)
            if (i % 2 == 0) {
                pcm24[i * 3 + 2] = 0x40;
            } else {
                pcm24[i * 3 + 2] = 0xC0;
            }
        }

        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(alloc);
        try buf.appendSlice(alloc, "RIFF");
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, 0x7FFF_F024)));
        try buf.appendSlice(alloc, "WAVE");
        try buf.appendSlice(alloc, "fmt ");
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, 16)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, 1)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, channels)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, sample_rate)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, sample_rate * channels * 3)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, channels * 3)));
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u16, 24)));
        try buf.appendSlice(alloc, "data");
        try buf.appendSlice(alloc, &std.mem.toBytes(std.mem.nativeToLittle(u32, 0x7FFF_F000)));
        try buf.appendSlice(alloc, &pcm24);

        const s = try alloc.create(stream_mod.BufferedInputStream);
        s.* = stream_mod.BufferedInputStream.initMemory(buf.items, 4);

        var r = WavReader.openStream(alloc, s) catch |err| {
            alloc.destroy(s);
            return err;
        };
        defer r.deinit();
        try std.testing.expectEqual(@as(u64, 0), r.info().total_pcm_frame_count);

        var out: [num_frames * channels + 8]f32 = undefined;
        try std.testing.expectEqual(@as(usize, num_frames), r.readFramesF32(&out));
        try std.testing.expectApproxEqAbs(@as(f32, 0.5), out[0], 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, -0.5), out[1], 1e-4);
    }
}
