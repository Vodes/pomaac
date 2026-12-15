//! Unified audio input layer (`dr_wav`, `libFLAC`, raw PCM).

const std = @import("std");
const meta = @import("meta");

pub const wav = @import("wav.zig");
pub const flac = @import("flac.zig");
pub const raw = @import("raw.zig");
pub const stream = @import("stream.zig");

pub const SourceInfo = struct {
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
    total_frames: ?u64,
    format_name: []const u8,
};

pub const DetectedFormat = enum {
    flac,
    wav,
    unknown,
};

/// Detects audio container format from leading magic bytes (`"fLaC"` for FLAC,
/// `"RIFF"`/`"RF64"`/`"RIFX"`/`"riff"` for WAV/RF64/W64 via `dr_wav`).
pub fn detectFormatFromMagic(header: []const u8) DetectedFormat {
    if (header.len < 4) return .unknown;
    const magic = header[0..4];
    if (std.mem.eql(u8, magic, "fLaC")) return .flac;
    if (std.mem.eql(u8, magic, "RIFF") or
        std.mem.eql(u8, magic, "RF64") or
        std.mem.eql(u8, magic, "RIFX") or
        std.mem.eql(u8, magic, "riff"))
    {
        return .wav;
    }
    return .unknown;
}

fn sniffFileFormat(io: std.Io, path: []const u8) DetectedFormat {
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return .unknown;
    defer f.close(io);
    var header: [4]u8 = undefined;
    var rbuf: [16]u8 = undefined;
    var reader = f.reader(io, &rbuf);
    reader.interface.readSliceAll(&header) catch return .unknown;
    return detectFormatFromMagic(&header);
}

pub const AudioSource = union(enum) {
    wav_file: wav.WavReader,
    flac_file: flac.FlacReader,

    pub fn openPath(allocator: std.mem.Allocator, io: std.Io, path_z: [:0]const u8, tags: *meta.TagSet) !AudioSource {
        const path: []const u8 = path_z;
        if (std.mem.eql(u8, path, "-")) {
            return openStdin(allocator, io, tags);
        }
        const is_flac = switch (sniffFileFormat(io, path)) {
            .flac => true,
            .wav => false,
            .unknown => std.ascii.endsWithIgnoreCase(path, ".flac"),
        };
        if (is_flac) {
            return .{ .flac_file = try flac.FlacReader.openFile(allocator, path_z, tags) };
        }
        return .{ .wav_file = try wav.WavReader.openFile(allocator, path_z) };
    }

    pub fn openStdin(allocator: std.mem.Allocator, io: std.Io, tags: *meta.TagSet) !AudioSource {
        const input = try allocator.create(stream.BufferedInputStream);
        errdefer allocator.destroy(input);
        input.* = stream.BufferedInputStream.initStdin(io);
        return openStream(allocator, input, tags);
    }

    /// Opens a forward-only FLAC or WAV/RF64/W64 stream by sniffing its leading magic bytes.
    /// Transfers ownership of `input` (allocated with `allocator`) on success;
    /// on error the caller remains responsible for freeing `input`.
    pub fn openStream(allocator: std.mem.Allocator, input: *stream.BufferedInputStream, tags: *meta.TagSet) !AudioSource {
        const magic = try input.peek(4);
        return switch (detectFormatFromMagic(magic)) {
            .flac => .{ .flac_file = try flac.FlacReader.openStream(allocator, input, tags) },
            .wav => .{ .wav_file = try wav.WavReader.openStream(allocator, input) },
            .unknown => error.UnsupportedFormat,
        };
    }

    pub fn deinit(self: *AudioSource) void {
        switch (self.*) {
            .wav_file => |*r| r.deinit(),
            .flac_file => |*r| r.deinit(),
        }
    }

    pub fn info(self: *const AudioSource) SourceInfo {
        return switch (self.*) {
            .wav_file => |*r| blk: {
                const i = r.info();
                break :blk .{
                    .sample_rate = i.sample_rate,
                    .channels = i.channels,
                    .bits_per_sample = i.bits_per_sample,
                    .total_frames = if (i.total_pcm_frame_count > 0) i.total_pcm_frame_count else null,
                    .format_name = "WAV/RF64/W64",
                };
            },
            .flac_file => |*r| blk: {
                const i = r.info();
                break :blk .{
                    .sample_rate = i.sample_rate,
                    .channels = i.channels,
                    .bits_per_sample = i.bits_per_sample,
                    .total_frames = if (i.total_samples > 0) i.total_samples else null,
                    .format_name = "FLAC",
                };
            },
        };
    }

    pub fn readFramesF32(self: *AudioSource, out_interleaved: []f32) !usize {
        return switch (self.*) {
            .wav_file => |*r| blk: {
                const n = r.readFramesF32(out_interleaved);
                if (r.hadReadError()) return error.ReadFailed;
                break :blk n;
            },
            .flac_file => |*r| try r.readFramesF32(out_interleaved),
        };
    }
};

test "detectFormatFromMagic identifies FLAC and WAV/RF64/W64 headers" {
    try std.testing.expectEqual(DetectedFormat.flac, detectFormatFromMagic("fLaC\x00\x00"));
    try std.testing.expectEqual(DetectedFormat.wav, detectFormatFromMagic("RIFF\x24\x00\x00\x00"));
    try std.testing.expectEqual(DetectedFormat.wav, detectFormatFromMagic("RF64\xff\xff\xff\xff"));
    try std.testing.expectEqual(DetectedFormat.wav, detectFormatFromMagic("RIFX\x00\x00\x00\x24"));
    try std.testing.expectEqual(DetectedFormat.wav, detectFormatFromMagic("riff\x2e\x91\xcf\x11"));
    try std.testing.expectEqual(DetectedFormat.unknown, detectFormatFromMagic("FORM\x00\x00\x00\x00"));
    try std.testing.expectEqual(DetectedFormat.unknown, detectFormatFromMagic("RI"));
    try std.testing.expectEqual(DetectedFormat.unknown, detectFormatFromMagic("OggS"));
}

test "AudioSource.openPath prefers magic bytes over misleading file extension" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Write a minimal valid 48 kHz stereo PCM WAV under a misleading `.flac` extension.
    const data_bytes: u32 = 4 * 2 * 2;
    var wav_buf: [44 + data_bytes]u8 = @splat(0);
    @memcpy(wav_buf[0..4], "RIFF");
    std.mem.writeInt(u32, wav_buf[4..8], 36 + data_bytes, .little);
    @memcpy(wav_buf[8..12], "WAVE");
    @memcpy(wav_buf[12..16], "fmt ");
    std.mem.writeInt(u32, wav_buf[16..20], 16, .little);
    std.mem.writeInt(u16, wav_buf[20..22], 1, .little);
    std.mem.writeInt(u16, wav_buf[22..24], 2, .little);
    std.mem.writeInt(u32, wav_buf[24..28], 48000, .little);
    std.mem.writeInt(u32, wav_buf[28..32], 48000 * 4, .little);
    std.mem.writeInt(u16, wav_buf[32..34], 4, .little);
    std.mem.writeInt(u16, wav_buf[34..36], 16, .little);
    @memcpy(wav_buf[36..40], "data");
    std.mem.writeInt(u32, wav_buf[40..44], data_bytes, .little);

    {
        const f = try tmp.dir.createFile(io, "misnamed.flac", .{ .truncate = true });
        defer f.close(io);
        try f.writeStreamingAll(io, &wav_buf);
    }

    const tmp_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(tmp_path);
    const full_path = try std.fmt.allocPrintSentinel(alloc, "{s}/misnamed.flac", .{tmp_path}, 0);
    defer alloc.free(full_path);

    var tags: meta.TagSet = .{};
    defer tags.deinit(alloc);

    var src = try AudioSource.openPath(alloc, io, full_path, &tags);
    defer src.deinit();
    try std.testing.expectEqual(@as(u32, 48000), src.info().sample_rate);
    try std.testing.expectEqual(@as(u16, 2), src.info().channels);
    try std.testing.expectEqualStrings("WAV/RF64/W64", src.info().format_name);

    // Also verify AudioSource.openStream sniffs magic bytes and rejects unknown headers without leaking.
    {
        const s = try alloc.create(stream.BufferedInputStream);
        s.* = stream.BufferedInputStream.initMemory(&wav_buf, 2);

        var stream_src = AudioSource.openStream(alloc, s, &tags) catch |err| {
            alloc.destroy(s);
            return err;
        };
        defer stream_src.deinit();
        try std.testing.expectEqual(@as(u32, 48000), stream_src.info().sample_rate);
        try std.testing.expectEqualStrings("WAV/RF64/W64", stream_src.info().format_name);
    }
    {
        var flac_tags: meta.TagSet = .{};
        defer flac_tags.deinit(alloc);
        const s = try alloc.create(stream.BufferedInputStream);
        s.* = stream.BufferedInputStream.initMemory(&flac.test_streamed_flac_bytes, 1);

        var flac_src = AudioSource.openStream(alloc, s, &flac_tags) catch |err| {
            alloc.destroy(s);
            return err;
        };
        defer flac_src.deinit();
        try std.testing.expectEqual(@as(u32, 48000), flac_src.info().sample_rate);
        try std.testing.expectEqual(@as(?u64, null), flac_src.info().total_frames);
        try std.testing.expectEqualStrings("FLAC", flac_src.info().format_name);
        try std.testing.expectEqualStrings("PipeTest", flac_tags.title.?);
    }
    {
        const bad = try alloc.create(stream.BufferedInputStream);
        defer alloc.destroy(bad);
        bad.* = stream.BufferedInputStream.initMemory("OggS\x00\x02\x00\x00", 2);
        try std.testing.expectError(error.UnsupportedFormat, AudioSource.openStream(alloc, bad, &tags));
    }
}

test {
    std.testing.refAllDecls(@This());
    _ = wav;
    _ = flac;
    _ = raw;
    _ = stream;
}
