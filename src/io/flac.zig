//! Streaming FLAC decoder and metadata extractor backed by BSD-licensed `libFLAC`.

const std = @import("std");
const c = @import("c_flac");
const meta = @import("meta");

pub const Error = error{
    InitFailed,
    OpenFailed,
    DecodeFailed,
    OutOfMemory,
};

pub const Info = struct {
    sample_rate: u32 = 0,
    channels: u16 = 0,
    bits_per_sample: u16 = 0,
    total_samples: u64 = 0,
};

pub const NumberPair = struct {
    num: ?u16 = null,
    total: ?u16 = null,
};

const TextFieldMap = struct {
    vorbis_key: []const u8,
    tag_field: []const u8,
};

const text_field_map = [_]TextFieldMap{
    .{ .vorbis_key = "TITLE", .tag_field = "title" },
    .{ .vorbis_key = "ARTIST", .tag_field = "artist" },
    .{ .vorbis_key = "ALBUM", .tag_field = "album" },
    .{ .vorbis_key = "ALBUMARTIST", .tag_field = "album_artist" },
    .{ .vorbis_key = "GENRE", .tag_field = "genre" },
    .{ .vorbis_key = "DATE", .tag_field = "date" },
    .{ .vorbis_key = "COMMENT", .tag_field = "comment" },
    .{ .vorbis_key = "ENCODER", .tag_field = "encoder" },
};

/// Returns the exact normalization factor `2^-(bits_per_sample - 1)` for signed
/// FLAC PCM samples (`4 <= bits_per_sample <= 32`), or `null` if out of range.
pub fn pcmInvScale(bits_per_sample: u32) ?f64 {
    if (bits_per_sample < 4 or bits_per_sample > 32) return null;
    const shift: u6 = @intCast(bits_per_sample - 1);
    return 1.0 / @as(f64, @floatFromInt(@as(u64, 1) << shift));
}

/// Parses Vorbis track/disc values such as `"3"` or `"3/12"`.
pub fn parseNumberPair(raw: []const u8) NumberPair {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return .{};
    if (std.mem.indexOfScalar(u8, trimmed, '/')) |slash| {
        const left = std.mem.trim(u8, trimmed[0..slash], " \t\r\n");
        const right = std.mem.trim(u8, trimmed[slash + 1 ..], " \t\r\n");
        return .{
            .num = std.fmt.parseInt(u16, left, 10) catch null,
            .total = std.fmt.parseInt(u16, right, 10) catch null,
        };
    }
    return .{
        .num = std.fmt.parseInt(u16, trimmed, 10) catch null,
        .total = null,
    };
}

/// Applies a single `KEY=VALUE` Vorbis comment entry to `tags`.
pub fn applyVorbisComment(allocator: std.mem.Allocator, tags: *meta.TagSet, kv: []const u8) void {
    const eq = std.mem.indexOfScalar(u8, kv, '=') orelse return;
    const key = kv[0..eq];
    const val = kv[eq + 1 ..];

    inline for (text_field_map) |mapping| {
        if (std.ascii.eqlIgnoreCase(key, mapping.vorbis_key)) {
            tags.setField(allocator, mapping.tag_field, val) catch {};
            return;
        }
    }
    if (std.ascii.eqlIgnoreCase(key, "DESCRIPTION")) {
        if (tags.comment == null) {
            tags.setField(allocator, "comment", val) catch {};
        }
        return;
    }
    if (std.ascii.eqlIgnoreCase(key, "TRACKNUMBER")) {
        const pair = parseNumberPair(val);
        if (pair.num) |n| tags.track_number = n;
        if (pair.total) |t| tags.track_total = t;
        return;
    }
    if (std.ascii.eqlIgnoreCase(key, "TRACKTOTAL") or std.ascii.eqlIgnoreCase(key, "TOTALTRACKS")) {
        const pair = parseNumberPair(val);
        if (pair.num) |t| tags.track_total = t;
        return;
    }
    if (std.ascii.eqlIgnoreCase(key, "DISCNUMBER")) {
        const pair = parseNumberPair(val);
        if (pair.num) |n| tags.disc_number = n;
        if (pair.total) |t| tags.disc_total = t;
        return;
    }
    if (std.ascii.eqlIgnoreCase(key, "DISCTOTAL") or std.ascii.eqlIgnoreCase(key, "TOTALDISCS")) {
        const pair = parseNumberPair(val);
        if (pair.num) |t| tags.disc_total = t;
        return;
    }
}

const DecodeContext = struct {
    allocator: std.mem.Allocator,
    info: Info = .{},
    tags: *meta.TagSet,
    pcm_queue: std.ArrayList(f32) = .empty,
    read_pos: usize = 0,
    had_error: bool = false,
};

pub const FlacReader = struct {
    allocator: std.mem.Allocator,
    decoder: *c.FLAC__StreamDecoder,
    ctx: *DecodeContext,

    pub fn openFile(allocator: std.mem.Allocator, path_z: [:0]const u8, tags: *meta.TagSet) Error!FlacReader {
        // Allocate `ctx` before `decoder` so LIFO `errdefer` tears down the decoder
        // before freeing the `client_data` context it references.
        const ctx = allocator.create(DecodeContext) catch return error.OutOfMemory;
        errdefer allocator.destroy(ctx);
        ctx.* = .{
            .allocator = allocator,
            .tags = tags,
        };
        errdefer ctx.pcm_queue.deinit(allocator);

        const decoder = c.FLAC__stream_decoder_new() orelse return error.InitFailed;
        errdefer c.FLAC__stream_decoder_delete(decoder);

        _ = c.FLAC__stream_decoder_set_metadata_respond(decoder, c.FLAC__METADATA_TYPE_VORBIS_COMMENT);
        _ = c.FLAC__stream_decoder_set_metadata_respond(decoder, c.FLAC__METADATA_TYPE_PICTURE);

        const status = c.FLAC__stream_decoder_init_file(
            decoder,
            path_z.ptr,
            writeCallback,
            metadataCallback,
            errorCallback,
            ctx,
        );
        if (status != c.FLAC__STREAM_DECODER_INIT_STATUS_OK) {
            return error.OpenFailed;
        }
        errdefer _ = c.FLAC__stream_decoder_finish(decoder);

        if (c.FLAC__stream_decoder_process_until_end_of_metadata(decoder) == 0 or
            ctx.had_error or
            ctx.info.channels == 0 or
            ctx.info.sample_rate == 0)
        {
            return error.DecodeFailed;
        }

        return .{
            .allocator = allocator,
            .decoder = decoder,
            .ctx = ctx,
        };
    }

    pub fn deinit(self: *FlacReader) void {
        _ = c.FLAC__stream_decoder_finish(self.decoder);
        c.FLAC__stream_decoder_delete(self.decoder);
        self.ctx.pcm_queue.deinit(self.allocator);
        self.allocator.destroy(self.ctx);
        self.* = undefined;
    }

    pub fn info(self: *const FlacReader) Info {
        return self.ctx.info;
    }

    pub fn readFramesF32(self: *FlacReader, out_interleaved: []f32) Error!usize {
        const ch: usize = self.ctx.info.channels;
        if (ch == 0) return 0;
        const max_samples = (out_interleaved.len / ch) * ch;
        var written_samples: usize = 0;

        while (written_samples < max_samples) {
            const avail = self.ctx.pcm_queue.items.len - self.ctx.read_pos;
            if (avail > 0) {
                const take = @min(avail, max_samples - written_samples);
                @memcpy(
                    out_interleaved[written_samples .. written_samples + take],
                    self.ctx.pcm_queue.items[self.ctx.read_pos .. self.ctx.read_pos + take],
                );
                self.ctx.read_pos += take;
                written_samples += take;
                if (self.ctx.read_pos == self.ctx.pcm_queue.items.len) {
                    self.ctx.pcm_queue.clearRetainingCapacity();
                    self.ctx.read_pos = 0;
                }
                continue;
            }

            const state = c.FLAC__stream_decoder_get_state(self.decoder);
            if (state == c.FLAC__STREAM_DECODER_END_OF_STREAM) break;

            if (c.FLAC__stream_decoder_process_single(self.decoder) == 0 or self.ctx.had_error) {
                return error.DecodeFailed;
            }
            if (self.ctx.pcm_queue.items.len == 0 and
                c.FLAC__stream_decoder_get_state(self.decoder) == c.FLAC__STREAM_DECODER_END_OF_STREAM)
            {
                break;
            }
        }

        return written_samples / ch;
    }

    fn abortWrite(ctx: *DecodeContext) c.FLAC__StreamDecoderWriteStatus {
        ctx.had_error = true;
        return c.FLAC__STREAM_DECODER_WRITE_STATUS_ABORT;
    }

    fn writeCallback(
        _: ?*const c.FLAC__StreamDecoder,
        frame: ?*const c.FLAC__Frame,
        buffer: [*c]const [*c]const c.FLAC__int32,
        client_data: ?*anyopaque,
    ) callconv(.c) c.FLAC__StreamDecoderWriteStatus {
        const ctx: *DecodeContext = @ptrCast(@alignCast(client_data orelse return c.FLAC__STREAM_DECODER_WRITE_STATUS_ABORT));
        const fr = frame orelse return abortWrite(ctx);

        const blocksize: usize = fr.header.blocksize;
        const channels: usize = fr.header.channels;
        if (channels == 0 or channels != ctx.info.channels) return abortWrite(ctx);

        const inv_scale = pcmInvScale(fr.header.bits_per_sample) orelse return abortWrite(ctx);
        if (blocksize == 0) return c.FLAC__STREAM_DECODER_WRITE_STATUS_CONTINUE;

        if (buffer == null) return abortWrite(ctx);
        for (0..channels) |ch| {
            if (buffer[ch] == null) return abortWrite(ctx);
        }

        ctx.pcm_queue.ensureUnusedCapacity(ctx.allocator, blocksize * channels) catch return abortWrite(ctx);
        const out = ctx.pcm_queue.addManyAsSliceAssumeCapacity(blocksize * channels);

        if (fr.header.bits_per_sample <= 24 and channels == 2) {
            const left: [*]const i32 = @ptrCast(buffer[0]);
            const right: [*]const i32 = @ptrCast(buffer[1]);
            const scale_f32: f32 = @floatCast(inv_scale);
            const scale_v: @Vector(8, f32) = @splat(scale_f32);
            var i: usize = 0;
            while (i + 8 <= blocksize) : (i += 8) {
                const lv: @Vector(8, i32) = left[i..][0..8].*;
                const rv: @Vector(8, i32) = right[i..][0..8].*;
                const lf: @Vector(8, f32) = @as(@Vector(8, f32), @floatFromInt(lv)) * scale_v;
                const rf: @Vector(8, f32) = @as(@Vector(8, f32), @floatFromInt(rv)) * scale_v;
                out[2 * i ..][0..16].* = @shuffle(f32, lf, rf, [16]i32{ 0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8 });
            }
            while (i < blocksize) : (i += 1) {
                out[2 * i] = @as(f32, @floatFromInt(left[i])) * scale_f32;
                out[2 * i + 1] = @as(f32, @floatFromInt(right[i])) * scale_f32;
            }
        } else if (fr.header.bits_per_sample <= 24 and channels == 1) {
            const mono: [*]const i32 = @ptrCast(buffer[0]);
            const scale_f32: f32 = @floatCast(inv_scale);
            const scale_v: @Vector(8, f32) = @splat(scale_f32);
            var i: usize = 0;
            while (i + 8 <= blocksize) : (i += 8) {
                const mv: @Vector(8, i32) = mono[i..][0..8].*;
                out[i..][0..8].* = @as(@Vector(8, f32), @floatFromInt(mv)) * scale_v;
            }
            while (i < blocksize) : (i += 1) {
                out[i] = @as(f32, @floatFromInt(mono[i])) * scale_f32;
            }
        } else {
            for (0..blocksize) |i| {
                const base = i * channels;
                for (0..channels) |ch| {
                    out[base + ch] = @floatCast(@as(f64, @floatFromInt(buffer[ch][i])) * inv_scale);
                }
            }
        }
        return c.FLAC__STREAM_DECODER_WRITE_STATUS_CONTINUE;
    }

    fn metadataCallback(
        _: ?*const c.FLAC__StreamDecoder,
        metadata: ?*const c.FLAC__StreamMetadata,
        client_data: ?*anyopaque,
    ) callconv(.c) void {
        const ctx: *DecodeContext = @ptrCast(@alignCast(client_data orelse return));
        const md = metadata orelse return;
        switch (md.type) {
            c.FLAC__METADATA_TYPE_STREAMINFO => {
                const si = md.data.stream_info;
                ctx.info = .{
                    .sample_rate = si.sample_rate,
                    .channels = @intCast(@min(si.channels, std.math.maxInt(u16))),
                    .bits_per_sample = @intCast(@min(si.bits_per_sample, std.math.maxInt(u16))),
                    .total_samples = si.total_samples,
                };
            },
            c.FLAC__METADATA_TYPE_VORBIS_COMMENT => {
                const vc = md.data.vorbis_comment;
                if (vc.comments == null) return;
                for (0..vc.num_comments) |i| {
                    const entry = vc.comments[i];
                    if (entry.entry == null or entry.length == 0) continue;
                    applyVorbisComment(ctx.allocator, ctx.tags, entry.entry[0..entry.length]);
                }
            },
            c.FLAC__METADATA_TYPE_PICTURE => {
                const pic = md.data.picture;
                if (pic.data != null and pic.data_length > 0) {
                    const mime = if (pic.mime_type != null) std.mem.span(pic.mime_type) else "";
                    const fmt: meta.ArtworkFormat = if (std.ascii.eqlIgnoreCase(mime, "image/jpeg"))
                        .jpeg
                    else if (std.ascii.eqlIgnoreCase(mime, "image/png"))
                        .png
                    else
                        .unknown;
                    ctx.tags.addArtwork(ctx.allocator, fmt, mime, pic.data[0..pic.data_length]) catch {};
                }
            },
            else => {},
        }
    }

    fn errorCallback(
        _: ?*const c.FLAC__StreamDecoder,
        _: c.FLAC__StreamDecoderErrorStatus,
        client_data: ?*anyopaque,
    ) callconv(.c) void {
        const ctx: *DecodeContext = @ptrCast(@alignCast(client_data orelse return));
        ctx.had_error = true;
    }
};

test "libFLAC links and initializes a stream decoder cleanly" {
    const dec = c.FLAC__stream_decoder_new() orelse return error.TestUnexpectedResult;
    defer c.FLAC__stream_decoder_delete(dec);
    try std.testing.expectEqual(@as(c.FLAC__StreamDecoderState, c.FLAC__STREAM_DECODER_UNINITIALIZED), c.FLAC__stream_decoder_get_state(dec));
    const version = std.mem.span(c.FLAC__VERSION_STRING);
    try std.testing.expect(version.len > 0);
}

test "pcmInvScale normalizes 4..32-bit signed FLAC samples accurately without 32-bit +6 dB bug" {
    try std.testing.expectEqual(@as(?f64, null), pcmInvScale(0));
    try std.testing.expectEqual(@as(?f64, null), pcmInvScale(3));
    try std.testing.expectEqual(@as(?f64, null), pcmInvScale(33));

    const s16 = pcmInvScale(16).?;
    try std.testing.expectEqual(@as(f32, -1.0), @as(f32, @floatCast(@as(f64, -32768.0) * s16)));
    try std.testing.expectEqual(@as(f32, 0.5), @as(f32, @floatCast(@as(f64, 16384.0) * s16)));

    const s24 = pcmInvScale(24).?;
    try std.testing.expectEqual(@as(f32, -1.0), @as(f32, @floatCast(@as(f64, -8388608.0) * s24)));
    try std.testing.expectEqual(@as(f32, 0.5), @as(f32, @floatCast(@as(f64, 4194304.0) * s24)));

    const s32 = pcmInvScale(32).?;
    const min_i32: f64 = @floatFromInt(@as(i32, std.math.minInt(i32)));
    const half_i32: f64 = @floatFromInt(@as(i32, 1 << 30));
    try std.testing.expectEqual(@as(f32, -1.0), @as(f32, @floatCast(min_i32 * s32)));
    try std.testing.expectEqual(@as(f32, 0.5), @as(f32, @floatCast(half_i32 * s32)));
}

test "parseNumberPair and applyVorbisComment parse track/disc ratios and extended tags" {
    const p1 = parseNumberPair("3");
    try std.testing.expectEqual(@as(?u16, 3), p1.num);
    try std.testing.expectEqual(@as(?u16, null), p1.total);

    const p2 = parseNumberPair("3/12");
    try std.testing.expectEqual(@as(?u16, 3), p2.num);
    try std.testing.expectEqual(@as(?u16, 12), p2.total);

    const p3 = parseNumberPair(" 01 / 02 ");
    try std.testing.expectEqual(@as(?u16, 1), p3.num);
    try std.testing.expectEqual(@as(?u16, 2), p3.total);

    const p_bad = parseNumberPair("abc/def");
    try std.testing.expectEqual(@as(?u16, null), p_bad.num);
    try std.testing.expectEqual(@as(?u16, null), p_bad.total);

    const alloc = std.testing.allocator;
    var tags: meta.TagSet = .{};
    defer tags.deinit(alloc);

    applyVorbisComment(alloc, &tags, "TITLE=Song");
    applyVorbisComment(alloc, &tags, "DESCRIPTION=Desc Comment");
    applyVorbisComment(alloc, &tags, "COMMENT=Explicit Comment");
    applyVorbisComment(alloc, &tags, "DESCRIPTION=Should Not Overwrite");
    applyVorbisComment(alloc, &tags, "ENCODER=libFLAC 1.5.0");
    applyVorbisComment(alloc, &tags, "TRACKNUMBER=3/12");
    applyVorbisComment(alloc, &tags, "DISCNUMBER=1");
    applyVorbisComment(alloc, &tags, "TOTALDISCS=2");

    try std.testing.expectEqualStrings("Song", tags.title.?);
    try std.testing.expectEqualStrings("Explicit Comment", tags.comment.?);
    try std.testing.expectEqualStrings("libFLAC 1.5.0", tags.encoder.?);
    try std.testing.expectEqual(@as(?u16, 3), tags.track_number);
    try std.testing.expectEqual(@as(?u16, 12), tags.track_total);
    try std.testing.expectEqual(@as(?u16, 1), tags.disc_number);
    try std.testing.expectEqual(@as(?u16, 2), tags.disc_total);

    applyVorbisComment(alloc, &tags, "TOTALTRACKS=15");
    applyVorbisComment(alloc, &tags, "DISCTOTAL=4");
    try std.testing.expectEqual(@as(?u16, 15), tags.track_total);
    try std.testing.expectEqual(@as(?u16, 4), tags.disc_total);
}

test "writeCallback safely ignores zero-length FLAC blocks with null buffer pointers" {
    const alloc = std.testing.allocator;
    var tags: meta.TagSet = .{};
    defer tags.deinit(alloc);

    var ctx: DecodeContext = .{
        .allocator = alloc,
        .info = .{
            .sample_rate = 48000,
            .channels = 2,
            .bits_per_sample = 16,
            .total_samples = 0,
        },
        .tags = &tags,
    };
    defer ctx.pcm_queue.deinit(alloc);

    var fr: c.FLAC__Frame = std.mem.zeroes(c.FLAC__Frame);
    fr.header.blocksize = 0;
    fr.header.channels = 2;
    fr.header.bits_per_sample = 16;

    const status = FlacReader.writeCallback(null, &fr, null, &ctx);
    try std.testing.expectEqual(@as(c.FLAC__StreamDecoderWriteStatus, c.FLAC__STREAM_DECODER_WRITE_STATUS_CONTINUE), status);
    try std.testing.expectEqual(@as(usize, 0), ctx.pcm_queue.items.len);
    try std.testing.expect(!ctx.had_error);
}
