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
        const decoder = c.FLAC__stream_decoder_new() orelse return error.InitFailed;
        errdefer c.FLAC__stream_decoder_delete(decoder);

        const ctx = allocator.create(DecodeContext) catch return error.OutOfMemory;
        errdefer allocator.destroy(ctx);
        ctx.* = .{
            .allocator = allocator,
            .tags = tags,
        };
        errdefer ctx.pcm_queue.deinit(allocator);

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

        if (c.FLAC__stream_decoder_process_until_end_of_metadata(decoder) == 0 or ctx.had_error) {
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

    fn writeCallback(
        _: ?*const c.FLAC__StreamDecoder,
        frame: ?*const c.FLAC__Frame,
        buffer: [*c]const [*c]const c.FLAC__int32,
        client_data: ?*anyopaque,
    ) callconv(.c) c.FLAC__StreamDecoderWriteStatus {
        const ctx: *DecodeContext = @ptrCast(@alignCast(client_data orelse return c.FLAC__STREAM_DECODER_WRITE_STATUS_ABORT));
        const fr = frame orelse return c.FLAC__STREAM_DECODER_WRITE_STATUS_ABORT;

        const blocksize: usize = fr.header.blocksize;
        const channels: usize = fr.header.channels;
        const bps: u5 = @intCast(@min(fr.header.bits_per_sample, 31));
        const inv_scale: f32 = 1.0 / @as(f32, @floatFromInt(@as(u32, 1) << (bps - 1)));

        ctx.pcm_queue.ensureUnusedCapacity(ctx.allocator, blocksize * channels) catch {
            ctx.had_error = true;
            return c.FLAC__STREAM_DECODER_WRITE_STATUS_ABORT;
        };

        for (0..blocksize) |i| {
            for (0..channels) |ch| {
                const sample: f32 = @as(f32, @floatFromInt(buffer[ch][i])) * inv_scale;
                ctx.pcm_queue.appendAssumeCapacity(sample);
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
                    .channels = @intCast(si.channels),
                    .bits_per_sample = @intCast(si.bits_per_sample),
                    .total_samples = si.total_samples,
                };
            },
            c.FLAC__METADATA_TYPE_VORBIS_COMMENT => {
                const vc = md.data.vorbis_comment;
                for (0..vc.num_comments) |i| {
                    const entry = vc.comments[i];
                    if (entry.entry == null or entry.length == 0) continue;
                    const kv = entry.entry[0..entry.length];
                    const eq = std.mem.indexOfScalar(u8, kv, '=') orelse continue;
                    const key = kv[0..eq];
                    const val = kv[eq + 1 ..];
                    if (std.ascii.eqlIgnoreCase(key, "TITLE")) {
                        ctx.tags.setField(ctx.allocator, "title", val) catch {};
                    } else if (std.ascii.eqlIgnoreCase(key, "ARTIST")) {
                        ctx.tags.setField(ctx.allocator, "artist", val) catch {};
                    } else if (std.ascii.eqlIgnoreCase(key, "ALBUM")) {
                        ctx.tags.setField(ctx.allocator, "album", val) catch {};
                    } else if (std.ascii.eqlIgnoreCase(key, "ALBUMARTIST")) {
                        ctx.tags.setField(ctx.allocator, "album_artist", val) catch {};
                    } else if (std.ascii.eqlIgnoreCase(key, "GENRE")) {
                        ctx.tags.setField(ctx.allocator, "genre", val) catch {};
                    } else if (std.ascii.eqlIgnoreCase(key, "DATE")) {
                        ctx.tags.setField(ctx.allocator, "date", val) catch {};
                    }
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
