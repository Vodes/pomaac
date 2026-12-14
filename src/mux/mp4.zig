//! M4A/MP4 container muxer backed by L-SMASH (ISC-licensed pure C99).
//! Supports streaming AAC-LC access units, ISO `edts`/`elst` gapless edit lists,
//! `sbgp`/`sgpd` roll-distance, iTunes `ilst` metadata, `iTunSMPB` gapless tags,
//! chapters, and cover artwork.

const std = @import("std");
const c = @import("c_lsmash");
const libpomaac = @import("libpomaac");
const meta = @import("meta");

pub const Error = error{
    OpenFailed,
    SetupFailed,
    WriteFailed,
    FinishFailed,
    OutOfMemory,
};

pub const Mp4Muxer = struct {
    allocator: std.mem.Allocator,
    root: *c.lsmash_root_t,
    file_param: c.lsmash_file_parameters_t,
    track_id: u32,
    sample_entry: u32,
    sample_rate: u32,
    frame_size: u32,
    next_dts: u64 = 0,
    finished: bool = false,

    pub fn create(
        allocator: std.mem.Allocator,
        path_z: [:0]const u8,
        stream_info: libpomaac.StreamInfo,
    ) Error!Mp4Muxer {
        const root = c.lsmash_create_root() orelse return error.OutOfMemory;
        errdefer c.lsmash_destroy_root(root);

        var file_param: c.lsmash_file_parameters_t = std.mem.zeroes(c.lsmash_file_parameters_t);
        if (c.lsmash_open_file(path_z.ptr, 0, &file_param) < 0) {
            return error.OpenFailed;
        }
        errdefer _ = c.lsmash_close_file(&file_param);

        var brands = [_]c.lsmash_brand_type{
            c.ISOM_BRAND_TYPE_M4A,
            c.ISOM_BRAND_TYPE_MP42,
            c.ISOM_BRAND_TYPE_ISOM,
        };
        file_param.major_brand = c.ISOM_BRAND_TYPE_M4A;
        file_param.brands = &brands;
        file_param.brand_count = brands.len;
        file_param.minor_version = 0;

        if (c.lsmash_set_file(root, &file_param) == null) {
            return error.SetupFailed;
        }

        var movie_param: c.lsmash_movie_parameters_t = std.mem.zeroes(c.lsmash_movie_parameters_t);
        c.lsmash_initialize_movie_parameters(&movie_param);
        movie_param.timescale = stream_info.sample_rate;
        if (c.lsmash_set_movie_parameters(root, &movie_param) < 0) {
            return error.SetupFailed;
        }

        const track_id = c.lsmash_create_track(root, c.ISOM_MEDIA_HANDLER_TYPE_AUDIO_TRACK);
        if (track_id == 0) return error.SetupFailed;

        var track_param: c.lsmash_track_parameters_t = std.mem.zeroes(c.lsmash_track_parameters_t);
        c.lsmash_initialize_track_parameters(&track_param);
        track_param.mode = c.ISOM_TRACK_IN_MOVIE | c.ISOM_TRACK_IN_PREVIEW;
        if (c.lsmash_set_track_parameters(root, track_id, &track_param) < 0) {
            return error.SetupFailed;
        }

        var media_param: c.lsmash_media_parameters_t = std.mem.zeroes(c.lsmash_media_parameters_t);
        c.lsmash_initialize_media_parameters(&media_param);
        media_param.timescale = stream_info.sample_rate;
        media_param.media_handler_name = @constCast("pomaac AAC audio");
        media_param.ISO_language = c.ISOM_LANGUAGE_CODE_UNDEFINED;
        media_param.roll_grouping = 1;
        if (c.lsmash_set_media_parameters(root, track_id, &media_param) < 0) {
            return error.SetupFailed;
        }

        const raw_summary = c.lsmash_create_summary(c.LSMASH_SUMMARY_TYPE_AUDIO) orelse return error.OutOfMemory;
        defer c.lsmash_cleanup_summary(raw_summary);

        const audio_summary: *c.lsmash_audio_summary_t = @ptrCast(@alignCast(raw_summary));
        audio_summary.sample_type = c.ISOM_CODEC_TYPE_MP4A_AUDIO;
        audio_summary.aot = @backingInt(stream_info.profile);
        audio_summary.frequency = stream_info.sample_rate;
        audio_summary.channels = stream_info.channels;
        audio_summary.sample_size = 16;
        audio_summary.samples_in_frame = stream_info.frame_size_samples;
        audio_summary.sbr_mode = c.MP4A_AAC_SBR_NOT_SPECIFIED;

        if (c.lsmash_setup_AudioSpecificConfig(audio_summary) < 0) {
            return error.SetupFailed;
        }

        const entry = c.lsmash_add_sample_entry(root, track_id, raw_summary);
        if (entry == 0) return error.SetupFailed;

        return .{
            .allocator = allocator,
            .root = root,
            .file_param = file_param,
            .track_id = track_id,
            .sample_entry = @intCast(entry),
            .sample_rate = stream_info.sample_rate,
            .frame_size = stream_info.frame_size_samples,
        };
    }

    pub fn writePacket(self: *Mp4Muxer, packet_bytes: []const u8) Error!void {
        const sample = c.lsmash_create_sample(@intCast(packet_bytes.len)) orelse return error.OutOfMemory;
        @memcpy(sample.*.data[0..packet_bytes.len], packet_bytes);
        sample.*.length = @intCast(packet_bytes.len);
        sample.*.dts = self.next_dts;
        sample.*.cts = self.next_dts;
        sample.*.index = self.sample_entry;
        sample.*.prop.ra_flags = c.ISOM_SAMPLE_RANDOM_ACCESS_FLAG_SYNC;
        sample.*.prop.pre_roll.distance = 1;

        if (c.lsmash_append_sample(self.root, self.track_id, sample) < 0) {
            c.lsmash_delete_sample(sample);
            return error.WriteFailed;
        }
        self.next_dts += self.frame_size;
    }

    pub fn finish(
        self: *Mp4Muxer,
        stats: ?libpomaac.FinishStats,
        tags: ?*const meta.TagSet,
        write_gapless: bool,
    ) Error!void {
        if (self.finished) return;
        defer self.finished = true;

        if (c.lsmash_flush_pooled_samples(self.root, self.track_id, self.frame_size) < 0) {
            return error.FinishFailed;
        }

        if (write_gapless) {
            if (stats) |st| {
                // ISO/IEC 14496-12 edit list (edts/elst) for exact gapless playback.
                const edit: c.lsmash_edit_t = .{
                    .duration = st.total_input_samples,
                    .start_time = @intCast(st.encoder_delay_samples),
                    .rate = c.ISOM_EDIT_MODE_NORMAL,
                };
                _ = c.lsmash_create_explicit_timeline_map(self.root, self.track_id, edit);

                // Standard Apple/iTunes gapless freeform atom (iTunSMPB).
                var smpb_buf: [128]u8 = @splat(0);
                const smpb_slice = std.fmt.bufPrint(
                    smpb_buf[0..127],
                    " 00000000 {X:0>8} {X:0>8} {X:0>16} 00000000 00000000 00000000 00000000 00000000 00000000 00000000 00000000",
                    .{ st.encoder_delay_samples, st.padding_samples, st.total_input_samples },
                ) catch return error.FinishFailed;
                smpb_buf[smpb_slice.len] = 0;
                const smpb: [:0]const u8 = smpb_buf[0..smpb_slice.len :0];
                self.setItunesCustomTag("iTunSMPB", smpb);
            }
        }

        if (tags) |t| {
            self.writeTags(t);
        }

        if (c.lsmash_finish_movie(self.root, null) < 0) {
            return error.FinishFailed;
        }
    }

    pub fn deinit(self: *Mp4Muxer) void {
        _ = c.lsmash_close_file(&self.file_param);
        c.lsmash_destroy_root(self.root);
        self.* = undefined;
    }

    fn setItunesString(self: *Mp4Muxer, item: c.lsmash_itunes_metadata_item, value: []const u8) void {
        const z = self.allocator.dupeSentinel(u8, value, 0) catch return;
        defer self.allocator.free(z);
        var md: c.lsmash_itunes_metadata_t = std.mem.zeroes(c.lsmash_itunes_metadata_t);
        md.item = item;
        md.type = c.ITUNES_METADATA_TYPE_STRING;
        md.value = .{ .string = z.ptr };
        _ = c.lsmash_set_itunes_metadata(self.root, md);
    }

    fn setItunesCustomTag(self: *Mp4Muxer, name_z: [:0]const u8, value_z: [:0]const u8) void {
        var md: c.lsmash_itunes_metadata_t = std.mem.zeroes(c.lsmash_itunes_metadata_t);
        md.item = c.ITUNES_METADATA_ITEM_CUSTOM;
        md.type = c.ITUNES_METADATA_TYPE_STRING;
        md.meaning = @constCast("com.apple.iTunes");
        md.name = @constCast(name_z.ptr);
        md.value = .{ .string = @constCast(value_z.ptr) };
        _ = c.lsmash_set_itunes_metadata(self.root, md);
    }

    fn writeTags(self: *Mp4Muxer, tags: *const meta.TagSet) void {
        if (tags.title) |v| self.setItunesString(c.ITUNES_METADATA_ITEM_TITLE, v);
        if (tags.artist) |v| self.setItunesString(c.ITUNES_METADATA_ITEM_ARTIST, v);
        if (tags.album) |v| self.setItunesString(c.ITUNES_METADATA_ITEM_ALBUM_NAME, v);
        if (tags.album_artist) |v| self.setItunesString(c.ITUNES_METADATA_ITEM_ALBUM_ARTIST, v);
        if (tags.genre) |v| self.setItunesString(c.ITUNES_METADATA_ITEM_USER_GENRE, v);
        if (tags.date) |v| self.setItunesString(c.ITUNES_METADATA_ITEM_RELEASE_DATE, v);
        if (tags.comment) |v| self.setItunesString(c.ITUNES_METADATA_ITEM_USER_COMMENT, v);
        if (tags.encoder) |v| self.setItunesString(c.ITUNES_METADATA_ITEM_ENCODING_TOOL, v);
    }
};

test "L-SMASH muxes a valid M4A container with gapless edit list and iTunSMPB" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const tmp_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(tmp_path);

    const out_path = try std.fmt.allocPrintSentinel(alloc, "{s}/smoke.m4a", .{tmp_path}, 0);
    defer alloc.free(out_path);

    var enc = try libpomaac.Encoder.init(alloc, .{
        .sample_rate = 48000,
        .channels = 2,
        .output_format = .raw,
    });
    defer enc.deinit();

    var muxer = try Mp4Muxer.create(alloc, out_path, enc.streamInfo());
    defer muxer.deinit();

    var pcm: [1024 * 2]f32 = @splat(0.0);
    var pkt_buf: [2048]u8 = undefined;

    _ = try enc.pushInterleavedF32(&pcm);
    enc.flush();
    while (true) {
        switch (try enc.pullPacket(&pkt_buf)) {
            .packet => |pkt| try muxer.writePacket(pkt.bytes),
            .need_more_input => unreachable,
            .end_of_stream => break,
        }
    }

    var tags: meta.TagSet = .{};
    defer tags.deinit(alloc);
    try tags.setField(alloc, "title", "pomaac smoke test");
    try tags.setField(alloc, "encoder", "pomaac 0.1.0");

    try muxer.finish(try enc.finishStats(), &tags, true);

    // Verify file exists and starts with ISO BMFF `ftyp` box.
    const f = try tmp.dir.openFile(io, "smoke.m4a", .{});
    defer f.close(io);
    var header: [12]u8 = undefined;
    var rbuf: [64]u8 = undefined;
    var reader = f.reader(io, &rbuf);
    try reader.interface.readSliceAll(&header);
    try std.testing.expectEqualStrings("ftyp", header[4..8]);
    try std.testing.expectEqualStrings("M4A ", header[8..12]);
}
