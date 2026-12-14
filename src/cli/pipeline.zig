//! Streaming decode -> optional r8brain resample -> libpomaac encode -> L-SMASH/ADTS mux pipeline.

const std = @import("std");
const Io = std.Io;
const libpomaac = @import("libpomaac");
const audio_io = @import("io");
const resample = @import("resample");
const mux = @import("mux");
const meta = @import("meta");
const args = @import("args.zig");

pub const RunSummary = struct {
    input_frames: u64,
    packets: u64,
    sample_rate: u32,
    channels: u8,
};

pub fn runEncode(allocator: std.mem.Allocator, io_ctx: Io, opts: args.EncodeOptions) !RunSummary {
    const in_path_z = try allocator.dupeSentinel(u8, opts.input_path, 0);
    defer allocator.free(in_path_z);

    var tags: meta.TagSet = .{};
    defer tags.deinit(allocator);

    var source = try audio_io.AudioSource.openPath(allocator, in_path_z, &tags);
    defer source.deinit();

    const src_info = source.info();
    const channels: u8 = @intCast(src_info.channels);
    const enc_rate: u32 = opts.target_rate orelse blk: {
        if (libpomaac.config.isSupportedLcSampleRate(src_info.sample_rate)) {
            break :blk src_info.sample_rate;
        }
        break :blk 48000;
    };

    const container = args.inferFormat(opts);
    const enc_cfg: libpomaac.Config = .{
        .sample_rate = enc_rate,
        .channels = channels,
        .bitrate_mode = opts.bitrate_mode,
        .bitrate_bps = opts.bitrate_bps,
        .vbr_quality = opts.vbr_quality,
        .encoder_quality = opts.quality,
        .output_format = if (container == .adts) .adts else .raw,
    };

    var enc = try libpomaac.Encoder.init(allocator, enc_cfg);
    defer enc.deinit();

    var maybe_resampler: ?resample.Resampler = null;
    defer if (maybe_resampler) |*r| r.deinit();
    if (src_info.sample_rate != enc_rate) {
        maybe_resampler = try resample.Resampler.init(src_info.sample_rate, enc_rate, 1024, channels);
    }

    const Sink = union(enum) {
        mp4: mux.mp4.Mp4Muxer,
        raw: mux.adts_raw.RawSink,
    };

    const out_path_z = try allocator.dupeSentinel(u8, opts.output_path, 0);
    defer allocator.free(out_path_z);

    var sink: Sink = switch (container) {
        .m4a, .auto => .{ .mp4 = try mux.mp4.Mp4Muxer.create(allocator, out_path_z, enc.streamInfo()) },
        .adts, .raw => .{ .raw = try mux.adts_raw.RawSink.create(io_ctx, opts.output_path) },
    };
    defer switch (sink) {
        .mp4 => |*m| m.deinit(),
        .raw => |*r| r.close(),
    };

    const chunk_frames: usize = 1024;
    const in_buf = try allocator.alloc(f32, chunk_frames * channels);
    defer allocator.free(in_buf);

    const rs_out_cap: usize = 4096;
    const rs_buf = try allocator.alloc(f32, rs_out_cap * channels);
    defer allocator.free(rs_buf);

    const pkt_buf = try allocator.alloc(u8, enc.streamInfo().max_packet_bytes);
    defer allocator.free(pkt_buf);

    while (true) {
        const read_frames = try source.readFramesF32(in_buf);
        if (read_frames == 0) break;

        const pcm_to_push: []const f32 = if (maybe_resampler) |*rs| blk: {
            const out_frames = try rs.processInterleavedF32(in_buf[0 .. read_frames * channels], rs_buf);
            break :blk rs_buf[0 .. out_frames * channels];
        } else in_buf[0 .. read_frames * channels];

        var pushed_frames: usize = 0;
        const total_frames = pcm_to_push.len / channels;
        while (pushed_frames < total_frames) {
            const slice = pcm_to_push[pushed_frames * channels ..];
            const accepted = try enc.pushInterleavedF32(slice);
            pushed_frames += accepted;

            while (true) {
                switch (try enc.pullPacket(pkt_buf)) {
                    .packet => |pkt| switch (sink) {
                        .mp4 => |*m| try m.writePacket(pkt.bytes),
                        .raw => |*r| try r.writePacket(pkt.bytes),
                    },
                    .need_more_input => break,
                    .end_of_stream => break,
                }
            }
        }
    }

    enc.flush();
    while (true) {
        switch (try enc.pullPacket(pkt_buf)) {
            .packet => |pkt| switch (sink) {
                .mp4 => |*m| try m.writePacket(pkt.bytes),
                .raw => |*r| try r.writePacket(pkt.bytes),
            },
            .need_more_input => unreachable,
            .end_of_stream => break,
        }
    }

    const stats = try enc.finishStats();
    if (opts.copy_tags and tags.encoder == null) {
        try tags.setField(allocator, "encoder", "pomaac " ++ libpomaac.version_string);
    }

    switch (sink) {
        .mp4 => |*m| try m.finish(stats, if (opts.copy_tags) &tags else null, opts.gapless),
        .raw => {},
    }

    return .{
        .input_frames = stats.total_input_samples,
        .packets = stats.total_packets,
        .sample_rate = enc_rate,
        .channels = channels,
    };
}
