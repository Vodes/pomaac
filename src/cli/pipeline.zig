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

const Sink = union(enum) {
    mp4: mux.mp4.Mp4Muxer,
    raw: mux.adts_raw.RawSink,

    fn writePacket(self: *Sink, bytes: []const u8) !void {
        switch (self.*) {
            .mp4 => |*m| try m.writePacket(bytes),
            .raw => |*r| try r.writePacket(bytes),
        }
    }
};

fn drainPackets(
    enc: *libpomaac.Encoder,
    sink: *Sink,
    pkt_buf: []u8,
    packets_to_drop: *u64,
    flushing: bool,
) !void {
    while (true) {
        switch (try enc.pullPacket(pkt_buf)) {
            .packet => |pkt| {
                if (packets_to_drop.* > 0) {
                    packets_to_drop.* -= 1;
                } else {
                    try sink.writePacket(pkt.bytes);
                }
            },
            .need_more_input => {
                if (flushing) unreachable;
                break;
            },
            .end_of_stream => break,
        }
    }
}

fn pushFramesAndDrain(
    enc: *libpomaac.Encoder,
    sink: *Sink,
    pkt_buf: []u8,
    pcm: []const f32,
    channels: usize,
    packets_to_drop: *u64,
) !void {
    var pushed_frames: usize = 0;
    const total_frames = pcm.len / channels;
    while (pushed_frames < total_frames) {
        const slice = pcm[pushed_frames * channels ..];
        const accepted = try enc.pushInterleavedF32(slice);
        pushed_frames += accepted;
        try drainPackets(enc, sink, pkt_buf, packets_to_drop, false);
    }
}

/// Computes the number of leading priming frames to trim and the leading silence
/// samples to prepend before input so decoded sample 0 aligns with input sample 0.
pub fn computeNoDelayTrim(encoder_delay_samples: u32, frame_size_samples: u32) struct {
    trim_frames: u64,
    lead_silence_frames: u64,
} {
    const frame_sz: u64 = frame_size_samples;
    const delay: u64 = encoder_delay_samples;
    const trim_frames = (delay + frame_sz - 1) / frame_sz;
    return .{
        .trim_frames = trim_frames,
        .lead_silence_frames = trim_frames * frame_sz - delay,
    };
}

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

    const stream_info = enc.streamInfo();
    const out_path_z = try allocator.dupeSentinel(u8, opts.output_path, 0);
    defer allocator.free(out_path_z);

    var sink: Sink = switch (container) {
        .m4a, .auto => .{ .mp4 = try mux.mp4.Mp4Muxer.create(allocator, out_path_z, stream_info) },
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

    const pkt_buf = try allocator.alloc(u8, stream_info.max_packet_bytes);
    defer allocator.free(pkt_buf);

    const no_delay_plan = computeNoDelayTrim(stream_info.encoder_delay_samples, stream_info.frame_size_samples);
    var no_delay_primed = false;
    var lead_silence_pushed: u64 = 0;
    var packets_to_drop: u64 = 0;

    while (true) {
        const read_frames = try source.readFramesF32(in_buf);
        if (read_frames == 0) break;

        const pcm_to_push: []const f32 = if (maybe_resampler) |*rs| blk: {
            const out_frames = try rs.processInterleavedF32(in_buf[0 .. read_frames * channels], rs_buf);
            break :blk rs_buf[0 .. out_frames * channels];
        } else in_buf[0 .. read_frames * channels];

        if (pcm_to_push.len == 0) continue;

        if (opts.no_delay and !no_delay_primed) {
            no_delay_primed = true;
            packets_to_drop = no_delay_plan.trim_frames;
            if (no_delay_plan.lead_silence_frames > 0) {
                var remaining: usize = @intCast(no_delay_plan.lead_silence_frames);
                const zero_chunk_frames = @min(remaining, chunk_frames);
                const zero_buf = try allocator.alloc(f32, zero_chunk_frames * channels);
                defer allocator.free(zero_buf);
                @memset(zero_buf, 0.0);

                while (remaining > 0) {
                    const n = @min(remaining, zero_chunk_frames);
                    try pushFramesAndDrain(&enc, &sink, pkt_buf, zero_buf[0 .. n * channels], channels, &packets_to_drop);
                    remaining -= n;
                }
                lead_silence_pushed = no_delay_plan.lead_silence_frames;
            }
        }

        try pushFramesAndDrain(&enc, &sink, pkt_buf, pcm_to_push, channels, &packets_to_drop);
    }

    enc.flush();
    try drainPackets(&enc, &sink, pkt_buf, &packets_to_drop, true);

    var stats = try enc.finishStats();
    if (opts.no_delay) {
        stats.encoder_delay_samples = 0;
        if (no_delay_primed) {
            const dropped = no_delay_plan.trim_frames - packets_to_drop;
            stats.total_input_samples -|= lead_silence_pushed;
            stats.total_packets -|= dropped;
            const coded = stats.total_packets * @as(u64, stream_info.frame_size_samples);
            stats.padding_samples = if (coded >= stats.total_input_samples)
                @intCast(coded - stats.total_input_samples)
            else
                0;
        }
    }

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

test "computeNoDelayTrim aligns AAC-LC 2112-sample delay to 3 frames with 960-sample lead silence" {
    const plan = computeNoDelayTrim(2112, 1024);
    try std.testing.expectEqual(@as(u64, 3), plan.trim_frames);
    try std.testing.expectEqual(@as(u64, 960), plan.lead_silence_frames);
    try std.testing.expectEqual(@as(u64, 2112) + plan.lead_silence_frames, plan.trim_frames * 1024);

    const exact = computeNoDelayTrim(2048, 1024);
    try std.testing.expectEqual(@as(u64, 2), exact.trim_frames);
    try std.testing.expectEqual(@as(u64, 0), exact.lead_silence_frames);
}
