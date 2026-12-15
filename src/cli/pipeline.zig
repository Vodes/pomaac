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

pub const NoDelayPlan = struct {
    trim_frames: u64,
    lead_silence_frames: u64,
};

/// Computes the number of leading priming frames to trim and the leading silence
/// samples to prepend before input so decoded sample 0 aligns with input sample 0.
pub fn computeNoDelayTrim(encoder_delay_samples: u32, frame_size_samples: u32) NoDelayPlan {
    const frame_sz: u64 = frame_size_samples;
    const delay: u64 = encoder_delay_samples;
    const trim_frames = (delay + frame_sz - 1) / frame_sz;
    return .{
        .trim_frames = trim_frames,
        .lead_silence_frames = trim_frames * frame_sz - delay,
    };
}

const PushState = struct {
    allocator: std.mem.Allocator,
    enc: *libpomaac.Encoder,
    sink: *Sink,
    pkt_buf: []u8,
    channels: usize,
    chunk_frames: usize,
    no_delay: bool,
    no_delay_plan: NoDelayPlan,
    no_delay_primed: bool = false,
    lead_silence_pushed: u64 = 0,
    packets_to_drop: u64 = 0,

    fn push(self: *PushState, pcm: []const f32) !void {
        if (pcm.len == 0) return;

        if (self.no_delay and !self.no_delay_primed) {
            self.no_delay_primed = true;
            self.packets_to_drop = self.no_delay_plan.trim_frames;
            if (self.no_delay_plan.lead_silence_frames > 0) {
                var remaining: usize = @intCast(self.no_delay_plan.lead_silence_frames);
                const zero_chunk_frames = @min(remaining, self.chunk_frames);
                const zero_buf = try self.allocator.alloc(f32, zero_chunk_frames * self.channels);
                defer self.allocator.free(zero_buf);
                @memset(zero_buf, 0.0);

                while (remaining > 0) {
                    const n = @min(remaining, zero_chunk_frames);
                    try pushFramesAndDrain(
                        self.enc,
                        self.sink,
                        self.pkt_buf,
                        zero_buf[0 .. n * self.channels],
                        self.channels,
                        &self.packets_to_drop,
                    );
                    remaining -= n;
                }
                self.lead_silence_pushed = self.no_delay_plan.lead_silence_frames;
            }
        }

        try pushFramesAndDrain(self.enc, self.sink, self.pkt_buf, pcm, self.channels, &self.packets_to_drop);
    }
};

pub fn runEncode(allocator: std.mem.Allocator, io_ctx: Io, opts: args.EncodeOptions) !RunSummary {
    const in_path_z = try allocator.dupeSentinel(u8, opts.input_path, 0);
    defer allocator.free(in_path_z);

    var tags: meta.TagSet = .{};
    defer tags.deinit(allocator);

    var source = try audio_io.AudioSource.openPath(allocator, io_ctx, in_path_z, &tags);
    defer source.deinit();

    const src_info = source.info();
    if (src_info.channels < 1 or src_info.channels > 8) {
        return error.UnsupportedChannelCount;
    }
    if (src_info.sample_rate == 0) {
        return error.UnsupportedSampleRate;
    }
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

    const chunk_frames: usize = 1024;
    var maybe_resampler: ?resample.Resampler = null;
    defer if (maybe_resampler) |*r| r.deinit();
    if (src_info.sample_rate != enc_rate) {
        maybe_resampler = try resample.Resampler.init(src_info.sample_rate, enc_rate, chunk_frames, channels);
    }

    const stream_info = enc.streamInfo();
    var asc_buf: [libpomaac.bitstream.asc.max_asc_bytes]u8 = undefined;
    const asc_bytes = try enc.audioSpecificConfig(&asc_buf);

    const out_path_z = try allocator.dupeSentinel(u8, opts.output_path, 0);
    defer allocator.free(out_path_z);

    var sink: Sink = switch (container) {
        .m4a, .auto => .{ .mp4 = try mux.mp4.Mp4Muxer.create(allocator, out_path_z, stream_info, asc_bytes) },
        .adts, .raw => .{ .raw = try mux.adts_raw.RawSink.create(io_ctx, opts.output_path) },
    };
    defer switch (sink) {
        .mp4 => |*m| m.deinit(),
        .raw => |*r| r.close(),
    };

    const in_buf = try allocator.alloc(f32, chunk_frames * channels);
    defer allocator.free(in_buf);

    const rs_buf: ?[]f32 = if (maybe_resampler) |*rs| blk: {
        const rs_out_cap = @max(rs.maxOutFrames(chunk_frames), 1);
        break :blk try allocator.alloc(f32, rs_out_cap * channels);
    } else null;
    defer if (rs_buf) |buf| allocator.free(buf);

    const pkt_buf = try allocator.alloc(u8, stream_info.max_packet_bytes);
    defer allocator.free(pkt_buf);

    const no_delay_plan = computeNoDelayTrim(stream_info.encoder_delay_samples, stream_info.frame_size_samples);
    var push_state: PushState = .{
        .allocator = allocator,
        .enc = &enc,
        .sink = &sink,
        .pkt_buf = pkt_buf,
        .channels = channels,
        .chunk_frames = chunk_frames,
        .no_delay = opts.no_delay,
        .no_delay_plan = no_delay_plan,
    };

    while (true) {
        const read_frames = try source.readFramesF32(in_buf);
        if (read_frames == 0) break;

        const pcm_to_push: []const f32 = if (maybe_resampler) |*rs| blk: {
            const out_buf = rs_buf.?;
            const out_frames = try rs.processInterleavedF32(in_buf[0 .. read_frames * channels], out_buf);
            break :blk out_buf[0 .. out_frames * channels];
        } else in_buf[0 .. read_frames * channels];

        try push_state.push(pcm_to_push);
    }

    if (maybe_resampler) |*rs| {
        const out_buf = rs_buf.?;
        while (true) {
            const out_frames = try rs.drainInterleavedF32(out_buf);
            if (out_frames == 0) break;
            try push_state.push(out_buf[0 .. out_frames * channels]);
        }
    }

    enc.flush();
    try drainPackets(&enc, &sink, pkt_buf, &push_state.packets_to_drop, true);

    var stats = try enc.finishStats();
    if (opts.no_delay) {
        stats.encoder_delay_samples = 0;
        if (push_state.no_delay_primed) {
            const dropped = no_delay_plan.trim_frames - push_state.packets_to_drop;
            stats.total_input_samples -|= push_state.lead_silence_pushed;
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
