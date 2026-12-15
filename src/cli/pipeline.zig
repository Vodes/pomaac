//! Streaming decode -> optional r8brain resample -> libpomaac encode -> L-SMASH/ADTS mux pipeline.

const std = @import("std");
const Io = std.Io;
const libpomaac = @import("libpomaac");
const audio_io = @import("io");
const resample = @import("resample");
const mux = @import("mux");
const meta = @import("meta");
const args = @import("args.zig");
const ui = @import("ui.zig");

pub const EncodeJob = struct {
    input_path: []const u8,
    output_path: []const u8,
    container: args.ContainerFormat,
    settings: args.EncodeSettings = .{},
    track_index: usize = 0,
    track_total: usize = 1,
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

const PacketStats = struct {
    audio_bytes: u64 = 0,
    min_packet_bytes: u32 = std.math.maxInt(u32),
    max_packet_bytes: u32 = 0,
    written_packets: u64 = 0,

    fn record(self: *PacketStats, len: usize) void {
        const len_u32: u32 = @intCast(len);
        self.audio_bytes += len;
        if (len_u32 < self.min_packet_bytes) self.min_packet_bytes = len_u32;
        if (len_u32 > self.max_packet_bytes) self.max_packet_bytes = len_u32;
        self.written_packets += 1;
    }
};

pub const NoDelayPlan = struct {
    trim_frames: u64,
    lead_silence_frames: u64,
    remaining_delay_samples: u32,
};

/// Computes priming-frame trimming and leading silence to minimize AAC-LC encoder delay
/// to the theoretical 1-frame IMDCT overlap minimum (1024 samples) without causing
/// uncancelled TDAC aliasing on the first decoded audio frame.
pub fn computeNoDelayTrim(encoder_delay_samples: u32, frame_size_samples: u32) NoDelayPlan {
    const frame_sz: u64 = frame_size_samples;
    const delay: u64 = encoder_delay_samples;
    if (delay == 0 or frame_sz == 0) {
        return .{ .trim_frames = 0, .lead_silence_frames = 0, .remaining_delay_samples = 0 };
    }
    if (delay <= frame_sz) {
        return .{ .trim_frames = 0, .lead_silence_frames = 0, .remaining_delay_samples = encoder_delay_samples };
    }
    const aligned_frames = (delay + frame_sz - 1) / frame_sz;
    const trim_frames = aligned_frames -| 1;
    const remaining_frames = aligned_frames - trim_frames;
    return .{
        .trim_frames = trim_frames,
        .lead_silence_frames = aligned_frames * frame_sz - delay,
        .remaining_delay_samples = @intCast(remaining_frames * frame_sz),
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
    pkt_stats: PacketStats = .{},

    fn drain(self: *PushState, flushing: bool) !void {
        while (true) {
            switch (try self.enc.pullPacket(self.pkt_buf)) {
                .packet => |pkt| {
                    if (self.packets_to_drop > 0) {
                        self.packets_to_drop -= 1;
                    } else {
                        try self.sink.writePacket(pkt.bytes);
                        self.pkt_stats.record(pkt.bytes.len);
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

    fn pushRaw(self: *PushState, pcm: []const f32) !void {
        var pushed_frames: usize = 0;
        const total_frames = pcm.len / self.channels;
        while (pushed_frames < total_frames) {
            const accepted = try self.enc.pushInterleavedF32(pcm[pushed_frames * self.channels ..]);
            pushed_frames += accepted;
            try self.drain(false);
        }
    }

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
                    try self.pushRaw(zero_buf[0 .. n * self.channels]);
                    remaining -= n;
                }
                self.lead_silence_pushed = self.no_delay_plan.lead_silence_frames;
            }
        }

        try self.pushRaw(pcm);
    }
};

pub fn runEncode(
    allocator: std.mem.Allocator,
    io_ctx: Io,
    job: EncodeJob,
    progress: ?*ui.ProgressTracker,
) !ui.TrackSummary {
    const start_ts = Io.Clock.awake.now(io_ctx);
    errdefer if (progress) |p| p.failTrack();

    const in_path_z = try allocator.dupeSentinel(u8, job.input_path, 0);
    defer allocator.free(in_path_z);

    var tags: meta.TagSet = .{};
    defer tags.deinit(allocator);

    var source = try audio_io.AudioSource.openPath(allocator, io_ctx, in_path_z, &tags);
    defer source.deinit();

    const src_info = source.info();
    if (src_info.channels < 1 or src_info.channels > 8) return error.UnsupportedChannelCount;
    if (src_info.sample_rate == 0) return error.UnsupportedSampleRate;

    const channels: u8 = @intCast(src_info.channels);
    const enc_rate: u32 = job.settings.target_rate orelse blk: {
        if (libpomaac.config.isSupportedLcSampleRate(src_info.sample_rate)) {
            break :blk src_info.sample_rate;
        }
        break :blk 48000;
    };

    const enc_cfg: libpomaac.Config = .{
        .sample_rate = enc_rate,
        .channels = channels,
        .bitrate_mode = job.settings.bitrate_mode,
        .bitrate_bps = job.settings.bitrate_bps,
        .vbr_quality = job.settings.vbr_quality,
        .fast = job.settings.fast,
        .output_format = if (job.container == .adts) .adts else .raw,
    };

    var enc = try libpomaac.Encoder.init(allocator, enc_cfg);
    defer enc.deinit();

    const chunk_frames: usize = 4096;
    var maybe_resampler: ?resample.Resampler = null;
    defer if (maybe_resampler) |*r| r.deinit();
    if (src_info.sample_rate != enc_rate) {
        maybe_resampler = try resample.Resampler.init(src_info.sample_rate, enc_rate, chunk_frames, channels);
    }

    const stream_info = enc.streamInfo();
    var asc_buf: [libpomaac.bitstream.asc.max_asc_bytes]u8 = undefined;
    const asc_bytes = try enc.audioSpecificConfig(&asc_buf);

    if (progress) |p| {
        try p.beginTrack(.{
            .track_index = job.track_index,
            .track_total = job.track_total,
            .input_path = job.input_path,
            .output_path = job.output_path,
            .src = src_info,
            .enc_sample_rate = enc_rate,
            .container = job.container,
            .settings = job.settings,
        });
    }

    const out_path_z = try allocator.dupeSentinel(u8, job.output_path, 0);
    defer allocator.free(out_path_z);

    var stats: libpomaac.FinishStats = undefined;
    var pkt_stats: PacketStats = .{};
    var src_frames_read: u64 = 0;

    // Inner scope ensures the muxer/file handle is flushed and closed before statFile().
    {
        var sink: Sink = switch (job.container) {
            .m4a, .auto => .{ .mp4 = try mux.mp4.Mp4Muxer.create(allocator, out_path_z, stream_info, asc_bytes) },
            .adts, .raw => .{ .raw = try mux.adts_raw.RawSink.create(io_ctx, job.output_path) },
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
            .no_delay = job.settings.no_delay,
            .no_delay_plan = no_delay_plan,
        };

        while (true) {
            const read_frames = try source.readFramesF32(in_buf);
            if (read_frames == 0) break;
            src_frames_read += read_frames;

            const pcm_to_push: []const f32 = if (maybe_resampler) |*rs| blk: {
                const out_buf = rs_buf.?;
                const out_frames = try rs.processInterleavedF32(in_buf[0 .. read_frames * channels], out_buf);
                break :blk out_buf[0 .. out_frames * channels];
            } else in_buf[0 .. read_frames * channels];

            try push_state.push(pcm_to_push);
            if (progress) |p| {
                try p.update(src_frames_read, push_state.pkt_stats.audio_bytes);
            }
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
        try push_state.drain(true);

        stats = try enc.finishStats();
        if (job.settings.no_delay) {
            if (push_state.no_delay_primed) {
                const dropped = no_delay_plan.trim_frames - push_state.packets_to_drop;
                stats.encoder_delay_samples = no_delay_plan.remaining_delay_samples;
                stats.total_input_samples -|= push_state.lead_silence_pushed;
                stats.total_packets -|= dropped;
                const coded = stats.total_packets * @as(u64, stream_info.frame_size_samples);
                const payload_with_delay = stats.total_input_samples + @as(u64, stats.encoder_delay_samples);
                stats.padding_samples = if (coded >= payload_with_delay)
                    @intCast(coded - payload_with_delay)
                else
                    0;
            } else {
                stats.encoder_delay_samples = 0;
            }
        }

        if (job.settings.copy_tags) {
            var settings_buf: [128]u8 = undefined;
            const settings_str = formatEncoderSettings(&settings_buf, job.settings, src_info.sample_rate, enc_rate);
            var enc_buf: [192]u8 = undefined;
            const enc_str = std.fmt.bufPrint(&enc_buf, "pomaac {s}, AAC-LC, {s}", .{
                libpomaac.version_string,
                settings_str,
            }) catch "pomaac " ++ libpomaac.version_string;
            try tags.setField(allocator, "encoder", enc_str);
        }

        switch (sink) {
            .mp4 => |*m| try m.finish(stats, if (job.settings.copy_tags) &tags else null, job.settings.gapless),
            .raw => {},
        }
        pkt_stats = push_state.pkt_stats;
    }

    const output_file_bytes: u64 = blk: {
        const st = Io.Dir.cwd().statFile(io_ctx, job.output_path, .{}) catch break :blk pkt_stats.audio_bytes;
        break :blk st.size;
    };

    const elapsed_ns_i96 = start_ts.durationTo(Io.Clock.awake.now(io_ctx)).nanoseconds;
    const summary: ui.TrackSummary = .{
        .input_frames = stats.total_input_samples,
        .src_input_frames = src_frames_read,
        .packets = stats.total_packets,
        .sample_rate = enc_rate,
        .channels = channels,
        .src_bits_per_sample = src_info.bits_per_sample,
        .audio_bytes = pkt_stats.audio_bytes,
        .output_file_bytes = output_file_bytes,
        .min_packet_bytes = if (pkt_stats.written_packets > 0) pkt_stats.min_packet_bytes else 0,
        .max_packet_bytes = pkt_stats.max_packet_bytes,
        .elapsed_ns = @intCast(@max(elapsed_ns_i96, 1)),
        .encoder_delay_samples = stats.encoder_delay_samples,
        .padding_samples = stats.padding_samples,
    };

    if (progress) |p| {
        try p.finishTrack(summary);
    }

    return summary;
}

fn formatEncoderSettings(buf: []u8, settings: args.EncodeSettings, src_rate: u32, enc_rate: u32) []const u8 {
    var fbs: std.Io.Writer = .fixed(buf);
    var q_buf: [16]u8 = undefined;
    switch (settings.bitrate_mode) {
        .tvbr => fbs.print("--vbr {s}", .{args.formatVbrQuality(&q_buf, settings.vbr_quality)}) catch {},
        .cbr => fbs.print("--cbr {d}", .{settings.bitrate_bps / 1000}) catch {},
        .abr => fbs.print("--abr {d}", .{settings.bitrate_bps / 1000}) catch {},
        .cvbr => fbs.print("--cvbr {d}", .{settings.bitrate_bps / 1000}) catch {},
    }
    if (settings.fast) fbs.writeAll(" --fast") catch {};
    if (enc_rate != src_rate) fbs.print(" --rate {d}", .{enc_rate}) catch {};
    if (settings.no_delay) fbs.writeAll(" --no-delay") catch {};
    return fbs.buffered();
}

test "computeNoDelayTrim reduces AAC-LC 2112-sample delay to 1-frame (1024-sample) IMDCT overlap" {
    const plan = computeNoDelayTrim(2112, 1024);
    try std.testing.expectEqual(@as(u64, 2), plan.trim_frames);
    try std.testing.expectEqual(@as(u64, 960), plan.lead_silence_frames);
    try std.testing.expectEqual(@as(u32, 1024), plan.remaining_delay_samples);
    try std.testing.expectEqual(
        @as(u64, 2112) + plan.lead_silence_frames,
        plan.trim_frames * 1024 + plan.remaining_delay_samples,
    );

    const exact = computeNoDelayTrim(2048, 1024);
    try std.testing.expectEqual(@as(u64, 1), exact.trim_frames);
    try std.testing.expectEqual(@as(u64, 0), exact.lead_silence_frames);
    try std.testing.expectEqual(@as(u32, 1024), exact.remaining_delay_samples);

    const one_frame = computeNoDelayTrim(1024, 1024);
    try std.testing.expectEqual(@as(u64, 0), one_frame.trim_frames);
    try std.testing.expectEqual(@as(u64, 0), one_frame.lead_silence_frames);
    try std.testing.expectEqual(@as(u32, 1024), one_frame.remaining_delay_samples);

    const sub_frame = computeNoDelayTrim(500, 1024);
    try std.testing.expectEqual(@as(u64, 0), sub_frame.trim_frames);
    try std.testing.expectEqual(@as(u64, 0), sub_frame.lead_silence_frames);
    try std.testing.expectEqual(@as(u32, 500), sub_frame.remaining_delay_samples);
}

test "formatEncoderSettings formats canonical CLI flags for each rate mode" {
    var buf: [128]u8 = undefined;

    try std.testing.expectEqualStrings("--vbr 7.0", formatEncoderSettings(&buf, .{}, 48000, 48000));
    try std.testing.expectEqualStrings(
        "--vbr 7.25",
        formatEncoderSettings(&buf, .{ .vbr_quality = 7.25 }, 48000, 48000),
    );
    try std.testing.expectEqualStrings(
        "--cbr 192 --fast --rate 44100 --no-delay",
        formatEncoderSettings(&buf, .{
            .bitrate_mode = .cbr,
            .bitrate_bps = 192_000,
            .fast = true,
            .no_delay = true,
        }, 48000, 44100),
    );
}
