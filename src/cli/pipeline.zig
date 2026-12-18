//! Streaming decode -> optional r8brain resample -> libpomaac encode -> L-SMASH/ADTS mux pipeline.

const std = @import("std");
const builtin = @import("builtin");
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
    enc: *libpomaac.Encoder,
    sink: *Sink,
    pkt_buf: []u8,
    channels: usize,
    no_delay: bool,
    no_delay_plan: NoDelayPlan,
    no_delay_zero_buf: []const f32 = &.{},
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
                const zero_chunk_frames = self.no_delay_zero_buf.len / self.channels;
                std.debug.assert(zero_chunk_frames > 0);

                while (remaining > 0) {
                    const n = @min(remaining, zero_chunk_frames);
                    try self.pushRaw(self.no_delay_zero_buf[0 .. n * self.channels]);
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
        .cutoff_hz = job.settings.cutoff_hz,
        .fast = job.settings.fast,
        .threads = job.settings.threads,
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

        const pkt_buf = try allocator.alloc(u8, stream_info.max_packet_bytes);
        defer allocator.free(pkt_buf);

        const no_delay_plan = computeNoDelayTrim(stream_info.encoder_delay_samples, stream_info.frame_size_samples);
        // Pre-allocate the `--no-delay` leading-silence buffer before spawning the decode
        // producer thread so the consumer performs zero Zig-allocator calls concurrently.
        const no_delay_zero_buf: ?[]f32 = if (job.settings.no_delay and no_delay_plan.lead_silence_frames > 0) blk: {
            const zero_chunk_frames: usize = @min(@as(usize, @intCast(no_delay_plan.lead_silence_frames)), chunk_frames);
            const buf = try allocator.alloc(f32, zero_chunk_frames * channels);
            @memset(buf, 0.0);
            break :blk buf;
        } else null;
        defer if (no_delay_zero_buf) |buf| allocator.free(buf);

        var push_state: PushState = .{
            .enc = &enc,
            .sink = &sink,
            .pkt_buf = pkt_buf,
            .channels = channels,
            .no_delay = job.settings.no_delay,
            .no_delay_plan = no_delay_plan,
            .no_delay_zero_buf = no_delay_zero_buf orelse &.{},
        };

        const use_threaded_decode = !builtin.single_threaded and job.settings.threads != 1;
        if (use_threaded_decode) {
            try runDecodeEncodeThreaded(
                allocator,
                io_ctx,
                &source,
                &maybe_resampler,
                &push_state,
                progress,
                chunk_frames,
                channels,
                &src_frames_read,
            );
        } else {
            try runDecodeEncodeSync(
                allocator,
                &source,
                &maybe_resampler,
                &push_state,
                progress,
                chunk_frames,
                channels,
                &src_frames_read,
            );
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

fn runDecodeEncodeSync(
    allocator: std.mem.Allocator,
    source: *audio_io.AudioSource,
    maybe_resampler: *?resample.Resampler,
    push_state: *PushState,
    progress: ?*ui.ProgressTracker,
    chunk_frames: usize,
    channels: usize,
    src_frames_read: *u64,
) !void {
    const in_buf = try allocator.alloc(f32, chunk_frames * channels);
    defer allocator.free(in_buf);

    const rs_buf: ?[]f32 = if (maybe_resampler.*) |*rs| blk: {
        const rs_out_cap = @max(rs.maxOutFrames(chunk_frames), 1);
        break :blk try allocator.alloc(f32, rs_out_cap * channels);
    } else null;
    defer if (rs_buf) |buf| allocator.free(buf);

    while (true) {
        const read_frames = try source.readFramesF32(in_buf);
        if (read_frames == 0) break;
        src_frames_read.* += read_frames;

        const pcm_to_push: []const f32 = if (maybe_resampler.*) |*rs| blk: {
            const out_buf = rs_buf.?;
            const out_frames = try rs.processInterleavedF32(in_buf[0 .. read_frames * channels], out_buf);
            break :blk out_buf[0 .. out_frames * channels];
        } else in_buf[0 .. read_frames * channels];

        try push_state.push(pcm_to_push);
        if (progress) |p| {
            try p.update(src_frames_read.*, push_state.pkt_stats.audio_bytes);
        }
    }

    if (maybe_resampler.*) |*rs| {
        const out_buf = rs_buf.?;
        while (true) {
            const out_frames = try rs.drainInterleavedF32(out_buf);
            if (out_frames == 0) break;
            try push_state.push(out_buf[0 .. out_frames * channels]);
        }
    }
}

/// Bounded SPSC ring buffer decoupling file/pipe decoding + optional resampling
/// from AAC encoding and container muxing. Preserves exact FIFO chunk ordering.
const DecodeQueue = struct {
    const ring_slots: usize = 4;

    const Slot = struct {
        pcm: []f32,
        frames: usize = 0,
        src_frames_delta: u64 = 0,
    };

    io: Io,
    mutex: Io.Mutex = .init,
    not_empty: Io.Condition = .init,
    not_full: Io.Condition = .init,
    slots: [ring_slots]Slot,
    head: usize = 0,
    tail: usize = 0,
    count: usize = 0,
    eof: bool = false,
    abort: bool = false,
    producer_err: ?anyerror = null,

    fn acquireWriteSlot(self: *DecodeQueue) ?*Slot {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.count == ring_slots and !self.abort) {
            self.not_full.waitUncancelable(self.io, &self.mutex);
        }
        if (self.abort) return null;
        return &self.slots[self.tail];
    }

    fn publishWriteSlot(self: *DecodeQueue, frames: usize, src_frames_delta: u64) void {
        self.mutex.lockUncancelable(self.io);
        self.slots[self.tail].frames = frames;
        self.slots[self.tail].src_frames_delta = src_frames_delta;
        self.tail = (self.tail + 1) % ring_slots;
        self.count += 1;
        self.not_empty.signal(self.io);
        self.mutex.unlock(self.io);
    }

    fn finishProducer(self: *DecodeQueue, err: ?anyerror) void {
        self.mutex.lockUncancelable(self.io);
        if (err) |e| self.producer_err = e;
        self.eof = true;
        self.not_empty.broadcast(self.io);
        self.mutex.unlock(self.io);
    }

    fn peekReadSlot(self: *DecodeQueue) anyerror!?*const Slot {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.count == 0 and !self.eof) {
            self.not_empty.waitUncancelable(self.io, &self.mutex);
        }
        if (self.producer_err) |err| return err;
        if (self.count == 0) return null;
        return &self.slots[self.head];
    }

    fn releaseReadSlot(self: *DecodeQueue) void {
        self.mutex.lockUncancelable(self.io);
        self.head = (self.head + 1) % ring_slots;
        self.count -= 1;
        self.not_full.signal(self.io);
        self.mutex.unlock(self.io);
    }

    fn requestAbort(self: *DecodeQueue) void {
        self.mutex.lockUncancelable(self.io);
        self.abort = true;
        self.not_full.broadcast(self.io);
        self.mutex.unlock(self.io);
    }

    fn isAborted(self: *DecodeQueue) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.abort;
    }
};

const DecodeProducer = struct {
    source: *audio_io.AudioSource,
    maybe_resampler: *?resample.Resampler,
    in_buf: ?[]f32,
    channels: usize,
    queue: *DecodeQueue,

    fn run(self: *DecodeProducer) void {
        if (self.maybe_resampler.*) |*rs| {
            const in_pcm = self.in_buf.?;
            while (true) {
                if (self.queue.isAborted()) return;
                const read_frames = self.source.readFramesF32(in_pcm) catch |err| {
                    self.queue.finishProducer(err);
                    return;
                };
                if (read_frames == 0) break;
                const slot = self.queue.acquireWriteSlot() orelse return;
                const out_frames = rs.processInterleavedF32(in_pcm[0 .. read_frames * self.channels], slot.pcm) catch |err| {
                    self.queue.finishProducer(err);
                    return;
                };
                self.queue.publishWriteSlot(out_frames, read_frames);
            }
            while (true) {
                const slot = self.queue.acquireWriteSlot() orelse return;
                const out_frames = rs.drainInterleavedF32(slot.pcm) catch |err| {
                    self.queue.finishProducer(err);
                    return;
                };
                if (out_frames == 0) break;
                self.queue.publishWriteSlot(out_frames, 0);
            }
            self.queue.finishProducer(null);
        } else {
            while (true) {
                const slot = self.queue.acquireWriteSlot() orelse return;
                const read_frames = self.source.readFramesF32(slot.pcm) catch |err| {
                    self.queue.finishProducer(err);
                    return;
                };
                if (read_frames == 0) {
                    self.queue.finishProducer(null);
                    return;
                }
                self.queue.publishWriteSlot(read_frames, read_frames);
            }
        }
    }
};

fn runDecodeEncodeThreaded(
    allocator: std.mem.Allocator,
    io_ctx: Io,
    source: *audio_io.AudioSource,
    maybe_resampler: *?resample.Resampler,
    push_state: *PushState,
    progress: ?*ui.ProgressTracker,
    chunk_frames: usize,
    channels: usize,
    src_frames_read: *u64,
) !void {
    if (builtin.single_threaded) {
        return runDecodeEncodeSync(
            allocator,
            source,
            maybe_resampler,
            push_state,
            progress,
            chunk_frames,
            channels,
            src_frames_read,
        );
    }

    const spawned = blk: {
        const slot_frames: usize = if (maybe_resampler.*) |*rs|
            @max(rs.maxOutFrames(chunk_frames), 1)
        else
            chunk_frames;
        const slot_samples = slot_frames * channels;

        const ring_storage = try allocator.alloc(f32, DecodeQueue.ring_slots * slot_samples);
        defer allocator.free(ring_storage);

        const in_buf: ?[]f32 = if (maybe_resampler.* != null)
            try allocator.alloc(f32, chunk_frames * channels)
        else
            null;
        defer if (in_buf) |buf| allocator.free(buf);

        var slots: [DecodeQueue.ring_slots]DecodeQueue.Slot = undefined;
        for (0..DecodeQueue.ring_slots) |i| {
            slots[i] = .{ .pcm = ring_storage[i * slot_samples .. (i + 1) * slot_samples] };
        }

        var queue: DecodeQueue = .{
            .io = io_ctx,
            .slots = slots,
        };

        var producer: DecodeProducer = .{
            .source = source,
            .maybe_resampler = maybe_resampler,
            .in_buf = in_buf,
            .channels = channels,
            .queue = &queue,
        };

        const thread = std.Thread.spawn(.{}, DecodeProducer.run, .{&producer}) catch break :blk false;
        // Always signal abort and join before tearing down ring buffers / source / resampler.
        // Note: if reading from a live stdin pipe, join waits for any in-flight blocking read.
        defer {
            queue.requestAbort();
            thread.join();
        }

        while (try queue.peekReadSlot()) |slot| {
            const frames = slot.frames;
            const src_delta = slot.src_frames_delta;
            const pcm = slot.pcm[0 .. frames * channels];
            src_frames_read.* += src_delta;
            try push_state.push(pcm);
            if (src_delta > 0) {
                if (progress) |p| {
                    try p.update(src_frames_read.*, push_state.pkt_stats.audio_bytes);
                }
            }
            queue.releaseReadSlot();
        }
        break :blk true;
    };

    if (!spawned) {
        // Ring buffers above are already freed before falling back to synchronous buffers.
        return runDecodeEncodeSync(
            allocator,
            source,
            maybe_resampler,
            push_state,
            progress,
            chunk_frames,
            channels,
            src_frames_read,
        );
    }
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
    if (settings.cutoff_hz != 0) fbs.print(" --cutoff {d}", .{settings.cutoff_hz}) catch {};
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

fn writeTestWav(
    allocator: std.mem.Allocator,
    io_ctx: Io,
    dir: Io.Dir,
    name: []const u8,
    sample_rate: u32,
    channels: u16,
    frames: usize,
) !void {
    const bytes_per_sample: usize = 2;
    const data_bytes: u32 = @intCast(frames * channels * bytes_per_sample);
    const buf = try allocator.alloc(u8, 44 + data_bytes);
    defer allocator.free(buf);

    @memcpy(buf[0..4], "RIFF");
    std.mem.writeInt(u32, buf[4..8], 36 + data_bytes, .little);
    @memcpy(buf[8..12], "WAVE");
    @memcpy(buf[12..16], "fmt ");
    std.mem.writeInt(u32, buf[16..20], 16, .little);
    std.mem.writeInt(u16, buf[20..22], 1, .little); // PCM
    std.mem.writeInt(u16, buf[22..24], channels, .little);
    std.mem.writeInt(u32, buf[24..28], sample_rate, .little);
    std.mem.writeInt(u32, buf[28..32], sample_rate * @as(u32, channels) * @as(u32, bytes_per_sample), .little);
    std.mem.writeInt(u16, buf[32..34], channels * @as(u16, bytes_per_sample), .little);
    std.mem.writeInt(u16, buf[34..36], 16, .little);
    @memcpy(buf[36..40], "data");
    std.mem.writeInt(u32, buf[40..44], data_bytes, .little);

    var rng = std.Random.DefaultPrng.init(0x504f4d414143);
    const rand = rng.random();
    const sr_f: f64 = @floatFromInt(sample_rate);
    var off: usize = 44;
    for (0..frames) |n| {
        const t = @as(f64, @floatFromInt(n)) / sr_f;
        const burst: f64 = if ((n % 4096) < 256) 0.45 else 0.08;
        for (0..channels) |c| {
            const freq = 220.0 + @as(f64, @floatFromInt(c)) * 137.5;
            const tone = 0.25 * @sin(2.0 * std.math.pi * freq * t);
            const noise = burst * (rand.float(f64) * 2.0 - 1.0);
            const s = std.math.clamp(tone + noise, -0.98, 0.98);
            const q: i16 = @intFromFloat(@round(s * 32767.0));
            std.mem.writeInt(i16, buf[off..][0..2], q, .little);
            off += 2;
        }
    }

    const f = try dir.createFile(io_ctx, name, .{ .truncate = true });
    defer f.close(io_ctx);
    try f.writeStreamingAll(io_ctx, buf);
}

test "threaded decode/resample CLI pipeline matches --threads 1 bit-for-bit" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const tmp_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(tmp_path);

    // 1) 5.1 surround at 48 kHz (direct decode + multichannel encoder threading)
    try writeTestWav(alloc, io, tmp.dir, "in_51.wav", 48000, 6, 16384);
    const in51 = try std.fmt.allocPrint(alloc, "{s}/in_51.wav", .{tmp_path});
    defer alloc.free(in51);
    const out51_st = try std.fmt.allocPrint(alloc, "{s}/out_51_st.aac", .{tmp_path});
    defer alloc.free(out51_st);
    const out51_mt = try std.fmt.allocPrint(alloc, "{s}/out_51_mt.aac", .{tmp_path});
    defer alloc.free(out51_mt);

    const sum51_st = try runEncode(alloc, io, .{
        .input_path = in51,
        .output_path = out51_st,
        .container = .adts,
        .settings = .{ .threads = 1, .vbr_quality = 7.0 },
    }, null);
    const sum51_mt = try runEncode(alloc, io, .{
        .input_path = in51,
        .output_path = out51_mt,
        .container = .adts,
        .settings = .{ .threads = 0, .vbr_quality = 7.0 },
    }, null);
    try std.testing.expectEqual(sum51_st.input_frames, sum51_mt.input_frames);
    try std.testing.expectEqual(sum51_st.src_input_frames, sum51_mt.src_input_frames);
    try std.testing.expectEqual(sum51_st.packets, sum51_mt.packets);
    try std.testing.expectEqual(sum51_st.audio_bytes, sum51_mt.audio_bytes);

    const bytes51_st = try tmp.dir.readFileAlloc(io, "out_51_st.aac", alloc, .limited(4 * 1024 * 1024));
    defer alloc.free(bytes51_st);
    const bytes51_mt = try tmp.dir.readFileAlloc(io, "out_51_mt.aac", alloc, .limited(4 * 1024 * 1024));
    defer alloc.free(bytes51_mt);
    try std.testing.expectEqualSlices(u8, bytes51_st, bytes51_mt);

    // 2) Stereo 96 kHz -> 48 kHz (exercises threaded decode + r8brain resampling + drain)
    try writeTestWav(alloc, io, tmp.dir, "in_96k.wav", 96000, 2, 24000);
    const in96 = try std.fmt.allocPrint(alloc, "{s}/in_96k.wav", .{tmp_path});
    defer alloc.free(in96);
    const out96_st = try std.fmt.allocPrint(alloc, "{s}/out_96_st.aac", .{tmp_path});
    defer alloc.free(out96_st);
    const out96_mt = try std.fmt.allocPrint(alloc, "{s}/out_96_mt.aac", .{tmp_path});
    defer alloc.free(out96_mt);

    const sum96_st = try runEncode(alloc, io, .{
        .input_path = in96,
        .output_path = out96_st,
        .container = .adts,
        .settings = .{ .threads = 1, .vbr_quality = 7.0 },
    }, null);
    const sum96_mt = try runEncode(alloc, io, .{
        .input_path = in96,
        .output_path = out96_mt,
        .container = .adts,
        .settings = .{ .threads = 0, .vbr_quality = 7.0 },
    }, null);
    try std.testing.expectEqual(sum96_st.input_frames, sum96_mt.input_frames);
    try std.testing.expectEqual(sum96_st.src_input_frames, sum96_mt.src_input_frames);
    try std.testing.expectEqual(sum96_st.packets, sum96_mt.packets);

    const bytes96_st = try tmp.dir.readFileAlloc(io, "out_96_st.aac", alloc, .limited(4 * 1024 * 1024));
    defer alloc.free(bytes96_st);
    const bytes96_mt = try tmp.dir.readFileAlloc(io, "out_96_mt.aac", alloc, .limited(4 * 1024 * 1024));
    defer alloc.free(bytes96_mt);
    try std.testing.expectEqualSlices(u8, bytes96_st, bytes96_mt);

    // 3) Stereo 96 kHz -> 48 kHz with `--no-delay` (exercises pre-allocated silence priming + resampler)
    const out96_nd_st = try std.fmt.allocPrint(alloc, "{s}/out_96_nd_st.aac", .{tmp_path});
    defer alloc.free(out96_nd_st);
    const out96_nd_mt = try std.fmt.allocPrint(alloc, "{s}/out_96_nd_mt.aac", .{tmp_path});
    defer alloc.free(out96_nd_mt);

    const sum_nd_st = try runEncode(alloc, io, .{
        .input_path = in96,
        .output_path = out96_nd_st,
        .container = .adts,
        .settings = .{ .threads = 1, .vbr_quality = 7.0, .no_delay = true },
    }, null);
    const sum_nd_mt = try runEncode(alloc, io, .{
        .input_path = in96,
        .output_path = out96_nd_mt,
        .container = .adts,
        .settings = .{ .threads = 0, .vbr_quality = 7.0, .no_delay = true },
    }, null);
    try std.testing.expectEqual(sum_nd_st.encoder_delay_samples, sum_nd_mt.encoder_delay_samples);
    try std.testing.expectEqual(sum_nd_st.packets, sum_nd_mt.packets);
    const bytes_nd_st = try tmp.dir.readFileAlloc(io, "out_96_nd_st.aac", alloc, .limited(4 * 1024 * 1024));
    defer alloc.free(bytes_nd_st);
    const bytes_nd_mt = try tmp.dir.readFileAlloc(io, "out_96_nd_mt.aac", alloc, .limited(4 * 1024 * 1024));
    defer alloc.free(bytes_nd_mt);
    try std.testing.expectEqualSlices(u8, bytes_nd_st, bytes_nd_mt);
}
