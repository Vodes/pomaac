//! C99 ABI implementation backing `include/pomaac.h`.
//! Every exported function is panic-free and translates Zig errors to `Status`.

const std = @import("std");
const libpomaac = @import("libpomaac");

const c_allocator = std.heap.c_allocator;

pub const Status = enum(c_int) {
    ok = 0,
    need_more_input = 1,
    end_of_stream = 2,
    err_invalid_arg = -1,
    err_unsupported_config = -2,
    err_buffer_too_small = -3,
    err_out_of_memory = -4,
    err_invalid_state = -5,
    err_internal = -6,
};

pub const CConfig = extern struct {
    struct_size: u32,
    sample_rate: u32,
    channels: u8,
    channel_layout: u8,
    profile: u8,
    bitrate_mode: u8,
    bitrate_bps: u32,
    vbr_quality: f32,
    fast: u8,
    output_format: u8,
    threads: u8,
    reserved: u8,
    cutoff_hz: u32,
};

pub const CStreamInfo = extern struct {
    encoder_delay_samples: u32,
    frame_size_samples: u32,
    max_packet_bytes: u32,
    sample_rate: u32,
    channels: u8,
    profile: u8,
    reserved: [2]u8,
};

pub const CFinishStats = extern struct {
    total_input_samples: u64,
    encoder_delay_samples: u32,
    padding_samples: u32,
    total_packets: u64,
};

pub const CEncoderHandle = opaque {};

fn fromHandle(handle: ?*CEncoderHandle) ?*libpomaac.Encoder {
    return @ptrCast(@alignCast(handle orelse return null));
}

fn fromConstHandle(handle: ?*const CEncoderHandle) ?*const libpomaac.Encoder {
    return @ptrCast(@alignCast(handle orelse return null));
}

pub export fn pomaac_version_string() [*:0]const u8 {
    return libpomaac.version_string.ptr;
}

pub export fn pomaac_status_string(status: c_int) [*:0]const u8 {
    const parsed = std.enums.fromInt(Status, status) orelse return "unknown status";
    return switch (parsed) {
        .ok => "ok",
        .need_more_input => "need more input",
        .end_of_stream => "end of stream",
        .err_invalid_arg => "invalid argument",
        .err_unsupported_config => "unsupported configuration",
        .err_buffer_too_small => "buffer too small",
        .err_out_of_memory => "out of memory",
        .err_invalid_state => "invalid state",
        .err_internal => "internal error",
    };
}

pub export fn pomaac_config_init_default(cfg: ?*CConfig) Status {
    const out = cfg orelse return .err_invalid_arg;
    const def: libpomaac.Config = .{};
    out.* = .{
        .struct_size = @sizeOf(CConfig),
        .sample_rate = def.sample_rate,
        .channels = def.channels,
        .channel_layout = @backingInt(def.channel_layout),
        .profile = @backingInt(def.profile),
        .bitrate_mode = @backingInt(def.bitrate_mode),
        .bitrate_bps = def.bitrate_bps,
        .vbr_quality = def.vbr_quality,
        .fast = @intFromBool(def.fast),
        .output_format = @backingInt(def.output_format),
        .threads = def.threads,
        .reserved = 0,
        .cutoff_hz = def.cutoff_hz,
    };
    return .ok;
}

fn parseEnum(comptime E: type, raw: u8) ?E {
    return std.enums.fromInt(E, raw);
}

pub export fn pomaac_encoder_create(cfg_in: ?*const CConfig, out: ?*?*CEncoderHandle) Status {
    const c_cfg = cfg_in orelse return .err_invalid_arg;
    const out_ptr = out orelse return .err_invalid_arg;
    out_ptr.* = null;

    if (c_cfg.struct_size != @sizeOf(CConfig) or c_cfg.reserved != 0) {
        return .err_invalid_arg;
    }

    const profile = parseEnum(libpomaac.Profile, c_cfg.profile) orelse return .err_unsupported_config;
    const mode = parseEnum(libpomaac.BitrateMode, c_cfg.bitrate_mode) orelse return .err_invalid_arg;
    if (c_cfg.fast > 1) return .err_invalid_arg;
    const layout = parseEnum(libpomaac.ChannelLayout, c_cfg.channel_layout) orelse return .err_invalid_arg;
    const format = parseEnum(libpomaac.OutputFormat, c_cfg.output_format) orelse return .err_invalid_arg;

    const zig_cfg: libpomaac.Config = .{
        .sample_rate = c_cfg.sample_rate,
        .channels = c_cfg.channels,
        .channel_layout = layout,
        .profile = profile,
        .bitrate_mode = mode,
        .bitrate_bps = c_cfg.bitrate_bps,
        .vbr_quality = c_cfg.vbr_quality,
        .cutoff_hz = c_cfg.cutoff_hz,
        .fast = c_cfg.fast != 0,
        .output_format = format,
        .threads = c_cfg.threads,
    };

    const enc = c_allocator.create(libpomaac.Encoder) catch return .err_out_of_memory;
    enc.* = libpomaac.Encoder.init(c_allocator, zig_cfg) catch |err| {
        c_allocator.destroy(enc);
        return switch (err) {
            error.OutOfMemory => .err_out_of_memory,
            error.UnsupportedProfile,
            error.UnsupportedSampleRate,
            error.UnsupportedChannelCount,
            error.UnsupportedChannelLayout,
            error.ChannelLayoutMismatch,
            error.InvalidBitrate,
            error.InvalidVbrQuality,
            error.InvalidCutoff,
            => .err_unsupported_config,
            error.InvalidSize => .err_internal,
        };
    };

    out_ptr.* = @ptrCast(enc);
    return .ok;
}

pub export fn pomaac_encoder_destroy(handle: ?*CEncoderHandle) void {
    const enc = fromHandle(handle) orelse return;
    enc.deinit();
    c_allocator.destroy(enc);
}

pub export fn pomaac_encoder_reset(handle: ?*CEncoderHandle) Status {
    const enc = fromHandle(handle) orelse return .err_invalid_arg;
    enc.reset();
    return .ok;
}

pub export fn pomaac_encoder_get_stream_info(handle: ?*const CEncoderHandle, out: ?*CStreamInfo) Status {
    const enc = fromConstHandle(handle) orelse return .err_invalid_arg;
    const dst = out orelse return .err_invalid_arg;
    const info = enc.streamInfo();
    dst.* = .{
        .encoder_delay_samples = info.encoder_delay_samples,
        .frame_size_samples = info.frame_size_samples,
        .max_packet_bytes = info.max_packet_bytes,
        .sample_rate = info.sample_rate,
        .channels = info.channels,
        .profile = @backingInt(info.profile),
        .reserved = .{ 0, 0 },
    };
    return .ok;
}

pub export fn pomaac_encoder_get_asc(handle: ?*const CEncoderHandle, buf: ?[*]u8, io_len: ?*usize) Status {
    const enc = fromConstHandle(handle) orelse return .err_invalid_arg;
    const len_ptr = io_len orelse return .err_invalid_arg;

    var tmp: [libpomaac.bitstream.asc.max_asc_bytes]u8 = undefined;
    const asc_bytes = enc.audioSpecificConfig(&tmp) catch return .err_internal;

    if (buf == null) {
        len_ptr.* = asc_bytes.len;
        return .ok;
    }
    if (len_ptr.* < asc_bytes.len) {
        len_ptr.* = asc_bytes.len;
        return .err_buffer_too_small;
    }
    @memcpy(buf.?[0..asc_bytes.len], asc_bytes);
    len_ptr.* = asc_bytes.len;
    return .ok;
}

pub export fn pomaac_encoder_push_f32_interleaved(
    handle: ?*CEncoderHandle,
    pcm: ?[*]const f32,
    frames: usize,
) Status {
    const enc = fromHandle(handle) orelse return .err_invalid_arg;
    if (enc.flushed) return .err_invalid_state;
    if (frames == 0) return .ok;
    const src = pcm orelse return .err_invalid_arg;
    const ch: usize = enc.cfg.channels;
    const total_samples = std.math.mul(usize, frames, ch) catch return .err_invalid_arg;
    if (frames > enc.availableInputFrames()) return .err_buffer_too_small;

    const accepted = enc.pushInterleavedF32(src[0..total_samples]) catch |err| return switch (err) {
        error.AlreadyFlushed => .err_invalid_state,
        else => .err_invalid_arg,
    };
    std.debug.assert(accepted == frames);
    return .ok;
}

pub export fn pomaac_encoder_push_f32_planar(
    handle: ?*CEncoderHandle,
    planes_in: ?[*]const ?[*]const f32,
    frames: usize,
) Status {
    const enc = fromHandle(handle) orelse return .err_invalid_arg;
    if (enc.flushed) return .err_invalid_state;
    if (frames == 0) return .ok;
    const raw_planes = planes_in orelse return .err_invalid_arg;
    const ch: usize = enc.cfg.channels;
    _ = std.math.mul(usize, frames, ch) catch return .err_invalid_arg;

    var plane_slices: [libpomaac.encoder.max_channels][]const f32 = undefined;
    for (0..ch) |c| {
        const plane = raw_planes[c] orelse return .err_invalid_arg;
        plane_slices[c] = plane[0..frames];
    }
    if (frames > enc.availableInputFrames()) return .err_buffer_too_small;

    const accepted = enc.pushPlanarF32(plane_slices[0..ch], frames) catch |err| return switch (err) {
        error.AlreadyFlushed => .err_invalid_state,
        else => .err_invalid_arg,
    };
    std.debug.assert(accepted == frames);
    return .ok;
}

pub export fn pomaac_encoder_flush(handle: ?*CEncoderHandle) Status {
    const enc = fromHandle(handle) orelse return .err_invalid_arg;
    enc.flush();
    return .ok;
}

pub export fn pomaac_encoder_pull_packet(
    handle: ?*CEncoderHandle,
    out_buf: ?[*]u8,
    out_cap: usize,
    out_len: ?*usize,
    out_pts_samples: ?*u64,
) Status {
    const enc = fromHandle(handle) orelse return .err_invalid_arg;
    const dst = out_buf orelse return .err_invalid_arg;
    const len_ptr = out_len orelse return .err_invalid_arg;

    const result = enc.pullPacket(dst[0..out_cap]) catch |err| return switch (err) {
        error.BufferTooSmall => .err_buffer_too_small,
        else => .err_internal,
    };

    switch (result) {
        .packet => |pkt| {
            len_ptr.* = pkt.bytes.len;
            if (out_pts_samples) |pts_ptr| pts_ptr.* = pkt.pts_samples;
            return .ok;
        },
        .need_more_input => {
            len_ptr.* = 0;
            return .need_more_input;
        },
        .end_of_stream => {
            len_ptr.* = 0;
            return .end_of_stream;
        },
    }
}

pub export fn pomaac_encoder_get_finish_stats(
    handle: ?*const CEncoderHandle,
    out: ?*CFinishStats,
) Status {
    const enc = fromConstHandle(handle) orelse return .err_invalid_arg;
    const dst = out orelse return .err_invalid_arg;
    const stats = enc.finishStats() catch return .err_invalid_state;
    dst.* = .{
        .total_input_samples = stats.total_input_samples,
        .encoder_delay_samples = stats.encoder_delay_samples,
        .padding_samples = stats.padding_samples,
        .total_packets = stats.total_packets,
    };
    return .ok;
}

test "pomaac_status_string handles valid and unrecognized status integers" {
    try std.testing.expectEqualStrings("ok", std.mem.span(pomaac_status_string(@backingInt(Status.ok))));
    try std.testing.expectEqualStrings(
        "buffer too small",
        std.mem.span(pomaac_status_string(@backingInt(Status.err_buffer_too_small))),
    );
    try std.testing.expectEqualStrings(
        "unsupported configuration",
        std.mem.span(pomaac_status_string(@backingInt(Status.err_unsupported_config))),
    );
    try std.testing.expectEqualStrings("unknown status", std.mem.span(pomaac_status_string(999)));
    try std.testing.expectEqualStrings("unknown status", std.mem.span(pomaac_status_string(-999)));
    try std.testing.expectEqualStrings("unknown status", std.mem.span(pomaac_status_string(std.math.maxInt(c_int))));
    try std.testing.expectEqualStrings("unknown status", std.mem.span(pomaac_status_string(std.math.minInt(c_int))));
}

test "pomaac_encoder_create rejects unsupported non-MPEG channel layouts" {
    var cfg: CConfig = undefined;
    try std.testing.expectEqual(Status.ok, pomaac_config_init_default(&cfg));

    const bad_cases = [_]struct { ch: u8, layout: libpomaac.ChannelLayout }{
        .{ .ch = 4, .layout = .quad },
        .{ .ch = 7, .layout = .ch_6_1 },
        .{ .ch = 8, .layout = .octagonal },
    };
    for (bad_cases) |tc| {
        cfg.channels = tc.ch;
        cfg.channel_layout = @backingInt(tc.layout);
        var handle: ?*CEncoderHandle = null;
        try std.testing.expectEqual(Status.err_unsupported_config, pomaac_encoder_create(&cfg, &handle));
        try std.testing.expect(handle == null);
    }
}

test "pomaac_encoder_push_* guards overflow, flushed state, and fails atomically on err_buffer_too_small" {
    var cfg: CConfig = undefined;
    try std.testing.expectEqual(Status.ok, pomaac_config_init_default(&cfg));
    cfg.sample_rate = 48000;
    cfg.channels = 2;
    cfg.output_format = @backingInt(libpomaac.OutputFormat.raw);

    var handle: ?*CEncoderHandle = null;
    try std.testing.expectEqual(Status.ok, pomaac_encoder_create(&cfg, &handle));
    defer pomaac_encoder_destroy(handle);

    const enc = fromHandle(handle).?;
    const initial_avail = enc.availableInputFrames();
    try std.testing.expect(initial_avail >= 1024);

    const pcm: [512 * 2]f32 = @splat(0.1);
    const plane_l: [512]f32 = @splat(0.1);
    const plane_r: [512]f32 = @splat(-0.1);
    const planes = [_]?[*]const f32{ &plane_l, &plane_r };

    // Overflow in `frames * channels` must return err_invalid_arg without mutating state.
    try std.testing.expectEqual(
        Status.err_invalid_arg,
        pomaac_encoder_push_f32_interleaved(handle, &pcm, std.math.maxInt(usize)),
    );
    try std.testing.expectEqual(
        Status.err_invalid_arg,
        pomaac_encoder_push_f32_planar(handle, &planes, std.math.maxInt(usize)),
    );
    try std.testing.expectEqual(initial_avail, enc.availableInputFrames());
    try std.testing.expectEqual(@as(u64, 0), enc.total_input_samples);

    // Oversized push (> availableInputFrames) must fail atomically with err_buffer_too_small.
    try std.testing.expectEqual(
        Status.err_buffer_too_small,
        pomaac_encoder_push_f32_interleaved(handle, &pcm, initial_avail + 1),
    );
    try std.testing.expectEqual(
        Status.err_buffer_too_small,
        pomaac_encoder_push_f32_planar(handle, &planes, initial_avail + 1),
    );
    try std.testing.expectEqual(initial_avail, enc.availableInputFrames());
    try std.testing.expectEqual(@as(u64, 0), enc.total_input_samples);

    // Valid push succeeds, and a subsequent oversized push still does not partially mutate the queue.
    try std.testing.expectEqual(Status.ok, pomaac_encoder_push_f32_interleaved(handle, &pcm, 512));
    const after_first_avail = enc.availableInputFrames();
    try std.testing.expectEqual(initial_avail - 512, after_first_avail);
    try std.testing.expectEqual(@as(u64, 512), enc.total_input_samples);

    try std.testing.expectEqual(
        Status.err_buffer_too_small,
        pomaac_encoder_push_f32_interleaved(handle, &pcm, after_first_avail + 1),
    );
    try std.testing.expectEqual(after_first_avail, enc.availableInputFrames());
    try std.testing.expectEqual(@as(u64, 512), enc.total_input_samples);

    try std.testing.expectEqual(Status.ok, pomaac_encoder_push_f32_planar(handle, &planes, 512));
    try std.testing.expectEqual(@as(u64, 1024), enc.total_input_samples);

    // Pushing after flush returns err_invalid_state (even for 0 frames).
    try std.testing.expectEqual(Status.ok, pomaac_encoder_flush(handle));
    try std.testing.expectEqual(Status.err_invalid_state, pomaac_encoder_push_f32_interleaved(handle, &pcm, 512));
    try std.testing.expectEqual(Status.err_invalid_state, pomaac_encoder_push_f32_interleaved(handle, null, 0));
    try std.testing.expectEqual(Status.err_invalid_state, pomaac_encoder_push_f32_planar(handle, &planes, 512));
    try std.testing.expectEqual(Status.err_invalid_state, pomaac_encoder_push_f32_planar(handle, null, 0));
}

test "pomaac_encoder_create validates fast boolean field (0/1 accepted, >=2 rejected)" {
    var cfg: CConfig = undefined;
    try std.testing.expectEqual(Status.ok, pomaac_config_init_default(&cfg));
    try std.testing.expectEqual(@as(u8, 0), cfg.fast);

    // fast = 1 must succeed and propagate to encoder config.
    cfg.fast = 1;
    var handle: ?*CEncoderHandle = null;
    try std.testing.expectEqual(Status.ok, pomaac_encoder_create(&cfg, &handle));
    defer pomaac_encoder_destroy(handle);
    try std.testing.expect(fromHandle(handle).?.cfg.fast);

    // Non-boolean values (>= 2) must fail with err_invalid_arg.
    for ([_]u8{ 2, 3, 255 }) |bad_fast| {
        cfg.fast = bad_fast;
        var bad_handle: ?*CEncoderHandle = null;
        try std.testing.expectEqual(Status.err_invalid_arg, pomaac_encoder_create(&cfg, &bad_handle));
        try std.testing.expect(bad_handle == null);
    }
}

test "pomaac_encoder_create validates float vbr_quality bounds (0.0..10.0)" {
    var cfg: CConfig = undefined;
    try std.testing.expectEqual(Status.ok, pomaac_config_init_default(&cfg));
    try std.testing.expectEqual(@as(f32, 7.0), cfg.vbr_quality);

    for ([_]f32{ 0.0, 5.5, 7.0, 10.0 }) |ok_q| {
        cfg.vbr_quality = ok_q;
        var handle: ?*CEncoderHandle = null;
        try std.testing.expectEqual(Status.ok, pomaac_encoder_create(&cfg, &handle));
        try std.testing.expectEqual(ok_q, fromHandle(handle).?.cfg.vbr_quality);
        pomaac_encoder_destroy(handle);
    }

    for ([_]f32{ -0.01, 10.01, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad_q| {
        cfg.vbr_quality = bad_q;
        var handle: ?*CEncoderHandle = null;
        try std.testing.expectEqual(Status.err_unsupported_config, pomaac_encoder_create(&cfg, &handle));
        try std.testing.expect(handle == null);
    }
}

test "pomaac_encoder_create handles threads field (0, 1, explicit, clamped) and rejects nonzero reserved" {
    var cfg: CConfig = undefined;
    try std.testing.expectEqual(Status.ok, pomaac_config_init_default(&cfg));
    try std.testing.expectEqual(@as(u8, 0), cfg.threads);
    try std.testing.expectEqual(@as(u8, 0), cfg.reserved);

    // Valid thread values including clamping on mono and large explicit counts.
    for ([_]struct { ch: u8, threads: u8 }{
        .{ .ch = 1, .threads = 4 },
        .{ .ch = 2, .threads = 0 },
        .{ .ch = 2, .threads = 1 },
        .{ .ch = 2, .threads = 2 },
        .{ .ch = 6, .threads = 255 },
    }) |tc| {
        cfg.channels = tc.ch;
        cfg.threads = tc.threads;
        cfg.reserved = 0;
        var handle: ?*CEncoderHandle = null;
        try std.testing.expectEqual(Status.ok, pomaac_encoder_create(&cfg, &handle));
        try std.testing.expectEqual(tc.threads, fromHandle(handle).?.cfg.threads);
        pomaac_encoder_destroy(handle);
    }

    // Non-zero reserved byte must be rejected.
    cfg.channels = 2;
    cfg.threads = 0;
    cfg.reserved = 1;
    var bad_handle: ?*CEncoderHandle = null;
    try std.testing.expectEqual(Status.err_invalid_arg, pomaac_encoder_create(&cfg, &bad_handle));
    try std.testing.expect(bad_handle == null);
}

test "pomaac_encoder_create validates and propagates cutoff_hz" {
    var cfg: CConfig = undefined;
    try std.testing.expectEqual(Status.ok, pomaac_config_init_default(&cfg));
    try std.testing.expectEqual(@as(u32, 0), cfg.cutoff_hz);

    cfg.cutoff_hz = 18_000;
    var handle: ?*CEncoderHandle = null;
    try std.testing.expectEqual(Status.ok, pomaac_encoder_create(&cfg, &handle));
    defer pomaac_encoder_destroy(handle);
    try std.testing.expectEqual(@as(u32, 18_000), fromHandle(handle).?.cfg.cutoff_hz);

    cfg.cutoff_hz = 500;
    var bad_handle: ?*CEncoderHandle = null;
    try std.testing.expectEqual(Status.err_unsupported_config, pomaac_encoder_create(&cfg, &bad_handle));
    try std.testing.expect(bad_handle == null);
}
