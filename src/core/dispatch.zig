//! Runtime `x86_64_v3` (AVX2 + FMA + BMI2 + SSE4.2) ISA dispatch for `libpomaac.Encoder`.
//!
//! This single file serves both sides of the multi-versioned boundary:
//! - When compiled as the standalone `pomaac_v3` object (`build_options.v3_export`),
//!   it exports one symbol (`pomaac_v3_ops`) returning a C-ABI vtable backed by the
//!   `x86_64_v3`-compiled `encoder.Encoder`.
//! - When compiled into the host `libpomaac` module (`build_options.v3_dispatch`),
//!   `DispatchedEncoder.init` queries `CPUID` + `XGETBV` and routes to `pomaac_v3_ops`
//!   when the host CPU supports all `x86_64_v3` features, falling back to baseline SSE2.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const config = @import("config.zig");
const encoder = @import("encoder.zig");
const asc = @import("bitstream/asc.zig");
const bit_writer = @import("bitstream/writer.zig");
const simd_dispatch = @import("simd/dispatch.zig");

const Handle = opaque {};

// -----------------------------------------------------------------------------
// Compact C-ABI boundary types (shared verbatim by host & `pomaac_v3` object)
// -----------------------------------------------------------------------------

const AllocBridge = extern struct {
    ptr: *anyopaque,
    vtable: *const anyopaque,
    ops: *const HostOps,

    const HostOps = extern struct {
        alloc: *const fn (*anyopaque, *const anyopaque, usize, u8, usize) callconv(.c) ?[*]u8,
        resize: *const fn (*anyopaque, *const anyopaque, [*]u8, usize, u8, usize, usize) callconv(.c) bool,
        remap: *const fn (*anyopaque, *const anyopaque, [*]u8, usize, u8, usize, usize) callconv(.c) ?[*]u8,
        free: *const fn (*anyopaque, *const anyopaque, [*]u8, usize, u8, usize) callconv(.c) void,
    };

    const host_ops: HostOps = .{
        .alloc = struct {
            fn f(p: *anyopaque, vt: *const anyopaque, len: usize, a: u8, ra: usize) callconv(.c) ?[*]u8 {
                return @as(*const std.mem.Allocator.VTable, @ptrCast(@alignCast(vt))).alloc(p, len, @fromBackingInt(@intCast(a)), ra);
            }
        }.f,
        .resize = struct {
            fn f(p: *anyopaque, vt: *const anyopaque, buf: [*]u8, n: usize, a: u8, nl: usize, ra: usize) callconv(.c) bool {
                return @as(*const std.mem.Allocator.VTable, @ptrCast(@alignCast(vt))).resize(p, buf[0..n], @fromBackingInt(@intCast(a)), nl, ra);
            }
        }.f,
        .remap = struct {
            fn f(p: *anyopaque, vt: *const anyopaque, buf: [*]u8, n: usize, a: u8, nl: usize, ra: usize) callconv(.c) ?[*]u8 {
                return @as(*const std.mem.Allocator.VTable, @ptrCast(@alignCast(vt))).remap(p, buf[0..n], @fromBackingInt(@intCast(a)), nl, ra);
            }
        }.f,
        .free = struct {
            fn f(p: *anyopaque, vt: *const anyopaque, buf: [*]u8, n: usize, a: u8, ra: usize) callconv(.c) void {
                @as(*const std.mem.Allocator.VTable, @ptrCast(@alignCast(vt))).free(p, buf[0..n], @fromBackingInt(@intCast(a)), ra);
            }
        }.f,
    };

    const bridge_vtable: std.mem.Allocator.VTable = .{
        .alloc = struct {
            fn f(ctx: *anyopaque, len: usize, a: std.mem.Alignment, ra: usize) ?[*]u8 {
                const self: *AllocBridge = @ptrCast(@alignCast(ctx));
                return self.ops.alloc(self.ptr, self.vtable, len, @backingInt(a), ra);
            }
        }.f,
        .resize = struct {
            fn f(ctx: *anyopaque, mem: []u8, a: std.mem.Alignment, nl: usize, ra: usize) bool {
                const self: *AllocBridge = @ptrCast(@alignCast(ctx));
                return self.ops.resize(self.ptr, self.vtable, mem.ptr, mem.len, @backingInt(a), nl, ra);
            }
        }.f,
        .remap = struct {
            fn f(ctx: *anyopaque, mem: []u8, a: std.mem.Alignment, nl: usize, ra: usize) ?[*]u8 {
                const self: *AllocBridge = @ptrCast(@alignCast(ctx));
                return self.ops.remap(self.ptr, self.vtable, mem.ptr, mem.len, @backingInt(a), nl, ra);
            }
        }.f,
        .free = struct {
            fn f(ctx: *anyopaque, mem: []u8, a: std.mem.Alignment, ra: usize) void {
                const self: *AllocBridge = @ptrCast(@alignCast(ctx));
                self.ops.free(self.ptr, self.vtable, mem.ptr, mem.len, @backingInt(a), ra);
            }
        }.f,
    };

    fn from(alloc: std.mem.Allocator) AllocBridge {
        return .{ .ptr = alloc.ptr, .vtable = alloc.vtable, .ops = &host_ops };
    }

    fn allocator(self: *AllocBridge) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &bridge_vtable };
    }
};

const CConfig = extern struct {
    sample_rate: u32,
    channels: u8,
    channel_layout: u8,
    profile: u8,
    bitrate_mode: u8,
    bitrate_bps: u32,
    vbr_quality: f32,
    cutoff_hz: u32,
    fast: u8,
    output_format: u8,
    threads: u8,
    _pad: u8 = 0,

    comptime {
        std.debug.assert(@typeInfo(config.Config).@"struct".field_names.len == 11);
    }

    fn from(cfg: config.Config) CConfig {
        return .{
            .sample_rate = cfg.sample_rate,
            .channels = cfg.channels,
            .channel_layout = @backingInt(cfg.channel_layout),
            .profile = @backingInt(cfg.profile),
            .bitrate_mode = @backingInt(cfg.bitrate_mode),
            .bitrate_bps = cfg.bitrate_bps,
            .vbr_quality = cfg.vbr_quality,
            .cutoff_hz = cfg.cutoff_hz,
            .fast = @intFromBool(cfg.fast),
            .output_format = @backingInt(cfg.output_format),
            .threads = cfg.threads,
        };
    }

    fn toConfig(self: CConfig) config.Config {
        return .{
            .sample_rate = self.sample_rate,
            .channels = self.channels,
            .channel_layout = @fromBackingInt(self.channel_layout),
            .profile = @fromBackingInt(self.profile),
            .bitrate_mode = @fromBackingInt(self.bitrate_mode),
            .bitrate_bps = self.bitrate_bps,
            .vbr_quality = self.vbr_quality,
            .cutoff_hz = self.cutoff_hz,
            .fast = self.fast != 0,
            .output_format = @fromBackingInt(self.output_format),
            .threads = self.threads,
        };
    }
};

/// Explicit fixed wire error codes across the host / `pomaac_v3` boundary.
fn encodeInitErr(err: encoder.InitError) i32 {
    return switch (err) {
        error.UnsupportedProfile => -1,
        error.UnsupportedSampleRate => -2,
        error.UnsupportedChannelCount => -3,
        error.UnsupportedChannelLayout => -4,
        error.ChannelLayoutMismatch => -5,
        error.InvalidBitrate => -6,
        error.InvalidVbrQuality => -7,
        error.OutOfMemory => -8,
        error.InvalidSize => -9,
        error.InvalidCutoff => -10,
    };
}

fn decodeInitErr(code: i32) encoder.InitError {
    return switch (code) {
        -1 => error.UnsupportedProfile,
        -2 => error.UnsupportedSampleRate,
        -3 => error.UnsupportedChannelCount,
        -4 => error.UnsupportedChannelLayout,
        -5 => error.ChannelLayoutMismatch,
        -6 => error.InvalidBitrate,
        -7 => error.InvalidVbrQuality,
        -8 => error.OutOfMemory,
        -9 => error.InvalidSize,
        -10 => error.InvalidCutoff,
        else => error.OutOfMemory,
    };
}

fn encodeEncodeErr(err: encoder.EncodeError) i32 {
    return switch (err) {
        error.AlreadyFlushed => -1,
        error.BufferTooSmall => -2,
        error.FrameTooLarge => -3,
        error.NotFlushed => -4,
        error.InvalidChannelSlice => -5,
    };
}

fn decodeEncodeErr(code: i32) encoder.EncodeError {
    return switch (code) {
        -1 => error.AlreadyFlushed,
        -2 => error.BufferTooSmall,
        -3 => error.FrameTooLarge,
        -4 => error.NotFlushed,
        -5 => error.InvalidChannelSlice,
        else => error.FrameTooLarge,
    };
}

const pull_ok: i32 = 0;
const pull_need_more: i32 = 1;
const pull_eos: i32 = 2;

const V3Ops = extern struct {
    init: *const fn (*const AllocBridge, *const CConfig, *?*Handle) callconv(.c) i32,
    deinit: *const fn (*Handle) callconv(.c) void,
    reset: *const fn (*Handle) callconv(.c) void,
    avail: *const fn (*const Handle) callconv(.c) usize,
    push_interleaved: *const fn (*Handle, [*]const f32, usize, *usize) callconv(.c) i32,
    push_planar: *const fn (*Handle, [*]const [*]const f32, usize, usize, *usize) callconv(.c) i32,
    flush: *const fn (*Handle) callconv(.c) void,
    pull_packet: *const fn (*Handle, [*]u8, usize, *usize, *u64) callconv(.c) i32,
};

// -----------------------------------------------------------------------------
// `pomaac_v3` export side (compiled ONLY when `build_options.v3_export == true`)
// -----------------------------------------------------------------------------

const V3Backend = struct {
    const Instance = struct {
        alloc_bridge: AllocBridge,
        enc: encoder.Encoder,
    };

    fn from(h: *Handle) *Instance {
        return @ptrCast(@alignCast(h));
    }

    fn fromConst(h: *const Handle) *const Instance {
        return @ptrCast(@alignCast(h));
    }

    fn init(bridge_in: *const AllocBridge, c_cfg: *const CConfig, out: *?*Handle) callconv(.c) i32 {
        out.* = null;
        var tmp = bridge_in.*;
        const inst = tmp.allocator().create(Instance) catch return encodeInitErr(error.OutOfMemory);
        inst.alloc_bridge = bridge_in.*;
        inst.enc = encoder.Encoder.init(inst.alloc_bridge.allocator(), c_cfg.toConfig()) catch |err| {
            var cleanup = inst.alloc_bridge;
            cleanup.allocator().destroy(inst);
            return encodeInitErr(err);
        };
        out.* = @ptrCast(inst);
        return 0;
    }

    fn deinit(h: *Handle) callconv(.c) void {
        const inst = from(h);
        inst.enc.deinit();
        var cleanup = inst.alloc_bridge;
        cleanup.allocator().destroy(inst);
    }

    fn reset(h: *Handle) callconv(.c) void {
        from(h).enc.reset();
    }

    fn avail(h: *const Handle) callconv(.c) usize {
        return fromConst(h).enc.availableInputFrames();
    }

    fn pushInterleaved(h: *Handle, ptr: [*]const f32, len: usize, out_n: *usize) callconv(.c) i32 {
        out_n.* = from(h).enc.pushInterleavedF32(ptr[0..len]) catch |err| return encodeEncodeErr(err);
        return 0;
    }

    fn pushPlanar(h: *Handle, ptrs: [*]const [*]const f32, n_ch: usize, frames: usize, out_n: *usize) callconv(.c) i32 {
        if (n_ch > encoder.max_channels) return encodeEncodeErr(error.InvalidChannelSlice);
        var slices: [encoder.max_channels][]const f32 = undefined;
        for (0..n_ch) |c| slices[c] = ptrs[c][0..frames];
        out_n.* = from(h).enc.pushPlanarF32(slices[0..n_ch], frames) catch |err| return encodeEncodeErr(err);
        return 0;
    }

    fn flush(h: *Handle) callconv(.c) void {
        from(h).enc.flush();
    }

    fn pullPacket(h: *Handle, buf: [*]u8, cap: usize, out_len: *usize, out_pts: *u64) callconv(.c) i32 {
        const res = from(h).enc.pullPacket(buf[0..cap]) catch |err| return encodeEncodeErr(err);
        return switch (res) {
            .need_more_input => pull_need_more,
            .end_of_stream => pull_eos,
            .packet => |pkt| blk: {
                out_len.* = pkt.bytes.len;
                out_pts.* = pkt.pts_samples;
                break :blk pull_ok;
            },
        };
    }

    const table: V3Ops = .{
        .init = init,
        .deinit = deinit,
        .reset = reset,
        .avail = avail,
        .push_interleaved = pushInterleaved,
        .push_planar = pushPlanar,
        .flush = flush,
        .pull_packet = pullPacket,
    };

    fn getOps() callconv(.c) *const V3Ops {
        return &table;
    }
};

comptime {
    if (build_options.v3_export) {
        @export(&V3Backend.getOps, .{
            .name = "pomaac_v3_ops",
            .visibility = if (builtin.os.tag == .windows) .default else .hidden,
        });
    }
}

// -----------------------------------------------------------------------------
// Host side (runtime dispatch when `build_options.v3_dispatch == true`)
// -----------------------------------------------------------------------------

const v3_import = if (build_options.v3_dispatch) struct {
    extern "c" fn pomaac_v3_ops() callconv(.c) *const V3Ops;
} else struct {};

pub const DispatchedEncoder = struct {
    cfg: config.ResolvedConfig,
    flushed: bool = false,
    total_input_samples: u64 = 0,
    target_total_packets: ?u64 = null,
    backend: union(enum) {
        native: encoder.Encoder,
        v3: struct { handle: *Handle, ops: *const V3Ops },
    },

    pub fn init(allocator: std.mem.Allocator, cfg_in: config.Config) encoder.InitError!DispatchedEncoder {
        const resolved = try cfg_in.validate();
        if (comptime build_options.v3_dispatch) {
            if (simd_dispatch.detectCpuFeatures().x86_64_v3) {
                const ops = v3_import.pomaac_v3_ops();
                const bridge = AllocBridge.from(allocator);
                const c_cfg = CConfig.from(cfg_in);
                var handle: ?*Handle = null;
                const rc = ops.init(&bridge, &c_cfg, &handle);
                if (rc != 0) return decodeInitErr(rc);
                return .{ .cfg = resolved, .backend = .{ .v3 = .{ .handle = handle.?, .ops = ops } } };
            }
        }
        return .{ .cfg = resolved, .backend = .{ .native = try encoder.Encoder.init(allocator, cfg_in) } };
    }

    pub fn isV3Active(self: *const DispatchedEncoder) bool {
        return self.backend == .v3;
    }

    pub fn deinit(self: *DispatchedEncoder) void {
        switch (self.backend) {
            .native => |*enc| enc.deinit(),
            .v3 => |v| v.ops.deinit(v.handle),
        }
        self.* = undefined;
    }

    pub fn reset(self: *DispatchedEncoder) void {
        self.flushed = false;
        self.total_input_samples = 0;
        self.target_total_packets = null;
        switch (self.backend) {
            .native => |*enc| enc.reset(),
            .v3 => |v| v.ops.reset(v.handle),
        }
    }

    pub fn streamInfo(self: *const DispatchedEncoder) config.StreamInfo {
        return .{
            .encoder_delay_samples = self.cfg.encoderDelaySamples(),
            .frame_size_samples = self.cfg.frameSizeSamples(),
            .max_packet_bytes = self.cfg.maxPacketBytes(),
            .sample_rate = self.cfg.sample_rate,
            .channels = self.cfg.channels,
            .profile = self.cfg.profile,
        };
    }

    pub fn audioSpecificConfig(self: *const DispatchedEncoder, out_buf: []u8) bit_writer.Error![]const u8 {
        return asc.writeAudioSpecificConfig(self.cfg, out_buf);
    }

    pub fn availableInputFrames(self: *const DispatchedEncoder) usize {
        return switch (self.backend) {
            .native => |*enc| enc.availableInputFrames(),
            .v3 => |v| v.ops.avail(v.handle),
        };
    }

    pub fn pushInterleavedF32(self: *DispatchedEncoder, pcm: []const f32) encoder.EncodeError!usize {
        const pushed: usize = switch (self.backend) {
            .native => |*enc| try enc.pushInterleavedF32(pcm),
            .v3 => |v| blk: {
                var n: usize = 0;
                const rc = v.ops.push_interleaved(v.handle, pcm.ptr, pcm.len, &n);
                if (rc != 0) return decodeEncodeErr(rc);
                break :blk n;
            },
        };
        self.total_input_samples += pushed;
        return pushed;
    }

    pub fn pushPlanarF32(self: *DispatchedEncoder, planes: []const []const f32, frames: usize) encoder.EncodeError!usize {
        const pushed: usize = switch (self.backend) {
            .native => |*enc| try enc.pushPlanarF32(planes, frames),
            .v3 => |v| blk: {
                // Match `encoder.Encoder.pushPlanarF32` validation precedence:
                // flushed state is checked before channel/slice checks.
                if (self.flushed) return error.AlreadyFlushed;
                if (planes.len != self.cfg.channels) return error.InvalidChannelSlice;
                var ptrs: [encoder.max_channels][*]const f32 = undefined;
                for (planes, 0..) |plane, c| {
                    if (plane.len < frames) return error.InvalidChannelSlice;
                    ptrs[c] = plane.ptr;
                }
                var n: usize = 0;
                const rc = v.ops.push_planar(v.handle, &ptrs, planes.len, frames, &n);
                if (rc != 0) return decodeEncodeErr(rc);
                break :blk n;
            },
        };
        self.total_input_samples += pushed;
        return pushed;
    }

    pub fn flush(self: *DispatchedEncoder) void {
        if (!self.flushed) {
            self.flushed = true;
            const frame_sz: u64 = self.cfg.frameSizeSamples();
            const total_with_delay: u64 = @as(u64, self.cfg.encoderDelaySamples()) + self.total_input_samples;
            self.target_total_packets = if (self.total_input_samples == 0)
                0
            else
                (total_with_delay + frame_sz - 1) / frame_sz;
        }
        switch (self.backend) {
            .native => |*enc| enc.flush(),
            .v3 => |v| v.ops.flush(v.handle),
        }
    }

    pub fn pullPacket(self: *DispatchedEncoder, out_buf: []u8) encoder.EncodeError!encoder.PullResult {
        return switch (self.backend) {
            .native => |*enc| enc.pullPacket(out_buf),
            .v3 => |v| blk: {
                var len: usize = 0;
                var pts: u64 = 0;
                const rc = v.ops.pull_packet(v.handle, out_buf.ptr, out_buf.len, &len, &pts);
                break :blk switch (rc) {
                    pull_ok => .{ .packet = .{ .bytes = out_buf[0..len], .pts_samples = pts } },
                    pull_need_more => .need_more_input,
                    pull_eos => .end_of_stream,
                    else => return decodeEncodeErr(rc),
                };
            },
        };
    }

    pub fn finishStats(self: *const DispatchedEncoder) encoder.EncodeError!config.FinishStats {
        if (!self.flushed) return error.NotFlushed;
        const delay: u32 = self.cfg.encoderDelaySamples();
        const total_pkts = self.target_total_packets orelse 0;
        const total_coded_samples = total_pkts * @as(u64, self.cfg.frameSizeSamples());
        const covered = @as(u64, delay) + self.total_input_samples;
        const padding: u32 = if (total_coded_samples >= covered)
            @intCast(total_coded_samples - covered)
        else
            0;
        return .{
            .total_input_samples = self.total_input_samples,
            .encoder_delay_samples = delay,
            .padding_samples = padding,
            .total_packets = total_pkts,
        };
    }
};

test "dispatched encoder encodes cleanly and selects x86_64_v3 when supported" {
    const alloc = std.testing.allocator;
    const cfg: config.Config = .{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .tvbr,
        .vbr_quality = 7.0,
        .output_format = .adts,
    };

    var enc = try DispatchedEncoder.init(alloc, cfg);
    defer enc.deinit();

    if (build_options.v3_dispatch and simd_dispatch.detectCpuFeatures().x86_64_v3) {
        try std.testing.expect(enc.isV3Active());
    } else {
        try std.testing.expect(!enc.isV3Active());
    }

    var asc_buf: [16]u8 = undefined;
    const asc_bytes = try enc.audioSpecificConfig(&asc_buf);
    try std.testing.expect(asc_bytes.len >= 2);

    var pcm: [1024 * 2]f32 = undefined;
    for (0..1024) |f| {
        const t: f32 = @floatFromInt(f);
        pcm[f * 2 + 0] = 0.25 * @sin(t * 0.05);
        pcm[f * 2 + 1] = 0.25 * @cos(t * 0.07);
    }

    var pkt_buf: [2048]u8 = undefined;
    var pkts: u64 = 0;
    for (0..6) |_| {
        try std.testing.expectEqual(@as(usize, 1024), try enc.pushInterleavedF32(&pcm));
        while (true) {
            switch (try enc.pullPacket(&pkt_buf)) {
                .packet => |pkt| {
                    try std.testing.expect(pkt.bytes.len > 7);
                    pkts += 1;
                },
                .need_more_input => break,
                .end_of_stream => unreachable,
            }
        }
    }
    enc.flush();
    while (true) {
        switch (try enc.pullPacket(&pkt_buf)) {
            .packet => |pkt| {
                try std.testing.expect(pkt.bytes.len > 7);
                pkts += 1;
            },
            .end_of_stream => break,
            .need_more_input => unreachable,
        }
    }
    const stats = try enc.finishStats();
    try std.testing.expectEqual(pkts, stats.total_packets);
    try std.testing.expectEqual(@as(u64, 6144), stats.total_input_samples);
}

test "dispatched encoder OOM cleanup, zero hot-path allocs, planar edge cases, reset, and multichannel" {
    const base_alloc = std.testing.allocator;
    const stereo_cfg: config.Config = .{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .tvbr,
        .vbr_quality = 7.0,
        .output_format = .adts,
    };

    // 1. OOM injection at every allocation index during init must clean up with zero leaks.
    var fail_idx: usize = 0;
    while (fail_idx < 64) : (fail_idx += 1) {
        var failing = std.testing.FailingAllocator.init(base_alloc, .{ .fail_index = fail_idx });
        if (DispatchedEncoder.init(failing.allocator(), stereo_cfg)) |enc_ok| {
            var e = enc_ok;
            e.deinit();
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
        }
    }

    // 2. Zero hot-path allocations after init across interleaved, planar, flush, reset, and error paths.
    //    Use a gateable allocator whose `allow` flag is flipped off immediately after init.
    const GateAlloc = struct {
        const Self = @This();
        child: std.mem.Allocator,
        allow_alloc: bool = true,

        fn allocator(self: *Self) std.mem.Allocator {
            return .{ .ptr = self, .vtable = &vtable };
        }

        const vtable: std.mem.Allocator.VTable = .{
            .alloc = struct {
                fn f(ctx: *anyopaque, len: usize, a: std.mem.Alignment, ra: usize) ?[*]u8 {
                    const s: *Self = @ptrCast(@alignCast(ctx));
                    if (!s.allow_alloc) return null;
                    return s.child.vtable.alloc(s.child.ptr, len, a, ra);
                }
            }.f,
            .resize = struct {
                fn f(ctx: *anyopaque, mem: []u8, a: std.mem.Alignment, nl: usize, ra: usize) bool {
                    const s: *Self = @ptrCast(@alignCast(ctx));
                    if (!s.allow_alloc) return false;
                    return s.child.vtable.resize(s.child.ptr, mem, a, nl, ra);
                }
            }.f,
            .remap = struct {
                fn f(ctx: *anyopaque, mem: []u8, a: std.mem.Alignment, nl: usize, ra: usize) ?[*]u8 {
                    const s: *Self = @ptrCast(@alignCast(ctx));
                    if (!s.allow_alloc) return null;
                    return s.child.vtable.remap(s.child.ptr, mem, a, nl, ra);
                }
            }.f,
            .free = struct {
                fn f(ctx: *anyopaque, mem: []u8, a: std.mem.Alignment, ra: usize) void {
                    const s: *Self = @ptrCast(@alignCast(ctx));
                    s.child.vtable.free(s.child.ptr, mem, a, ra);
                }
            }.f,
        };
    };

    var gate: GateAlloc = .{ .child = base_alloc };
    var enc = try DispatchedEncoder.init(gate.allocator(), stereo_cfg);
    defer enc.deinit();
    gate.allow_alloc = false;

    // NotFlushed, BufferTooSmall, and zero-length pushes.
    try std.testing.expectError(error.NotFlushed, enc.finishStats());
    var tiny_buf: [4]u8 = undefined;
    try std.testing.expectError(error.BufferTooSmall, enc.pullPacket(&tiny_buf));
    try std.testing.expectEqual(@as(usize, 0), try enc.pushInterleavedF32(&.{}));

    // Planar validation edge cases before flush.
    var p0: [512]f32 = @splat(0.1);
    var p1: [512]f32 = @splat(-0.1);
    var short_p: [16]f32 = @splat(0.0);
    const bad_empty: []const []const f32 = &.{};
    const bad_one = [_][]const f32{&p0};
    const bad_many = [_][]const f32{ &p0, &p1, &p0, &p1, &p0, &p1, &p0, &p1, &p0 };
    const bad_short = [_][]const f32{ &p0, &short_p };
    const good_planar = [_][]const f32{ &p0, &p1 };

    try std.testing.expectError(error.InvalidChannelSlice, enc.pushPlanarF32(bad_empty, 0));
    try std.testing.expectError(error.InvalidChannelSlice, enc.pushPlanarF32(&bad_one, 512));
    try std.testing.expectError(error.InvalidChannelSlice, enc.pushPlanarF32(&bad_many, 512));
    try std.testing.expectError(error.InvalidChannelSlice, enc.pushPlanarF32(&bad_short, 512));

    // 0-sample flush + double flush + AlreadyFlushed precedence over InvalidChannelSlice.
    enc.flush();
    enc.flush();
    try std.testing.expectError(error.AlreadyFlushed, enc.pushInterleavedF32(&.{}));
    try std.testing.expectError(error.AlreadyFlushed, enc.pushPlanarF32(&bad_many, 512));
    try std.testing.expectError(error.AlreadyFlushed, enc.pushPlanarF32(&bad_short, 512));
    var pkt_buf: [2048]u8 = undefined;
    try std.testing.expectEqual(encoder.PullResult.end_of_stream, try enc.pullPacket(&pkt_buf));
    const empty_stats = try enc.finishStats();
    try std.testing.expectEqual(@as(u64, 0), empty_stats.total_packets);

    // Reset after flush and push planar audio cleanly.
    enc.reset();
    try std.testing.expectError(error.NotFlushed, enc.finishStats());
    for (0..6) |_| {
        try std.testing.expectEqual(@as(usize, 512), try enc.pushPlanarF32(&good_planar, 512));
        while (true) {
            switch (try enc.pullPacket(&pkt_buf)) {
                .packet => {},
                .need_more_input => break,
                .end_of_stream => unreachable,
            }
        }
    }
    enc.flush();
    var pkts: u64 = 0;
    while (true) {
        switch (try enc.pullPacket(&pkt_buf)) {
            .packet => pkts += 1,
            .end_of_stream => break,
            .need_more_input => unreachable,
        }
    }
    const stats = try enc.finishStats();
    try std.testing.expectEqual(@as(u64, 3072), stats.total_input_samples);
    try std.testing.expect(pkts > 0);

    // 3. Multichannel threaded encode through dispatched encoder (5.1 auto threads).
    var enc51 = try DispatchedEncoder.init(base_alloc, .{
        .sample_rate = 48000,
        .channels = 6,
        .bitrate_mode = .tvbr,
        .vbr_quality = 7.0,
        .output_format = .raw,
        .threads = 0,
    });
    defer enc51.deinit();

    var pcm51: [1024 * 6]f32 = @splat(0.0);
    for (0..1024) |f| {
        const t: f32 = @floatFromInt(f);
        for (0..6) |c| {
            pcm51[f * 6 + c] = 0.15 * @sin(t * (0.03 + 0.01 * @as(f32, @floatFromInt(c))));
        }
    }
    var pkt51: [8192]u8 = undefined;
    for (0..3) |_| {
        try std.testing.expectEqual(@as(usize, 1024), try enc51.pushInterleavedF32(&pcm51));
        while (true) {
            switch (try enc51.pullPacket(&pkt51)) {
                .packet => {},
                .need_more_input => break,
                .end_of_stream => unreachable,
            }
        }
    }
    enc51.flush();
    var pkts51: u64 = 0;
    while (true) {
        switch (try enc51.pullPacket(&pkt51)) {
            .packet => pkts51 += 1,
            .end_of_stream => break,
            .need_more_input => unreachable,
        }
    }
    try std.testing.expect(pkts51 > 0);
}
