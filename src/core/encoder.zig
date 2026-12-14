//! Streaming AAC-LC encoder core with explicit allocator ownership,
//! pre-allocated working buffers (zero hot-path allocations), and gapless
//! delay/padding accounting.

const std = @import("std");
const config = @import("config.zig");
const simd = @import("simd/dispatch.zig");
const fir = @import("filter/fir.zig");
const mdct = @import("mdct/mdct.zig");
const psy = @import("psy/model.zig");
const tns = @import("tns/tns.zig");
const stereo = @import("stereo/stereo.zig");
const quant = @import("quant/rate_control.zig");
const bit_writer = @import("bitstream/writer.zig");
const asc = @import("bitstream/asc.zig");
const adts = @import("bitstream/adts.zig");

pub const max_channels: usize = 8;
pub const frame_samples_lc: usize = 1024;

pub const InitError = config.ConfigError || error{
    OutOfMemory,
    InvalidSize,
};

pub const EncodeError = error{
    AlreadyFlushed,
    BufferTooSmall,
    FrameTooLarge,
    NotFlushed,
    InvalidChannelSlice,
};

/// Pre-allocated per-encoder working buffers so `push*`, `pullPacket`, and `flush`
/// perform zero heap allocations.
const Workspace = struct {
    /// Planar pending input ring/accumulation buffer: `channels * (frame_samples_lc * 4)`.
    /// Capacity of 4 frames accommodates arbitrary push chunks + priming overlap.
    pcm_queue: []f32,
    queue_cap_per_ch: usize,
    queue_head: usize = 0,
    queue_len: usize = 0,

    /// Reusable spectral scratch per channel (1024 MDCT lines).
    mdct_scratch: [][frame_samples_lc]f32,

    /// Reusable scratch buffer for assembling one raw AAC access unit.
    raw_packet_buf: []u8,

    fn init(allocator: std.mem.Allocator, cfg: config.ResolvedConfig) !Workspace {
        const ch: usize = cfg.channels;
        const cap_per_ch: usize = frame_samples_lc * 4;
        const pcm_queue = try allocator.alloc(f32, ch * cap_per_ch);
        errdefer allocator.free(pcm_queue);
        @memset(pcm_queue, 0.0);

        const mdct_scratch = try allocator.alloc([frame_samples_lc]f32, ch);
        errdefer allocator.free(mdct_scratch);
        for (mdct_scratch) |*buf| @memset(buf, 0.0);

        const raw_packet_buf = try allocator.alloc(u8, cfg.maxPacketBytes());
        errdefer allocator.free(raw_packet_buf);

        return .{
            .pcm_queue = pcm_queue,
            .queue_cap_per_ch = cap_per_ch,
            .mdct_scratch = mdct_scratch,
            .raw_packet_buf = raw_packet_buf,
        };
    }

    fn deinit(self: *Workspace, allocator: std.mem.Allocator) void {
        allocator.free(self.raw_packet_buf);
        allocator.free(self.mdct_scratch);
        allocator.free(self.pcm_queue);
        self.* = undefined;
    }

    fn reset(self: *Workspace) void {
        @memset(self.pcm_queue, 0.0);
        for (self.mdct_scratch) |*buf| @memset(buf, 0.0);
        self.queue_head = 0;
        self.queue_len = 0;
    }

    fn availableSpace(self: *const Workspace) usize {
        return self.queue_cap_per_ch - self.queue_len;
    }

    fn channelBuf(self: *Workspace, ch: usize) []f32 {
        const start = ch * self.queue_cap_per_ch;
        return self.pcm_queue[start .. start + self.queue_cap_per_ch];
    }
};

pub const PullResult = union(enum) {
    packet: Packet,
    need_more_input,
    end_of_stream,
};

pub const Packet = struct {
    bytes: []const u8,
    pts_samples: u64,
};

pub const Encoder = struct {
    allocator: std.mem.Allocator,
    cfg: config.ResolvedConfig,
    kernels: simd.KernelTable,
    workspace: Workspace,
    frontend: fir.FirFilter,
    filterbank: mdct.Filterbank,
    psy_model: psy.PsyModel,
    tns_state: tns.TnsState,
    stereo_decision: stereo.StereoDecision,
    rate_control: quant.RateController,

    total_input_samples: u64 = 0,
    priming_remaining: u32 = 0,
    packets_emitted: u64 = 0,
    target_total_packets: ?u64 = null,
    flushed: bool = false,

    pub fn init(allocator: std.mem.Allocator, cfg_in: config.Config) InitError!Encoder {
        const cfg = try cfg_in.validate();
        var workspace = try Workspace.init(allocator, cfg);
        errdefer workspace.deinit(allocator);

        var filterbank = try mdct.Filterbank.init();
        errdefer filterbank.deinit();

        var enc: Encoder = .{
            .allocator = allocator,
            .cfg = cfg,
            .kernels = simd.KernelTable.detect(),
            .workspace = workspace,
            .frontend = fir.FirFilter.init(),
            .filterbank = filterbank,
            .psy_model = psy.PsyModel.init(cfg.sample_rate, cfg.channels),
            .tns_state = tns.TnsState.init(true),
            .stereo_decision = .{},
            .rate_control = quant.RateController.init(cfg),
            .priming_remaining = cfg.encoderDelaySamples(),
        };
        enc.seedPrimingSilence();
        return enc;
    }

    pub fn deinit(self: *Encoder) void {
        self.filterbank.deinit();
        self.workspace.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn reset(self: *Encoder) void {
        self.workspace.reset();
        self.frontend.reset();
        self.psy_model.reset();
        self.rate_control.reset();
        self.total_input_samples = 0;
        self.priming_remaining = self.cfg.encoderDelaySamples();
        self.packets_emitted = 0;
        self.target_total_packets = null;
        self.flushed = false;
        self.seedPrimingSilence();
    }

    pub fn streamInfo(self: *const Encoder) config.StreamInfo {
        return .{
            .encoder_delay_samples = self.cfg.encoderDelaySamples(),
            .frame_size_samples = self.cfg.frameSizeSamples(),
            .max_packet_bytes = self.cfg.maxPacketBytes(),
            .sample_rate = self.cfg.sample_rate,
            .channels = self.cfg.channels,
            .profile = self.cfg.profile,
        };
    }

    pub fn audioSpecificConfig(self: *const Encoder, out_buf: []u8) bit_writer.Error![]const u8 {
        return asc.writeAudioSpecificConfig(self.cfg, out_buf);
    }

    /// Pushes interleaved float32 PCM samples (`frames * channels` floats).
    /// Returns the number of frames accepted; callers should pull packets whenever
    /// fewer than `frames` are accepted (or after each push).
    pub fn pushInterleavedF32(self: *Encoder, pcm: []const f32) EncodeError!usize {
        if (self.flushed) return error.AlreadyFlushed;
        const ch: usize = self.cfg.channels;
        if (pcm.len % ch != 0) return error.InvalidChannelSlice;

        const frames_avail = pcm.len / ch;
        const space = self.workspace.availableSpace();
        const to_copy = @min(frames_avail, space);
        const cap = self.workspace.queue_cap_per_ch;

        for (0..to_copy) |f| {
            const dst_idx = (self.workspace.queue_head + self.workspace.queue_len + f) % cap;
            const src_base = f * ch;
            for (0..ch) |c| {
                self.workspace.channelBuf(c)[dst_idx] = pcm[src_base + c];
            }
        }
        self.workspace.queue_len += to_copy;
        self.total_input_samples += to_copy;
        return to_copy;
    }

    /// Pushes planar float32 PCM samples (`planes.len == channels`, each plane >= `frames`).
    pub fn pushPlanarF32(self: *Encoder, planes: []const []const f32, frames: usize) EncodeError!usize {
        if (self.flushed) return error.AlreadyFlushed;
        const ch: usize = self.cfg.channels;
        if (planes.len != ch) return error.InvalidChannelSlice;
        for (planes) |plane| {
            if (plane.len < frames) return error.InvalidChannelSlice;
        }

        const space = self.workspace.availableSpace();
        const to_copy = @min(frames, space);
        const cap = self.workspace.queue_cap_per_ch;

        for (0..ch) |c| {
            const dst = self.workspace.channelBuf(c);
            const src = planes[c][0..to_copy];
            for (0..to_copy) |f| {
                const dst_idx = (self.workspace.queue_head + self.workspace.queue_len + f) % cap;
                dst[dst_idx] = src[f];
            }
        }
        self.workspace.queue_len += to_copy;
        self.total_input_samples += to_copy;
        return to_copy;
    }

    /// Signals end-of-stream so trailing buffered samples and encoder delay
    /// can be drained via `pullPacket`.
    pub fn flush(self: *Encoder) void {
        if (self.flushed) return;
        self.flushed = true;
        const frame_sz: u64 = self.cfg.frameSizeSamples();
        const total_with_delay: u64 = @as(u64, self.cfg.encoderDelaySamples()) + self.total_input_samples;
        self.target_total_packets = if (self.total_input_samples == 0)
            0
        else
            (total_with_delay + frame_sz - 1) / frame_sz;
    }

    /// Pulls the next encoded AAC access unit into `out_buf` (zero heap allocations).
    pub fn pullPacket(self: *Encoder, out_buf: []u8) EncodeError!PullResult {
        const frame_sz: usize = self.cfg.frameSizeSamples();

        if (!self.flushed) {
            if (self.workspace.queue_len < frame_sz) {
                return .need_more_input;
            }
            return .{ .packet = try self.encodeNextFrame(out_buf, frame_sz) };
        }

        const target_pkts = self.target_total_packets orelse 0;
        if (self.packets_emitted >= target_pkts) {
            return .end_of_stream;
        }

        const consume = @min(self.workspace.queue_len, frame_sz);
        return .{ .packet = try self.encodeNextFrame(out_buf, consume) };
    }

    /// Returns exact gapless accounting once `flush()` has been called.
    pub fn finishStats(self: *const Encoder) EncodeError!config.FinishStats {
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

    fn seedPrimingSilence(self: *Encoder) void {
        // Seed priming samples into the queue up to available capacity; remaining
        // priming samples are implicitly accounted in `target_total_packets` on flush.
        const to_seed = @min(@as(usize, self.priming_remaining), self.workspace.availableSpace());
        self.workspace.queue_len += to_seed;
        self.priming_remaining -= @intCast(to_seed);
    }

    fn encodeNextFrame(self: *Encoder, out_buf: []u8, consume_samples: usize) EncodeError!Packet {
        const cap = self.workspace.queue_cap_per_ch;
        const ch: usize = self.cfg.channels;

        // Advance ring buffer & feed MDCT hook (foundational placeholder emits
        // syntactically valid minimal silent AAC-LC access units until DSP milestones land).
        for (0..ch) |c| {
            const ring = self.workspace.channelBuf(c);
            self.filterbank.analyzeFrame(&self.kernels, ring[0..frame_samples_lc], &self.workspace.mdct_scratch[c]);
        }

        self.workspace.queue_head = (self.workspace.queue_head + consume_samples) % cap;
        self.workspace.queue_len -= consume_samples;
        if (self.priming_remaining > 0 and !self.flushed) {
            self.seedPrimingSilence();
        }

        const raw_slice = try writeSilentAacRawBlock(self.cfg, self.workspace.raw_packet_buf);
        const pts = self.packets_emitted * @as(u64, self.cfg.frameSizeSamples());
        self.packets_emitted += 1;

        if (self.cfg.output_format == .adts) {
            const total_len = adts.header_size + raw_slice.len;
            if (out_buf.len < total_len) return error.BufferTooSmall;
            var hdr: [adts.header_size]u8 = undefined;
            try adts.writeHeader(self.cfg, raw_slice.len, &hdr);
            @memcpy(out_buf[0..adts.header_size], &hdr);
            @memcpy(out_buf[adts.header_size..total_len], raw_slice);
            return .{ .bytes = out_buf[0..total_len], .pts_samples = pts };
        } else {
            if (out_buf.len < raw_slice.len) return error.BufferTooSmall;
            @memcpy(out_buf[0..raw_slice.len], raw_slice);
            return .{ .bytes = out_buf[0..raw_slice.len], .pts_samples = pts };
        }
    }
};

/// Writes a minimal, ISO/IEC 14496-3 compliant silent AAC-LC raw_data_block
/// (`SCE`/`CPE` with `max_sfb = 0` + `ID_END`) for foundational pipeline smoke testing.
fn writeSilentAacRawBlock(cfg: config.ResolvedConfig, out_buf: []u8) bit_writer.Error![]const u8 {
    var bw = bit_writer.BitWriter.init(out_buf);
    var remaining: u8 = cfg.channels;
    var sce_tag: u4 = 0;
    var cpe_tag: u4 = 0;

    // Emit paired CPEs then trailing SCE for simple foundational channel layouts.
    while (remaining >= 2) : (remaining -= 2) {
        try bw.writeBits(1, 3); // ID_CPE
        try bw.writeBits(cpe_tag, 4); // element_instance_tag
        try bw.writeBits(1, 1); // common_window = 1
        try writeSilentIcsInfo(&bw);
        try bw.writeBits(0, 2); // ms_mask_present = 0
        try writeSilentIcsBody(&bw); // left channel
        try writeSilentIcsBody(&bw); // right channel
        cpe_tag += 1;
    }

    if (remaining == 1) {
        try bw.writeBits(0, 3); // ID_SCE
        try bw.writeBits(sce_tag, 4); // element_instance_tag
        try writeSilentIcsBodyWithInfo(&bw);
        sce_tag += 1;
    }

    try bw.writeBits(7, 3); // ID_END
    return bw.finish();
}

fn writeSilentIcsInfo(bw: *bit_writer.BitWriter) bit_writer.Error!void {
    try bw.writeBits(0, 1); // ics_reserved_bit = 0
    try bw.writeBits(0, 2); // window_sequence = ONLY_LONG_SEQUENCE
    try bw.writeBits(0, 1); // window_shape = 0 (sine)
    try bw.writeBits(0, 6); // max_sfb = 0
    try bw.writeBits(0, 1); // predictor_data_present = 0
}

fn writeSilentIcsBody(bw: *bit_writer.BitWriter) bit_writer.Error!void {
    try bw.writeBits(0, 8); // global_gain = 0
    // section_data & scale_factor_data are empty when max_sfb == 0
    try bw.writeBits(0, 1); // pulse_data_present = 0
    try bw.writeBits(0, 1); // tns_data_present = 0
    try bw.writeBits(0, 1); // gain_control_data_present = 0
    // spectral_data is empty when max_sfb == 0
}

fn writeSilentIcsBodyWithInfo(bw: *bit_writer.BitWriter) bit_writer.Error!void {
    try bw.writeBits(0, 8); // global_gain = 0
    try writeSilentIcsInfo(bw);
    try bw.writeBits(0, 1); // pulse_data_present = 0
    try bw.writeBits(0, 1); // tns_data_present = 0
    try bw.writeBits(0, 1); // gain_control_data_present = 0
}

test "streaming Encoder performs zero heap allocations on hot path and maintains gapless math" {
    const alloc = std.testing.allocator;
    var enc = try Encoder.init(alloc, .{
        .sample_rate = 48000,
        .channels = 2,
        .output_format = .adts,
    });
    defer enc.deinit();

    // Replace allocator with a FailingAllocator after init to prove zero hot-path allocations.
    var failing = std.testing.FailingAllocator.init(alloc, .{ .fail_index = 0 });
    const saved_alloc = enc.allocator;
    enc.allocator = failing.allocator();
    defer enc.allocator = saved_alloc;

    var pcm_chunk: [512 * 2]f32 = @splat(0.0);
    var pkt_buf: [2048]u8 = undefined;
    var total_pkts: u64 = 0;

    // Push 3000 frames in 512-frame chunks (plus final 440-frame chunk).
    var remaining_frames: usize = 3000;
    while (remaining_frames > 0) {
        const chunk: usize = @min(remaining_frames, @as(usize, 512));
        const accepted = try enc.pushInterleavedF32(pcm_chunk[0 .. chunk * 2]);
        remaining_frames -= accepted;

        while (true) {
            switch (try enc.pullPacket(&pkt_buf)) {
                .packet => |pkt| {
                    try std.testing.expect(pkt.bytes.len >= adts.header_size);
                    try std.testing.expectEqual(@as(u8, 0xFF), pkt.bytes[0]);
                    total_pkts += 1;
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
                try std.testing.expect(pkt.bytes.len >= adts.header_size);
                total_pkts += 1;
            },
            .need_more_input => unreachable,
            .end_of_stream => break,
        }
    }

    const stats = try enc.finishStats();
    try std.testing.expectEqual(@as(u64, 3000), stats.total_input_samples);
    try std.testing.expectEqual(@as(u32, 2112), stats.encoder_delay_samples);
    try std.testing.expectEqual(total_pkts, stats.total_packets);
    // Exact ISO/iTunes gapless identity: delay + input + padding == packets * frame_size
    try std.testing.expectEqual(
        stats.total_packets * 1024,
        @as(u64, stats.encoder_delay_samples) + stats.total_input_samples + @as(u64, stats.padding_samples),
    );
}
