//! Streaming AAC-LC encoder core with explicit allocator ownership,
//! pre-allocated working buffers (zero hot-path allocations), and exact
//! gapless delay/padding accounting.

const std = @import("std");
const config = @import("config.zig");
const mdct = @import("mdct/mdct.zig");
const psy = @import("psy/model.zig");
const tns = @import("tns/tns.zig");
const stereo = @import("stereo/stereo.zig");
const rate_control = @import("quant/rate_control.zig");
const quantizer = @import("quant/quantizer.zig");
const sections = @import("quant/sections.zig");
const sfb_tables = @import("tables/sfb.zig");
const bit_writer = @import("bitstream/writer.zig");
const frame = @import("bitstream/frame.zig");
const asc = @import("bitstream/asc.zig");
const adts = @import("bitstream/adts.zig");
const simd = @import("simd/ops.zig");
const pool = @import("pool.zig");

pub const max_channels: usize = 8;
pub const frame_samples_lc: usize = 1024;
const pcm_scale: f32 = 32768.0;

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

/// Per-worker analysis & FFT scratch (one per concurrent thread slot, zero hot-path allocations).
const WorkerScratch = struct {
    windowed_long: [mdct.long_window_len]f32 = @splat(0.0),
    windowed_short: [frame.max_short_windows][mdct.short_window_len]f32 = @splat(@splat(0.0)),
    aux_long_mdct: [frame_samples_lc]f32 = @splat(0.0),
    fb: mdct.FilterbankScratch = .{},
};

/// Pre-allocated per-encoder working buffers so `push*`, `pullPacket`, and `flush`
/// perform zero heap allocations.
const Workspace = struct {
    const queue_cap_per_ch: usize = frame_samples_lc * 4;
    const queue_mask: usize = queue_cap_per_ch - 1;
    comptime {
        std.debug.assert((queue_cap_per_ch & queue_mask) == 0);
    }

    /// Planar pending input ring buffer: `channels * queue_cap_per_ch`.
    pcm_queue: []f32,
    queue_head: usize = 0,
    queue_len: usize = 0,

    /// Previous, current, and lookahead 1024-sample PCM hops per channel (scaled to 16-bit range).
    prev_hop: [][frame_samples_lc]f32,
    curr_hop: [][frame_samples_lc]f32,
    next_hop: [][frame_samples_lc]f32,

    /// Per-worker windowed analysis and PFFFT scratch (`1..max_workers`).
    worker_scratch: []WorkerScratch,

    /// Per-channel MDCT and MDST spectra.
    mdct_spec: [][frame_samples_lc]f32,
    mdst_spec: [][frame_samples_lc]f32,

    /// Per-channel psychoacoustic masking thresholds.
    thresholds: [][frame.max_grouped_sfb]f32,

    /// Per-channel encoded stream structs, quantization scratch, and PNS analysis metadata.
    ch_streams: []frame.ChannelStream,
    quant_scratch: []quantizer.ChannelQuantScratch,
    pns_info: []quantizer.pns.ChannelPnsInfo,

    /// Per-channel previous window shape (for MDCT left-half continuity).
    prev_window_shape: []mdct.WindowShape,

    fn init(allocator: std.mem.Allocator, cfg: config.ResolvedConfig, worker_count: usize) !Workspace {
        const ch: usize = cfg.channels;
        const n_workers: usize = @max(worker_count, 1);

        const pcm_queue = try allocator.alloc(f32, ch * queue_cap_per_ch);
        errdefer allocator.free(pcm_queue);
        @memset(pcm_queue, 0.0);

        const prev_hop = try allocator.alloc([frame_samples_lc]f32, ch);
        errdefer allocator.free(prev_hop);
        for (prev_hop) |*b| @memset(b, 0.0);

        const curr_hop = try allocator.alloc([frame_samples_lc]f32, ch);
        errdefer allocator.free(curr_hop);
        for (curr_hop) |*b| @memset(b, 0.0);

        const next_hop = try allocator.alloc([frame_samples_lc]f32, ch);
        errdefer allocator.free(next_hop);
        for (next_hop) |*b| @memset(b, 0.0);

        const worker_scratch = try allocator.alloc(WorkerScratch, n_workers);
        errdefer allocator.free(worker_scratch);
        for (worker_scratch) |*ws| ws.* = .{};

        const mdct_spec = try allocator.alloc([frame_samples_lc]f32, ch);
        errdefer allocator.free(mdct_spec);
        for (mdct_spec) |*b| @memset(b, 0.0);

        const mdst_spec = try allocator.alloc([frame_samples_lc]f32, ch);
        errdefer allocator.free(mdst_spec);
        for (mdst_spec) |*b| @memset(b, 0.0);

        const thresholds = try allocator.alloc([frame.max_grouped_sfb]f32, ch);
        errdefer allocator.free(thresholds);
        for (thresholds) |*b| @memset(b, 1.0);

        const ch_streams = try allocator.alloc(frame.ChannelStream, ch);
        errdefer allocator.free(ch_streams);
        for (ch_streams) |*s| s.* = .{};

        const quant_scratch = try allocator.alloc(quantizer.ChannelQuantScratch, ch);
        errdefer allocator.free(quant_scratch);
        for (quant_scratch) |*q| q.* = .{};

        const pns_info = try allocator.alloc(quantizer.pns.ChannelPnsInfo, ch);
        errdefer allocator.free(pns_info);
        for (pns_info) |*p| p.* = .{};

        const prev_window_shape = try allocator.alloc(mdct.WindowShape, ch);
        errdefer allocator.free(prev_window_shape);
        @memset(prev_window_shape, .sine);

        return .{
            .pcm_queue = pcm_queue,
            .prev_hop = prev_hop,
            .curr_hop = curr_hop,
            .next_hop = next_hop,
            .worker_scratch = worker_scratch,
            .mdct_spec = mdct_spec,
            .mdst_spec = mdst_spec,
            .thresholds = thresholds,
            .ch_streams = ch_streams,
            .quant_scratch = quant_scratch,
            .pns_info = pns_info,
            .prev_window_shape = prev_window_shape,
        };
    }

    fn deinit(self: *Workspace, allocator: std.mem.Allocator) void {
        allocator.free(self.prev_window_shape);
        allocator.free(self.pns_info);
        allocator.free(self.quant_scratch);
        allocator.free(self.ch_streams);
        allocator.free(self.thresholds);
        allocator.free(self.mdst_spec);
        allocator.free(self.mdct_spec);
        allocator.free(self.worker_scratch);
        allocator.free(self.next_hop);
        allocator.free(self.curr_hop);
        allocator.free(self.prev_hop);
        allocator.free(self.pcm_queue);
        self.* = undefined;
    }

    fn reset(self: *Workspace) void {
        @memset(self.pcm_queue, 0.0);
        for (self.prev_hop) |*b| @memset(b, 0.0);
        for (self.curr_hop) |*b| @memset(b, 0.0);
        for (self.next_hop) |*b| @memset(b, 0.0);
        for (self.mdct_spec) |*b| @memset(b, 0.0);
        for (self.mdst_spec) |*b| @memset(b, 0.0);
        for (self.thresholds) |*b| @memset(b, 1.0);
        for (self.ch_streams) |*s| s.* = .{};
        for (self.pns_info) |*p| p.reset();
        @memset(self.prev_window_shape, .sine);
        self.queue_head = 0;
        self.queue_len = 0;
    }

    fn availableSpace(self: *const Workspace) usize {
        return queue_cap_per_ch - self.queue_len;
    }

    fn channelBuf(self: *Workspace, ch: usize) []f32 {
        const start = ch * queue_cap_per_ch;
        return self.pcm_queue[start .. start + queue_cap_per_ch];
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
    layout_map: frame.LayoutMap,
    elem_cpe_idx: [frame.LayoutMap.max_elements]u8,
    is_lfe: [max_channels]bool,
    lfe_max_sfb: u8,
    workspace: Workspace,
    channel_pool: ?*pool.ChannelPool,
    filterbank: mdct.Filterbank,
    psy_model: psy.PsyModel,
    block_switcher: psy.block_switch.BlockSwitcher,
    tns_state: tns.TnsState,
    stereo_states: [max_channels / 2]stereo.StereoState = @splat(.{}),
    pns_state: quantizer.pns.PnsState = .{},
    rate_controller: rate_control.RateController,

    total_input_samples: u64 = 0,
    packets_emitted: u64 = 0,
    target_total_packets: ?u64 = null,
    flushed: bool = false,

    pub fn init(allocator: std.mem.Allocator, cfg_in: config.Config) InitError!Encoder {
        const cfg = try cfg_in.validate();
        const target_threads = pool.resolveThreadCount(cfg.threads, cfg.channels, cfg.effectiveChannels());
        const channel_pool = try pool.ChannelPool.create(allocator, target_threads);
        errdefer if (channel_pool) |cp| cp.destroy(allocator);

        const worker_count: usize = if (channel_pool) |cp| cp.workerCount() else 1;
        var workspace = try Workspace.init(allocator, cfg, worker_count);
        errdefer workspace.deinit(allocator);

        var filterbank = try mdct.Filterbank.init();
        errdefer filterbank.deinit();

        const rc = rate_control.RateController.init(cfg);
        @memset(workspace.prev_window_shape, rc.defaultWindowShape());

        const layout_map = frame.layoutForChannelLayout(cfg.channel_layout);
        const long_tbl = sfb_tables.longTableForRate(cfg.sample_rate);
        var is_lfe: [max_channels]bool = @splat(false);
        var elem_cpe_idx: [frame.LayoutMap.max_elements]u8 = @splat(0);
        var cpe_counter: u8 = 0;
        for (layout_map.slice(), 0..) |elem, elem_i| {
            switch (elem) {
                .lfe => |l| {
                    is_lfe[l.ch] = true;
                    workspace.prev_window_shape[l.ch] = .sine;
                },
                .cpe => {
                    elem_cpe_idx[elem_i] = cpe_counter;
                    cpe_counter += 1;
                },
                .sce => {},
            }
        }

        var enc: Encoder = .{
            .allocator = allocator,
            .cfg = cfg,
            .layout_map = layout_map,
            .elem_cpe_idx = elem_cpe_idx,
            .is_lfe = is_lfe,
            .lfe_max_sfb = @min(rc.policy.long_max_sfb, lfeMaxSfb(long_tbl)),
            .workspace = workspace,
            .channel_pool = channel_pool,
            .filterbank = filterbank,
            .psy_model = psy.PsyModel.init(cfg.sample_rate, rc.policy.effective_per_ch_bps),
            .block_switcher = psy.block_switch.BlockSwitcher.init(cfg.sample_rate, rc.policy.effective_per_ch_bps),
            .tns_state = tns.TnsState.init(true),
            .rate_controller = rc,
        };
        enc.seedPrimingSilence();
        return enc;
    }

    pub fn deinit(self: *Encoder) void {
        if (self.channel_pool) |cp| cp.destroy(self.allocator);
        self.filterbank.deinit();
        self.workspace.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn reset(self: *Encoder) void {
        self.workspace.reset();
        self.psy_model.reset();
        self.block_switcher.reset();
        for (&self.stereo_states) |*st| st.reset();
        self.pns_state.reset();
        self.rate_controller.reset();
        @memset(self.workspace.prev_window_shape, self.rate_controller.defaultWindowShape());
        for (0..self.cfg.channels) |c| {
            if (self.is_lfe[c]) self.workspace.prev_window_shape[c] = .sine;
        }
        self.total_input_samples = 0;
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

    /// Returns the number of PCM sample frames that can currently be pushed
    /// into the internal input queue without truncating.
    pub fn availableInputFrames(self: *const Encoder) usize {
        return self.workspace.availableSpace();
    }

    inline fn sanitizeAndScalePcmSample(s: f32) f32 {
        return (if (!std.math.isFinite(s)) 0.0 else std.math.clamp(s, -16.0, 16.0)) * pcm_scale;
    }

    inline fn sanitizeAndScalePcmVec(comptime N: usize, v: @Vector(N, f32)) @Vector(N, f32) {
        const F = @Vector(N, f32);
        const clean = simd.sanitizeFiniteVector(N, v);
        const clamped = @max(@as(F, @splat(-16.0)), @min(clean, @as(F, @splat(16.0))));
        return clamped * @as(F, @splat(pcm_scale));
    }

    fn copyPlanarSanitizedScaled(dst: []f32, src: []const f32) void {
        std.debug.assert(dst.len == src.len);
        var i: usize = 0;
        while (i + 8 <= dst.len) : (i += 8) {
            dst[i..][0..8].* = sanitizeAndScalePcmVec(8, src[i..][0..8].*);
        }
        while (i < dst.len) : (i += 1) {
            dst[i] = sanitizeAndScalePcmSample(src[i]);
        }
    }

    fn deinterleaveStereoSanitizedScaled(dst_l: []f32, dst_r: []f32, src: []const f32) void {
        const frames = dst_l.len;
        std.debug.assert(dst_r.len == frames and src.len == frames * 2);
        var f: usize = 0;
        while (f + 8 <= frames) : (f += 8) {
            const v0: simd.F32x8 = src[2 * f ..][0..8].*;
            const v1: simd.F32x8 = src[2 * f + 8 ..][0..8].*;
            const l: simd.F32x8 = @shuffle(f32, v0, v1, [8]i32{ 0, 2, 4, 6, -1, -3, -5, -7 });
            const r: simd.F32x8 = @shuffle(f32, v0, v1, [8]i32{ 1, 3, 5, 7, -2, -4, -6, -8 });
            dst_l[f..][0..8].* = sanitizeAndScalePcmVec(8, l);
            dst_r[f..][0..8].* = sanitizeAndScalePcmVec(8, r);
        }
        while (f < frames) : (f += 1) {
            dst_l[f] = sanitizeAndScalePcmSample(src[2 * f]);
            dst_r[f] = sanitizeAndScalePcmSample(src[2 * f + 1]);
        }
    }

    fn pushInterleavedContiguous(self: *Encoder, dst_off: usize, src: []const f32, frames: usize, ch: usize) void {
        if (frames == 0) return;
        if (ch == 2) {
            const dst_l = self.workspace.channelBuf(0)[dst_off .. dst_off + frames];
            const dst_r = self.workspace.channelBuf(1)[dst_off .. dst_off + frames];
            deinterleaveStereoSanitizedScaled(dst_l, dst_r, src[0 .. frames * 2]);
            return;
        }
        if (ch == 1) {
            const dst0 = self.workspace.channelBuf(0)[dst_off .. dst_off + frames];
            copyPlanarSanitizedScaled(dst0, src[0..frames]);
            return;
        }
        for (0..frames) |f| {
            const src_base = f * ch;
            for (0..ch) |c| {
                self.workspace.channelBuf(c)[dst_off + f] = sanitizeAndScalePcmSample(src[src_base + c]);
            }
        }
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
        if (to_copy == 0) return 0;

        const write_start = (self.workspace.queue_head + self.workspace.queue_len) & Workspace.queue_mask;
        const seg1 = @min(to_copy, Workspace.queue_cap_per_ch - write_start);
        const seg2 = to_copy - seg1;

        self.pushInterleavedContiguous(write_start, pcm[0 .. seg1 * ch], seg1, ch);
        if (seg2 > 0) {
            self.pushInterleavedContiguous(0, pcm[seg1 * ch .. to_copy * ch], seg2, ch);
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
        if (to_copy == 0) return 0;

        const write_start = (self.workspace.queue_head + self.workspace.queue_len) & Workspace.queue_mask;
        const seg1 = @min(to_copy, Workspace.queue_cap_per_ch - write_start);
        const seg2 = to_copy - seg1;

        for (0..ch) |c| {
            const dst = self.workspace.channelBuf(c);
            const src = planes[c][0..to_copy];
            copyPlanarSanitizedScaled(dst[write_start .. write_start + seg1], src[0..seg1]);
            if (seg2 > 0) {
                copyPlanarSanitizedScaled(dst[0..seg2], src[seg1..to_copy]);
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
    /// Atomically verifies `out_buf.len >= cfg.maxPacketBytes()` before mutating any state.
    pub fn pullPacket(self: *Encoder, out_buf: []u8) EncodeError!PullResult {
        if (out_buf.len < self.cfg.maxPacketBytes()) return error.BufferTooSmall;
        const frame_sz: usize = self.cfg.frameSizeSamples();

        if (!self.flushed) {
            // Keep one lookahead hop in the ring buffer for transient/block-switch lookahead.
            if (self.workspace.queue_len < frame_sz * 2) {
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

    /// Decoder IMDCT overlap-add contributes 1024 samples of the 2112-sample delay;
    /// seed the remaining `2112 - 1024 = 1088` priming zero samples before input[0].
    fn seedPrimingSilence(self: *Encoder) void {
        const pre_mdct_priming: usize = self.cfg.encoderDelaySamples() - self.cfg.frameSizeSamples();
        std.debug.assert(self.workspace.queue_head == 0 and self.workspace.queue_len == 0);
        std.debug.assert(pre_mdct_priming <= Workspace.queue_cap_per_ch);
        for (0..self.cfg.channels) |c| {
            @memset(self.workspace.channelBuf(c)[0..pre_mdct_priming], 0.0);
        }
        self.workspace.queue_len = pre_mdct_priming;
    }

    fn encodeNextFrame(self: *Encoder, out_buf: []u8, consume_samples: usize) EncodeError!Packet {
        const ch: usize = self.cfg.channels;
        const long_tbl = sfb_tables.longTableForRate(self.cfg.sample_rate);
        const short_tbl = sfb_tables.shortTableForRate(self.cfg.sample_rate);
        const default_shape = self.rate_controller.defaultWindowShape();

        // 1. Dequeue `curr_hop` (zero-padded on flush tail) and peek lookahead `next_hop`, scaled by 32768.
        self.dequeueHop(consume_samples);

        // 2-4. Per-element transient decision, MDCT/MDST filterbank, adaptive bandwidth,
        // Bark-domain psychoacoustics, surround crosstalk floor, and TNS (parallelized across
        // elements when `channel_pool` is active; deterministic PE reduction preserves exactness).
        var seqs: [max_channels]mdct.WindowSequence = @splat(.only_long);
        var shapes: [max_channels]mdct.WindowShape = @splat(default_shape);
        var active_max_sfb: [max_channels]u8 = @splat(0);
        const front = self.runFrontEnd(default_shape, long_tbl, short_tbl, &seqs, &shapes, &active_max_sfb);
        const any_short = front.any_short;
        const total_pe = front.total_pe;

        // 5. Rate control, Joint Stereo (IS + M/S), RDO PNS + quantization, and trailing-zero trimming.
        const complexity = self.computeFrameComplexity(&seqs, &active_max_sfb, total_pe, any_short);
        const budget = self.rate_controller.planFrameComplex(complexity);
        var cpe_ms_info: [max_channels / 2]frame.MidSideInfo = @splat(.{});
        var quant_fb: quantizer.QuantizeFeedback = .{};
        self.runStereoAndQuantize(&seqs, long_tbl, short_tbl, &active_max_sfb, budget, &cpe_ms_info, &quant_fb);

        // 6. Assemble ISO/IEC 14496-3 `raw_data_block` directly into `out_buf` and update bit reservoir.
        const raw_offset: usize = if (self.cfg.output_format == .adts) adts.header_size else 0;
        if (out_buf.len < raw_offset) return error.BufferTooSmall;
        const raw_slice = try self.serializeFrame(out_buf[raw_offset..], &seqs, long_tbl, short_tbl, &cpe_ms_info);
        self.rate_controller.recordFrameOutcome(
            @intCast(raw_slice.len * 8),
            complexity,
            quant_fb.final_lambda,
            quant_fb.side_bits,
        );

        // 7. Slide overlap buffer (`prev_hop <- curr_hop`) for the next frame.
        for (0..ch) |c| {
            @memcpy(&self.workspace.prev_hop[c], &self.workspace.curr_hop[c]);
        }

        const pts = self.packets_emitted * @as(u64, self.cfg.frameSizeSamples());
        self.packets_emitted += 1;

        if (self.cfg.output_format == .adts) {
            try adts.writeHeader(self.cfg, raw_slice.len, out_buf[0..adts.header_size]);
            return .{ .bytes = out_buf[0 .. adts.header_size + raw_slice.len], .pts_samples = pts };
        }
        return .{ .bytes = out_buf[0..raw_slice.len], .pts_samples = pts };
    }

    inline fn copyFromRing(ring: []const f32, start: usize, dst: []f32) void {
        if (dst.len == 0) return;
        const s = start & Workspace.queue_mask;
        const first = @min(dst.len, Workspace.queue_cap_per_ch - s);
        @memcpy(dst[0..first], ring[s .. s + first]);
        if (first < dst.len) {
            @memcpy(dst[first..], ring[0 .. dst.len - first]);
        }
    }

    fn dequeueHop(self: *Encoder, consume_samples: usize) void {
        const ch: usize = self.cfg.channels;
        const head = self.workspace.queue_head;
        const lookahead_avail = if (self.workspace.queue_len > consume_samples)
            @min(frame_samples_lc, self.workspace.queue_len - consume_samples)
        else
            0;

        for (0..ch) |c| {
            const ring = self.workspace.channelBuf(c);
            const curr = &self.workspace.curr_hop[c];
            const next = &self.workspace.next_hop[c];

            copyFromRing(ring, head, curr[0..consume_samples]);
            if (consume_samples < frame_samples_lc) {
                @memset(curr[consume_samples..frame_samples_lc], 0.0);
            }

            copyFromRing(ring, head + consume_samples, next[0..lookahead_avail]);
            if (lookahead_avail < frame_samples_lc) {
                @memset(next[lookahead_avail..frame_samples_lc], 0.0);
            }
        }

        self.workspace.queue_head = (head + consume_samples) & Workspace.queue_mask;
        self.workspace.queue_len -= consume_samples;
    }

    fn runFilterbankChannel(
        self: *Encoder,
        c: usize,
        seq: mdct.WindowSequence,
        shape: mdct.WindowShape,
        worker_id: usize,
    ) void {
        const ws = &self.workspace.worker_scratch[worker_id];
        if (seq == .eight_short) {
            mdct.buildShortAnalysisInputs(
                &self.workspace.prev_hop[c],
                &self.workspace.curr_hop[c],
                self.workspace.prev_window_shape[c],
                shape,
                &ws.windowed_short,
            );
            for (0..frame.max_short_windows) |w| {
                const out_m = self.workspace.mdct_spec[c][w * mdct.short_block_len ..][0..mdct.short_block_len];
                const out_s: ?*[mdct.short_block_len]f32 = if (self.cfg.fast)
                    null
                else
                    self.workspace.mdst_spec[c][w * mdct.short_block_len ..][0..mdct.short_block_len];
                self.filterbank.forwardShortWithScratch(&ws.fb, &ws.windowed_short[w], out_m, out_s);
            }
        } else {
            mdct.buildLongAnalysisInput(
                &self.workspace.prev_hop[c],
                &self.workspace.curr_hop[c],
                self.workspace.prev_window_shape[c],
                shape,
                seq,
                &ws.windowed_long,
            );
            self.filterbank.forwardLongWithScratch(
                &ws.fb,
                &ws.windowed_long,
                &self.workspace.mdct_spec[c],
                if (self.cfg.fast) null else &self.workspace.mdst_spec[c],
            );
        }
        if (self.is_lfe[c]) {
            // ISO/IEC 14496-3 §4.5.2.3.4: LFE carries at most 12 spectral lines (0..11).
            @memset(self.workspace.mdct_spec[c][12..], 0.0);
            if (!self.cfg.fast) @memset(self.workspace.mdst_spec[c][12..], 0.0);
        }
        self.workspace.prev_window_shape[c] = shape;
        self.workspace.ch_streams[c].resetSilent(seq, shape);
    }

    fn runFrontEndElement(
        self: *Encoder,
        elem: frame.ElementSlot,
        default_shape: mdct.WindowShape,
        long_tbl: sfb_tables.BandTable,
        short_tbl: sfb_tables.BandTable,
        seqs: *[max_channels]mdct.WindowSequence,
        shapes: *[max_channels]mdct.WindowShape,
        active_max_sfb: *[max_channels]u8,
        fuse_tns: bool,
        worker_id: usize,
    ) struct { pe: f32, is_short: bool } {
        const ch: usize = self.cfg.channels;
        const policy = self.rate_controller.policy;

        // 1. Block-switch decision for this element (reads previous-frame leak_boost_db before psy overwrites it).
        const is_short_elem = self.block_switcher.decideElement(
            elem,
            self.workspace.curr_hop[0..ch],
            self.workspace.next_hop[0..ch],
            &self.psy_model.last_max_leak_boost_db,
            default_shape,
            self.cfg.fast,
            seqs[0..ch],
            shapes[0..ch],
        );

        // 2-4. Filterbank -> adaptive bandwidth -> psychoacoustics (+ optional fused TNS).
        switch (elem) {
            .sce => |s| {
                self.runFilterbankChannel(s.ch, seqs[s.ch], shapes[s.ch], worker_id);
                const is_short = seqs[s.ch] == .eight_short;
                const p_max = if (is_short) policy.short_max_sfb else policy.long_max_sfb;
                const ath: []const f32 = if (is_short) &self.psy_model.ath_short else &self.psy_model.ath_long;
                const bw = if (self.cfg.fast)
                    p_max
                else
                    self.pns_state.detectAdaptiveMaxSfb(
                        s.ch,
                        &self.workspace.mdct_spec[s.ch],
                        if (is_short) short_tbl.offsets else long_tbl.offsets,
                        ath,
                        p_max,
                        self.cfg.sample_rate,
                        policy.effective_per_ch_bps,
                        is_short,
                    );
                active_max_sfb[s.ch] = bw;
                const pe = self.analyzeSingleChannel(s.ch, seqs[s.ch], long_tbl.offsets, short_tbl.offsets, policy, bw, worker_id);
                if (fuse_tns) {
                    self.applyTnsAndAdjustThresholds(s.ch, seqs[s.ch], long_tbl.offsets, short_tbl.offsets, bw);
                }
                return .{ .pe = pe, .is_short = is_short_elem };
            },
            .lfe => |l| {
                // ISO/IEC 14496-3 §4.5.2.3.4: LFE channels always use ONLY_LONG_SEQUENCE and sine window shape.
                seqs[l.ch] = .only_long;
                shapes[l.ch] = .sine;
                self.runFilterbankChannel(l.ch, .only_long, .sine, worker_id);
                active_max_sfb[l.ch] = self.lfe_max_sfb;
                const pe = self.psy_model.analyzeLong(
                    l.ch,
                    &self.workspace.mdct_spec[l.ch],
                    if (self.cfg.fast) null else &self.workspace.mdst_spec[l.ch],
                    long_tbl.offsets,
                    self.lfe_max_sfb,
                    .{},
                    &self.workspace.thresholds[l.ch],
                );
                return .{ .pe = pe, .is_short = false };
            },
            .cpe => |p| {
                self.runFilterbankChannel(p.left, seqs[p.left], shapes[p.left], worker_id);
                self.runFilterbankChannel(p.right, seqs[p.right], shapes[p.right], worker_id);
                const is_short = seqs[p.left] == .eight_short;
                const p_max = if (is_short) policy.short_max_sfb else policy.long_max_sfb;
                const offsets = if (is_short) short_tbl.offsets else long_tbl.offsets;
                const ath: []const f32 = if (is_short) &self.psy_model.ath_short else &self.psy_model.ath_long;
                const bw = if (self.cfg.fast)
                    p_max
                else
                    @max(
                        self.pns_state.detectAdaptiveMaxSfb(
                            p.left,
                            &self.workspace.mdct_spec[p.left],
                            offsets,
                            ath,
                            p_max,
                            self.cfg.sample_rate,
                            policy.effective_per_ch_bps,
                            is_short,
                        ),
                        self.pns_state.detectAdaptiveMaxSfb(
                            p.right,
                            &self.workspace.mdct_spec[p.right],
                            offsets,
                            ath,
                            p_max,
                            self.cfg.sample_rate,
                            policy.effective_per_ch_bps,
                            is_short,
                        ),
                    );
                active_max_sfb[p.left] = bw;
                active_max_sfb[p.right] = bw;

                const mdst_l: ?*const [1024]f32 = if (self.cfg.fast) null else &self.workspace.mdst_spec[p.left];
                const mdst_r: ?*const [1024]f32 = if (self.cfg.fast) null else &self.workspace.mdst_spec[p.right];
                var pair_pe: f32 = 0.0;
                if (is_short) {
                    const aux_l = self.computeAuxLongMdct(p.left, worker_id);
                    self.psy_model.prepareShortChannel(
                        p.left,
                        &self.workspace.mdct_spec[p.left],
                        mdst_l,
                        aux_l,
                        short_tbl.offsets,
                        policy.short_max_sfb,
                    );
                    const aux_r = self.computeAuxLongMdct(p.right, worker_id);
                    self.psy_model.prepareShortChannel(
                        p.right,
                        &self.workspace.mdct_spec[p.right],
                        mdst_r,
                        aux_r,
                        short_tbl.offsets,
                        policy.short_max_sfb,
                    );
                    var combined_e: [frame.max_short_windows][frame.max_sfb_short]f32 = @splat(@splat(0.0));
                    for (0..frame.max_short_windows) |w| {
                        for (0..bw) |b| {
                            combined_e[w][b] = self.psy_model.short_band_energy[p.left][w][b] +
                                self.psy_model.short_band_energy[p.right][w][b];
                        }
                    }
                    const grp = psy.block_switch.groupShortWindows(
                        &combined_e,
                        bw,
                        policy.effective_per_ch_bps,
                    );
                    self.workspace.ch_streams[p.left].scale_factor_grouping = grp.mask;
                    self.workspace.ch_streams[p.right].scale_factor_grouping = grp.mask;
                    const pe_l = self.psy_model.finalizeShortChannel(
                        p.left,
                        grp,
                        short_tbl.offsets,
                        bw,
                        &self.workspace.thresholds[p.left],
                    );
                    const pe_r = self.psy_model.finalizeShortChannel(
                        p.right,
                        grp,
                        short_tbl.offsets,
                        bw,
                        &self.workspace.thresholds[p.right],
                    );
                    pair_pe = pe_l + pe_r;
                    if (!self.cfg.fast) {
                        psy.heuristics.applyStereoCrossTalkFloor(
                            &self.workspace.thresholds[p.left],
                            &self.workspace.thresholds[p.right],
                            grp.num_groups * @as(usize, bw),
                        );
                    }
                } else {
                    const tone_l: psy.block_switch.ToneInfo = .{
                        .toneishness = self.block_switcher.curr_toneishness[p.left],
                        .freq_hz = self.block_switcher.curr_tone_freq_hz[p.left],
                    };
                    const tone_r: psy.block_switch.ToneInfo = .{
                        .toneishness = self.block_switcher.curr_toneishness[p.right],
                        .freq_hz = self.block_switcher.curr_tone_freq_hz[p.right],
                    };
                    const pe_l = self.psy_model.analyzeLong(
                        p.left,
                        &self.workspace.mdct_spec[p.left],
                        mdst_l,
                        long_tbl.offsets,
                        policy.long_max_sfb,
                        tone_l,
                        &self.workspace.thresholds[p.left],
                    );
                    const pe_r = self.psy_model.analyzeLong(
                        p.right,
                        &self.workspace.mdct_spec[p.right],
                        mdst_r,
                        long_tbl.offsets,
                        policy.long_max_sfb,
                        tone_r,
                        &self.workspace.thresholds[p.right],
                    );
                    pair_pe = pe_l + pe_r;
                    if (!self.cfg.fast) {
                        psy.heuristics.applyStereoCrossTalkFloor(
                            &self.workspace.thresholds[p.left],
                            &self.workspace.thresholds[p.right],
                            bw,
                        );
                    }
                }
                if (fuse_tns) {
                    self.applyTnsPairAndAdjustThresholds(
                        p.left,
                        p.right,
                        seqs[p.left],
                        long_tbl.offsets,
                        short_tbl.offsets,
                        bw,
                    );
                }
                return .{ .pe = pair_pe, .is_short = is_short_elem };
            },
        }
    }

    fn runFrontEnd(
        self: *Encoder,
        default_shape: mdct.WindowShape,
        long_tbl: sfb_tables.BandTable,
        short_tbl: sfb_tables.BandTable,
        seqs: *[max_channels]mdct.WindowSequence,
        shapes: *[max_channels]mdct.WindowShape,
        active_max_sfb: *[max_channels]u8,
    ) struct { total_pe: f32, any_short: bool } {
        const elems = self.layout_map.slice();
        const needs_surround_crosstalk = !self.cfg.fast and self.cfg.channels >= 4;
        const fuse_tns = !needs_surround_crosstalk;

        var elem_pe: [frame.LayoutMap.max_elements]f32 = @splat(0.0);
        var elem_short: [frame.LayoutMap.max_elements]bool = @splat(false);

        if (self.channel_pool) |cp| {
            const FrontCtx = struct {
                enc: *Encoder,
                elems: []const frame.ElementSlot,
                default_shape: mdct.WindowShape,
                long_tbl: sfb_tables.BandTable,
                short_tbl: sfb_tables.BandTable,
                seqs: *[max_channels]mdct.WindowSequence,
                shapes: *[max_channels]mdct.WindowShape,
                active_max_sfb: *[max_channels]u8,
                fuse_tns: bool,
                elem_pe: *[frame.LayoutMap.max_elements]f32,
                elem_short: *[frame.LayoutMap.max_elements]bool,

                fn run(ctx: *@This(), idx: usize, wid: usize) void {
                    const r = ctx.enc.runFrontEndElement(
                        ctx.elems[idx],
                        ctx.default_shape,
                        ctx.long_tbl,
                        ctx.short_tbl,
                        ctx.seqs,
                        ctx.shapes,
                        ctx.active_max_sfb,
                        ctx.fuse_tns,
                        wid,
                    );
                    ctx.elem_pe[idx] = r.pe;
                    ctx.elem_short[idx] = r.is_short;
                }
            };
            var fctx: FrontCtx = .{
                .enc = self,
                .elems = elems,
                .default_shape = default_shape,
                .long_tbl = long_tbl,
                .short_tbl = short_tbl,
                .seqs = seqs,
                .shapes = shapes,
                .active_max_sfb = active_max_sfb,
                .fuse_tns = fuse_tns,
                .elem_pe = &elem_pe,
                .elem_short = &elem_short,
            };
            cp.parallelFor(elems.len, &fctx, FrontCtx.run);
        } else {
            for (elems, 0..) |elem, idx| {
                const r = self.runFrontEndElement(elem, default_shape, long_tbl, short_tbl, seqs, shapes, active_max_sfb, fuse_tns, 0);
                elem_pe[idx] = r.pe;
                elem_short[idx] = r.is_short;
            }
        }

        // Deterministic element-order reduction so multi-threaded PE matches single-threaded bit-for-bit.
        var total_pe: f32 = 0.0;
        var any_short = false;
        for (0..elems.len) |idx| {
            total_pe += elem_pe[idx];
            if (elem_short[idx]) any_short = true;
        }

        if (needs_surround_crosstalk) {
            const policy = self.rate_controller.policy;
            var long_chs: [max_channels]usize = undefined;
            var n_long: usize = 0;
            for (0..self.cfg.channels) |c| {
                if (!self.is_lfe[c] and seqs[c] != .eight_short) {
                    long_chs[n_long] = c;
                    n_long += 1;
                }
            }
            if (n_long >= 2) {
                psy.heuristics.applySurroundCrossTalkFloor(
                    self.workspace.thresholds,
                    long_chs[0..n_long],
                    policy.long_max_sfb,
                );
            }

            // Temporal Noise Shaping (TNS analysis FIR) per element, BEFORE M/S & IS
            // (exact mirror of ISO/IEC 14496-3 decoder order: Dequant -> M/S -> IS -> TNS IIR).
            const TnsCtx = struct {
                enc: *Encoder,
                elems: []const frame.ElementSlot,
                seqs: *const [max_channels]mdct.WindowSequence,
                long_offsets: []const u16,
                short_offsets: []const u16,
                active_max_sfb: *const [max_channels]u8,

                fn run(ctx: *@This(), idx: usize, _: usize) void {
                    switch (ctx.elems[idx]) {
                        .sce => |s| ctx.enc.applyTnsAndAdjustThresholds(
                            s.ch,
                            ctx.seqs[s.ch],
                            ctx.long_offsets,
                            ctx.short_offsets,
                            ctx.active_max_sfb[s.ch],
                        ),
                        .lfe => {}, // LFE channels never use TNS.
                        .cpe => |p| ctx.enc.applyTnsPairAndAdjustThresholds(
                            p.left,
                            p.right,
                            ctx.seqs[p.left],
                            ctx.long_offsets,
                            ctx.short_offsets,
                            ctx.active_max_sfb[p.left],
                        ),
                    }
                }
            };
            var tctx: TnsCtx = .{
                .enc = self,
                .elems = elems,
                .seqs = seqs,
                .long_offsets = long_tbl.offsets,
                .short_offsets = short_tbl.offsets,
                .active_max_sfb = active_max_sfb,
            };
            if (self.channel_pool) |cp| {
                cp.parallelFor(elems.len, &tctx, TnsCtx.run);
            } else {
                for (0..elems.len) |idx| tctx.run(idx, 0);
            }
        }

        return .{ .total_pe = total_pe, .any_short = any_short };
    }

    fn computeFrameComplexity(
        self: *const Encoder,
        seqs: *const [max_channels]mdct.WindowSequence,
        active_max_sfb: *const [max_channels]u8,
        total_pe: f32,
        any_short: bool,
    ) rate_control.FrameComplexity {
        const eff_ch_f: f32 = @floatFromInt(@max(self.cfg.effectiveChannels(), 1));
        if (self.cfg.fast) {
            return .{
                .total_pe = total_pe,
                .has_short_window = any_short,
                .is_silent = total_pe < 15.0 * eff_ch_f,
            };
        }

        var max_tf: f32 = 0.0;
        var max_tone: f32 = 0.0;
        var audible_bands: u32 = 0;
        var mid_hi_total: u32 = 0;
        var dense_noise_bands: u32 = 0;

        for (0..self.cfg.channels) |c| {
            if (self.is_lfe[c]) continue;
            max_tf = @max(max_tf, self.block_switcher.last_tf_estimate[c]);
            max_tone = @max(max_tone, self.block_switcher.curr_toneishness[c]);
            const n_sfb: usize = active_max_sfb[c];
            if (seqs[c] != .eight_short) {
                for (0..n_sfb) |b| {
                    const e = self.psy_model.prev_long_energy[c][b];
                    const thr = self.workspace.thresholds[c][b];
                    if (e > thr) audible_bands += 1;
                    if (self.psy_model.long_freq_hz[b] >= 1000.0) {
                        mid_hi_total += 1;
                        if (e > thr * 1.5 and self.psy_model.prev_band_tonality[c][b] < 0.35) {
                            dense_noise_bands += 1;
                        }
                    }
                }
            } else {
                for (0..n_sfb) |b| {
                    var sum_e: f32 = 0.0;
                    var sum_thr: f32 = 0.0;
                    for (0..frame.max_short_windows) |w| {
                        sum_e += self.psy_model.short_band_energy[c][w][b];
                        sum_thr += self.psy_model.short_win_thr[c][w][b];
                    }
                    if (sum_e > sum_thr) audible_bands += 1;
                    if (b >= 3) {
                        mid_hi_total += 1;
                        if (sum_e > sum_thr * 1.5) {
                            dense_noise_bands += 1;
                        }
                    }
                }
            }
        }

        var sum_stereo_saving: f32 = 0.0;
        var n_cpe: usize = 0;
        for (self.layout_map.slice()) |elem| {
            if (elem == .cpe) {
                sum_stereo_saving += self.stereo_states[n_cpe].last_stereo_saving;
                n_cpe += 1;
            }
        }
        const mean_stereo_saving: f32 = if (n_cpe > 0) sum_stereo_saving / @as(f32, @floatFromInt(n_cpe)) else 0.0;
        const density: f32 = if (mid_hi_total > 0)
            @as(f32, @floatFromInt(dense_noise_bands)) / @as(f32, @floatFromInt(mid_hi_total))
        else
            0.0;
        const is_silent = (total_pe < 25.0 * eff_ch_f) and (audible_bands == 0 or total_pe < 5.0 * eff_ch_f);

        return .{
            .total_pe = total_pe,
            .has_short_window = any_short,
            .tf_estimate = max_tf,
            .tonality = max_tone,
            .stereo_saving = mean_stereo_saving,
            .spectral_density = density,
            .is_silent = is_silent,
        };
    }

    fn runStereoAndQuantize(
        self: *Encoder,
        seqs: *const [max_channels]mdct.WindowSequence,
        long_tbl: sfb_tables.BandTable,
        short_tbl: sfb_tables.BandTable,
        active_max_sfb: *const [max_channels]u8,
        budget: rate_control.RateController.FrameBudget,
        cpe_ms_info: *[max_channels / 2]frame.MidSideInfo,
        out_feedback: *quantizer.QuantizeFeedback,
    ) void {
        const ch: usize = self.cfg.channels;
        const policy = self.rate_controller.policy;
        const elems = self.layout_map.slice();
        const pns_active = !self.cfg.fast and policy.effective_per_ch_bps <= quantizer.pns.pns_max_bitrate_per_ch_bps;

        // Pre-M/S PNS candidacy + Joint Stereo (IS + M/S) per element (parallel across elements).
        var pns_pairs: [max_channels / 2]quantizer.pns.PairLink = undefined;
        const StereoCtx = struct {
            enc: *Encoder,
            elems: []const frame.ElementSlot,
            seqs: *const [max_channels]mdct.WindowSequence,
            long_offsets: []const u16,
            short_offsets: []const u16,
            active_max_sfb: *const [max_channels]u8,
            per_ch_bps: u32,
            threshold_scale: f32,
            pns_active: bool,
            cpe_ms_info: *[max_channels / 2]frame.MidSideInfo,
            pns_pairs: *[max_channels / 2]quantizer.pns.PairLink,

            fn run(ctx: *@This(), idx: usize, _: usize) void {
                const enc = ctx.enc;
                switch (ctx.elems[idx]) {
                    .sce => |s| {
                        if (ctx.pns_active) {
                            const is_short = ctx.seqs[s.ch] == .eight_short;
                            const offsets = if (is_short) ctx.short_offsets else ctx.long_offsets;
                            quantizer.pns.analyzeChannelPns(
                                &enc.workspace.mdct_spec[s.ch],
                                &enc.workspace.ch_streams[s.ch],
                                offsets,
                                ctx.active_max_sfb[s.ch],
                                enc.cfg.sample_rate,
                                ctx.per_ch_bps,
                                enc.is_lfe[s.ch],
                                &enc.workspace.pns_info[s.ch],
                            );
                        } else {
                            enc.workspace.pns_info[s.ch].reset();
                        }
                    },
                    .lfe => |l| {
                        if (ctx.pns_active) {
                            quantizer.pns.analyzeChannelPns(
                                &enc.workspace.mdct_spec[l.ch],
                                &enc.workspace.ch_streams[l.ch],
                                ctx.long_offsets,
                                ctx.active_max_sfb[l.ch],
                                enc.cfg.sample_rate,
                                ctx.per_ch_bps,
                                true,
                                &enc.workspace.pns_info[l.ch],
                            );
                        } else {
                            enc.workspace.pns_info[l.ch].reset();
                        }
                    },
                    .cpe => |p| {
                        const cpe_i: usize = enc.elem_cpe_idx[idx];
                        const is_short = ctx.seqs[p.left] == .eight_short;
                        const offsets = if (is_short) ctx.short_offsets else ctx.long_offsets;
                        const cpe_max_sfb = ctx.active_max_sfb[p.left];
                        if (ctx.pns_active) {
                            quantizer.pns.analyzeChannelPns(
                                &enc.workspace.mdct_spec[p.left],
                                &enc.workspace.ch_streams[p.left],
                                offsets,
                                cpe_max_sfb,
                                enc.cfg.sample_rate,
                                ctx.per_ch_bps,
                                false,
                                &enc.workspace.pns_info[p.left],
                            );
                            quantizer.pns.analyzeChannelPns(
                                &enc.workspace.mdct_spec[p.right],
                                &enc.workspace.ch_streams[p.right],
                                offsets,
                                cpe_max_sfb,
                                enc.cfg.sample_rate,
                                ctx.per_ch_bps,
                                false,
                                &enc.workspace.pns_info[p.right],
                            );
                            quantizer.pns.finalizePairPns(
                                &enc.workspace.mdct_spec[p.left],
                                &enc.workspace.mdct_spec[p.right],
                                &enc.workspace.ch_streams[p.left],
                                &enc.workspace.ch_streams[p.right],
                                offsets,
                                cpe_max_sfb,
                                &enc.workspace.pns_info[p.left],
                                &enc.workspace.pns_info[p.right],
                            );
                        } else {
                            enc.workspace.pns_info[p.left].reset();
                            enc.workspace.pns_info[p.right].reset();
                        }

                        ctx.cpe_ms_info[cpe_i] = stereo.applyJointStereoWithState(
                            &enc.workspace.mdct_spec[p.left],
                            &enc.workspace.mdct_spec[p.right],
                            &enc.workspace.thresholds[p.left],
                            &enc.workspace.thresholds[p.right],
                            &enc.workspace.ch_streams[p.left],
                            &enc.workspace.ch_streams[p.right],
                            offsets,
                            cpe_max_sfb,
                            enc.cfg.sample_rate,
                            ctx.per_ch_bps,
                            ctx.threshold_scale,
                            if (enc.cfg.fast) null else &enc.stereo_states[cpe_i],
                            if (ctx.pns_active) &enc.workspace.pns_info[p.left].can_pns else null,
                            if (ctx.pns_active) &enc.workspace.pns_info[p.right].can_pns else null,
                        );
                        // Exclude bands claimed by Intensity Stereo from PNS candidacy.
                        if (enc.workspace.pns_info[p.left].has_any) {
                            const total = enc.workspace.ch_streams[p.left].windowGroups().count * @as(usize, cpe_max_sfb);
                            for (0..total) |band_i| {
                                const rcb = enc.workspace.ch_streams[p.right].codebooks[band_i];
                                if (rcb == 14 or rcb == 15) {
                                    enc.workspace.pns_info[p.left].can_pns[band_i] = false;
                                    enc.workspace.pns_info[p.right].can_pns[band_i] = false;
                                }
                            }
                        }
                        ctx.pns_pairs[cpe_i] = .{
                            .left_ch = p.left,
                            .right_ch = p.right,
                            .ms_info = &ctx.cpe_ms_info[cpe_i],
                        };
                    },
                }
            }
        };
        var sctx: StereoCtx = .{
            .enc = self,
            .elems = elems,
            .seqs = seqs,
            .long_offsets = long_tbl.offsets,
            .short_offsets = short_tbl.offsets,
            .active_max_sfb = active_max_sfb,
            .per_ch_bps = policy.effective_per_ch_bps,
            .threshold_scale = budget.threshold_scale,
            .pns_active = pns_active,
            .cpe_ms_info = cpe_ms_info,
            .pns_pairs = &pns_pairs,
        };
        if (self.channel_pool) |cp| {
            cp.parallelFor(elems.len, &sctx, StereoCtx.run);
        } else {
            for (0..elems.len) |idx| sctx.run(idx, 0);
        }

        // Joint quantization across all channels.
        var ch_ptrs: [max_channels]*frame.ChannelStream = undefined;
        var q_inputs: [max_channels]quantizer.ChannelQuantInput = undefined;
        var global_ch: [max_channels]u8 = undefined;
        var include_ics: [max_channels]bool = @splat(true);
        var fixed_overhead: u32 = 3 + 7; // ID_END (3) + worst-case byte alignment (7)

        var cpe_idx: usize = 0;
        for (elems) |elem| {
            switch (elem) {
                .sce => |s| {
                    fixed_overhead += 3 + 4; // ID_SCE + tag
                    include_ics[s.ch] = true;
                },
                .lfe => |l| {
                    fixed_overhead += 3 + 4; // ID_LFE + tag
                    include_ics[l.ch] = true;
                },
                .cpe => |p| {
                    const cpe_short = seqs[p.left] == .eight_short;
                    const cpe_max_sfb: usize = active_max_sfb[p.left];
                    const n_groups = self.workspace.ch_streams[p.left].windowGroups().count;
                    const ms_bits = cpe_ms_info[cpe_idx].bitCost(n_groups * cpe_max_sfb);
                    // common_window = 1: ID_CPE(3) + tag(4) + common_window(1) + ics_info + ms_mask
                    fixed_overhead += 3 + 4 + 1 + frame.countIcsInfoBits(cpe_short) + ms_bits;
                    include_ics[p.left] = false;
                    include_ics[p.right] = false;
                    cpe_idx += 1;
                },
            }
        }
        const n_pairs = cpe_idx;

        for (0..ch) |c| {
            const is_short = seqs[c] == .eight_short;
            ch_ptrs[c] = &self.workspace.ch_streams[c];
            global_ch[c] = @intCast(c);
            q_inputs[c] = .{
                .spectrum = &self.workspace.mdct_spec[c],
                .thresholds = &self.workspace.thresholds[c],
                .swb_offsets = if (is_short) short_tbl.offsets else long_tbl.offsets,
                .max_sfb = active_max_sfb[c],
                .sample_rate = self.cfg.sample_rate,
                .per_ch_bps = policy.effective_per_ch_bps,
            };
        }

        const pns_ctx: ?quantizer.pns.QuantPnsContext = if (pns_active)
            .{
                .state = &self.pns_state,
                .infos = self.workspace.pns_info[0..ch],
                .global_ch = global_ch[0..ch],
                .pairs = pns_pairs[0..n_pairs],
            }
        else
            null;

        _ = quantizer.quantizeChannelsJointWithHints(
            ch_ptrs[0..ch],
            q_inputs[0..ch],
            self.workspace.quant_scratch[0..ch],
            include_ics[0..ch],
            fixed_overhead,
            budget.threshold_scale,
            budget.low_bits,
            budget.high_bits,
            budget.max_bits,
            self.cfg.fast,
            pns_ctx,
            .{
                .warm_lambda = budget.warm_lambda,
                .side_bits_hint = budget.side_bits_hint,
                .pairs = pns_pairs[0..n_pairs],
                .channel_pool = self.channel_pool,
            },
            out_feedback,
        );

        // Trim trailing all-zero bands per element (common-window CPE must share `max_sfb` & group stride)
        // and compact M/S masks & sanitize TNS filters to match the final `max_sfb`.
        cpe_idx = 0;
        for (self.layout_map.slice()) |elem| {
            switch (elem) {
                .sce => |s| {
                    const is_short = seqs[s.ch] == .eight_short;
                    const num_swb = if (is_short) short_tbl.num_sfb else long_tbl.num_sfb;
                    sections.trimTrailingZeroBands(&self.workspace.ch_streams[s.ch]);
                    tns.sanitizeAfterTrim(
                        &self.workspace.ch_streams[s.ch].tns,
                        num_swb,
                        self.workspace.ch_streams[s.ch].max_sfb,
                        self.cfg.sample_rate,
                        is_short,
                    );
                },
                .lfe => |l| sections.trimTrailingZeroBands(&self.workspace.ch_streams[l.ch]),
                .cpe => |p| {
                    const left = &self.workspace.ch_streams[p.left];
                    const right = &self.workspace.ch_streams[p.right];
                    const is_short = seqs[p.left] == .eight_short;
                    const num_swb = if (is_short) short_tbl.num_sfb else long_tbl.num_sfb;
                    const old_max = left.max_sfb;
                    _ = quantizer.pruneOrphanedIntensityBands(
                        left,
                        right,
                        if (is_short) short_tbl.offsets else long_tbl.offsets,
                    );
                    sections.trimTrailingZeroBandsPair(left, right);
                    if (left.max_sfb == 0) {
                        cpe_ms_info[cpe_idx] = .{};
                    } else if (left.max_sfb != old_max) {
                        stereo.compactMidSideInfo(&cpe_ms_info[cpe_idx], old_max, left.max_sfb, left.windowGroups().count);
                    }
                    tns.sanitizeAfterTrim(&left.tns, num_swb, left.max_sfb, self.cfg.sample_rate, is_short);
                    tns.sanitizeAfterTrim(&right.tns, num_swb, right.max_sfb, self.cfg.sample_rate, is_short);
                    cpe_idx += 1;
                },
            }
        }
    }

    fn serializeFrame(
        self: *Encoder,
        dst_buf: []u8,
        seqs: *const [max_channels]mdct.WindowSequence,
        long_tbl: sfb_tables.BandTable,
        short_tbl: sfb_tables.BandTable,
        cpe_ms_info: *const [max_channels / 2]frame.MidSideInfo,
    ) EncodeError![]const u8 {
        var bw = bit_writer.BitWriter.init(dst_buf);
        var cpe_idx: usize = 0;
        for (self.layout_map.slice()) |elem| {
            switch (elem) {
                .sce => |s| {
                    const offsets = if (seqs[s.ch] == .eight_short) short_tbl.offsets else long_tbl.offsets;
                    try frame.writeSce(&bw, s.tag, &self.workspace.ch_streams[s.ch], offsets);
                },
                .lfe => |l| {
                    try frame.writeLfe(&bw, l.tag, &self.workspace.ch_streams[l.ch], long_tbl.offsets);
                },
                .cpe => |p| {
                    const offsets = if (seqs[p.left] == .eight_short) short_tbl.offsets else long_tbl.offsets;
                    try frame.writeCpe(
                        &bw,
                        p.tag,
                        &self.workspace.ch_streams[p.left],
                        &self.workspace.ch_streams[p.right],
                        offsets,
                        offsets,
                        true,
                        &cpe_ms_info[cpe_idx],
                    );
                    cpe_idx += 1;
                },
            }
        }
        if (self.cfg.bitrate_mode == .cbr) {
            const unpadded_bits: u32 = @intCast(frame.alignUp8(bw.totalBitsWritten() + 3));
            const fill_bits = self.rate_controller.cbrFillBitsNeeded(unpadded_bits);
            if (fill_bits > 0) {
                const adts_overhead_bytes: usize = if (self.cfg.output_format == .adts) adts.header_size else 0;
                const max_cfg_raw_bytes: usize = self.cfg.maxPacketBytes() - adts_overhead_bytes;
                const max_adts_raw_bytes: usize = if (self.cfg.output_format == .adts)
                    adts.max_frame_length - adts.header_size
                else
                    max_cfg_raw_bytes;
                const max_raw_bytes = @min(
                    dst_buf.len,
                    @min(max_cfg_raw_bytes, max_adts_raw_bytes),
                );
                const hard_max_bits = @min(
                    @as(usize, self.rate_controller.max_frame_bits),
                    max_raw_bytes * 8,
                );
                const target_bits = @as(usize, unpadded_bits) + @as(usize, fill_bits);
                try frame.writeFillToTargetBits(&bw, target_bits, hard_max_bits);
            }
        }
        try frame.writeEnd(&bw);
        return try bw.finish();
    }

    /// Returns the smallest long-block SFB count whose upper spectral boundary covers
    /// the ISO/IEC 14496-3 §4.5.2.3.4 12-line LFE limit (e.g. 3 at 48 kHz).
    fn lfeMaxSfb(long_tbl: sfb_tables.BandTable) u8 {
        var sfb: usize = 0;
        while (sfb < long_tbl.num_sfb) : (sfb += 1) {
            if (long_tbl.offsets[sfb + 1] >= 12) {
                return @intCast(sfb + 1);
            }
        }
        return @intCast(long_tbl.num_sfb);
    }

    fn computeAuxLongMdct(self: *Encoder, c: usize, worker_id: usize) ?*const [1024]f32 {
        if (self.cfg.fast) return null;
        const ws = &self.workspace.worker_scratch[worker_id];
        mdct.buildLongAnalysisInput(
            &self.workspace.prev_hop[c],
            &self.workspace.curr_hop[c],
            .sine,
            .sine,
            .only_long,
            &ws.windowed_long,
        );
        self.filterbank.forwardLongWithScratch(&ws.fb, &ws.windowed_long, &ws.aux_long_mdct, null);
        return &ws.aux_long_mdct;
    }

    fn analyzeSingleChannel(
        self: *Encoder,
        c: usize,
        seq: mdct.WindowSequence,
        long_offsets: []const u16,
        short_offsets: []const u16,
        policy: rate_control.BandwidthPolicy,
        active_sfb: u8,
        worker_id: usize,
    ) f32 {
        const mdst: ?*const [1024]f32 = if (self.cfg.fast) null else &self.workspace.mdst_spec[c];
        if (seq == .eight_short) {
            const aux_long = self.computeAuxLongMdct(c, worker_id);
            self.psy_model.prepareShortChannel(
                c,
                &self.workspace.mdct_spec[c],
                mdst,
                aux_long,
                short_offsets,
                policy.short_max_sfb,
            );
            const grp = psy.block_switch.groupShortWindows(
                &self.psy_model.short_band_energy[c],
                active_sfb,
                policy.effective_per_ch_bps,
            );
            self.workspace.ch_streams[c].scale_factor_grouping = grp.mask;
            return self.psy_model.finalizeShortChannel(
                c,
                grp,
                short_offsets,
                active_sfb,
                &self.workspace.thresholds[c],
            );
        } else {
            const tone: psy.block_switch.ToneInfo = .{
                .toneishness = self.block_switcher.curr_toneishness[c],
                .freq_hz = self.block_switcher.curr_tone_freq_hz[c],
            };
            return self.psy_model.analyzeLong(
                c,
                &self.workspace.mdct_spec[c],
                mdst,
                long_offsets,
                policy.long_max_sfb,
                tone,
                &self.workspace.thresholds[c],
            );
        }
    }

    fn fillPreTnsGroupedBandEnergies(
        self: *const Encoder,
        c: usize,
        is_short: bool,
        max_sfb: usize,
        wg: frame.WindowGroups,
        out_energy: *[frame.max_grouped_sfb]f32,
    ) void {
        if (!is_short) {
            @memcpy(out_energy[0..max_sfb], self.psy_model.last_long_mdct_energy[c][0..max_sfb]);
            return;
        }
        var win_base: usize = 0;
        for (wg.slice(), 0..) |g_len_u8, g| {
            const g_len: usize = g_len_u8;
            for (0..max_sfb) |b| {
                var sum: f32 = 0.0;
                for (0..g_len) |w| {
                    sum += self.psy_model.short_band_energy[c][win_base + w][b];
                }
                out_energy[g * max_sfb + b] = sum;
            }
            win_base += g_len;
        }
    }

    fn applyTnsAndAdjustThresholds(
        self: *Encoder,
        c: usize,
        seq: mdct.WindowSequence,
        long_offsets: []const u16,
        short_offsets: []const u16,
        max_sfb_u8: u8,
    ) void {
        const is_short = seq == .eight_short;
        const offsets = if (is_short) short_offsets else long_offsets;
        const max_sfb: usize = max_sfb_u8;
        if (max_sfb == 0) return;

        const tns_res = self.tns_state.applyTnsWithMode(
            &self.workspace.mdct_spec[c],
            seq,
            offsets,
            max_sfb_u8,
            self.cfg.sample_rate,
            self.cfg.fast,
            &self.workspace.ch_streams[c].tns,
        );
        if (!tns_res.active) return;

        const wg = self.workspace.ch_streams[c].windowGroups();
        var pre_energy: [frame.max_grouped_sfb]f32 = @splat(0.0);
        self.fillPreTnsGroupedBandEnergies(c, is_short, max_sfb, wg, &pre_energy);
        self.adjustThresholdsAfterTns(c, offsets, max_sfb, wg, &pre_energy);
    }

    fn applyTnsPairAndAdjustThresholds(
        self: *Encoder,
        left_ch: usize,
        right_ch: usize,
        seq: mdct.WindowSequence,
        long_offsets: []const u16,
        short_offsets: []const u16,
        max_sfb_u8: u8,
    ) void {
        const is_short = seq == .eight_short;
        const offsets = if (is_short) short_offsets else long_offsets;
        const max_sfb: usize = max_sfb_u8;
        if (max_sfb == 0) return;

        const res = self.tns_state.applyTnsPair(
            &self.workspace.mdct_spec[left_ch],
            &self.workspace.mdct_spec[right_ch],
            seq,
            offsets,
            max_sfb_u8,
            self.cfg.sample_rate,
            self.cfg.fast,
            &self.workspace.ch_streams[left_ch].tns,
            &self.workspace.ch_streams[right_ch].tns,
        );
        if (!res.left.active and !res.right.active) return;

        const wg = self.workspace.ch_streams[left_ch].windowGroups();
        if (res.left.active) {
            var pre_l: [frame.max_grouped_sfb]f32 = @splat(0.0);
            self.fillPreTnsGroupedBandEnergies(left_ch, is_short, max_sfb, wg, &pre_l);
            self.adjustThresholdsAfterTns(left_ch, offsets, max_sfb, wg, &pre_l);
        }
        if (res.right.active) {
            var pre_r: [frame.max_grouped_sfb]f32 = @splat(0.0);
            self.fillPreTnsGroupedBandEnergies(right_ch, is_short, max_sfb, wg, &pre_r);
            self.adjustThresholdsAfterTns(right_ch, offsets, max_sfb, wg, &pre_r);
        }
    }

    fn adjustThresholdsAfterTns(
        self: *Encoder,
        c: usize,
        offsets: []const u16,
        max_sfb: usize,
        wg: frame.WindowGroups,
        pre_energy: *const [frame.max_grouped_sfb]f32,
    ) void {
        var post_energy: [frame.max_grouped_sfb]f32 = @splat(0.0);
        computeGroupedBandEnergies(&self.workspace.mdct_spec[c], offsets, max_sfb, wg, &post_energy);

        // Scale masking thresholds by the local TNS FIR attenuation ratio (synthesis-gain
        // distortion weighting) so decoder IIR synthesis reconstructs quantization noise at
        // the original psychoacoustic level (up to 12 dB protection on strong transients).
        for (0..wg.count * max_sfb) |idx| {
            if (pre_energy[idx] > 1.0 and post_energy[idx] > 0.0) {
                const ratio = std.math.clamp(post_energy[idx] / pre_energy[idx], 0.0625, 1.5);
                self.workspace.thresholds[c][idx] *= ratio;
            }
        }
    }

    fn computeGroupedBandEnergies(
        spec: *const [1024]f32,
        offsets: []const u16,
        max_sfb: usize,
        wg: frame.WindowGroups,
        out_energy: *[frame.max_grouped_sfb]f32,
    ) void {
        var win_base: usize = 0;
        for (wg.slice(), 0..) |g_len_u8, g| {
            const g_len: usize = g_len_u8;
            for (0..max_sfb) |b| {
                const start: usize = offsets[b];
                const end: usize = offsets[b + 1];
                std.debug.assert((end - start) % 4 == 0);
                var e_v8: simd.F32x8 = @splat(0.0);
                var e_v4: simd.F32x4 = @splat(0.0);
                for (0..g_len) |w| {
                    const base = (win_base + w) * 128;
                    var k: usize = start;
                    while (k + 8 <= end) : (k += 8) {
                        const v: simd.F32x8 = spec[base + k ..][0..8].*;
                        e_v8 = simd.mulAdd(simd.F32x8, v, v, e_v8);
                    }
                    if (k + 4 <= end) {
                        const v: simd.F32x4 = spec[base + k ..][0..4].*;
                        e_v4 = simd.mulAdd(simd.F32x4, v, v, e_v4);
                    }
                }
                out_energy[g * max_sfb + b] = @reduce(.Add, e_v8) + @reduce(.Add, e_v4);
            }
            win_base += g_len;
        }
    }
};

test "streaming Encoder encodes real audio with zero hot-path allocations and exact gapless math" {
    const alloc = std.testing.allocator;
    var enc = try Encoder.init(alloc, .{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .cbr,
        .bitrate_bps = 128_000,
        .output_format = .adts,
    });
    defer enc.deinit();

    // Replace allocator with a FailingAllocator after init to prove zero hot-path allocations.
    var failing = std.testing.FailingAllocator.init(alloc, .{ .fail_index = 0 });
    const saved_alloc = enc.allocator;
    enc.allocator = failing.allocator();
    defer enc.allocator = saved_alloc;

    var pcm_chunk: [512 * 2]f32 = undefined;
    var pkt_buf: [2048]u8 = undefined;
    var total_pkts: u64 = 0;
    var total_bytes: usize = 0;

    // Push 4096 stereo frames of a dual-tone 440 Hz / 660 Hz sine signal.
    var sample_idx: usize = 0;
    var remaining_frames: usize = 4096;
    while (remaining_frames > 0) {
        const chunk: usize = @min(remaining_frames, @as(usize, 512));
        for (0..chunk) |f| {
            const t: f32 = @as(f32, @floatFromInt(sample_idx + f)) / 48000.0;
            pcm_chunk[f * 2] = 0.5 * @sin(2.0 * std.math.pi * 440.0 * t);
            pcm_chunk[f * 2 + 1] = 0.5 * @sin(2.0 * std.math.pi * 660.0 * t);
        }
        const accepted = try enc.pushInterleavedF32(pcm_chunk[0 .. chunk * 2]);
        sample_idx += accepted;
        remaining_frames -= accepted;

        while (true) {
            switch (try enc.pullPacket(&pkt_buf)) {
                .packet => |pkt| {
                    try std.testing.expect(pkt.bytes.len > adts.header_size);
                    try std.testing.expectEqual(@as(u8, 0xFF), pkt.bytes[0]);
                    total_pkts += 1;
                    total_bytes += pkt.bytes.len;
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
                try std.testing.expect(pkt.bytes.len > adts.header_size);
                total_pkts += 1;
                total_bytes += pkt.bytes.len;
            },
            .need_more_input => unreachable,
            .end_of_stream => break,
        }
    }

    const stats = try enc.finishStats();
    try std.testing.expectEqual(@as(u64, 4096), stats.total_input_samples);
    try std.testing.expectEqual(@as(u32, 2112), stats.encoder_delay_samples);
    try std.testing.expectEqual(total_pkts, stats.total_packets);
    // Non-trivial encoded audio payload (not empty silent packets).
    try std.testing.expect(total_bytes > 500);
    // Exact ISO/iTunes gapless identity: delay + input + padding == packets * frame_size
    try std.testing.expectEqual(
        stats.total_packets * 1024,
        @as(u64, stats.encoder_delay_samples) + stats.total_input_samples + @as(u64, stats.padding_samples),
    );
}

test "streaming Encoder handles transient short-block switches with zero hot-path allocations" {
    const alloc = std.testing.allocator;
    var enc = try Encoder.init(alloc, .{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .tvbr,
        .vbr_quality = 7.0,
        .output_format = .raw,
    });
    defer enc.deinit();

    var failing = std.testing.FailingAllocator.init(alloc, .{ .fail_index = 0 });
    const saved_alloc = enc.allocator;
    enc.allocator = failing.allocator();
    defer enc.allocator = saved_alloc;

    var pcm_chunk: [512 * 2]f32 = @splat(0.0);
    var pkt_buf: [2048]u8 = undefined;
    var saw_short = false;

    for (0..16) |blk| {
        @memset(&pcm_chunk, 0.0);
        if (blk == 6) {
            // Sharp high-frequency transient burst in the middle of the stream.
            for (0..32) |i| {
                const s: f32 = if (i % 2 == 0) 0.7 else -0.7;
                pcm_chunk[(128 + i) * 2] = s;
                pcm_chunk[(128 + i) * 2 + 1] = s;
            }
        }
        const accepted = try enc.pushInterleavedF32(&pcm_chunk);
        try std.testing.expectEqual(@as(usize, 512), accepted);

        while (true) {
            switch (try enc.pullPacket(&pkt_buf)) {
                .packet => |pkt| {
                    try std.testing.expect(pkt.bytes.len > 0);
                    if (enc.workspace.ch_streams[0].isShort()) {
                        saw_short = true;
                    }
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
                try std.testing.expect(pkt.bytes.len > 0);
                if (enc.workspace.ch_streams[0].isShort()) {
                    saw_short = true;
                }
            },
            .need_more_input => unreachable,
            .end_of_stream => break,
        }
    }

    try std.testing.expect(saw_short);
}

test "streaming Encoder sanitizes NaN, Inf, and extreme PCM without panicking" {
    const alloc = std.testing.allocator;
    var enc = try Encoder.init(alloc, .{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .tvbr,
        .vbr_quality = 5.0,
        .output_format = .raw,
    });
    defer enc.deinit();

    var failing = std.testing.FailingAllocator.init(alloc, .{ .fail_index = 0 });
    const saved_alloc = enc.allocator;
    enc.allocator = failing.allocator();
    defer enc.allocator = saved_alloc;

    var interleaved: [1024 * 2]f32 = undefined;
    const weird = [_]f32{
        std.math.nan(f32),
        std.math.inf(f32),
        -std.math.inf(f32),
        1.0e30,
        -1.0e30,
        0.25,
        -0.25,
        0.0,
    };
    for (0..interleaved.len) |i| {
        interleaved[i] = weird[i % weird.len];
    }

    var pkt_buf: [2048]u8 = undefined;
    var total_pkts: u64 = 0;

    for (0..2) |_| {
        const accepted = try enc.pushInterleavedF32(&interleaved);
        try std.testing.expectEqual(@as(usize, 1024), accepted);
        while (true) {
            switch (try enc.pullPacket(&pkt_buf)) {
                .packet => |pkt| {
                    try std.testing.expect(pkt.bytes.len > 0);
                    total_pkts += 1;
                },
                .need_more_input => break,
                .end_of_stream => unreachable,
            }
        }
    }

    // Also verify planar ingestion sanitization.
    var plane_l: [1024]f32 = undefined;
    var plane_r: [1024]f32 = undefined;
    for (0..1024) |i| {
        plane_l[i] = weird[(i * 3) % weird.len];
        plane_r[i] = weird[(i * 5 + 1) % weird.len];
    }
    const planes = [_][]const f32{ &plane_l, &plane_r };
    const accepted_planar = try enc.pushPlanarF32(&planes, 1024);
    try std.testing.expectEqual(@as(usize, 1024), accepted_planar);

    enc.flush();
    while (true) {
        switch (try enc.pullPacket(&pkt_buf)) {
            .packet => |pkt| {
                try std.testing.expect(pkt.bytes.len > 0);
                total_pkts += 1;
            },
            .need_more_input => unreachable,
            .end_of_stream => break,
        }
    }

    const stats = try enc.finishStats();
    try std.testing.expectEqual(@as(u64, 3072), stats.total_input_samples);
    try std.testing.expectEqual(total_pkts, stats.total_packets);
    try std.testing.expect(total_pkts > 0);
}

test "streaming Encoder enforces ISO LFE 12-line and ONLY_LONG limits on 5.1" {
    const alloc = std.testing.allocator;
    var enc = try Encoder.init(alloc, .{
        .sample_rate = 48000,
        .channels = 6,
        .channel_layout = .ch_5_1,
        .bitrate_mode = .tvbr,
        .vbr_quality = 7.0,
        .output_format = .raw,
    });
    defer enc.deinit();

    var failing = std.testing.FailingAllocator.init(alloc, .{ .fail_index = 0 });
    const saved_alloc = enc.allocator;
    enc.allocator = failing.allocator();
    defer enc.allocator = saved_alloc;

    var pkt_buf: [8192]u8 = undefined;
    try std.testing.expect(pkt_buf.len >= enc.streamInfo().max_packet_bytes);

    var pcm_chunk: [512 * 6]f32 = undefined;
    const lfe_ch: usize = 3;
    var saw_lfe_bass = false;
    var total_pkts: u64 = 0;

    for (0..8) |blk| {
        for (0..512) |f| {
            const sample_idx = blk * 512 + f;
            const t: f32 = @as(f32, @floatFromInt(sample_idx)) / 48000.0;
            for (0..6) |c| {
                pcm_chunk[f * 6 + c] = 0.25 * @sin(2.0 * std.math.pi * 440.0 * t);
            }
            // Drive LFE with both in-band 60 Hz bass and out-of-band 5 kHz + transient spikes.
            var lfe_s = 0.55 * @sin(2.0 * std.math.pi * 60.0 * t) +
                0.40 * @sin(2.0 * std.math.pi * 5000.0 * t);
            if (blk == 3 and f >= 128 and f < 160) {
                lfe_s += if (f % 2 == 0) 0.7 else -0.7;
            }
            pcm_chunk[f * 6 + lfe_ch] = lfe_s;
        }

        const accepted = try enc.pushInterleavedF32(&pcm_chunk);
        try std.testing.expectEqual(@as(usize, 512), accepted);

        while (true) {
            switch (try enc.pullPacket(&pkt_buf)) {
                .packet => |pkt| {
                    try std.testing.expect(pkt.bytes.len > 0);
                    total_pkts += 1;
                    const lfe_stream = &enc.workspace.ch_streams[lfe_ch];
                    try std.testing.expectEqual(mdct.WindowSequence.only_long, lfe_stream.window_sequence);
                    try std.testing.expectEqual(mdct.WindowShape.sine, lfe_stream.window_shape);
                    try std.testing.expect(!lfe_stream.tns.present);
                    try std.testing.expect(lfe_stream.max_sfb <= 3);
                    for (lfe_stream.quantized[0..12]) |q| {
                        if (q != 0) saw_lfe_bass = true;
                    }
                    for (lfe_stream.quantized[12..]) |q| {
                        try std.testing.expectEqual(@as(i16, 0), q);
                    }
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
                try std.testing.expect(pkt.bytes.len > 0);
                total_pkts += 1;
                const lfe_stream = &enc.workspace.ch_streams[lfe_ch];
                try std.testing.expectEqual(mdct.WindowSequence.only_long, lfe_stream.window_sequence);
                try std.testing.expectEqual(mdct.WindowShape.sine, lfe_stream.window_shape);
                try std.testing.expect(!lfe_stream.tns.present);
                try std.testing.expect(lfe_stream.max_sfb <= 3);
                for (lfe_stream.quantized[0..12]) |q| {
                    if (q != 0) saw_lfe_bass = true;
                }
                for (lfe_stream.quantized[12..]) |q| {
                    try std.testing.expectEqual(@as(i16, 0), q);
                }
            },
            .need_more_input => unreachable,
            .end_of_stream => break,
        }
    }

    try std.testing.expect(saw_lfe_bass);
    const stats = try enc.finishStats();
    try std.testing.expectEqual(total_pkts, stats.total_packets);
}

test "Encoder.pullPacket checks BufferTooSmall atomically without frame loss" {
    const alloc = std.testing.allocator;
    var enc = try Encoder.init(alloc, .{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .cbr,
        .bitrate_bps = 128_000,
        .output_format = .raw,
    });
    defer enc.deinit();

    var pcm: [1024 * 2]f32 = undefined;
    for (0..1024) |f| {
        const t: f32 = @as(f32, @floatFromInt(f)) / 48000.0;
        const s = 0.4 * @sin(2.0 * std.math.pi * 440.0 * t);
        pcm[f * 2] = s;
        pcm[f * 2 + 1] = s;
    }

    // Push two hops so a packet is immediately ready to pull.
    try std.testing.expectEqual(@as(usize, 1024), try enc.pushInterleavedF32(&pcm));
    try std.testing.expectEqual(@as(usize, 1024), try enc.pushInterleavedF32(&pcm));

    const max_pkt = enc.streamInfo().max_packet_bytes;
    var pkt_buf: [2048]u8 = undefined;
    try std.testing.expect(pkt_buf.len >= max_pkt);

    const before_head = enc.workspace.queue_head;
    const before_len = enc.workspace.queue_len;
    const before_emitted = enc.packets_emitted;

    // Undersized buffer must fail atomically without touching ring buffer or counters.
    try std.testing.expectError(error.BufferTooSmall, enc.pullPacket(pkt_buf[0 .. max_pkt - 1]));
    try std.testing.expectEqual(before_head, enc.workspace.queue_head);
    try std.testing.expectEqual(before_len, enc.workspace.queue_len);
    try std.testing.expectEqual(before_emitted, enc.packets_emitted);

    // Retrying with a properly sized buffer yields packet 0 cleanly.
    var total_pkts: u64 = 0;
    const first = try enc.pullPacket(&pkt_buf);
    switch (first) {
        .packet => |pkt| {
            try std.testing.expectEqual(@as(u64, 0), pkt.pts_samples);
            try std.testing.expect(pkt.bytes.len > 0);
            total_pkts += 1;
        },
        else => unreachable,
    }

    enc.flush();
    while (true) {
        switch (try enc.pullPacket(&pkt_buf)) {
            .packet => |pkt| {
                try std.testing.expect(pkt.bytes.len > 0);
                total_pkts += 1;
            },
            .need_more_input => unreachable,
            .end_of_stream => break,
        }
    }

    const stats = try enc.finishStats();
    try std.testing.expectEqual(@as(u64, 2048), stats.total_input_samples);
    try std.testing.expectEqual(total_pkts, stats.total_packets);
    try std.testing.expectEqual(
        stats.total_packets * 1024,
        @as(u64, stats.encoder_delay_samples) + stats.total_input_samples + @as(u64, stats.padding_samples),
    );
}

test "streaming Encoder emits CBR ID_FIL padding on quiet frames and clamps reservoir" {
    const alloc = std.testing.allocator;
    var enc = try Encoder.init(alloc, .{
        .sample_rate = 48000,
        .channels = 2,
        .bitrate_mode = .cbr,
        .bitrate_bps = 128_000,
        .output_format = .raw,
    });
    defer enc.deinit();

    var failing = std.testing.FailingAllocator.init(alloc, .{ .fail_index = 0 });
    const saved_alloc = enc.allocator;
    enc.allocator = failing.allocator();
    defer enc.allocator = saved_alloc;

    const silence: [1024 * 2]f32 = @splat(0.0);
    var pkt_buf: [2048]u8 = undefined;
    const max_pkt = enc.streamInfo().max_packet_bytes;
    var total_pkts: u64 = 0;
    var steady_state_padded_pkts: usize = 0;

    for (0..20) |_| {
        try std.testing.expectEqual(@as(usize, 1024), try enc.pushInterleavedF32(&silence));
        while (true) {
            switch (try enc.pullPacket(&pkt_buf)) {
                .packet => |pkt| {
                    try std.testing.expect(pkt.bytes.len <= max_pkt);
                    try std.testing.expect(
                        enc.rate_controller.reservoir_bits <= enc.rate_controller.max_reservoir_bits + 1e-6,
                    );
                    if (total_pkts >= 4) {
                        // 128 kbps @ 48 kHz = ~341.33 bytes/frame; steady silence must pad to target.
                        try std.testing.expect(pkt.bytes.len >= 330);
                        try std.testing.expect(pkt.bytes.len <= 350);
                        steady_state_padded_pkts += 1;
                    }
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
                try std.testing.expect(pkt.bytes.len <= max_pkt);
                try std.testing.expect(
                    enc.rate_controller.reservoir_bits <= enc.rate_controller.max_reservoir_bits + 1e-6,
                );
                if (total_pkts >= 4) {
                    try std.testing.expect(pkt.bytes.len >= 330);
                    try std.testing.expect(pkt.bytes.len <= 350);
                    steady_state_padded_pkts += 1;
                }
                total_pkts += 1;
            },
            .need_more_input => unreachable,
            .end_of_stream => break,
        }
    }

    try std.testing.expect(steady_state_padded_pkts >= 15);
}

test "multichannel threading matches single-threaded output bit-for-bit with zero hot-path allocations" {
    const alloc = std.testing.allocator;

    const Case = struct {
        cfg: config.Config,
        mt_threads: u8,
    };
    const cases = [_]Case{
        // Stereo with explicit 2 threads
        .{ .cfg = .{ .sample_rate = 48000, .channels = 2, .bitrate_mode = .tvbr, .vbr_quality = 7.0, .output_format = .adts }, .mt_threads = 2 },
        // 5.1 TVBR (auto)
        .{ .cfg = .{ .sample_rate = 48000, .channels = 6, .bitrate_mode = .tvbr, .vbr_quality = 7.0, .output_format = .raw }, .mt_threads = 0 },
        // 5.1 CBR low-rate (exercises PNS + Pass 2 fine curves + surround crosstalk + transients)
        .{ .cfg = .{ .sample_rate = 48000, .channels = 6, .bitrate_mode = .cbr, .bitrate_bps = 192_000, .output_format = .raw }, .mt_threads = 5 },
        // 7.1 TVBR (auto)
        .{ .cfg = .{ .sample_rate = 48000, .channels = 8, .bitrate_mode = .tvbr, .vbr_quality = 7.0, .output_format = .raw }, .mt_threads = 0 },
        // 5.1 fast mode
        .{ .cfg = .{ .sample_rate = 48000, .channels = 6, .bitrate_mode = .tvbr, .vbr_quality = 7.0, .fast = true, .output_format = .raw }, .mt_threads = 4 },
    };

    for (cases) |tc| {
        var cfg_st = tc.cfg;
        cfg_st.threads = 1;
        var cfg_mt = tc.cfg;
        cfg_mt.threads = tc.mt_threads;

        var enc_st = try Encoder.init(alloc, cfg_st);
        defer enc_st.deinit();
        var enc_mt = try Encoder.init(alloc, cfg_mt);
        defer enc_mt.deinit();

        // Verify zero hot-path allocations on the multi-threaded encoder.
        var failing = std.testing.FailingAllocator.init(alloc, .{ .fail_index = 0 });
        const saved_alloc = enc_mt.allocator;
        enc_mt.allocator = failing.allocator();
        defer enc_mt.allocator = saved_alloc;

        const ch: usize = tc.cfg.channels;
        const pcm = try alloc.alloc(f32, 1024 * ch);
        defer alloc.free(pcm);
        const pkt_st = try alloc.alloc(u8, enc_st.streamInfo().max_packet_bytes);
        defer alloc.free(pkt_st);
        const pkt_mt = try alloc.alloc(u8, enc_mt.streamInfo().max_packet_bytes);
        defer alloc.free(pkt_mt);

        var prng = std.Random.DefaultPrng.init(0xC0FFEE12 + ch);
        const rng = prng.random();
        var pkts_compared: usize = 0;

        for (0..24) |fi| {
            const transient = (fi == 8 or fi == 16);
            for (0..1024) |i| {
                const t: f32 = @as(f32, @floatFromInt(fi * 1024 + i)) / 48000.0;
                const env: f32 = if (transient and i >= 400 and i < 520) 3.0 else 1.0;
                const base = 0.16 * @sin(2.0 * std.math.pi * 440.0 * t) +
                    0.10 * @sin(2.0 * std.math.pi * 2400.0 * t) +
                    0.06 * @sin(2.0 * std.math.pi * 7800.0 * t);
                for (0..ch) |c| {
                    const noise = (rng.float(f32) * 2.0 - 1.0) * 0.08 * env;
                    const side = 0.05 * @cos(2.0 * std.math.pi * (330.0 + @as(f32, @floatFromInt(c)) * 123.0) * t);
                    pcm[i * ch + c] = std.math.clamp(base + side + noise, -0.95, 0.95);
                }
            }

            _ = try enc_st.pushInterleavedF32(pcm);
            _ = try enc_mt.pushInterleavedF32(pcm);

            while (true) {
                const r_st = try enc_st.pullPacket(pkt_st);
                const r_mt = try enc_mt.pullPacket(pkt_mt);
                try std.testing.expectEqual(std.meta.activeTag(r_st), std.meta.activeTag(r_mt));
                switch (r_st) {
                    .packet => |ps| {
                        const pm = r_mt.packet;
                        try std.testing.expectEqual(ps.pts_samples, pm.pts_samples);
                        try std.testing.expectEqualSlices(u8, ps.bytes, pm.bytes);
                        pkts_compared += 1;
                    },
                    .need_more_input => break,
                    .end_of_stream => unreachable,
                }
            }
        }

        enc_st.flush();
        enc_mt.flush();
        while (true) {
            const r_st = try enc_st.pullPacket(pkt_st);
            const r_mt = try enc_mt.pullPacket(pkt_mt);
            try std.testing.expectEqual(std.meta.activeTag(r_st), std.meta.activeTag(r_mt));
            switch (r_st) {
                .packet => |ps| {
                    const pm = r_mt.packet;
                    try std.testing.expectEqual(ps.pts_samples, pm.pts_samples);
                    try std.testing.expectEqualSlices(u8, ps.bytes, pm.bytes);
                    pkts_compared += 1;
                },
                .need_more_input => unreachable,
                .end_of_stream => break,
            }
        }
        try std.testing.expect(pkts_compared >= 24);
    }

    // Verify `Encoder.reset()` with an active ChannelPool reproduces bit-identical output.
    {
        var enc = try Encoder.init(alloc, .{
            .sample_rate = 48000,
            .channels = 6,
            .bitrate_mode = .tvbr,
            .vbr_quality = 7.0,
            .threads = 0,
        });
        defer enc.deinit();

        const pcm = try alloc.alloc(f32, 1024 * 6);
        defer alloc.free(pcm);
        for (0..1024) |i| {
            const t: f32 = @as(f32, @floatFromInt(i)) / 48000.0;
            for (0..6) |c| {
                pcm[i * 6 + c] = 0.25 * @sin(2.0 * std.math.pi * (300.0 + @as(f32, @floatFromInt(c)) * 180.0) * t);
            }
        }
        const pkt_buf = try alloc.alloc(u8, enc.streamInfo().max_packet_bytes);
        defer alloc.free(pkt_buf);

        var run1: std.ArrayList(u8) = .empty;
        defer run1.deinit(alloc);
        var run2: std.ArrayList(u8) = .empty;
        defer run2.deinit(alloc);

        inline for (.{ &run1, &run2 }) |dst| {
            for (0..6) |_| {
                _ = try enc.pushInterleavedF32(pcm);
                while (true) {
                    switch (try enc.pullPacket(pkt_buf)) {
                        .packet => |p| try dst.appendSlice(alloc, p.bytes),
                        .need_more_input => break,
                        .end_of_stream => unreachable,
                    }
                }
            }
            enc.flush();
            while (true) {
                switch (try enc.pullPacket(pkt_buf)) {
                    .packet => |p| try dst.appendSlice(alloc, p.bytes),
                    .need_more_input => unreachable,
                    .end_of_stream => break,
                }
            }
            enc.reset();
        }
        try std.testing.expect(run1.items.len > 0);
        try std.testing.expectEqualSlices(u8, run1.items, run2.items);
    }
}
