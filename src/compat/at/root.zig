//! Slim CoreAudioToolbox compatibility facade (`CoreAudioToolbox.dll`) for `qaac`.
//! Delegates all AAC encoding strictly to `libpomaac` without introducing
//! Apple-specific abstractions into `src/core/`.

const std = @import("std");
const libpomaac = @import("libpomaac");
const t = @import("types.zig");

const alloc = std.heap.c_allocator;

const aac_lc_component_sentinel: usize = 0x504F_4D41; // 'POMA'
const aac_lc_instance_sentinel: usize = 0x504F_4D49; // 'POMI'
const registered_component_sentinel: usize = 0x504F_4D52; // 'POMR'

const supported_output_channel_layout_tags = [_]t.UInt32{
    t.kAudioChannelLayoutTag_Mono,
    t.kAudioChannelLayoutTag_Stereo,
    t.kAudioChannelLayoutTag_MPEG_3_0_B,
    t.kAudioChannelLayoutTag_MPEG_4_0_B,
    t.kAudioChannelLayoutTag_MPEG_5_0_D,
    t.kAudioChannelLayoutTag_MPEG_5_1_D,
    t.kAudioChannelLayoutTag_MPEG_7_1_B,
};

const supported_output_sample_rates = [_]t.AudioValueRange{
    .{ .mMinimum = 8000.0, .mMaximum = 8000.0 },
    .{ .mMinimum = 11025.0, .mMaximum = 11025.0 },
    .{ .mMinimum = 12000.0, .mMaximum = 12000.0 },
    .{ .mMinimum = 16000.0, .mMaximum = 16000.0 },
    .{ .mMinimum = 22050.0, .mMaximum = 22050.0 },
    .{ .mMinimum = 24000.0, .mMaximum = 24000.0 },
    .{ .mMinimum = 32000.0, .mMaximum = 32000.0 },
    .{ .mMinimum = 44100.0, .mMaximum = 44100.0 },
    .{ .mMinimum = 48000.0, .mMaximum = 48000.0 },
};

const MaxAudioBufferList = extern struct {
    mNumberBuffers: t.UInt32,
    mBuffers: [libpomaac.encoder.max_channels]t.AudioBuffer,
};

comptime {
    std.debug.assert(@offsetOf(MaxAudioBufferList, "mBuffers") == @offsetOf(t.AudioBufferList, "mBuffers"));
}

fn readValue(comptime T: type, ptr: *const anyopaque) T {
    var val: T = undefined;
    const src: [*]const u8 = @ptrCast(ptr);
    @memcpy(std.mem.asBytes(&val), src[0..@sizeOf(T)]);
    return val;
}

fn writeValue(comptime T: type, ptr: *anyopaque, val: T) void {
    const dst: [*]u8 = @ptrCast(ptr);
    @memcpy(dst[0..@sizeOf(T)], std.mem.asBytes(&val));
}

fn nearestSupportedSampleRate(rate: f64) u32 {
    var best: u32 = libpomaac.config.supported_lc_sample_rates[0];
    var best_diff: f64 = @abs(rate - @as(f64, @floatFromInt(best)));
    for (libpomaac.config.supported_lc_sample_rates[1..]) |cand| {
        const diff = @abs(rate - @as(f64, @floatFromInt(cand)));
        if (diff < best_diff) {
            best_diff = diff;
            best = cand;
        }
    }
    return best;
}

fn defaultBitrateForChannels(channels: u8) u32 {
    return if (channels <= 2) 128_000 else @as(u32, channels) * 64_000;
}

fn channelLayoutFromTag(tag: t.UInt32) ?libpomaac.ChannelLayout {
    return switch (tag) {
        t.kAudioChannelLayoutTag_Mono => .mono,
        t.kAudioChannelLayoutTag_Stereo => .stereo,
        t.kAudioChannelLayoutTag_MPEG_3_0_B => .ch_3_0,
        t.kAudioChannelLayoutTag_MPEG_4_0_B => .ch_4_0,
        t.kAudioChannelLayoutTag_MPEG_5_0_D => .ch_5_0,
        t.kAudioChannelLayoutTag_MPEG_5_1_D => .ch_5_1,
        t.kAudioChannelLayoutTag_MPEG_7_1_B, t.kAudioChannelLayoutTag_AAC_7_1_Rear => .ch_7_1_b,
        else => null,
    };
}

fn channelLayoutTagForConfig(cfg: libpomaac.Config) ?t.UInt32 {
    const resolved = if (cfg.channel_layout == .auto)
        libpomaac.ChannelLayout.defaultForChannels(cfg.channels) orelse return null
    else
        cfg.channel_layout;
    return switch (resolved) {
        .mono => t.kAudioChannelLayoutTag_Mono,
        .stereo => t.kAudioChannelLayoutTag_Stereo,
        .ch_3_0 => t.kAudioChannelLayoutTag_MPEG_3_0_B,
        .ch_4_0 => t.kAudioChannelLayoutTag_MPEG_4_0_B,
        .ch_5_0 => t.kAudioChannelLayoutTag_MPEG_5_0_D,
        .ch_5_1 => t.kAudioChannelLayoutTag_MPEG_5_1_D,
        .ch_7_1_b => t.kAudioChannelLayoutTag_MPEG_7_1_B,
        else => null,
    };
}

fn applicableBitrates(sample_rate: u32, channels: u8, out: *[32]t.AudioValueRange) usize {
    const ladder_1ch = [_]u32{
        8_000,   12_000,  16_000,  24_000,  32_000,  40_000,  48_000,
        56_000,  64_000,  72_000,  80_000,  96_000,  112_000, 128_000,
        144_000, 160_000, 192_000, 224_000, 256_000,
    };
    const ladder_2ch = [_]u32{
        16_000,  24_000,  32_000,  40_000,  48_000,  56_000,  64_000,
        72_000,  80_000,  96_000,  112_000, 128_000, 144_000, 160_000,
        192_000, 224_000, 256_000, 288_000, 320_000,
    };
    const ladder_3ch = [_]u32{
        32_000,  48_000,  64_000,  80_000,  96_000,  112_000, 128_000,
        144_000, 160_000, 192_000, 224_000, 256_000, 288_000, 320_000,
        384_000,
    };
    const ladder_4ch = [_]u32{
        48_000,  64_000,  80_000,  96_000,  112_000, 128_000, 144_000,
        160_000, 192_000, 224_000, 256_000, 288_000, 320_000, 384_000,
        448_000, 512_000,
    };
    const ladder_5ch = [_]u32{
        64_000,  80_000,  96_000,  112_000, 128_000, 144_000, 160_000,
        192_000, 224_000, 256_000, 288_000, 320_000, 384_000, 448_000,
        512_000, 576_000, 640_000,
    };
    const ladder_6ch = [_]u32{
        80_000,  96_000,  112_000, 128_000, 144_000, 160_000, 192_000,
        224_000, 256_000, 288_000, 320_000, 384_000, 448_000, 512_000,
        576_000, 640_000, 768_000,
    };
    const ladder_8ch = [_]u32{
        112_000, 128_000, 144_000, 160_000, 192_000, 224_000, 256_000,
        288_000, 320_000, 384_000, 448_000, 512_000, 576_000, 640_000,
        768_000, 896_000, 960_000,
    };

    const spec: struct { ladder: []const u32, floor_hi_sr: u32, ceil_hi_sr: u32 } = switch (channels) {
        1 => .{ .ladder = &ladder_1ch, .floor_hi_sr = 16_000, .ceil_hi_sr = 256_000 },
        2 => .{ .ladder = &ladder_2ch, .floor_hi_sr = 32_000, .ceil_hi_sr = 320_000 },
        3 => .{ .ladder = &ladder_3ch, .floor_hi_sr = 64_000, .ceil_hi_sr = 384_000 },
        4 => .{ .ladder = &ladder_4ch, .floor_hi_sr = 96_000, .ceil_hi_sr = 512_000 },
        5 => .{ .ladder = &ladder_5ch, .floor_hi_sr = 128_000, .ceil_hi_sr = 640_000 },
        6 => .{ .ladder = &ladder_6ch, .floor_hi_sr = 160_000, .ceil_hi_sr = 768_000 },
        8 => .{ .ladder = &ladder_8ch, .floor_hi_sr = 224_000, .ceil_hi_sr = 960_000 },
        else => .{ .ladder = &ladder_2ch, .floor_hi_sr = 32_000, .ceil_hi_sr = 320_000 },
    };

    // ISO/IEC 14496-3 max frame size is 6144 bits/ch -> 6 * sr * ch bps absolute ceiling.
    const iso_max_bps: u32 = @intCast(@min(
        @as(u64, 1_536_000),
        @as(u64, sample_rate) * 6 * @as(u64, @max(channels, 1)),
    ));
    const min_bps: u32 = if (sample_rate >= 32_000)
        spec.floor_hi_sr
    else
        @max(@as(u32, 8_000), @as(u32, @intCast((@as(u64, spec.floor_hi_sr) * @as(u64, sample_rate)) / 32_000)));
    const max_bps: u32 = @max(min_bps, @min(spec.ceil_hi_sr, iso_max_bps));

    var count: usize = 0;
    for (spec.ladder) |bps| {
        if (bps < min_bps or bps > max_bps) continue;
        if (bps < 8_000 or bps > 1_536_000) continue;
        if (count < out.len) {
            const bps_f: f64 = @floatFromInt(bps);
            out[count] = .{ .mMinimum = bps_f, .mMaximum = bps_f };
            count += 1;
        }
    }

    if (count == 0) {
        const fallback: f64 = @floatFromInt(std.math.clamp(max_bps, 8_000, 1_536_000));
        out[0] = .{ .mMinimum = fallback, .mMaximum = fallback };
        count = 1;
    }
    return count;
}

fn validateSourcePcmFormat(src: t.AudioStreamBasicDescription, channels: u8) bool {
    const is_float = (src.mFormatFlags & t.kAudioFormatFlagIsFloat) != 0;
    const is_non_interleaved = (src.mFormatFlags & t.kAudioFormatFlagIsNonInterleaved) != 0;
    const bits = src.mBitsPerChannel;

    if (is_float) {
        if (bits != 32 and bits != 64) return false;
    } else {
        if (bits != 8 and bits != 16 and bits != 24 and bits != 32) return false;
    }

    const min_stride: u32 = (bits + 7) / 8;
    if (src.mBytesPerFrame != 0) {
        if (is_non_interleaved) {
            if (src.mBytesPerFrame < min_stride) return false;
            if (bits == 24 and src.mBytesPerFrame != 3 and src.mBytesPerFrame != 4) return false;
            if (bits != 24 and src.mBytesPerFrame != min_stride) return false;
        } else {
            const ch_u32: u32 = channels;
            if (src.mBytesPerFrame % ch_u32 != 0) return false;
            const stride = src.mBytesPerFrame / ch_u32;
            if (stride < min_stride) return false;
            if (bits == 24 and stride != 3 and stride != 4) return false;
            if (bits != 24 and stride != min_stride) return false;
        }
    }
    return true;
}

fn readSampleF32(
    p: [*]const u8,
    bits: u32,
    stride: usize,
    is_float: bool,
    is_signed: bool,
    is_aligned_high: bool,
    endian: std.builtin.Endian,
    default_signed: bool,
) f32 {
    if (is_float) {
        return switch (bits) {
            32 => @bitCast(std.mem.readInt(u32, p[0..4], endian)),
            64 => @floatCast(@as(f64, @bitCast(std.mem.readInt(u64, p[0..8], endian)))),
            else => 0.0,
        };
    }
    return switch (bits) {
        8 => blk: {
            const b = p[0];
            if (is_signed) {
                break :blk @as(f32, @floatFromInt(@as(i8, @bitCast(b)))) * (1.0 / 128.0);
            }
            break :blk (@as(f32, @floatFromInt(b)) - 128.0) * (1.0 / 128.0);
        },
        16 => blk: {
            if (is_signed or default_signed) {
                const s = std.mem.readInt(i16, p[0..2], endian);
                break :blk @as(f32, @floatFromInt(s)) * (1.0 / 32768.0);
            }
            const u = std.mem.readInt(u16, p[0..2], endian);
            break :blk (@as(f32, @floatFromInt(u)) - 32768.0) * (1.0 / 32768.0);
        },
        24 => blk: {
            if (stride == 3) {
                const raw: u32 = switch (endian) {
                    .little => @as(u32, p[0]) | (@as(u32, p[1]) << 8) | (@as(u32, p[2]) << 16),
                    .big => (@as(u32, p[0]) << 16) | (@as(u32, p[1]) << 8) | @as(u32, p[2]),
                };
                const signed: i32 = @as(i32, @bitCast(raw << 8)) >> 8;
                break :blk @as(f32, @floatFromInt(signed)) * (1.0 / 8388608.0);
            }
            const raw_u32 = std.mem.readInt(u32, p[0..4], endian);
            if (is_aligned_high) {
                const signed: i32 = @bitCast(raw_u32);
                break :blk @as(f32, @floatFromInt(signed)) * (1.0 / 2147483648.0);
            }
            const signed: i32 = @as(i32, @bitCast(raw_u32 << 8)) >> 8;
            break :blk @as(f32, @floatFromInt(signed)) * (1.0 / 8388608.0);
        },
        32 => blk: {
            const v = std.mem.readInt(i32, p[0..4], endian);
            break :blk @as(f32, @floatFromInt(v)) * (1.0 / 2147483648.0);
        },
        else => 0.0,
    };
}

fn appleVbrQualityToPomaac(apple_q: u32) f32 {
    const q_f: f32 = @floatFromInt(@min(apple_q, 127));
    return if (q_f <= 91.0)
        q_f / 13.0
    else
        7.0 + (q_f - 91.0) / 12.0;
}

const ConverterObject = struct {
    src_asbd: t.AudioStreamBasicDescription,
    dst_asbd: t.AudioStreamBasicDescription,
    cfg: libpomaac.Config,
    apple_vbr_quality: u32 = 91,
    codec_quality: u32 = 64,
    encoder: ?libpomaac.Encoder = null,
    flushed: bool = false,
    trailing_frames: u32 = 0,

    /// Reusable scratch for unpushed / format-converted interleaved f32 PCM frames.
    pcm_buf: []f32 = &.{},
    pcm_head_frames: usize = 0,
    pcm_len_frames: usize = 0,

    /// Reusable scratch for pulling and optionally staging one encoded packet.
    pkt_scratch: []u8 = &.{},
    staged_pkt_len: usize = 0,

    fn ensureEncoder(self: *ConverterObject) t.OSStatus {
        if (self.encoder != null) return t.noErr;
        var enc = libpomaac.Encoder.init(alloc, self.cfg) catch {
            return t.kAudioConverterErr_FormatNotSupported;
        };
        const max_pkt: usize = enc.streamInfo().max_packet_bytes;
        if (self.pkt_scratch.len < max_pkt) {
            const new_scratch = alloc.alloc(u8, max_pkt) catch {
                enc.deinit();
                return t.kAudio_ParamError;
            };
            if (self.pkt_scratch.len > 0) alloc.free(self.pkt_scratch);
            self.pkt_scratch = new_scratch;
        }
        self.encoder = enc;
        self.flushed = false;
        self.trailing_frames = 0;
        self.pcm_head_frames = 0;
        self.pcm_len_frames = 0;
        self.staged_pkt_len = 0;
        return t.noErr;
    }

    fn invalidateEncoder(self: *ConverterObject) void {
        if (self.encoder) |*enc| {
            enc.deinit();
            self.encoder = null;
        }
        self.flushed = false;
        self.trailing_frames = 0;
        self.pcm_head_frames = 0;
        self.pcm_len_frames = 0;
        self.staged_pkt_len = 0;
    }

    fn resetState(self: *ConverterObject) void {
        if (self.encoder) |*enc| enc.reset();
        self.flushed = false;
        self.trailing_frames = 0;
        self.pcm_head_frames = 0;
        self.pcm_len_frames = 0;
        self.staged_pkt_len = 0;
    }

    fn deinit(self: *ConverterObject) void {
        self.invalidateEncoder();
        if (self.pcm_buf.len > 0) alloc.free(self.pcm_buf);
        if (self.pkt_scratch.len > 0) alloc.free(self.pkt_scratch);
        alloc.destroy(self);
    }

    fn ensurePcmScratch(self: *ConverterObject, needed_samples: usize) bool {
        if (self.pcm_buf.len >= needed_samples) return true;
        const target = @max(needed_samples, 1024 * @as(usize, self.cfg.channels));
        const new_buf = alloc.alloc(f32, target) catch return false;
        if (self.pcm_buf.len > 0) alloc.free(self.pcm_buf);
        self.pcm_buf = new_buf;
        return true;
    }

    fn markFlushed(self: *ConverterObject, enc: *libpomaac.Encoder) void {
        if (!self.flushed) {
            enc.flush();
            self.flushed = true;
            self.trailing_frames = if (enc.finishStats()) |fs| fs.padding_samples else |_| 0;
        }
    }

    fn drainPendingPcm(self: *ConverterObject, enc: *libpomaac.Encoder) !void {
        if (self.pcm_len_frames == 0) return;
        const ch: usize = self.cfg.channels;
        const start = self.pcm_head_frames * ch;
        const count = self.pcm_len_frames * ch;
        const accepted = try enc.pushInterleavedF32(self.pcm_buf[start .. start + count]);
        self.pcm_head_frames += accepted;
        self.pcm_len_frames -= accepted;
        if (self.pcm_len_frames == 0) self.pcm_head_frames = 0;
    }

    fn buildEsdsMagicCookie(
        self: *ConverterObject,
        out: *[37 + libpomaac.bitstream.asc.max_asc_bytes]u8,
    ) ![]const u8 {
        const enc = &self.encoder.?;
        var asc_buf: [libpomaac.bitstream.asc.max_asc_bytes]u8 = undefined;
        const asc = try enc.audioSpecificConfig(&asc_buf);
        const asc_len: usize = asc.len;
        const total_len: usize = 37 + asc_len;

        // ISO/IEC 14496-1 ES_Descriptor with 4-byte extended lengths.
        out[0] = 0x03;
        out[1] = 0x80;
        out[2] = 0x80;
        out[3] = 0x80;
        out[4] = @intCast(32 + asc_len);
        out[5] = 0x00;
        out[6] = 0x00;
        out[7] = 0x00;

        // DecoderConfigDescriptor
        out[8] = 0x04;
        out[9] = 0x80;
        out[10] = 0x80;
        out[11] = 0x80;
        out[12] = @intCast(18 + asc_len);
        out[13] = 0x40; // MPEG-4 Audio
        out[14] = 0x15; // Audio stream
        out[15] = 0x00; // bufferSizeDB = 6144 (0x001800)
        out[16] = 0x18;
        out[17] = 0x00;

        const max_bps: u32 = switch (self.cfg.bitrate_mode) {
            .tvbr => libpomaac.quant.rate_control.tvbrNominalPerChannelBps(self.cfg.sample_rate, self.cfg.vbr_quality) *
                @as(u32, self.cfg.channels),
            .cbr, .abr, .cvbr => self.cfg.bitrate_bps,
        };
        const avg_bps: u32 = if (self.cfg.bitrate_mode == .tvbr) 0 else self.cfg.bitrate_bps;
        std.mem.writeInt(u32, out[18..22], max_bps, .big);
        std.mem.writeInt(u32, out[22..26], avg_bps, .big);

        // DecoderSpecificInfo (AudioSpecificConfig)
        out[26] = 0x05;
        out[27] = 0x80;
        out[28] = 0x80;
        out[29] = 0x80;
        out[30] = @intCast(asc_len);
        @memcpy(out[31 .. 31 + asc_len], asc);

        // SLConfigDescriptor (predefined = 2 for MP4)
        const sl_off = 31 + asc_len;
        out[sl_off + 0] = 0x06;
        out[sl_off + 1] = 0x80;
        out[sl_off + 2] = 0x80;
        out[sl_off + 3] = 0x80;
        out[sl_off + 4] = 0x01;
        out[sl_off + 5] = 0x02;

        return out[0..total_len];
    }

    fn pullMoreInput(
        self: *ConverterObject,
        conv_ref: t.AudioConverterRef,
        input_proc: t.AudioConverterComplexInputDataProc,
        user_data: ?*anyopaque,
        enc: *libpomaac.Encoder,
    ) t.OSStatus {
        const ch: usize = self.cfg.channels;
        const flags = self.src_asbd.mFormatFlags;
        const is_float = (flags & t.kAudioFormatFlagIsFloat) != 0;
        const is_big_endian = (flags & t.kAudioFormatFlagIsBigEndian) != 0;
        const is_signed = (flags & t.kAudioFormatFlagIsSignedInteger) != 0;
        const is_aligned_high = (flags & t.kAudioFormatFlagIsAlignedHigh) != 0;
        const is_non_interleaved = (flags & t.kAudioFormatFlagIsNonInterleaved) != 0;
        const bits = self.src_asbd.mBitsPerChannel;
        const sample_stride: usize = if (self.src_asbd.mBytesPerFrame != 0)
            if (is_non_interleaved) self.src_asbd.mBytesPerFrame else self.src_asbd.mBytesPerFrame / ch
        else
            (bits + 7) / 8;

        var num_packets: t.UInt32 = 1024;
        var input_abl: MaxAudioBufferList = undefined;
        const num_bufs: u32 = if (is_non_interleaved) self.cfg.channels else 1;
        input_abl.mNumberBuffers = num_bufs;
        for (0..num_bufs) |i| {
            input_abl.mBuffers[i] = .{
                .mNumberChannels = if (is_non_interleaved) 1 else self.cfg.channels,
                .mDataByteSize = 0,
                .mData = null,
            };
        }

        const cb_status = input_proc(
            conv_ref,
            &num_packets,
            @ptrCast(&input_abl),
            null,
            user_data,
        );
        if (cb_status != t.noErr) return cb_status;

        if (num_packets == 0 or input_abl.mNumberBuffers == 0) {
            self.markFlushed(enc);
            return t.noErr;
        }

        if (is_non_interleaved) {
            if (input_abl.mNumberBuffers < ch) return t.kAudioConverterErr_InvalidInputSize;
            var frames: usize = num_packets;
            for (0..ch) |c| {
                const buf = input_abl.mBuffers[c];
                if (buf.mData == null or buf.mDataByteSize == 0) {
                    self.markFlushed(enc);
                    return t.noErr;
                }
                frames = @min(frames, @as(usize, buf.mDataByteSize) / sample_stride);
            }
            if (frames == 0) {
                self.markFlushed(enc);
                return t.noErr;
            }

            const total_samples = std.math.mul(usize, frames, ch) catch return t.kAudio_ParamError;
            if (!self.ensurePcmScratch(total_samples)) return t.kAudio_ParamError;

            const endian: std.builtin.Endian = if (is_big_endian) .big else .little;
            const default_signed = (flags == 0);
            for (0..ch) |c| {
                const src_bytes: [*]const u8 = @ptrCast(input_abl.mBuffers[c].mData.?);
                for (0..frames) |f| {
                    self.pcm_buf[f * ch + c] = readSampleF32(
                        src_bytes + f * sample_stride,
                        bits,
                        sample_stride,
                        is_float,
                        is_signed,
                        is_aligned_high,
                        endian,
                        default_signed,
                    );
                }
            }
            self.pcm_head_frames = 0;
            self.pcm_len_frames = frames;
            self.drainPendingPcm(enc) catch return t.kAudio_ParamError;
            return t.noErr;
        }

        // Interleaved PCM input.
        const buf0 = input_abl.mBuffers[0];
        if (buf0.mData == null or buf0.mDataByteSize == 0) {
            self.markFlushed(enc);
            return t.noErr;
        }
        const frame_bytes = sample_stride * ch;
        const frames = @min(@as(usize, num_packets), @as(usize, buf0.mDataByteSize) / frame_bytes);
        if (frames == 0) {
            self.markFlushed(enc);
            return t.noErr;
        }

        const total_samples = std.math.mul(usize, frames, ch) catch return t.kAudio_ParamError;
        const raw_ptr = buf0.mData.?;

        // Fast path: packed little-endian interleaved float32 with 4-byte alignment.
        if (is_float and !is_big_endian and bits == 32 and sample_stride == 4 and
            (@intFromPtr(raw_ptr) % @alignOf(f32)) == 0)
        {
            const f32_ptr: [*]const f32 = @ptrCast(@alignCast(raw_ptr));
            const accepted = enc.pushInterleavedF32(f32_ptr[0..total_samples]) catch return t.kAudio_ParamError;
            if (accepted < frames) {
                const rem_frames = frames - accepted;
                const rem_samples = rem_frames * ch;
                if (!self.ensurePcmScratch(rem_samples)) return t.kAudio_ParamError;
                @memcpy(self.pcm_buf[0..rem_samples], f32_ptr[accepted * ch .. total_samples]);
                self.pcm_head_frames = 0;
                self.pcm_len_frames = rem_frames;
            }
            return t.noErr;
        }

        // General conversion path (unaligned float32, float64, int8/16/24/32, big-endian).
        if (!self.ensurePcmScratch(total_samples)) return t.kAudio_ParamError;
        const src_bytes: [*]const u8 = @ptrCast(raw_ptr);
        const endian: std.builtin.Endian = if (is_big_endian) .big else .little;
        const default_signed = (flags == 0);
        for (0..total_samples) |i| {
            self.pcm_buf[i] = readSampleF32(
                src_bytes + i * sample_stride,
                bits,
                sample_stride,
                is_float,
                is_signed,
                is_aligned_high,
                endian,
                default_signed,
            );
        }
        self.pcm_head_frames = 0;
        self.pcm_len_frames = frames;
        self.drainPendingPcm(enc) catch return t.kAudio_ParamError;
        return t.noErr;
    }
};

fn converterFromRef(ref: t.AudioConverterRef) ?*ConverterObject {
    const ptr = ref orelse return null;
    return @ptrCast(@alignCast(ptr));
}

pub export fn AudioComponentCount(inDesc: ?*const t.AudioComponentDescription) t.UInt32 {
    const d = inDesc orelse return 1;
    if (d.componentType == 0 or d.componentType == t.kAudioEncoderComponentType) {
        if (d.componentSubType == 0 or d.componentSubType == t.kAudioFormatMPEG4AAC) {
            return 1;
        }
    }
    return 0;
}

pub export fn AudioComponentFindNext(
    inComponent: t.AudioComponent,
    inDesc: ?*const t.AudioComponentDescription,
) t.AudioComponent {
    if (inComponent != null) return null;
    if (AudioComponentCount(inDesc) == 0) return null;
    return @ptrFromInt(aac_lc_component_sentinel);
}

pub export fn AudioComponentGetVersion(inComponent: t.AudioComponent, outVersion: ?*t.UInt32) t.OSStatus {
    if (inComponent == null or outVersion == null) return t.kAudio_ParamError;
    outVersion.?.* = 0x0007_0A09; // 7.10.9 compatible version word
    return t.noErr;
}

pub export fn AudioComponentGetDescription(
    inComponent: t.AudioComponent,
    outDesc: ?*t.AudioComponentDescription,
) t.OSStatus {
    if (inComponent == null or outDesc == null) return t.kAudio_ParamError;
    outDesc.?.* = .{
        .componentType = t.kAudioEncoderComponentType,
        .componentSubType = t.kAudioFormatMPEG4AAC,
        .componentManufacturer = t.kAppleSoftwareAudioCodecManufacturer,
    };
    return t.noErr;
}

pub export fn AudioComponentInstanceNew(
    inComponent: t.AudioComponent,
    outInstance: ?*t.AudioComponentInstance,
) t.OSStatus {
    const out = outInstance orelse return t.kAudio_ParamError;
    out.* = null;
    const comp = inComponent orelse return t.kAudio_ParamError;
    if (@intFromPtr(comp) != aac_lc_component_sentinel) return t.kAudio_ParamError;
    out.* = @ptrFromInt(aac_lc_instance_sentinel);
    return t.noErr;
}

pub export fn AudioComponentInstanceDispose(inInstance: t.AudioComponentInstance) t.OSStatus {
    if (inInstance == null) return t.kAudio_ParamError;
    return t.noErr;
}

pub export fn AudioComponentRegister(
    inDesc: ?*const t.AudioComponentDescription,
    inName: ?*const anyopaque,
    inVersion: t.UInt32,
    inFactory: ?*const anyopaque,
) t.AudioComponent {
    // Safe stub: return a non-null sentinel without adding HE-AAC to AudioComponentFindNext
    // so `--he` is cleanly rejected until HE-AAC/SBR support lands.
    _ = inDesc;
    _ = inName;
    _ = inVersion;
    _ = inFactory;
    return @ptrFromInt(registered_component_sentinel);
}

pub export fn AudioCodecGetPropertyInfo(
    inCodec: t.AudioComponentInstance,
    inPropertyID: t.OSType,
    outSize: ?*t.UInt32,
    outWritable: ?*u8,
) t.OSStatus {
    if (inCodec == null) return t.kAudio_ParamError;
    if (outWritable) |w| w.* = 0;

    switch (inPropertyID) {
        t.kAudioCodecPropertyAvailableOutputChannelLayoutTags => {
            if (outSize) |s| s.* = @intCast(@sizeOf(@TypeOf(supported_output_channel_layout_tags)));
            return t.noErr;
        },
        t.kAudioCodecPropertyAvailableOutputSampleRates => {
            if (outSize) |s| s.* = @intCast(@sizeOf(@TypeOf(supported_output_sample_rates)));
            return t.noErr;
        },
        else => return t.kAudioCodecUnknownPropertyError,
    }
}

pub export fn AudioCodecGetProperty(
    inCodec: t.AudioComponentInstance,
    inPropertyID: t.OSType,
    ioPropertyDataSize: ?*t.UInt32,
    outPropertyData: ?*anyopaque,
) t.OSStatus {
    if (inCodec == null) return t.kAudio_ParamError;
    const size_ptr = ioPropertyDataSize orelse return t.kAudio_ParamError;
    const dst = outPropertyData orelse return t.kAudio_ParamError;

    switch (inPropertyID) {
        t.kAudioCodecPropertyAvailableOutputChannelLayoutTags => {
            const bytes = std.mem.sliceAsBytes(&supported_output_channel_layout_tags);
            if (size_ptr.* < bytes.len) return t.kAudio_ParamError;
            const dst_bytes: [*]u8 = @ptrCast(dst);
            @memcpy(dst_bytes[0..bytes.len], bytes);
            size_ptr.* = @intCast(bytes.len);
            return t.noErr;
        },
        t.kAudioCodecPropertyAvailableOutputSampleRates => {
            const bytes = std.mem.sliceAsBytes(&supported_output_sample_rates);
            if (size_ptr.* < bytes.len) return t.kAudio_ParamError;
            const dst_bytes: [*]u8 = @ptrCast(dst);
            @memcpy(dst_bytes[0..bytes.len], bytes);
            size_ptr.* = @intCast(bytes.len);
            return t.noErr;
        },
        else => return t.kAudioCodecUnknownPropertyError,
    }
}

pub export fn AudioFormatGetProperty(
    inPropertyID: t.OSType,
    inSpecifierSize: t.UInt32,
    inSpecifier: ?*const anyopaque,
    ioPropertyDataSize: ?*t.UInt32,
    outPropertyData: ?*anyopaque,
) t.OSStatus {
    const size_ptr = ioPropertyDataSize orelse return t.kAudio_ParamError;
    const dst = outPropertyData orelse return t.kAudio_ParamError;

    switch (inPropertyID) {
        t.kAudioFormatProperty_FormatIsExternallyFramed => {
            const spec = inSpecifier orelse return t.kAudio_ParamError;
            if (inSpecifierSize < @sizeOf(t.AudioStreamBasicDescription)) return t.kAudio_ParamError;
            if (size_ptr.* < @sizeOf(t.UInt32)) return t.kAudio_ParamError;

            const asbd = readValue(t.AudioStreamBasicDescription, spec);
            const externally_framed: t.UInt32 = switch (asbd.mFormatID) {
                t.kAudioFormatMPEG4AAC => 1,
                t.kAudioFormatLinearPCM => 0,
                else => return t.kAudioConverterErr_FormatNotSupported,
            };
            writeValue(t.UInt32, dst, externally_framed);
            size_ptr.* = @sizeOf(t.UInt32);
            return t.noErr;
        },
        else => return t.kAudioConverterErr_PropertyNotSupported,
    }
}

pub export fn AudioConverterNew(
    inSourceFormat: ?*const t.AudioStreamBasicDescription,
    inDestinationFormat: ?*const t.AudioStreamBasicDescription,
    outAudioConverter: ?*t.AudioConverterRef,
) t.OSStatus {
    const src = inSourceFormat orelse return t.kAudio_ParamError;
    const dst = inDestinationFormat orelse return t.kAudio_ParamError;
    const out = outAudioConverter orelse return t.kAudio_ParamError;
    out.* = null;

    if (src.mFormatID != t.kAudioFormatLinearPCM or dst.mFormatID != t.kAudioFormatMPEG4AAC) {
        return t.kAudioConverterErr_FormatNotSupported;
    }

    // Validate finite, non-negative sample rates before converting from float.
    if (!std.math.isFinite(src.mSampleRate) or src.mSampleRate <= 0.0 or src.mSampleRate > 1_000_000.0) {
        return t.kAudioConverterErr_FormatNotSupported;
    }
    if (!std.math.isFinite(dst.mSampleRate) or dst.mSampleRate < 0.0 or dst.mSampleRate > 1_000_000.0) {
        return t.kAudioConverterErr_FormatNotSupported;
    }

    const sample_rate: u32 = if (dst.mSampleRate == 0.0)
        nearestSupportedSampleRate(src.mSampleRate)
    else blk: {
        const rounded = @round(dst.mSampleRate);
        if (@abs(dst.mSampleRate - rounded) > 1e-6) return t.kAudioConverterErr_FormatNotSupported;
        break :blk @intFromFloat(rounded);
    };

    const dst_channels = if (dst.mChannelsPerFrame != 0) dst.mChannelsPerFrame else src.mChannelsPerFrame;
    if (dst_channels == 0 or dst_channels > libpomaac.encoder.max_channels) {
        return t.kAudioConverterErr_FormatNotSupported;
    }
    if (src.mChannelsPerFrame != dst_channels) {
        return t.kAudioConverterErr_FormatNotSupported;
    }
    const channels: u8 = @intCast(dst_channels);

    if (!validateSourcePcmFormat(src.*, channels)) {
        return t.kAudioConverterErr_FormatNotSupported;
    }

    const cfg: libpomaac.Config = .{
        .sample_rate = sample_rate,
        .channels = channels,
        .channel_layout = .auto,
        .profile = .aac_lc,
        .bitrate_mode = .abr,
        .bitrate_bps = defaultBitrateForChannels(channels),
        .vbr_quality = appleVbrQualityToPomaac(91),
        .fast = true,
        .output_format = .raw,
    };
    _ = cfg.validate() catch return t.kAudioConverterErr_FormatNotSupported;

    const resolved_dst: t.AudioStreamBasicDescription = .{
        .mSampleRate = @floatFromInt(sample_rate),
        .mFormatID = t.kAudioFormatMPEG4AAC,
        .mFormatFlags = dst.mFormatFlags,
        .mBytesPerPacket = 0,
        .mFramesPerPacket = 1024,
        .mBytesPerFrame = 0,
        .mChannelsPerFrame = channels,
        .mBitsPerChannel = 0,
        .mReserved = 0,
    };

    const obj = alloc.create(ConverterObject) catch return t.kAudio_ParamError;
    obj.* = .{
        .src_asbd = src.*,
        .dst_asbd = resolved_dst,
        .cfg = cfg,
    };
    out.* = @ptrCast(obj);
    return t.noErr;
}

pub export fn AudioConverterDispose(inAudioConverter: t.AudioConverterRef) t.OSStatus {
    const obj = converterFromRef(inAudioConverter) orelse return t.kAudio_ParamError;
    obj.deinit();
    return t.noErr;
}

pub export fn AudioConverterReset(inAudioConverter: t.AudioConverterRef) t.OSStatus {
    const obj = converterFromRef(inAudioConverter) orelse return t.kAudio_ParamError;
    obj.resetState();
    return t.noErr;
}

pub export fn AudioConverterSetProperty(
    inAudioConverter: t.AudioConverterRef,
    inPropertyID: t.OSType,
    inPropertyDataSize: t.UInt32,
    inPropertyData: ?*const anyopaque,
) t.OSStatus {
    const obj = converterFromRef(inAudioConverter) orelse return t.kAudio_ParamError;
    const data = inPropertyData orelse return t.kAudio_ParamError;

    switch (inPropertyID) {
        t.kAudioConverterPropertyBitRate => {
            if (inPropertyDataSize < @sizeOf(u32)) return t.kAudio_ParamError;
            const val = readValue(u32, data);
            if (val < 8_000 or val > 1_536_000) return t.kAudio_ParamError;
            obj.cfg.bitrate_bps = val;
            obj.invalidateEncoder();
            return t.noErr;
        },
        t.kAudioConverterPropertyBitRateControlMode => {
            if (inPropertyDataSize < @sizeOf(u32)) return t.kAudio_ParamError;
            const val = readValue(u32, data);
            obj.cfg.bitrate_mode = switch (val) {
                0 => .cbr,
                1 => .abr,
                2 => .cvbr,
                3 => .tvbr,
                else => return t.kAudio_ParamError,
            };
            obj.invalidateEncoder();
            return t.noErr;
        },
        t.kAudioConverterPropertySoundQualityForVBR => {
            if (inPropertyDataSize < @sizeOf(u32)) return t.kAudio_ParamError;
            const val = readValue(u32, data);
            if (val > 127) return t.kAudio_ParamError;
            obj.apple_vbr_quality = val;
            obj.cfg.vbr_quality = appleVbrQualityToPomaac(val);
            obj.invalidateEncoder();
            return t.noErr;
        },
        t.kAudioConverterCodecQuality => {
            if (inPropertyDataSize < @sizeOf(u32)) return t.kAudio_ParamError;
            const val = readValue(u32, data);
            if (val > 127) return t.kAudio_ParamError;
            obj.codec_quality = if (val < 48)
                32
            else if (val < 80)
                64
            else
                96;
            // q32 (-q 0) and q64 (-q 1) both route to our regular fast path; q96 (-q 2) uses max quality.
            obj.cfg.fast = obj.codec_quality < 80;
            obj.invalidateEncoder();
            return t.noErr;
        },
        t.kAudioConverterInputChannelLayout, t.kAudioConverterOutputChannelLayout => {
            if (inPropertyDataSize < @sizeOf(t.AudioChannelLayout)) return t.kAudio_ParamError;
            const tag = readValue(t.UInt32, data);
            const layout = channelLayoutFromTag(tag) orelse return t.kAudioConverterErr_FormatNotSupported;
            if (layout.channelCount().? != obj.cfg.channels) {
                return t.kAudioConverterErr_FormatNotSupported;
            }
            obj.cfg.channel_layout = layout;
            obj.invalidateEncoder();
            return t.noErr;
        },
        else => return t.kAudioConverterErr_PropertyNotSupported,
    }
}

pub export fn AudioConverterGetPropertyInfo(
    inAudioConverter: t.AudioConverterRef,
    inPropertyID: t.OSType,
    outSize: ?*t.UInt32,
    outWritable: ?*u8,
) t.OSStatus {
    const obj = converterFromRef(inAudioConverter) orelse return t.kAudio_ParamError;
    if (outWritable) |w| w.* = 0;

    switch (inPropertyID) {
        t.kAudioConverterPropertyBitRate,
        t.kAudioConverterPropertyBitRateControlMode,
        t.kAudioConverterPropertySoundQualityForVBR,
        t.kAudioConverterCodecQuality,
        => {
            if (outSize) |s| s.* = @sizeOf(u32);
            if (outWritable) |w| w.* = 1;
            return t.noErr;
        },
        t.kAudioConverterApplicableEncodeBitRates => {
            var tmp: [32]t.AudioValueRange = undefined;
            const count = applicableBitrates(obj.cfg.sample_rate, obj.cfg.channels, &tmp);
            if (outSize) |s| s.* = @intCast(count * @sizeOf(t.AudioValueRange));
            return t.noErr;
        },
        t.kAudioConverterCurrentInputStreamDescription,
        t.kAudioConverterCurrentOutputStreamDescription,
        => {
            if (outSize) |s| s.* = @sizeOf(t.AudioStreamBasicDescription);
            return t.noErr;
        },
        t.kAudioConverterInputChannelLayout,
        t.kAudioConverterOutputChannelLayout,
        => {
            if (outSize) |s| s.* = @sizeOf(t.AudioChannelLayout);
            if (outWritable) |w| w.* = 1;
            return t.noErr;
        },
        t.kAudioConverterPrimeInfo => {
            if (outSize) |s| s.* = @sizeOf(t.AudioConverterPrimeInfo);
            return t.noErr;
        },
        t.kAudioConverterPropertyMaximumOutputPacketSize => {
            if (outSize) |s| s.* = @sizeOf(u32);
            return t.noErr;
        },
        t.kAudioConverterCompressionMagicCookie => {
            const st = obj.ensureEncoder();
            if (st != t.noErr) return st;
            var tmp: [37 + libpomaac.bitstream.asc.max_asc_bytes]u8 = undefined;
            const cookie = obj.buildEsdsMagicCookie(&tmp) catch return t.kAudio_ParamError;
            if (outSize) |s| s.* = @intCast(cookie.len);
            return t.noErr;
        },
        else => return t.kAudioConverterErr_PropertyNotSupported,
    }
}

pub export fn AudioConverterGetProperty(
    inAudioConverter: t.AudioConverterRef,
    inPropertyID: t.OSType,
    ioPropertyDataSize: ?*t.UInt32,
    outPropertyData: ?*anyopaque,
) t.OSStatus {
    const obj = converterFromRef(inAudioConverter) orelse return t.kAudio_ParamError;
    const size_ptr = ioPropertyDataSize orelse return t.kAudio_ParamError;
    const dst = outPropertyData orelse return t.kAudio_ParamError;

    switch (inPropertyID) {
        t.kAudioConverterPropertyBitRate => {
            if (size_ptr.* < @sizeOf(u32)) return t.kAudio_ParamError;
            const bps: u32 = switch (obj.cfg.bitrate_mode) {
                .tvbr => libpomaac.quant.rate_control.tvbrNominalPerChannelBps(obj.cfg.sample_rate, obj.cfg.vbr_quality) *
                    @as(u32, obj.cfg.channels),
                .cbr, .abr, .cvbr => obj.cfg.bitrate_bps,
            };
            writeValue(u32, dst, bps);
            size_ptr.* = @sizeOf(u32);
            return t.noErr;
        },
        t.kAudioConverterPropertyBitRateControlMode => {
            if (size_ptr.* < @sizeOf(u32)) return t.kAudio_ParamError;
            writeValue(u32, dst, @as(u32, @backingInt(obj.cfg.bitrate_mode)));
            size_ptr.* = @sizeOf(u32);
            return t.noErr;
        },
        t.kAudioConverterPropertySoundQualityForVBR => {
            if (size_ptr.* < @sizeOf(u32)) return t.kAudio_ParamError;
            const val: u32 = if (obj.cfg.bitrate_mode == .tvbr) obj.apple_vbr_quality else 0xFFFF_FFFF;
            writeValue(u32, dst, val);
            size_ptr.* = @sizeOf(u32);
            return t.noErr;
        },
        t.kAudioConverterCodecQuality => {
            if (size_ptr.* < @sizeOf(u32)) return t.kAudio_ParamError;
            writeValue(u32, dst, obj.codec_quality);
            size_ptr.* = @sizeOf(u32);
            return t.noErr;
        },
        t.kAudioConverterApplicableEncodeBitRates => {
            var tmp: [32]t.AudioValueRange = undefined;
            const count = applicableBitrates(obj.cfg.sample_rate, obj.cfg.channels, &tmp);
            const bytes = std.mem.sliceAsBytes(tmp[0..count]);
            if (size_ptr.* < bytes.len) return t.kAudio_ParamError;
            const dst_bytes: [*]u8 = @ptrCast(dst);
            @memcpy(dst_bytes[0..bytes.len], bytes);
            size_ptr.* = @intCast(bytes.len);
            return t.noErr;
        },
        t.kAudioConverterCurrentInputStreamDescription => {
            if (size_ptr.* < @sizeOf(t.AudioStreamBasicDescription)) return t.kAudio_ParamError;
            writeValue(t.AudioStreamBasicDescription, dst, obj.src_asbd);
            size_ptr.* = @sizeOf(t.AudioStreamBasicDescription);
            return t.noErr;
        },
        t.kAudioConverterCurrentOutputStreamDescription => {
            if (size_ptr.* < @sizeOf(t.AudioStreamBasicDescription)) return t.kAudio_ParamError;
            writeValue(t.AudioStreamBasicDescription, dst, obj.dst_asbd);
            size_ptr.* = @sizeOf(t.AudioStreamBasicDescription);
            return t.noErr;
        },
        t.kAudioConverterInputChannelLayout, t.kAudioConverterOutputChannelLayout => {
            if (size_ptr.* < @sizeOf(t.AudioChannelLayout)) return t.kAudio_ParamError;
            const tag = channelLayoutTagForConfig(obj.cfg) orelse return t.kAudioConverterErr_FormatNotSupported;
            writeValue(t.AudioChannelLayout, dst, .{
                .mChannelLayoutTag = tag,
                .mChannelBitmap = 0,
                .mNumberChannelDescriptions = 0,
            });
            size_ptr.* = @sizeOf(t.AudioChannelLayout);
            return t.noErr;
        },
        t.kAudioConverterPrimeInfo => {
            if (size_ptr.* < @sizeOf(t.AudioConverterPrimeInfo)) return t.kAudio_ParamError;
            const st = obj.ensureEncoder();
            if (st != t.noErr) return st;
            writeValue(t.AudioConverterPrimeInfo, dst, .{
                .leadingFrames = obj.encoder.?.streamInfo().encoder_delay_samples,
                .trailingFrames = obj.trailing_frames,
            });
            size_ptr.* = @sizeOf(t.AudioConverterPrimeInfo);
            return t.noErr;
        },
        t.kAudioConverterPropertyMaximumOutputPacketSize => {
            if (size_ptr.* < @sizeOf(u32)) return t.kAudio_ParamError;
            const st = obj.ensureEncoder();
            if (st != t.noErr) return st;
            writeValue(u32, dst, obj.encoder.?.streamInfo().max_packet_bytes);
            size_ptr.* = @sizeOf(u32);
            return t.noErr;
        },
        t.kAudioConverterCompressionMagicCookie => {
            const st = obj.ensureEncoder();
            if (st != t.noErr) return st;
            var tmp: [37 + libpomaac.bitstream.asc.max_asc_bytes]u8 = undefined;
            const cookie = obj.buildEsdsMagicCookie(&tmp) catch return t.kAudio_ParamError;
            if (size_ptr.* < cookie.len) return t.kAudio_ParamError;
            const out_bytes: [*]u8 = @ptrCast(dst);
            @memcpy(out_bytes[0..cookie.len], cookie);
            size_ptr.* = @intCast(cookie.len);
            return t.noErr;
        },
        else => return t.kAudioConverterErr_PropertyNotSupported,
    }
}

pub export fn AudioConverterFillComplexBuffer(
    inAudioConverter: t.AudioConverterRef,
    inInputDataProc: ?t.AudioConverterComplexInputDataProc,
    inInputDataProcUserData: ?*anyopaque,
    ioOutputDataPacketSize: ?*t.UInt32,
    outOutputData: ?*t.AudioBufferList,
    outPacketDescription: ?[*]t.AudioStreamPacketDescription,
) t.OSStatus {
    const obj = converterFromRef(inAudioConverter) orelse return t.kAudio_ParamError;
    const io_pkts = ioOutputDataPacketSize orelse return t.kAudio_ParamError;
    const out_list = outOutputData orelse return t.kAudio_ParamError;

    if (out_list.mNumberBuffers == 0) {
        io_pkts.* = 0;
        return t.kAudio_ParamError;
    }

    const requested_pkts = io_pkts.*;
    if (requested_pkts == 0) {
        out_list.mBuffers[0].mDataByteSize = 0;
        return t.noErr;
    }

    const out_raw = out_list.mBuffers[0].mData orelse {
        io_pkts.* = 0;
        out_list.mBuffers[0].mDataByteSize = 0;
        return t.kAudio_ParamError;
    };
    const out_cap: usize = out_list.mBuffers[0].mDataByteSize;
    const out_ptr: [*]u8 = @ptrCast(out_raw);

    const st = obj.ensureEncoder();
    if (st != t.noErr) {
        io_pkts.* = 0;
        out_list.mBuffers[0].mDataByteSize = 0;
        return st;
    }
    const enc = &obj.encoder.?;

    var produced: u32 = 0;
    var total_written: usize = 0;

    while (produced < requested_pkts) {
        // 1. Emit any previously staged packet before pulling new output.
        if (obj.staged_pkt_len > 0) {
            const pkt_len = obj.staged_pkt_len;
            if (total_written + pkt_len > out_cap) {
                if (produced > 0) break;
                io_pkts.* = 0;
                out_list.mBuffers[0].mDataByteSize = 0;
                return t.kAudio_ParamError;
            }
            @memcpy(out_ptr[total_written .. total_written + pkt_len], obj.pkt_scratch[0..pkt_len]);
            if (outPacketDescription) |descs| {
                descs[produced] = .{
                    .mStartOffset = @intCast(total_written),
                    .mVariableFramesInPacket = 0,
                    .mDataByteSize = @intCast(pkt_len),
                };
            }
            total_written += pkt_len;
            produced += 1;
            obj.staged_pkt_len = 0;
            continue;
        }

        // 2. Push any pending converted PCM frames before attempting to pull.
        if (obj.pcm_len_frames > 0 and !obj.flushed) {
            obj.drainPendingPcm(enc) catch {
                io_pkts.* = produced;
                out_list.mBuffers[0].mDataByteSize = @intCast(total_written);
                return t.kAudio_ParamError;
            };
        }

        // 3. Pull the next AAC packet into the reusable scratch buffer.
        const pull = enc.pullPacket(obj.pkt_scratch) catch {
            io_pkts.* = produced;
            out_list.mBuffers[0].mDataByteSize = @intCast(total_written);
            return t.kAudio_ParamError;
        };

        switch (pull) {
            .packet => |pkt| {
                const pkt_len = pkt.bytes.len;
                if (total_written + pkt_len > out_cap) {
                    obj.staged_pkt_len = pkt_len;
                    if (produced > 0) break;
                    io_pkts.* = 0;
                    out_list.mBuffers[0].mDataByteSize = 0;
                    return t.kAudio_ParamError;
                }
                @memcpy(out_ptr[total_written .. total_written + pkt_len], pkt.bytes);
                if (outPacketDescription) |descs| {
                    descs[produced] = .{
                        .mStartOffset = @intCast(total_written),
                        .mVariableFramesInPacket = 0,
                        .mDataByteSize = @intCast(pkt_len),
                    };
                }
                total_written += pkt_len;
                produced += 1;
            },
            .end_of_stream => break,
            .need_more_input => {
                if (obj.pcm_len_frames > 0) continue;
                const input_proc = inInputDataProc orelse {
                    io_pkts.* = produced;
                    out_list.mBuffers[0].mDataByteSize = @intCast(total_written);
                    return t.kAudio_ParamError;
                };
                const cb_status = obj.pullMoreInput(inAudioConverter, input_proc, inInputDataProcUserData, enc);
                if (cb_status != t.noErr) {
                    io_pkts.* = produced;
                    out_list.mBuffers[0].mDataByteSize = @intCast(total_written);
                    return cb_status;
                }
            },
        }
    }

    io_pkts.* = produced;
    out_list.mBuffers[0].mDataByteSize = @intCast(total_written);
    return t.noErr;
}

pub export fn ACMP4AACHighEfficiencyEncoderFactory(_: ?*const t.AudioComponentDescription) ?*anyopaque {
    // Reserved runtime lookup symbol for qaac HE-AAC probing; returns null until HE-AAC lands.
    return null;
}

test "slim CoreAudioToolbox facade delegates config, prime info, and ES_Descriptor magic cookie" {
    const src_fmt: t.AudioStreamBasicDescription = .{
        .mSampleRate = 48000.0,
        .mFormatID = t.kAudioFormatLinearPCM,
        .mChannelsPerFrame = 2,
        .mBitsPerChannel = 32,
    };
    const dst_fmt: t.AudioStreamBasicDescription = .{
        .mSampleRate = 48000.0,
        .mFormatID = t.kAudioFormatMPEG4AAC,
        .mChannelsPerFrame = 2,
    };

    var conv: t.AudioConverterRef = null;
    try std.testing.expectEqual(t.noErr, AudioConverterNew(&src_fmt, &dst_fmt, &conv));
    defer _ = AudioConverterDispose(conv);

    var prime: t.AudioConverterPrimeInfo = .{};
    var prime_sz: t.UInt32 = @sizeOf(t.AudioConverterPrimeInfo);
    try std.testing.expectEqual(
        t.noErr,
        AudioConverterGetProperty(conv, t.kAudioConverterPrimeInfo, &prime_sz, &prime),
    );
    try std.testing.expectEqual(@as(t.UInt32, 2112), prime.leadingFrames);
    try std.testing.expectEqual(@as(t.UInt32, 0), prime.trailingFrames);

    var cookie_info_sz: t.UInt32 = 0;
    try std.testing.expectEqual(
        t.noErr,
        AudioConverterGetPropertyInfo(conv, t.kAudioConverterCompressionMagicCookie, &cookie_info_sz, null),
    );
    try std.testing.expectEqual(@as(t.UInt32, 39), cookie_info_sz);

    var cookie: [64]u8 = undefined;
    var cookie_sz: t.UInt32 = cookie.len;
    try std.testing.expectEqual(
        t.noErr,
        AudioConverterGetProperty(conv, t.kAudioConverterCompressionMagicCookie, &cookie_sz, &cookie),
    );
    try std.testing.expectEqual(@as(t.UInt32, 39), cookie_sz);
    try std.testing.expectEqualSlices(u8, &.{ 0x03, 0x80, 0x80, 0x80, 34 }, cookie[0..5]);
    try std.testing.expectEqualSlices(u8, &.{ 0x04, 0x80, 0x80, 0x80, 20 }, cookie[8..13]);
    try std.testing.expectEqualSlices(u8, &.{ 0x40, 0x15, 0x00, 0x18, 0x00 }, cookie[13..18]);
    try std.testing.expectEqualSlices(u8, &.{ 0x05, 0x80, 0x80, 0x80, 2 }, cookie[26..31]);
    try std.testing.expectEqualSlices(u8, &.{ 0x11, 0x90 }, cookie[31..33]);
    try std.testing.expectEqualSlices(u8, &.{ 0x06, 0x80, 0x80, 0x80, 0x01, 0x02 }, cookie[33..39]);
}

test "AudioCodecGetProperty, AudioFormatGetProperty, and AudioComponentInstance lifecycle" {
    const comp = AudioComponentFindNext(null, null) orelse return error.TestUnexpectedResult;
    var inst: t.AudioComponentInstance = null;
    try std.testing.expectEqual(t.noErr, AudioComponentInstanceNew(comp, &inst));
    try std.testing.expect(inst != null);
    defer _ = AudioComponentInstanceDispose(inst);

    // HE-AAC component registration stub returns non-null without exposing HE-AAC in FindNext.
    const he_desc: t.AudioComponentDescription = .{
        .componentType = t.kAudioEncoderComponentType,
        .componentSubType = t.kAudioFormatMPEG4AAC_HE,
        .componentManufacturer = t.kAppleSoftwareAudioCodecManufacturer,
    };
    try std.testing.expect(AudioComponentRegister(&he_desc, null, 0, null) != null);
    try std.testing.expectEqual(@as(t.AudioComponent, null), AudioComponentFindNext(null, &he_desc));

    // Available output channel layout tags ('aocl').
    var aocl_sz: t.UInt32 = 0;
    try std.testing.expectEqual(
        t.noErr,
        AudioCodecGetPropertyInfo(inst, t.kAudioCodecPropertyAvailableOutputChannelLayoutTags, &aocl_sz, null),
    );
    try std.testing.expectEqual(@as(t.UInt32, 7 * @sizeOf(t.UInt32)), aocl_sz);
    var tags: [7]t.UInt32 = undefined;
    try std.testing.expectEqual(
        t.noErr,
        AudioCodecGetProperty(inst, t.kAudioCodecPropertyAvailableOutputChannelLayoutTags, &aocl_sz, &tags),
    );
    try std.testing.expectEqual(t.kAudioChannelLayoutTag_Mono, tags[0]);
    try std.testing.expectEqual(t.kAudioChannelLayoutTag_MPEG_7_1_B, tags[6]);

    // Available output sample rates ('aosr').
    var aosr_sz: t.UInt32 = 0;
    try std.testing.expectEqual(
        t.noErr,
        AudioCodecGetPropertyInfo(inst, t.kAudioCodecPropertyAvailableOutputSampleRates, &aosr_sz, null),
    );
    try std.testing.expectEqual(@as(t.UInt32, 9 * @sizeOf(t.AudioValueRange)), aosr_sz);
    var rates: [9]t.AudioValueRange = undefined;
    try std.testing.expectEqual(
        t.noErr,
        AudioCodecGetProperty(inst, t.kAudioCodecPropertyAvailableOutputSampleRates, &aosr_sz, &rates),
    );
    try std.testing.expectEqual(@as(f64, 8000.0), rates[0].mMinimum);
    try std.testing.expectEqual(@as(f64, 48000.0), rates[8].mMaximum);

    // FormatIsExternallyFramed ('fexf').
    const aac_asbd: t.AudioStreamBasicDescription = .{ .mFormatID = t.kAudioFormatMPEG4AAC };
    const pcm_asbd: t.AudioStreamBasicDescription = .{ .mFormatID = t.kAudioFormatLinearPCM };
    var ext_val: t.UInt32 = 99;
    var ext_sz: t.UInt32 = @sizeOf(t.UInt32);
    try std.testing.expectEqual(
        t.noErr,
        AudioFormatGetProperty(t.kAudioFormatProperty_FormatIsExternallyFramed, @sizeOf(t.AudioStreamBasicDescription), &aac_asbd, &ext_sz, &ext_val),
    );
    try std.testing.expectEqual(@as(t.UInt32, 1), ext_val);

    ext_sz = @sizeOf(t.UInt32);
    try std.testing.expectEqual(
        t.noErr,
        AudioFormatGetProperty(t.kAudioFormatProperty_FormatIsExternallyFramed, @sizeOf(t.AudioStreamBasicDescription), &pcm_asbd, &ext_sz, &ext_val),
    );
    try std.testing.expectEqual(@as(t.UInt32, 0), ext_val);
}

test "AudioConverter auto sample rate, Set/Get properties, and channel layouts" {
    // dst.mSampleRate == 0.0 snaps src.mSampleRate (96 kHz -> 48 kHz) and rejects NaN.
    const src_nan: t.AudioStreamBasicDescription = .{
        .mSampleRate = std.math.nan(f64),
        .mFormatID = t.kAudioFormatLinearPCM,
        .mChannelsPerFrame = 2,
        .mBitsPerChannel = 32,
        .mFormatFlags = t.kAudioFormatFlagIsFloat,
    };
    const dst_auto: t.AudioStreamBasicDescription = .{
        .mSampleRate = 0.0,
        .mFormatID = t.kAudioFormatMPEG4AAC,
        .mChannelsPerFrame = 2,
    };
    var bad_conv: t.AudioConverterRef = null;
    try std.testing.expectEqual(t.kAudioConverterErr_FormatNotSupported, AudioConverterNew(&src_nan, &dst_auto, &bad_conv));
    try std.testing.expectEqual(@as(t.AudioConverterRef, null), bad_conv);

    const src_96k: t.AudioStreamBasicDescription = .{
        .mSampleRate = 96000.0,
        .mFormatID = t.kAudioFormatLinearPCM,
        .mFormatFlags = t.kAudioFormatFlagIsFloat | t.kAudioFormatFlagIsPacked,
        .mBytesPerPacket = 8,
        .mFramesPerPacket = 1,
        .mBytesPerFrame = 8,
        .mChannelsPerFrame = 2,
        .mBitsPerChannel = 32,
    };
    var conv: t.AudioConverterRef = null;
    try std.testing.expectEqual(t.noErr, AudioConverterNew(&src_96k, &dst_auto, &conv));
    defer _ = AudioConverterDispose(conv);

    // Current input & output stream descriptions ('acid' & 'acod').
    var got_in: t.AudioStreamBasicDescription = .{};
    var got_in_sz: t.UInt32 = @sizeOf(t.AudioStreamBasicDescription);
    try std.testing.expectEqual(t.noErr, AudioConverterGetProperty(conv, t.kAudioConverterCurrentInputStreamDescription, &got_in_sz, &got_in));
    try std.testing.expectEqual(@as(f64, 96000.0), got_in.mSampleRate);

    var got_out: t.AudioStreamBasicDescription = .{};
    var got_out_sz: t.UInt32 = @sizeOf(t.AudioStreamBasicDescription);
    try std.testing.expectEqual(t.noErr, AudioConverterGetProperty(conv, t.kAudioConverterCurrentOutputStreamDescription, &got_out_sz, &got_out));
    try std.testing.expectEqual(@as(f64, 48000.0), got_out.mSampleRate);
    try std.testing.expectEqual(@as(t.UInt32, 1024), got_out.mFramesPerPacket);

    // Default ABR mode -> vbrq reports 0xFFFFFFFF, cdqu reports 64, brat reports 128000.
    var u32_val: t.UInt32 = 0;
    var u32_sz: t.UInt32 = @sizeOf(t.UInt32);
    try std.testing.expectEqual(t.noErr, AudioConverterGetProperty(conv, t.kAudioConverterPropertyBitRateControlMode, &u32_sz, &u32_val));
    try std.testing.expectEqual(@as(t.UInt32, 1), u32_val);

    try std.testing.expectEqual(t.noErr, AudioConverterGetProperty(conv, t.kAudioConverterPropertySoundQualityForVBR, &u32_sz, &u32_val));
    try std.testing.expectEqual(@as(t.UInt32, 0xFFFF_FFFF), u32_val);

    try std.testing.expectEqual(t.noErr, AudioConverterGetProperty(conv, t.kAudioConverterCodecQuality, &u32_sz, &u32_val));
    try std.testing.expectEqual(@as(t.UInt32, 64), u32_val);

    try std.testing.expectEqual(t.noErr, AudioConverterGetProperty(conv, t.kAudioConverterPropertyBitRate, &u32_sz, &u32_val));
    try std.testing.expectEqual(@as(t.UInt32, 128_000), u32_val);

    // Switch to TVBR + high quality + vbrq=91.
    const tvbr_mode: t.UInt32 = 3;
    const vbr_q: t.UInt32 = 91;
    const high_q: t.UInt32 = 127;
    try std.testing.expectEqual(t.noErr, AudioConverterSetProperty(conv, t.kAudioConverterPropertyBitRateControlMode, 4, &tvbr_mode));
    try std.testing.expectEqual(t.noErr, AudioConverterSetProperty(conv, t.kAudioConverterPropertySoundQualityForVBR, 4, &vbr_q));
    try std.testing.expectEqual(t.noErr, AudioConverterSetProperty(conv, t.kAudioConverterCodecQuality, 4, &high_q));

    try std.testing.expectEqual(t.noErr, AudioConverterGetProperty(conv, t.kAudioConverterPropertySoundQualityForVBR, &u32_sz, &u32_val));
    try std.testing.expectEqual(@as(t.UInt32, 91), u32_val);
    try std.testing.expectEqual(@as(f32, 7.0), appleVbrQualityToPomaac(91));
    try std.testing.expectEqual(@as(f32, 10.0), appleVbrQualityToPomaac(127));
    for (0..128) |q_u| {
        const mapped = appleVbrQualityToPomaac(@intCast(q_u));
        const roundtrip = libpomaac.quant.rate_control.tvbrQualityToNormalized(mapped) * 127.0;
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(q_u)), roundtrip, 1e-4);
    }
    try std.testing.expectEqual(t.noErr, AudioConverterGetProperty(conv, t.kAudioConverterCodecQuality, &u32_sz, &u32_val));
    try std.testing.expectEqual(@as(t.UInt32, 96), u32_val);

    // In TVBR mode, 'brat' returns nominal TVBR rate and ES_Descriptor avgBitrate is 0.
    try std.testing.expectEqual(t.noErr, AudioConverterGetProperty(conv, t.kAudioConverterPropertyBitRate, &u32_sz, &u32_val));
    try std.testing.expect(u32_val >= 128_000);

    var cookie: [64]u8 = undefined;
    var cookie_sz: t.UInt32 = cookie.len;
    try std.testing.expectEqual(t.noErr, AudioConverterGetProperty(conv, t.kAudioConverterCompressionMagicCookie, &cookie_sz, &cookie));
    try std.testing.expectEqual(@as(u32, 0), std.mem.readInt(u32, cookie[22..26], .big));

    // Applicable encode bitrates ('aebr') are strictly ascending.
    var aebr_sz: t.UInt32 = 0;
    try std.testing.expectEqual(t.noErr, AudioConverterGetPropertyInfo(conv, t.kAudioConverterApplicableEncodeBitRates, &aebr_sz, null));
    try std.testing.expect(aebr_sz >= @sizeOf(t.AudioValueRange));
    var aebr: [32]t.AudioValueRange = undefined;
    try std.testing.expectEqual(t.noErr, AudioConverterGetProperty(conv, t.kAudioConverterApplicableEncodeBitRates, &aebr_sz, &aebr));
    const n_rates = aebr_sz / @sizeOf(t.AudioValueRange);
    for (1..n_rates) |i| {
        try std.testing.expect(aebr[i].mMinimum > aebr[i - 1].mMinimum);
    }

    // Channel layout Get/Set ('icl ' & 'ocl '), including 7.1 rear remapping.
    var acl: t.AudioChannelLayout = .{};
    var acl_sz: t.UInt32 = @sizeOf(t.AudioChannelLayout);
    try std.testing.expectEqual(t.noErr, AudioConverterGetProperty(conv, t.kAudioConverterOutputChannelLayout, &acl_sz, &acl));
    try std.testing.expectEqual(t.kAudioChannelLayoutTag_Stereo, acl.mChannelLayoutTag);
    try std.testing.expectEqual(t.noErr, AudioConverterSetProperty(conv, t.kAudioConverterInputChannelLayout, acl_sz, &acl));

    const src_71: t.AudioStreamBasicDescription = .{
        .mSampleRate = 48000.0,
        .mFormatID = t.kAudioFormatLinearPCM,
        .mFormatFlags = t.kAudioFormatFlagIsFloat,
        .mChannelsPerFrame = 8,
        .mBitsPerChannel = 32,
    };
    const dst_71: t.AudioStreamBasicDescription = .{
        .mSampleRate = 48000.0,
        .mFormatID = t.kAudioFormatMPEG4AAC,
        .mChannelsPerFrame = 8,
    };
    var conv71: t.AudioConverterRef = null;
    try std.testing.expectEqual(t.noErr, AudioConverterNew(&src_71, &dst_71, &conv71));
    defer _ = AudioConverterDispose(conv71);
    const rear71_layout: t.AudioChannelLayout = .{ .mChannelLayoutTag = t.kAudioChannelLayoutTag_AAC_7_1_Rear };
    try std.testing.expectEqual(t.noErr, AudioConverterSetProperty(conv71, t.kAudioConverterInputChannelLayout, @sizeOf(t.AudioChannelLayout), &rear71_layout));
    try std.testing.expectEqual(t.noErr, AudioConverterGetProperty(conv71, t.kAudioConverterOutputChannelLayout, &acl_sz, &acl));
    try std.testing.expectEqual(t.kAudioChannelLayoutTag_MPEG_7_1_B, acl.mChannelLayoutTag);
}

test "AudioConverterFillComplexBuffer encodes float32 and int16 streams with exact PrimeInfo trailingFrames" {
    const F32Feed = struct {
        samples: []const f32,
        channels: usize,
        pos_frames: usize = 0,

        fn callback(
            _: t.AudioConverterRef,
            io_pkts: *t.UInt32,
            io_data: *t.AudioBufferList,
            _: ?*?*t.AudioStreamPacketDescription,
            user_data: ?*anyopaque,
        ) callconv(.c) t.OSStatus {
            const self: *@This() = @ptrCast(@alignCast(user_data.?));
            const total_frames = self.samples.len / self.channels;
            if (self.pos_frames >= total_frames) {
                io_pkts.* = 0;
                io_data.mBuffers[0].mData = null;
                io_data.mBuffers[0].mDataByteSize = 0;
                return t.noErr;
            }
            const chunk = @min(@as(usize, io_pkts.*), total_frames - self.pos_frames);
            const slice = self.samples[self.pos_frames * self.channels .. (self.pos_frames + chunk) * self.channels];
            self.pos_frames += chunk;
            io_pkts.* = @intCast(chunk);
            io_data.mBuffers[0].mNumberChannels = @intCast(self.channels);
            io_data.mBuffers[0].mData = @ptrCast(@constCast(slice.ptr));
            io_data.mBuffers[0].mDataByteSize = @intCast(slice.len * @sizeOf(f32));
            return t.noErr;
        }
    };

    const I16Feed = struct {
        samples: []const i16,
        channels: usize,
        pos_frames: usize = 0,

        fn callback(
            _: t.AudioConverterRef,
            io_pkts: *t.UInt32,
            io_data: *t.AudioBufferList,
            _: ?*?*t.AudioStreamPacketDescription,
            user_data: ?*anyopaque,
        ) callconv(.c) t.OSStatus {
            const self: *@This() = @ptrCast(@alignCast(user_data.?));
            const total_frames = self.samples.len / self.channels;
            if (self.pos_frames >= total_frames) {
                io_pkts.* = 0;
                io_data.mBuffers[0].mData = null;
                io_data.mBuffers[0].mDataByteSize = 0;
                return t.noErr;
            }
            const chunk = @min(@as(usize, io_pkts.*), total_frames - self.pos_frames);
            const slice = self.samples[self.pos_frames * self.channels .. (self.pos_frames + chunk) * self.channels];
            self.pos_frames += chunk;
            io_pkts.* = @intCast(chunk);
            io_data.mBuffers[0].mNumberChannels = @intCast(self.channels);
            io_data.mBuffers[0].mData = @ptrCast(@constCast(slice.ptr));
            io_data.mBuffers[0].mDataByteSize = @intCast(slice.len * @sizeOf(i16));
            return t.noErr;
        }
    };

    // 4500 frames @ 48 kHz stereo:
    // total_with_delay = 2112 + 4500 = 6612 -> ceil(6612/1024) = 7 packets (7168 samples) -> trailing = 7168 - 6612 = 556.
    const total_frames: usize = 4500;
    const ch: usize = 2;
    var f32_pcm: [total_frames * ch]f32 = undefined;
    var i16_pcm: [total_frames * ch]i16 = undefined;
    for (0..total_frames) |f| {
        const phase = 2.0 * std.math.pi * 440.0 * @as(f32, @floatFromInt(f)) / 48000.0;
        const v = 0.4 * @sin(phase);
        f32_pcm[f * 2 + 0] = v;
        f32_pcm[f * 2 + 1] = -v;
        i16_pcm[f * 2 + 0] = @intFromFloat(@round(v * 32767.0));
        i16_pcm[f * 2 + 1] = @intFromFloat(@round(-v * 32767.0));
    }

    // 1) Float32 interleaved encode.
    {
        const src_f32: t.AudioStreamBasicDescription = .{
            .mSampleRate = 48000.0,
            .mFormatID = t.kAudioFormatLinearPCM,
            .mFormatFlags = t.kAudioFormatFlagIsFloat | t.kAudioFormatFlagIsPacked,
            .mBytesPerPacket = 8,
            .mFramesPerPacket = 1,
            .mBytesPerFrame = 8,
            .mChannelsPerFrame = 2,
            .mBitsPerChannel = 32,
        };
        const dst_aac: t.AudioStreamBasicDescription = .{
            .mSampleRate = 48000.0,
            .mFormatID = t.kAudioFormatMPEG4AAC,
            .mChannelsPerFrame = 2,
        };
        var conv: t.AudioConverterRef = null;
        try std.testing.expectEqual(t.noErr, AudioConverterNew(&src_f32, &dst_aac, &conv));
        defer _ = AudioConverterDispose(conv);

        var feed: F32Feed = .{ .samples = &f32_pcm, .channels = ch };
        var pkt_buf: [4096]u8 = undefined;
        var pkt_count: usize = 0;
        var total_bytes: usize = 0;

        while (true) {
            var n_pkts: t.UInt32 = 1;
            var out_abl: t.AudioBufferList = .{
                .mNumberBuffers = 1,
                .mBuffers = .{.{
                    .mNumberChannels = 2,
                    .mDataByteSize = pkt_buf.len,
                    .mData = &pkt_buf,
                }},
            };
            var desc: [1]t.AudioStreamPacketDescription = undefined;
            try std.testing.expectEqual(
                t.noErr,
                AudioConverterFillComplexBuffer(conv, &F32Feed.callback, &feed, &n_pkts, &out_abl, &desc),
            );
            if (n_pkts == 0) break;
            try std.testing.expectEqual(@as(t.UInt32, 1), n_pkts);
            try std.testing.expect(desc[0].mDataByteSize > 0);
            try std.testing.expectEqual(desc[0].mDataByteSize, out_abl.mBuffers[0].mDataByteSize);
            pkt_count += 1;
            total_bytes += desc[0].mDataByteSize;
        }
        try std.testing.expectEqual(@as(usize, 7), pkt_count);
        try std.testing.expect(total_bytes > 0);

        var prime: t.AudioConverterPrimeInfo = .{};
        var prime_sz: t.UInt32 = @sizeOf(t.AudioConverterPrimeInfo);
        try std.testing.expectEqual(t.noErr, AudioConverterGetProperty(conv, t.kAudioConverterPrimeInfo, &prime_sz, &prime));
        try std.testing.expectEqual(@as(t.UInt32, 2112), prime.leadingFrames);
        try std.testing.expectEqual(@as(t.UInt32, 556), prime.trailingFrames);
    }

    // 2) Signed int16 interleaved encode.
    {
        const src_i16: t.AudioStreamBasicDescription = .{
            .mSampleRate = 48000.0,
            .mFormatID = t.kAudioFormatLinearPCM,
            .mFormatFlags = t.kAudioFormatFlagIsSignedInteger | t.kAudioFormatFlagIsPacked,
            .mBytesPerPacket = 4,
            .mFramesPerPacket = 1,
            .mBytesPerFrame = 4,
            .mChannelsPerFrame = 2,
            .mBitsPerChannel = 16,
        };
        const dst_aac: t.AudioStreamBasicDescription = .{
            .mSampleRate = 48000.0,
            .mFormatID = t.kAudioFormatMPEG4AAC,
            .mChannelsPerFrame = 2,
        };
        var conv: t.AudioConverterRef = null;
        try std.testing.expectEqual(t.noErr, AudioConverterNew(&src_i16, &dst_aac, &conv));
        defer _ = AudioConverterDispose(conv);

        var feed: I16Feed = .{ .samples = &i16_pcm, .channels = ch };
        var pkt_buf: [8192]u8 = undefined;
        var pkt_count: usize = 0;

        while (true) {
            var n_pkts: t.UInt32 = 2;
            var out_abl: t.AudioBufferList = .{
                .mNumberBuffers = 1,
                .mBuffers = .{.{
                    .mNumberChannels = 2,
                    .mDataByteSize = pkt_buf.len,
                    .mData = &pkt_buf,
                }},
            };
            var descs: [2]t.AudioStreamPacketDescription = undefined;
            try std.testing.expectEqual(
                t.noErr,
                AudioConverterFillComplexBuffer(conv, &I16Feed.callback, &feed, &n_pkts, &out_abl, &descs),
            );
            if (n_pkts == 0) break;
            for (0..n_pkts) |i| {
                try std.testing.expect(descs[i].mDataByteSize > 0);
            }
            pkt_count += n_pkts;
        }
        try std.testing.expectEqual(@as(usize, 7), pkt_count);

        var prime: t.AudioConverterPrimeInfo = .{};
        var prime_sz: t.UInt32 = @sizeOf(t.AudioConverterPrimeInfo);
        try std.testing.expectEqual(t.noErr, AudioConverterGetProperty(conv, t.kAudioConverterPrimeInfo, &prime_sz, &prime));
        try std.testing.expectEqual(@as(t.UInt32, 2112), prime.leadingFrames);
        try std.testing.expectEqual(@as(t.UInt32, 556), prime.trailingFrames);

        // Reset clears trailingFrames back to 0.
        try std.testing.expectEqual(t.noErr, AudioConverterReset(conv));
        try std.testing.expectEqual(t.noErr, AudioConverterGetProperty(conv, t.kAudioConverterPrimeInfo, &prime_sz, &prime));
        try std.testing.expectEqual(@as(t.UInt32, 0), prime.trailingFrames);
    }
}
