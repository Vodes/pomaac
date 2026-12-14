//! Slim CoreAudioToolbox compatibility facade (`CoreAudioToolbox.dll`) for `qaac`.
//! Delegates all AAC encoding strictly to `libpomaac` without introducing
//! Apple-specific abstractions into `src/core/`.

const std = @import("std");
const libpomaac = @import("libpomaac");
const t = @import("types.zig");

const alloc = std.heap.c_allocator;

const ConverterObject = struct {
    cfg: libpomaac.Config,
    encoder: ?libpomaac.Encoder = null,

    fn ensureEncoder(self: *ConverterObject) t.OSStatus {
        if (self.encoder != null) return t.noErr;
        self.encoder = libpomaac.Encoder.init(alloc, self.cfg) catch {
            return t.kAudioConverterErr_FormatNotSupported;
        };
        return t.noErr;
    }

    fn invalidateEncoder(self: *ConverterObject) void {
        if (self.encoder) |*enc| {
            enc.deinit();
            self.encoder = null;
        }
    }

    fn deinit(self: *ConverterObject) void {
        self.invalidateEncoder();
        alloc.destroy(self);
    }
};

const aac_lc_component_sentinel: usize = 0x504F_4D41; // 'POMA'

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

    const sample_rate: u32 = @intFromFloat(dst.mSampleRate);
    const channels: u8 = @intCast(@min(dst.mChannelsPerFrame, 255));
    const cfg: libpomaac.Config = .{
        .sample_rate = sample_rate,
        .channels = channels,
        .profile = .aac_lc,
        .bitrate_mode = .abr,
        .bitrate_bps = 128_000,
        .encoder_quality = .normal,
        .output_format = .raw,
    };
    _ = cfg.validate() catch return t.kAudioConverterErr_FormatNotSupported;

    const obj = alloc.create(ConverterObject) catch return t.kAudio_ParamError;
    obj.* = .{ .cfg = cfg };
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
    if (obj.encoder) |*enc| enc.reset();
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
            const val: *const u32 = @ptrCast(@alignCast(data));
            obj.cfg.bitrate_bps = val.*;
            obj.invalidateEncoder();
            return t.noErr;
        },
        t.kAudioConverterPropertyBitRateControlMode => {
            if (inPropertyDataSize < @sizeOf(u32)) return t.kAudio_ParamError;
            const val: *const u32 = @ptrCast(@alignCast(data));
            obj.cfg.bitrate_mode = switch (val.*) {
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
            const val: *const u32 = @ptrCast(@alignCast(data));
            if (val.* > 127) return t.kAudio_ParamError;
            obj.cfg.vbr_quality = @intCast(val.*);
            obj.invalidateEncoder();
            return t.noErr;
        },
        t.kAudioConverterCodecQuality => {
            if (inPropertyDataSize < @sizeOf(u32)) return t.kAudio_ParamError;
            const val: *const u32 = @ptrCast(@alignCast(data));
            if (val.* > 127) return t.kAudio_ParamError;
            obj.cfg.encoder_quality = if (val.* < 48)
                .fast
            else if (val.* < 80)
                .normal
            else
                .high;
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
            var tmp: [libpomaac.bitstream.asc.max_asc_bytes]u8 = undefined;
            const asc = obj.encoder.?.audioSpecificConfig(&tmp) catch return t.kAudio_ParamError;
            if (outSize) |s| s.* = @intCast(asc.len);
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

    const st = obj.ensureEncoder();
    if (st != t.noErr) return st;
    const enc = &obj.encoder.?;

    switch (inPropertyID) {
        t.kAudioConverterPrimeInfo => {
            if (size_ptr.* < @sizeOf(t.AudioConverterPrimeInfo)) return t.kAudio_ParamError;
            const out: *t.AudioConverterPrimeInfo = @ptrCast(@alignCast(dst));
            out.* = .{
                .leadingFrames = enc.streamInfo().encoder_delay_samples,
                .trailingFrames = 0,
            };
            size_ptr.* = @sizeOf(t.AudioConverterPrimeInfo);
            return t.noErr;
        },
        t.kAudioConverterPropertyMaximumOutputPacketSize => {
            if (size_ptr.* < @sizeOf(u32)) return t.kAudio_ParamError;
            const out: *u32 = @ptrCast(@alignCast(dst));
            out.* = enc.streamInfo().max_packet_bytes;
            size_ptr.* = @sizeOf(u32);
            return t.noErr;
        },
        t.kAudioConverterCompressionMagicCookie => {
            var tmp: [libpomaac.bitstream.asc.max_asc_bytes]u8 = undefined;
            const asc = enc.audioSpecificConfig(&tmp) catch return t.kAudio_ParamError;
            if (size_ptr.* < asc.len) return t.kAudio_ParamError;
            const out_bytes: [*]u8 = @ptrCast(dst);
            @memcpy(out_bytes[0..asc.len], asc);
            size_ptr.* = @intCast(asc.len);
            return t.noErr;
        },
        else => return t.kAudioConverterErr_PropertyNotSupported,
    }
}

pub export fn AudioConverterFillComplexBuffer(
    inAudioConverter: t.AudioConverterRef,
    _: ?t.AudioConverterComplexInputDataProc,
    _: ?*anyopaque,
    ioOutputDataPacketSize: ?*t.UInt32,
    _: ?*t.AudioBufferList,
    _: ?[*]t.AudioStreamPacketDescription,
) t.OSStatus {
    const obj = converterFromRef(inAudioConverter) orelse return t.kAudio_ParamError;
    const out_pkts = ioOutputDataPacketSize orelse return t.kAudio_ParamError;
    const st = obj.ensureEncoder();
    if (st != t.noErr) return st;
    // Full callback framing + PCM format conversion will be wired here when
    // the AAC-LC DSP pipeline is active; foundational skeleton cleanly reports EOF.
    out_pkts.* = 0;
    return t.noErr;
}

pub export fn ACMP4AACHighEfficiencyEncoderFactory(_: ?*const t.AudioComponentDescription) ?*anyopaque {
    // Reserved runtime lookup symbol for qaac HE-AAC probing; returns null until HE-AAC lands.
    return null;
}

test "slim CoreAudioToolbox facade delegates config, prime info, and ASC to libpomaac" {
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

    var cookie: [16]u8 = undefined;
    var cookie_sz: t.UInt32 = cookie.len;
    try std.testing.expectEqual(
        t.noErr,
        AudioConverterGetProperty(conv, t.kAudioConverterCompressionMagicCookie, &cookie_sz, &cookie),
    );
    try std.testing.expectEqualSlices(u8, &.{ 0x11, 0x90 }, cookie[0..cookie_sz]);
}
