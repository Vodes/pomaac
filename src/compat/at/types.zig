//! Minimal Apple CoreAudio / AudioToolbox ABI structures used strictly inside
//! `src/compat/at/`. Never imported by `libpomaac` (`src/core/`).

const std = @import("std");

pub const OSStatus = i32;
pub const OSType = u32;
pub const UInt32 = u32;
pub const SInt32 = i32;
pub const Float64 = f64;

pub const noErr: OSStatus = 0;
pub const kAudio_ParamError: OSStatus = -50;
pub const kAudio_UnimplementedError: OSStatus = -4;
pub const kAudioConverterErr_FormatNotSupported: OSStatus = @bitCast(fourcc("fmt?"));
pub const kAudioConverterErr_PropertyNotSupported: OSStatus = @bitCast(fourcc("prop"));
pub const kAudioConverterErr_InvalidInputSize: OSStatus = @bitCast(fourcc("insz"));
pub const kAudioCodecUnknownPropertyError: OSStatus = @bitCast(fourcc("who?"));

pub fn fourcc(comptime s: *const [4]u8) OSType {
    return (@as(u32, s[0]) << 24) |
        (@as(u32, s[1]) << 16) |
        (@as(u32, s[2]) << 8) |
        @as(u32, s[3]);
}

pub const kAudioFormatLinearPCM: OSType = fourcc("lpcm");
pub const kAudioFormatMPEG4AAC: OSType = fourcc("aac ");
pub const kAudioFormatMPEG4AAC_HE: OSType = fourcc("aach");
pub const kAudioEncoderComponentType: OSType = fourcc("aenc");
pub const kAppleSoftwareAudioCodecManufacturer: OSType = fourcc("appl");

// Linear PCM mFormatFlags
pub const kAudioFormatFlagIsFloat: UInt32 = 1 << 0;
pub const kAudioFormatFlagIsBigEndian: UInt32 = 1 << 1;
pub const kAudioFormatFlagIsSignedInteger: UInt32 = 1 << 2;
pub const kAudioFormatFlagIsPacked: UInt32 = 1 << 3;
pub const kAudioFormatFlagIsAlignedHigh: UInt32 = 1 << 4;
pub const kAudioFormatFlagIsNonInterleaved: UInt32 = 1 << 5;

// AudioCodec property IDs queried by qaac
pub const kAudioCodecPropertyAvailableOutputChannelLayoutTags: OSType = fourcc("aocl");
pub const kAudioCodecPropertyAvailableOutputSampleRates: OSType = fourcc("aosr");

// AudioFormat property IDs queried by qaac
pub const kAudioFormatProperty_FormatIsExternallyFramed: OSType = fourcc("fexf");

// Core AudioConverter property IDs queried by qaac
pub const kAudioConverterPropertyBitRate: OSType = fourcc("brat");
pub const kAudioConverterCodecQuality: OSType = fourcc("cdqu");
pub const kAudioConverterPropertyBitRateControlMode: OSType = fourcc("acbf");
pub const kAudioConverterPropertySoundQualityForVBR: OSType = fourcc("vbrq");
pub const kAudioConverterCompressionMagicCookie: OSType = fourcc("cmgc");
pub const kAudioConverterPrimeInfo: OSType = fourcc("prim");
pub const kAudioConverterPropertyMaximumOutputPacketSize: OSType = fourcc("xops");
pub const kAudioConverterApplicableEncodeBitRates: OSType = fourcc("aebr");
pub const kAudioConverterCurrentInputStreamDescription: OSType = fourcc("acid");
pub const kAudioConverterCurrentOutputStreamDescription: OSType = fourcc("acod");
pub const kAudioConverterInputChannelLayout: OSType = fourcc("icl ");
pub const kAudioConverterOutputChannelLayout: OSType = fourcc("ocl ");

// CoreAudio MPEG AAC-LC channel layout tags
pub const kAudioChannelLayoutTag_Mono: UInt32 = 0x0064_0001;
pub const kAudioChannelLayoutTag_Stereo: UInt32 = 0x0065_0002;
pub const kAudioChannelLayoutTag_MPEG_3_0_A: UInt32 = 0x0071_0003;
pub const kAudioChannelLayoutTag_MPEG_3_0_B: UInt32 = 0x0072_0003;
pub const kAudioChannelLayoutTag_MPEG_4_0_A: UInt32 = 0x0073_0004;
pub const kAudioChannelLayoutTag_MPEG_4_0_B: UInt32 = 0x0074_0004;
pub const kAudioChannelLayoutTag_MPEG_5_0_A: UInt32 = 0x0075_0005;
pub const kAudioChannelLayoutTag_MPEG_5_0_D: UInt32 = 0x0078_0005;
pub const kAudioChannelLayoutTag_MPEG_5_1_A: UInt32 = 0x0079_0006;
pub const kAudioChannelLayoutTag_MPEG_5_1_D: UInt32 = 0x007C_0006;
pub const kAudioChannelLayoutTag_MPEG_7_1_A: UInt32 = 0x007E_0008;
pub const kAudioChannelLayoutTag_MPEG_7_1_B: UInt32 = 0x007F_0008;
pub const kAudioChannelLayoutTag_MPEG_7_1_C: UInt32 = 0x0080_0008;
pub const kAudioChannelLayoutTag_AAC_7_1_Rear: UInt32 = 0x00B7_0008;

pub const AudioStreamBasicDescription = extern struct {
    mSampleRate: Float64 = 0.0,
    mFormatID: OSType = 0,
    mFormatFlags: UInt32 = 0,
    mBytesPerPacket: UInt32 = 0,
    mFramesPerPacket: UInt32 = 0,
    mBytesPerFrame: UInt32 = 0,
    mChannelsPerFrame: UInt32 = 0,
    mBitsPerChannel: UInt32 = 0,
    mReserved: UInt32 = 0,
};

pub const AudioComponentDescription = extern struct {
    componentType: OSType = 0,
    componentSubType: OSType = 0,
    componentManufacturer: OSType = 0,
    componentFlags: UInt32 = 0,
    componentFlagsMask: UInt32 = 0,
};

pub const AudioConverterPrimeInfo = extern struct {
    leadingFrames: UInt32 = 0,
    trailingFrames: UInt32 = 0,
};

pub const AudioValueRange = extern struct {
    mMinimum: Float64 = 0.0,
    mMaximum: Float64 = 0.0,
};

/// Tag-based AudioChannelLayout wire header (12 bytes when `mNumberChannelDescriptions == 0`).
pub const AudioChannelLayout = extern struct {
    mChannelLayoutTag: UInt32 = 0,
    mChannelBitmap: UInt32 = 0,
    mNumberChannelDescriptions: UInt32 = 0,
};

pub const AudioBuffer = extern struct {
    mNumberChannels: UInt32,
    mDataByteSize: UInt32,
    mData: ?*anyopaque,
};

pub const AudioBufferList = extern struct {
    mNumberBuffers: UInt32,
    mBuffers: [1]AudioBuffer,
};

pub const AudioStreamPacketDescription = extern struct {
    mStartOffset: i64,
    mVariableFramesInPacket: UInt32,
    mDataByteSize: UInt32,
};

comptime {
    std.debug.assert(@sizeOf(AudioStreamBasicDescription) == 40);
    std.debug.assert(@sizeOf(AudioComponentDescription) == 20);
    std.debug.assert(@sizeOf(AudioConverterPrimeInfo) == 8);
    std.debug.assert(@sizeOf(AudioValueRange) == 16);
    std.debug.assert(@sizeOf(AudioChannelLayout) == 12);
    std.debug.assert(@sizeOf(AudioStreamPacketDescription) == 16);
}

pub const AudioConverterRef = ?*anyopaque;
pub const AudioComponent = ?*anyopaque;
pub const AudioComponentInstance = ?*anyopaque;
pub const AudioConverterComplexInputDataProc = *const fn (
    inAudioConverter: AudioConverterRef,
    ioNumberDataPackets: *UInt32,
    ioData: *AudioBufferList,
    outDataPacketDescription: ?*?*AudioStreamPacketDescription,
    inUserData: ?*anyopaque,
) callconv(.c) OSStatus;
