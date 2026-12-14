//! Minimal Apple CoreAudio / AudioToolbox ABI structures used strictly inside
//! `src/compat/at/`. Never imported by `libpomaac` (`src/core/`).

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

// Core AudioConverter property IDs queried by qaac
pub const kAudioConverterPropertyBitRate: OSType = fourcc("brat");
pub const kAudioConverterCodecQuality: OSType = fourcc("cdqu");
pub const kAudioConverterPropertyBitRateControlMode: OSType = fourcc("acbf");
pub const kAudioConverterPropertySoundQualityForVBR: OSType = fourcc("vbrq");
pub const kAudioConverterCompressionMagicCookie: OSType = fourcc("cmgc");
pub const kAudioConverterPrimeInfo: OSType = fourcc("prim");
pub const kAudioConverterPropertyMaximumOutputPacketSize: OSType = fourcc("xops");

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
