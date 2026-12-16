//! Public root module for `libpomaac` — reusable Zig AAC encoder core.

const build_options = @import("build_options");
pub const config = @import("config.zig");
pub const encoder = @import("encoder.zig");
pub const dispatch = @import("dispatch.zig");
pub const pool = @import("pool.zig");
pub const simd = struct {
    pub const dispatch = @import("simd/dispatch.zig");
    pub const ops = @import("simd/ops.zig");
};
pub const fft = struct {
    pub const pffft = @import("fft/pffft.zig");
    pub const reference = @import("fft/reference.zig");
};
pub const tables = @import("tables/root.zig");
pub const mdct = @import("mdct/mdct.zig");
pub const psy = @import("psy/model.zig");
pub const tns = @import("tns/tns.zig");
pub const stereo = @import("stereo/stereo.zig");
pub const quant = struct {
    pub const sections = @import("quant/sections.zig");
    pub const quantizer = @import("quant/quantizer.zig");
    pub const rate_control = @import("quant/rate_control.zig");
};
pub const bitstream = struct {
    pub const writer = @import("bitstream/writer.zig");
    pub const asc = @import("bitstream/asc.zig");
    pub const adts = @import("bitstream/adts.zig");
    pub const frame = @import("bitstream/frame.zig");
};

pub const version_string = config.version_string;
pub const Config = config.Config;
pub const ResolvedConfig = config.ResolvedConfig;
pub const Profile = config.Profile;
pub const BitrateMode = config.BitrateMode;
pub const OutputFormat = config.OutputFormat;
pub const ChannelLayout = config.ChannelLayout;
pub const StreamInfo = config.StreamInfo;
pub const FinishStats = config.FinishStats;
pub const Encoder = if (build_options.v3_dispatch) dispatch.DispatchedEncoder else encoder.Encoder;
pub const Packet = encoder.Packet;
pub const PullResult = encoder.PullResult;

test {
    @import("std").testing.refAllDecls(@This());
    _ = config;
    _ = encoder;
    _ = dispatch;
    _ = pool;
    _ = simd.dispatch;
    _ = simd.ops;
    _ = fft.pffft;
    _ = mdct;
    _ = psy;
    _ = psy.block_switch;
    _ = stereo;
    _ = tns;
    _ = quant.sections;
    _ = quant.quantizer;
    _ = quant.rate_control;
    _ = tables;
    _ = bitstream.writer;
    _ = bitstream.asc;
    _ = bitstream.adts;
    _ = bitstream.frame;
}
