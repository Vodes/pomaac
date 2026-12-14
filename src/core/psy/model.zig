//! Psychoacoustic model and block-switching interface.
//!
//! Computes per-band masking thresholds, perceptual entropy, and
//! long/short window-switching decisions for AAC-LC quantization.

const mdct = @import("../mdct/mdct.zig");

pub const max_sfb_long: usize = 51;
pub const max_sfb_short: usize = 14;

pub const ChannelAnalysis = struct {
    window_sequence: mdct.WindowSequence = .only_long,
    window_shape: mdct.WindowShape = .sine,
    band_energy: [max_sfb_long]f32 = @splat(0.0),
    band_threshold: [max_sfb_long]f32 = @splat(0.0),
    perceptual_entropy: f32 = 0.0,
};

pub const PsyModel = struct {
    sample_rate: u32,
    channels: u8,

    pub fn init(sample_rate: u32, channels: u8) PsyModel {
        return .{
            .sample_rate = sample_rate,
            .channels = channels,
        };
    }

    pub fn reset(self: *PsyModel) void {
        _ = self;
    }
};
