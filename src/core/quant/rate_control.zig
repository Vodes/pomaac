//! Quantization, bit allocation, and CBR/ABR/CVBR/TVBR rate-control interface.

const config = @import("../config.zig");

pub const RateController = struct {
    mode: config.BitrateMode,
    target_bitrate_bps: u32,
    vbr_quality: u8,
    reservoir_bits: i32 = 0,

    pub fn init(cfg: config.ResolvedConfig) RateController {
        return .{
            .mode = cfg.bitrate_mode,
            .target_bitrate_bps = cfg.bitrate_bps,
            .vbr_quality = cfg.vbr_quality,
            .reservoir_bits = 0,
        };
    }

    pub fn reset(self: *RateController) void {
        self.reservoir_bits = 0;
    }
};
