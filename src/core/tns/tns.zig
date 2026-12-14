//! Temporal Noise Shaping (TNS) / LPC analysis and spectral filtering interface.

pub const max_order: usize = 20;

pub const Filter = struct {
    order: u8 = 0,
    direction_down: bool = false,
    coef_compress: bool = false,
    coefs: [max_order]i8 = @splat(0),
};

pub const TnsState = struct {
    enabled: bool = false,

    pub fn init(enabled: bool) TnsState {
        return .{ .enabled = enabled };
    }
};
