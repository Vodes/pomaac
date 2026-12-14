//! Container muxing layer (`L-SMASH` M4A/MP4 and raw/ADTS output).

pub const adts_raw = @import("adts_raw.zig");
pub const mp4 = @import("mp4.zig");

test {
    @import("std").testing.refAllDecls(@This());
    _ = mp4;
}
