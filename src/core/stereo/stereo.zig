//! Mid/Side (M/S) and Intensity Stereo (IS) coding interface.

pub const StereoMode = enum(u2) {
    lr = 0,
    ms_mask = 1,
    ms_all = 2,
};

pub const StereoDecision = struct {
    mode: StereoMode = .lr,
    intensity_used: bool = false,
};
