//! MDCT/MDST filterbank interface built on PFFFT 512-pt (long) and 64-pt (short) transforms.

const fft = @import("../fft/pffft.zig");
const simd = @import("../simd/dispatch.zig");

pub const WindowSequence = enum(u2) {
    only_long = 0,
    long_start = 1,
    eight_short = 2,
    long_stop = 3,
};

pub const WindowShape = enum(u1) {
    sine = 0,
    kbd = 1,
};

pub const Filterbank = struct {
    plans: fft.AacFftPlans,

    pub fn init() fft.Error!Filterbank {
        return .{
            .plans = try fft.AacFftPlans.init(),
        };
    }

    pub fn deinit(self: *Filterbank) void {
        self.plans.deinit();
    }

    /// Placeholder hook for windowed long/short MDCT/MDST analysis.
    /// Subsequent milestones will implement pre-fold/pre-twiddle -> PFFFT -> post-twiddle
    /// using `kernels` and `self.plans`.
    pub fn analyzeFrame(
        self: *Filterbank,
        kernels: *const simd.KernelTable,
        time_samples: []const f32,
        out_mdct: *[1024]f32,
    ) void {
        _ = self;
        _ = kernels;
        _ = time_samples;
        @memset(out_mdct, 0.0);
    }
};
