//! Time-domain FIR pre-filtering and future HE-AAC QMF frontend seam.

pub const FrontendKind = enum {
    direct_lc,
    /// Future 64-band QMF analysis filterbank for HE-AAC / SBR.
    qmf_sbr,
};

pub const FirFilter = struct {
    kind: FrontendKind = .direct_lc,

    pub fn init() FirFilter {
        return .{ .kind = .direct_lc };
    }

    pub fn reset(self: *FirFilter) void {
        self.* = .{ .kind = self.kind };
    }
};
