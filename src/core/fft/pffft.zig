//! Safe Zig RAII wrapper over PFFFT for single-precision 64-pt and 512-pt FFTs.

const std = @import("std");
const reference = @import("reference.zig");

const PffftSetup = opaque {};

pub const Transform = enum(c_int) {
    real = 0,
    complex = 1,
};

pub const Direction = enum(c_int) {
    forward = 0,
    backward = 1,
};

extern "c" fn pffft_new_setup(n: c_int, transform: Transform) ?*PffftSetup;
extern "c" fn pffft_destroy_setup(setup: *PffftSetup) void;
extern "c" fn pffft_transform_ordered(
    setup: *const PffftSetup,
    input: [*]const f32,
    output: [*]f32,
    work: ?[*]f32,
    direction: Direction,
) void;
extern "c" fn pffft_aligned_malloc(nb_bytes: usize) ?*anyopaque;
extern "c" fn pffft_aligned_free(ptr: ?*anyopaque) void;

pub const Error = error{
    InvalidSize,
    OutOfMemory,
};

/// Owns a reusable PFFFT plan and its SIMD-aligned scratch work buffer.
/// All calls to `transformOrdered` perform zero heap allocations.
pub const Plan = struct {
    setup: *PffftSetup,
    work: [*]align(32) f32,
    size: usize,
    transform_kind: Transform,

    pub fn init(size: usize, transform_kind: Transform) Error!Plan {
        const min_size: usize = switch (transform_kind) {
            .real => 32,
            .complex => 16,
        };
        if (size < min_size or size > std.math.maxInt(c_int)) return error.InvalidSize;

        const setup = pffft_new_setup(@intCast(size), transform_kind) orelse return error.InvalidSize;
        errdefer pffft_destroy_setup(setup);

        const float_count = floatCount(size, transform_kind);
        const raw_work = pffft_aligned_malloc(float_count * @sizeOf(f32)) orelse return error.OutOfMemory;

        return .{
            .setup = setup,
            .work = @ptrCast(@alignCast(raw_work)),
            .size = size,
            .transform_kind = transform_kind,
        };
    }

    pub fn deinit(self: *Plan) void {
        pffft_aligned_free(@ptrCast(self.work));
        pffft_destroy_setup(self.setup);
        self.* = undefined;
    }

    pub fn expectedFloatCount(self: *const Plan) usize {
        return floatCount(self.size, self.transform_kind);
    }

    /// Executes an ordered forward or backward FFT using the pre-allocated work buffer.
    /// `input` and `output` should be 32-byte aligned slices of length `expectedFloatCount()`.
    pub fn transformOrdered(
        self: *Plan,
        input: []align(32) const f32,
        output: []align(32) f32,
        direction: Direction,
    ) void {
        const expected = self.expectedFloatCount();
        self.transformOrderedWithWork(input, output, self.work[0..expected], direction);
    }

    /// Thread-safe ordered FFT using a caller-provided 32-byte aligned `work` scratch buffer
    /// of length `expectedFloatCount()`. The underlying `PffftSetup` is immutable after `init`.
    pub fn transformOrderedWithWork(
        self: *const Plan,
        input: []align(32) const f32,
        output: []align(32) f32,
        work: []align(32) f32,
        direction: Direction,
    ) void {
        const expected = self.expectedFloatCount();
        std.debug.assert(input.len == expected and output.len == expected and work.len == expected);
        pffft_transform_ordered(self.setup, input.ptr, output.ptr, work.ptr, direction);
    }

    fn floatCount(size: usize, transform_kind: Transform) usize {
        return switch (transform_kind) {
            .real => size,
            .complex => size * 2,
        };
    }
};

/// Pre-allocated pair of complex FFT plans required by AAC-LC MDCT/MDST:
/// - 512-point complex FFT (long 1024-line / 2048-sample transform)
/// - 64-point complex FFT (short 128-line / 256-sample transform)
pub const AacFftPlans = struct {
    complex_512: Plan,
    complex_64: Plan,

    pub fn init() Error!AacFftPlans {
        var c512 = try Plan.init(512, .complex);
        errdefer c512.deinit();
        const c64 = try Plan.init(64, .complex);
        return .{
            .complex_512 = c512,
            .complex_64 = c64,
        };
    }

    pub fn deinit(self: *AacFftPlans) void {
        self.complex_64.deinit();
        self.complex_512.deinit();
    }
};

test "PFFFT 64-point and 512-point complex transforms match pure-Zig reference DFT" {
    inline for (.{ 64, 512 }) |n| {
        var plan = try Plan.init(n, .complex);
        defer plan.deinit();

        var input: [n * 2]f32 align(32) = undefined;
        var out_pffft: [n * 2]f32 align(32) = undefined;
        var out_ref: [n * 2]f32 = undefined;

        for (0..n) |i| {
            const t: f32 = @floatFromInt(i);
            input[2 * i] = @sin(t * 0.37) + 0.5 * @cos(t * 1.13);
            input[2 * i + 1] = @cos(t * 0.23) - 0.25 * @sin(t * 0.89);
        }

        plan.transformOrdered(&input, &out_pffft, .forward);
        reference.dftComplexForward(n, &input, &out_ref);

        var max_err: f32 = 0.0;
        var max_mag: f32 = 0.0;
        for (out_pffft, out_ref) |a, b| {
            max_err = @max(max_err, @abs(a - b));
            max_mag = @max(max_mag, @abs(b));
        }
        try std.testing.expect(max_mag > 1.0);
        try std.testing.expect(max_err / max_mag < 1e-5);

        // Verify backward round-trip (PFFFT is unnormalized: forward + backward = N * x)
        var roundtrip: [n * 2]f32 align(32) = undefined;
        plan.transformOrdered(&out_pffft, &roundtrip, .backward);
        const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(n));
        for (input, roundtrip) |orig, rt| {
            try std.testing.expectApproxEqAbs(orig, rt * inv_n, 1e-4);
        }
    }
}
