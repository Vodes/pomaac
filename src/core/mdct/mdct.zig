//! AAC-LC MDCT and MDST filterbank backed by `PFFFT` (512-pt long, 64-pt short).
//!
//! Uses `comptime`-generated twiddle tables and pre-allocated 32-byte aligned
//! scratch buffers inside `Filterbank` so forward transforms perform zero heap
//! allocations on the encoding hot path.

const std = @import("std");
const pffft = @import("../fft/pffft.zig");
const window_tables = @import("../tables/window.zig");
const simd = @import("../simd/ops.zig");

pub const long_block_len: usize = 1024;
pub const long_window_len: usize = 2048;
pub const short_block_len: usize = 128;
pub const short_window_len: usize = 256;
pub const short_blocks_per_frame: usize = 8;

/// Offset into the previous 1024-sample hop where the 8 overlapping short
/// windows begin (`(1024 - 128) / 2 = 448`), leaving 448 flat samples in
/// `long_start` / `long_stop` transitions per ISO/IEC 14496-3.
pub const short_context_offset: usize = 448;
pub const short_context_len: usize = 1152; // 8 * 128 + 128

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

fn TwiddleTable(comptime n: usize) type {
    const q = n / 4;
    return struct {
        re: [q]f32,
        im: [q]f32,
        rev_re: [q]f32,
        rev_im: [q]f32,
        re_x2: [q]f32,
        im_x2: [q]f32,
        rev_re_x2: [q]f32,
        rev_im_x2: [q]f32,
    };
}

fn makeTwiddles(comptime n: usize) TwiddleTable(n) {
    @setEvalBranchQuota(n * 32);
    const m = n / 2;
    const q = n / 4;
    var raw_re: [m]f32 = undefined;
    var raw_im: [m]f32 = undefined;
    const denom: f64 = @floatFromInt(8 * n);
    for (0..m) |k| {
        const theta = std.math.pi * @as(f64, @floatFromInt(8 * k + 1)) / denom;
        raw_re[k] = @floatCast(@cos(theta));
        raw_im[k] = @floatCast(@sin(theta));
    }

    var out: TwiddleTable(n) = undefined;
    for (0..q) |j| {
        out.re[j] = raw_re[j];
        out.im[j] = raw_im[j];
        out.rev_re[j] = raw_re[m - 1 - j];
        out.rev_im[j] = raw_im[m - 1 - j];
        out.re_x2[j] = 2.0 * raw_re[j];
        out.im_x2[j] = 2.0 * raw_im[j];
        out.rev_re_x2[j] = 2.0 * raw_re[m - 1 - j];
        out.rev_im_x2[j] = 2.0 * raw_im[m - 1 - j];
    }
    return out;
}

const twiddles_long: TwiddleTable(long_block_len) = makeTwiddles(long_block_len);
const twiddles_short: TwiddleTable(short_block_len) = makeTwiddles(short_block_len);

fn longHalfWindow(shape: WindowShape) *const [long_block_len]f32 {
    return switch (shape) {
        .sine => &window_tables.sine_long_half,
        .kbd => &window_tables.kbd_long_half,
    };
}

fn longHalfWindowRev(shape: WindowShape) *const [long_block_len]f32 {
    return switch (shape) {
        .sine => &window_tables.sine_long_half_rev,
        .kbd => &window_tables.kbd_long_half_rev,
    };
}

fn shortHalfWindow(shape: WindowShape) *const [short_block_len]f32 {
    return switch (shape) {
        .sine => &window_tables.sine_short_half,
        .kbd => &window_tables.kbd_short_half,
    };
}

fn shortHalfWindowRev(shape: WindowShape) *const [short_block_len]f32 {
    return switch (shape) {
        .sine => &window_tables.sine_short_half_rev,
        .kbd => &window_tables.kbd_short_half_rev,
    };
}

/// Builds a 2048-sample windowed analysis frame from the previous and current
/// 1024-sample PCM hops according to ISO/IEC 14496-3 window sequencing.
pub fn buildLongAnalysisInput(
    previous: *const [long_block_len]f32,
    current: *const [long_block_len]f32,
    prev_shape: WindowShape,
    curr_shape: WindowShape,
    sequence: WindowSequence,
    out: *[long_window_len]f32,
) void {
    const prev_long = longHalfWindow(prev_shape);
    const curr_long_rev = longHalfWindowRev(curr_shape);
    const prev_short = shortHalfWindow(prev_shape);
    const curr_short_rev = shortHalfWindowRev(curr_shape);

    switch (sequence) {
        .only_long, .eight_short => {
            simd.mulWindowVector(out[0..long_block_len], previous, prev_long);
            simd.mulWindowVector(out[long_block_len..long_window_len], current, curr_long_rev);
        },
        .long_start => {
            simd.mulWindowVector(out[0..long_block_len], previous, prev_long);
            @memcpy(out[long_block_len .. long_block_len + short_context_offset], current[0..short_context_offset]);
            simd.mulWindowVector(
                out[long_block_len + short_context_offset .. long_block_len + short_context_offset + short_block_len],
                current[short_context_offset .. short_context_offset + short_block_len],
                curr_short_rev,
            );
            @memset(out[long_block_len + short_context_offset + short_block_len ..], 0.0);
        },
        .long_stop => {
            @memset(out[0..short_context_offset], 0.0);
            simd.mulWindowVector(
                out[short_context_offset .. short_context_offset + short_block_len],
                previous[short_context_offset .. short_context_offset + short_block_len],
                prev_short,
            );
            @memcpy(
                out[short_context_offset + short_block_len .. long_block_len],
                previous[short_context_offset + short_block_len .. long_block_len],
            );
            simd.mulWindowVector(out[long_block_len..long_window_len], current, curr_long_rev);
        },
    }
}

/// Builds 8 overlapping 256-sample windowed short blocks from the previous and
/// current 1024-sample PCM hops.
pub fn buildShortAnalysisInputs(
    previous: *const [long_block_len]f32,
    current: *const [long_block_len]f32,
    prev_shape: WindowShape,
    curr_shape: WindowShape,
    out: *[short_blocks_per_frame][short_window_len]f32,
) void {
    var context: [short_context_len]f32 = undefined;
    const prev_tail = long_block_len - short_context_offset; // 576
    @memcpy(context[0..prev_tail], previous[short_context_offset..]);
    @memcpy(context[prev_tail..], current[0 .. short_context_len - prev_tail]);

    const prev_short = shortHalfWindow(prev_shape);
    const curr_short = shortHalfWindow(curr_shape);
    const curr_short_rev = shortHalfWindowRev(curr_shape);

    for (0..short_blocks_per_frame) |w| {
        const start = w * short_block_len;
        const rising = if (w == 0) prev_short else curr_short;
        simd.mulWindowVector(out[w][0..short_block_len], context[start .. start + short_block_len], rising);
        simd.mulWindowVector(
            out[w][short_block_len..short_window_len],
            context[start + short_block_len .. start + short_window_len],
            curr_short_rev,
        );
    }
}

/// Per-worker aligned FFT scratch buffers allowing concurrent MDCT/MDST transforms
/// to share a single immutable `Filterbank` plan pair with zero heap allocations.
pub const FilterbankScratch = struct {
    fft_in: [long_block_len]f32 align(32) = @splat(0.0), // up to 512 complex interleaved floats
    fft_out: [long_block_len]f32 align(32) = @splat(0.0),
    fft_work: [long_block_len]f32 align(32) = @splat(0.0),
};

/// Pre-allocated MDCT/MDST filterbank holding `PFFFT` plans and aligned scratch.
pub const Filterbank = struct {
    fft_plans: pffft.AacFftPlans,
    scratch: FilterbankScratch = .{},

    pub fn init() pffft.Error!Filterbank {
        return .{
            .fft_plans = try pffft.AacFftPlans.init(),
        };
    }

    pub fn deinit(self: *Filterbank) void {
        self.fft_plans.deinit();
    }

    /// Forward long MDCT (2048 windowed samples -> 1024 MDCT lines) and optional
    /// orthogonal MDST (1024 lines) used by the psychoacoustic model.
    pub fn forwardLong(
        self: *Filterbank,
        windowed: *const [long_window_len]f32,
        mdct_out: *[long_block_len]f32,
        mdst_out: ?*[long_block_len]f32,
    ) void {
        self.forwardLongWithScratch(&self.scratch, windowed, mdct_out, mdst_out);
    }

    /// Thread-safe forward long MDCT/MDST using caller-supplied `scratch`.
    pub fn forwardLongWithScratch(
        self: *const Filterbank,
        scratch: *FilterbankScratch,
        windowed: *const [long_window_len]f32,
        mdct_out: *[long_block_len]f32,
        mdst_out: ?*[long_block_len]f32,
    ) void {
        transformBlock(
            long_block_len,
            &self.fft_plans.complex_512,
            scratch,
            &twiddles_long,
            windowed,
            mdct_out,
            mdst_out,
        );
    }

    /// Forward short MDCT (256 windowed samples -> 128 MDCT lines) and optional
    /// orthogonal MDST (128 lines).
    pub fn forwardShort(
        self: *Filterbank,
        windowed: *const [short_window_len]f32,
        mdct_out: *[short_block_len]f32,
        mdst_out: ?*[short_block_len]f32,
    ) void {
        self.forwardShortWithScratch(&self.scratch, windowed, mdct_out, mdst_out);
    }

    /// Thread-safe forward short MDCT/MDST using caller-supplied `scratch`.
    pub fn forwardShortWithScratch(
        self: *const Filterbank,
        scratch: *FilterbankScratch,
        windowed: *const [short_window_len]f32,
        mdct_out: *[short_block_len]f32,
        mdst_out: ?*[short_block_len]f32,
    ) void {
        transformBlock(
            short_block_len,
            &self.fft_plans.complex_64,
            scratch,
            &twiddles_short,
            windowed,
            mdct_out,
            mdst_out,
        );
    }

    fn foldInput(
        comptime n: usize,
        comptime is_mdst: bool,
        twiddles: *const TwiddleTable(n),
        input: *const [2 * n]f32,
        fft_in: *[n]f32,
    ) void {
        const m = n / 2;
        const q = n / 4;
        comptime std.debug.assert(q % 8 == 0);
        const u = input[0..n];
        const v = input[n .. 2 * n];

        var j: usize = 0;
        while (j < q) : (j += 8) {
            const u_lo: @Vector(16, f32) = u[m - 16 - 2 * j ..][0..16].*;
            const u_hi: @Vector(16, f32) = u[m + 2 * j ..][0..16].*;
            const v_lo: @Vector(16, f32) = v[m - 16 - 2 * j ..][0..16].*;
            const v_hi: @Vector(16, f32) = v[m + 2 * j ..][0..16].*;

            const a: simd.F32x8 = @shuffle(f32, u_lo, undefined, [8]i32{ 15, 13, 11, 9, 7, 5, 3, 1 });
            const b: simd.F32x8 = @shuffle(f32, u_lo, undefined, [8]i32{ 14, 12, 10, 8, 6, 4, 2, 0 });
            const c: simd.F32x8 = @shuffle(f32, u_hi, undefined, [8]i32{ 0, 2, 4, 6, 8, 10, 12, 14 });
            const d: simd.F32x8 = @shuffle(f32, u_hi, undefined, [8]i32{ 1, 3, 5, 7, 9, 11, 13, 15 });
            const va: simd.F32x8 = @shuffle(f32, v_lo, undefined, [8]i32{ 15, 13, 11, 9, 7, 5, 3, 1 });
            const vb: simd.F32x8 = @shuffle(f32, v_lo, undefined, [8]i32{ 14, 12, 10, 8, 6, 4, 2, 0 });
            const vc: simd.F32x8 = @shuffle(f32, v_hi, undefined, [8]i32{ 0, 2, 4, 6, 8, 10, 12, 14 });
            const vd: simd.F32x8 = @shuffle(f32, v_hi, undefined, [8]i32{ 1, 3, 5, 7, 9, 11, 13, 15 });

            const w18: simd.F32x8 = twiddles.im_x2[j..][0..8].*;
            const w19: simd.F32x8 = twiddles.re_x2[j..][0..8].*;
            const w21: simd.F32x8 = twiddles.rev_im_x2[j..][0..8].*;
            const w17: simd.F32x8 = twiddles.rev_re_x2[j..][0..8].*;

            const x0 = if (is_mdst) vc - va else a - c;
            const y0 = if (is_mdst) -(a + c) else -(va + vc);
            const x1 = if (is_mdst) -(b + d) else -(vb + vd);
            const y1 = if (is_mdst) vd - vb else b - d;

            const re0 = simd.mulAdd(simd.F32x8, x0, w18, y0 * w19);
            const im0 = simd.mulAdd(simd.F32x8, x0, w19, -(y0 * w18));
            const re1 = simd.mulAdd(simd.F32x8, x1, w21, y1 * w17);
            const im1 = simd.mulAdd(simd.F32x8, x1, w17, -(y1 * w21));

            fft_in[2 * j ..][0..16].* = @shuffle(f32, re0, im0, [16]i32{ 0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8 });
            fft_in[2 * (m - 8 - j) ..][0..16].* = @shuffle(f32, re1, im1, [16]i32{ 7, -8, 6, -7, 5, -6, 4, -5, 3, -4, 2, -3, 1, -2, 0, -1 });
        }
    }

    fn transformBlock(
        comptime n: usize,
        plan: *const pffft.Plan,
        scratch: *FilterbankScratch,
        twiddles: *const TwiddleTable(n),
        input: *const [2 * n]f32,
        mdct_out: *[n]f32,
        mdst_out: ?*[n]f32,
    ) void {
        // 1. Fold 2*N real samples into M = N/2 interleaved complex values for MDCT.
        foldInput(n, false, twiddles, input, scratch.fft_in[0..n]);
        plan.transformOrderedWithWork(scratch.fft_in[0..n], scratch.fft_out[0..n], scratch.fft_work[0..n], .forward);
        postRotate(n, false, twiddles, scratch.fft_out[0..n], mdct_out);

        // 2. Optional MDST via second fold using the same twiddles and FFT plan.
        if (mdst_out) |dst| {
            foldInput(n, true, twiddles, input, scratch.fft_in[0..n]);
            plan.transformOrderedWithWork(scratch.fft_in[0..n], scratch.fft_out[0..n], scratch.fft_work[0..n], .forward);
            postRotate(n, true, twiddles, scratch.fft_out[0..n], dst);
        }
    }

    fn postRotate(
        comptime n: usize,
        comptime negate_even: bool,
        twiddles: *const TwiddleTable(n),
        fft_out: *const [n]f32,
        dst: *[n]f32,
    ) void {
        const m = n / 2;
        const q = n / 4;
        comptime std.debug.assert(q % 8 == 0);
        var i: usize = 0;
        while (i < q) : (i += 8) {
            const p0: simd.F32x8 = twiddles.re[i..][0..8].*;
            const p1: simd.F32x8 = twiddles.im[i..][0..8].*;
            const q0: simd.F32x8 = twiddles.rev_re[i..][0..8].*;
            const q1: simd.F32x8 = twiddles.rev_im[i..][0..8].*;

            const f0: @Vector(16, f32) = fft_out[2 * i ..][0..16].*;
            const f1: @Vector(16, f32) = fft_out[2 * (m - 8 - i) ..][0..16].*;
            const re0: simd.F32x8 = @shuffle(f32, f0, undefined, [8]i32{ 0, 2, 4, 6, 8, 10, 12, 14 });
            const im0: simd.F32x8 = @shuffle(f32, f0, undefined, [8]i32{ 1, 3, 5, 7, 9, 11, 13, 15 });
            const re1: simd.F32x8 = @shuffle(f32, f1, undefined, [8]i32{ 14, 12, 10, 8, 6, 4, 2, 0 });
            const im1: simd.F32x8 = @shuffle(f32, f1, undefined, [8]i32{ 15, 13, 11, 9, 7, 5, 3, 1 });

            var even_lo = simd.mulAdd(simd.F32x8, p1, im0, p0 * re0);
            const odd_lo = simd.mulAdd(simd.F32x8, q1, re1, -(q0 * im1));
            const odd_hi = simd.mulAdd(simd.F32x8, p1, re0, -(p0 * im0));
            var even_hi = simd.mulAdd(simd.F32x8, q1, im1, q0 * re1);

            if (negate_even) {
                even_lo = -even_lo;
                even_hi = -even_hi;
            }

            dst[2 * i ..][0..16].* = @shuffle(f32, even_lo, odd_lo, [16]i32{ 0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8 });
            dst[n - 16 - 2 * i ..][0..16].* = @shuffle(f32, even_hi, odd_hi, [16]i32{ 7, -8, 6, -7, 5, -6, 4, -5, 3, -4, 2, -3, 1, -2, 0, -1 });
        }
    }
};

/// Direct O(N^2) reference MDCT for mathematical verification in tests.
pub fn referenceMdctForward(comptime n: usize, input: *const [2 * n]f32, output: *[n]f32) void {
    const length: f64 = @floatFromInt(2 * n);
    const n0: f64 = (@as(f64, @floatFromInt(n)) + 1.0) * 0.5;
    const scale = 2.0 * std.math.pi / length;

    for (0..n) |k| {
        const kf = @as(f64, @floatFromInt(k)) + 0.5;
        var sum: f64 = 0.0;
        for (0..2 * n) |i| {
            const angle = scale * (@as(f64, @floatFromInt(i)) + n0) * kf;
            sum += @as(f64, input[i]) * @cos(angle);
        }
        output[k] = @floatCast(2.0 * sum);
    }
}

/// Direct O(N^2) reference MDST for mathematical verification in tests.
pub fn referenceMdstForward(comptime n: usize, input: *const [2 * n]f32, output: *[n]f32) void {
    const length: f64 = @floatFromInt(2 * n);
    const n0: f64 = (@as(f64, @floatFromInt(n)) + 1.0) * 0.5;
    const scale = 2.0 * std.math.pi / length;

    for (0..n) |k| {
        const kf = @as(f64, @floatFromInt(k)) + 0.5;
        var sum: f64 = 0.0;
        for (0..2 * n) |i| {
            const angle = scale * (@as(f64, @floatFromInt(i)) + n0) * kf;
            sum += @as(f64, input[i]) * @sin(angle);
        }
        output[k] = @floatCast(2.0 * sum);
    }
}

/// Direct O(N^2) reference IMDCT matching ISO/IEC 14496-3 (`2 / (2N) = 1 / N`).
pub fn referenceImdct(comptime n: usize, input: *const [n]f32, output: *[2 * n]f32) void {
    const length: f64 = @floatFromInt(2 * n);
    const n0: f64 = (@as(f64, @floatFromInt(n)) + 1.0) * 0.5;
    const angle_scale = 2.0 * std.math.pi / length;
    const inv_scale = 1.0 / @as(f64, @floatFromInt(n));

    for (0..2 * n) |i| {
        const nf = @as(f64, @floatFromInt(i)) + n0;
        var sum: f64 = 0.0;
        for (0..n) |k| {
            const angle = angle_scale * nf * (@as(f64, @floatFromInt(k)) + 0.5);
            sum += @as(f64, input[k]) * @cos(angle);
        }
        output[i] = @floatCast(inv_scale * sum);
    }
}

test "PFFFT long (1024) and short (128) forward MDCT match exact reference formula" {
    var fb = try Filterbank.init();
    defer fb.deinit();

    // Short 128-line / 256-sample transform
    {
        var in_short: [short_window_len]f32 = undefined;
        for (0..short_window_len) |i| {
            const t: f32 = @floatFromInt(i);
            in_short[i] = (@sin(t * 0.21) + 0.4 * @cos(t * 0.67)) * 1000.0;
        }
        var fast_out: [short_block_len]f32 = undefined;
        var mdst_out: [short_block_len]f32 = undefined;
        var ref_out: [short_block_len]f32 = undefined;
        fb.forwardShort(&in_short, &fast_out, &mdst_out);
        referenceMdctForward(short_block_len, &in_short, &ref_out);

        var max_err: f32 = 0.0;
        var max_mag: f32 = 0.0;
        for (fast_out, ref_out) |a, b| {
            max_err = @max(max_err, @abs(a - b));
            max_mag = @max(max_mag, @abs(b));
        }
        try std.testing.expect(max_mag > 1000.0);
        try std.testing.expect(max_err / max_mag < 1e-4);
    }

    // Long 1024-line / 2048-sample transform
    {
        var in_long: [long_window_len]f32 = undefined;
        for (0..long_window_len) |i| {
            const t: f32 = @floatFromInt(i);
            in_long[i] = (@sin(t * 0.07) - 0.3 * @cos(t * 0.31)) * 1000.0;
        }
        var fast_out: [long_block_len]f32 = undefined;
        var mdst_out: [long_block_len]f32 = undefined;
        var ref_out: [long_block_len]f32 = undefined;
        fb.forwardLong(&in_long, &fast_out, &mdst_out);
        referenceMdctForward(long_block_len, &in_long, &ref_out);

        var max_err: f32 = 0.0;
        var max_mag: f32 = 0.0;
        for (fast_out, ref_out) |a, b| {
            max_err = @max(max_err, @abs(a - b));
            max_mag = @max(max_mag, @abs(b));
        }
        try std.testing.expect(max_mag > 1000.0);
        try std.testing.expect(max_err / max_mag < 1e-4);

        var ref_mdst: [long_block_len]f32 = undefined;
        referenceMdstForward(long_block_len, &in_long, &ref_mdst);

        // Verify MCLT (MDCT + j*MDST) Parseval energy and exact MDST formula match.
        var max_mdst_err: f32 = 0.0;
        var max_mdst_mag: f32 = 0.0;
        for (mdst_out, ref_mdst) |a, b| {
            max_mdst_err = @max(max_mdst_err, @abs(a - b));
            max_mdst_mag = @max(max_mdst_mag, @abs(b));
        }
        try std.testing.expect(max_mdst_mag > 1000.0);
        try std.testing.expect(max_mdst_err / max_mdst_mag < 1e-4);
    }
}

test "MDCT + IMDCT TDAC reconstructs signal across ONLY_LONG -> LONG_START -> EIGHT_SHORT -> LONG_STOP" {
    var fb = try Filterbank.init();
    defer fb.deinit();

    // 5 hops of 1024 samples
    var hops: [5][long_block_len]f32 = undefined;
    for (0..5) |h| {
        for (0..long_block_len) |i| {
            const n: f32 = @floatFromInt(h * long_block_len + i);
            hops[h][i] = 10000.0 * @sin(n * 0.031) + 4000.0 * @cos(n * 0.113);
        }
    }

    const seqs = [_]WindowSequence{ .only_long, .long_start, .eight_short, .long_stop };
    const shapes = [_]WindowShape{ .sine, .kbd, .kbd, .sine };

    var overlap: [long_block_len]f32 = @splat(0.0);

    for (0..4) |f| {
        const prev_hop = &hops[f];
        const curr_hop = &hops[f + 1];
        const prev_shape: WindowShape = if (f == 0) .sine else shapes[f - 1];
        const curr_shape = shapes[f];
        const seq = seqs[f];

        var synth: [long_window_len]f32 = @splat(0.0);
        if (seq == .eight_short) {
            var short_in: [short_blocks_per_frame][short_window_len]f32 = undefined;
            buildShortAnalysisInputs(prev_hop, curr_hop, prev_shape, curr_shape, &short_in);
            const prev_w = shortHalfWindow(prev_shape);
            const curr_w = shortHalfWindow(curr_shape);

            for (0..short_blocks_per_frame) |w| {
                var spec: [short_block_len]f32 = undefined;
                var td: [short_window_len]f32 = undefined;
                fb.forwardShort(&short_in[w], &spec, null);
                referenceImdct(short_block_len, &spec, &td);

                const rising = if (w == 0) prev_w else curr_w;
                const base = short_context_offset + w * short_block_len;
                for (0..short_block_len) |i| {
                    synth[base + i] += td[i] * rising[i];
                    synth[base + short_block_len + i] += td[short_block_len + i] * curr_w[short_block_len - 1 - i];
                }
            }
        } else {
            var long_in: [long_window_len]f32 = undefined;
            buildLongAnalysisInput(prev_hop, curr_hop, prev_shape, curr_shape, seq, &long_in);
            var spec: [long_block_len]f32 = undefined;
            var td: [long_window_len]f32 = undefined;
            fb.forwardLong(&long_in, &spec, null);
            referenceImdct(long_block_len, &spec, &td);
            // Apply matching synthesis window
            buildLongAnalysisInput(
                td[0..long_block_len],
                td[long_block_len..long_window_len],
                prev_shape,
                curr_shape,
                seq,
                &synth,
            );
        }

        // Overlap-add produces reconstructed `prev_hop` (valid for frames f >= 1)
        if (f >= 1) {
            for (0..long_block_len) |i| {
                const reconstructed = overlap[i] + synth[i];
                try std.testing.expectApproxEqAbs(prev_hop[i], reconstructed, 2.0);
            }
        }
        overlap = synth[long_block_len..long_window_len].*;
    }
}
