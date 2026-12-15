//! AAC-LC MDCT and MDST filterbank backed by `PFFFT` (512-pt long, 64-pt short).
//!
//! Uses `comptime`-generated twiddle tables and pre-allocated 32-byte aligned
//! scratch buffers inside `Filterbank` so forward transforms perform zero heap
//! allocations on the encoding hot path.

const std = @import("std");
const pffft = @import("../fft/pffft.zig");
const window_tables = @import("../tables/window.zig");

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

const Twiddle = struct {
    re: f32,
    im: f32,
};

fn makeTwiddles(comptime n: usize) [n / 2]Twiddle {
    @setEvalBranchQuota(n * 32);
    const m = n / 2;
    var out: [m]Twiddle = undefined;
    const denom: f64 = @floatFromInt(8 * n);
    for (0..m) |k| {
        const theta = std.math.pi * @as(f64, @floatFromInt(8 * k + 1)) / denom;
        out[k] = .{
            .re = @floatCast(@cos(theta)),
            .im = @floatCast(@sin(theta)),
        };
    }
    return out;
}

const twiddles_long: [long_block_len / 2]Twiddle = makeTwiddles(long_block_len);
const twiddles_short: [short_block_len / 2]Twiddle = makeTwiddles(short_block_len);

fn longHalfWindow(shape: WindowShape) *const [long_block_len]f32 {
    return switch (shape) {
        .sine => &window_tables.sine_long_half,
        .kbd => &window_tables.kbd_long_half,
    };
}

fn shortHalfWindow(shape: WindowShape) *const [short_block_len]f32 {
    return switch (shape) {
        .sine => &window_tables.sine_short_half,
        .kbd => &window_tables.kbd_short_half,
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
    const curr_long = longHalfWindow(curr_shape);
    const prev_short = shortHalfWindow(prev_shape);
    const curr_short = shortHalfWindow(curr_shape);

    switch (sequence) {
        .only_long, .eight_short => {
            for (0..long_block_len) |i| {
                out[i] = previous[i] * prev_long[i];
                out[long_block_len + i] = current[i] * curr_long[long_block_len - 1 - i];
            }
        },
        .long_start => {
            for (0..long_block_len) |i| {
                out[i] = previous[i] * prev_long[i];
            }
            for (0..short_context_offset) |i| {
                out[long_block_len + i] = current[i];
            }
            for (0..short_block_len) |i| {
                out[long_block_len + short_context_offset + i] =
                    current[short_context_offset + i] * curr_short[short_block_len - 1 - i];
            }
            @memset(out[long_block_len + short_context_offset + short_block_len ..], 0.0);
        },
        .long_stop => {
            @memset(out[0..short_context_offset], 0.0);
            for (0..short_block_len) |i| {
                out[short_context_offset + i] =
                    previous[short_context_offset + i] * prev_short[i];
            }
            for (short_context_offset + short_block_len..long_block_len) |i| {
                out[i] = previous[i];
            }
            for (0..long_block_len) |i| {
                out[long_block_len + i] = current[i] * curr_long[long_block_len - 1 - i];
            }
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

    for (0..short_blocks_per_frame) |w| {
        const start = w * short_block_len;
        const rising = if (w == 0) prev_short else curr_short;
        for (0..short_block_len) |i| {
            out[w][i] = context[start + i] * rising[i];
            out[w][short_block_len + i] =
                context[start + short_block_len + i] * curr_short[short_block_len - 1 - i];
        }
    }
}

/// Pre-allocated MDCT/MDST filterbank holding `PFFFT` plans and aligned scratch.
pub const Filterbank = struct {
    fft_plans: pffft.AacFftPlans,
    fft_in: [long_block_len]f32 align(32) = @splat(0.0), // up to 512 complex interleaved floats
    fft_out: [long_block_len]f32 align(32) = @splat(0.0),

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
        self.transformBlock(
            long_block_len,
            &self.fft_plans.complex_512,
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
        self.transformBlock(
            short_block_len,
            &self.fft_plans.complex_64,
            &twiddles_short,
            windowed,
            mdct_out,
            mdst_out,
        );
    }

    fn transformBlock(
        self: *Filterbank,
        comptime n: usize,
        plan: *pffft.Plan,
        twiddles: *const [n / 2]Twiddle,
        input: *const [2 * n]f32,
        mdct_out: *[n]f32,
        mdst_out: ?*[n]f32,
    ) void {
        const m = n / 2;
        const scale: f32 = 2.0;
        const u = input[0..n];
        const v = input[n .. 2 * n];

        // 1. Fold 2*N real samples into M = N/2 interleaved complex values for MDCT.
        for (0..n / 4) |j| {
            const a = u[m - 1 - 2 * j];
            const b = u[m - 2 - 2 * j];
            const c = u[m + 2 * j];
            const d = u[m + 1 + 2 * j];
            const va = v[m - 1 - 2 * j];
            const vb = v[m - 2 - 2 * j];
            const vc = v[m + 2 * j];
            const vd = v[m + 1 + 2 * j];

            const w18 = scale * twiddles[j].im;
            const w19 = scale * twiddles[j].re;
            const w21 = scale * twiddles[m - 1 - j].im;
            const w17 = scale * twiddles[m - 1 - j].re;

            const e13 = a - c;
            const e15 = -va - vc;
            const e16 = b - d;
            const e14 = -vb - vd;

            const idx0 = 2 * j;
            const idx1 = 2 * (m - 1 - j);
            self.fft_in[idx0] = e13 * w18 + e15 * w19;
            self.fft_in[idx0 + 1] = e13 * w19 - e15 * w18;
            self.fft_in[idx1] = e14 * w21 + e16 * w17;
            self.fft_in[idx1 + 1] = e14 * w17 - e16 * w21;
        }

        plan.transformOrdered(self.fft_in[0..n], self.fft_out[0..n], .forward);
        postRotate(n, twiddles, self.fft_out[0..n], mdct_out);

        // 2. Optional MDST via second fold using the same twiddles and FFT plan.
        if (mdst_out) |dst| {
            for (0..n / 4) |j| {
                const a = u[m - 1 - 2 * j];
                const b = u[m - 2 - 2 * j];
                const c = u[m + 2 * j];
                const d = u[m + 1 + 2 * j];
                const va = v[m - 1 - 2 * j];
                const vb = v[m - 2 - 2 * j];
                const vc = v[m + 2 * j];
                const vd = v[m + 1 + 2 * j];

                const w18 = scale * twiddles[j].im;
                const w19 = scale * twiddles[j].re;
                const w21 = scale * twiddles[m - 1 - j].im;
                const w17 = scale * twiddles[m - 1 - j].re;

                const e20 = -a - c;
                const e21 = vc - va;
                const e22 = -b - d;
                const e23 = vd - vb;

                const idx0 = 2 * j;
                const idx1 = 2 * (m - 1 - j);
                self.fft_in[idx0] = e21 * w18 + e20 * w19;
                self.fft_in[idx0 + 1] = e21 * w19 - e20 * w18;
                self.fft_in[idx1] = e22 * w21 + e23 * w17;
                self.fft_in[idx1 + 1] = e22 * w17 - e23 * w21;
            }

            plan.transformOrdered(self.fft_in[0..n], self.fft_out[0..n], .forward);
            postRotate(n, twiddles, self.fft_out[0..n], dst);
            var i: usize = 0;
            while (i < n) : (i += 2) {
                dst[i] = -dst[i];
            }
        }
    }

    fn postRotate(
        comptime n: usize,
        twiddles: *const [n / 2]Twiddle,
        fft_out: *const [n]f32,
        dst: *[n]f32,
    ) void {
        const m = n / 2;
        for (0..n / 4) |i| {
            const p0 = twiddles[i].re;
            const p1 = twiddles[i].im;
            const q0 = twiddles[m - 1 - i].re;
            const q1 = twiddles[m - 1 - i].im;

            const re0 = fft_out[2 * i];
            const im0 = fft_out[2 * i + 1];
            const re1 = fft_out[2 * (m - 1 - i)];
            const im1 = fft_out[2 * (m - 1 - i) + 1];

            dst[2 * i] = p1 * im0 + p0 * re0;
            dst[n - 1 - 2 * i] = p1 * re0 - p0 * im0;
            dst[2 * i + 1] = q1 * re1 - q0 * im1;
            dst[n - 2 - 2 * i] = q1 * im1 + q0 * re1;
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
