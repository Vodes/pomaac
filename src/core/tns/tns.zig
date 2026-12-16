//! ISO/IEC 14496-3 AAC-LC Temporal Noise Shaping (TNS) / LPC analysis,
//! reflection-coefficient quantization, and in-place spectral FIR filtering
//! (zero heap allocations).
//!
//! Pipeline order (exact mirror of ISO/IEC 14496-3 Figure 4.21 decoder order):
//!   Decoder: Dequant -> Rescale -> M/S -> PNS -> IS -> TNS synthesis (IIR) -> IMDCT
//!   Encoder: MDCT -> TNS analysis (FIR, per channel) -> M/S & IS -> Quantization
//!
//! Note: LFE channels must never enable TNS.

const std = @import("std");
const mdct = @import("../mdct/mdct.zig");
const frame = @import("../bitstream/frame.zig");
const simd = @import("../simd/ops.zig");

/// Maximum TNS filter order supported by ISO/IEC 14496-3 bitstream storage.
pub const max_order: usize = 20;
/// AAC-LC long-block maximum TNS LPC order.
pub const max_order_long: usize = 12;
/// AAC-LC short-block maximum TNS LPC order.
pub const max_order_short: usize = 7;

/// Bitstream coefficient resolution (in bits): 4 for long blocks (`coef_res` bit = 1),
/// 3 for short blocks (`coef_res` bit = 0).
pub const coef_res_long: u4 = 4;
pub const coef_res_short: u4 = 3;

const min_pred_gain_long: f32 = 1.4;
const min_pred_gain_short: f32 = 1.35;
const min_energy_gain_long: f32 = 1.4;
const min_energy_gain_short: f32 = 1.35;
const max_reflection_pole: f32 = 0.80;
const min_tap_marginal_gain: f32 = 1.015;
const split_freq_hz_long: f32 = 6000.0;
const split_acf_divergence: f64 = 0.65;

const primary_start_hz_long: f32 = 1500.0;
const retry_start_hz_long: f32 = 2500.0;
const primary_start_hz_short: f32 = 2000.0;
const retry_start_hz_short: f32 = 3500.0;
const analysis_end_hz: f32 = 16000.0;

const whiten_pole_long: f32 = 0.85;
const whiten_pole_short: f32 = 0.70;
const whiten_floor_ratio: f32 = 1e-3;
const energy_epsilon: f64 = 1e-20;

fn makeLagWindow(comptime order: usize, comptime bandwidth: f64) [order + 1]f64 {
    @setEvalBranchQuota(2000);
    var table: [order + 1]f64 = undefined;
    table[0] = 1.0;
    for (1..order + 1) |i| {
        const x = bandwidth * @as(f64, @floatFromInt(i));
        table[i] = @exp(-0.5 * x * x);
    }
    return table;
}

const lag_window_long = makeLagWindow(max_order_long, 0.015);
const lag_window_short = makeLagWindow(max_order_short, 0.030);

/// Returns ISO/IEC 14496-3 Table 4.131 `tns_max_bands` limit for AAC-LC.
pub fn tnsMaxBands(sample_rate: u32, is_short: bool) usize {
    if (is_short) {
        return switch (sample_rate) {
            96000, 88200 => 9,
            64000 => 10,
            else => 14,
        };
    }
    return switch (sample_rate) {
        96000, 88200 => 31,
        64000 => 34,
        48000 => 40,
        44100 => 42,
        32000 => 51,
        24000, 22050 => 46,
        16000, 12000, 11025 => 42,
        8000 => 39,
        else => 40,
    };
}

/// Active TNS filter span covering a specific `(window, band)` without copying filter coefficients.
pub const ActiveFilterSpan = struct {
    coef_res: u4,
    start_band: usize,
    end_band: usize,
    filter: *const frame.TnsFilter,

    pub fn eql(a: ActiveFilterSpan, b: ActiveFilterSpan) bool {
        if (a.coef_res != b.coef_res or
            a.start_band != b.start_band or
            a.end_band != b.end_band or
            a.filter.order != b.filter.order or
            a.filter.direction != b.filter.direction)
        {
            return false;
        }
        return std.mem.eql(i8, a.filter.coefs[0..a.filter.order], b.filter.coefs[0..b.filter.order]);
    }
};

/// Returns the active TNS filter span covering `(w, band)` in ISO top-down band order,
/// or `null` if no active (`order > 0`) filter covers `band`.
pub fn activeFilterForBand(
    tns_data: *const frame.TnsData,
    w: usize,
    band: usize,
    num_swb: usize,
    mmm: usize,
) ?ActiveFilterSpan {
    if (!tns_data.present or band >= mmm) return null;
    const n_filt = tns_data.num_filters[w];
    if (n_filt == 0) return null;

    var bottom: usize = num_swb;
    for (0..n_filt) |f| {
        const flt = &tns_data.filters[w][f];
        const top = bottom;
        bottom = top -| @as(usize, flt.length);
        if (flt.order == 0) continue;
        const start_band = @min(bottom, mmm);
        const end_band = @min(top, mmm);
        if (band >= start_band and band < end_band) {
            return .{
                .coef_res = tns_data.coef_res[w],
                .start_band = start_band,
                .end_band = end_band,
                .filter = flt,
            };
        }
    }
    return null;
}

/// Summary returned by `TnsState.applyTns`.
pub const TnsResult = struct {
    active: bool = false,
    num_active_windows: u8 = 0,
    max_pred_gain: f32 = 1.0,
};

pub const TnsState = struct {
    enabled: bool = true,

    pub fn init(enabled: bool) TnsState {
        return .{ .enabled = enabled };
    }

    /// Analyzes `spectrum` (1024 MDCT lines: one 1024-line block for long/transition
    /// sequences or eight contiguous 128-line windows for `.eight_short`), applies
    /// TNS analysis FIR filtering in place where temporal shaping is beneficial,
    /// and populates `out_tns` in exact `frame.TnsData` bitstream layout.
    ///
    /// Zero heap allocations. Must be called per channel BEFORE M/S & IS stereo
    /// and BEFORE quantization; must NOT be called on LFE channels.
    pub fn applyTns(
        self: *const TnsState,
        spectrum: *[1024]f32,
        window_sequence: mdct.WindowSequence,
        swb_offsets: []const u16,
        max_sfb: u8,
        sample_rate: u32,
        out_tns: *frame.TnsData,
    ) TnsResult {
        return self.applyTnsWithMode(spectrum, window_sequence, swb_offsets, max_sfb, sample_rate, false, out_tns);
    }

    pub fn applyTnsWithMode(
        self: *const TnsState,
        spectrum: *[1024]f32,
        window_sequence: mdct.WindowSequence,
        swb_offsets: []const u16,
        max_sfb: u8,
        sample_rate: u32,
        fast_mode: bool,
        out_tns: *frame.TnsData,
    ) TnsResult {
        out_tns.reset();
        if (!self.enabled or max_sfb == 0 or swb_offsets.len < 2) {
            return .{};
        }

        const is_short = window_sequence == .eight_short;
        const num_swb = swb_offsets.len - 1;
        const max_bands = tnsMaxBands(sample_rate, is_short);
        const applied_end_sfb = @min(@as(usize, max_sfb), @min(max_bands, num_swb));
        if (applied_end_sfb == 0) return .{};

        const plan = planChannelTns(
            spectrum,
            window_sequence,
            swb_offsets,
            applied_end_sfb,
            sample_rate,
            fast_mode,
        );
        return commitChannelTns(spectrum, &plan, swb_offsets, applied_end_sfb, is_short, out_tns);
    }

    /// Joint CPE TNS analysis with stereo TNS synchronization (`TnsSync`):
    /// analyzes Left and Right channels before filtering, synchronizes matched/correlated
    /// L/R TNS filters to preserve M/S stereo compaction and IS compatibility, then commits
    /// both channels' FIR filters in place.
    pub fn applyTnsPair(
        self: *const TnsState,
        left_spec: *[1024]f32,
        right_spec: *[1024]f32,
        window_sequence: mdct.WindowSequence,
        swb_offsets: []const u16,
        max_sfb: u8,
        sample_rate: u32,
        fast_mode: bool,
        out_left: *frame.TnsData,
        out_right: *frame.TnsData,
    ) struct { left: TnsResult, right: TnsResult } {
        out_left.reset();
        out_right.reset();
        if (!self.enabled or max_sfb == 0 or swb_offsets.len < 2) {
            return .{ .left = .{}, .right = .{} };
        }

        const is_short = window_sequence == .eight_short;
        const num_swb = swb_offsets.len - 1;
        const max_bands = tnsMaxBands(sample_rate, is_short);
        const applied_end_sfb = @min(@as(usize, max_sfb), @min(max_bands, num_swb));
        if (applied_end_sfb == 0) return .{ .left = .{}, .right = .{} };

        var plan_l = planChannelTns(left_spec, window_sequence, swb_offsets, applied_end_sfb, sample_rate, fast_mode);
        var plan_r = planChannelTns(right_spec, window_sequence, swb_offsets, applied_end_sfb, sample_rate, fast_mode);

        if (!fast_mode) {
            syncStereoTnsPlans(
                left_spec,
                right_spec,
                &plan_l,
                &plan_r,
                swb_offsets,
                applied_end_sfb,
                sample_rate,
                is_short,
            );
        }

        return .{
            .left = commitChannelTns(left_spec, &plan_l, swb_offsets, applied_end_sfb, is_short, out_left),
            .right = commitChannelTns(right_spec, &plan_r, swb_offsets, applied_end_sfb, is_short, out_right),
        };
    }
};

/// Drops any TNS filter whose active span becomes empty (`bottom >= min(tns_max_bands, max_sfb)`)
/// after `max_sfb` is reduced by trailing-zero band trimming, avoiding wasted TNS header bits.
///
/// Handles single- and multi-filter (`1..3`) long blocks cleanly: upper out-of-range filters
/// above an active lower filter keep their `length` spacer with `order = 0`, and trailing
/// `order = 0` filters are stripped.
pub fn sanitizeAfterTrim(
    tns_data: *frame.TnsData,
    num_swb: usize,
    max_sfb: u8,
    sample_rate: u32,
    is_short: bool,
) void {
    if (!tns_data.present) return;

    const mmm = @min(tnsMaxBands(sample_rate, is_short), @as(usize, max_sfb));
    const num_windows: usize = if (is_short) frame.max_short_windows else 1;
    var any_active = false;

    for (0..num_windows) |w| {
        var n_filt: usize = tns_data.num_filters[w];
        if (n_filt == 0) continue;

        var bottom: usize = num_swb;
        for (0..n_filt) |f| {
            const flt = &tns_data.filters[w][f];
            const top = bottom;
            bottom = top -| @as(usize, flt.length);
            if (flt.order > 0 and bottom >= mmm) {
                flt.order = 0;
            }
        }
        while (n_filt > 0 and tns_data.filters[w][n_filt - 1].order == 0) {
            n_filt -= 1;
        }
        var win_has_active = false;
        for (0..n_filt) |f| {
            if (tns_data.filters[w][f].order > 0) {
                win_has_active = true;
                break;
            }
        }
        if (!win_has_active) {
            tns_data.num_filters[w] = 0;
        } else {
            tns_data.num_filters[w] = @intCast(n_filt);
            any_active = true;
        }
    }

    if (!any_active) {
        tns_data.reset();
    }
}

/// Quantizes a reflection coefficient `k` in `(-1, 1)` to a signed integer per
/// ISO/IEC 14496-3 Section 4.6.9.2 (`coef_res` = 3 or 4 bits).
pub fn quantizeReflection(k: f32, coef_res: u4) i8 {
    std.debug.assert(coef_res == 3 or coef_res == 4);
    if (!std.math.isFinite(k)) return 0;
    const half_levels: f64 = @floatFromInt(@as(u32, 1) << (coef_res - 1));
    const iqfac: f64 = (half_levels - 0.5) / (std.math.pi * 0.5);
    const iqfac_m: f64 = (half_levels + 0.5) / (std.math.pi * 0.5);

    const clamped: f64 = std.math.clamp(@as(f64, k), -0.99999, 0.99999);
    const angle: f64 = std.math.asin(clamped);
    const scale: f64 = if (clamped < 0.0) iqfac_m else iqfac;
    const rounded: f64 = @round(angle * scale);

    const min_q: i8 = -(@as(i8, 1) << @intCast(coef_res - 1));
    const max_q: i8 = (@as(i8, 1) << @intCast(coef_res - 1)) - 1;
    return @intFromFloat(std.math.clamp(
        rounded,
        @as(f64, @floatFromInt(min_q)),
        @as(f64, @floatFromInt(max_q)),
    ));
}

/// Dequantizes a signed TNS reflection coefficient `q` per ISO/IEC 14496-3
/// Section 4.6.9.2 (`coef_res` = 3 or 4 bits).
pub fn dequantizeReflection(q: i8, coef_res: u4) f32 {
    std.debug.assert(coef_res == 3 or coef_res == 4);
    if (q == 0) return 0.0;
    const half_levels: f64 = @floatFromInt(@as(u32, 1) << (coef_res - 1));
    const denom: f64 = if (q < 0) half_levels + 0.5 else half_levels - 0.5;
    const angle: f64 = @as(f64, @floatFromInt(q)) * (std.math.pi * 0.5) / denom;
    return @floatCast(@sin(angle));
}

/// Converts reflection coefficients `k[0..order]` into direct-form LPC taps
/// `a[0..order]` (`A(z) = 1 + sum_{i=1..order} a[i-1] * z^-i`) via the ISO
/// step-up recursion.
pub fn reflectionToLpc(reflections: []const f32, out_lpc: []f32) void {
    const order = reflections.len;
    std.debug.assert(order <= max_order);
    std.debug.assert(out_lpc.len == order);
    if (order == 0) return;

    var prev: [max_order]f32 = @splat(0.0);
    out_lpc[0] = reflections[0];
    for (1..order) |stage| {
        const k = reflections[stage];
        @memcpy(prev[0..stage], out_lpc[0..stage]);
        for (0..stage) |i| {
            out_lpc[i] = prev[i] + k * prev[stage - 1 - i];
        }
        out_lpc[stage] = k;
    }
}

/// Applies the all-pole TNS synthesis IIR filter (exact ISO/IEC 14496-3 decoder
/// inverse of TNS analysis FIR) in place:
///   `x[n] = y[n] - sum_{i=1..order} lpc[i - 1] * x[n - i * inc]`
pub fn applyInverseIir(spec: []f32, lpc: []const f32, direction_down: bool) void {
    const order = lpc.len;
    std.debug.assert(order <= max_order);
    if (order == 0 or spec.len == 0) return;

    var delay: [max_order]f32 = @splat(0.0);
    if (!direction_down) {
        for (spec) |*sample_ptr| {
            var x = sample_ptr.*;
            for (0..order) |i| {
                x -= lpc[i] * delay[i];
            }
            var i: usize = order - 1;
            while (i > 0) : (i -= 1) {
                delay[i] = delay[i - 1];
            }
            delay[0] = x;
            sample_ptr.* = x;
        }
    } else {
        var idx: usize = spec.len;
        while (idx > 0) {
            idx -= 1;
            var x = spec[idx];
            for (0..order) |i| {
                x -= lpc[i] * delay[i];
            }
            var i: usize = order - 1;
            while (i > 0) : (i -= 1) {
                delay[i] = delay[i - 1];
            }
            delay[0] = x;
            spec[idx] = x;
        }
    }
}

/// Full ISO/IEC 14496-3 Section 4.6.9.2 decoder-side TNS synthesis pass over
/// `spectrum`, interpreting `tns_data` identically to a compliant AAC-LC decoder.
pub fn applyDecoderTns(
    spectrum: *[1024]f32,
    tns_data: *const frame.TnsData,
    swb_offsets: []const u16,
    max_sfb: u8,
    sample_rate: u32,
    is_short: bool,
) void {
    if (!tns_data.present or max_sfb == 0 or swb_offsets.len < 2) return;

    const num_swb = swb_offsets.len - 1;
    const mmm = @min(tnsMaxBands(sample_rate, is_short), @as(usize, max_sfb));
    const num_windows: usize = if (is_short) frame.max_short_windows else 1;
    const win_stride: usize = if (is_short) 128 else 1024;

    for (0..num_windows) |w| {
        var bottom: usize = num_swb;
        const n_filt = tns_data.num_filters[w];
        const res = tns_data.coef_res[w];
        for (0..n_filt) |f| {
            const flt = &tns_data.filters[w][f];
            const top = bottom;
            bottom = top -| @as(usize, flt.length);
            const order: usize = flt.order;
            if (order == 0) continue;

            const start_band = @min(bottom, mmm);
            const end_band = @min(top, mmm);
            const start_line: usize = swb_offsets[start_band];
            const end_line: usize = swb_offsets[end_band];
            if (end_line <= start_line) continue;

            var k_deq: [max_order]f32 = @splat(0.0);
            var lpc: [max_order]f32 = @splat(0.0);
            for (0..order) |i| {
                k_deq[i] = dequantizeReflection(flt.coefs[i], res);
            }
            reflectionToLpc(k_deq[0..order], lpc[0..order]);

            const base = w * win_stride;
            applyInverseIir(spectrum[base + start_line .. base + end_line], lpc[0..order], flt.direction);
        }
    }
}

/// Maps a frequency in Hz to the nearest SFB boundary in `swb_offsets`.
fn frequencyToSfb(freq_hz: f32, sample_rate: u32, swb_offsets: []const u16) usize {
    const num_swb = swb_offsets.len - 1;
    const max_line: f32 = @floatFromInt(swb_offsets[num_swb]);
    const nyquist: f32 = @as(f32, @floatFromInt(sample_rate)) * 0.5;
    if (!std.math.isFinite(freq_hz) or freq_hz <= 0.0) return 0;
    if (freq_hz >= nyquist) return num_swb;

    const target_line: i32 = @intFromFloat(@floor((freq_hz / nyquist) * max_line + 0.5));
    if (target_line >= @as(i32, @intCast(swb_offsets[num_swb]))) return num_swb;

    var band: usize = 0;
    while (band < num_swb and @as(i32, swb_offsets[band + 1]) <= target_line) {
        band += 1;
    }
    const left_dist = target_line - @as(i32, swb_offsets[band]);
    const right_dist = @as(i32, swb_offsets[band + 1]) - target_line;
    return if (left_dist <= right_dist) band else band + 1;
}

/// Zero-phase spectral envelope whitening over `src` so autocorrelation measures
/// temporal envelope modulation evenly across frequency bands rather than being
/// dominated by low-mid spectral tilt.
fn whitenSpectrum(src: []const f32, dst: []f32, pole: f32) bool {
    const n = src.len;
    std.debug.assert(n <= 1024 and dst.len == n);
    if (n == 0) return false;

    var env: [1024]f32 = undefined;
    const alpha: f32 = 1.0 - pole;

    // Forward 3-pole magnitude smoothing (unity DC gain, steady-state left boundary).
    const first_mag = @abs(src[0]);
    var s0: f32 = first_mag;
    var s1: f32 = first_mag;
    var s2: f32 = first_mag;
    for (0..n) |i| {
        const mag = @abs(src[i]);
        s0 = alpha * mag + pole * s0;
        s1 = alpha * s0 + pole * s1;
        s2 = alpha * s1 + pole * s2;
        env[i] = s2;
    }

    // Backward 3-pole pass for zero-phase envelope estimation (steady-state right boundary).
    const last_env = env[n - 1];
    s0 = last_env;
    s1 = last_env;
    s2 = last_env;
    var max_env: f32 = 0.0;
    var i: usize = n;
    while (i > 0) {
        i -= 1;
        s0 = alpha * env[i] + pole * s0;
        s1 = alpha * s0 + pole * s1;
        s2 = alpha * s1 + pole * s2;
        env[i] = s2;
        if (s2 > max_env) max_env = s2;
    }

    if (max_env <= 1e-20 or !std.math.isFinite(max_env)) {
        @memset(dst, 0.0);
        return false;
    }

    const env_floor = max_env * whiten_floor_ratio;
    const floor_v: simd.F32x8 = @splat(env_floor);
    var k: usize = 0;
    while (k + 8 <= n) : (k += 8) {
        const s_v: simd.F32x8 = src[k..][0..8].*;
        const e_v: simd.F32x8 = env[k..][0..8].*;
        dst[k..][0..8].* = s_v / @max(e_v, floor_v);
    }
    while (k < n) : (k += 1) {
        const denom = @max(env[k], env_floor);
        dst[k] = src[k] / denom;
    }
    return true;
}

/// Computes lag-windowed autocorrelation and runs Schur / Levinson-Durbin
/// recursion to produce reflection coefficients and prediction gain `r[0] / err`.
fn computeReflections(
    samples: []const f32,
    lag_window: []const f64,
    out_reflections: []f32,
) f32 {
    const order = out_reflections.len;
    std.debug.assert(order <= max_order_long);
    std.debug.assert(lag_window.len == order + 1);
    @memset(out_reflections, 0.0);

    if (samples.len <= order) return 1.0;

    var r: [max_order_long + 1]f64 = @splat(0.0);
    const num_lags = order + 1;
    var lag: usize = 0;
    while (lag + 4 <= num_lags) : (lag += 4) {
        const common_len = samples.len - (lag + 3);
        var a0: simd.F32x8 = @splat(0.0);
        var a1: simd.F32x8 = @splat(0.0);
        var a2: simd.F32x8 = @splat(0.0);
        var a3: simd.F32x8 = @splat(0.0);
        var j: usize = 0;
        while (j + 8 <= common_len) : (j += 8) {
            const x: simd.F32x8 = samples[j..][0..8].*;
            const y0: simd.F32x8 = samples[j + lag ..][0..8].*;
            const y1: simd.F32x8 = samples[j + lag + 1 ..][0..8].*;
            const y2: simd.F32x8 = samples[j + lag + 2 ..][0..8].*;
            const y3: simd.F32x8 = samples[j + lag + 3 ..][0..8].*;
            a0 = simd.mulAdd(simd.F32x8, x, y0, a0);
            a1 = simd.mulAdd(simd.F32x8, x, y1, a1);
            a2 = simd.mulAdd(simd.F32x8, x, y2, a2);
            a3 = simd.mulAdd(simd.F32x8, x, y3, a3);
        }
        var s0: f64 = @reduce(.Add, a0);
        var s1: f64 = @reduce(.Add, a1);
        var s2: f64 = @reduce(.Add, a2);
        var s3: f64 = @reduce(.Add, a3);
        for (j..samples.len - lag) |t| s0 += @as(f64, samples[t]) * @as(f64, samples[t + lag]);
        for (j..samples.len - (lag + 1)) |t| s1 += @as(f64, samples[t]) * @as(f64, samples[t + lag + 1]);
        for (j..samples.len - (lag + 2)) |t| s2 += @as(f64, samples[t]) * @as(f64, samples[t + lag + 2]);
        for (j..samples.len - (lag + 3)) |t| s3 += @as(f64, samples[t]) * @as(f64, samples[t + lag + 3]);
        r[lag] = s0 * lag_window[lag];
        r[lag + 1] = s1 * lag_window[lag + 1];
        r[lag + 2] = s2 * lag_window[lag + 2];
        r[lag + 3] = s3 * lag_window[lag + 3];
    }
    while (lag < num_lags) : (lag += 1) {
        const overlap = samples.len - lag;
        var a0: simd.F32x8 = @splat(0.0);
        var j: usize = 0;
        while (j + 8 <= overlap) : (j += 8) {
            const x: simd.F32x8 = samples[j..][0..8].*;
            const y: simd.F32x8 = samples[j + lag ..][0..8].*;
            a0 = simd.mulAdd(simd.F32x8, x, y, a0);
        }
        var sum: f64 = @reduce(.Add, a0);
        while (j < overlap) : (j += 1) {
            sum += @as(f64, samples[j]) * @as(f64, samples[j + lag]);
        }
        r[lag] = sum * lag_window[lag];
    }

    if (r[0] <= energy_epsilon or !std.math.isFinite(r[0])) {
        return 1.0;
    }

    // Schur algorithm (algebraically identical to Levinson-Durbin for reflection
    // coefficients and residual error energy).
    var fwd: [max_order_long]f64 = @splat(0.0);
    var bwd: [max_order_long]f64 = @splat(0.0);
    for (0..order) |i| {
        fwd[i] = r[i];
        bwd[i] = r[i + 1];
    }

    for (0..order) |stage| {
        if (fwd[0] <= energy_epsilon) break;
        const k = std.math.clamp(-bwd[stage] / fwd[0], -0.99999, 0.99999);
        out_reflections[stage] = @floatCast(k);

        const remaining = order - stage;
        for (0..remaining) |j| {
            const f = fwd[j];
            const b = bwd[stage + j];
            fwd[j] = f + k * b;
            bwd[stage + j] = b + k * f;
        }
    }

    const err = @max(fwd[0], energy_epsilon);
    const gain = r[0] / err;
    if (!std.math.isFinite(gain) or gain < 1.0) return 1.0;
    return @floatCast(gain);
}

fn sumEnergy(slice: []const f32) f64 {
    var acc_v: simd.F64x4 = @splat(0.0);
    var i: usize = 0;
    while (i + 4 <= slice.len) : (i += 4) {
        const v: simd.F32x4 = slice[i..][0..4].*;
        const d: simd.F64x4 = @floatCast(v);
        acc_v = simd.mulAdd(simd.F64x4, d, d, acc_v);
    }
    var acc: f64 = @reduce(.Add, acc_v);
    while (i < slice.len) : (i += 1) {
        const d: f64 = slice[i];
        acc += d * d;
    }
    return acc;
}

/// Out-of-place bidirectional TNS analysis FIR in a single vectorized pass without
/// delay-line shifts; when `compute_energy` is true, also returns filtered output energy.
/// - Upward (`direction_down == false`):   `y[n] = x[n] + sum(a[i] * x[n - 1 - i])`
/// - Downward (`direction_down == true`):  `y[n] = x[n] + sum(a[i] * x[n + 1 + i])`
fn applyAnalysisFirOutOfPlace(
    comptime compute_energy: bool,
    src: []const f32,
    dst: []f32,
    lpc: []const f32,
    direction_down: bool,
) f64 {
    const order = lpc.len;
    std.debug.assert(src.len == dst.len and order <= max_order);
    if (order == 0) {
        @memcpy(dst, src);
        return if (compute_energy) sumEnergy(dst) else 0.0;
    }

    var e_acc: simd.F64x4 = @splat(0.0);
    var e_scalar: f64 = 0.0;

    if (!direction_down) {
        const head = @min(order, src.len);
        for (0..head) |n| {
            var y = src[n];
            for (0..n) |i| {
                y += lpc[i] * src[n - 1 - i];
            }
            dst[n] = y;
            if (compute_energy) {
                const yd: f64 = y;
                e_scalar += yd * yd;
            }
        }

        var n: usize = head;
        while (n + 8 <= src.len) : (n += 8) {
            var vy: simd.F32x8 = src[n..][0..8].*;
            for (0..order) |i| {
                const tap: simd.F32x8 = @splat(lpc[i]);
                const x_prev: simd.F32x8 = src[n - 1 - i ..][0..8].*;
                vy = simd.mulAdd(simd.F32x8, tap, x_prev, vy);
            }
            dst[n..][0..8].* = vy;
            if (compute_energy) {
                const lo_f: simd.F32x4 = @shuffle(f32, vy, undefined, [4]i32{ 0, 1, 2, 3 });
                const hi_f: simd.F32x4 = @shuffle(f32, vy, undefined, [4]i32{ 4, 5, 6, 7 });
                const lo_d: simd.F64x4 = @floatCast(lo_f);
                const hi_d: simd.F64x4 = @floatCast(hi_f);
                e_acc = simd.mulAdd(simd.F64x4, lo_d, lo_d, e_acc);
                e_acc = simd.mulAdd(simd.F64x4, hi_d, hi_d, e_acc);
            }
        }

        while (n < src.len) : (n += 1) {
            var y = src[n];
            for (0..order) |i| {
                y += lpc[i] * src[n - 1 - i];
            }
            dst[n] = y;
            if (compute_energy) {
                const yd: f64 = y;
                e_scalar += yd * yd;
            }
        }
    } else {
        const body_end: usize = src.len -| order;
        var n: usize = 0;
        while (n + 8 <= body_end) : (n += 8) {
            var vy: simd.F32x8 = src[n..][0..8].*;
            for (0..order) |i| {
                const tap: simd.F32x8 = @splat(lpc[i]);
                const x_next: simd.F32x8 = src[n + 1 + i ..][0..8].*;
                vy = simd.mulAdd(simd.F32x8, tap, x_next, vy);
            }
            dst[n..][0..8].* = vy;
            if (compute_energy) {
                const lo_f: simd.F32x4 = @shuffle(f32, vy, undefined, [4]i32{ 0, 1, 2, 3 });
                const hi_f: simd.F32x4 = @shuffle(f32, vy, undefined, [4]i32{ 4, 5, 6, 7 });
                const lo_d: simd.F64x4 = @floatCast(lo_f);
                const hi_d: simd.F64x4 = @floatCast(hi_f);
                e_acc = simd.mulAdd(simd.F64x4, lo_d, lo_d, e_acc);
                e_acc = simd.mulAdd(simd.F64x4, hi_d, hi_d, e_acc);
            }
        }

        while (n < src.len) : (n += 1) {
            var y = src[n];
            const max_i = @min(order, src.len - 1 - n);
            for (0..max_i) |i| {
                y += lpc[i] * src[n + 1 + i];
            }
            dst[n] = y;
            if (compute_energy) {
                const yd: f64 = y;
                e_scalar += yd * yd;
            }
        }
    }

    return if (compute_energy) e_scalar + @reduce(.Add, e_acc) else 0.0;
}

inline fn applyAnalysisFirOutOfPlaceAndEnergy(
    src: []const f32,
    dst: []f32,
    lpc: []const f32,
    direction_down: bool,
) f64 {
    return applyAnalysisFirOutOfPlace(true, src, dst, lpc, direction_down);
}

/// Computes the participation ratio `(sum x^2)^2 / sum x^4` (effective number of
/// active spectral lines) so narrowband stationary sinusoids cannot overfit a
/// high-order LPC filter and smear ringing into adjacent silent bins.
fn effectiveSpectralLines(slice: []const f32) f64 {
    var acc2: simd.F32x8 = @splat(0.0);
    var acc4: simd.F32x8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= slice.len) : (i += 8) {
        const v: simd.F32x8 = slice[i..][0..8].*;
        const p2 = v * v;
        acc2 += p2;
        acc4 = simd.mulAdd(simd.F32x8, p2, p2, acc4);
    }
    var sum2: f64 = @reduce(.Add, acc2);
    var sum4: f64 = @reduce(.Add, acc4);
    while (i < slice.len) : (i += 1) {
        const d: f64 = slice[i];
        const p2 = d * d;
        sum2 += p2;
        sum4 += p2 * p2;
    }
    if (sum4 <= energy_epsilon) return 0.0;
    return (sum2 * sum2) / sum4;
}

/// Damps sharp reflection poles (`max|k| > max_reflection_pole`) uniformly so the
/// decoder all-pole IIR synthesis filter stays well inside the unit circle and cannot
/// amplify quantization noise into audible ringing.
fn dampReflections(reflections: []f32) void {
    var max_abs: f32 = 0.0;
    for (reflections) |k| {
        const a = @abs(k);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs > max_reflection_pole) {
        const scale = max_reflection_pole / max_abs;
        for (reflections) |*k| {
            k.* *= scale;
        }
    }
}

const QuantizedFilterFit = struct {
    order: usize = 0,
    coefs: [max_order_long]i8 = @splat(0),
    lpc: [max_order_long]f32 = @splat(0.0),
    post_q_gain: f32 = 1.0,
};

/// Quantizes `reflections` at `coef_res` (3 or 4 bits), prunes trailing zero and
/// negligible-gain taps, computes exact post-quantization prediction gain, and builds
/// decoder-matched LPC taps.
fn quantizeAndPruneReflections(reflections: []const f32, coef_res: u4) QuantizedFilterFit {
    const order = reflections.len;
    var fit: QuantizedFilterFit = .{};
    var k_deq: [max_order_long]f32 = @splat(0.0);

    for (0..order) |i| {
        const q = quantizeReflection(reflections[i], coef_res);
        fit.coefs[i] = q;
        k_deq[i] = dequantizeReflection(q, coef_res);
    }

    var retained: usize = order;
    while (retained > 0) {
        const q = fit.coefs[retained - 1];
        if (q == 0) {
            retained -= 1;
            continue;
        }
        const k = k_deq[retained - 1];
        const marginal_gain = 1.0 / @max(1.0 - k * k, 1e-6);
        if (retained > 2 and marginal_gain < min_tap_marginal_gain) {
            fit.coefs[retained - 1] = 0;
            k_deq[retained - 1] = 0.0;
            retained -= 1;
            continue;
        }
        break;
    }

    if (retained == 0) return fit;

    var gain: f64 = 1.0;
    for (0..retained) |i| {
        const k: f64 = k_deq[i];
        gain /= @max(1.0 - k * k, 1e-6);
    }
    fit.order = retained;
    fit.post_q_gain = @floatCast(@min(gain, 1e6));
    reflectionToLpc(k_deq[0..retained], fit.lpc[0..retained]);
    return fit;
}

/// Evaluates normalized lag-1..4 autocorrelation on `slice` in a single vectorized pass
/// to measure whether lower and upper spectral regions have divergent temporal envelopes.
fn computeNormalizedLags4(slice: []const f32, out: *[4]f64) bool {
    if (slice.len <= 8) return false;
    var r0_v: simd.F64x4 = @splat(0.0);
    var r1_v: simd.F64x4 = @splat(0.0);
    var r2_v: simd.F64x4 = @splat(0.0);
    var r3_v: simd.F64x4 = @splat(0.0);
    var r4_v: simd.F64x4 = @splat(0.0);

    var j: usize = 0;
    const vec_limit = slice.len - 4;
    while (j + 4 <= vec_limit) : (j += 4) {
        const x0: simd.F64x4 = @floatCast(@as(simd.F32x4, slice[j..][0..4].*));
        const x1: simd.F64x4 = @floatCast(@as(simd.F32x4, slice[j + 1 ..][0..4].*));
        const x2: simd.F64x4 = @floatCast(@as(simd.F32x4, slice[j + 2 ..][0..4].*));
        const x3: simd.F64x4 = @floatCast(@as(simd.F32x4, slice[j + 3 ..][0..4].*));
        const x4: simd.F64x4 = @floatCast(@as(simd.F32x4, slice[j + 4 ..][0..4].*));
        r0_v = simd.mulAdd(simd.F64x4, x0, x0, r0_v);
        r1_v = simd.mulAdd(simd.F64x4, x0, x1, r1_v);
        r2_v = simd.mulAdd(simd.F64x4, x0, x2, r2_v);
        r3_v = simd.mulAdd(simd.F64x4, x0, x3, r3_v);
        r4_v = simd.mulAdd(simd.F64x4, x0, x4, r4_v);
    }

    var r0: f64 = @reduce(.Add, r0_v);
    var r1: f64 = @reduce(.Add, r1_v);
    var r2: f64 = @reduce(.Add, r2_v);
    var r3: f64 = @reduce(.Add, r3_v);
    var r4: f64 = @reduce(.Add, r4_v);

    while (j < slice.len) : (j += 1) {
        const x0: f64 = slice[j];
        r0 += x0 * x0;
        if (j + 1 < slice.len) r1 += x0 * @as(f64, slice[j + 1]);
        if (j + 2 < slice.len) r2 += x0 * @as(f64, slice[j + 2]);
        if (j + 3 < slice.len) r3 += x0 * @as(f64, slice[j + 3]);
        if (j + 4 < slice.len) r4 += x0 * @as(f64, slice[j + 4]);
    }
    if (r0 <= energy_epsilon or !std.math.isFinite(r0)) return false;
    const inv_r0 = 1.0 / r0;
    out[0] = r1 * inv_r0;
    out[1] = r2 * inv_r0;
    out[2] = r3 * inv_r0;
    out[3] = r4 * inv_r0;
    return true;
}

const SectionFit = struct {
    active: bool = false,
    filter: frame.TnsFilter = .{},
    lpc: [max_order_long]f32 = @splat(0.0),
    pred_gain: f32 = 1.0,
    src_energy: f64 = 0.0,
    flt_energy: f64 = 0.0,
};

fn evalFilterOnSlice(
    src_slice: []const f32,
    lpc: []const f32,
    allow_down: bool,
    prefer_down: bool,
    scratch: *[1024]f32,
) struct { flt_energy: f64, direction_down: bool } {
    const dst = scratch[0..src_slice.len];
    const e_up = applyAnalysisFirOutOfPlaceAndEnergy(src_slice, dst, lpc, false);
    if (!allow_down) {
        return .{ .flt_energy = e_up, .direction_down = false };
    }
    const e_down = applyAnalysisFirOutOfPlaceAndEnergy(src_slice, dst, lpc, true);
    // Slight preference for upward unless downward gives a real energy reduction (or LONG_STOP).
    const down_bias: f64 = if (prefer_down) 1.0 else 0.985;
    if (e_down < e_up * down_bias) {
        return .{ .flt_energy = e_down, .direction_down = true };
    }
    return .{ .flt_energy = e_up, .direction_down = false };
}

/// Fits a single TNS filter over `[start_sfb .. end_sfb)` at `coef_res`, without mutating `win_spec`.
fn fitSectionFilter(
    win_spec: []const f32,
    whitened: []const f32,
    swb_offsets: []const u16,
    start_sfb: usize,
    end_sfb: usize,
    top_sfb: usize,
    order: usize,
    coef_res: u4,
    lag_win: []const f64,
    min_pred_gain: f32,
    min_energy_gain: f64,
    allow_down: bool,
    prefer_down: bool,
    scratch: *[1024]f32,
) SectionFit {
    if (end_sfb <= start_sfb or top_sfb <= start_sfb) return .{};
    const start_line: usize = swb_offsets[start_sfb];
    const end_line: usize = swb_offsets[end_sfb];
    if (end_line <= start_line or (end_line - start_line) <= order * 2) return .{};

    const w_slice = whitened[start_line..end_line];
    if (effectiveSpectralLines(w_slice) < @as(f64, @floatFromInt(order * 2))) return .{};

    var reflections: [max_order_long]f32 = @splat(0.0);
    const pred_gain = computeReflections(w_slice, lag_win[0 .. order + 1], reflections[0..order]);
    if (pred_gain <= min_pred_gain) return .{};

    dampReflections(reflections[0..order]);
    const qfit = quantizeAndPruneReflections(reflections[0..order], coef_res);
    if (qfit.order == 0 or qfit.post_q_gain < min_pred_gain * 0.90) return .{};

    const src_slice = win_spec[start_line..end_line];
    const src_energy = sumEnergy(src_slice);
    if (src_energy <= energy_epsilon) return .{};

    const eval = evalFilterOnSlice(src_slice, qfit.lpc[0..qfit.order], allow_down, prefer_down, scratch);
    if (src_energy < eval.flt_energy * min_energy_gain) return .{};

    var flt: frame.TnsFilter = .{
        .length = @intCast(top_sfb - start_sfb),
        .order = @intCast(qfit.order),
        .direction = eval.direction_down,
    };
    @memcpy(flt.coefs[0..qfit.order], qfit.coefs[0..qfit.order]);

    return .{
        .active = true,
        .filter = flt,
        .lpc = qfit.lpc,
        .pred_gain = pred_gain,
        .src_energy = src_energy,
        .flt_energy = eval.flt_energy,
    };
}

const WindowTnsPlan = struct {
    num_filters: u2 = 0,
    coef_res: u4 = 4,
    filters: [frame.max_tns_filters]frame.TnsFilter = @splat(.{}),
    lpc: [frame.max_tns_filters][max_order_long]f32 = @splat(@splat(0.0)),
    max_pred_gain: f32 = 1.0,
    src_energy: f64 = 0.0,
    flt_energy: f64 = 0.0,
};

const ChannelTnsPlan = struct {
    windows: [frame.max_short_windows]WindowTnsPlan = @splat(.{}),
};

const RawFilterAnalysis = struct {
    reflections: [max_order_long]f32 = @splat(0.0),
    order: usize = 0,
    pred_gain: f32 = 1.0,
    valid: bool = false,
};

fn evaluateReflectionsOnWindow(
    win_spec: []const f32,
    swb_offsets: []const u16,
    applied_end_sfb: usize,
    primary_start_sfb: usize,
    retry_start_sfb: usize,
    reflections: []const f32,
    pred_gain: f32,
    min_pred_gain: f32,
    min_energy_gain: f64,
    allow_down: bool,
    prefer_down: bool,
    coef_res: u4,
    scratch: *[1024]f32,
) WindowTnsPlan {
    var plan: WindowTnsPlan = .{ .coef_res = coef_res };
    const num_swb = swb_offsets.len - 1;
    const qfit = quantizeAndPruneReflections(reflections, coef_res);
    if (qfit.order == 0 or qfit.post_q_gain < min_pred_gain * 0.90) return plan;

    const candidates = [_]usize{ primary_start_sfb, retry_start_sfb };
    for (candidates, 0..) |start_sfb, attempt| {
        if (attempt > 0 and (start_sfb <= primary_start_sfb or start_sfb >= applied_end_sfb)) continue;
        const start_line: usize = swb_offsets[start_sfb];
        const end_line: usize = swb_offsets[applied_end_sfb];
        if (end_line <= start_line or (end_line - start_line) <= qfit.order) continue;

        const src_slice = win_spec[start_line..end_line];
        const src_energy = sumEnergy(src_slice);
        if (src_energy <= energy_epsilon) continue;

        const eval = evalFilterOnSlice(src_slice, qfit.lpc[0..qfit.order], allow_down, prefer_down, scratch);
        if (src_energy >= eval.flt_energy * min_energy_gain) {
            plan.num_filters = 1;
            plan.filters[0] = .{
                .length = @intCast(num_swb - start_sfb),
                .order = @intCast(qfit.order),
                .direction = eval.direction_down,
            };
            @memcpy(plan.filters[0].coefs[0..qfit.order], qfit.coefs[0..qfit.order]);
            plan.lpc[0] = qfit.lpc;
            plan.max_pred_gain = pred_gain;
            plan.src_energy = src_energy;
            plan.flt_energy = eval.flt_energy;
            return plan;
        }
    }
    return plan;
}

fn planSingleFilterWindow(
    win_spec: []const f32,
    whitened: []const f32,
    swb_offsets: []const u16,
    applied_end_sfb: usize,
    sample_rate: u32,
    is_short: bool,
    allow_down: bool,
    prefer_down: bool,
    coef_res: u4,
    scratch: *[1024]f32,
    out_raw: ?*RawFilterAnalysis,
) WindowTnsPlan {
    const plan: WindowTnsPlan = .{ .coef_res = coef_res };
    const order: usize = if (is_short) max_order_short else max_order_long;
    const min_pred_gain: f32 = if (is_short) min_pred_gain_short else min_pred_gain_long;
    const min_energy_gain: f64 = if (is_short) min_energy_gain_short else min_energy_gain_long;
    const lag_win: []const f64 = if (is_short) &lag_window_short else &lag_window_long;

    const primary_start_sfb = frequencyToSfb(
        if (is_short) primary_start_hz_short else primary_start_hz_long,
        sample_rate,
        swb_offsets,
    );
    const retry_start_sfb = frequencyToSfb(
        if (is_short) retry_start_hz_short else retry_start_hz_long,
        sample_rate,
        swb_offsets,
    );
    if (applied_end_sfb <= primary_start_sfb) return plan;

    var analysis_end_sfb = @min(applied_end_sfb, frequencyToSfb(analysis_end_hz, sample_rate, swb_offsets));
    if (analysis_end_sfb <= primary_start_sfb) analysis_end_sfb = applied_end_sfb;

    const analysis_start_line: usize = swb_offsets[primary_start_sfb];
    const analysis_end_line: usize = swb_offsets[analysis_end_sfb];
    if (analysis_end_line <= analysis_start_line or (analysis_end_line - analysis_start_line) <= order * 2) {
        return plan;
    }

    const analysis_slice = whitened[analysis_start_line..analysis_end_line];
    if (effectiveSpectralLines(analysis_slice) < @as(f64, @floatFromInt(order * 2))) {
        return plan;
    }

    var reflections: [max_order_long]f32 = @splat(0.0);
    const pred_gain = computeReflections(analysis_slice, lag_win, reflections[0..order]);
    if (pred_gain <= min_pred_gain) return plan;

    dampReflections(reflections[0..order]);
    const result = evaluateReflectionsOnWindow(
        win_spec,
        swb_offsets,
        applied_end_sfb,
        primary_start_sfb,
        retry_start_sfb,
        reflections[0..order],
        pred_gain,
        min_pred_gain,
        min_energy_gain,
        allow_down,
        prefer_down,
        coef_res,
        scratch,
    );
    if (out_raw) |raw| {
        if (result.num_filters == 1) {
            raw.* = .{
                .reflections = reflections,
                .order = order,
                .pred_gain = pred_gain,
                .valid = true,
            };
        }
    }
    return result;
}

fn planLongWindowTns(
    win_spec: []const f32,
    swb_offsets: []const u16,
    applied_end_sfb: usize,
    sample_rate: u32,
    window_sequence: mdct.WindowSequence,
    fast_mode: bool,
) WindowTnsPlan {
    var whitened: [1024]f32 = undefined;
    if (!whitenSpectrum(win_spec, whitened[0..win_spec.len], whiten_pole_long)) {
        return .{};
    }

    var scratch: [1024]f32 = undefined;
    const allow_down = !fast_mode and (window_sequence != .long_start);
    const prefer_down = window_sequence == .long_stop;

    // 1. Evaluate primary single-filter candidate at 4-bit resolution.
    var raw_primary: RawFilterAnalysis = .{};
    var best = planSingleFilterWindow(
        win_spec,
        &whitened,
        swb_offsets,
        applied_end_sfb,
        sample_rate,
        false,
        allow_down,
        prefer_down,
        coef_res_long,
        &scratch,
        &raw_primary,
    );

    if (fast_mode) return best;

    // 2. Multi-section 2-filter check: if lower (~1.5..6 kHz) and upper (~6..16 kHz)
    //    normalized ACFs diverge strongly, test two non-overlapping TNS filters.
    const num_swb = swb_offsets.len - 1;
    const primary_start_sfb = frequencyToSfb(primary_start_hz_long, sample_rate, swb_offsets);
    if (applied_end_sfb >= primary_start_sfb + 14) {
        const raw_split = frequencyToSfb(split_freq_hz_long, sample_rate, swb_offsets);
        const split_sfb = std.math.clamp(raw_split, primary_start_sfb + 6, applied_end_sfb - 6);
        const lo_slice = whitened[swb_offsets[primary_start_sfb]..swb_offsets[split_sfb]];
        const hi_slice = whitened[swb_offsets[split_sfb]..swb_offsets[applied_end_sfb]];
        var r_lo: [4]f64 = undefined;
        var r_hi: [4]f64 = undefined;
        if (computeNormalizedLags4(lo_slice, &r_lo) and computeNormalizedLags4(hi_slice, &r_hi)) {
            var acf_diff: f64 = 0.0;
            for (0..4) |k| acf_diff += @abs(r_lo[k] - r_hi[k]);
            if (acf_diff > split_acf_divergence) {
                const hi_fit = fitSectionFilter(
                    win_spec,
                    &whitened,
                    swb_offsets,
                    split_sfb,
                    applied_end_sfb,
                    num_swb,
                    8,
                    coef_res_long,
                    &lag_window_long,
                    min_pred_gain_long,
                    min_energy_gain_long,
                    allow_down,
                    prefer_down,
                    &scratch,
                );
                const lo_fit = fitSectionFilter(
                    win_spec,
                    &whitened,
                    swb_offsets,
                    primary_start_sfb,
                    split_sfb,
                    split_sfb,
                    10,
                    coef_res_long,
                    &lag_window_long,
                    min_pred_gain_long,
                    min_energy_gain_long,
                    allow_down,
                    prefer_down,
                    &scratch,
                );
                if (hi_fit.active or lo_fit.active) {
                    const lo_src = sumEnergy(win_spec[swb_offsets[primary_start_sfb]..swb_offsets[split_sfb]]);
                    const hi_src = sumEnergy(win_spec[swb_offsets[split_sfb]..swb_offsets[applied_end_sfb]]);
                    const split_src = lo_src + hi_src;
                    const split_flt = (if (lo_fit.active) lo_fit.flt_energy else lo_src) +
                        (if (hi_fit.active) hi_fit.flt_energy else hi_src);

                    const best_total_flt = if (best.num_filters == 1) blk: {
                        const best_start_sfb = num_swb -| @as(usize, best.filters[0].length);
                        const unfilt_lo = if (best_start_sfb > primary_start_sfb)
                            sumEnergy(win_spec[swb_offsets[primary_start_sfb]..swb_offsets[best_start_sfb]])
                        else
                            0.0;
                        break :blk best.flt_energy + unfilt_lo;
                    } else split_src;

                    const beat_single = if (best.num_filters == 0)
                        (split_src >= split_flt * min_energy_gain_long)
                    else
                        (split_flt < best_total_flt * 0.88);

                    if (beat_single) {
                        var split_plan: WindowTnsPlan = .{
                            .coef_res = coef_res_long,
                            .src_energy = split_src,
                            .flt_energy = split_flt,
                        };
                        if (hi_fit.active and lo_fit.active) {
                            split_plan.num_filters = 2;
                            split_plan.filters[0] = hi_fit.filter;
                            split_plan.lpc[0] = hi_fit.lpc;
                            split_plan.filters[1] = lo_fit.filter;
                            split_plan.lpc[1] = lo_fit.lpc;
                            split_plan.max_pred_gain = @max(hi_fit.pred_gain, lo_fit.pred_gain);
                        } else if (hi_fit.active) {
                            split_plan.num_filters = 1;
                            split_plan.filters[0] = hi_fit.filter;
                            split_plan.lpc[0] = hi_fit.lpc;
                            split_plan.max_pred_gain = hi_fit.pred_gain;
                        } else {
                            // Lower-only filter: emit an order-0 spacer for the upper region.
                            split_plan.num_filters = 2;
                            split_plan.filters[0] = .{
                                .length = @intCast(num_swb - split_sfb),
                                .order = 0,
                                .direction = false,
                            };
                            split_plan.filters[1] = lo_fit.filter;
                            split_plan.lpc[1] = lo_fit.lpc;
                            split_plan.max_pred_gain = lo_fit.pred_gain;
                        }
                        best = split_plan;
                        raw_primary.valid = false;
                    }
                }
            }
        }
    }

    // 3. 3-bit vs 4-bit MSE selection for single-filter long TNS: if 3-bit stays within
    //    3% of 4-bit filtered energy while saving >= 4 bits, use 3-bit coefficient resolution.
    //    Reuses the damped reflection coefficients from step 1 (no redundant ACF/Schur pass).
    if (best.num_filters == 1 and best.filters[0].order >= 4 and raw_primary.valid) {
        const retry_start_sfb = frequencyToSfb(retry_start_hz_long, sample_rate, swb_offsets);
        const plan3 = evaluateReflectionsOnWindow(
            win_spec,
            swb_offsets,
            applied_end_sfb,
            primary_start_sfb,
            retry_start_sfb,
            raw_primary.reflections[0..raw_primary.order],
            raw_primary.pred_gain,
            min_pred_gain_long,
            min_energy_gain_long,
            allow_down,
            prefer_down,
            coef_res_short,
            &scratch,
        );
        if (plan3.num_filters == 1 and plan3.filters[0].length == best.filters[0].length) {
            const bits4 = @as(u32, best.filters[0].order) * best.filters[0].coefficientWidth(coef_res_long);
            const bits3 = @as(u32, plan3.filters[0].order) * plan3.filters[0].coefficientWidth(coef_res_short);
            if (bits3 + 4 <= bits4 and plan3.flt_energy <= best.flt_energy * 1.03) {
                best = plan3;
            }
        }
    }

    return best;
}

fn planChannelTns(
    spectrum: *const [1024]f32,
    window_sequence: mdct.WindowSequence,
    swb_offsets: []const u16,
    applied_end_sfb: usize,
    sample_rate: u32,
    fast_mode: bool,
) ChannelTnsPlan {
    var plan: ChannelTnsPlan = .{};
    const is_short = window_sequence == .eight_short;
    const num_swb = swb_offsets.len - 1;
    const win_len: usize = if (is_short) 128 else 1024;
    std.debug.assert(swb_offsets[num_swb] == win_len);

    if (!is_short) {
        plan.windows[0] = planLongWindowTns(
            spectrum[0..1024],
            swb_offsets,
            applied_end_sfb,
            sample_rate,
            window_sequence,
            fast_mode,
        );
        return plan;
    }

    var whitened: [128]f32 = undefined;
    var scratch: [1024]f32 = undefined;
    for (0..frame.max_short_windows) |w| {
        const win_spec = spectrum[w * 128 ..][0..128];
        if (!whitenSpectrum(win_spec, &whitened, whiten_pole_short)) continue;
        plan.windows[w] = planSingleFilterWindow(
            win_spec,
            &whitened,
            swb_offsets,
            applied_end_sfb,
            sample_rate,
            true,
            false,
            false,
            coef_res_short,
            &scratch,
            null,
        );
    }
    return plan;
}

/// Evaluates whether applying `src_plan` (1..3 filters) to `target_win_spec` achieves
/// valid energy reduction, returning total source and filtered energy over active filter spans.
fn evalPlanOnWindow(
    target_win_spec: []const f32,
    src_plan: *const WindowTnsPlan,
    swb_offsets: []const u16,
    applied_end_sfb: usize,
    scratch: *[1024]f32,
) struct { ok: bool, src_energy: f64, flt_energy: f64 } {
    if (src_plan.num_filters == 0) {
        return .{ .ok = false, .src_energy = 0.0, .flt_energy = 0.0 };
    }
    const num_swb = swb_offsets.len - 1;
    var bottom: usize = num_swb;
    var total_src: f64 = 0.0;
    var total_flt: f64 = 0.0;
    var any_active = false;
    for (0..src_plan.num_filters) |f| {
        const flt = &src_plan.filters[f];
        const top = bottom;
        bottom = top -| @as(usize, flt.length);
        if (flt.order == 0) continue;

        const start_band = @min(bottom, applied_end_sfb);
        const end_band = @min(top, applied_end_sfb);
        const start_line: usize = swb_offsets[start_band];
        const end_line: usize = swb_offsets[end_band];
        if (end_line <= start_line) continue;

        const slice = target_win_spec[start_line..end_line];
        const src_e = sumEnergy(slice);
        if (src_e <= energy_epsilon) continue;
        const flt_e = applyAnalysisFirOutOfPlaceAndEnergy(
            slice,
            scratch[0..slice.len],
            src_plan.lpc[f][0..flt.order],
            flt.direction,
        );
        total_src += src_e;
        total_flt += flt_e;
        any_active = true;
    }
    if (!any_active or total_src <= energy_epsilon) {
        return .{ .ok = false, .src_energy = 0.0, .flt_energy = 0.0 };
    }
    return .{ .ok = true, .src_energy = total_src, .flt_energy = total_flt };
}

fn plansEqual(a: *const WindowTnsPlan, b: *const WindowTnsPlan) bool {
    if (a.num_filters != b.num_filters or a.coef_res != b.coef_res) return false;
    for (0..a.num_filters) |f| {
        const fa = &a.filters[f];
        const fb = &b.filters[f];
        if (fa.length != fb.length or fa.order != fb.order or fa.direction != fb.direction) return false;
        if (!std.mem.eql(i8, fa.coefs[0..fa.order], fb.coefs[0..fb.order])) return false;
    }
    return true;
}

/// Stereo TNS synchronization (`TnsSync`): keeps L and R TNS filters identical on
/// strongly correlated CPE windows so M/S compaction and IS coherence are preserved.
fn syncStereoTnsPlans(
    left_spec: *const [1024]f32,
    right_spec: *const [1024]f32,
    plan_l: *ChannelTnsPlan,
    plan_r: *ChannelTnsPlan,
    swb_offsets: []const u16,
    applied_end_sfb: usize,
    sample_rate: u32,
    is_short: bool,
) void {
    const num_windows: usize = if (is_short) frame.max_short_windows else 1;
    const win_len: usize = if (is_short) 128 else 1024;
    const min_gain: f64 = if (is_short) min_energy_gain_short else min_energy_gain_long;
    const start_sfb = frequencyToSfb(
        if (is_short) primary_start_hz_short else primary_start_hz_long,
        sample_rate,
        swb_offsets,
    );
    if (applied_end_sfb <= start_sfb) return;
    const start_line: usize = swb_offsets[start_sfb];
    const end_line: usize = swb_offsets[applied_end_sfb];
    if (end_line <= start_line) return;

    var scratch: [1024]f32 = undefined;

    for (0..num_windows) |w| {
        const wl = &plan_l.windows[w];
        const wr = &plan_r.windows[w];
        if (wl.num_filters == 0 and wr.num_filters == 0) continue;

        const sl = left_spec[w * win_len ..][0..win_len];
        const sr = right_spec[w * win_len ..][0..win_len];

        var el_v: simd.F64x4 = @splat(0.0);
        var er_v: simd.F64x4 = @splat(0.0);
        var dot_v: simd.F64x4 = @splat(0.0);
        var k: usize = start_line;
        while (k + 4 <= end_line) : (k += 4) {
            const lv: simd.F64x4 = @floatCast(@as(simd.F32x4, sl[k..][0..4].*));
            const rv: simd.F64x4 = @floatCast(@as(simd.F32x4, sr[k..][0..4].*));
            el_v = simd.mulAdd(simd.F64x4, lv, lv, el_v);
            er_v = simd.mulAdd(simd.F64x4, rv, rv, er_v);
            dot_v = simd.mulAdd(simd.F64x4, lv, rv, dot_v);
        }
        var el: f64 = @reduce(.Add, el_v);
        var er: f64 = @reduce(.Add, er_v);
        var dot: f64 = @reduce(.Add, dot_v);
        while (k < end_line) : (k += 1) {
            const l: f64 = sl[k];
            const r: f64 = sr[k];
            el += l * l;
            er += r * r;
            dot += l * r;
        }
        const denom = @sqrt(el * er);
        if (denom <= energy_epsilon) continue;
        const ccf = @abs(dot) / denom;
        if (ccf < 0.60) continue;

        if (wl.num_filters > 0 and wr.num_filters > 0) {
            if (plansEqual(wl, wr)) continue;

            var should_sync = ccf > 0.78;
            if (!should_sync and wl.num_filters == 1 and wr.num_filters == 1) {
                const fl = &wl.filters[0];
                const fr = &wr.filters[0];
                if (fl.length == fr.length and fl.direction == fr.direction and wl.coef_res == wr.coef_res) {
                    const max_ord = @max(@as(usize, fl.order), @as(usize, fr.order));
                    var max_diff: i32 = 0;
                    var sum_diff: i32 = 0;
                    for (0..max_ord) |i| {
                        const ql: i32 = if (i < fl.order) fl.coefs[i] else 0;
                        const qr: i32 = if (i < fr.order) fr.coefs[i] else 0;
                        const d = @as(i32, @intCast(@abs(ql - qr)));
                        if (d > max_diff) max_diff = d;
                        sum_diff += d;
                    }
                    should_sync = max_diff <= 1 and sum_diff <= 2;
                }
            }

            if (should_sync) {
                // Sync the quieter channel to the dominant channel's filter if it stays effective.
                if (el >= er) {
                    const ev = evalPlanOnWindow(sr, wl, swb_offsets, applied_end_sfb, &scratch);
                    if (ev.ok and ev.src_energy >= ev.flt_energy * (min_gain * 0.85)) {
                        wr.* = wl.*;
                        wr.src_energy = ev.src_energy;
                        wr.flt_energy = ev.flt_energy;
                    }
                } else {
                    const ev = evalPlanOnWindow(sl, wr, swb_offsets, applied_end_sfb, &scratch);
                    if (ev.ok and ev.src_energy >= ev.flt_energy * (min_gain * 0.85)) {
                        wl.* = wr.*;
                        wl.src_energy = ev.src_energy;
                        wl.flt_energy = ev.flt_energy;
                    }
                }
            }
        } else if (ccf > 0.78 and ((wl.num_filters > 0 and wr.num_filters == 0) or (wl.num_filters == 0 and wr.num_filters > 0))) {
            // One channel active, one inactive on a strongly correlated stereo pair:
            // adopt the shared filter if beneficial on the silent partner, or drop marginal one-sided TNS.
            if (wl.num_filters > 0) {
                const ev = evalPlanOnWindow(sr, wl, swb_offsets, applied_end_sfb, &scratch);
                if (ev.ok and ev.src_energy >= ev.flt_energy * 1.15) {
                    wr.* = wl.*;
                    wr.src_energy = ev.src_energy;
                    wr.flt_energy = ev.flt_energy;
                } else if (wl.src_energy < wl.flt_energy * 1.55) {
                    wl.* = .{};
                }
            } else {
                const ev = evalPlanOnWindow(sl, wr, swb_offsets, applied_end_sfb, &scratch);
                if (ev.ok and ev.src_energy >= ev.flt_energy * 1.15) {
                    wl.* = wr.*;
                    wl.src_energy = ev.src_energy;
                    wl.flt_energy = ev.flt_energy;
                } else if (wr.src_energy < wr.flt_energy * 1.55) {
                    wr.* = .{};
                }
            }
        }
    }
}

/// Applies all planned TNS FIR filters in-place on `spectrum` and populates `out_tns`.
fn commitChannelTns(
    spectrum: *[1024]f32,
    plan: *const ChannelTnsPlan,
    swb_offsets: []const u16,
    applied_end_sfb: usize,
    is_short: bool,
    out_tns: *frame.TnsData,
) TnsResult {
    out_tns.reset();
    const num_swb = swb_offsets.len - 1;
    const num_windows: usize = if (is_short) frame.max_short_windows else 1;
    const win_len: usize = if (is_short) 128 else 1024;
    var result: TnsResult = .{};
    var scratch: [1024]f32 = undefined;

    for (0..num_windows) |w| {
        const wp = &plan.windows[w];
        if (wp.num_filters == 0) continue;

        const win_spec = spectrum[w * win_len ..][0..win_len];
        var bottom: usize = num_swb;
        var win_active = false;
        for (0..wp.num_filters) |f| {
            const flt = &wp.filters[f];
            const top = bottom;
            bottom = top -| @as(usize, flt.length);
            if (flt.order == 0) continue;

            const start_band = @min(bottom, applied_end_sfb);
            const end_band = @min(top, applied_end_sfb);
            const start_line: usize = swb_offsets[start_band];
            const end_line: usize = swb_offsets[end_band];
            if (end_line <= start_line) continue;

            const slice = win_spec[start_line..end_line];
            _ = applyAnalysisFirOutOfPlace(false, slice, scratch[0..slice.len], wp.lpc[f][0..flt.order], flt.direction);
            @memcpy(slice, scratch[0..slice.len]);
            win_active = true;
        }

        if (win_active) {
            out_tns.present = true;
            out_tns.num_filters[w] = wp.num_filters;
            out_tns.coef_res[w] = wp.coef_res;
            for (0..wp.num_filters) |f| {
                out_tns.filters[w][f] = wp.filters[f];
            }
            result.active = true;
            result.num_active_windows += 1;
            result.max_pred_gain = @max(result.max_pred_gain, wp.max_pred_gain);
        }
    }
    return result;
}

// ============================================================================
// Unit Tests
// ============================================================================

test "TNS FIR analysis and ISO decoder IIR synthesis round-trip accurately on long and short impulses" {
    const sfb_tables = @import("../tables/sfb.zig");
    const state = TnsState.init(true);

    // 1. Long block: impulse-modulated spectrum (analytical MDCT of a sharp transient pulse).
    {
        const long_tbl = sfb_tables.longTableForRate(48000);
        const max_sfb: u8 = 44;
        var orig: [1024]f32 = undefined;
        for (0..1024) |k| {
            const kf: f32 = @floatFromInt(k);
            // Smooth spectral tilt modulated by a sharp time-domain impulse offset.
            const env = 5000.0 / (1.0 + 0.003 * kf);
            orig[k] = env * @cos(0.31 * (kf + 0.5) + 0.4);
        }

        var spec = orig;
        var tns_data: frame.TnsData = .{};
        const res = state.applyTns(&spec, .only_long, long_tbl.offsets, max_sfb, 48000, &tns_data);

        try std.testing.expect(res.active);
        try std.testing.expectEqual(@as(u8, 1), res.num_active_windows);
        try std.testing.expect(res.max_pred_gain > 1.4);
        try std.testing.expect(tns_data.present);
        try std.testing.expectEqual(@as(u2, 1), tns_data.num_filters[0]);
        try std.testing.expectEqual(@as(u4, 4), tns_data.coef_res[0]);
        const flt = &tns_data.filters[0][0];
        try std.testing.expect(flt.order >= 1 and flt.order <= max_order_long);
        try std.testing.expect(!flt.direction);

        // Verify FIR genuinely flattened / reduced energy in the filtered region.
        const start_sfb = long_tbl.num_sfb - @as(usize, flt.length);
        const end_sfb = @min(@as(usize, max_sfb), tnsMaxBands(48000, false));
        const start_line = long_tbl.offsets[start_sfb];
        const end_line = long_tbl.offsets[end_sfb];
        const orig_e = sumEnergy(orig[start_line..end_line]);
        const filt_e = sumEnergy(spec[start_line..end_line]);
        try std.testing.expect(orig_e > filt_e * 2.0);

        // Exact ISO decoder IIR synthesis must reconstruct the original spectrum.
        applyDecoderTns(&spec, &tns_data, long_tbl.offsets, max_sfb, 48000, false);

        var err_energy: f64 = 0.0;
        var ref_energy: f64 = 0.0;
        for (0..1024) |k| {
            const d: f64 = @as(f64, spec[k]) - @as(f64, orig[k]);
            err_energy += d * d;
            ref_energy += @as(f64, orig[k]) * @as(f64, orig[k]);
        }
        const rel_err = @sqrt(err_energy / ref_energy);
        try std.testing.expect(rel_err < 1e-5);
    }

    // 2. Short block: 8 windows with sharp impulse modulation in windows 2 and 5.
    {
        const short_tbl = sfb_tables.shortTableForRate(48000);
        const max_sfb: u8 = 14;
        var orig: [1024]f32 = @splat(0.0);
        for ([_]usize{ 2, 5 }) |w| {
            for (0..128) |k| {
                const kf: f32 = @floatFromInt(k);
                orig[w * 128 + k] = 4000.0 * @cos(0.45 * (kf + 0.5));
            }
        }

        var spec = orig;
        var tns_data: frame.TnsData = .{};
        const res = state.applyTns(&spec, .eight_short, short_tbl.offsets, max_sfb, 48000, &tns_data);

        try std.testing.expect(res.active);
        try std.testing.expectEqual(@as(u8, 2), res.num_active_windows);
        try std.testing.expect(tns_data.present);
        try std.testing.expectEqual(@as(u2, 1), tns_data.num_filters[2]);
        try std.testing.expectEqual(@as(u2, 1), tns_data.num_filters[5]);
        try std.testing.expectEqual(@as(u2, 0), tns_data.num_filters[0]);
        try std.testing.expectEqual(@as(u4, 3), tns_data.coef_res[2]);
        try std.testing.expect(tns_data.filters[2][0].order >= 1 and tns_data.filters[2][0].order <= max_order_short);

        applyDecoderTns(&spec, &tns_data, short_tbl.offsets, max_sfb, 48000, true);

        var err_energy: f64 = 0.0;
        var ref_energy: f64 = 0.0;
        for (0..1024) |k| {
            const d: f64 = @as(f64, spec[k]) - @as(f64, orig[k]);
            err_energy += d * d;
            ref_energy += @as(f64, orig[k]) * @as(f64, orig[k]);
        }
        const rel_err = @sqrt(err_energy / ref_energy);
        try std.testing.expect(rel_err < 1e-5);
    }
}

test "stationary sinusoids and white noise do not falsely trigger TNS" {
    const sfb_tables = @import("../tables/sfb.zig");
    const long_tbl = sfb_tables.longTableForRate(48000);
    const state = TnsState.init(true);

    // 1. Stationary 440 Hz sinusoid (below TNS start band).
    {
        var spec: [1024]f32 = @splat(0.0);
        spec[18] = 8000.0;
        spec[19] = 12000.0;
        spec[20] = 6000.0;
        var tns_data: frame.TnsData = .{};
        const res = state.applyTns(&spec, .only_long, long_tbl.offsets, 44, 48000, &tns_data);
        try std.testing.expect(!res.active);
        try std.testing.expect(!tns_data.present);
        try std.testing.expectEqual(@as(u2, 0), tns_data.num_filters[0]);
    }

    // 2. Stationary 4 kHz sinusoid (bin-centered inside TNS band).
    {
        var spec: [1024]f32 = @splat(0.0);
        spec[170] = -1500.0;
        spec[171] = 15000.0;
        spec[172] = 1500.0;
        var tns_data: frame.TnsData = .{};
        const res = state.applyTns(&spec, .only_long, long_tbl.offsets, 44, 48000, &tns_data);
        try std.testing.expect(!res.active);
        try std.testing.expect(!tns_data.present);
        try std.testing.expectEqual(@as(u2, 0), tns_data.num_filters[0]);
    }

    // 3. Stationary 4 kHz sinusoid (worst-case half-bin-offset two-line mainlobe).
    {
        var spec: [1024]f32 = @splat(0.0);
        spec[170] = 10000.0;
        spec[171] = 10000.0;
        var tns_data: frame.TnsData = .{};
        const res = state.applyTns(&spec, .only_long, long_tbl.offsets, 44, 48000, &tns_data);
        try std.testing.expect(!res.active);
        try std.testing.expect(!tns_data.present);
        try std.testing.expectEqual(@as(u2, 0), tns_data.num_filters[0]);
    }

    // 4. Flat uncorrelated noise spectrum.
    {
        var prng = std.Random.DefaultPrng.init(0x5A17_C0DE);
        const rng = prng.random();
        var spec: [1024]f32 = undefined;
        for (&spec) |*v| {
            v.* = (rng.float(f32) * 2.0 - 1.0) * 1000.0;
        }
        var tns_data: frame.TnsData = .{};
        const res = state.applyTns(&spec, .only_long, long_tbl.offsets, 44, 48000, &tns_data);
        try std.testing.expect(!res.active);
        try std.testing.expect(!tns_data.present);
    }
}

test "quantized TnsFilter fields satisfy ISO bitstream bounds and frame.writeChannelStream exact bit counts" {
    const sfb_tables = @import("../tables/sfb.zig");
    const bit_writer = @import("../bitstream/writer.zig");
    const state = TnsState.init(true);

    // Verify reflection quantization range & coef_compress boundaries for 3-bit and 4-bit resolutions.
    for ([_]u4{ 3, 4 }) |res| {
        const min_q: i8 = -(@as(i8, 1) << @intCast(res - 1));
        const max_q: i8 = (@as(i8, 1) << @intCast(res - 1)) - 1;
        const half_limit: i8 = @as(i8, 1) << @intCast(res - 2);

        const q_lo = quantizeReflection(-0.9999, res);
        const q_hi = quantizeReflection(0.9999, res);
        const q_zero = quantizeReflection(0.0, res);
        try std.testing.expect(q_lo >= min_q and q_lo <= max_q);
        try std.testing.expect(q_hi >= min_q and q_hi <= max_q);
        try std.testing.expectEqual(@as(i8, 0), q_zero);
        try std.testing.expectEqual(@as(f32, 0.0), dequantizeReflection(0, res));

        var small_flt: frame.TnsFilter = .{ .order = 2 };
        small_flt.coefs[0] = half_limit - 1;
        small_flt.coefs[1] = -half_limit;
        try std.testing.expectEqual(res - 1, small_flt.coefficientWidth(res));

        var wide_flt: frame.TnsFilter = .{ .order = 2 };
        wide_flt.coefs[0] = max_q;
        wide_flt.coefs[1] = 0;
        try std.testing.expectEqual(res, wide_flt.coefficientWidth(res));
    }

    // End-to-end bitstream legality across canonical sample rates (8 kHz .. 48 kHz).
    const rates = [_]u32{ 8000, 16000, 24000, 32000, 44100, 48000 };
    var out_buf: [2048]u8 = undefined;

    for (rates) |sr| {
        const long_tbl = sfb_tables.longTableForRate(sr);
        var spec: [1024]f32 = undefined;
        for (0..1024) |k| {
            const kf: f32 = @floatFromInt(k);
            spec[k] = 3000.0 * @cos(0.25 * (kf + 0.5));
        }

        var ch: frame.ChannelStream = .{};
        ch.window_sequence = .only_long;
        ch.max_sfb = @intCast(long_tbl.num_sfb);
        const res = state.applyTns(&spec, .only_long, long_tbl.offsets, ch.max_sfb, sr, &ch.tns);
        try std.testing.expect(res.active);

        const flt = &ch.tns.filters[0][0];
        try std.testing.expect(flt.length <= 63);
        try std.testing.expect(flt.order >= 1 and flt.order <= max_order_long);
        try std.testing.expect(flt.coefs[flt.order - 1] != 0);
        for (flt.coefs[0..flt.order]) |c| {
            try std.testing.expect(c >= -8 and c <= 7);
        }

        const expected_bits = frame.countChannelStreamBits(&ch, long_tbl.offsets, true);
        var bw = bit_writer.BitWriter.init(&out_buf);
        try frame.writeChannelStream(&bw, &ch, long_tbl.offsets, true);
        try std.testing.expectEqual(@as(usize, expected_bits), bw.totalBitsWritten());

        // Short block bitstream legality across all canonical sample rates.
        const short_tbl = sfb_tables.shortTableForRate(sr);
        var short_spec: [1024]f32 = @splat(0.0);
        for (0..128) |k| {
            const kf: f32 = @floatFromInt(k);
            short_spec[3 * 128 + k] = 3000.0 * @cos(0.45 * (kf + 0.5));
        }

        var ch_short: frame.ChannelStream = .{};
        ch_short.window_sequence = .eight_short;
        ch_short.max_sfb = @intCast(short_tbl.num_sfb);
        const sres = state.applyTns(&short_spec, .eight_short, short_tbl.offsets, ch_short.max_sfb, sr, &ch_short.tns);
        try std.testing.expect(sres.active);
        try std.testing.expectEqual(@as(u2, 1), ch_short.tns.num_filters[3]);
        const sflt = &ch_short.tns.filters[3][0];
        try std.testing.expect(sflt.length <= 15);
        try std.testing.expect(sflt.order >= 1 and sflt.order <= max_order_short);
        try std.testing.expect(sflt.coefs[sflt.order - 1] != 0);
        for (sflt.coefs[0..sflt.order]) |c| {
            try std.testing.expect(c >= -4 and c <= 3);
        }

        const expected_short_bits = frame.countChannelStreamBits(&ch_short, short_tbl.offsets, true);
        var bw_short = bit_writer.BitWriter.init(&out_buf);
        try frame.writeChannelStream(&bw_short, &ch_short, short_tbl.offsets, true);
        try std.testing.expectEqual(@as(usize, expected_short_bits), bw_short.totalBitsWritten());
    }
}

test "sanitizeAfterTrim clears TNS when max_sfb trims below start_sfb and preserves active filters otherwise" {
    const sfb_tables = @import("../tables/sfb.zig");
    const long_tbl = sfb_tables.longTableForRate(48000);
    const state = TnsState.init(true);

    var spec: [1024]f32 = undefined;
    for (0..1024) |k| {
        const kf: f32 = @floatFromInt(k);
        spec[k] = 4000.0 * @cos(0.35 * (kf + 0.5));
    }

    var tns_data: frame.TnsData = .{};
    _ = state.applyTns(&spec, .only_long, long_tbl.offsets, 40, 48000, &tns_data);
    try std.testing.expect(tns_data.present);

    // Trimming to 30 keeps TNS active since start_sfb (~13) < 30.
    sanitizeAfterTrim(&tns_data, long_tbl.num_sfb, 30, 48000, false);
    try std.testing.expect(tns_data.present);
    try std.testing.expectEqual(@as(u2, 1), tns_data.num_filters[0]);

    // Trimming below start_sfb clears TNS so zero-span header bits are not emitted.
    sanitizeAfterTrim(&tns_data, long_tbl.num_sfb, 10, 48000, false);
    try std.testing.expect(!tns_data.present);
    try std.testing.expectEqual(@as(u2, 0), tns_data.num_filters[0]);
}

test "downward FIR and 2-filter multi-section TNS round-trip accurately and sanitize cleanly" {
    const sfb_tables = @import("../tables/sfb.zig");
    const bit_writer = @import("../bitstream/writer.zig");
    const long_tbl = sfb_tables.longTableForRate(48000);
    const state = TnsState.init(true);

    // 1. Direct downward FIR <-> applyInverseIir exact inverse test.
    {
        var orig: [256]f32 = undefined;
        for (0..256) |k| {
            const kf: f32 = @floatFromInt(k);
            orig[k] = (1000.0 + 4.0 * kf) * @cos(0.41 * kf + 0.3);
        }
        const lpc = [_]f32{ -0.65, 0.32, -0.14, 0.08 };
        var filtered: [256]f32 = undefined;
        _ = applyAnalysisFirOutOfPlaceAndEnergy(&orig, &filtered, &lpc, true);
        applyInverseIir(&filtered, &lpc, true);
        for (0..256) |k| {
            try std.testing.expectApproxEqAbs(orig[k], filtered[k], 1e-2);
        }
    }

    // 2. Divergent lower vs upper temporal envelopes (opposing spectral AR correlation)
    //    trigger 2-filter long TNS & round-trip cleanly through ISO decoder synthesis.
    {
        var orig: [1024]f32 = @splat(0.0);
        var prng = std.Random.DefaultPrng.init(0x5eed_1234);
        const rng = prng.random();
        var prev_lo: f32 = 0.0;
        for (0..256) |k| {
            const drive = (rng.float(f32) * 2.0 - 1.0) * 1500.0;
            prev_lo = 0.86 * prev_lo + drive;
            orig[k] = prev_lo;
        }
        var prev_hi: f32 = 0.0;
        for (256..1024) |k| {
            const drive = (rng.float(f32) * 2.0 - 1.0) * 1500.0;
            prev_hi = -0.86 * prev_hi + drive;
            orig[k] = prev_hi;
        }
        var spec = orig;
        var ch: frame.ChannelStream = .{};
        ch.window_sequence = .only_long;
        ch.max_sfb = 44;

        const res = state.applyTns(&spec, .only_long, long_tbl.offsets, ch.max_sfb, 48000, &ch.tns);
        try std.testing.expect(res.active);
        try std.testing.expect(ch.tns.num_filters[0] >= 2);

        // Exact bit-count vs writer check for multi-filter TNS.
        var out_buf: [2048]u8 = undefined;
        const counted = frame.countChannelStreamBits(&ch, long_tbl.offsets, true);
        var bw = bit_writer.BitWriter.init(&out_buf);
        try frame.writeChannelStream(&bw, &ch, long_tbl.offsets, true);
        try std.testing.expectEqual(@as(usize, counted), bw.totalBitsWritten());

        // Exact decoder IIR round-trip.
        applyDecoderTns(&spec, &ch.tns, long_tbl.offsets, ch.max_sfb, 48000, false);
        var err_e: f64 = 0.0;
        var ref_e: f64 = 0.0;
        for (0..1024) |k| {
            const d: f64 = @as(f64, spec[k]) - @as(f64, orig[k]);
            err_e += d * d;
            ref_e += @as(f64, orig[k]) * @as(f64, orig[k]);
        }
        try std.testing.expect(@sqrt(err_e / ref_e) < 1e-4);

        // Trimming max_sfb to split_sfb clears upper filter into an order-0 spacer while preserving lower filter.
        const split_sfb_actual: u8 = @intCast(long_tbl.num_sfb - @as(usize, ch.tns.filters[0][0].length));
        sanitizeAfterTrim(&ch.tns, long_tbl.num_sfb, split_sfb_actual, 48000, false);
        try std.testing.expect(ch.tns.present);
        try std.testing.expectEqual(@as(u5, 0), ch.tns.filters[0][0].order);
        try std.testing.expect(ch.tns.filters[0][1].order > 0);
    }
}

test "applyTnsPair synchronizes correlated stereo transients to preserve M/S coherence" {
    const sfb_tables = @import("../tables/sfb.zig");
    const long_tbl = sfb_tables.longTableForRate(48000);
    const state = TnsState.init(true);

    var spec_l: [1024]f32 = undefined;
    var spec_r: [1024]f32 = undefined;
    for (0..1024) |k| {
        const kf: f32 = @floatFromInt(k);
        const env = 5000.0 / (1.0 + 0.003 * kf);
        const base = env * @cos(0.31 * (kf + 0.5) + 0.4);
        spec_l[k] = base;
        // Slightly perturbed right channel (high correlation, minor level/phase difference).
        spec_r[k] = base * 0.92 + 120.0 * @sin(0.73 * kf);
    }
    const orig_l = spec_l;
    const orig_r = spec_r;

    var tns_l: frame.TnsData = .{};
    var tns_r: frame.TnsData = .{};
    const res = state.applyTnsPair(&spec_l, &spec_r, .only_long, long_tbl.offsets, 44, 48000, false, &tns_l, &tns_r);

    try std.testing.expect(res.left.active and res.right.active);
    try std.testing.expectEqual(tns_l.num_filters[0], tns_r.num_filters[0]);
    try std.testing.expectEqual(tns_l.coef_res[0], tns_r.coef_res[0]);
    try std.testing.expectEqual(tns_l.filters[0][0].order, tns_r.filters[0][0].order);
    try std.testing.expectEqual(tns_l.filters[0][0].length, tns_r.filters[0][0].length);
    try std.testing.expectEqualSlices(
        i8,
        tns_l.filters[0][0].coefs[0..tns_l.filters[0][0].order],
        tns_r.filters[0][0].coefs[0..tns_r.filters[0][0].order],
    );

    // Both channels must still round-trip cleanly through ISO decoder TNS synthesis.
    applyDecoderTns(&spec_l, &tns_l, long_tbl.offsets, 44, 48000, false);
    applyDecoderTns(&spec_r, &tns_r, long_tbl.offsets, 44, 48000, false);
    var err_l: f64 = 0.0;
    var ref_l: f64 = 0.0;
    var err_r: f64 = 0.0;
    var ref_r: f64 = 0.0;
    for (0..1024) |k| {
        const dl: f64 = @as(f64, spec_l[k]) - @as(f64, orig_l[k]);
        const dr: f64 = @as(f64, spec_r[k]) - @as(f64, orig_r[k]);
        err_l += dl * dl;
        ref_l += @as(f64, orig_l[k]) * @as(f64, orig_l[k]);
        err_r += dr * dr;
        ref_r += @as(f64, orig_r[k]) * @as(f64, orig_r[k]);
    }
    try std.testing.expect(@sqrt(err_l / ref_l) < 1e-4);
    try std.testing.expect(@sqrt(err_r / ref_r) < 1e-4);
}
