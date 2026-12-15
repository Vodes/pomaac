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
    /// upward all-zero FIR TNS filtering in place where temporal shaping is beneficial,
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
        out_tns.reset();
        if (!self.enabled or max_sfb == 0 or swb_offsets.len < 2) {
            return .{};
        }

        const is_short = window_sequence == .eight_short;
        const num_swb = swb_offsets.len - 1;
        const max_bands = tnsMaxBands(sample_rate, is_short);
        const applied_end_sfb = @min(@as(usize, max_sfb), @min(max_bands, num_swb));
        if (applied_end_sfb == 0) return .{};

        const num_windows: usize = if (is_short) frame.max_short_windows else 1;
        const win_len: usize = if (is_short) 128 else 1024;
        const coef_res: u4 = if (is_short) coef_res_short else coef_res_long;
        std.debug.assert(swb_offsets[num_swb] == win_len);

        var result: TnsResult = .{};
        for (0..num_windows) |w| {
            const win_spec = spectrum[w * win_len ..][0..win_len];
            var flt: frame.TnsFilter = .{};
            const pred_gain = analyzeAndFilterWindow(
                win_spec,
                swb_offsets,
                applied_end_sfb,
                sample_rate,
                is_short,
                &flt,
            );
            if (flt.order > 0) {
                out_tns.present = true;
                out_tns.num_filters[w] = 1;
                out_tns.coef_res[w] = coef_res;
                out_tns.filters[w][0] = flt;
                result.active = true;
                result.num_active_windows += 1;
                result.max_pred_gain = @max(result.max_pred_gain, pred_gain);
            }
        }

        return result;
    }
};

/// Drops any TNS filter whose active span becomes empty (`bottom >= min(tns_max_bands, max_sfb)`)
/// after `max_sfb` is reduced by trailing-zero band trimming, avoiding wasted TNS header bits.
///
/// Because `applyTns` always uses upward (`direction = false`) filtering and sets
/// `filter.length = num_swb - start_sfb`, trimming `max_sfb` to any value `> start_sfb`
/// preserves exact decoder IIR reconstruction on all surviving bands `[start_sfb .. min(tns_max_bands, max_sfb))`.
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
        if (tns_data.num_filters[w] == 0) continue;
        const flt = &tns_data.filters[w][0];
        const bottom = num_swb -| @as(usize, flt.length);
        if (flt.order == 0 or bottom >= mmm) {
            tns_data.num_filters[w] = 0;
        } else {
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

/// Applies the all-zero TNS analysis FIR filter in place:
///   `y[n] = x[n] + sum_{i=1..order} lpc[i - 1] * x[n - i * inc]`
/// where `inc = +1` when `direction_down == false` (upward) and `inc = -1` when
/// `direction_down == true` (downward).
pub fn applyAnalysisFir(spec: []f32, lpc: []const f32, direction_down: bool) void {
    const order = lpc.len;
    std.debug.assert(order <= max_order);
    if (order == 0 or spec.len == 0) return;

    var delay: [max_order]f32 = @splat(0.0);
    if (!direction_down) {
        for (spec) |*sample_ptr| {
            const x = sample_ptr.*;
            var y = x;
            for (0..order) |i| {
                y += lpc[i] * delay[i];
            }
            var i: usize = order - 1;
            while (i > 0) : (i -= 1) {
                delay[i] = delay[i - 1];
            }
            delay[0] = x;
            sample_ptr.* = y;
        }
    } else {
        var idx: usize = spec.len;
        while (idx > 0) {
            idx -= 1;
            const x = spec[idx];
            var y = x;
            for (0..order) |i| {
                y += lpc[i] * delay[i];
            }
            var i: usize = order - 1;
            while (i > 0) : (i -= 1) {
                delay[i] = delay[i - 1];
            }
            delay[0] = x;
            spec[idx] = y;
        }
    }
}

/// Applies the all-pole TNS synthesis IIR filter (exact ISO/IEC 14496-3 decoder
/// inverse of `applyAnalysisFir`) in place:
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
            a0 = @mulAdd(simd.F32x8, x, y0, a0);
            a1 = @mulAdd(simd.F32x8, x, y1, a1);
            a2 = @mulAdd(simd.F32x8, x, y2, a2);
            a3 = @mulAdd(simd.F32x8, x, y3, a3);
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
            a0 = @mulAdd(simd.F32x8, x, y, a0);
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
        acc_v = @mulAdd(simd.F64x4, d, d, acc_v);
    }
    var acc: f64 = @reduce(.Add, acc_v);
    while (i < slice.len) : (i += 1) {
        const d: f64 = slice[i];
        acc += d * d;
    }
    return acc;
}

/// Out-of-place forward TNS analysis FIR (`y[n] = x[n] + sum(a[i] * x[n - 1 - i])`)
/// returning filtered output energy in a single vectorized pass without delay-line shifts.
fn applyAnalysisFirOutOfPlaceAndEnergy(src: []const f32, dst: []f32, lpc: []const f32) f64 {
    const order = lpc.len;
    std.debug.assert(src.len == dst.len and order <= max_order);
    if (order == 0) {
        @memcpy(dst, src);
        return sumEnergy(dst);
    }

    var e_acc: simd.F64x4 = @splat(0.0);
    var e_scalar: f64 = 0.0;

    const head = @min(order, src.len);
    for (0..head) |n| {
        var y = src[n];
        for (0..n) |i| {
            y += lpc[i] * src[n - 1 - i];
        }
        dst[n] = y;
        const yd: f64 = y;
        e_scalar += yd * yd;
    }

    var n: usize = head;
    while (n + 8 <= src.len) : (n += 8) {
        var vy: simd.F32x8 = src[n..][0..8].*;
        for (0..order) |i| {
            const tap: simd.F32x8 = @splat(lpc[i]);
            const x_prev: simd.F32x8 = src[n - 1 - i ..][0..8].*;
            vy = @mulAdd(simd.F32x8, tap, x_prev, vy);
        }
        dst[n..][0..8].* = vy;
        const lo_f: simd.F32x4 = @shuffle(f32, vy, undefined, [4]i32{ 0, 1, 2, 3 });
        const hi_f: simd.F32x4 = @shuffle(f32, vy, undefined, [4]i32{ 4, 5, 6, 7 });
        const lo_d: simd.F64x4 = @floatCast(lo_f);
        const hi_d: simd.F64x4 = @floatCast(hi_f);
        e_acc = @mulAdd(simd.F64x4, lo_d, lo_d, e_acc);
        e_acc = @mulAdd(simd.F64x4, hi_d, hi_d, e_acc);
    }

    while (n < src.len) : (n += 1) {
        var y = src[n];
        for (0..order) |i| {
            y += lpc[i] * src[n - 1 - i];
        }
        dst[n] = y;
        const yd: f64 = y;
        e_scalar += yd * yd;
    }

    return e_scalar + @reduce(.Add, e_acc);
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
        acc4 = @mulAdd(simd.F32x8, p2, p2, acc4);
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

/// Runs TNS analysis, quantization, energy-gain verification, and in-place FIR
/// filtering for one long block (1024 lines) or one short window (128 lines).
fn analyzeAndFilterWindow(
    win_spec: []f32,
    swb_offsets: []const u16,
    applied_end_sfb: usize,
    sample_rate: u32,
    is_short: bool,
    out_filter: *frame.TnsFilter,
) f32 {
    out_filter.* = .{};

    const num_swb = swb_offsets.len - 1;
    const order: usize = if (is_short) max_order_short else max_order_long;
    const coef_res: u4 = if (is_short) coef_res_short else coef_res_long;
    const min_pred_gain: f32 = if (is_short) min_pred_gain_short else min_pred_gain_long;
    const min_energy_gain: f64 = if (is_short) min_energy_gain_short else min_energy_gain_long;
    const lag_win: []const f64 = if (is_short) &lag_window_short else &lag_window_long;
    const pole: f32 = if (is_short) whiten_pole_short else whiten_pole_long;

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
    if (applied_end_sfb <= primary_start_sfb) return 1.0;

    var analysis_end_sfb = @min(applied_end_sfb, frequencyToSfb(analysis_end_hz, sample_rate, swb_offsets));
    if (analysis_end_sfb <= primary_start_sfb) {
        analysis_end_sfb = applied_end_sfb;
    }

    const analysis_start_line: usize = swb_offsets[primary_start_sfb];
    const analysis_end_line: usize = swb_offsets[analysis_end_sfb];
    if (analysis_end_line <= analysis_start_line or (analysis_end_line - analysis_start_line) <= order * 2) {
        return 1.0;
    }

    // 1. Whiten spectrum for autocorrelation so LPC tracks temporal envelope across all bands.
    var whitened: [1024]f32 = undefined;
    if (!whitenSpectrum(win_spec, whitened[0..win_spec.len], pole)) {
        return 1.0;
    }

    // Reject narrowband stationary tones whose effective spectral support is too
    // sparse for an order-P AR model (prevents smearing ringing into silent bins).
    const analysis_slice = whitened[analysis_start_line..analysis_end_line];
    if (effectiveSpectralLines(analysis_slice) < @as(f64, @floatFromInt(order * 2))) {
        return 1.0;
    }

    // 2. Autocorrelation + lag window + Schur/Levinson-Durbin recursion.
    var reflections: [max_order_long]f32 = @splat(0.0);
    const pred_gain = computeReflections(
        analysis_slice,
        lag_win,
        reflections[0..order],
    );
    if (pred_gain <= min_pred_gain) {
        return pred_gain;
    }

    // 3. Quantize & dequantize reflection coefficients per ISO/IEC 14496-3, trimming trailing zeros.
    var quantized: [max_order_long]i8 = @splat(0);
    var k_deq: [max_order_long]f32 = @splat(0.0);
    for (0..order) |i| {
        const q = quantizeReflection(reflections[i], coef_res);
        quantized[i] = q;
        k_deq[i] = dequantizeReflection(q, coef_res);
    }

    var retained: usize = order;
    while (retained > 0 and quantized[retained - 1] == 0) {
        retained -= 1;
    }
    if (retained == 0) {
        return pred_gain;
    }

    // 4. Convert DEQUANTIZED reflection coefficients to exact decoder-matched LPC taps.
    var lpc: [max_order_long]f32 = @splat(0.0);
    reflectionToLpc(k_deq[0..retained], lpc[0..retained]);

    // 5. Verify actual unwhitened energy reduction (try primary start SFB, then higher retry SFB).
    const candidates = [_]usize{ primary_start_sfb, retry_start_sfb };
    var candidate_buf: [1024]f32 = undefined;

    for (candidates, 0..) |start_sfb, attempt| {
        if (attempt > 0 and (start_sfb <= primary_start_sfb or start_sfb >= applied_end_sfb)) {
            continue;
        }
        const start_line: usize = swb_offsets[start_sfb];
        const end_line: usize = swb_offsets[applied_end_sfb];
        if (end_line <= start_line or (end_line - start_line) <= retained) {
            continue;
        }

        const span_len = end_line - start_line;
        const src_slice = win_spec[start_line..end_line];
        const dst_slice = candidate_buf[0..span_len];

        const src_energy = sumEnergy(src_slice);
        if (src_energy <= energy_epsilon) continue;

        const flt_energy = applyAnalysisFirOutOfPlaceAndEnergy(src_slice, dst_slice, lpc[0..retained]);

        if (src_energy >= flt_energy * min_energy_gain) {
            @memcpy(src_slice, dst_slice);
            out_filter.* = .{
                .length = @intCast(num_swb - start_sfb),
                .order = @intCast(retained),
                .direction = false,
            };
            @memcpy(out_filter.coefs[0..retained], quantized[0..retained]);
            return pred_gain;
        }
    }

    return pred_gain;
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
