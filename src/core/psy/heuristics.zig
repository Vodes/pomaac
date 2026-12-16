//! Psychoacoustic heuristic kernels supporting `PsyModel`:
//! - Bidirectional spectral leakage protection (`leak_boost`) for steep spectral cliffs
//! - Median-5 + bidirectional-slope tonal peak prominence (`dynalloc`)
//! - Order-4 intra-SFB spectral ParCor micro-transient detection for wide long bands
//! - Inter-channel 24 dB cross-talk / surround masking floor
//!
//! All helpers operate on stack-allocated arrays with zero heap allocations.

const std = @import("std");
const frame = @import("../bitstream/frame.zig");
const simd = @import("../simd/ops.zig");

pub const max_sfb_long: usize = frame.max_sfb_long; // 51

/// 24 dB linear power ratio (`10^(24 / 10)`), used for stereo inter-aural cross-talk
/// masking floor (`thr_L = max(thr_L, thr_R / 251.1886)`).
pub const stereo_crosstalk_lin: f32 = 251.18864;

/// 30 dB linear power ratio (`10^(30 / 10)`) for secondary surround-pair masking floor.
pub const surround_crosstalk_lin: f32 = 1000.0;

/// Computes bidirectional leakage boost in dB (`out_boost_db[0..n_sfb]`) for each long SFB
/// from per-band power in dB (`band_db[0..n_sfb]`) and per-band center frequency (`freq_hz[0..n_sfb]`).
///
/// Two complementary terms protect steep spectral edges against MDCT sidelobe leakage:
/// 1. `leakage_to[b] - band_db[b]`: protects quiet valleys next to loud peaks from analysis leakage.
/// 2. `band_db[b] - (leakage_from[b] + offset)`: protects loud peaks next to quiet valleys so
///    their quantization noise does not leak synthesis sidelobes into adjacent valleys.
///
/// Frequency slope is parameterized in Hz (`12 dB / 200 Hz`) so behavior is invariant across
/// all canonical AAC sample rates (`8000`–`48000` Hz). Returns `max_boost_db` for adaptive
/// window-shape (`KBD` vs `SINE`) selection.
pub fn computeLeakBoostDb(
    n_sfb: usize,
    band_db: *const [max_sfb_long]f32,
    freq_hz: *const [max_sfb_long]f32,
    out_boost_db: *[max_sfb_long]f32,
) f32 {
    if (n_sfb == 0) return 0.0;

    // 15 dB leakage contrast offset and 12 dB per 200 Hz envelope slope (capped per-step
    // at 18 dB so wide high-frequency SFBs still retain sensible local edge coupling).
    const offset_db: f32 = 15.0;
    const slope_per_hz: f32 = 12.0 / 200.0;

    var leak_from: [max_sfb_long]f32 = undefined;
    var leak_to: [max_sfb_long]f32 = undefined;

    leak_from[0] = band_db[0];
    leak_to[0] = band_db[0] - offset_db;
    for (1..n_sfb) |b| {
        const df = @max(freq_hz[b] - freq_hz[b - 1], 40.0);
        const slope = @min(slope_per_hz * df, 18.0);
        leak_from[b] = @min(leak_from[b - 1] + slope, band_db[b]);
        leak_to[b] = @max(leak_to[b - 1] - slope, band_db[b] - offset_db);
    }

    if (n_sfb >= 2) {
        var b: usize = n_sfb - 1;
        while (b > 0) {
            b -= 1;
            const df = @max(freq_hz[b + 1] - freq_hz[b], 40.0);
            const slope = @min(slope_per_hz * df, 18.0);
            leak_from[b] = @min(leak_from[b + 1] + slope, leak_from[b]);
            leak_to[b] = @max(leak_to[b + 1] - slope, leak_to[b]);
        }
    }

    var max_boost: f32 = 0.0;
    for (0..n_sfb) |b| {
        const valley_boost = @max(0.0, leak_to[b] - band_db[b]);
        const peak_boost = @max(0.0, band_db[b] - (leak_from[b] + offset_db));
        // Weight peak synthesis-leakage protection gently alongside valley protection,
        // capped at 10 dB so extreme synthetic pure tones stay clean without runaway bitrate.
        const raw = 0.35 * peak_boost + 0.25 * valley_boost;
        const clamped = std.math.clamp(raw, 0.0, 10.0);
        out_boost_db[b] = clamped;
        if (clamped > max_boost) max_boost = clamped;
    }
    return max_boost;
}

inline fn median3(a: f32, b: f32, c: f32) f32 {
    if (a <= b) {
        if (b <= c) return b;
        return if (a <= c) c else a;
    } else {
        if (a <= c) return a;
        return if (b <= c) c else b;
    }
}

inline fn median5(v: [5]f32) f32 {
    var t0 = v[0];
    var t1 = v[1];
    if (t0 > t1) std.mem.swap(f32, &t0, &t1);
    var t3 = v[3];
    var t4 = v[4];
    if (t3 > t4) std.mem.swap(f32, &t3, &t4);
    if (t0 > t3) {
        std.mem.swap(f32, &t0, &t3);
        std.mem.swap(f32, &t1, &t4);
    }
    const t2 = v[2];
    if (t2 > t1) {
        return if (t1 < t3) @min(t2, t3) else @min(t4, t1);
    } else {
        return if (t2 < t3) @min(t1, t3) else @min(t2, t4);
    }
}

/// Computes per-band tonal peak prominence boost in dB (`out_prom_db[0..n_sfb]`) using
/// a bidirectional Bark-slope follower (`+9 dB/Bark` up, `+12 dB/Bark` down) maxed with
/// `median5(band_db) - 4 dB`. Emphasizes prominent low/mid harmonics (`< 1.6 kHz`) and
/// tapers gently above `3.2 kHz`.
pub fn computePeakProminenceDb(
    n_sfb: usize,
    band_db: *const [max_sfb_long]f32,
    bark: *const [max_sfb_long]f32,
    freq_hz: *const [max_sfb_long]f32,
    ath_db: *const [max_sfb_long]f32,
    out_prom_db: *[max_sfb_long]f32,
) void {
    if (n_sfb == 0) return;

    var follower: [max_sfb_long]f32 = undefined;
    follower[0] = band_db[0];
    for (1..n_sfb) |b| {
        const dz = @max(bark[b] - bark[b - 1], 0.25);
        follower[b] = @min(follower[b - 1] + 9.0 * dz, band_db[b]);
    }
    if (n_sfb >= 2) {
        var b: usize = n_sfb - 1;
        while (b > 0) {
            b -= 1;
            const dz = @max(bark[b + 1] - bark[b], 0.25);
            follower[b] = @min(follower[b], @min(follower[b + 1] + 12.0 * dz, band_db[b]));
        }
    }

    const med_offset: f32 = 4.0;
    if (n_sfb >= 5) {
        const m_lo = median3(band_db[0], band_db[1], band_db[2]) - med_offset;
        follower[0] = @max(follower[0], m_lo);
        follower[1] = @max(follower[1], m_lo);
        for (2..n_sfb - 2) |b| {
            const m5 = median5(.{ band_db[b - 2], band_db[b - 1], band_db[b], band_db[b + 1], band_db[b + 2] }) - med_offset;
            follower[b] = @max(follower[b], m5);
        }
        const m_hi = median3(band_db[n_sfb - 3], band_db[n_sfb - 2], band_db[n_sfb - 1]) - med_offset;
        follower[n_sfb - 2] = @max(follower[n_sfb - 2], m_hi);
        follower[n_sfb - 1] = @max(follower[n_sfb - 1], m_hi);
    }

    for (0..n_sfb) |b| {
        const floor_b = @max(follower[b], ath_db[b]);
        const excess = @max(0.0, band_db[b] - floor_b);
        const f = freq_hz[b];
        const freq_weight: f32 = if (f < 1600.0) 0.22 else if (f < 3200.0) 0.14 else 0.06;
        out_prom_db[b] = std.math.clamp(excess * freq_weight, 0.0, 2.2);
    }
}

/// Order-4 spectral Levinson-Durbin ParCor micro-transient detector for wide long SFBs
/// (`width >= 12`). A time-localized micro-transient inside a long MDCT window creates a
/// smooth spectral envelope with strong lag-1..4 autocorrelation across MDCT lines;
/// returns threshold tightening in dB (`0.0 .. 3.5 dB`) when prediction gain exceeds `3.0`.
pub fn computeMicroTransientTightenDb(band_mdct: []const f32) f32 {
    const n = band_mdct.len;
    if (n < 12) return 0.0;

    var r: [5]f32 = @splat(0.0);
    const limit = n - 4;
    const F4 = @Vector(4, f32);
    var v0: F4 = @splat(0.0);
    var v1: F4 = @splat(0.0);
    var v2: F4 = @splat(0.0);
    var v3: F4 = @splat(0.0);
    var v4: F4 = @splat(0.0);
    var i: usize = 0;
    while (i + 4 <= limit) : (i += 4) {
        const x0: F4 = band_mdct[i..][0..4].*;
        const x1: F4 = band_mdct[i + 1 ..][0..4].*;
        const x2: F4 = band_mdct[i + 2 ..][0..4].*;
        const x3: F4 = band_mdct[i + 3 ..][0..4].*;
        const x4: F4 = band_mdct[i + 4 ..][0..4].*;
        v0 = simd.mulAdd(F4, x0, x0, v0);
        v1 = simd.mulAdd(F4, x0, x1, v1);
        v2 = simd.mulAdd(F4, x0, x2, v2);
        v3 = simd.mulAdd(F4, x0, x3, v3);
        v4 = simd.mulAdd(F4, x0, x4, v4);
    }
    r[0] = @reduce(.Add, v0);
    r[1] = @reduce(.Add, v1);
    r[2] = @reduce(.Add, v2);
    r[3] = @reduce(.Add, v3);
    r[4] = @reduce(.Add, v4);
    while (i < n) : (i += 1) {
        const x0 = band_mdct[i];
        r[0] += x0 * x0;
        if (i + 1 < n) r[1] += x0 * band_mdct[i + 1];
        if (i + 2 < n) r[2] += x0 * band_mdct[i + 2];
        if (i + 3 < n) r[3] += x0 * band_mdct[i + 3];
        if (i + 4 < n) r[4] += x0 * band_mdct[i + 4];
    }
    if (!std.math.isFinite(r[0]) or r[0] <= 1e-6) return 0.0;

    // Normalize lag autocorrelations with tiny lag-window damping for stability.
    const inv_r0 = 1.0 / r[0];
    const acf = [5]f32{
        1.0,
        r[1] * inv_r0 * 0.99,
        r[2] * inv_r0 * 0.97,
        r[3] * inv_r0 * 0.94,
        r[4] * inv_r0 * 0.90,
    };

    var a: [5]f32 = @splat(0.0);
    var err: f32 = 1.0;
    for (1..5) |m| {
        var acc: f32 = acf[m];
        for (1..m) |j| {
            acc += a[j] * acf[m - j];
        }
        const k = std.math.clamp(-acc / @max(err, 1e-6), -0.95, 0.95);
        var a_new: [5]f32 = a;
        a_new[m] = k;
        for (1..m) |j| {
            a_new[j] = a[j] + k * a[m - j];
        }
        a = a_new;
        err *= (1.0 - k * k);
        if (err <= 0.05) {
            err = 0.05;
            break;
        }
    }

    const pred_gain = 1.0 / err;
    if (pred_gain <= 3.0) return 0.0;
    // Map pred_gain in [3.0, 12.0] smoothly to [0.0, 3.5] dB of pre-echo tightening.
    const db = 2.4 * @log2(pred_gain / 3.0);
    return std.math.clamp(db, 0.0, 3.5);
}

/// Applies 24 dB stereo inter-aural cross-talk masking floor between a CPE's left and right
/// channels across `n_bands` grouped SFBs (`thr_L = max(thr_L, thr_R / 24dB)` and vice versa),
/// raising only the quieter channel's masking floor without lowering the louder channel's threshold.
pub fn applyStereoCrossTalkFloor(
    thr_l: *[frame.max_grouped_sfb]f32,
    thr_r: *[frame.max_grouped_sfb]f32,
    n_bands: usize,
) void {
    const inv_xtalk: f32 = 1.0 / stereo_crosstalk_lin;
    for (0..n_bands) |i| {
        const tl = thr_l[i];
        const tr = thr_r[i];
        thr_l[i] = @max(tl, tr * inv_xtalk);
        thr_r[i] = @max(tr, tl * inv_xtalk);
    }
}

/// Applies 30 dB surround inter-channel masking floor across front/surround channel groups
/// in 5.1/7.1 layouts (never touching LFE), raising quiet channels to at least `-30 dB`
/// below the loudest channel's masking threshold.
pub fn applySurroundCrossTalkFloor(
    thresholds: [][frame.max_grouped_sfb]f32,
    channels: []const usize,
    n_bands: usize,
) void {
    if (channels.len < 2) return;
    const inv_xtalk: f32 = 1.0 / surround_crosstalk_lin;
    for (0..n_bands) |i| {
        var max_thr: f32 = 0.0;
        for (channels) |c| {
            const t = thresholds[c][i];
            if (std.math.isFinite(t) and t > max_thr) {
                max_thr = t;
            }
        }
        if (max_thr <= 0.0) continue;
        const floor = max_thr * inv_xtalk;
        for (channels) |c| {
            thresholds[c][i] = @max(thresholds[c][i], floor);
        }
    }
}

test "computeLeakBoostDb protects isolated tone peak and adjacent silent valley" {
    var band_db: [max_sfb_long]f32 = @splat(40.0);
    var freq_hz: [max_sfb_long]f32 = @splat(0.0);
    for (0..32) |b| freq_hz[b] = @as(f32, @floatFromInt(b)) * 200.0 + 100.0;
    band_db[10] = 110.0; // +70 dB pure tone peak

    var boost: [max_sfb_long]f32 = @splat(0.0);
    const max_b = computeLeakBoostDb(32, &band_db, &freq_hz, &boost);
    try std.testing.expect(max_b > 5.0);
    try std.testing.expect(boost[10] > 5.0); // loud tone protected against synthesis leakage
    try std.testing.expect(boost[9] > 2.0); // adjacent quiet valley protected against analysis leakage
    try std.testing.expect(boost[11] > 2.0);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), boost[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), boost[25], 1e-4);
}

test "computePeakProminenceDb boosts prominent narrow peak over flat spectrum" {
    var band_db: [max_sfb_long]f32 = @splat(80.0);
    var bark: [max_sfb_long]f32 = @splat(0.0);
    var freq_hz: [max_sfb_long]f32 = @splat(0.0);
    var ath_db: [max_sfb_long]f32 = @splat(30.0);
    for (0..24) |b| {
        bark[b] = @as(f32, @floatFromInt(b)) * 0.7;
        freq_hz[b] = @as(f32, @floatFromInt(b + 1)) * 180.0;
    }
    var prom_flat: [max_sfb_long]f32 = @splat(0.0);
    computePeakProminenceDb(24, &band_db, &bark, &freq_hz, &ath_db, &prom_flat);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), prom_flat[6], 1e-4);

    band_db[6] = 104.0; // +24 dB tonal peak around 1.26 kHz
    var prom_peak: [max_sfb_long]f32 = @splat(0.0);
    computePeakProminenceDb(24, &band_db, &bark, &freq_hz, &ath_db, &prom_peak);
    try std.testing.expect(prom_peak[6] > 1.5);
}

test "computeMicroTransientTightenDb triggers on smooth spectral envelope and ignores noise" {
    // Smooth cosine across frequency lines corresponds to a time-localized impulse.
    var impulse_spec: [24]f32 = undefined;
    for (0..24) |k| {
        impulse_spec[k] = 1000.0 * @cos(@as(f32, @floatFromInt(k)) * 0.25);
    }
    const db_imp = computeMicroTransientTightenDb(&impulse_spec);
    try std.testing.expect(db_imp > 1.5);

    // Alternating +/- broadband noise has low spectral predictability.
    var noise_spec: [24]f32 = .{
        120, -410, 80,  390,  -250, 510,  -90, -330,
        440, -180, -70, 290,  -470, 150,  320, -210,
        95,  380,  -45, -310, 260,  -140, 410, -275,
    };
    const db_noise = computeMicroTransientTightenDb(&noise_spec);
    try std.testing.expect(db_noise < db_imp);
}

test "applyStereoCrossTalkFloor raises quiet channel floor without lowering loud channel" {
    var tl: [frame.max_grouped_sfb]f32 = @splat(1e8);
    var tr: [frame.max_grouped_sfb]f32 = @splat(1e4);
    applyStereoCrossTalkFloor(&tl, &tr, 8);
    try std.testing.expectApproxEqAbs(@as(f32, 1e8), tl[0], 1e-2);
    try std.testing.expectApproxEqAbs(@as(f32, 1e8 / stereo_crosstalk_lin), tr[0], 1.0);

    var thrs: [3][frame.max_grouped_sfb]f32 = .{
        @splat(1e9),
        @splat(1e4),
        @splat(5e7),
    };
    const chs = [_]usize{ 0, 1, 2 };
    applySurroundCrossTalkFloor(&thrs, &chs, 4);
    try std.testing.expectApproxEqAbs(@as(f32, 1e9), thrs[0][0], 1e-1);
    try std.testing.expectApproxEqAbs(@as(f32, 1e9 / surround_crosstalk_lin), thrs[1][0], 1.0);
    try std.testing.expectApproxEqAbs(@as(f32, 5e7), thrs[2][0], 1e-1);
}
