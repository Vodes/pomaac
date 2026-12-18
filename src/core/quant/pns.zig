//! Conservative RDO Perceptual Noise Substitution (ISO/IEC 14496-3 Codebook 13),
//! signal-adaptive bandwidth detection, and anti-birdie HF band control.
//!
//! All state lives in fixed-capacity structs (`PnsState`, `ChannelPnsInfo`) with
//! zero heap allocations on the encoding hot path.

const std = @import("std");
const frame = @import("../bitstream/frame.zig");
const tns = @import("../tns/tns.zig");
const simd = @import("../simd/ops.zig");

pub const max_channels: usize = 8;
pub const max_grouped_sfb: usize = frame.max_grouped_sfb;

/// Maximum per-channel bitrate (bps) at which PNS may activate.
/// Active at low/medium bitrates (<= 56 kbps/ch, e.g. 64–96 kbps stereo); disabled
/// completely at high/transparent bitrates (>= 128 kbps stereo, TVBR 5.0/7.0/10.0).
pub const pns_max_bitrate_per_ch_bps: u32 = 56_000;

/// Minimum band start frequency (Hz) for PNS eligibility.
pub const pns_min_freq_hz: f32 = 4000.0;

/// Minimum band width (lines per window) for reliable sparsity/flatness classification.
pub const pns_min_band_width: usize = 8;

/// Minimum noise-likeness spread score `[0, 1]` required for PNS candidacy.
pub const pns_min_spread: f32 = 0.55;

/// Approximate bitstream signaling cost per PNS band (bits).
pub const pns_signal_bits: f32 = 9.0;

/// Loud-band guard: never substitute bands louder than `8 * thr_real`.
pub const pns_max_energy_to_thr: f32 = 8.0;

/// Number of frames held in the rolling-max adaptive bandwidth detector.
const bw_hist_len: usize = 6;

/// Persistent per-channel PNS debounce, energy-error stabilization, and adaptive
/// bandwidth history (lives inside `Encoder`, zero heap allocations).
pub const PnsState = struct {
    bw_hist: [max_channels][2][bw_hist_len]u8 = @splat(@splat(@splat(0))),
    bw_pos: [max_channels][2]u8 = @splat(@splat(0)),
    bw_init: [max_channels][2]bool = @splat(@splat(false)),

    was_pns: [max_channels][2][max_grouped_sfb]bool = @splat(@splat(@splat(false))),
    run_on: [max_channels][2][max_grouped_sfb]u8 = @splat(@splat(@splat(0))),
    run_off: [max_channels][2][max_grouped_sfb]u8 = @splat(@splat(@splat(0))),
    prev_nrg_err: [max_channels][2][max_grouped_sfb]f32 = @splat(@splat(@splat(0.0))),

    pub fn reset(self: *PnsState) void {
        self.* = .{};
    }

    /// Detects signal-adaptive active bandwidth (`<= policy_max_sfb`) using a top-down
    /// ATH-referenced energy scan smoothed by a 6-frame rolling maximum (instant upward
    /// expansion, 6-frame hold before tightening down). Only drops bands strictly below
    /// the bitrate-scaled ATH floor so audible HF harmonics are never clipped.
    pub fn detectAdaptiveMaxSfb(
        self: *PnsState,
        ch: usize,
        spectrum: *const [1024]f32,
        swb_offsets: []const u16,
        ath: []const f32,
        policy_max_sfb: u8,
        sample_rate: u32,
        per_ch_bps: u32,
        is_short: bool,
    ) u8 {
        if (policy_max_sfb <= 1) return policy_max_sfb;
        const grid: usize = if (is_short) 1 else 0;
        const num_windows: usize = if (is_short) frame.max_short_windows else 1;
        const win_len: usize = if (is_short) 128 else 1024;
        const max_sfb: usize = policy_max_sfb;

        var band_e: [frame.max_sfb_long]f32 = @splat(0.0);
        var peak_e: f32 = 0.0;

        for (0..max_sfb) |b| {
            const start: usize = swb_offsets[b];
            const end: usize = swb_offsets[b + 1];
            if (end <= start) continue;
            var max_win_e: f32 = 0.0;
            for (0..num_windows) |w| {
                const base = w * win_len;
                var acc8: simd.F32x8 = @splat(0.0);
                var k: usize = start;
                while (k + 8 <= end) : (k += 8) {
                    const v = simd.sanitizeFiniteVector(8, spectrum[base + k ..][0..8].*);
                    acc8 = simd.mulAdd(simd.F32x8, v, v, acc8);
                }
                var win_e: f32 = @reduce(.Add, acc8);
                if (k + 4 <= end) {
                    const v = simd.sanitizeFiniteVector(4, spectrum[base + k ..][0..4].*);
                    win_e += @reduce(.Add, v * v);
                    k += 4;
                }
                while (k < end) : (k += 1) {
                    const v = spectrum[base + k];
                    if (std.math.isFinite(v)) win_e += v * v;
                }
                if (win_e > max_win_e) max_win_e = win_e;
            }
            band_e[b] = max_win_e;
            if (max_win_e > peak_e) peak_e = max_win_e;
        }

        // Preserve policy bandwidth during digital silence so lead-ins don't collapse history.
        if (peak_e <= 10.0) {
            return if (self.bw_init[ch][grid]) self.rollingMaxBw(ch, grid, policy_max_sfb) else policy_max_sfb;
        }

        // Minimum safe floor of ~6 kHz so sparse pure tones never collapse the coding grid.
        const nyquist: f32 = @as(f32, @floatFromInt(sample_rate)) * 0.5;
        const floor_line: f32 = (6000.0 / @max(nyquist, 1.0)) * @as(f32, @floatFromInt(win_len));
        var floor_sfb: usize = 1;
        while (floor_sfb < max_sfb and @as(f32, @floatFromInt(swb_offsets[floor_sfb])) < floor_line) : (floor_sfb += 1) {}

        // Bitrate-scaled ATH floor: `-14 dB` below ATH at archival/transparent rates
        // (>= 96 kbps/ch) so even TVBR 10.0 (-10 dB) keeps every coded band, rising
        // smoothly to `-6 dB` below ATH at low/medium rates (<= 48 kbps/ch).
        const rate_t = std.math.clamp(
            (@as(f32, @floatFromInt(per_ch_bps)) - 48_000.0) / 48_000.0,
            0.0,
            1.0,
        );
        const ath_mult: f32 = 0.25 - 0.21 * rate_t;

        var detected: usize = floor_sfb;
        var b: usize = max_sfb;
        while (b > floor_sfb) {
            b -= 1;
            const ath_b: f32 = if (b < ath.len) ath[b] else 1.0;
            const floor_e = @max(ath_b * ath_mult, 1.0);
            if (band_e[b] >= floor_e) {
                detected = b + 1;
                break;
            }
        }

        const det_u8: u8 = @intCast(@min(detected, max_sfb));
        if (!self.bw_init[ch][grid]) {
            @memset(&self.bw_hist[ch][grid], det_u8);
            self.bw_pos[ch][grid] = 0;
            self.bw_init[ch][grid] = true;
            return det_u8;
        }

        const pos = self.bw_pos[ch][grid];
        self.bw_hist[ch][grid][pos] = det_u8;
        self.bw_pos[ch][grid] = @intCast((@as(usize, pos) + 1) % bw_hist_len);
        return self.rollingMaxBw(ch, grid, policy_max_sfb);
    }

    fn rollingMaxBw(self: *const PnsState, ch: usize, grid: usize, policy_max_sfb: u8) u8 {
        var m: u8 = 0;
        for (self.bw_hist[ch][grid]) |v| {
            if (v > m) m = v;
        }
        return @min(m, policy_max_sfb);
    }

    /// Updates temporal debounce counters for one `(channel, grid, band)` and returns
    /// whether PNS should be active on this frame.
    pub fn updateDebounce(
        self: *PnsState,
        ch: usize,
        is_short: bool,
        idx: usize,
        want: bool,
        force_exit: bool,
        near_mask: bool,
        severe_hole: bool,
    ) bool {
        const grid: usize = if (is_short) 1 else 0;
        const was = self.was_pns[ch][grid][idx];
        var ron = self.run_on[ch][grid][idx];
        var roff = self.run_off[ch][grid][idx];

        if (want) {
            if (ron < 255) ron += 1;
            roff = 0;
        } else {
            if (roff < 255) roff += 1;
            ron = 0;
        }
        self.run_on[ch][grid][idx] = ron;
        self.run_off[ch][grid][idx] = roff;

        if (force_exit) {
            // Tolerate a 1-frame loudness blip before kicking an established PNS band off.
            return was and roff < 2;
        }
        if (!was) {
            const enter_frames: u8 = if (near_mask or severe_hole) 2 else 6;
            return ron >= enter_frames;
        }
        if (near_mask) {
            return true;
        }
        return roff < 4;
    }

    /// Commits this frame's finalized PNS active mask for one channel/grid so next frame's
    /// hysteresis sees the true committed state.
    pub fn commitChannelState(
        self: *PnsState,
        ch: usize,
        is_short: bool,
        stream: *const frame.ChannelStream,
    ) void {
        const grid: usize = if (is_short) 1 else 0;
        const total = stream.windowGroups().count * @as(usize, stream.max_sfb);
        for (0..max_grouped_sfb) |i| {
            const active = i < total and stream.codebooks[i] == frame.noise_hcb;
            self.was_pns[ch][grid][i] = active;
            if (!active) {
                self.prev_nrg_err[ch][grid][i] = 0.0;
            }
        }
    }

    /// Quantizes per-window target PNS energy `e_per_win` into ISO/IEC 14496-3 `noise_nrg`
    /// (`E_decoded_per_window = 2^(noise_nrg / 2)`) with `-0.25 * prev_err` temporal
    /// error-feedback stabilization on steady bands.
    pub fn quantizeNoiseEnergy(
        self: *PnsState,
        ch: usize,
        is_short: bool,
        idx: usize,
        e_per_win: f32,
    ) i16 {
        const grid: usize = if (is_short) 1 else 0;
        const safe_e = @max(e_per_win, 1e-12);
        const ideal_nrg: f32 = 2.0 * @log2(safe_e);
        const prev_err = if (self.was_pns[ch][grid][idx]) self.prev_nrg_err[ch][grid][idx] else 0.0;
        const stabilized = ideal_nrg - 0.25 * prev_err;
        const clamped = std.math.clamp(@round(stabilized), @as(f32, frame.noise_energy_min), @as(f32, frame.noise_energy_max));
        const q_nrg: i16 = @intFromFloat(clamped);
        self.prev_nrg_err[ch][grid][idx] = std.math.clamp(clamped - ideal_nrg, -0.5, 0.5);
        return q_nrg;
    }
};

/// Per-frame pre-M/S PNS candidacy and energy metadata for one channel (lives in `Workspace`).
pub const ChannelPnsInfo = struct {
    can_pns: [max_grouped_sfb]bool = @splat(false),
    spread: [max_grouped_sfb]f32 = @splat(0.0),
    /// Outlier-trimmed, short-group damped, spread-weighted per-window energy in original L/R MDCT domain.
    pns_energy_per_win: [max_grouped_sfb]f32 = @splat(0.0),
    /// For CPE bands: true when inter-channel correlation prefers correlated stereo PNS (`ms_used = 1`).
    want_correlated: [max_grouped_sfb]bool = @splat(false),
    has_any: bool = false,

    pub fn reset(self: *ChannelPnsInfo) void {
        @memset(&self.can_pns, false);
        @memset(&self.spread, 0.0);
        @memset(&self.pns_energy_per_win, 0.0);
        @memset(&self.want_correlated, false);
        self.has_any = false;
    }
};

/// Element pairing descriptor passed to the NMR quantizer so CPE PNS decisions remain
/// strictly ISO/IEC 14496-3 compliant (never producing half-M/S + half-PNS bands).
pub const PairLink = struct {
    left_ch: u8,
    right_ch: u8,
    ms_info: *frame.MidSideInfo,
};

pub const QuantPnsContext = struct {
    state: *PnsState,
    infos: []const ChannelPnsInfo,
    /// Map from local channel index (`0..channels.len`) to global encoder channel index (`0..8`).
    global_ch: []const u8,
    pairs: []const PairLink,
};

/// Returns true if any active TNS filter on `tns_data` covers `band` in any window
/// of `[win_base .. win_base + g_len)`.
pub fn tnsCoversBand(
    tns_data: *const frame.TnsData,
    is_short: bool,
    win_base: usize,
    g_len: usize,
    band: usize,
    num_swb: usize,
    max_sfb: u8,
    sample_rate: u32,
) bool {
    if (!tns_data.present) return false;
    const mmm = @min(tns.tnsMaxBands(sample_rate, is_short), @as(usize, max_sfb));
    if (band >= mmm) return false;

    const w_start: usize = if (is_short) win_base else 0;
    const w_count: usize = if (is_short) g_len else 1;
    for (w_start..w_start + w_count) |w| {
        if (tns.activeFilterForBand(tns_data, w, band, num_swb, mmm) != null) return true;
    }
    return false;
}

/// Evaluates Opus 3-point CDF sparsity + 4-quarter balance + SFM noise-likeness and
/// outlier-trimmed energy for every `(group, band)` of one channel on its post-TNS,
/// pre-M/S MDCT spectrum.
pub fn analyzeChannelPns(
    spectrum: *const [1024]f32,
    ch: *const frame.ChannelStream,
    swb_offsets: []const u16,
    max_sfb: u8,
    sample_rate: u32,
    per_ch_bps: u32,
    is_lfe: bool,
    out: *ChannelPnsInfo,
) void {
    out.reset();
    if (is_lfe or per_ch_bps > pns_max_bitrate_per_ch_bps or max_sfb <= 1) return;

    const is_short = ch.isShort();
    const wg = ch.windowGroups();
    const bands: usize = max_sfb;
    const num_swb = swb_offsets.len - 1;
    const win_len_f: f32 = if (is_short) 128.0 else 1024.0;
    const bin_hz: f32 = (@as(f32, @floatFromInt(sample_rate)) * 0.5) / win_len_f;

    var win_base: usize = 0;
    for (wg.slice(), 0..) |g_len_u8, g| {
        const g_len: usize = g_len_u8;
        for (1..bands) |b| {
            const idx = g * bands + b;
            const start: usize = swb_offsets[b];
            const end: usize = swb_offsets[b + 1];
            const width = end - start;
            if (width < pns_min_band_width) continue;

            const freq_hz = @as(f32, @floatFromInt(start)) * bin_hz;
            if (freq_hz < pns_min_freq_hz) continue;

            // Never substitute bands covered by an active TNS filter.
            if (tnsCoversBand(&ch.tns, is_short, win_base, g_len, b, num_swb, max_sfb, sample_rate)) {
                continue;
            }

            const width_f: f32 = @floatFromInt(width);
            const total_lines: usize = width * g_len;
            const total_lines_f: f32 = @floatFromInt(total_lines);

            var total_e: f32 = 0.0;
            var min_win_e: f32 = std.math.floatMax(f32);
            var max_win_e: f32 = 0.0;
            var sum_trim_e: f32 = 0.0;
            var min_trim_e: f32 = std.math.floatMax(f32);
            var c0: usize = 0;
            var c1: usize = 0;
            var c2: usize = 0;
            var log2_sum: f32 = 0.0;
            var q_e: [4]f32 = @splat(0.0);
            var tonal_peak = false;

            const q_step: usize = width / 4;
            var e_buf: [256]f32 = undefined;
            std.debug.assert(width <= e_buf.len and width % 4 == 0);

            for (0..g_len) |w| {
                const base = (win_base + w) * 128;
                var sum8: simd.F32x8 = @splat(0.0);
                var max8: simd.F32x8 = @splat(0.0);
                var j: usize = 0;
                while (j + 8 <= width) : (j += 8) {
                    const v = simd.sanitizeFiniteVector(8, spectrum[base + start + j ..][0..8].*);
                    const e = v * v;
                    e_buf[j..][0..8].* = e;
                    sum8 += e;
                    max8 = @max(max8, e);
                }
                var win_e: f32 = @reduce(.Add, sum8);
                var win_max_e: f32 = @reduce(.Max, max8);
                if (j + 4 <= width) {
                    const v = simd.sanitizeFiniteVector(4, spectrum[base + start + j ..][0..4].*);
                    const e = v * v;
                    e_buf[j..][0..4].* = e;
                    win_e += @reduce(.Add, e);
                    win_max_e = @max(win_max_e, @reduce(.Max, e));
                }

                // Accumulate 4 equal-width quarter energies without integer division.
                inline for (0..4) |qi| {
                    var qs: f32 = 0.0;
                    for (e_buf[qi * q_step .. (qi + 1) * q_step]) |ev| qs += ev;
                    q_e[qi] += qs;
                }

                total_e += win_e;
                if (win_e < min_win_e) min_win_e = win_e;
                if (win_e > max_win_e) max_win_e = win_e;

                if (win_e <= 1e-8 or win_max_e > 0.32 * win_e) {
                    tonal_peak = true;
                    break;
                }

                // Mildly outlier-trimmed per-window energy: blend full and trimmed energy so
                // flat noise bands don't systematically lose 0.5–1.0 dB of loudness.
                const trim_e = @max(win_e - win_max_e, 0.0) * (width_f / @as(f32, @floatFromInt(width - 1)));
                const eff_trim = 0.5 * (win_e + trim_e);
                sum_trim_e += eff_trim;
                if (eff_trim < min_trim_e) min_trim_e = eff_trim;

                // Opus 3-point CDF sparsity + log-energy for spectral flatness (vectorized).
                const inv_win_e = width_f / win_e;
                const log_floor = win_e * 1e-8;
                const inv_v8: simd.F32x8 = @splat(inv_win_e);
                const flr_v8: simd.F32x8 = @splat(log_floor);
                const t0_v8: simd.F32x8 = @splat(0.25);
                const t1_v8: simd.F32x8 = @splat(0.0625);
                const t2_v8: simd.F32x8 = @splat(0.015625);
                var log8: simd.F32x8 = @splat(0.0);
                var k: usize = 0;
                while (k + 8 <= width) : (k += 8) {
                    const e: simd.F32x8 = e_buf[k..][0..8].*;
                    const x2n = e * inv_v8;
                    c0 += @popCount(@as(u8, @bitCast(x2n < t0_v8)));
                    c1 += @popCount(@as(u8, @bitCast(x2n < t1_v8)));
                    c2 += @popCount(@as(u8, @bitCast(x2n < t2_v8)));
                    log8 += simd.fastLog2Vector(8, @max(e, flr_v8));
                }
                log2_sum += @reduce(.Add, log8);
                if (k + 4 <= width) {
                    const e: simd.F32x4 = e_buf[k..][0..4].*;
                    const x2n = e * @as(simd.F32x4, @splat(inv_win_e));
                    c0 += @popCount(@as(u4, @bitCast(x2n < @as(simd.F32x4, @splat(0.25)))));
                    c1 += @popCount(@as(u4, @bitCast(x2n < @as(simd.F32x4, @splat(0.0625)))));
                    c2 += @popCount(@as(u4, @bitCast(x2n < @as(simd.F32x4, @splat(0.015625)))));
                    log2_sum += @reduce(.Add, simd.fastLog2Vector(4, @max(e, @as(simd.F32x4, @splat(log_floor)))));
                }
            }

            if (tonal_peak or total_e <= 1e-6) continue;
            if (g_len > 1 and min_win_e < 0.35 * max_win_e) continue;

            // Reject sparse/tonal bands via Opus CDF thresholds.
            if (2 * c1 >= total_lines or 2 * c2 >= total_lines) continue;

            // 4-quarter energy balance guard (rejects narrow-corner tonal leakage or rolloff edges).
            var q_min = q_e[0];
            var q_max = q_e[0];
            for (q_e[1..]) |qe| {
                if (qe < q_min) q_min = qe;
                if (qe > q_max) q_max = qe;
            }
            if (q_max <= 0.0 or q_min < 0.06 * q_max) continue;

            const c0_frac = @as(f32, @floatFromInt(c0)) / total_lines_f;
            const cdf_spread = std.math.clamp((0.75 - c0_frac) / (0.75 - 0.38), 0.0, 1.0);
            const quarter_spread = std.math.clamp(@sqrt(q_min / q_max), 0.0, 1.0);
            const mean_e = total_e / total_lines_f;
            const geom_e = @exp2(log2_sum / total_lines_f);
            const sfm_spread = std.math.clamp((geom_e / @max(mean_e, 1e-12)) / 0.28, 0.0, 1.0);

            const spread = 0.50 * cdf_spread + 0.30 * sfm_spread + 0.20 * quarter_spread;
            if (spread < pns_min_spread) continue;

            const mean_trim = sum_trim_e / @as(f32, @floatFromInt(g_len));
            // Short-group "Robots fix" (exhale): damp grouped short-window noise energy
            // toward the quietest window in the group so transient valleys aren't over-pumped.
            const e_win_eff = if (g_len > 1) @sqrt(@max(mean_trim * min_trim_e, 0.0)) else mean_trim;
            // Near-unity energy calibration (`0.96`, -0.18 dB) preserves treble loudness
            // without over-pumping noise bursts.
            const weighted_e = e_win_eff * 0.96;
            if (weighted_e <= 1e-8) continue;

            out.can_pns[idx] = true;
            out.spread[idx] = spread;
            out.pns_energy_per_win[idx] = weighted_e;
            out.has_any = true;
        }
        win_base += g_len;
    }
}

/// Applies strict stereo PNS gating on a common-window CPE (using pre-M/S L/R spectra):
/// - Both channels must independently pass noise-likeness candidacy on `(g, b)`.
/// - Bands already assigned Intensity Stereo (`cb == 14/15`) are excluded.
/// - Computes `want_correlated = (ccf > 0.36) and (E_S <= 0.6 * E_M)`.
pub fn finalizePairPns(
    left_spec: *const [1024]f32,
    right_spec: *const [1024]f32,
    left_ch: *const frame.ChannelStream,
    right_ch: *const frame.ChannelStream,
    swb_offsets: []const u16,
    max_sfb: u8,
    left_info: *ChannelPnsInfo,
    right_info: *ChannelPnsInfo,
) void {
    if (!left_info.has_any or !right_info.has_any) {
        left_info.reset();
        right_info.reset();
        return;
    }

    const wg = left_ch.windowGroups();
    const bands: usize = max_sfb;
    var any = false;

    var win_base: usize = 0;
    for (wg.slice(), 0..) |g_len_u8, g| {
        const g_len: usize = g_len_u8;
        for (0..bands) |b| {
            const idx = g * bands + b;
            const r_cb = right_ch.codebooks[idx];
            if (!left_info.can_pns[idx] or !right_info.can_pns[idx] or r_cb == 14 or r_cb == 15) {
                left_info.can_pns[idx] = false;
                right_info.can_pns[idx] = false;
                continue;
            }

            const start: usize = swb_offsets[b];
            const end: usize = swb_offsets[b + 1];
            var e_l_v: simd.F64x4 = @splat(0.0);
            var e_r_v: simd.F64x4 = @splat(0.0);
            var dot_v: simd.F64x4 = @splat(0.0);
            for (0..g_len) |w| {
                const base = (win_base + w) * 128;
                var k: usize = start;
                while (k + 4 <= end) : (k += 4) {
                    const lf = simd.sanitizeFiniteVector(4, left_spec[base + k ..][0..4].*);
                    const rf = simd.sanitizeFiniteVector(4, right_spec[base + k ..][0..4].*);
                    const l: simd.F64x4 = @floatCast(lf);
                    const r: simd.F64x4 = @floatCast(rf);
                    e_l_v = simd.mulAdd(simd.F64x4, l, l, e_l_v);
                    e_r_v = simd.mulAdd(simd.F64x4, r, r, e_r_v);
                    dot_v = simd.mulAdd(simd.F64x4, l, r, dot_v);
                }
            }
            const e_l = @reduce(.Add, e_l_v);
            const e_r = @reduce(.Add, e_r_v);
            const dot = @reduce(.Add, dot_v);
            const denom = @sqrt(e_l * e_r);
            const ccf: f64 = if (denom > 1e-12) dot / denom else 0.0;
            const e_m = 0.25 * (e_l + e_r + 2.0 * dot);
            const e_s = 0.25 * (e_l + e_r - 2.0 * dot);
            const want_corr = (ccf > 0.36) and (e_s <= 0.6 * e_m);

            left_info.want_correlated[idx] = want_corr;
            right_info.want_correlated[idx] = want_corr;
            any = true;
        }
        win_base += g_len;
    }

    left_info.has_any = any;
    right_info.has_any = any;
}

/// Clamps every `NOISE_HCB` (`13`) band's `noise_energies[idx]` in bitstream scan order so:
/// 1. Decoded value stays in ISO/FFmpeg warning-free range `[-100, 155]`.
/// 2. First PNS band's 9-bit PCM delta relative to `global_gain - 90` stays in `[-256, 255]`.
/// 3. Subsequent PNS bands' Huffman DPCM deltas stay in `[-60, +60]`.
///
/// Must be called after `ch.global_gain` is finalized and before bit counting/writing.
pub fn clampChannelNoiseEnergies(ch: *frame.ChannelStream, num_groups: usize) void {
    const bands: usize = ch.max_sfb;
    var prev_noise: i32 = @as(i32, ch.global_gain) - frame.noise_offset;
    var first = true;

    for (0..num_groups) |g| {
        for (0..bands) |b| {
            const idx = g * bands + b;
            if (ch.codebooks[idx] != frame.noise_hcb) continue;

            var nrg: i32 = std.math.clamp(@as(i32, ch.noise_energies[idx]), frame.noise_energy_min, frame.noise_energy_max);
            if (first) {
                nrg = std.math.clamp(nrg, prev_noise - 256, prev_noise + 255);
                first = false;
            } else {
                nrg = std.math.clamp(nrg, prev_noise - 60, prev_noise + 60);
            }
            nrg = std.math.clamp(nrg, frame.noise_energy_min, frame.noise_energy_max);
            ch.noise_energies[idx] = @intCast(nrg);
            prev_noise = nrg;
        }
    }
}

test "clampChannelNoiseEnergies enforces 9-bit PCM and 60-step DPCM bounds with exact bit match" {
    const sfb = @import("../tables/sfb.zig");
    const bit_writer = @import("../bitstream/writer.zig");
    const long_tbl = sfb.longTableForRate(48000);

    var ch: frame.ChannelStream = .{};
    ch.window_sequence = .only_long;
    ch.max_sfb = 36;
    ch.global_gain = 250; // global_gain - 90 = 160, so -100 would delta -260 < -256!

    ch.codebooks[0] = 1;
    ch.scalefactors[0] = 250;
    ch.quantized[0] = 1;

    ch.codebooks[30] = frame.noise_hcb;
    ch.noise_energies[30] = -100;
    ch.codebooks[31] = frame.noise_hcb;
    ch.noise_energies[31] = 120; // jump > +60 from clamped band 30
    ch.codebooks[32] = frame.noise_hcb;
    ch.noise_energies[32] = 10;

    clampChannelNoiseEnergies(&ch, 1);

    // First delta must be legal [-256, 255] relative to 160 => >= -96.
    try std.testing.expectEqual(@as(i16, -96), ch.noise_energies[30]);
    try std.testing.expectEqual(@as(i16, -36), ch.noise_energies[31]);
    try std.testing.expectEqual(@as(i16, 10), ch.noise_energies[32]);

    const counted = frame.countChannelStreamBits(&ch, long_tbl.offsets, true);
    var buf: [256]u8 = undefined;
    var bw = bit_writer.BitWriter.init(&buf);
    try frame.writeChannelStream(&bw, &ch, long_tbl.offsets, true);
    try std.testing.expectEqual(@as(usize, counted), bw.totalBitsWritten());
}

test "analyzeChannelPns accepts dense HF white noise and rejects sparse tonal peaks" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48000);

    var prng = std.Random.DefaultPrng.init(0x5EED_1234);
    const rng = prng.random();

    var noise_spec: [1024]f32 = @splat(0.0);
    var tonal_spec: [1024]f32 = @splat(0.0);
    for (0..1024) |k| {
        // Box-Muller-ish Gaussian sum of uniforms for realistic MDCT noise.
        const g = (rng.float(f32) + rng.float(f32) + rng.float(f32) + rng.float(f32) - 2.0) * 100.0;
        noise_spec[k] = g;
    }
    // Sparse tonal partials every 16 bins.
    var k: usize = 4;
    while (k < 1024) : (k += 16) {
        tonal_spec[k] = 1000.0;
    }

    var ch: frame.ChannelStream = .{};
    ch.window_sequence = .only_long;
    ch.max_sfb = 40;

    var noise_info: ChannelPnsInfo = .{};
    analyzeChannelPns(&noise_spec, &ch, long_tbl.offsets, 40, 48000, 32000, false, &noise_info);
    try std.testing.expect(noise_info.has_any);

    var n_noise_cand: usize = 0;
    for (0..40) |b| {
        if (noise_info.can_pns[b]) {
            n_noise_cand += 1;
            const start_hz = @as(f32, @floatFromInt(long_tbl.offsets[b])) * (24000.0 / 1024.0);
            try std.testing.expect(start_hz >= pns_min_freq_hz);
        }
    }
    try std.testing.expect(n_noise_cand >= 8);

    var tonal_info: ChannelPnsInfo = .{};
    analyzeChannelPns(&tonal_spec, &ch, long_tbl.offsets, 40, 48000, 32000, false, &tonal_info);
    try std.testing.expect(!tonal_info.has_any);

    // Disabled at transparent bitrates (> 48 kbps/ch).
    var high_info: ChannelPnsInfo = .{};
    analyzeChannelPns(&noise_spec, &ch, long_tbl.offsets, 40, 48000, 96000, false, &high_info);
    try std.testing.expect(!high_info.has_any);
}

test "detectAdaptiveMaxSfb tracks 12 kHz bandlimited spectrum and expands immediately on HF return" {
    const sfb = @import("../tables/sfb.zig");
    const long_tbl = sfb.longTableForRate(48000);

    var state: PnsState = .{};
    var spec_12k: [1024]f32 = @splat(0.0);
    // Active up to 12 kHz (bin 512 at 48 kHz).
    for (0..512) |k| spec_12k[k] = 500.0;

    var ath: [frame.max_sfb_long]f32 = @splat(1e5);
    const policy_max: u8 = 46;
    const bw1 = state.detectAdaptiveMaxSfb(0, &spec_12k, long_tbl.offsets, &ath, policy_max, 48000, 48000, false);
    // 512 lines corresponds to SFB 35 at 48 kHz long (offsets[35] == 512).
    try std.testing.expect(bw1 < policy_max);
    try std.testing.expect(bw1 >= 34 and bw1 <= 36);

    // Sudden wideband HF return must expand immediately on the very next frame.
    var spec_full: [1024]f32 = @splat(500.0);
    const bw2 = state.detectAdaptiveMaxSfb(0, &spec_full, long_tbl.offsets, &ath, policy_max, 48000, 48000, false);
    try std.testing.expectEqual(policy_max, bw2);

    // Dropping back to 12 kHz holds full bandwidth for 5 frames before tightening on frame 6.
    for (0..5) |_| {
        const bw_hold = state.detectAdaptiveMaxSfb(0, &spec_12k, long_tbl.offsets, &ath, policy_max, 48000, 48000, false);
        try std.testing.expectEqual(policy_max, bw_hold);
    }
    const bw_drop = state.detectAdaptiveMaxSfb(0, &spec_12k, long_tbl.offsets, &ath, policy_max, 48000, 48000, false);
    try std.testing.expectEqual(bw1, bw_drop);
}
