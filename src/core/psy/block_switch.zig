//! AAC-LC transient detection, ISO/IEC 14496-3 window sequence state machine,
//! dynamic KBD/SINE window-shape selection, and short-window scalefactor grouping.
//!
//! Full mode combines:
//! - Exact 512-sample aligned lookahead (`[curr_hop[512..1024], next_hop[0..512]]`)
//!   matching the 1024-sample core of Frame `t+1`'s `EIGHT_SHORT` block.
//! - Bidirectional temporal-masking transient analysis (2nd-order HPF + forward
//!   6.7 dB/ms post-masking & backward 13.9 dB/ms pre-masking IIR harmonic metric).
//! - O(N) 2nd-order covariance LPC pure-tone detector (`toneDetect`) to veto false
//!   low-frequency pure-tone switches and flag steep tonal frames for KBD windowing.
//! - Dual-envelope (broadband + HP) gap-onset detector with HF-novelty veto.
//! - Dynamic per-frame KBD vs. SINE window-shape switching (CPE-synchronized).
//!
//! Fast mode keeps the lightweight biquad HPF detector with the same exact
//! 512-sample alignment and ISO window-sequence state machine.
//!
//! All state is fixed-size per channel with zero heap allocations.

const std = @import("std");
const mdct = @import("../mdct/mdct.zig");
const frame = @import("../bitstream/frame.zig");
const simd = @import("../simd/ops.zig");

pub const subblocks_per_hop: usize = 16;
pub const samples_per_subblock: usize = 64; // 16 * 64 = 1024 (~1.33 ms at 48 kHz)
const lookahead_offset: usize = 512; // 448 + 64: exact center of w0 rise .. w7 fall
const env_hist_len: usize = 32; // 32 * 64 = 2048 samples (~42.7 ms at 48 kHz)

/// Lookup table of `6 * 64 / x` for fast harmonic-mean unmasking accumulation.
const inv_table = [128]u8{
    255, 255, 156, 110, 86, 70, 59, 51, 45, 40, 37, 33, 31, 28, 26, 25,
    23,  22,  21,  20,  19, 18, 17, 16, 16, 15, 15, 14, 13, 13, 12, 12,
    12,  12,  11,  11,  11, 10, 10, 10, 9,  9,  9,  9,  9,  9,  8,  8,
    8,   8,   8,   7,   7,  7,  7,  7,  7,  6,  6,  6,  6,  6,  6,  6,
    6,   6,   6,   6,   6,  6,  6,  6,  6,  5,  5,  5,  5,  5,  5,  5,
    5,   5,   5,   5,   5,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,
    4,   4,   4,   4,   4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  3,  3,
    3,   3,   3,   3,   3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  2,
};

/// High-pass 2nd-order Butterworth coefficients (~1.8 kHz normalized to `sample_rate`)
/// used by the lightweight `--fast` transient path.
const BiquadHpf = struct {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,

    fn init(sample_rate: u32) BiquadHpf {
        const fs: f64 = @floatFromInt(@max(sample_rate, 8000));
        const fc: f64 = @min(1800.0, fs * 0.22);
        const w0 = 2.0 * std.math.pi * fc / fs;
        const cos_w0 = @cos(w0);
        const sin_w0 = @sin(w0);
        const alpha = sin_w0 / @sqrt(2.0);
        const a0 = 1.0 + alpha;
        return .{
            .b0 = @floatCast(((1.0 + cos_w0) * 0.5) / a0),
            .b1 = @floatCast((-(1.0 + cos_w0)) / a0),
            .b2 = @floatCast(((1.0 + cos_w0) * 0.5) / a0),
            .a1 = @floatCast((-2.0 * cos_w0) / a0),
            .a2 = @floatCast((1.0 - alpha) / a0),
        };
    }
};

pub const ToneInfo = struct {
    toneishness: f32 = 0.0,
    freq_hz: f32 = -1.0,
};

const ChannelDetectResult = struct {
    attack: bool = false,
    mask_metric: i32 = 0,
    tf_estimate: f32 = 0.0,
    max_win_ratio: f32 = 1.0,
    min_win_ratio: f32 = 1.0,
};

/// Per-channel transient detector and ISO window-sequence state machine.
pub const ChannelSwitchState = struct {
    /// Fast-mode biquad HPF delay registers.
    z1: f32 = 0.0,
    z2: f32 = 0.0,

    /// Fast-mode smoothed sub-block high-pass energy and peak followers (16-bit PCM scale).
    avg_energy: f32 = 5e5,
    avg_peak: f32 = 100.0,

    /// Full-mode 2nd-order HPF `(1 - 2z^-1 + z^-2) / (1 - z^-1 + 0.5z^-2)` state.
    hp_mem0: f32 = 0.0,
    hp_mem1: f32 = 0.0,
    /// Full-mode forward masking energy follower carried across contiguous hops.
    fwd_env_mem: f32 = 0.0,
    /// Previous sample for continuous first-difference HF-novelty calculation.
    prev_sample: f32 = 0.0,
    /// Previous 128-sample block energy for intra-frame variance ratio.
    prev_block_e: f32 = 1e6,

    /// Dual-envelope gap-onset and HF-novelty history (32 sub-blocks of 64 samples).
    raw_env_hist: [env_hist_len]f32 = @splat(1.0),
    hp_env_hist: [env_hist_len]f32 = @splat(1.0),
    dif_env_hist: [env_hist_len]f32 = @splat(1.0),
    gap_wall_raw: f32 = 1.0,
    gap_wall_hp: f32 = 1.0,

    /// Sequence planned for the upcoming frame (`only_long`, `eight_short`, or `long_stop`).
    /// Note: `long_start` is emitted immediately on the current frame and transitions
    /// `next_seq` to `eight_short`.
    next_seq: mdct.WindowSequence = .only_long,

    pub fn reset(self: *ChannelSwitchState) void {
        self.* = .{};
    }
};

pub const BlockSwitcher = struct {
    sample_rate: u32,
    effective_per_ch_bps: u32,
    hpf: BiquadHpf,
    /// Fast-mode attack energy/peak jump thresholds.
    energy_ratio: f32,
    peak_ratio: f32,
    min_energy_gate: f32,
    min_peak_gate: f32,
    /// Full-mode rate-adapted temporal masking IIR coefficients (per 2-sample pair).
    fwd_decay: f32,
    bwd_decay: f32,
    /// Suppress weak transients at low bitrates to avoid excessive short-block overhead.
    allow_weak_transients: bool,
    /// Disables short blocks only at ultra-low bitrates where short-window overhead hurts quality.
    allow_short: bool,

    states: [8]ChannelSwitchState = @splat(.{}),

    /// Diagnostics / rate-control side outputs.
    /// `last_*` holds the lookahead (`Frame t+1`) estimate; `curr_*` holds the 1-frame-delayed
    /// estimate aligned to the current frame (`Frame t` MDCT center).
    last_tf_estimate: [8]f32 = @splat(0.0),
    last_toneishness: [8]f32 = @splat(0.0),
    last_tone_freq_hz: [8]f32 = @splat(-1.0),
    curr_toneishness: [8]f32 = @splat(0.0),
    curr_tone_freq_hz: [8]f32 = @splat(-1.0),

    pub fn init(sample_rate: u32, effective_per_ch_bps: u32) BlockSwitcher {
        const fs_u = @max(sample_rate, 8000);
        const fs: f64 = @floatFromInt(fs_u);
        const allow_weak = effective_per_ch_bps < 32_000;

        // Match Opus's exact 48 kHz temporal masking time constants across all sample rates:
        //   normal forward post-masking: 6.7 dB/ms (`0.0625` at 48 kHz)
        //   low-rate forward post-masking: 3.3 dB/ms (`0.03125` at 48 kHz)
        //   backward pre-masking: 13.9 dB/ms (`0.125` at 48 kHz)
        const tau_fwd: f64 = if (allow_weak)
            2.0 / (-48000.0 * @log(1.0 - 0.03125))
        else
            2.0 / (-48000.0 * @log(1.0 - 0.0625));
        const tau_bwd: f64 = 2.0 / (-48000.0 * @log(1.0 - 0.125));
        const fwd_decay: f32 = @floatCast(std.math.clamp(1.0 - @exp(-2.0 / (tau_fwd * fs)), 0.02, 0.50));
        const bwd_decay: f32 = @floatCast(std.math.clamp(1.0 - @exp(-2.0 / (tau_bwd * fs)), 0.04, 0.65));

        const energy_ratio: f32 = if (effective_per_ch_bps >= 80_000)
            5.0
        else if (effective_per_ch_bps >= 48_000)
            6.0
        else if (effective_per_ch_bps >= 28_000)
            8.5
        else
            12.0;

        const peak_ratio: f32 = if (effective_per_ch_bps >= 80_000)
            2.6
        else if (effective_per_ch_bps >= 48_000)
            2.9
        else
            3.6;

        return .{
            .sample_rate = fs_u,
            .effective_per_ch_bps = effective_per_ch_bps,
            .hpf = BiquadHpf.init(fs_u),
            .energy_ratio = energy_ratio,
            .peak_ratio = peak_ratio,
            .min_energy_gate = 64.0 * 320.0 * 320.0,
            .min_peak_gate = 450.0,
            .fwd_decay = fwd_decay,
            .bwd_decay = bwd_decay,
            .allow_weak_transients = allow_weak,
            .allow_short = effective_per_ch_bps >= 16_000,
        };
    }

    pub fn reset(self: *BlockSwitcher) void {
        for (&self.states) |*s| s.reset();
        @memset(&self.last_tf_estimate, 0.0);
        @memset(&self.last_toneishness, 0.0);
        @memset(&self.last_tone_freq_hz, -1.0);
        @memset(&self.curr_toneishness, 0.0);
        @memset(&self.curr_tone_freq_hz, -1.0);
    }

    /// Assembles the exact 512-sample aligned lookahead hop `[curr_hop[512..1024], next_hop[0..512]]`
    /// corresponding to the 1024-sample core of Frame `t+1`'s `EIGHT_SHORT` block.
    inline fn buildAlignedLookahead(
        curr_hop: *const [1024]f32,
        next_hop: *const [1024]f32,
        out: *[1024]f32,
    ) void {
        @memcpy(out[0..lookahead_offset], curr_hop[lookahead_offset..1024]);
        @memcpy(out[lookahead_offset..1024], next_hop[0..lookahead_offset]);
    }

    /// Runs the 2nd-order forward+backward covariance LPC solve at lag `delay` using 4-wide f64 SIMD.
    fn toneLpc(x: *const [1024]f64, delay: usize, lpc: *[2]f32) bool {
        const len = x.len;
        if (len <= 2 * delay) return true;

        const F4 = @Vector(4, f64);
        var acc00: F4 = @splat(0.0);
        var acc01: F4 = @splat(0.0);
        var acc02: F4 = @splat(0.0);
        const limit = len - 2 * delay;
        var i: usize = 0;
        while (i + 4 <= limit) : (i += 4) {
            const x0: F4 = x[i..][0..4].*;
            const x1: F4 = x[i + delay ..][0..4].*;
            const x2: F4 = x[i + 2 * delay ..][0..4].*;
            acc00 = simd.mulAdd(F4, x0, x0, acc00);
            acc01 = simd.mulAdd(F4, x0, x1, acc01);
            acc02 = simd.mulAdd(F4, x0, x2, acc02);
        }
        var r00: f64 = @reduce(.Add, acc00);
        var r01: f64 = @reduce(.Add, acc01);
        var r02: f64 = @reduce(.Add, acc02);
        while (i < limit) : (i += 1) {
            const x0 = x[i];
            const x1 = x[i + delay];
            const x2 = x[i + 2 * delay];
            r00 += x0 * x0;
            r01 += x0 * x1;
            r02 += x0 * x2;
        }

        var edges: f64 = 0.0;
        for (0..delay) |k| {
            const a = x[limit + k];
            const b = x[k];
            edges += a * a - b * b;
        }
        const r11_f = r00 + edges;

        edges = 0.0;
        for (0..delay) |k| {
            const a = x[len - delay + k];
            const b = x[k + delay];
            edges += a * a - b * b;
        }
        const r22_f = r11_f + edges;

        edges = 0.0;
        for (0..delay) |k| {
            const a0 = x[limit + k];
            const a1 = x[len - delay + k];
            const b0 = x[k];
            const b1 = x[k + delay];
            edges += a0 * a1 - b0 * b1;
        }
        const r12_f = r01 + edges;

        // Sum forward and time-reversed (backward) normal equations.
        const R00 = r00 + r22_f;
        const R01 = r01 + r12_f;
        const R11 = 2.0 * r11_f;
        const R02 = 2.0 * r02;
        const R12 = R01;

        const den = R00 * R11 - R01 * R01;
        if (!std.math.isFinite(den) or den <= 0.001 * (R00 * R11) or R00 <= 1e-3) {
            return true;
        }

        const num1 = R02 * R11 - R01 * R12;
        const num0 = R00 * R12 - R02 * R01;
        lpc[1] = @floatCast(std.math.clamp(num1 / den, -1.0, 1.0));
        lpc[0] = @floatCast(std.math.clamp(num0 / den, -1.999999, 1.999999));
        return false;
    }

    /// O(N) 2nd-order covariance LPC pure-tone detector (adapted from Opus CELT).
    /// Returns squared pole radius `toneishness ∈ [0, 1]` and estimated frequency in Hz.
    pub fn detectTone(la_l: *const [1024]f32, la_r: ?*const [1024]f32, sample_rate: u32) ToneInfo {
        var x: [1024]f64 = undefined;
        var energy_acc: simd.F32x8 = @splat(0.0);
        const half8: simd.F32x8 = @splat(0.5);
        if (la_r) |r| {
            var i: usize = 0;
            while (i < 1024) : (i += 8) {
                const vl = simd.sanitizeFiniteVector(8, la_l[i..][0..8].*);
                const vr = simd.sanitizeFiniteVector(8, r[i..][0..8].*);
                const s = (vl + vr) * half8;
                energy_acc = simd.mulAdd(simd.F32x8, s, s, energy_acc);
                inline for (0..8) |lane| {
                    x[i + lane] = @floatCast(s[lane]);
                }
            }
        } else {
            var i: usize = 0;
            while (i < 1024) : (i += 8) {
                const v = simd.sanitizeFiniteVector(8, la_l[i..][0..8].*);
                energy_acc = simd.mulAdd(simd.F32x8, v, v, energy_acc);
                inline for (0..8) |lane| {
                    x[i + lane] = @floatCast(v[lane]);
                }
            }
        }
        const energy: f32 = @reduce(.Add, energy_acc);
        if (!std.math.isFinite(energy) or energy < 1024.0 * 64.0 * 64.0) {
            return .{};
        }

        var lpc: [2]f32 = .{ 0.0, 0.0 };
        var delay: usize = 1;
        const max_delay: usize = @max(@as(usize, 1), @as(usize, sample_rate / 3000));
        var fail = toneLpc(&x, delay, &lpc);
        while (delay < max_delay and (fail or (lpc[0] > 1.0 and lpc[1] < 0.0))) {
            delay *= 2;
            fail = toneLpc(&x, delay, &lpc);
        }

        // Complex conjugate pole pair test: `a1^2 + 4*a2 < 0` (where `a1 = lpc[0], a2 = lpc[1]`).
        if (!fail and (lpc[0] * lpc[0] + 3.999999 * lpc[1]) < 0.0) {
            const toneishness = std.math.clamp(-lpc[1], 0.0, 1.0);
            const omega = std.math.acos(std.math.clamp(0.5 * lpc[0], -1.0, 1.0)) / @as(f32, @floatFromInt(delay));
            const freq_hz = omega * @as(f32, @floatFromInt(sample_rate)) / (2.0 * std.math.pi);
            return .{
                .toneishness = toneishness,
                .freq_hz = freq_hz,
            };
        }
        return .{};
    }

    fn runFullHpfSubblockSanitized(
        sub: *const [samples_per_subblock]f32,
        hp_out: *[samples_per_subblock]f32,
        mem0_io: *f32,
        mem1_io: *f32,
        prev_x_io: *f32,
    ) struct { r_pk: f32, h_pk: f32, d_pk: f32, sub_sq: f32 } {
        var mem0 = if (std.math.isFinite(mem0_io.*)) mem0_io.* else 0.0;
        var mem1 = if (std.math.isFinite(mem1_io.*)) mem1_io.* else 0.0;
        var prev_x = if (std.math.isFinite(prev_x_io.*)) prev_x_io.* else 0.0;
        var r_pk: f32 = 1.0;
        var h_pk: f32 = 1.0;
        var d_pk: f32 = 1.0;
        var sub_sq: f32 = 0.0;
        for (0..samples_per_subblock) |j| {
            const raw = sub[j];
            const x: f32 = if (std.math.isFinite(raw)) raw else 0.0;
            r_pk = @max(r_pk, @abs(x));
            d_pk = @max(d_pk, @abs(x - prev_x));
            prev_x = x;

            const y = mem0 + x;
            const mem00 = mem0;
            mem0 = mem0 - x + 0.5 * mem1;
            mem1 = x - mem00;
            if (!std.math.isFinite(y) or !std.math.isFinite(mem0) or !std.math.isFinite(mem1)) {
                mem0 = 0.0;
                mem1 = 0.0;
                hp_out[j] = 0.0;
                continue;
            }
            hp_out[j] = y;
            h_pk = @max(h_pk, @abs(y));
            sub_sq = simd.mulAdd(f32, y, y, sub_sq);
        }
        mem0_io.* = mem0;
        mem1_io.* = mem1;
        prev_x_io.* = prev_x;
        return .{
            .r_pk = r_pk,
            .h_pk = h_pk,
            .d_pk = d_pk,
            .sub_sq = if (std.math.isFinite(sub_sq)) sub_sq else 0.0,
        };
    }

    /// Full-mode bidirectional temporal-masking + dual-envelope gap-onset transient detector
    /// operating on the exact 512-sample aligned lookahead `la[0..1024]`.
    fn detectChannelFull(
        self: *BlockSwitcher,
        ch: usize,
        la: *const [1024]f32,
        tone: ToneInfo,
    ) ChannelDetectResult {
        const st = &self.states[ch];
        const len: usize = 1024;
        const len2: usize = len / 2;

        // 1. 2nd-order HPF `(1 - 2z^-1 + z^-2) / (1 - z^-1 + 0.5z^-2)` + per-subblock
        //    broadband, HP, and first-difference envelopes + 128-sample block energies.
        var hp_buf: [len]f32 = undefined;
        var raw_sub: [subblocks_per_hop]f32 = @splat(1.0);
        var hp_sub: [subblocks_per_hop]f32 = @splat(1.0);
        var dif_sub: [subblocks_per_hop]f32 = @splat(1.0);
        var blk_e: [8]f32 = @splat(0.0);

        var mem0 = st.hp_mem0;
        var mem1 = st.hp_mem1;
        var prev_x = st.prev_sample;
        var max_hp_peak: f32 = 0.0;

        for (0..subblocks_per_hop) |sb| {
            const base = sb * samples_per_subblock;
            const sub = la[base..][0..samples_per_subblock];
            const hp_sub_out = hp_buf[base..][0..samples_per_subblock];
            const mem0_saved = mem0;
            const mem1_saved = mem1;
            const prev_x_saved = prev_x;

            var r_pk: f32 = 1.0;
            var h_pk: f32 = 1.0;
            var d_pk: f32 = 1.0;
            var sub_sq: f32 = 0.0;
            for (0..samples_per_subblock) |j| {
                const x = sub[j];
                r_pk = @max(r_pk, @abs(x));
                d_pk = @max(d_pk, @abs(x - prev_x));
                prev_x = x;

                const y = mem0 + x;
                const mem00 = mem0;
                mem0 = simd.mulAdd(f32, 0.5, mem1, mem0 - x);
                mem1 = x - mem00;
                hp_sub_out[j] = y;
                h_pk = @max(h_pk, @abs(y));
                sub_sq = simd.mulAdd(f32, y, y, sub_sq);
            }

            if (!std.math.isFinite(sub_sq) or !std.math.isFinite(r_pk) or !std.math.isFinite(d_pk) or
                !std.math.isFinite(mem0) or !std.math.isFinite(mem1))
            {
                mem0 = mem0_saved;
                mem1 = mem1_saved;
                prev_x = prev_x_saved;
                const clean = runFullHpfSubblockSanitized(sub, hp_sub_out, &mem0, &mem1, &prev_x);
                r_pk = clean.r_pk;
                h_pk = clean.h_pk;
                d_pk = clean.d_pk;
                sub_sq = clean.sub_sq;
            }

            raw_sub[sb] = r_pk;
            hp_sub[sb] = h_pk;
            dif_sub[sb] = d_pk;
            if (h_pk > max_hp_peak) max_hp_peak = h_pk;
            blk_e[sb >> 1] += sub_sq;
        }
        st.hp_mem0 = mem0;
        st.hp_mem1 = mem1;
        st.prev_sample = prev_x;

        // Compute intra-frame 128-sample block energy variance ratios (for dynamic KBD selection).
        var max_win_ratio: f32 = 1.0;
        var min_win_ratio: f32 = 1.0;
        var prev_be = @max(st.prev_block_e, 1e6);
        for (0..8) |b| {
            const cur_be = @max(blk_e[b], 1e6);
            const ratio = cur_be / prev_be;
            if (ratio > max_win_ratio) max_win_ratio = ratio;
            if (ratio < min_win_ratio) min_win_ratio = ratio;
            prev_be = cur_be;
        }
        st.prev_block_e = prev_be;

        // 2. Forward post-masking & backward pre-masking IIR on half-rate HP energy.
        var env: [len2]f32 = undefined;
        var mean_sum: f64 = 0.0;
        const fwd = self.fwd_decay;
        const one_minus_fwd = 1.0 - fwd;
        var env_mem: f32 = if (std.math.isFinite(st.fwd_env_mem)) st.fwd_env_mem else 0.0;

        for (0..len2) |i| {
            const h0 = hp_buf[2 * i];
            const h1 = hp_buf[2 * i + 1];
            const x2 = simd.mulAdd(f32, h0, h0, h1 * h1);
            mean_sum += x2;
            env_mem = simd.mulAdd(f32, one_minus_fwd, env_mem, x2);
            env[i] = fwd * env_mem;
        }
        st.fwd_env_mem = if (std.math.isFinite(env_mem)) env_mem else 0.0;

        const bwd = self.bwd_decay;
        const one_minus_bwd = 1.0 - bwd;
        var bwd_mem: f32 = 0.0;
        var max_e: f32 = 0.0;
        var idx: usize = len2;
        while (idx > 0) {
            idx -= 1;
            bwd_mem = env[idx] + one_minus_bwd * bwd_mem;
            const v = bwd * bwd_mem;
            env[idx] = v;
            if (v > max_e) max_e = v;
        }

        var mask_metric: i32 = 0;
        if (max_hp_peak >= 300.0 and mean_sum >= 1e6 and max_e > 1.0) {
            const mean_geom = @sqrt(mean_sum * @as(f64, max_e) * 0.5 * @as(f64, @floatFromInt(len2)));
            if (std.math.isFinite(mean_geom) and mean_geom > 1.0) {
                const norm: f64 = @as(f64, @floatFromInt(len2)) / (1e-6 + 0.5 * mean_geom);
                var unmask: i32 = 0;
                var sample_i: usize = 4;
                const sample_end: usize = len2 - 5;
                while (sample_i < sample_end) : (sample_i += 4) {
                    const scaled = 64.0 * norm * (@as(f64, env[sample_i]) + 1e-6);
                    const id: usize = @intFromFloat(std.math.clamp(@floor(scaled), 0.0, 127.0));
                    unmask += inv_table[id];
                }
                const span: i32 = @intCast(sample_end - 4);
                mask_metric = @divTrunc(64 * unmask * 4, 6 * span);
            }
        }

        // 3. Dual-envelope gap-onset detector (broadband + HP) with HF-novelty veto.
        var raw_ext: [env_hist_len + subblocks_per_hop]f32 = undefined;
        var hp_ext: [env_hist_len + subblocks_per_hop]f32 = undefined;
        var dif_ext: [env_hist_len + subblocks_per_hop]f32 = undefined;
        @memcpy(raw_ext[0..env_hist_len], &st.raw_env_hist);
        @memcpy(raw_ext[env_hist_len..], &raw_sub);
        @memcpy(hp_ext[0..env_hist_len], &st.hp_env_hist);
        @memcpy(hp_ext[env_hist_len..], &hp_sub);
        @memcpy(dif_ext[0..env_hist_len], &st.dif_env_hist);
        @memcpy(dif_ext[env_hist_len..], &dif_sub);

        const gap_depth: f32 = 6.0;
        const gap_back: usize = 24;
        const gap_level: f32 = 0.40;
        const gap_floor: f32 = if (self.allow_weak_transients) 6000.0 else 4000.0;
        const gap_tower: f32 = 4.0;

        var gap_attack = false;
        const env_ptrs = [2]*const [env_hist_len + subblocks_per_hop]f32{ &raw_ext, &hp_ext };
        const wall_ptrs = [2]*f32{ &st.gap_wall_raw, &st.gap_wall_hp };

        for (0..2) |e_idx| {
            const ev = env_ptrs[e_idx];
            var wall = wall_ptrs[e_idx].*;
            for (0..subblocks_per_hop) |sb| {
                const pos = env_hist_len + sb;
                const cand = ev[pos];
                const quiet = wall / gap_depth;

                var k0: usize = 0;
                for (3..9) |k| {
                    if (ev[pos - k] < quiet) {
                        k0 = k;
                        break;
                    }
                }
                var run: usize = 0;
                if (k0 != 0) {
                    var k = k0;
                    while (k <= gap_back and ev[pos - k] < quiet) : (k += 1) {
                        run += 1;
                    }
                }
                if (e_idx == 1 and run < 4) {
                    var dmax_hp: f32 = 1.0;
                    for (3..gap_back + 1) |k| {
                        dmax_hp = @max(dmax_hp, ev[pos - k]);
                    }
                    if (cand > gap_tower * dmax_hp) {
                        run = 4;
                    }
                }

                if (run >= 4 and cand > gap_level * wall and cand > gap_floor) {
                    // Apply HF-novelty veto on broadband-only candidates when pre-echo is
                    // masked by surrounding signal and first-difference has no HF jump.
                    var veto = false;
                    if (e_idx == 0) {
                        var dmax: f32 = 1.0;
                        for (1..31) |k| {
                            dmax = @max(dmax, dif_ext[pos - k]);
                        }
                        var premin: f32 = 1e30;
                        for (1..5) |k| {
                            premin = @min(premin, hp_ext[pos - k]);
                        }
                        if (dif_ext[pos] < 4.0 * dmax and dif_ext[pos] < 2000.0 and premin * 8.0 > hp_ext[pos]) {
                            veto = true;
                        }
                    }
                    if (!veto) gap_attack = true;
                }
                wall = @max(wall * 0.996, cand);
            }
            wall_ptrs[e_idx].* = if (std.math.isFinite(wall)) wall else 1.0;
        }

        // Roll envelope histories forward by `subblocks_per_hop` (16).
        @memcpy(st.raw_env_hist[0 .. env_hist_len - subblocks_per_hop], raw_ext[subblocks_per_hop..env_hist_len]);
        @memcpy(st.raw_env_hist[env_hist_len - subblocks_per_hop ..], &raw_sub);
        @memcpy(st.hp_env_hist[0 .. env_hist_len - subblocks_per_hop], hp_ext[subblocks_per_hop..env_hist_len]);
        @memcpy(st.hp_env_hist[env_hist_len - subblocks_per_hop ..], &hp_sub);
        @memcpy(st.dif_env_hist[0 .. env_hist_len - subblocks_per_hop], dif_ext[subblocks_per_hop..env_hist_len]);
        @memcpy(st.dif_env_hist[env_hist_len - subblocks_per_hop ..], &dif_sub);

        // 4. Combine bidirectional masking metric and gap-onset detector, then apply LF pure-tone veto
        //    and low-bitrate weak-transient suppression.
        var is_transient = (mask_metric > 200) or gap_attack;

        // Veto false short-blocks on partial cycles of low-frequency pure tones (< 200 Hz).
        if (tone.toneishness > 0.98 and tone.freq_hz >= 0.0 and tone.freq_hz < 200.0) {
            is_transient = false;
            mask_metric = 0;
        }

        // At low bitrates (< 32 kbps/ch), keep mild transients on long blocks (TNS + Sine)
        // while letting strong attacks (`mask_metric >= 450` or strong gap-onset) switch short.
        if (self.allow_weak_transients and is_transient and !gap_attack and mask_metric < 450) {
            is_transient = false;
        }

        const tf_max = @max(0.0, @sqrt(27.0 * @as(f32, @floatFromInt(@max(mask_metric, 0)))) - 42.0);
        const tf_est = @sqrt(@max(0.0, 0.0069 * @min(163.0, tf_max) - 0.139));

        return .{
            .attack = is_transient and self.allow_short,
            .mask_metric = mask_metric,
            .tf_estimate = tf_est,
            .max_win_ratio = max_win_ratio,
            .min_win_ratio = min_win_ratio,
        };
    }

    fn runBiquadSubblockSanitized(
        c: BiquadHpf,
        samples: *const [samples_per_subblock]f32,
        z1_io: *f32,
        z2_io: *f32,
    ) struct { sub_e: f32, sub_p: f32 } {
        var z1 = z1_io.*;
        var z2 = z2_io.*;
        var sub_e: f32 = 0.0;
        var sub_p: f32 = 0.0;
        for (samples) |raw_x| {
            const x: f32 = if (std.math.isFinite(raw_x)) raw_x else 0.0;
            const y = c.b0 * x + z1;
            z1 = c.b1 * x - c.a1 * y + z2;
            z2 = c.b2 * x - c.a2 * y;
            if (!std.math.isFinite(y) or !std.math.isFinite(z1) or !std.math.isFinite(z2)) {
                z1 = 0.0;
                z2 = 0.0;
                continue;
            }
            sub_e += y * y;
            const ay = @abs(y);
            if (ay > sub_p) sub_p = ay;
        }
        z1_io.* = z1;
        z2_io.* = z2;
        return .{
            .sub_e = if (std.math.isFinite(sub_e)) sub_e else 0.0,
            .sub_p = if (std.math.isFinite(sub_p)) sub_p else 0.0,
        };
    }

    inline fn finalizeSubblockFast(
        self: *const BlockSwitcher,
        sub: *const [samples_per_subblock]f32,
        sub_e_in: f32,
        sub_p_in: f32,
        z1: *f32,
        z2: *f32,
        z1_saved: f32,
        z2_saved: f32,
        avg_e: *f32,
        avg_p: *f32,
    ) bool {
        var sub_e = sub_e_in;
        var sub_p = sub_p_in;
        if (!std.math.isFinite(sub_e) or !std.math.isFinite(sub_p) or !std.math.isFinite(z1.*) or !std.math.isFinite(z2.*)) {
            z1.* = z1_saved;
            z2.* = z2_saved;
            const clean = runBiquadSubblockSanitized(self.hpf, sub, z1, z2);
            sub_e = clean.sub_e;
            sub_p = clean.sub_p;
        }

        const energy_hit = (sub_e > self.min_energy_gate) and (sub_e > self.energy_ratio * avg_e.*);
        const peak_hit = (sub_p > self.min_peak_gate) and (sub_p > self.peak_ratio * avg_p.*) and (sub_e > self.min_energy_gate * 0.5);

        avg_e.* = followAsymmetric(avg_e.*, sub_e, 5e4, 5e5);
        avg_p.* = followAsymmetric(avg_p.*, sub_p, 80.0, 100.0);
        return energy_hit or peak_hit;
    }

    /// Lightweight biquad HPF transient detector used in `--fast` mode.
    fn detectAttackFast(self: *BlockSwitcher, ch: usize, la: *const [1024]f32) bool {
        if (!self.allow_short) return false;
        const st = &self.states[ch];

        const c = self.hpf;
        var z1 = st.z1;
        var z2 = st.z2;
        var avg_e = st.avg_energy;
        var avg_p = st.avg_peak;
        var attack = false;

        for (0..subblocks_per_hop) |sb| {
            const sub = la[sb * samples_per_subblock ..][0..samples_per_subblock];
            const z1_saved = z1;
            const z2_saved = z2;
            var sub_e: f32 = 0.0;
            var sub_p: f32 = 0.0;

            for (sub) |x| {
                const y = simd.mulAdd(f32, c.b0, x, z1);
                z1 = simd.mulAdd(f32, c.b1, x, z2) - c.a1 * y;
                z2 = c.b2 * x - c.a2 * y;
                sub_e = simd.mulAdd(f32, y, y, sub_e);
                sub_p = @max(sub_p, @abs(y));
            }

            if (self.finalizeSubblockFast(sub, sub_e, sub_p, &z1, &z2, z1_saved, z2_saved, &avg_e, &avg_p)) {
                attack = true;
            }
        }

        st.z1 = z1;
        st.z2 = z2;
        st.avg_energy = avg_e;
        st.avg_peak = avg_p;
        return attack;
    }

    /// Runs lightweight fast-mode transient detection on a paired CPE using 2-lane SIMD.
    fn detectAttackPairFast(
        self: *BlockSwitcher,
        ch_l: usize,
        la_l: *const [1024]f32,
        ch_r: usize,
        la_r: *const [1024]f32,
    ) bool {
        if (!self.allow_short) return false;
        const F2 = @Vector(2, f32);
        const st_l = &self.states[ch_l];
        const st_r = &self.states[ch_r];
        const c = self.hpf;
        const b0: F2 = @splat(c.b0);
        const b1: F2 = @splat(c.b1);
        const b2: F2 = @splat(c.b2);
        const a1: F2 = @splat(c.a1);
        const a2: F2 = @splat(c.a2);

        var z1: F2 = .{ st_l.z1, st_r.z1 };
        var z2: F2 = .{ st_l.z2, st_r.z2 };
        var avg_e_l = st_l.avg_energy;
        var avg_p_l = st_l.avg_peak;
        var avg_e_r = st_r.avg_energy;
        var avg_p_r = st_r.avg_peak;
        var attack = false;

        for (0..subblocks_per_hop) |sb| {
            const sub_l = la_l[sb * samples_per_subblock ..][0..samples_per_subblock];
            const sub_r = la_r[sb * samples_per_subblock ..][0..samples_per_subblock];
            const z1_saved = z1;
            const z2_saved = z2;
            var sub_e: F2 = @splat(0.0);
            var sub_p: F2 = @splat(0.0);

            for (0..samples_per_subblock) |i| {
                const x: F2 = .{ sub_l[i], sub_r[i] };
                const y = simd.mulAdd(F2, b0, x, z1);
                z1 = simd.mulAdd(F2, b1, x, z2) - a1 * y;
                z2 = b2 * x - a2 * y;
                sub_e = simd.mulAdd(F2, y, y, sub_e);
                sub_p = @max(sub_p, @abs(y));
            }

            var zl1 = z1[0];
            var zl2 = z2[0];
            var zr1 = z1[1];
            var zr2 = z2[1];
            const hit_l = self.finalizeSubblockFast(sub_l, sub_e[0], sub_p[0], &zl1, &zl2, z1_saved[0], z2_saved[0], &avg_e_l, &avg_p_l);
            const hit_r = self.finalizeSubblockFast(sub_r, sub_e[1], sub_p[1], &zr1, &zr2, z1_saved[1], z2_saved[1], &avg_e_r, &avg_p_r);
            z1 = .{ zl1, zr1 };
            z2 = .{ zl2, zr2 };
            if (hit_l or hit_r) attack = true;
        }

        st_l.z1 = z1[0];
        st_l.z2 = z2[0];
        st_l.avg_energy = avg_e_l;
        st_l.avg_peak = avg_p_l;
        st_r.z1 = z1[1];
        st_r.z2 = z2[1];
        st_r.avg_energy = avg_e_r;
        st_r.avg_peak = avg_p_r;
        return attack;
    }

    fn followAsymmetric(prev: f32, cur: f32, floor: f32, fallback: f32) f32 {
        const next = if (cur > prev)
            0.35 * prev + 0.65 * cur
        else
            0.78 * prev + 0.22 * cur;
        return if (std.math.isFinite(next)) @max(next, floor) else fallback;
    }

    /// Standard 1-frame-lookahead ISO/IEC 14496-3 window-sequence state machine.
    /// Given `planned_curr` (what Frame `t-1` scheduled for Frame `t`) and `attack_in_next`
    /// (whether Frame `t+1` needs `EIGHT_SHORT`), returns the legal sequence for Frame `t`
    /// and updates `planned_next` for Frame `t+1`.
    pub fn stepSequence(planned_curr: mdct.WindowSequence, attack_in_next: bool) struct {
        curr: mdct.WindowSequence,
        next: mdct.WindowSequence,
    } {
        if (attack_in_next) {
            const curr: mdct.WindowSequence = switch (planned_curr) {
                .only_long => .long_start,
                .long_stop => .eight_short,
                .eight_short => .eight_short,
                .long_start => .eight_short,
            };
            return .{ .curr = curr, .next = .eight_short };
        } else {
            const next: mdct.WindowSequence = switch (planned_curr) {
                .eight_short => .long_stop,
                .only_long, .long_stop => .only_long,
                .long_start => .eight_short,
            };
            return .{ .curr = planned_curr, .next = next };
        }
    }

    fn selectWindowShape(
        seq: mdct.WindowSequence,
        default_shape: mdct.WindowShape,
        fast: bool,
        leak_boost_db: f32,
        toneishness: f32,
        max_win_ratio: f32,
        min_win_ratio: f32,
    ) mdct.WindowShape {
        return switch (seq) {
            // Short blocks and entry transitions always use SINE for crisp time localization.
            .eight_short, .long_start => .sine,
            .only_long, .long_stop => blk: {
                if (fast or default_shape == .kbd) break :blk default_shape;
                // Dynamic KBD vs. SINE switching: choose KBD (-70 dB stopband) on steep
                // spectral cliffs, strong pure tones, or high intra-frame energy variance;
                // stay SINE on smooth stationary broadband material.
                const needs_kbd = (leak_boost_db >= 2.0) or
                    (toneishness > 0.90) or
                    (max_win_ratio > 2.875) or
                    (min_win_ratio < 0.125);
                break :blk if (needs_kbd) .kbd else .sine;
            },
        };
    }

    /// Runs exact 512-sample aligned transient detection for one layout element
    /// (SCE, LFE, or CPE). Safe to invoke concurrently for distinct elements.
    pub fn decideElement(
        self: *BlockSwitcher,
        elem: frame.ElementSlot,
        curr_hops: []const [1024]f32,
        next_hops: []const [1024]f32,
        prev_leak_boost_db: *const [8]f32,
        default_shape: mdct.WindowShape,
        fast: bool,
        out_sequences: []mdct.WindowSequence,
        out_shapes: []mdct.WindowShape,
    ) bool {
        var la_l: [1024]f32 = undefined;
        var la_r: [1024]f32 = undefined;

        switch (elem) {
            .sce => |s| {
                // Shift prior lookahead tone estimate so `curr_tone*` aligns with Frame `t`.
                self.curr_toneishness[s.ch] = self.last_toneishness[s.ch];
                self.curr_tone_freq_hz[s.ch] = self.last_tone_freq_hz[s.ch];

                buildAlignedLookahead(&curr_hops[s.ch], &next_hops[s.ch], &la_l);
                var atk = false;
                var max_wr: f32 = 1.0;
                var min_wr: f32 = 1.0;
                var tone: ToneInfo = .{};
                if (fast) {
                    atk = self.detectAttackFast(s.ch, &la_l);
                    self.last_tf_estimate[s.ch] = if (atk) 0.5 else 0.0;
                } else {
                    tone = detectTone(&la_l, null, self.sample_rate);
                    const res = self.detectChannelFull(s.ch, &la_l, tone);
                    atk = res.attack;
                    max_wr = res.max_win_ratio;
                    min_wr = res.min_win_ratio;
                    self.last_tf_estimate[s.ch] = res.tf_estimate;
                }
                self.last_toneishness[s.ch] = tone.toneishness;
                self.last_tone_freq_hz[s.ch] = tone.freq_hz;

                const stepped = stepSequence(self.states[s.ch].next_seq, atk);
                self.states[s.ch].next_seq = stepped.next;
                out_sequences[s.ch] = stepped.curr;
                out_shapes[s.ch] = selectWindowShape(
                    stepped.curr,
                    default_shape,
                    fast,
                    prev_leak_boost_db[s.ch],
                    @max(self.curr_toneishness[s.ch], tone.toneishness),
                    max_wr,
                    min_wr,
                );
                return stepped.curr == .eight_short;
            },
            .lfe => |l| {
                // LFE is purely sub-120 Hz: always stay on long windows.
                self.states[l.ch].next_seq = .only_long;
                out_sequences[l.ch] = .only_long;
                out_shapes[l.ch] = default_shape;
                self.last_tf_estimate[l.ch] = 0.0;
                self.last_toneishness[l.ch] = 0.0;
                self.last_tone_freq_hz[l.ch] = -1.0;
                self.curr_toneishness[l.ch] = 0.0;
                self.curr_tone_freq_hz[l.ch] = -1.0;
                return false;
            },
            .cpe => |p| {
                // Shift prior lookahead tone estimates so `curr_tone*` aligns with Frame `t`.
                self.curr_toneishness[p.left] = self.last_toneishness[p.left];
                self.curr_tone_freq_hz[p.left] = self.last_tone_freq_hz[p.left];
                self.curr_toneishness[p.right] = self.last_toneishness[p.right];
                self.curr_tone_freq_hz[p.right] = self.last_tone_freq_hz[p.right];

                buildAlignedLookahead(&curr_hops[p.left], &next_hops[p.left], &la_l);
                buildAlignedLookahead(&curr_hops[p.right], &next_hops[p.right], &la_r);
                var joint_atk = false;
                var max_wr: f32 = 1.0;
                var min_wr: f32 = 1.0;
                var tone_l: ToneInfo = .{};
                var tone_r: ToneInfo = .{};
                if (fast) {
                    joint_atk = self.detectAttackPairFast(p.left, &la_l, p.right, &la_r);
                    const tf: f32 = if (joint_atk) 0.5 else 0.0;
                    self.last_tf_estimate[p.left] = tf;
                    self.last_tf_estimate[p.right] = tf;
                } else {
                    // Run per-channel tone detection independently so anti-phase stereo tones
                    // do not cancel in `(L + R) * 0.5` and asymmetric tone+noise pairs stay isolated.
                    tone_l = detectTone(&la_l, null, self.sample_rate);
                    tone_r = detectTone(&la_r, null, self.sample_rate);
                    const res_l = self.detectChannelFull(p.left, &la_l, tone_l);
                    const res_r = self.detectChannelFull(p.right, &la_r, tone_r);
                    joint_atk = res_l.attack or res_r.attack;
                    max_wr = @max(res_l.max_win_ratio, res_r.max_win_ratio);
                    min_wr = @min(res_l.min_win_ratio, res_r.min_win_ratio);
                    self.last_tf_estimate[p.left] = res_l.tf_estimate;
                    self.last_tf_estimate[p.right] = res_r.tf_estimate;
                }
                self.last_toneishness[p.left] = tone_l.toneishness;
                self.last_toneishness[p.right] = tone_r.toneishness;
                self.last_tone_freq_hz[p.left] = tone_l.freq_hz;
                self.last_tone_freq_hz[p.right] = tone_r.freq_hz;

                const stepped = stepSequence(self.states[p.left].next_seq, joint_atk);
                self.states[p.left].next_seq = stepped.next;
                self.states[p.right].next_seq = stepped.next;
                out_sequences[p.left] = stepped.curr;
                out_sequences[p.right] = stepped.curr;

                // KBD-dominant CPE-synchronized window shape.
                const pair_leak = @max(prev_leak_boost_db[p.left], prev_leak_boost_db[p.right]);
                const pair_tone = @max(
                    @max(self.curr_toneishness[p.left], self.curr_toneishness[p.right]),
                    @max(tone_l.toneishness, tone_r.toneishness),
                );
                const shape = selectWindowShape(
                    stepped.curr,
                    default_shape,
                    fast,
                    pair_leak,
                    pair_tone,
                    max_wr,
                    min_wr,
                );
                out_shapes[p.left] = shape;
                out_shapes[p.right] = shape;
                return stepped.curr == .eight_short;
            },
        }
    }

    /// Runs exact 512-sample aligned transient detection on `[curr_hop[512..1024], next_hop[0..512]]`
    /// and updates `out_sequences[0..channels]` and `out_shapes[0..channels]`, synchronizing paired
    /// CPE channels so they maintain `common_window = 1` for joint stereo coding.
    pub fn decideFrame(
        self: *BlockSwitcher,
        layout: frame.LayoutMap,
        curr_hops: []const [1024]f32,
        next_hops: []const [1024]f32,
        prev_leak_boost_db: *const [8]f32,
        default_shape: mdct.WindowShape,
        fast: bool,
        out_sequences: []mdct.WindowSequence,
        out_shapes: []mdct.WindowShape,
    ) bool {
        var any_short = false;
        for (layout.slice()) |elem| {
            if (self.decideElement(elem, curr_hops, next_hops, prev_leak_boost_db, default_shape, fast, out_sequences, out_shapes)) {
                any_short = true;
            }
        }
        return any_short;
    }
};

pub const ShortGrouping = struct {
    /// 7-bit ISO `scale_factor_grouping` mask (bit `6 - (w - 1)` = 1 means window `w`
    /// shares the previous window's group).
    mask: u7,
    num_groups: u8,
    group_lengths: [frame.max_short_windows]u8,
};

/// Groups the 8 short windows using level-homogeneous energy splitting, strict pre-echo
/// onset edge isolation (quiet pre-attack windows never share scalefactors with loud
/// attacks), spectral tilt departure (`+7 dB / -3 dB`), and a low-bitrate group cap
/// (`<= 3` groups below 40 kbps/ch) to bound side-info overhead.
pub fn groupShortWindows(
    short_band_energies: *const [frame.max_short_windows][frame.max_sfb_short]f32,
    num_sfb: usize,
    effective_per_ch_bps: u32,
) ShortGrouping {
    if (num_sfb <= 5) {
        return buildGrouping(&.{ 3, 3, 2 });
    }

    const half: usize = num_sfb >> 1;
    const low_scale: f32 = 10.0 / @as(f32, @floatFromInt(half - 2));
    const high_scale: f32 = 10.0 / @as(f32, @floatFromInt(num_sfb - half));
    const log_offset: f32 = 100.0;
    const upper_slack: f32 = 7.0;
    const lower_slack: f32 = 3.0;

    var low: [frame.max_short_windows]f32 = @splat(0.0);
    var high: [frame.max_short_windows]f32 = @splat(0.0);
    var tot_e: [frame.max_short_windows]f32 = @splat(0.0);
    var hf_e: [frame.max_short_windows]f32 = @splat(0.0);
    var global_min_e: f32 = 1e30;
    var global_max_e: f32 = 0.0;

    for (0..frame.max_short_windows) |w| {
        var low_sum: f32 = 0.0;
        var sum_all: f32 = 0.0;
        for (0..2) |b| {
            const raw_e = short_band_energies[w][b];
            const e: f32 = if (std.math.isFinite(raw_e) and raw_e > 0.0) raw_e else 0.0;
            sum_all += e;
        }
        for (2..half) |b| {
            const raw_e = short_band_energies[w][b];
            const e: f32 = if (std.math.isFinite(raw_e) and raw_e > 0.0) raw_e else 0.0;
            low_sum += std.math.log10(e + log_offset);
            sum_all += e;
        }
        var high_sum: f32 = 0.0;
        var sum_hf: f32 = 0.0;
        for (half..num_sfb) |b| {
            const raw_e = short_band_energies[w][b];
            const e: f32 = if (std.math.isFinite(raw_e) and raw_e > 0.0) raw_e else 0.0;
            high_sum += std.math.log10(e + log_offset);
            sum_all += e;
            sum_hf += e;
        }
        low[w] = low_sum * low_scale;
        high[w] = high_sum * high_scale;
        tot_e[w] = sum_all;
        hf_e[w] = sum_hf;
        if (sum_all < global_min_e) global_min_e = sum_all;
        if (sum_all > global_max_e) global_max_e = sum_all;
    }

    // Only enforce max group length 4 when the frame has non-trivial temporal variation;
    // completely steady short frames stay a single 8-window group to save side bits.
    const has_variation = global_max_e > 2.0 * @max(global_min_e, 1e4);
    const max_group_len: usize = if (has_variation and effective_per_ch_bps >= 40_000) 4 else 8;

    var starts: [frame.max_short_windows]bool = @splat(false);
    var last: usize = 0;
    var members: usize = 1;
    var min_low = low[0];
    var max_low = low[0];
    var sum_low = low[0];
    var min_high = high[0];
    var max_high = high[0];
    var sum_high = high[0];

    while (true) {
        const scale: f32 = @floatFromInt(members);
        const tilt_splits =
            ((min_low + upper_slack) * scale <= sum_low) or
            (sum_low <= (max_low - lower_slack) * scale) or
            ((min_high + upper_slack) * scale <= sum_high) or
            (sum_high <= (max_high - lower_slack) * scale);

        // Strict pre-echo edge isolation and level homogeneity across adjacent windows.
        const level_splits = if (last > 0 and members > 1) blk: {
            const prev_t = @max(tot_e[last - 1], 1e4);
            const cur_t = @max(tot_e[last], 1e4);
            const prev_h = @max(hf_e[last - 1], 1e4);
            const cur_h = @max(hf_e[last], 1e4);
            // Split immediately on quiet->loud attack (+4 dB total or +4.8 dB HF),
            // sharp decay drop (-6 dB), or exceeding max group length.
            break :blk (cur_t > 2.5 * prev_t) or
                (cur_h > 3.0 * prev_h) or
                (prev_t > 4.0 * cur_t) or
                (members > max_group_len);
        } else false;

        if ((tilt_splits or level_splits) and members > 1) {
            min_low = low[last];
            max_low = low[last];
            sum_low = low[last];
            min_high = high[last];
            max_high = high[last];
            sum_high = high[last];
            members = 1;
            starts[last] = true;
            continue;
        }
        if (last >= frame.max_short_windows - 1) break;

        last += 1;
        const nl = low[last];
        const nh = high[last];
        min_low = @min(min_low, nl);
        max_low = @max(max_low, nl);
        sum_low += nl;
        min_high = @min(min_high, nh);
        max_high = @max(max_high, nh);
        sum_high += nh;
        members += 1;
    }

    var lengths: [frame.max_short_windows]u8 = @splat(0);
    var grp_e: [frame.max_short_windows]f32 = @splat(0.0);
    var num_groups: usize = 0;
    var run: u8 = 1;
    var run_e: f32 = tot_e[0];
    for (1..frame.max_short_windows) |w| {
        if (starts[w]) {
            lengths[num_groups] = run;
            grp_e[num_groups] = run_e / @as(f32, @floatFromInt(run));
            num_groups += 1;
            run = 0;
            run_e = 0.0;
        }
        run += 1;
        run_e += tot_e[w];
    }
    lengths[num_groups] = run;
    grp_e[num_groups] = run_e / @as(f32, @floatFromInt(run));
    num_groups += 1;

    // Low-bitrate group cap (`< 40 kbps/ch`, e.g. 64 kbps stereo): merge the two most
    // similar adjacent groups until at most 3 groups remain, keeping pre-echo isolation
    // while limiting short-block scalefactor and section overhead.
    const max_groups: usize = if (effective_per_ch_bps < 40_000) 3 else 8;
    while (num_groups > max_groups) {
        var best_idx: usize = 0;
        var best_cost: f32 = std.math.inf(f32);
        for (0..num_groups - 1) |g| {
            const ea = @max(grp_e[g], 1e4);
            const eb = @max(grp_e[g + 1], 1e4);
            // Penalize merging a quiet pre-attack group into a much louder attack group.
            const ratio = if (eb > ea) (eb / ea) * 1.5 else (ea / eb);
            if (ratio < best_cost) {
                best_cost = ratio;
                best_idx = g;
            }
        }
        const la_f: f32 = @floatFromInt(lengths[best_idx]);
        const lb_f: f32 = @floatFromInt(lengths[best_idx + 1]);
        const merged_len = lengths[best_idx] + lengths[best_idx + 1];
        grp_e[best_idx] = (grp_e[best_idx] * la_f + grp_e[best_idx + 1] * lb_f) / (la_f + lb_f);
        lengths[best_idx] = merged_len;
        for (best_idx + 1..num_groups - 1) |g| {
            lengths[g] = lengths[g + 1];
            grp_e[g] = grp_e[g + 1];
        }
        num_groups -= 1;
    }

    return buildGrouping(lengths[0..num_groups]);
}

fn buildGrouping(lengths: []const u8) ShortGrouping {
    var out: ShortGrouping = .{
        .mask = frame.encodeGroupLengths(lengths),
        .num_groups = @intCast(lengths.len),
        .group_lengths = @splat(0),
    };
    @memcpy(out.group_lengths[0..lengths.len], lengths);
    return out;
}

test "BlockSwitcher triggers aligned long_start -> eight_short -> long_stop on impulse" {
    var sw = BlockSwitcher.init(48000, 64_000);
    const layout = frame.layoutForChannels(2);
    const no_leak: [8]f32 = @splat(0.0);

    var quiet: [2][1024]f32 = @splat(@splat(0.0));
    var impulse_curr: [2][1024]f32 = @splat(@splat(0.0));
    // Sharp castanet click at sample 700 of curr_hop -> lands inside aligned lookahead
    // `[curr_hop[512..1024], next_hop[0..512]]` at offset 188!
    for (0..16) |i| {
        const sign: f32 = if (i % 2 == 0) 1.0 else -1.0;
        impulse_curr[0][700 + i] = sign * 18000.0;
        impulse_curr[1][700 + i] = sign * 18000.0;
    }

    var seqs: [2]mdct.WindowSequence = undefined;
    var shapes: [2]mdct.WindowShape = undefined;

    // Steady quiet frames stay only_long.
    try std.testing.expect(!sw.decideFrame(layout, &quiet, &quiet, &no_leak, .sine, false, &seqs, &shapes));
    try std.testing.expectEqual(mdct.WindowSequence.only_long, seqs[0]);
    try std.testing.expectEqual(mdct.WindowSequence.only_long, seqs[1]);

    // Impulse in curr_hop[700..716] -> long_start on current frame!
    try std.testing.expect(!sw.decideFrame(layout, &impulse_curr, &quiet, &no_leak, .sine, false, &seqs, &shapes));
    try std.testing.expectEqual(mdct.WindowSequence.long_start, seqs[0]);
    try std.testing.expectEqual(mdct.WindowSequence.long_start, seqs[1]);
    try std.testing.expect(sw.last_tf_estimate[0] > 0.5);

    // Next frame (impulse is now prev_hop[700..716], right inside EIGHT_SHORT w1..w2!) -> eight_short.
    try std.testing.expect(sw.decideFrame(layout, &quiet, &quiet, &no_leak, .sine, false, &seqs, &shapes));
    try std.testing.expectEqual(mdct.WindowSequence.eight_short, seqs[0]);
    try std.testing.expectEqual(mdct.WindowSequence.eight_short, seqs[1]);

    // Following quiet frame -> long_stop.
    try std.testing.expect(!sw.decideFrame(layout, &quiet, &quiet, &no_leak, .sine, false, &seqs, &shapes));
    try std.testing.expectEqual(mdct.WindowSequence.long_stop, seqs[0]);
    try std.testing.expectEqual(mdct.WindowSequence.long_stop, seqs[1]);

    // Back to only_long.
    try std.testing.expect(!sw.decideFrame(layout, &quiet, &quiet, &no_leak, .sine, false, &seqs, &shapes));
    try std.testing.expectEqual(mdct.WindowSequence.only_long, seqs[0]);
}

test "stepSequence preserves consecutive attacks without discarding long_start lookahead" {
    // Frame t: attack -> long_start, next = eight_short
    const s0 = BlockSwitcher.stepSequence(.only_long, true);
    try std.testing.expectEqual(mdct.WindowSequence.long_start, s0.curr);
    try std.testing.expectEqual(mdct.WindowSequence.eight_short, s0.next);

    // Frame t+1: another attack -> eight_short, next stays eight_short (not dropped!)
    const s1 = BlockSwitcher.stepSequence(s0.next, true);
    try std.testing.expectEqual(mdct.WindowSequence.eight_short, s1.curr);
    try std.testing.expectEqual(mdct.WindowSequence.eight_short, s1.next);

    // Frame t+2: quiet -> eight_short, next = long_stop
    const s2 = BlockSwitcher.stepSequence(s1.next, false);
    try std.testing.expectEqual(mdct.WindowSequence.eight_short, s2.curr);
    try std.testing.expectEqual(mdct.WindowSequence.long_stop, s2.next);

    // Frame t+3: new attack before long_stop emits -> upgrades long_stop to eight_short!
    const s3 = BlockSwitcher.stepSequence(s2.next, true);
    try std.testing.expectEqual(mdct.WindowSequence.eight_short, s3.curr);
    try std.testing.expectEqual(mdct.WindowSequence.eight_short, s3.next);
}

test "detectTone vetoes low-frequency pure tones and triggers dynamic KBD windowing" {
    var sw = BlockSwitcher.init(48000, 64_000);
    const layout = frame.layoutForChannels(2);
    const no_leak: [8]f32 = @splat(0.0);

    var sine_a: [2][1024]f32 = undefined;
    var sine_b: [2][1024]f32 = undefined;
    const freq: f64 = 100.0;
    for (0..1024) |i| {
        const v0: f32 = @floatCast(16000.0 * @sin(2.0 * std.math.pi * freq * @as(f64, @floatFromInt(i)) / 48000.0));
        const v1: f32 = @floatCast(16000.0 * @sin(2.0 * std.math.pi * freq * @as(f64, @floatFromInt(i + 1024)) / 48000.0));
        sine_a[0][i] = v0;
        sine_a[1][i] = v0;
        sine_b[0][i] = v1;
        sine_b[1][i] = v1;
    }

    const tone = BlockSwitcher.detectTone(&sine_a[0], &sine_a[1], 48000);
    try std.testing.expect(tone.toneishness > 0.98);
    try std.testing.expect(tone.freq_hz > 80.0 and tone.freq_hz < 120.0);

    var seqs: [2]mdct.WindowSequence = undefined;
    var shapes: [2]mdct.WindowShape = undefined;
    try std.testing.expect(!sw.decideFrame(layout, &sine_a, &sine_b, &no_leak, .sine, false, &seqs, &shapes));
    try std.testing.expectEqual(mdct.WindowSequence.only_long, seqs[0]);
    try std.testing.expectEqual(mdct.WindowShape.kbd, shapes[0]);
    try std.testing.expectEqual(mdct.WindowShape.kbd, shapes[1]);
}

test "groupShortWindows merges steady windows, isolates onset, and caps groups at low rate" {
    var steady: [frame.max_short_windows][frame.max_sfb_short]f32 = @splat(@splat(1e8));
    const g_steady = groupShortWindows(&steady, 13, 64_000);
    try std.testing.expectEqual(@as(u8, 1), g_steady.num_groups);
    try std.testing.expectEqual(@as(u7, 0x7F), g_steady.mask);

    // Quiet for windows 0..2, sudden +40 dB transient on windows 3..7.
    var transient: [frame.max_short_windows][frame.max_sfb_short]f32 = @splat(@splat(1e5));
    for (3..8) |w| {
        for (0..13) |b| {
            transient[w][b] = 1e9;
        }
    }
    const g_trans = groupShortWindows(&transient, 13, 64_000);
    try std.testing.expect(g_trans.num_groups >= 2);
    // Window 2 (quiet) must not be grouped with window 3 (attack): group 0 ends at or before window 2.
    try std.testing.expect(g_trans.group_lengths[0] <= 3);

    var decoded: [8]u8 = undefined;
    const count = frame.decodeGroupLengths(g_trans.mask, &decoded);
    try std.testing.expectEqual(@as(usize, g_trans.num_groups), count);
    var sum: u8 = 0;
    for (0..count) |i| {
        try std.testing.expectEqual(g_trans.group_lengths[i], decoded[i]);
        sum += decoded[i];
    }
    try std.testing.expectEqual(@as(u8, 8), sum);

    // Multi-step fluctuating envelope at 32 kbps/ch must cap groups at <= 3.
    var wild: [frame.max_short_windows][frame.max_sfb_short]f32 = undefined;
    const levels = [8]f32{ 1e5, 1e8, 1e6, 1e9, 1e5, 1e8, 1e6, 1e9 };
    for (0..8) |w| {
        for (0..frame.max_sfb_short) |b| {
            wild[w][b] = levels[w];
        }
    }
    const g_low = groupShortWindows(&wild, 13, 32_000);
    try std.testing.expect(g_low.num_groups <= 3);
}

test "BlockSwitcher delays curr_toneishness by 1 frame and detects CPE channels independently" {
    const fs: f32 = 48_000.0;
    const freq: f32 = 1000.0;
    const layout = frame.layoutForChannelLayout(.stereo);

    var tone_hop_a: [1024]f32 = undefined;
    var tone_hop_b: [1024]f32 = undefined;
    var inv_hop_a: [1024]f32 = undefined;
    var inv_hop_b: [1024]f32 = undefined;
    var noise_hop_a: [1024]f32 = undefined;
    var noise_hop_b: [1024]f32 = undefined;
    const silence: [1024]f32 = @splat(0.0);

    var prng = std.Random.DefaultPrng.init(0x5EED1234);
    const rng = prng.random();
    for (0..1024) |i| {
        const s0 = 12000.0 * @sin(2.0 * std.math.pi * freq * @as(f32, @floatFromInt(i)) / fs);
        const s1 = 12000.0 * @sin(2.0 * std.math.pi * freq * @as(f32, @floatFromInt(i + 1024)) / fs);
        tone_hop_a[i] = s0;
        tone_hop_b[i] = s1;
        inv_hop_a[i] = -s0;
        inv_hop_b[i] = -s1;
        noise_hop_a[i] = (rng.float(f32) * 2.0 - 1.0) * 12000.0;
        noise_hop_b[i] = (rng.float(f32) * 2.0 - 1.0) * 12000.0;
    }

    // 1. Anti-phase stereo pure tone (`R = -L`): both channels must detect the tone (no L+R cancellation)
    //    and `curr_toneishness` must trail `last_toneishness` by 1 frame.
    {
        var bs = BlockSwitcher.init(48_000, 64_000);
        const prev_leak: [8]f32 = @splat(0.0);
        var seqs: [2]mdct.WindowSequence = undefined;
        var shapes: [2]mdct.WindowShape = undefined;

        const curr0 = [2][1024]f32{ tone_hop_a, inv_hop_a };
        const next0 = [2][1024]f32{ tone_hop_b, inv_hop_b };
        _ = bs.decideFrame(layout, &curr0, &next0, &prev_leak, .sine, false, &seqs, &shapes);
        // Frame 0: lookahead (`last_*`) sees the tone, current (`curr_*`) is still 0 (prior silence).
        try std.testing.expect(bs.last_toneishness[0] > 0.98);
        try std.testing.expect(bs.last_toneishness[1] > 0.98);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), bs.curr_toneishness[0], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), bs.curr_toneishness[1], 1e-6);

        // Frame 1 (lookahead is now silence): `curr_*` now carries Frame 0's lookahead tone!
        const curr1 = [2][1024]f32{ silence, silence };
        const next1 = [2][1024]f32{ silence, silence };
        _ = bs.decideFrame(layout, &curr1, &next1, &prev_leak, .sine, false, &seqs, &shapes);
        try std.testing.expect(bs.curr_toneishness[0] > 0.98);
        try std.testing.expect(bs.curr_toneishness[1] > 0.98);
        try std.testing.expectApproxEqAbs(freq, bs.curr_tone_freq_hz[0], 35.0);
        try std.testing.expectApproxEqAbs(freq, bs.curr_tone_freq_hz[1], 35.0);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), bs.last_toneishness[0], 1e-6);
    }

    // 2. Asymmetric tone (Left) + broadband noise (Right): tone stays isolated to Left channel.
    {
        var bs = BlockSwitcher.init(48_000, 64_000);
        const prev_leak: [8]f32 = @splat(0.0);
        var seqs: [2]mdct.WindowSequence = undefined;
        var shapes: [2]mdct.WindowShape = undefined;

        const curr = [2][1024]f32{ tone_hop_a, noise_hop_a };
        const next = [2][1024]f32{ tone_hop_b, noise_hop_b };
        _ = bs.decideFrame(layout, &curr, &next, &prev_leak, .sine, false, &seqs, &shapes);
        try std.testing.expect(bs.last_toneishness[0] > 0.98);
        try std.testing.expect(bs.last_toneishness[1] < 0.50);
    }
}
