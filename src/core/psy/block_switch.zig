//! AAC-LC transient detection, ISO/IEC 14496-3 window sequence state machine,
//! and short-window scalefactor grouping.
//!
//! All state is fixed-size per channel with zero heap allocations.

const std = @import("std");
const mdct = @import("../mdct/mdct.zig");
const frame = @import("../bitstream/frame.zig");

pub const subblocks_per_hop: usize = 16;
pub const samples_per_subblock: usize = 64; // 16 * 64 = 1024 (~1.33 ms at 48 kHz)

/// High-pass 2nd-order Butterworth coefficients (~1.5 kHz normalized to `sample_rate`)
/// for isolating crisp attack transients from steady low-frequency bass energy.
const BiquadHpf = struct {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,

    fn init(sample_rate: u32) BiquadHpf {
        const fs: f64 = @floatFromInt(@max(sample_rate, 8000));
        // Cutoff around 1.8 kHz (clamped safely below Nyquist for low sample rates like 8 kHz).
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

/// Per-channel transient detector and ISO window-sequence state machine.
pub const ChannelSwitchState = struct {
    /// Biquad HPF delay registers.
    z1: f32 = 0.0,
    z2: f32 = 0.0,

    /// Smoothed sub-block high-pass energy and peak followers (16-bit PCM scale).
    avg_energy: f32 = 5e5,
    avg_peak: f32 = 100.0,

    /// Current window sequence (1-hop lookahead).
    curr_seq: mdct.WindowSequence = .only_long,

    pub fn reset(self: *ChannelSwitchState) void {
        self.* = .{};
    }
};

pub const BlockSwitcher = struct {
    hpf: BiquadHpf,
    /// Attack energy jump threshold (`sub_energy > energy_ratio * avg_energy`).
    energy_ratio: f32,
    /// Attack peak jump threshold (`sub_peak > peak_ratio * avg_peak`).
    peak_ratio: f32,
    /// Minimum absolute sub-block energy / peak to avoid triggering on silence/noise floor.
    min_energy_gate: f32,
    min_peak_gate: f32,
    /// Disables short blocks only at ultra-low bitrates where short-window overhead hurts quality.
    allow_short: bool,

    states: [8]ChannelSwitchState = @splat(.{}),

    pub fn init(sample_rate: u32, effective_per_ch_bps: u32) BlockSwitcher {
        // Tune transient sensitivity by per-channel bitrate:
        // At higher bitrates (>= 64 kbps/ch), trigger readily on crisp percussion/plucks;
        // at lower bitrates (<= 32 kbps/ch), require stronger attacks to avoid excessive
        // short-block header/scalefactor overhead.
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
            .hpf = BiquadHpf.init(sample_rate),
            .energy_ratio = energy_ratio,
            .peak_ratio = peak_ratio,
            // 16-bit PCM scale (`[-32768, 32768]`): ignore quiet background < ~-42 dBFS.
            .min_energy_gate = 64.0 * 320.0 * 320.0,
            .min_peak_gate = 450.0,
            .allow_short = effective_per_ch_bps >= 16_000,
        };
    }

    pub fn reset(self: *BlockSwitcher) void {
        for (&self.states) |*s| s.reset();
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

    /// Analyzes the lookahead hop (`next_hop`, scaled to 16-bit PCM domain) for channel `ch`
    /// and returns true if a transient attack was detected in `next_hop`.
    pub fn detectAttack(self: *BlockSwitcher, ch: usize, next_hop: *const [1024]f32) bool {
        if (!self.allow_short) return false;
        const st = &self.states[ch];

        const c = self.hpf;
        var z1 = st.z1;
        var z2 = st.z2;
        var avg_e = st.avg_energy;
        var avg_p = st.avg_peak;
        var attack = false;

        for (0..subblocks_per_hop) |sb| {
            const sub = next_hop[sb * samples_per_subblock ..][0..samples_per_subblock];
            const z1_saved = z1;
            const z2_saved = z2;
            var sub_e: f32 = 0.0;
            var sub_p: f32 = 0.0;

            for (sub) |x| {
                const y = @mulAdd(f32, c.b0, x, z1);
                z1 = @mulAdd(f32, c.b1, x, z2) - c.a1 * y;
                z2 = c.b2 * x - c.a2 * y;
                sub_e = @mulAdd(f32, y, y, sub_e);
                sub_p = @max(sub_p, @abs(y));
            }

            if (!std.math.isFinite(sub_e) or !std.math.isFinite(sub_p) or !std.math.isFinite(z1) or !std.math.isFinite(z2)) {
                z1 = z1_saved;
                z2 = z2_saved;
                const clean = runBiquadSubblockSanitized(c, sub, &z1, &z2);
                sub_e = clean.sub_e;
                sub_p = clean.sub_p;
            }

            const energy_hit = (sub_e > self.min_energy_gate) and (sub_e > self.energy_ratio * avg_e);
            const peak_hit = (sub_p > self.min_peak_gate) and (sub_p > self.peak_ratio * avg_p) and (sub_e > self.min_energy_gate * 0.5);
            if (energy_hit or peak_hit) {
                attack = true;
            }

            // Asymmetric follower: fast attack rise, responsive decay (~4 ms half-life at 48 kHz)
            // so crisp drum/percussion hits inside dense mixes still trigger short blocks.
            avg_e = followAsymmetric(avg_e, sub_e, 5e4, 5e5);
            avg_p = followAsymmetric(avg_p, sub_p, 80.0, 100.0);
        }

        st.z1 = z1;
        st.z2 = z2;
        st.avg_energy = avg_e;
        st.avg_peak = avg_p;
        return attack;
    }

    /// Runs transient detection on a paired CPE (`ch_l`, `ch_r`) simultaneously using 2-lane SIMD
    /// to halve biquad IIR dependency latency.
    fn detectAttackPair(
        self: *BlockSwitcher,
        ch_l: usize,
        hop_l: *const [1024]f32,
        ch_r: usize,
        hop_r: *const [1024]f32,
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
            const sub_l = hop_l[sb * samples_per_subblock ..][0..samples_per_subblock];
            const sub_r = hop_r[sb * samples_per_subblock ..][0..samples_per_subblock];
            const z1_saved = z1;
            const z2_saved = z2;
            var sub_e: F2 = @splat(0.0);
            var sub_p: F2 = @splat(0.0);

            for (0..samples_per_subblock) |i| {
                const x: F2 = .{ sub_l[i], sub_r[i] };
                const y = @mulAdd(F2, b0, x, z1);
                z1 = @mulAdd(F2, b1, x, z2) - a1 * y;
                z2 = b2 * x - a2 * y;
                sub_e = @mulAdd(F2, y, y, sub_e);
                sub_p = @max(sub_p, @abs(y));
            }

            var se_l = sub_e[0];
            var sp_l = sub_p[0];
            var se_r = sub_e[1];
            var sp_r = sub_p[1];
            if (!std.math.isFinite(se_l) or !std.math.isFinite(sp_l) or !std.math.isFinite(z1[0]) or !std.math.isFinite(z2[0])) {
                var zl1 = z1_saved[0];
                var zl2 = z2_saved[0];
                const clean = runBiquadSubblockSanitized(c, sub_l, &zl1, &zl2);
                z1[0] = zl1;
                z2[0] = zl2;
                se_l = clean.sub_e;
                sp_l = clean.sub_p;
            }
            if (!std.math.isFinite(se_r) or !std.math.isFinite(sp_r) or !std.math.isFinite(z1[1]) or !std.math.isFinite(z2[1])) {
                var zr1 = z1_saved[1];
                var zr2 = z2_saved[1];
                const clean = runBiquadSubblockSanitized(c, sub_r, &zr1, &zr2);
                z1[1] = zr1;
                z2[1] = zr2;
                se_r = clean.sub_e;
                sp_r = clean.sub_p;
            }

            const hit_l = ((se_l > self.min_energy_gate) and (se_l > self.energy_ratio * avg_e_l)) or
                ((sp_l > self.min_peak_gate) and (sp_l > self.peak_ratio * avg_p_l) and (se_l > self.min_energy_gate * 0.5));
            const hit_r = ((se_r > self.min_energy_gate) and (se_r > self.energy_ratio * avg_e_r)) or
                ((sp_r > self.min_peak_gate) and (sp_r > self.peak_ratio * avg_p_r) and (se_r > self.min_energy_gate * 0.5));
            if (hit_l or hit_r) attack = true;

            avg_e_l = followAsymmetric(avg_e_l, se_l, 5e4, 5e5);
            avg_p_l = followAsymmetric(avg_p_l, sp_l, 80.0, 100.0);
            avg_e_r = followAsymmetric(avg_e_r, se_r, 5e4, 5e5);
            avg_p_r = followAsymmetric(avg_p_r, sp_r, 80.0, 100.0);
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

    /// Advances the ISO/IEC 14496-3 window sequence state machine for a single channel
    /// (or synchronized channel pair) given whether an attack was detected in `next_hop`.
    pub fn advanceSequence(prev: mdct.WindowSequence, attack_in_next: bool) mdct.WindowSequence {
        return switch (prev) {
            .only_long, .long_stop => if (attack_in_next) .long_start else .only_long,
            .long_start => .eight_short,
            .eight_short => if (attack_in_next) .eight_short else .long_stop,
        };
    }

    /// Runs transient detection on `next_hops[0..channels]` and updates `out_sequences[0..channels]`
    /// and `out_shapes[0..channels]`, synchronizing paired CPE channels so they maintain
    /// `common_window = 1` for efficient M/S stereo coding on both long and short blocks.
    pub fn decideFrame(
        self: *BlockSwitcher,
        layout: frame.LayoutMap,
        next_hops: []const [1024]f32,
        default_shape: mdct.WindowShape,
        out_sequences: []mdct.WindowSequence,
        out_shapes: []mdct.WindowShape,
    ) bool {
        var any_short = false;

        for (layout.slice()) |elem| {
            switch (elem) {
                .sce => |s| {
                    const atk = self.detectAttack(s.ch, &next_hops[s.ch]);
                    const next_seq = advanceSequence(self.states[s.ch].curr_seq, atk);
                    self.states[s.ch].curr_seq = next_seq;
                    out_sequences[s.ch] = next_seq;
                    out_shapes[s.ch] = windowShapeForSequence(next_seq, default_shape);
                    if (next_seq == .eight_short) any_short = true;
                },
                .lfe => |l| {
                    // LFE is purely sub-120 Hz: always stay on long windows.
                    self.states[l.ch].curr_seq = .only_long;
                    out_sequences[l.ch] = .only_long;
                    out_shapes[l.ch] = default_shape;
                },
                .cpe => |p| {
                    const joint_atk = self.detectAttackPair(p.left, &next_hops[p.left], p.right, &next_hops[p.right]);
                    const next_seq = advanceSequence(self.states[p.left].curr_seq, joint_atk);
                    self.states[p.left].curr_seq = next_seq;
                    self.states[p.right].curr_seq = next_seq;
                    out_sequences[p.left] = next_seq;
                    out_sequences[p.right] = next_seq;
                    const shape = windowShapeForSequence(next_seq, default_shape);
                    out_shapes[p.left] = shape;
                    out_shapes[p.right] = shape;
                    if (next_seq == .eight_short) any_short = true;
                },
            }
        }
        return any_short;
    }

    fn windowShapeForSequence(seq: mdct.WindowSequence, default_shape: mdct.WindowShape) mdct.WindowShape {
        return switch (seq) {
            // Use sine window on short blocks and entry transitions for tight time localization.
            .eight_short, .long_start => .sine,
            .only_long, .long_stop => default_shape,
        };
    }
};

pub const ShortGrouping = struct {
    /// 7-bit ISO `scale_factor_grouping` mask (bit `6 - (w - 1)` = 1 means window `w`
    /// shares the previous window's group).
    mask: u7,
    num_groups: u8,
    group_lengths: [frame.max_short_windows]u8,
};

/// Groups the 8 short windows based on low-half and high-half log-energy similarity,
/// splitting whenever a window departs from the running group envelope by `> +7 dB`
/// above the minimum or `< -3 dB` below the maximum.
pub fn groupShortWindows(
    short_band_energies: *const [frame.max_short_windows][frame.max_sfb_short]f32,
    num_sfb: usize,
) ShortGrouping {
    if (num_sfb <= 5) {
        // Fallback 3-group layout covering all 8 windows: [3, 3, 2].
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

    for (0..frame.max_short_windows) |w| {
        var low_sum: f32 = 0.0;
        for (2..half) |b| {
            const raw_e = short_band_energies[w][b];
            const e: f32 = if (std.math.isFinite(raw_e) and raw_e > 0.0) raw_e else 0.0;
            low_sum += std.math.log10(e + log_offset);
        }
        var high_sum: f32 = 0.0;
        for (half..num_sfb) |b| {
            const raw_e = short_band_energies[w][b];
            const e: f32 = if (std.math.isFinite(raw_e) and raw_e > 0.0) raw_e else 0.0;
            high_sum += std.math.log10(e + log_offset);
        }
        low[w] = low_sum * low_scale;
        high[w] = high_sum * high_scale;
    }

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
        const splits =
            ((min_low + upper_slack) * scale <= sum_low) or
            (sum_low <= (max_low - lower_slack) * scale) or
            ((min_high + upper_slack) * scale <= sum_high) or
            (sum_high <= (max_high - lower_slack) * scale);

        if (splits and members > 1) {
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
    var num_groups: usize = 0;
    var run: u8 = 1;
    for (1..frame.max_short_windows) |w| {
        if (starts[w]) {
            lengths[num_groups] = run;
            num_groups += 1;
            run = 0;
        }
        run += 1;
    }
    lengths[num_groups] = run;
    num_groups += 1;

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

test "BlockSwitcher triggers legal long_start -> eight_short -> long_stop on impulse" {
    var sw = BlockSwitcher.init(48000, 64_000);
    const layout = frame.layoutForChannels(2);

    var quiet: [2][1024]f32 = @splat(@splat(0.0));
    var impulse: [2][1024]f32 = @splat(@splat(0.0));
    // Sharp castanet-like click at sample 300 (high-frequency content).
    for (0..16) |i| {
        const sign: f32 = if (i % 2 == 0) 1.0 else -1.0;
        impulse[0][300 + i] = sign * 18000.0;
        impulse[1][300 + i] = sign * 18000.0;
    }

    var seqs: [2]mdct.WindowSequence = undefined;
    var shapes: [2]mdct.WindowShape = undefined;

    // Steady quiet frames stay only_long.
    try std.testing.expect(!sw.decideFrame(layout, &quiet, .sine, &seqs, &shapes));
    try std.testing.expectEqual(mdct.WindowSequence.only_long, seqs[0]);
    try std.testing.expectEqual(mdct.WindowSequence.only_long, seqs[1]);

    // Impulse in next_hop -> long_start on current frame.
    try std.testing.expect(!sw.decideFrame(layout, &impulse, .sine, &seqs, &shapes));
    try std.testing.expectEqual(mdct.WindowSequence.long_start, seqs[0]);
    try std.testing.expectEqual(mdct.WindowSequence.long_start, seqs[1]);

    // Next frame (impulse is now curr_hop, quiet is next_hop) -> eight_short.
    try std.testing.expect(sw.decideFrame(layout, &quiet, .sine, &seqs, &shapes));
    try std.testing.expectEqual(mdct.WindowSequence.eight_short, seqs[0]);
    try std.testing.expectEqual(mdct.WindowSequence.eight_short, seqs[1]);

    // Following quiet frame -> long_stop.
    try std.testing.expect(!sw.decideFrame(layout, &quiet, .sine, &seqs, &shapes));
    try std.testing.expectEqual(mdct.WindowSequence.long_stop, seqs[0]);
    try std.testing.expectEqual(mdct.WindowSequence.long_stop, seqs[1]);

    // Back to only_long.
    try std.testing.expect(!sw.decideFrame(layout, &quiet, .sine, &seqs, &shapes));
    try std.testing.expectEqual(mdct.WindowSequence.only_long, seqs[0]);
}

test "groupShortWindows merges steady windows and splits at sharp transient onset" {
    var steady: [frame.max_short_windows][frame.max_sfb_short]f32 = @splat(@splat(1e8));
    const g_steady = groupShortWindows(&steady, 13);
    try std.testing.expectEqual(@as(u8, 1), g_steady.num_groups);
    try std.testing.expectEqual(@as(u7, 0x7F), g_steady.mask);

    // Quiet for windows 0..2, sudden +30 dB transient on windows 3..7.
    var transient: [frame.max_short_windows][frame.max_sfb_short]f32 = @splat(@splat(1e5));
    for (3..8) |w| {
        for (0..13) |b| {
            transient[w][b] = 1e9;
        }
    }
    const g_trans = groupShortWindows(&transient, 13);
    try std.testing.expect(g_trans.num_groups >= 2);
    var decoded: [8]u8 = undefined;
    const count = frame.decodeGroupLengths(g_trans.mask, &decoded);
    try std.testing.expectEqual(@as(usize, g_trans.num_groups), count);
    var sum: u8 = 0;
    for (0..count) |i| {
        try std.testing.expectEqual(g_trans.group_lengths[i], decoded[i]);
        sum += decoded[i];
    }
    try std.testing.expectEqual(@as(u8, 8), sum);
}
