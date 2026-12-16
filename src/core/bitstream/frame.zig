//! ISO/IEC 14496-3 AAC-LC `raw_data_block` bitstream writer and exact bit counter.
//! Uses fixed-capacity structures so frame assembly performs zero heap allocations.

const std = @import("std");
const config = @import("../config.zig");
const mdct = @import("../mdct/mdct.zig");
const huffman = @import("../tables/huffman.zig");
const sfb_tables = @import("../tables/sfb.zig");
const bit_writer = @import("writer.zig");

pub const max_sfb_long: usize = 51;
pub const max_sfb_short: usize = 15;
pub const max_short_windows: usize = 8;
pub const max_tns_filters: usize = 3;
pub const max_grouped_sfb: usize = max_short_windows * max_sfb_short; // 120
pub const noise_hcb: u4 = 13;
pub const noise_offset: i32 = 90;
pub const noise_pcm_offset: i32 = 256;
pub const noise_energy_min: i32 = -100;
pub const noise_energy_max: i32 = 155;

pub const ElementId = enum(u3) {
    sce = 0,
    cpe = 1,
    cce = 2,
    lfe = 3,
    dse = 4,
    pce = 5,
    fil = 6,
    end = 7,
};

pub const TnsFilter = struct {
    length: u6 = 0,
    order: u5 = 0,
    direction: bool = false,
    coefs: [20]i8 = @splat(0),

    pub fn coefficientWidth(self: *const TnsFilter, coef_res: u4) u4 {
        std.debug.assert(coef_res == 3 or coef_res == 4);
        var width: u4 = coef_res - 1;
        const half_limit: i8 = @as(i8, 1) << @intCast(coef_res - 2);
        for (self.coefs[0..self.order]) |c| {
            if (c < -half_limit or c >= half_limit) {
                width = coef_res;
                break;
            }
        }
        return width;
    }
};

pub const TnsData = struct {
    present: bool = false,
    /// Number of filters per window (window 0 for long blocks: 0..3; windows 0..7 for short: 0..1).
    num_filters: [max_short_windows]u2 = @splat(0),
    /// Coefficient resolution per window (3 or 4).
    coef_res: [max_short_windows]u4 = @splat(4),
    filters: [max_short_windows][max_tns_filters]TnsFilter = @splat(@splat(.{})),

    pub fn reset(self: *TnsData) void {
        self.present = false;
        self.num_filters = @splat(0);
    }
};

pub const MidSideInfo = struct {
    /// 0 = none, 1 = per-(group, sfb) mask, 2 = all bands M/S.
    mask_present: u2 = 0,
    used: [max_grouped_sfb]u1 = @splat(0),

    pub fn fromFlags(flags: []const u1) MidSideInfo {
        var info: MidSideInfo = .{};
        if (flags.len == 0) return info;

        var any = false;
        var all = true;
        for (flags) |f| {
            if (f != 0) {
                any = true;
            } else {
                all = false;
            }
        }
        if (!any) {
            info.mask_present = 0;
        } else if (all) {
            info.mask_present = 2;
        } else {
            info.mask_present = 1;
            @memcpy(info.used[0..flags.len], flags);
        }
        return info;
    }

    pub fn bitCost(self: *const MidSideInfo, total_bands: usize) u32 {
        return 2 + if (self.mask_present == 1) @as(u32, @intCast(total_bands)) else 0;
    }
};

pub const WindowGroups = struct {
    lengths: [max_short_windows]u8 = @splat(1),
    count: usize = 1,

    pub fn slice(self: *const WindowGroups) []const u8 {
        return self.lengths[0..self.count];
    }

    pub fn winBase(self: *const WindowGroups, group: usize) usize {
        var wb: usize = 0;
        for (self.lengths[0..group]) |len| wb += len;
        return wb;
    }
};

pub const ChannelStream = struct {
    window_sequence: mdct.WindowSequence = .only_long,
    window_shape: mdct.WindowShape = .sine,
    max_sfb: u8 = 0,
    scale_factor_grouping: u7 = 0,
    global_gain: u8 = 104,

    /// Indexed by `sfb` for long windows or `group * max_sfb + sfb` for short windows.
    codebooks: [max_grouped_sfb]u4 = @splat(0),
    scalefactors: [max_grouped_sfb]u8 = @splat(104),
    intensity_positions: [max_grouped_sfb]i16 = @splat(0),
    noise_energies: [max_grouped_sfb]i16 = @splat(0),

    /// Quantized MDCT lines (`1024` for long; `window * 128 + k` for 8 short windows).
    quantized: [1024]i16 = @splat(0),

    tns: TnsData = .{},

    pub fn isShort(self: *const ChannelStream) bool {
        return self.window_sequence == .eight_short;
    }

    pub fn windowGroups(self: *const ChannelStream) WindowGroups {
        var wg: WindowGroups = .{};
        if (self.isShort()) {
            wg.count = decodeGroupLengths(self.scale_factor_grouping, &wg.lengths);
        }
        return wg;
    }

    pub fn resetSilent(self: *ChannelStream, seq: mdct.WindowSequence, shape: mdct.WindowShape) void {
        self.window_sequence = seq;
        self.window_shape = shape;
        self.max_sfb = 0;
        self.scale_factor_grouping = 0;
        self.global_gain = 104;
        @memset(&self.codebooks, 0);
        @memset(&self.scalefactors, 104);
        @memset(&self.intensity_positions, 0);
        @memset(&self.noise_energies, 0);
        @memset(&self.quantized, 0);
        self.tns.reset();
    }
};

/// Decodes the 7-bit `scale_factor_grouping` mask into window group lengths summing to 8.
/// Returns the number of window groups (`1..8`).
pub fn decodeGroupLengths(grouping: u7, out_lengths: *[max_short_windows]u8) usize {
    var num_groups: usize = 1;
    out_lengths[0] = 1;
    for (0..7) |i| {
        const shift: u3 = @intCast(6 - i);
        if (((grouping >> shift) & 1) != 0) {
            out_lengths[num_groups - 1] += 1;
        } else {
            out_lengths[num_groups] = 1;
            num_groups += 1;
        }
    }
    return num_groups;
}

/// Encodes window group lengths (summing to 8) into a 7-bit `scale_factor_grouping` mask.
pub fn encodeGroupLengths(lengths: []const u8) u7 {
    var grouping: u7 = 0;
    var bit_index: usize = 0;
    var sum: usize = 0;
    for (lengths) |len| {
        std.debug.assert(len >= 1);
        sum += len;
        for (1..len) |_| {
            const shift: u3 = @intCast(6 - bit_index);
            grouping |= @as(u7, 1) << shift;
            bit_index += 1;
        }
        if (sum < 8) {
            // 0 bit starts a new group.
            bit_index += 1;
        }
    }
    std.debug.assert(sum == 8);
    return grouping;
}

pub fn countIcsInfoBits(is_short: bool) u32 {
    // 1 reserved + 2 window_sequence + 1 window_shape +
    // short: 4 max_sfb + 7 scale_factor_grouping (= 15)
    // long:  6 max_sfb + 1 predictor_data_present (= 11)
    return if (is_short) 15 else 11;
}

fn writeIcsInfo(bw: *bit_writer.BitWriter, ch: *const ChannelStream) bit_writer.Error!void {
    try bw.writeBits(0, 1); // ics_reserved_bit
    try bw.writeBits(@backingInt(ch.window_sequence), 2);
    try bw.writeBits(@backingInt(ch.window_shape), 1);
    if (ch.isShort()) {
        try bw.writeBits(ch.max_sfb, 4);
        try bw.writeBits(ch.scale_factor_grouping, 7);
    } else {
        try bw.writeBits(ch.max_sfb, 6);
        try bw.writeBits(0, 1); // predictor_data_present (AAC-LC = 0)
    }
}

const TnsSyntax = struct {
    num_windows: usize,
    n_filt_bits: u6,
    len_bits: u6,
    order_bits: u6,
    max_n_filt: u2,
    max_len: u6,
    max_order: u5,

    fn forWindow(is_short: bool) TnsSyntax {
        return if (is_short) .{
            .num_windows = max_short_windows,
            .n_filt_bits = 1,
            .len_bits = 4,
            .order_bits = 3,
            .max_n_filt = 1,
            .max_len = 15,
            .max_order = 7,
        } else .{
            .num_windows = 1,
            .n_filt_bits = 2,
            .len_bits = 6,
            .order_bits = 5,
            .max_n_filt = 3,
            .max_len = 63,
            .max_order = 20,
        };
    }
};

pub fn countTnsBits(tns: *const TnsData, is_short: bool) u32 {
    if (!tns.present) return 1;
    const syn = TnsSyntax.forWindow(is_short);
    var bits: u32 = 1;
    for (0..syn.num_windows) |w| {
        const n_filt = tns.num_filters[w];
        bits += syn.n_filt_bits;
        if (n_filt == 0) continue;
        bits += 1; // coef_res (1 bit)
        for (0..n_filt) |f| {
            const flt = &tns.filters[w][f];
            bits += @as(u32, syn.len_bits) + @as(u32, syn.order_bits);
            if (flt.order == 0) continue;
            const width = flt.coefficientWidth(tns.coef_res[w]);
            bits += 1 + 1 + @as(u32, flt.order) * @as(u32, width);
        }
    }
    return bits;
}

fn writeTnsData(bw: *bit_writer.BitWriter, tns: *const TnsData, is_short: bool) bit_writer.Error!void {
    if (!tns.present) {
        try bw.writeBits(0, 1);
        return;
    }
    try bw.writeBits(1, 1);

    const syn = TnsSyntax.forWindow(is_short);
    for (0..syn.num_windows) |w| {
        const n_filt = tns.num_filters[w];
        std.debug.assert(n_filt <= syn.max_n_filt);
        try bw.writeBits(n_filt, syn.n_filt_bits);
        if (n_filt == 0) continue;
        const res = tns.coef_res[w];
        try bw.writeBits(if (res != 3) 1 else 0, 1);
        for (0..n_filt) |f| {
            const flt = &tns.filters[w][f];
            std.debug.assert(flt.length <= syn.max_len and flt.order <= syn.max_order);
            try bw.writeBits(flt.length, syn.len_bits);
            try bw.writeBits(flt.order, syn.order_bits);
            if (flt.order == 0) continue;
            const width = flt.coefficientWidth(res);
            try bw.writeBits(if (flt.direction) 1 else 0, 1);
            try bw.writeBits(res - width, 1); // coef_compress
            for (flt.coefs[0..flt.order]) |c| {
                const bits_val: u32 = @bitCast(@as(i32, c));
                try bw.writeBits(bits_val, @intCast(width));
            }
        }
    }
}

pub fn countSectionDataBits(
    codebooks: []const u4,
    num_groups: usize,
    max_sfb: usize,
    is_short: bool,
) u32 {
    const sect_len_bits: u32 = if (is_short) 3 else 5;
    const sect_esc: usize = if (is_short) 7 else 31;
    var bits: u32 = 0;

    for (0..num_groups) |g| {
        const base = g * max_sfb;
        var band: usize = 0;
        while (band < max_sfb) {
            const cb = codebooks[base + band];
            var run: usize = 1;
            while (band + run < max_sfb and codebooks[base + band + run] == cb) {
                run += 1;
            }
            bits += 4; // sect_cb
            var rem = run;
            while (rem >= sect_esc) {
                bits += sect_len_bits;
                rem -= sect_esc;
            }
            bits += sect_len_bits;
            band += run;
        }
    }
    return bits;
}

pub fn countScalefactorDataBits(ch: *const ChannelStream, num_groups: usize) u32 {
    const bands: usize = ch.max_sfb;
    var bits: u32 = 0;
    var prev_sf: i32 = ch.global_gain;
    var prev_is: i32 = 0;
    var prev_noise: i32 = @as(i32, ch.global_gain) - noise_offset;
    var noise_pcm_flag = true;

    for (0..num_groups) |g| {
        for (0..bands) |b| {
            const idx = g * bands + b;
            const cb = ch.codebooks[idx];
            if (cb == 0) continue;
            if (cb == noise_hcb) {
                const nrg: i32 = ch.noise_energies[idx];
                if (noise_pcm_flag) {
                    const delta = nrg - prev_noise;
                    std.debug.assert(delta >= -256 and delta <= 255);
                    bits += 9;
                    noise_pcm_flag = false;
                } else {
                    bits += huffman.scalefactorDeltaBits(nrg - prev_noise);
                }
                prev_noise = nrg;
            } else if (cb == 14 or cb == 15) {
                const pos: i32 = ch.intensity_positions[idx];
                bits += huffman.scalefactorDeltaBits(pos - prev_is);
                prev_is = pos;
            } else {
                const sf: i32 = ch.scalefactors[idx];
                bits += huffman.scalefactorDeltaBits(sf - prev_sf);
                prev_sf = sf;
            }
        }
    }
    return bits;
}

/// Computes the exact bit count of one `individual_channel_stream` reusing
/// precomputed `section_bits` and `spectral_bits` (e.g. from `optimizeChannelSections`).
pub fn countChannelStreamBitsWithSections(
    ch: *const ChannelStream,
    include_ics_info: bool,
    section_bits: u32,
    spectral_bits: u32,
) u32 {
    const is_short = ch.isShort();
    const wg = ch.windowGroups();

    var bits: u32 = 8; // global_gain
    if (include_ics_info) {
        bits += countIcsInfoBits(is_short);
    }

    bits += section_bits;
    bits += countScalefactorDataBits(ch, wg.count);

    bits += 1; // pulse_data_present = 0
    bits += countTnsBits(&ch.tns, is_short);
    bits += 1; // gain_control_data_present = 0
    bits += spectral_bits;

    return bits;
}

/// Computes the exact bit count of one `individual_channel_stream`.
pub fn countChannelStreamBits(
    ch: *const ChannelStream,
    swb_offsets: []const u16,
    include_ics_info: bool,
) u32 {
    const is_short = ch.isShort();
    const wg = ch.windowGroups();
    const bands: usize = ch.max_sfb;

    const section_bits = countSectionDataBits(&ch.codebooks, wg.count, bands, is_short);
    var spectral_bits: u32 = 0;
    var win_base: usize = 0;
    for (wg.slice(), 0..) |g_len, g| {
        for (0..bands) |b| {
            const cb = ch.codebooks[g * bands + b];
            if (cb == 0 or cb == noise_hcb or cb == 14 or cb == 15) continue;
            const start: usize = swb_offsets[b];
            const end: usize = swb_offsets[b + 1];
            for (0..g_len) |w| {
                const offset = (win_base + w) * 128;
                spectral_bits += huffman.spectralBandBits(cb, ch.quantized[offset + start .. offset + end]).?;
            }
        }
        win_base += g_len;
    }

    return countChannelStreamBitsWithSections(ch, include_ics_info, section_bits, spectral_bits);
}

pub fn writeChannelStream(
    bw: *bit_writer.BitWriter,
    ch: *const ChannelStream,
    swb_offsets: []const u16,
    include_ics_info: bool,
) bit_writer.Error!void {
    const is_short = ch.isShort();
    const wg = ch.windowGroups();
    const bands: usize = ch.max_sfb;

    try bw.writeBits(ch.global_gain, 8);
    if (include_ics_info) {
        try writeIcsInfo(bw, ch);
    }

    // section_data
    const sect_len_bits: u6 = if (is_short) 3 else 5;
    const sect_esc: usize = if (is_short) 7 else 31;
    for (0..wg.count) |g| {
        const base = g * bands;
        var band: usize = 0;
        while (band < bands) {
            const cb = ch.codebooks[base + band];
            var run: usize = 1;
            while (band + run < bands and ch.codebooks[base + band + run] == cb) {
                run += 1;
            }
            try bw.writeBits(cb, 4);
            var rem = run;
            while (rem >= sect_esc) {
                try bw.writeBits(@intCast(sect_esc), sect_len_bits);
                rem -= sect_esc;
            }
            try bw.writeBits(@intCast(rem), sect_len_bits);
            band += run;
        }
    }

    // scale_factor_data
    var prev_sf: i32 = ch.global_gain;
    var prev_is: i32 = 0;
    var prev_noise: i32 = @as(i32, ch.global_gain) - noise_offset;
    var noise_pcm_flag = true;
    for (0..wg.count) |g| {
        for (0..bands) |b| {
            const idx = g * bands + b;
            const cb = ch.codebooks[idx];
            if (cb == 0) continue;
            if (cb == noise_hcb) {
                const nrg: i32 = ch.noise_energies[idx];
                if (noise_pcm_flag) {
                    const delta = nrg - prev_noise;
                    std.debug.assert(delta >= -256 and delta <= 255);
                    try bw.writeBits(@intCast(delta + noise_pcm_offset), 9);
                    noise_pcm_flag = false;
                } else {
                    try huffman.writeScalefactorDelta(bw, nrg - prev_noise);
                }
                prev_noise = nrg;
            } else if (cb == 14 or cb == 15) {
                const pos: i32 = ch.intensity_positions[idx];
                try huffman.writeScalefactorDelta(bw, pos - prev_is);
                prev_is = pos;
            } else {
                const sf: i32 = ch.scalefactors[idx];
                try huffman.writeScalefactorDelta(bw, sf - prev_sf);
                prev_sf = sf;
            }
        }
    }

    // Tool flags (ISO/IEC 14496-3 order: pulse, tns, gain_control)
    try bw.writeBits(0, 1); // pulse_data_present
    try writeTnsData(bw, &ch.tns, is_short);
    try bw.writeBits(0, 1); // gain_control_data_present

    // spectral_data
    var win_base: usize = 0;
    for (wg.slice(), 0..) |g_len, g| {
        for (0..bands) |b| {
            const cb = ch.codebooks[g * bands + b];
            if (cb == 0 or cb == noise_hcb or cb == 14 or cb == 15) continue;
            const start: usize = swb_offsets[b];
            const end: usize = swb_offsets[b + 1];
            for (0..g_len) |w| {
                const offset = (win_base + w) * 128;
                try huffman.writeSpectralBand(bw, cb, ch.quantized[offset + start .. offset + end]);
            }
        }
        win_base += g_len;
    }
}

pub fn writeSce(
    bw: *bit_writer.BitWriter,
    tag: u4,
    ch: *const ChannelStream,
    swb_offsets: []const u16,
) bit_writer.Error!void {
    try bw.writeBits(@backingInt(ElementId.sce), 3);
    try bw.writeBits(tag, 4);
    try writeChannelStream(bw, ch, swb_offsets, true);
}

pub fn writeLfe(
    bw: *bit_writer.BitWriter,
    tag: u4,
    ch: *const ChannelStream,
    swb_offsets: []const u16,
) bit_writer.Error!void {
    std.debug.assert(ch.window_sequence == .only_long);
    std.debug.assert(!ch.tns.present);
    try bw.writeBits(@backingInt(ElementId.lfe), 3);
    try bw.writeBits(tag, 4);
    try writeChannelStream(bw, ch, swb_offsets, true);
}

pub fn writeCpe(
    bw: *bit_writer.BitWriter,
    tag: u4,
    left: *const ChannelStream,
    right: *const ChannelStream,
    swb_offsets_left: []const u16,
    swb_offsets_right: []const u16,
    common_window: bool,
    ms_info: *const MidSideInfo,
) bit_writer.Error!void {
    try bw.writeBits(@backingInt(ElementId.cpe), 3);
    try bw.writeBits(tag, 4);
    try bw.writeBits(if (common_window) 1 else 0, 1);

    if (common_window) {
        std.debug.assert(left.window_sequence == right.window_sequence);
        std.debug.assert(left.window_shape == right.window_shape);
        std.debug.assert(left.max_sfb == right.max_sfb);
        if (left.isShort()) {
            std.debug.assert(left.scale_factor_grouping == right.scale_factor_grouping);
        }

        try writeIcsInfo(bw, left);
        try bw.writeBits(ms_info.mask_present, 2);
        if (ms_info.mask_present == 1) {
            const total = left.windowGroups().count * @as(usize, left.max_sfb);
            for (0..total) |i| {
                try bw.writeBits(ms_info.used[i], 1);
            }
        }
        try writeChannelStream(bw, left, swb_offsets_left, false);
        try writeChannelStream(bw, right, swb_offsets_right, false);
    } else {
        try writeChannelStream(bw, left, swb_offsets_left, true);
        try writeChannelStream(bw, right, swb_offsets_right, true);
    }
}

/// Maximum zero-fill payload bytes representable in a single ISO/IEC 14496-3 `ID_FIL` element
/// (`count = 15`, `esc_count = 255` => `15 + 255 - 1 = 269` bytes).
pub const max_fil_payload_bytes: usize = 269;

/// Writes one ISO/IEC 14496-3 `ID_FIL` element carrying `payload_bytes` zero fill bytes
/// (`0 <= payload_bytes <= 269`).
pub fn writeFillElement(bw: *bit_writer.BitWriter, payload_bytes: usize) bit_writer.Error!void {
    std.debug.assert(payload_bytes <= max_fil_payload_bytes);
    try bw.writeBits(@backingInt(ElementId.fil), 3);
    if (payload_bytes < 15) {
        try bw.writeBits(@intCast(payload_bytes), 4);
    } else {
        try bw.writeBits(15, 4);
        try bw.writeBits(@intCast(payload_bytes - 14), 8);
    }
    for (0..payload_bytes) |_| {
        try bw.writeBits(0, 8);
    }
}

pub fn alignUp8(bits: usize) usize {
    return ((bits + 7) / 8) * 8;
}

/// Emits one or more ISO/IEC 14496-3 `ID_FIL` zero-fill elements before `ID_END`
/// so the final byte-aligned `raw_data_block` (including the trailing 3-bit `ID_END`)
/// reaches `target_aligned_bits` without ever exceeding `max_aligned_bits`.
pub fn writeFillToTargetBits(
    bw: *bit_writer.BitWriter,
    target_aligned_bits: usize,
    max_aligned_bits: usize,
) bit_writer.Error!void {
    const cap_bits = (max_aligned_bits / 8) * 8;
    const goal_bits = @min(alignUp8(target_aligned_bits), cap_bits);

    while (true) {
        const cur_raw = bw.totalBitsWritten() + 3; // includes trailing ID_END
        if (alignUp8(cur_raw) >= goal_bits) break;

        const base_short = alignUp8(cur_raw + 7);
        if (base_short > cap_bits) break;

        const base_esc = alignUp8(cur_raw + 15);
        const payload_bytes: usize = if (base_esc + 15 * 8 <= goal_bits)
            // Escaped ID_FIL form (15-bit header + 15..269 payload bytes) fits within goal_bits.
            std.math.clamp((goal_bits - base_esc) / 8, 15, max_fil_payload_bytes)
        else if (base_short >= goal_bits)
            0
        else
            // Short ID_FIL form (7-bit header + 0..14 payload bytes).
            @min((goal_bits - base_short) / 8, 14);

        try writeFillElement(bw, payload_bytes);
    }
}

pub fn writeEnd(bw: *bit_writer.BitWriter) bit_writer.Error!void {
    try bw.writeBits(@backingInt(ElementId.end), 3);
}

/// Element specification matching standard MPEG-4 channel configurations (1ch..8ch).
pub const ElementSlot = union(enum) {
    sce: struct { tag: u4, ch: u8 },
    cpe: struct { tag: u4, left: u8, right: u8 },
    lfe: struct { tag: u4, ch: u8 },
};

pub const LayoutMap = struct {
    pub const max_elements: usize = 5;

    elements: [max_elements]ElementSlot = undefined,
    count: usize = 0,

    pub fn slice(self: *const LayoutMap) []const ElementSlot {
        return self.elements[0..self.count];
    }
};

/// Returns the canonical ISO/IEC 14496-3 channel element mapping for a validated MPEG
/// `ChannelLayout`. Input PCM channel order follows standard WAVE/FLAC/SMPTE order:
/// - mono: C
/// - stereo: L, R
/// - ch_3_0: L, R, C -> AAC order: SCE(C), CPE(L,R)
/// - ch_4_0: L, R, C, Cs -> AAC order: SCE(C), CPE(L,R), SCE(Cs)
/// - ch_5_0: L, R, C, Ls, Rs -> AAC order: SCE(C), CPE(L,R), CPE(Ls,Rs)
/// - ch_5_1: L, R, C, LFE, Ls, Rs -> AAC order: SCE(C), CPE(L,R), CPE(Ls,Rs), LFE(LFE)
/// - ch_7_1_b: L, R, C, LFE, Lr, Rr, Ls, Rs -> AAC order: SCE(C), CPE(L,R), CPE(Ls,Rs), CPE(Lr,Rr), LFE(LFE)
pub fn layoutForChannelLayout(layout: config.ChannelLayout) LayoutMap {
    var map: LayoutMap = .{};
    switch (layout) {
        .mono => {
            map.elements[0] = .{ .sce = .{ .tag = 0, .ch = 0 } };
            map.count = 1;
        },
        .stereo => {
            map.elements[0] = .{ .cpe = .{ .tag = 0, .left = 0, .right = 1 } };
            map.count = 1;
        },
        .ch_3_0 => {
            map.elements[0] = .{ .sce = .{ .tag = 0, .ch = 2 } };
            map.elements[1] = .{ .cpe = .{ .tag = 0, .left = 0, .right = 1 } };
            map.count = 2;
        },
        .ch_4_0 => {
            map.elements[0] = .{ .sce = .{ .tag = 0, .ch = 2 } };
            map.elements[1] = .{ .cpe = .{ .tag = 0, .left = 0, .right = 1 } };
            map.elements[2] = .{ .sce = .{ .tag = 1, .ch = 3 } };
            map.count = 3;
        },
        .ch_5_0 => {
            map.elements[0] = .{ .sce = .{ .tag = 0, .ch = 2 } };
            map.elements[1] = .{ .cpe = .{ .tag = 0, .left = 0, .right = 1 } };
            map.elements[2] = .{ .cpe = .{ .tag = 1, .left = 3, .right = 4 } };
            map.count = 3;
        },
        .ch_5_1 => {
            map.elements[0] = .{ .sce = .{ .tag = 0, .ch = 2 } };
            map.elements[1] = .{ .cpe = .{ .tag = 0, .left = 0, .right = 1 } };
            map.elements[2] = .{ .cpe = .{ .tag = 1, .left = 4, .right = 5 } };
            map.elements[3] = .{ .lfe = .{ .tag = 0, .ch = 3 } };
            map.count = 4;
        },
        .ch_7_1_b => {
            map.elements[0] = .{ .sce = .{ .tag = 0, .ch = 2 } };
            map.elements[1] = .{ .cpe = .{ .tag = 0, .left = 0, .right = 1 } };
            map.elements[2] = .{ .cpe = .{ .tag = 1, .left = 6, .right = 7 } };
            map.elements[3] = .{ .cpe = .{ .tag = 2, .left = 4, .right = 5 } };
            map.elements[4] = .{ .lfe = .{ .tag = 0, .ch = 3 } };
            map.count = 5;
        },
        .auto, .quad, .ch_6_0, .ch_6_1, .ch_7_0, .ch_7_1_rear, .octagonal => unreachable,
    }
    return map;
}

/// Returns the canonical ISO/IEC 14496-3 channel element mapping for MPEG channel counts (1..6, 8).
pub fn layoutForChannels(channels: u8) LayoutMap {
    const layout = config.ChannelLayout.defaultForChannels(channels) orelse unreachable;
    return layoutForChannelLayout(layout);
}

test "window group length encoding and decoding round-trip" {
    const cases = [_][]const u8{
        &.{8},
        &.{ 1, 1, 1, 1, 1, 1, 1, 1 },
        &.{ 3, 5 },
        &.{ 1, 2, 3, 2 },
        &.{ 2, 1, 1, 4 },
    };
    for (cases) |expected| {
        const mask = encodeGroupLengths(expected);
        var decoded: [8]u8 = undefined;
        const count = decodeGroupLengths(mask, &decoded);
        try std.testing.expectEqualSlices(u8, expected, decoded[0..count]);
    }
}

test "countChannelStreamBits matches exact BitWriter emitted bits for long, short, TNS, and CPE" {
    const long_tbl = sfb_tables.longTableForRate(48000);
    const short_tbl = sfb_tables.shortTableForRate(48000);
    var out_buf: [2048]u8 = undefined;

    // 1. Long SCE with TNS and mixed codebooks (including escape codebook 11)
    {
        var ch: ChannelStream = .{};
        ch.window_sequence = .only_long;
        ch.window_shape = .kbd;
        ch.max_sfb = 12;
        ch.global_gain = 150;
        for (0..12) |b| {
            ch.scalefactors[b] = @intCast(150 - @as(i32, @intCast(b)) * 2);
        }
        ch.codebooks[0] = 11;
        ch.codebooks[1] = 11;
        ch.codebooks[2] = 7;
        ch.codebooks[3] = 5;
        ch.codebooks[4] = 0;
        ch.codebooks[5] = 3;
        ch.codebooks[6] = 1;
        ch.codebooks[7] = 1;
        ch.codebooks[8] = 0;
        ch.codebooks[9] = 2;
        ch.codebooks[10] = 0;
        ch.codebooks[11] = 4;

        ch.quantized[0] = 42;
        ch.quantized[1] = -19;
        ch.quantized[2] = 3;
        ch.quantized[3] = 0;
        ch.quantized[4] = -512;
        ch.quantized[5] = 16;
        ch.quantized[8] = 6;
        ch.quantized[9] = -7;
        ch.quantized[12] = 4;
        ch.quantized[13] = -3;
        ch.quantized[20] = 2;
        ch.quantized[21] = -1;
        ch.quantized[24] = 1;
        ch.quantized[28] = -1;
        ch.quantized[36] = 1;
        ch.quantized[44] = -2;

        ch.tns.present = true;
        ch.tns.num_filters[0] = 1;
        ch.tns.coef_res[0] = 4;
        ch.tns.filters[0][0] = .{
            .length = 8,
            .order = 4,
            .direction = false,
            .coefs = .{ 3, -2, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
        };

        const counted = countChannelStreamBits(&ch, long_tbl.offsets, true);
        var bw = bit_writer.BitWriter.init(&out_buf);
        try writeChannelStream(&bw, &ch, long_tbl.offsets, true);
        try std.testing.expectEqual(@as(usize, counted), bw.totalBitsWritten());
    }

    // 2. Short SCE with 3 window groups (2 + 3 + 3 = 8) and short TNS
    {
        var ch: ChannelStream = .{};
        ch.window_sequence = .eight_short;
        ch.window_shape = .sine;
        ch.max_sfb = 8;
        ch.scale_factor_grouping = encodeGroupLengths(&.{ 2, 3, 3 });
        ch.global_gain = 140;
        for (0..3) |g| {
            for (0..8) |b| {
                const idx = g * 8 + b;
                ch.codebooks[idx] = if (b < 2) 5 else if (b < 5) 1 else 0;
                ch.scalefactors[idx] = @intCast(140 - g * 3 - b);
            }
        }
        for (0..8) |w| {
            ch.quantized[w * 128 + 0] = 3;
            ch.quantized[w * 128 + 1] = -2;
            ch.quantized[w * 128 + 8] = 1;
        }
        ch.tns.present = true;
        ch.tns.num_filters[2] = 1;
        ch.tns.coef_res[2] = 3;
        ch.tns.filters[2][0] = .{
            .length = 6,
            .order = 3,
            .direction = true,
            .coefs = .{ 2, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
        };

        const counted = countChannelStreamBits(&ch, short_tbl.offsets, true);
        var bw = bit_writer.BitWriter.init(&out_buf);
        try writeChannelStream(&bw, &ch, short_tbl.offsets, true);
        try std.testing.expectEqual(@as(usize, counted), bw.totalBitsWritten());
    }

    // 3. Common-window CPE with M/S mask and Intensity Stereo
    {
        var left: ChannelStream = .{};
        var right: ChannelStream = .{};
        left.max_sfb = 4;
        right.max_sfb = 4;
        left.global_gain = 130;
        right.global_gain = 128;
        left.codebooks[0] = 3;
        left.codebooks[1] = 1;
        left.codebooks[2] = 1;
        left.codebooks[3] = 0;
        right.codebooks[0] = 3;
        right.codebooks[1] = 0;
        right.codebooks[2] = 15; // intensity stereo
        right.codebooks[3] = 14;
        right.intensity_positions[2] = -2;
        right.intensity_positions[3] = 1;
        left.scalefactors[0] = 130;
        left.scalefactors[1] = 129;
        left.scalefactors[2] = 127;
        right.scalefactors[0] = 128;
        left.quantized[0] = 2;
        left.quantized[4] = 1;
        left.quantized[8] = -1;
        right.quantized[0] = -1;

        const ms = MidSideInfo.fromFlags(&.{ 1, 0, 0, 0 });
        var bw = bit_writer.BitWriter.init(&out_buf);
        try writeCpe(&bw, 0, &left, &right, long_tbl.offsets, long_tbl.offsets, true, &ms);
        try writeEnd(&bw);
        const expected_bits: usize = 3 + 4 + 1 +
            countIcsInfoBits(false) +
            ms.bitCost(4) +
            countChannelStreamBits(&left, long_tbl.offsets, false) +
            countChannelStreamBits(&right, long_tbl.offsets, false) +
            3;
        try std.testing.expectEqual(expected_bits, bw.totalBitsWritten());
    }
}

test "ID_FIL short, escaped, and multi-element padding match ISO/IEC 14496-3 syntax and respect cap" {
    var out_buf: [1024]u8 = undefined;

    // 1. Short ID_FIL (count = 3): ID_FIL(110) + count(0011) + 3*8 zero bits + ID_END(111)
    {
        var bw = bit_writer.BitWriter.init(&out_buf);
        try writeFillElement(&bw, 3);
        try writeEnd(&bw);
        try std.testing.expectEqual(@as(usize, 3 + 4 + 24 + 3), bw.totalBitsWritten());
        const bytes = try bw.finish();
        try std.testing.expectEqual(@as(usize, 5), bytes.len);
        // First 7 bits: 110_0011, bit 7 = 0 -> 0b1100_0110 = 0xC6
        try std.testing.expectEqual(@as(u8, 0xC6), bytes[0]);
        try std.testing.expectEqual(@as(u8, 0x00), bytes[1]);
        try std.testing.expectEqual(@as(u8, 0x00), bytes[2]);
        // Last 3 bits before finish: bit 31 = 1, bit 32 = 1, bit 33 = 1 -> bytes[3] bit0=1 (0x01), bytes[4]=0xC0
        try std.testing.expectEqual(@as(u8, 0x01), bytes[3]);
        try std.testing.expectEqual(@as(u8, 0xC0), bytes[4]);
    }

    // 2. Escaped ID_FIL (payload = 20 => count = 15, esc_count = 6)
    {
        var bw = bit_writer.BitWriter.init(&out_buf);
        try writeFillElement(&bw, 20);
        try writeEnd(&bw);
        try std.testing.expectEqual(@as(usize, 3 + 4 + 8 + 20 * 8 + 3), bw.totalBitsWritten());
        const bytes = try bw.finish();
        // Header bits: 110_1111_0000_0110 (15 bits) + first zero bit -> 0b1101_1110 = 0xDE, 0b0000_1100 = 0x0C
        try std.testing.expectEqual(@as(u8, 0xDE), bytes[0]);
        try std.testing.expectEqual(@as(u8, 0x0C), bytes[1]);
    }

    // 3. writeFillToTargetBits handles small, large (multi-element), and cap-clamped targets.
    const targets = [_]struct { pre_bits: u6, target: usize, cap: usize, expected_bytes: usize }{
        .{ .pre_bits = 12, .target = 64, .cap = 1024, .expected_bytes = 8 },
        .{ .pre_bits = 5, .target = 512, .cap = 1024, .expected_bytes = 64 },
        .{ .pre_bits = 13, .target = 4800, .cap = 6000, .expected_bytes = 600 },
        .{ .pre_bits = 12, .target = 4000, .cap = 1024, .expected_bytes = 128 },
    };
    for (targets) |tc| {
        var bw = bit_writer.BitWriter.init(&out_buf);
        try bw.writeBits(0, tc.pre_bits);
        try writeFillToTargetBits(&bw, tc.target, tc.cap);
        try writeEnd(&bw);
        const bytes = try bw.finish();
        try std.testing.expectEqual(tc.expected_bytes, bytes.len);
        try std.testing.expect(bytes.len * 8 <= tc.cap);
    }
}
