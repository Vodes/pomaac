//! Declarative CLI argument parsing for `pomaac` powered by `zig-clap`.

const std = @import("std");
const clap = @import("clap");
const libpomaac = @import("libpomaac");

pub const ContainerFormat = enum {
    auto,
    m4a,
    adts,
    raw,
};

pub const EncodeOptions = struct {
    input_path: []const u8,
    output_path: []const u8,
    bitrate_mode: libpomaac.BitrateMode = .tvbr,
    bitrate_bps: u32 = 128_000,
    vbr_quality: u8 = 91,
    quality: libpomaac.EncoderQuality = .high,
    target_rate: ?u32 = null,
    format: ContainerFormat = .auto,
    no_delay: bool = false,
    gapless: bool = true,
    copy_tags: bool = true,
};

pub const Action = union(enum) {
    help,
    version,
    inspect: []const u8,
    encode: EncodeOptions,
};

pub const params = clap.parseParamsComptime(
    \\-h, --help                Display this help and exit.
    \\-V, --version             Display version and SIMD info.
    \\    --inspect             Inspect input audio stream info and tags without encoding.
    \\-o, --output <str>        Output file path (.m4a, .aac, .raw).
    \\    --vbr <u8>            True VBR quality 0..127 (default: 91).
    \\    --cbr <u32>           Constant bitrate in kbps.
    \\    --abr <u32>           Average bitrate in kbps.
    \\    --cvbr <u32>          Constrained VBR in kbps.
    \\    --quality <quality>   Encoder effort tier: fast, normal, high (default: high).
    \\    --rate <u32>          Resample to target AAC sample rate (Hz).
    \\    --format <format>     Override container: auto, m4a, adts, raw.
    \\    --no-delay            Compensate encoder delay for 0-delay sync (e.g. MKV/video muxing; first ~1024 samples ramp in without MDCT pre-roll).
    \\    --no-gapless          Disable gapless delay/padding metadata.
    \\    --no-tags             Do not copy metadata or artwork.
    \\<str>                     Input audio file (.wav, .flac).
    \\
);

const parsers = .{
    .str = clap.parsers.string,
    .u8 = clap.parsers.int(u8, 10),
    .u32 = clap.parsers.int(u32, 10),
    .quality = clap.parsers.enumeration(libpomaac.EncoderQuality),
    .format = clap.parsers.enumeration(ContainerFormat),
};

pub fn parse(allocator: std.mem.Allocator, argv: []const []const u8, diag: ?*clap.Diagnostic) !Action {
    if (argv.len <= 1) return .help;

    var iter: clap.args.SliceIterator = .{ .args = argv[1..] };
    var res = try clap.parseEx(clap.Help, &params, parsers, &iter, .{
        .diagnostic = diag,
        .allocator = allocator,
    });
    defer res.deinit();

    if (res.args.help != 0) return .help;
    if (res.args.version != 0) return .version;

    const input = res.positionals[0] orelse return error.MissingInput;

    if (res.args.inspect != 0) {
        return .{ .inspect = input };
    }

    const output = res.args.output orelse return error.MissingOutput;

    var opts: EncodeOptions = .{
        .input_path = input,
        .output_path = output,
        .quality = res.args.quality orelse .high,
        .target_rate = res.args.rate,
        .format = res.args.format orelse .auto,
        .no_delay = res.args.@"no-delay" != 0,
        .gapless = res.args.@"no-gapless" == 0,
        .copy_tags = res.args.@"no-tags" == 0,
    };

    const rate_flags: u8 =
        @as(u8, @intFromBool(res.args.vbr != null)) +
        @as(u8, @intFromBool(res.args.cbr != null)) +
        @as(u8, @intFromBool(res.args.abr != null)) +
        @as(u8, @intFromBool(res.args.cvbr != null));
    if (rate_flags > 1) return error.ConflictingRateControl;

    if (res.args.vbr) |q| {
        if (q > 127) return error.InvalidValue;
        opts.bitrate_mode = .tvbr;
        opts.vbr_quality = q;
    } else if (res.args.cbr) |kbps| {
        opts.bitrate_mode = .cbr;
        opts.bitrate_bps = std.math.mul(u32, kbps, 1000) catch return error.InvalidValue;
    } else if (res.args.abr) |kbps| {
        opts.bitrate_mode = .abr;
        opts.bitrate_bps = std.math.mul(u32, kbps, 1000) catch return error.InvalidValue;
    } else if (res.args.cvbr) |kbps| {
        opts.bitrate_mode = .cvbr;
        opts.bitrate_bps = std.math.mul(u32, kbps, 1000) catch return error.InvalidValue;
    }

    return .{ .encode = opts };
}

pub fn inferFormat(opts: EncodeOptions) ContainerFormat {
    if (opts.format != .auto) return opts.format;
    if (std.ascii.endsWithIgnoreCase(opts.output_path, ".aac") or
        std.ascii.endsWithIgnoreCase(opts.output_path, ".adts"))
    {
        return .adts;
    }
    if (std.ascii.endsWithIgnoreCase(opts.output_path, ".raw")) {
        return .raw;
    }
    return .m4a;
}

test "zig-clap parser handles encode, inspect, help, and version flags" {
    const alloc = std.testing.allocator;

    try std.testing.expectEqual(Action.help, try parse(alloc, &.{"pomaac"}, null));
    try std.testing.expectEqual(Action.version, try parse(alloc, &.{ "pomaac", "--version" }, null));

    const act_inspect = try parse(alloc, &.{ "pomaac", "--inspect", "song.flac" }, null);
    try std.testing.expectEqualStrings("song.flac", act_inspect.inspect);

    const act_enc = try parse(alloc, &.{
        "pomaac",
        "in.flac",
        "-o",
        "out.m4a",
        "--cbr",
        "192",
        "--quality",
        "normal",
        "--rate",
        "44100",
        "--no-delay",
        "--no-gapless",
    }, null);
    const e = act_enc.encode;
    try std.testing.expectEqualStrings("in.flac", e.input_path);
    try std.testing.expectEqualStrings("out.m4a", e.output_path);
    try std.testing.expectEqual(libpomaac.BitrateMode.cbr, e.bitrate_mode);
    try std.testing.expectEqual(@as(u32, 192_000), e.bitrate_bps);
    try std.testing.expectEqual(libpomaac.EncoderQuality.normal, e.quality);
    try std.testing.expectEqual(@as(?u32, 44100), e.target_rate);
    try std.testing.expect(e.no_delay);
    try std.testing.expect(!e.gapless);
    try std.testing.expect(e.copy_tags);
    try std.testing.expectEqual(ContainerFormat.m4a, inferFormat(e));
}

test "zig-clap parser rejects conflicting rate control flags" {
    const alloc = std.testing.allocator;
    try std.testing.expectError(
        error.ConflictingRateControl,
        parse(alloc, &.{ "pomaac", "in.wav", "-o", "out.m4a", "--vbr", "91", "--cbr", "128" }, null),
    );
    try std.testing.expectError(
        error.ConflictingRateControl,
        parse(alloc, &.{ "pomaac", "in.wav", "-o", "out.m4a", "--abr", "160", "--cvbr", "192" }, null),
    );
    try std.testing.expectError(
        error.ConflictingRateControl,
        parse(alloc, &.{ "pomaac", "in.wav", "-o", "out.m4a", "--vbr", "64", "--cbr", "128", "--abr", "160" }, null),
    );
}
