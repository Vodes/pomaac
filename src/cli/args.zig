//! Declarative CLI argument parsing for `pomaac` powered by `zig-clap`.

const std = @import("std");
const builtin = @import("builtin");
const clap = @import("clap");
const libpomaac = @import("libpomaac");

pub const ContainerFormat = enum {
    auto,
    m4a,
    adts,
    raw,

    pub fn extension(self: ContainerFormat) []const u8 {
        return switch (self) {
            .auto, .m4a => ".m4a",
            .adts => ".aac",
            .raw => ".raw",
        };
    }

    pub fn label(self: ContainerFormat) []const u8 {
        return switch (self) {
            .auto, .m4a => "M4A",
            .adts => "ADTS",
            .raw => "RAW",
        };
    }
};

pub const ColorMode = enum {
    auto,
    always,
    never,
};

pub const DisplayOptions = struct {
    color: ColorMode = .auto,
    quiet: bool = false,
    verbose: bool = false,
    no_progress: bool = false,
};

pub const EncodeSettings = struct {
    bitrate_mode: libpomaac.BitrateMode = .tvbr,
    bitrate_bps: u32 = 128_000,
    vbr_quality: f32 = 7.0,
    fast: bool = false,
    threads: u8 = 0,
    cutoff_hz: u32 = 0,
    target_rate: ?u32 = null,
    no_delay: bool = false,
    gapless: bool = true,
    copy_tags: bool = true,
};

pub const EncodeOptions = struct {
    inputs: []const []const u8,
    output_path: ?[]const u8 = null,
    output_dir: ?[]const u8 = null,
    format: ContainerFormat = .auto,
    settings: EncodeSettings = .{},
};

pub const Action = union(enum) {
    help,
    version,
    inspect: []const []const u8,
    encode: EncodeOptions,

    pub fn deinit(self: Action, allocator: std.mem.Allocator) void {
        switch (self) {
            .help, .version => {},
            .inspect => |paths| allocator.free(paths),
            .encode => |opts| allocator.free(opts.inputs),
        }
    }
};

pub const ParsedCommand = struct {
    display: DisplayOptions = .{},
    action: Action,

    pub fn deinit(self: ParsedCommand, allocator: std.mem.Allocator) void {
        self.action.deinit(allocator);
    }
};

pub const params = clap.parseParamsComptime(
    \\-h, --help                Display this help and exit.
    \\-V, --version             Display version and SIMD info.
    \\    --inspect             Inspect input audio stream info and tags without encoding.
    \\-o, --output <str>        Output file path (single input; default: <input>.m4a/.aac/.raw).
    \\-d, --output-dir <str>    Output directory for single or batch encoding.
    \\    --vbr <f32>           True VBR quality 0.0..10.0 (default: 7.0).
    \\    --cbr <u32>           Constant bitrate in kbps.
    \\    --abr <u32>           Average bitrate in kbps.
    \\    --cvbr <u32>          Constrained VBR in kbps.
    \\    --fast                Faster encoding with slightly reduced quality.
    \\-t, --threads <u32>       Worker threads: 0=auto, 1=single-threaded, 2..=explicit (default: 0).
    \\    --cutoff <u32>        Lowpass cutoff frequency in Hz (0=auto, >=1000).
    \\    --rate <u32>          Resample to target AAC sample rate (Hz).
    \\    --format <format>     Override container: auto, m4a, adts, raw.
    \\    --no-delay            Minimize encoder delay to 1 frame (1024 samples) for low-delay sync.
    \\    --no-gapless          Disable gapless delay/padding metadata.
    \\    --no-tags             Do not copy metadata, chapters, or artwork.
    \\-v, --verbose             Show detailed stream, instant bitrate, and gapless statistics.
    \\-q, --quiet               Suppress progress and summary output (errors only).
    \\    --no-progress         Disable live progress bar updates.
    \\    --color <color>       Color output: auto, always, never (default: auto).
    \\<str>...                  Input audio file(s) (.wav, .flac, or '-' for stdin).
    \\
);

const parsers = .{
    .str = clap.parsers.string,
    .f32 = clap.parsers.float(f32),
    .u32 = clap.parsers.int(u32, 10),
    .format = clap.parsers.enumeration(ContainerFormat),
    .color = clap.parsers.enumeration(ColorMode),
};

pub fn isStdinPath(path: []const u8) bool {
    return std.mem.eql(u8, path, "-");
}

pub fn parse(allocator: std.mem.Allocator, argv: []const []const u8, diag: ?*clap.Diagnostic) !ParsedCommand {
    if (argv.len <= 1) return .{ .action = .help };

    var iter: clap.args.SliceIterator = .{ .args = argv[1..] };
    var res = try clap.parseEx(clap.Help, &params, parsers, &iter, .{
        .diagnostic = diag,
        .allocator = allocator,
    });
    defer res.deinit();

    const display: DisplayOptions = .{
        .color = res.args.color orelse .auto,
        .quiet = res.args.quiet != 0,
        .verbose = res.args.verbose != 0,
        .no_progress = res.args.@"no-progress" != 0,
    };

    if (res.args.help != 0) return .{ .display = display, .action = .help };
    if (res.args.version != 0) return .{ .display = display, .action = .version };

    const raw_inputs = res.positionals[0];
    if (raw_inputs.len == 0) return error.MissingInput;

    var stdin_count: usize = 0;
    for (raw_inputs) |p| {
        if (isStdinPath(p)) stdin_count += 1;
    }
    if (stdin_count > 1) return error.MultipleStdinInputs;

    const inputs = try allocator.dupe([]const u8, raw_inputs);
    errdefer allocator.free(inputs);

    if (res.args.inspect != 0) {
        return .{ .display = display, .action = .{ .inspect = inputs } };
    }

    if (res.args.output) |o| {
        if (o.len == 0) return error.InvalidOutputPath;
        if (isStdinPath(o)) return error.StdoutNotSupported;
    }
    if (res.args.@"output-dir") |d| {
        if (d.len == 0) return error.InvalidOutputDir;
    }
    if (res.args.output != null and res.args.@"output-dir" != null) {
        return error.ConflictingOutputOptions;
    }
    if (res.args.output != null and inputs.len > 1) {
        return error.MultipleInputsWithOutputFile;
    }
    if (stdin_count > 0 and res.args.output == null) {
        return error.StdinRequiresOutput;
    }
    if (res.args.rate) |r| {
        if (!libpomaac.config.isSupportedLcSampleRate(r)) return error.InvalidSampleRate;
    }
    const threads: u8 = if (res.args.threads) |t| blk: {
        if (t > std.math.maxInt(u8)) return error.InvalidThreadCount;
        break :blk @intCast(t);
    } else 0;
    const cutoff_hz: u32 = if (res.args.cutoff) |c| blk: {
        if (c != 0 and c < 1000) return error.InvalidCutoff;
        break :blk c;
    } else 0;

    var opts: EncodeOptions = .{
        .inputs = inputs,
        .output_path = res.args.output,
        .output_dir = res.args.@"output-dir",
        .format = res.args.format orelse .auto,
        .settings = .{
            .fast = res.args.fast != 0,
            .threads = threads,
            .cutoff_hz = cutoff_hz,
            .target_rate = res.args.rate,
            .no_delay = res.args.@"no-delay" != 0,
            .gapless = res.args.@"no-gapless" == 0,
            .copy_tags = res.args.@"no-tags" == 0,
        },
    };

    const rate_flags: u8 =
        @as(u8, @intFromBool(res.args.vbr != null)) +
        @as(u8, @intFromBool(res.args.cbr != null)) +
        @as(u8, @intFromBool(res.args.abr != null)) +
        @as(u8, @intFromBool(res.args.cvbr != null));
    if (rate_flags > 1) return error.ConflictingRateControl;

    if (res.args.vbr) |q| {
        if (!std.math.isFinite(q) or q < 0.0 or q > 10.0) return error.InvalidVbrQuality;
        opts.settings.bitrate_mode = .tvbr;
        opts.settings.vbr_quality = if (q == 0.0) 0.0 else q;
    } else if (res.args.cbr) |kbps| {
        opts.settings.bitrate_mode = .cbr;
        opts.settings.bitrate_bps = try validateBitrateKbps(kbps);
    } else if (res.args.abr) |kbps| {
        opts.settings.bitrate_mode = .abr;
        opts.settings.bitrate_bps = try validateBitrateKbps(kbps);
    } else if (res.args.cvbr) |kbps| {
        opts.settings.bitrate_mode = .cvbr;
        opts.settings.bitrate_bps = try validateBitrateKbps(kbps);
    }

    return .{ .display = display, .action = .{ .encode = opts } };
}

fn validateBitrateKbps(kbps: u32) !u32 {
    const bps = std.math.mul(u32, kbps, 1000) catch return error.InvalidBitrate;
    if (bps < 8_000 or bps > 1_536_000) return error.InvalidBitrate;
    return bps;
}

/// Formats a TVBR quality value, avoiding `-0.0` and preserving 2nd decimal digit when set (e.g. `7.25`).
pub fn formatVbrQuality(buf: []u8, q_in: f32) []const u8 {
    const q = if (q_in == 0.0) 0.0 else q_in;
    if (@abs(q * 10.0 - @round(q * 10.0)) < 1e-4) {
        return std.fmt.bufPrint(buf, "{d:.1}", .{q}) catch "7.0";
    }
    return std.fmt.bufPrint(buf, "{d:.2}", .{q}) catch "7.0";
}

pub fn inferFormatFromPath(path: []const u8, override: ContainerFormat) ContainerFormat {
    if (override != .auto) return override;
    if (std.ascii.endsWithIgnoreCase(path, ".aac") or
        std.ascii.endsWithIgnoreCase(path, ".adts"))
    {
        return .adts;
    }
    if (std.ascii.endsWithIgnoreCase(path, ".raw")) {
        return .raw;
    }
    return .m4a;
}

pub const ResolvedOutput = struct {
    path: []u8,
    format: ContainerFormat,
};

/// Resolves the output path and container format for one input file.
/// - Explicit `-o <path>`: uses `<path>` directly.
/// - Explicit `-d <dir>`: places `<stem>.<ext>` inside `<dir>`.
/// - Neither: places `<stem>.<ext>` in the same directory as `input_path`.
/// Rejects outputs that resolve to the same path as `input_path`.
pub fn resolveOutputPath(
    allocator: std.mem.Allocator,
    cwd: ?[]const u8,
    input_path: []const u8,
    output_opt: ?[]const u8,
    output_dir_opt: ?[]const u8,
    format_override: ContainerFormat,
) !ResolvedOutput {
    if (isStdinPath(input_path)) {
        const explicit = output_opt orelse return error.StdinRequiresOutput;
        if (isStdinPath(explicit)) return error.StdoutNotSupported;
        return .{
            .path = try allocator.dupe(u8, explicit),
            .format = inferFormatFromPath(explicit, format_override),
        };
    }

    if (output_opt) |explicit| {
        if (isStdinPath(explicit)) return error.StdoutNotSupported;
        if (try pathsEqual(allocator, cwd, input_path, explicit)) return error.OutputEqualsInput;
        return .{
            .path = try allocator.dupe(u8, explicit),
            .format = inferFormatFromPath(explicit, format_override),
        };
    }

    const fmt: ContainerFormat = if (format_override != .auto) format_override else .m4a;
    const stem = std.fs.path.stem(input_path);
    const filename = try std.fmt.allocPrint(allocator, "{s}{s}", .{ stem, fmt.extension() });
    defer allocator.free(filename);

    const out_path = if (output_dir_opt) |dir|
        try std.fs.path.join(allocator, &.{ dir, filename })
    else if (std.fs.path.dirname(input_path)) |dir|
        try std.fs.path.join(allocator, &.{ dir, filename })
    else
        try allocator.dupe(u8, filename);
    errdefer allocator.free(out_path);

    if (try pathsEqual(allocator, cwd, input_path, out_path)) return error.OutputEqualsInput;

    return .{
        .path = out_path,
        .format = fmt,
    };
}

pub fn pathsEqual(allocator: std.mem.Allocator, cwd: ?[]const u8, a: []const u8, b: []const u8) !bool {
    const ra = try normalizePath(allocator, cwd, a);
    defer allocator.free(ra);
    const rb = try normalizePath(allocator, cwd, b);
    defer allocator.free(rb);

    if (builtin.os.tag == .windows) {
        return std.ascii.eqlIgnoreCase(ra, rb);
    }
    return std.mem.eql(u8, ra, rb);
}

fn normalizePath(allocator: std.mem.Allocator, cwd: ?[]const u8, p: []const u8) ![]u8 {
    if (cwd) |base| {
        return std.fs.path.resolve(allocator, &.{ base, p });
    }
    return std.fs.path.resolve(allocator, &.{p});
}

test "zig-clap parser handles float TVBR, batch inputs, inspect, display flags, help, and version" {
    const alloc = std.testing.allocator;

    {
        const cmd = try parse(alloc, &.{"pomaac"}, null);
        defer cmd.deinit(alloc);
        try std.testing.expectEqual(Action.help, cmd.action);
    }
    {
        const cmd = try parse(alloc, &.{ "pomaac", "--version" }, null);
        defer cmd.deinit(alloc);
        try std.testing.expectEqual(Action.version, cmd.action);
    }
    {
        const cmd = try parse(alloc, &.{ "pomaac", "--inspect", "a.flac", "b.wav" }, null);
        defer cmd.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 2), cmd.action.inspect.len);
        try std.testing.expectEqualStrings("a.flac", cmd.action.inspect[0]);
        try std.testing.expectEqualStrings("b.wav", cmd.action.inspect[1]);
    }
    {
        // Default TVBR 7.0 with omitted -o
        const cmd = try parse(alloc, &.{ "pomaac", "album/01.flac" }, null);
        defer cmd.deinit(alloc);
        const e = cmd.action.encode;
        try std.testing.expectEqual(@as(usize, 1), e.inputs.len);
        try std.testing.expect(e.output_path == null);
        try std.testing.expectEqual(libpomaac.BitrateMode.tvbr, e.settings.bitrate_mode);
        try std.testing.expectEqual(@as(f32, 7.0), e.settings.vbr_quality);
        try std.testing.expect(!e.settings.fast);
        try std.testing.expectEqual(@as(u8, 0), e.settings.threads);
    }
    {
        // Negative zero normalizes to +0.0
        const cmd = try parse(alloc, &.{ "pomaac", "--vbr=-0.0", "a.wav" }, null);
        defer cmd.deinit(alloc);
        try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(cmd.action.encode.settings.vbr_quality)));
    }
    {
        // Explicit fractional TVBR + batch -d + display options
        const cmd = try parse(alloc, &.{
            "pomaac",
            "--vbr",
            "8.5",
            "--fast",
            "-d",
            "out_dir",
            "-v",
            "--no-progress",
            "--color",
            "never",
            "track1.wav",
            "track2.flac",
        }, null);
        defer cmd.deinit(alloc);
        const e = cmd.action.encode;
        try std.testing.expectEqual(@as(usize, 2), e.inputs.len);
        try std.testing.expectEqualStrings("out_dir", e.output_dir.?);
        try std.testing.expectEqual(@as(f32, 8.5), e.settings.vbr_quality);
        try std.testing.expect(e.settings.fast);
        try std.testing.expect(cmd.display.verbose);
        try std.testing.expect(cmd.display.no_progress);
        try std.testing.expectEqual(ColorMode.never, cmd.display.color);
    }
    {
        const cmd = try parse(alloc, &.{
            "pomaac",
            "in.flac",
            "-o",
            "out.m4a",
            "--cbr",
            "192",
            "--rate",
            "44100",
            "--no-delay",
            "--no-gapless",
            "-t",
            "4",
            "-q",
        }, null);
        defer cmd.deinit(alloc);
        const e = cmd.action.encode;
        try std.testing.expectEqualStrings("in.flac", e.inputs[0]);
        try std.testing.expectEqualStrings("out.m4a", e.output_path.?);
        try std.testing.expectEqual(libpomaac.BitrateMode.cbr, e.settings.bitrate_mode);
        try std.testing.expectEqual(@as(u32, 192_000), e.settings.bitrate_bps);
        try std.testing.expectEqual(@as(?u32, 44100), e.settings.target_rate);
        try std.testing.expectEqual(@as(u8, 4), e.settings.threads);
        try std.testing.expect(e.settings.no_delay);
        try std.testing.expect(!e.settings.gapless);
        try std.testing.expect(cmd.display.quiet);
    }
    {
        // Stdin pipe input (`-`) with explicit -o before or after `-`
        const cmd1 = try parse(alloc, &.{ "pomaac", "-", "-o", "out.m4a" }, null);
        defer cmd1.deinit(alloc);
        try std.testing.expectEqualStrings("-", cmd1.action.encode.inputs[0]);
        try std.testing.expectEqualStrings("out.m4a", cmd1.action.encode.output_path.?);

        const cmd2 = try parse(alloc, &.{ "pomaac", "--vbr", "7.0", "-o", "out.aac", "-" }, null);
        defer cmd2.deinit(alloc);
        try std.testing.expectEqualStrings("-", cmd2.action.encode.inputs[0]);
        try std.testing.expectEqualStrings("out.aac", cmd2.action.encode.output_path.?);

        const cmd3 = try parse(alloc, &.{ "pomaac", "--inspect", "-" }, null);
        defer cmd3.deinit(alloc);
        try std.testing.expectEqualStrings("-", cmd3.action.inspect[0]);
    }
}

test "zig-clap parser rejects invalid TVBR, bitrate, sample rate, empty paths, and conflicting flags" {
    const alloc = std.testing.allocator;
    try std.testing.expectError(
        error.ConflictingRateControl,
        parse(alloc, &.{ "pomaac", "in.wav", "-o", "out.m4a", "--vbr", "7.0", "--cbr", "128" }, null),
    );
    try std.testing.expectError(
        error.ConflictingRateControl,
        parse(alloc, &.{ "pomaac", "in.wav", "-o", "out.m4a", "--abr", "160", "--cvbr", "192" }, null),
    );
    try std.testing.expectError(
        error.InvalidVbrQuality,
        parse(alloc, &.{ "pomaac", "in.wav", "--vbr", "10.5" }, null),
    );
    try std.testing.expectError(
        error.InvalidVbrQuality,
        parse(alloc, &.{ "pomaac", "in.wav", "--vbr", "nan" }, null),
    );
    try std.testing.expectError(
        error.InvalidBitrate,
        parse(alloc, &.{ "pomaac", "in.wav", "--cbr", "0" }, null),
    );
    try std.testing.expectError(
        error.InvalidBitrate,
        parse(alloc, &.{ "pomaac", "in.wav", "--abr", "5000" }, null),
    );
    try std.testing.expectError(
        error.InvalidSampleRate,
        parse(alloc, &.{ "pomaac", "in.wav", "--rate", "12345" }, null),
    );
    try std.testing.expectError(
        error.InvalidThreadCount,
        parse(alloc, &.{ "pomaac", "in.wav", "--threads", "256" }, null),
    );
    try std.testing.expectError(
        error.InvalidOutputDir,
        parse(alloc, &.{ "pomaac", "in.wav", "-d", "" }, null),
    );
    try std.testing.expectError(
        error.InvalidOutputPath,
        parse(alloc, &.{ "pomaac", "in.wav", "-o", "" }, null),
    );
    try std.testing.expectError(
        error.ConflictingOutputOptions,
        parse(alloc, &.{ "pomaac", "in.wav", "-o", "out.m4a", "-d", "dir" }, null),
    );
    try std.testing.expectError(
        error.MultipleInputsWithOutputFile,
        parse(alloc, &.{ "pomaac", "a.wav", "b.wav", "-o", "out.m4a" }, null),
    );
    try std.testing.expectError(
        error.StdinRequiresOutput,
        parse(alloc, &.{ "pomaac", "-" }, null),
    );
    try std.testing.expectError(
        error.StdinRequiresOutput,
        parse(alloc, &.{ "pomaac", "-", "-d", "out" }, null),
    );
    try std.testing.expectError(
        error.MultipleStdinInputs,
        parse(alloc, &.{ "pomaac", "-", "-", "-o", "out.m4a" }, null),
    );
    try std.testing.expectError(
        error.MultipleStdinInputs,
        parse(alloc, &.{ "pomaac", "--inspect", "-", "-" }, null),
    );
    try std.testing.expectError(
        error.StdoutNotSupported,
        parse(alloc, &.{ "pomaac", "in.wav", "-o", "-" }, null),
    );
}

test "resolveOutputPath defaults to input directory, honors -d/-o/--format, and rejects equivalent input==output" {
    const alloc = std.testing.allocator;
    const fake_cwd = if (builtin.os.tag == .windows) "C:\\work" else "/work";

    // Default: same directory as input
    {
        const r = try resolveOutputPath(alloc, fake_cwd, "album/01 - Song.flac", null, null, .auto);
        defer alloc.free(r.path);
        try std.testing.expectEqual(ContainerFormat.m4a, r.format);
        try std.testing.expect(try pathsEqual(alloc, fake_cwd, "album/01 - Song.m4a", r.path));
    }
    // Same directory with ADTS format override
    {
        const r = try resolveOutputPath(alloc, fake_cwd, "track.wav", null, null, .adts);
        defer alloc.free(r.path);
        try std.testing.expectEqual(ContainerFormat.adts, r.format);
        try std.testing.expectEqualStrings("track.aac", r.path);
    }
    // Output directory (-d)
    {
        const r = try resolveOutputPath(alloc, fake_cwd, "music/02.flac", null, "encoded", .auto);
        defer alloc.free(r.path);
        try std.testing.expectEqual(ContainerFormat.m4a, r.format);
        try std.testing.expect(try pathsEqual(alloc, fake_cwd, "encoded/02.m4a", r.path));
    }
    // Explicit -o infers container
    {
        const r = try resolveOutputPath(alloc, fake_cwd, "music/02.flac", "custom.aac", null, .auto);
        defer alloc.free(r.path);
        try std.testing.expectEqual(ContainerFormat.adts, r.format);
        try std.testing.expectEqualStrings("custom.aac", r.path);
    }
    // Explicit -o with stdin `-` infers container without clobber error
    {
        const r = try resolveOutputPath(alloc, fake_cwd, "-", "piped.aac", null, .auto);
        defer alloc.free(r.path);
        try std.testing.expectEqual(ContainerFormat.adts, r.format);
        try std.testing.expectEqualStrings("piped.aac", r.path);
    }
    try std.testing.expectError(
        error.StdinRequiresOutput,
        resolveOutputPath(alloc, fake_cwd, "-", null, null, .auto),
    );
    try std.testing.expectError(
        error.StdoutNotSupported,
        resolveOutputPath(alloc, fake_cwd, "-", "-", null, .auto),
    );
    // Rejects clobbering input file across duplicate slashes, dot segments, and relative/absolute forms
    try std.testing.expectError(
        error.OutputEqualsInput,
        resolveOutputPath(alloc, fake_cwd, "foo.m4a", null, null, .auto),
    );
    try std.testing.expectError(
        error.OutputEqualsInput,
        resolveOutputPath(alloc, fake_cwd, "dir//foo.m4a", null, null, .auto),
    );
    try std.testing.expectError(
        error.OutputEqualsInput,
        resolveOutputPath(alloc, fake_cwd, "dir/foo.m4a", null, "dir/.", .auto),
    );
    try std.testing.expectError(
        error.OutputEqualsInput,
        resolveOutputPath(alloc, fake_cwd, "foo.wav", "./sub/../foo.wav", null, .auto),
    );
    const abs_same = if (builtin.os.tag == .windows) "C:\\work\\foo.wav" else "/work/foo.wav";
    try std.testing.expectError(
        error.OutputEqualsInput,
        resolveOutputPath(alloc, fake_cwd, "foo.wav", abs_same, null, .auto),
    );

    var qbuf: [16]u8 = undefined;
    try std.testing.expectEqualStrings("7.0", formatVbrQuality(&qbuf, 7.0));
    try std.testing.expectEqualStrings("0.0", formatVbrQuality(&qbuf, -0.0));
    try std.testing.expectEqualStrings("7.25", formatVbrQuality(&qbuf, 7.25));
}

test "parse accepts --cutoff 0 or >=1000 and rejects values below 1000" {
    const alloc = std.testing.allocator;
    {
        const argv = [_][]const u8{ "pomaac", "in.wav", "--cutoff", "18000" };
        const cmd = try parse(alloc, &argv, null);
        defer cmd.deinit(alloc);
        try std.testing.expectEqual(@as(u32, 18000), cmd.action.encode.settings.cutoff_hz);
    }
    {
        const argv = [_][]const u8{ "pomaac", "in.wav", "--cutoff", "0" };
        const cmd = try parse(alloc, &argv, null);
        defer cmd.deinit(alloc);
        try std.testing.expectEqual(@as(u32, 0), cmd.action.encode.settings.cutoff_hz);
    }
    {
        const argv = [_][]const u8{ "pomaac", "in.wav", "--cutoff", "500" };
        try std.testing.expectError(error.InvalidCutoff, parse(alloc, &argv, null));
    }
}
