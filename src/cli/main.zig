//! Native `pomaac` CLI executable entry point.

const std = @import("std");
const Io = std.Io;
const clap = @import("clap");
const audio_io = @import("io");
const meta = @import("meta");
const args = @import("args.zig");
const pipeline = @import("pipeline.zig");
const ui = @import("ui.zig");

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const io_ctx = init.io;

    var stdout_buf: [4096]u8 = undefined;
    var stdout_fw: Io.File.Writer = .init(.stdout(), io_ctx, &stdout_buf);
    const stdout = &stdout_fw.interface;

    var stderr_buf: [4096]u8 = undefined;
    var stderr_fw: Io.File.Writer = .init(.stderr(), io_ctx, &stderr_buf);
    const stderr = &stderr_fw.interface;

    const argv = try init.minimal.args.toSlice(arena);
    var diag: clap.Diagnostic = .{};
    const cmd = args.parse(gpa, argv, &diag) catch |err| {
        var err_ui = ui.TermUi.init(io_ctx, init.environ_map, .{});
        defer err_ui.deinit();
        if (diag.arg.len > 0) {
            diag.reportToFile(io_ctx, .stderr(), err) catch {};
        }
        const msg, const hint = describeParseError(err);
        try err_ui.printErrorFmt(stderr, hint, "{s}", .{msg});
        return 2;
    };
    defer cmd.deinit(gpa);

    var term_ui = ui.TermUi.init(io_ctx, init.environ_map, cmd.display);
    defer term_ui.deinit();

    switch (cmd.action) {
        .help => try term_ui.printHelp(stdout),
        .version => try term_ui.printVersion(stdout),
        .inspect => |paths| {
            var any_failed = false;
            var printed_any = false;
            for (paths) |path| {
                const path_z = try gpa.dupeSentinel(u8, path, 0);
                defer gpa.free(path_z);

                var tags: meta.TagSet = .{};
                defer tags.deinit(gpa);

                const display_name = if (args.isStdinPath(path)) "stdin" else path;
                var src = audio_io.AudioSource.openPath(gpa, io_ctx, path_z, &tags) catch |err| {
                    try term_ui.printErrorFmt(stderr, null, "failed to open '{s}' ({s})", .{ display_name, @errorName(err) });
                    any_failed = true;
                    continue;
                };
                defer src.deinit();

                if (printed_any) try stdout.writeByte('\n');
                try term_ui.printInspect(stdout, display_name, src.info(), &tags);
                printed_any = true;
            }
            if (any_failed) return 1;
        },
        .encode => |opts| {
            if (opts.output_dir) |dir| {
                ensureOutputDir(io_ctx, dir) catch |err| {
                    try term_ui.printErrorFmt(stderr, null, "failed to create output directory '{s}' ({s})", .{ dir, @errorName(err) });
                    return 1;
                };
            }

            const cwd: ?[:0]u8 = Io.Dir.cwd().realPathFileAlloc(io_ctx, ".", gpa) catch null;
            defer if (cwd) |c| gpa.free(c);

            var tracker = ui.ProgressTracker.init(&term_ui, stderr);
            const batch_start = Io.Clock.awake.now(io_ctx);
            var totals: ui.BatchTotals = .{};
            var seen_outputs: std.ArrayList([]u8) = .empty;
            defer {
                for (seen_outputs.items) |p| gpa.free(p);
                seen_outputs.deinit(gpa);
            }

            for (opts.inputs, 0..) |in_path, idx| {
                const resolved = args.resolveOutputPath(
                    gpa,
                    cwd,
                    in_path,
                    opts.output_path,
                    opts.output_dir,
                    opts.format,
                ) catch |err| {
                    if (err == error.OutputEqualsInput) {
                        try term_ui.printErrorFmt(
                            stderr,
                            "specify -o <path>, -d <dir>, or a different --format",
                            "'{s}': output path resolves to the input file",
                            .{in_path},
                        );
                    } else {
                        try term_ui.printErrorFmt(stderr, null, "'{s}': {s}", .{ in_path, @errorName(err) });
                    }
                    totals.failed += 1;
                    continue;
                };
                var owns_resolved_path = true;
                defer if (owns_resolved_path) gpa.free(resolved.path);

                const is_dup = hasDuplicateOutputPath(gpa, cwd, seen_outputs.items, resolved.path) catch false;
                if (is_dup) {
                    try term_ui.printErrorFmt(
                        stderr,
                        "rename colliding inputs or encode them separately",
                        "'{s}': output path '{s}' collides with an earlier input in this batch",
                        .{ in_path, resolved.path },
                    );
                    totals.failed += 1;
                    continue;
                }
                try seen_outputs.append(gpa, resolved.path);
                owns_resolved_path = false;

                const job: pipeline.EncodeJob = .{
                    .input_path = in_path,
                    .output_path = resolved.path,
                    .container = resolved.format,
                    .settings = opts.settings,
                    .track_index = idx,
                    .track_total = opts.inputs.len,
                };

                const summary = pipeline.runEncode(gpa, io_ctx, job, &tracker) catch |err| {
                    const display_name = if (args.isStdinPath(in_path)) "stdin" else in_path;
                    try term_ui.printErrorFmt(stderr, null, "failed to encode '{s}' ({s})", .{ display_name, @errorName(err) });
                    totals.failed += 1;
                    continue;
                };

                totals.record(summary);
            }

            if (opts.inputs.len > 1) {
                const batch_ns = batch_start.durationTo(Io.Clock.awake.now(io_ctx)).nanoseconds;
                totals.total_elapsed_ns = @intCast(@max(batch_ns, 1));
                try term_ui.printBatchSummary(stderr, totals);
            }

            if (totals.failed > 0) return 1;
        },
    }

    return 0;
}

fn hasDuplicateOutputPath(
    allocator: std.mem.Allocator,
    cwd: ?[]const u8,
    seen: []const []const u8,
    candidate: []const u8,
) !bool {
    for (seen) |prev| {
        if (try args.pathsEqual(allocator, cwd, prev, candidate)) return true;
    }
    return false;
}

fn ensureOutputDir(io_ctx: Io, dir: []const u8) !void {
    // Open first so filesystem roots (`/` or `C:\`) succeed without hitting createDirPath's BadPathName.
    if (Io.Dir.cwd().openDir(io_ctx, dir, .{})) |opened| {
        var d = opened;
        d.close(io_ctx);
        return;
    } else |_| {}
    try Io.Dir.cwd().createDirPath(io_ctx, dir);
}

fn describeParseError(err: anyerror) struct { []const u8, ?[]const u8 } {
    return switch (err) {
        error.MissingInput => .{ "missing input file", "run `pomaac --help` for usage" },
        error.MultipleStdinInputs => .{ "stdin ('-') can only be specified once", "pass '-' as a single input" },
        error.StdinRequiresOutput => .{ "reading from stdin ('-') requires -o/--output <path>", "example: ffmpeg -i in.mkv -f flac - | pomaac - -o out.m4a" },
        error.StdoutNotSupported => .{ "writing output to stdout ('-') is not supported", "pass a file path with -o/--output <path>" },
        error.ConflictingRateControl => .{ "multiple rate-control flags specified", "pass only one of --vbr, --cbr, --abr, or --cvbr" },
        error.ConflictingOutputOptions => .{ "cannot use both -o/--output and -d/--output-dir", "use -o for a single output path or -d for a target directory" },
        error.MultipleInputsWithOutputFile => .{ "-o/--output cannot be used with multiple input files", "use -d/--output-dir or omit -o to write next to each input" },
        error.InvalidVbrQuality => .{ "invalid --vbr quality value", "expected a finite number between 0.0 and 10.0 (default: 7.0)" },
        error.InvalidBitrate => .{ "invalid bitrate value", "expected a bitrate between 8 and 1536 kbps" },
        error.InvalidSampleRate => .{ "unsupported --rate sample rate", "expected a canonical AAC-LC rate (8000..48000 Hz, e.g. 44100 or 48000)" },
        error.InvalidThreadCount => .{ "invalid --threads count", "expected an integer between 0 (auto) and 255" },
        error.InvalidCutoff => .{ "invalid --cutoff frequency", "expected 0 (auto) or a frequency >= 1000 Hz" },
        error.InvalidOutputPath => .{ "empty -o/--output path", "pass a non-empty file path" },
        error.InvalidOutputDir => .{ "empty -d/--output-dir path", "pass a non-empty directory path" },
        error.InvalidValue => .{ "invalid option value", "run `pomaac --help` for valid ranges" },
        else => .{ @errorName(err), "run `pomaac --help` for usage" },
    };
}

test "hasDuplicateOutputPath detects colliding batch outputs" {
    const alloc = std.testing.allocator;
    const seen = [_][]const u8{ "out/track01.m4a", "out/track02.m4a" };
    try std.testing.expect(try hasDuplicateOutputPath(alloc, null, &seen, "out/track01.m4a"));
    try std.testing.expect(!(try hasDuplicateOutputPath(alloc, null, &seen, "out/track03.m4a")));
    if (@import("builtin").os.tag == .windows) {
        try std.testing.expect(try hasDuplicateOutputPath(alloc, null, &seen, "OUT\\TRACK02.M4A"));
    }
}

test {
    std.testing.refAllDecls(@This());
    _ = args;
    _ = pipeline;
    _ = ui;
}
