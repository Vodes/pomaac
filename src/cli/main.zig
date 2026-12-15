//! Native `pomaac` CLI executable entry point.

const std = @import("std");
const Io = std.Io;
const clap = @import("clap");
const libpomaac = @import("libpomaac");
const audio_io = @import("io");
const meta = @import("meta");
const args = @import("args.zig");
const pipeline = @import("pipeline.zig");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const io_ctx = init.io;

    var stdout_buf: [4096]u8 = undefined;
    var stdout_fw: Io.File.Writer = .init(.stdout(), io_ctx, &stdout_buf);
    const stdout = &stdout_fw.interface;

    var stderr_buf: [2048]u8 = undefined;
    var stderr_fw: Io.File.Writer = .init(.stderr(), io_ctx, &stderr_buf);
    const stderr = &stderr_fw.interface;

    const argv = try init.minimal.args.toSlice(arena);
    var diag: clap.Diagnostic = .{};
    const action = args.parse(gpa, argv, &diag) catch |err| {
        diag.reportToFile(io_ctx, .stderr(), err) catch {};
        try stderr.print("pomaac: {s} (run `pomaac --help` for usage)\n", .{@errorName(err)});
        try stderr.flush();
        std.process.exit(2);
    };

    switch (action) {
        .help => {
            try stdout.writeAll(
                \\pomaac — High-quality AAC encoder (powered by libpomaac)
                \\
                \\Usage:
                \\  pomaac <input> -o <output> [options]
                \\  pomaac --inspect <input>
                \\
                \\
            );
            try stdout.flush();
            try clap.helpToFile(io_ctx, .stdout(), clap.Help, &args.params, .{});
        },
        .version => {
            const cpu = libpomaac.simd.dispatch.detectCpuFeatures();
            try stdout.print(
                "pomaac {s} (libpomaac {s}, simd: {s})\n",
                .{ libpomaac.version_string, libpomaac.version_string, cpu.tier.name() },
            );
            try stdout.flush();
        },
        .inspect => |path| {
            const path_z = try gpa.dupeSentinel(u8, path, 0);
            defer gpa.free(path_z);

            var tags: meta.TagSet = .{};
            defer tags.deinit(gpa);

            var src = try audio_io.AudioSource.openPath(gpa, io_ctx, path_z, &tags);
            defer src.deinit();

            const info = src.info();
            try stdout.print(
                "Format:      {s}\nSample rate: {d} Hz\nChannels:    {d}\nBit depth:   {d}\n",
                .{ info.format_name, info.sample_rate, info.channels, info.bits_per_sample },
            );
            if (info.total_frames) |frames| {
                try stdout.print("Frames:      {d}\n", .{frames});
            }
            if (tags.title) |v| try stdout.print("Title:       {s}\n", .{v});
            if (tags.artist) |v| try stdout.print("Artist:      {s}\n", .{v});
            if (tags.album) |v| try stdout.print("Album:       {s}\n", .{v});
            try stdout.flush();
        },
        .encode => |opts| {
            const summary = try pipeline.runEncode(gpa, io_ctx, opts);
            try stdout.print(
                "Encoded {d} input frames into {d} AAC packets ({d} Hz, {d} ch) -> {s}\n",
                .{ summary.input_frames, summary.packets, summary.sample_rate, summary.channels, opts.output_path },
            );
            try stdout.flush();
        },
    }
}

test {
    std.testing.refAllDecls(@This());
    _ = args;
    _ = pipeline;
}
