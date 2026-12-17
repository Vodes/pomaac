//! Terminal UI, grouped colored help, `--inspect` formatting, and live
//! `qaac`/`opusenc`/`flac`-inspired encoding progress built on `std.Io.Terminal`.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const libpomaac = @import("libpomaac");
const audio_io = @import("io");
const meta = @import("meta");
const args = @import("args.zig");

const is_windows = builtin.os.tag == .windows;
const max_display_seconds: f64 = 359_999_999.0; // ~99,999 hours; safe for * 1000.0 -> u64

const win_cp = if (is_windows) struct {
    const CP_UTF8: std.os.windows.UINT = 65001;
    extern "kernel32" fn GetConsoleOutputCP() callconv(.winapi) std.os.windows.UINT;
    extern "kernel32" fn SetConsoleOutputCP(wCodePageID: std.os.windows.UINT) callconv(.winapi) c_int;
} else struct {};

pub const TrackHeader = struct {
    track_index: usize,
    track_total: usize,
    input_path: []const u8,
    output_path: []const u8,
    src: audio_io.SourceInfo,
    enc_sample_rate: u32,
    container: args.ContainerFormat,
    settings: args.EncodeSettings,
};

pub const TrackSummary = struct {
    input_frames: u64,
    src_input_frames: u64,
    packets: u64,
    sample_rate: u32,
    channels: u8,
    src_bits_per_sample: u16,
    audio_bytes: u64,
    output_file_bytes: u64,
    min_packet_bytes: u32,
    max_packet_bytes: u32,
    elapsed_ns: u64,
    encoder_delay_samples: u32,
    padding_samples: u32,

    pub fn audioSec(self: TrackSummary) f64 {
        return if (self.sample_rate > 0)
            @as(f64, @floatFromInt(self.input_frames)) / @as(f64, @floatFromInt(self.sample_rate))
        else
            0.0;
    }

    pub fn effectiveBytes(self: TrackSummary) u64 {
        return if (self.output_file_bytes > 0) self.output_file_bytes else self.audio_bytes;
    }
};

pub const BatchTotals = struct {
    succeeded: usize = 0,
    failed: usize = 0,
    total_audio_sec: f64 = 0.0,
    total_output_bytes: u64 = 0,
    total_elapsed_ns: u64 = 0,

    pub fn record(self: *BatchTotals, summary: TrackSummary) void {
        self.succeeded += 1;
        self.total_audio_sec += summary.audioSec();
        self.total_output_bytes += summary.effectiveBytes();
    }
};

pub const TermUi = struct {
    io: Io,
    display: args.DisplayOptions,
    stdout_mode: Io.Terminal.Mode,
    stderr_mode: Io.Terminal.Mode,
    stderr_is_tty: bool,
    use_unicode: bool,
    use_osc_progress: bool,
    cols: u16,
    saved_win_cp: if (is_windows) ?std.os.windows.UINT else void = if (is_windows) null else {},

    pub fn init(io: Io, env: *const std.process.Environ.Map, display: args.DisplayOptions) TermUi {
        const no_color = switch (display.color) {
            .never => true,
            .always => false,
            .auto => if (env.get("NO_COLOR")) |v| v.len > 0 else false,
        };
        const force_color = switch (display.color) {
            .always => true,
            .never => false,
            .auto => if (env.get("CLICOLOR_FORCE")) |v| v.len > 0 and !std.mem.eql(u8, v, "0") else false,
        };

        const stdout_file: Io.File = .stdout();
        const stderr_file: Io.File = .stderr();

        const stdout_mode = Io.Terminal.Mode.detect(io, stdout_file, no_color, force_color) catch .no_color;
        const stderr_mode = Io.Terminal.Mode.detect(io, stderr_file, no_color, force_color) catch .no_color;
        const stderr_is_tty = stderr_file.isTty(io) catch false;
        const stdout_is_tty = stdout_file.isTty(io) catch false;

        var saved_cp: if (is_windows) ?std.os.windows.UINT else void = if (is_windows) null else {};
        var utf8_ok = !is_windows;
        if (is_windows and (stderr_is_tty or stdout_is_tty)) {
            const prev_cp = win_cp.GetConsoleOutputCP();
            if (prev_cp == win_cp.CP_UTF8) {
                utf8_ok = true;
            } else if (win_cp.SetConsoleOutputCP(win_cp.CP_UTF8) != 0) {
                saved_cp = prev_cp;
                utf8_ok = true;
            }
        }

        const ansi_stderr = stderr_is_tty and stderr_mode == .escape_codes;
        const ansi_any = (stderr_mode == .escape_codes) or (stdout_mode == .escape_codes);

        return .{
            .io = io,
            .display = display,
            .stdout_mode = stdout_mode,
            .stderr_mode = stderr_mode,
            .stderr_is_tty = stderr_is_tty,
            .use_unicode = utf8_ok and (ansi_any or !is_windows),
            .use_osc_progress = ansi_stderr and !display.quiet and !display.no_progress,
            .cols = if (stderr_is_tty) queryTerminalCols(io, stderr_file) else 80,
            .saved_win_cp = saved_cp,
        };
    }

    pub fn deinit(self: *TermUi) void {
        if (is_windows) {
            if (self.saved_win_cp) |cp| {
                _ = win_cp.SetConsoleOutputCP(cp);
                self.saved_win_cp = null;
            }
        }
    }

    fn stdoutTerminal(self: *const TermUi, writer: *Io.Writer) Io.Terminal {
        return .{ .writer = writer, .mode = self.stdout_mode };
    }

    fn stderrTerminal(self: *const TermUi, writer: *Io.Writer) Io.Terminal {
        return .{ .writer = writer, .mode = self.stderr_mode };
    }

    pub fn liveProgressEnabled(self: *const TermUi) bool {
        return !self.display.quiet and !self.display.no_progress;
    }

    pub fn stderrUnicode(self: *const TermUi) bool {
        return self.use_unicode and self.stderr_is_tty;
    }

    pub fn printVersion(self: *const TermUi, writer: *Io.Writer) !void {
        const t = self.stdoutTerminal(writer);
        const cpu = libpomaac.simd.dispatch.detectCpuFeatures();
        try styled(t, &.{ .bold, .cyan }, "pomaac {s}", .{libpomaac.version_string});
        try writer.writeAll("  ");
        try styled(t, &.{.dim}, "(libpomaac {s}, simd: {s})\n", .{ libpomaac.version_string, cpu.tier.name() });
        try writer.flush();
    }

    pub fn printHelp(self: *const TermUi, writer: *Io.Writer) !void {
        const t = self.stdoutTerminal(writer);
        const dash = if (self.use_unicode) "—" else "-";

        try styled(t, &.{ .bold, .cyan }, "pomaac {s}", .{libpomaac.version_string});
        try writer.print(" {s} High-quality AAC-LC encoder (libpomaac)\n\n", .{dash});

        try printSectionTitle(t, "Usage:");
        try writer.writeAll("  ");
        try styled(t, &.{.bold}, "pomaac", .{});
        try writer.writeAll(" [options] <input>...\n  ");
        try styled(t, &.{.bold}, "pomaac", .{});
        try writer.writeAll(" --inspect <input>...\n\n");

        try printSectionTitle(t, "Rate Control:");
        try printFlagRow(t, "    --vbr <0.0..10.0>", "True VBR quality (default: 7.0; 5.0 ~135k, 7.0 ~195k, 10.0 max)");
        try printFlagRow(t, "    --cbr <kbps>", "Constant bitrate in kbps");
        try printFlagRow(t, "    --abr <kbps>", "Average bitrate in kbps");
        try printFlagRow(t, "    --cvbr <kbps>", "Constrained VBR in kbps");
        try printFlagRow(t, "    --fast", "Faster encoding with slightly reduced quality");
        try printFlagRow(t, "-t, --threads <n>", "Worker threads: 0=auto, 1=single-threaded, 2..=explicit");
        try writer.writeByte('\n');

        try printSectionTitle(t, "Audio & Container:");
        try printFlagRow(t, "-o, --output <path>", "Output file path (single input; default: next to input)");
        try printFlagRow(t, "-d, --output-dir <dir>", "Write encoded file(s) into directory");
        try printFlagRow(t, "    --rate <hz>", "Resample to target AAC sample rate (8000..48000)");
        try printFlagRow(t, "    --cutoff <hz>", "Lowpass cutoff frequency in Hz (0=auto, >=1000)");
        try printFlagRow(t, "    --format <fmt>", "Container format: auto, m4a, adts, raw (default: auto)");
        try printFlagRow(t, "    --no-delay", "Minimize encoder delay to 1 frame (1024 samples) for low-delay sync");
        try printFlagRow(t, "    --no-gapless", "Omit gapless delay/padding metadata");
        try printFlagRow(t, "    --no-tags", "Do not copy tags, chapters, or artwork");
        try writer.writeByte('\n');

        try printSectionTitle(t, "Display & Inspection:");
        try printFlagRow(t, "    --inspect", "Inspect audio stream properties and tags without encoding");
        try printFlagRow(t, "-v, --verbose", "Show detailed stream, instant bitrate, and gapless stats");
        try printFlagRow(t, "-q, --quiet", "Suppress progress and summary output (errors only)");
        try printFlagRow(t, "    --no-progress", "Disable live progress bar updates");
        try printFlagRow(t, "    --color <mode>", "Color output: auto, always, never (default: auto)");
        try printFlagRow(t, "-V, --version", "Show version and CPU SIMD info");
        try printFlagRow(t, "-h, --help", "Show this help and exit");
        try writer.writeByte('\n');

        try printSectionTitle(t, "Examples:");
        try styled(
            t,
            &.{.dim},
            "  pomaac track.flac                          # TVBR 7.0 -> track.m4a\n" ++
                "  pomaac track.wav -o out.m4a --vbr 8.5      # Custom TVBR quality\n" ++
                "  pomaac *.flac -d out/ --cbr 128 --fast     # Fast batch CBR encode\n" ++
                "  ffmpeg -i in.mkv -f flac - | pomaac - -o out.m4a  # Pipe via stdin\n" ++
                "  pomaac --inspect track.flac                # Show stream & metadata\n",
            .{},
        );
        try writer.flush();
    }

    pub fn printInspect(
        self: *const TermUi,
        writer: *Io.Writer,
        path: []const u8,
        info: audio_io.SourceInfo,
        tags: *const meta.TagSet,
    ) !void {
        const t = self.stdoutTerminal(writer);
        const sep = if (self.use_unicode) "─" else "-";

        try styled(t, &.{ .bold, .cyan }, "{s}\n", .{path});
        try printRule(t, sep, @min(@max(path.len, 32), 72));

        try printKv(t, "Format", "{s}", .{info.format_name});
        try printKv(t, "Sample rate", "{d} Hz", .{info.sample_rate});
        try printKv(t, "Channels", "{d} ({s})", .{ info.channels, channelLabel(info.channels) });
        try printKv(t, "Bit depth", "{d}-bit", .{info.bits_per_sample});
        if (info.total_frames) |frames| {
            var dur_buf: [32]u8 = undefined;
            const dur_sec = if (info.sample_rate > 0)
                @as(f64, @floatFromInt(frames)) / @as(f64, @floatFromInt(info.sample_rate))
            else
                0.0;
            try printKv(t, "Duration", "{s} ({d} frames)", .{ formatDuration(&dur_buf, dur_sec, true), frames });
        }
        if (info.sample_rate > 0 and info.channels > 0 and info.bits_per_sample > 0) {
            const pcm_kbps = @as(f64, @floatFromInt(@as(u64, info.sample_rate) * info.channels * info.bits_per_sample)) / 1000.0;
            try printKv(t, "PCM rate", "{d:.1} kbps", .{pcm_kbps});
        }

        const has_tags = tags.title != null or tags.artist != null or tags.album != null or
            tags.album_artist != null or tags.genre != null or tags.date != null or
            tags.comment != null or tags.encoder != null or tags.track_number != null or
            tags.track_total != null or tags.disc_number != null or tags.disc_total != null or
            tags.artworks.items.len > 0 or tags.chapters.items.len > 0;
        if (has_tags) {
            try writer.writeByte('\n');
            try printSectionTitle(t, "Metadata:");
            if (tags.title) |v| try printKv(t, "Title", "{s}", .{v});
            if (tags.artist) |v| try printKv(t, "Artist", "{s}", .{v});
            if (tags.album) |v| try printKv(t, "Album", "{s}", .{v});
            if (tags.album_artist) |v| try printKv(t, "Album artist", "{s}", .{v});
            if (tags.genre) |v| try printKv(t, "Genre", "{s}", .{v});
            if (tags.date) |v| try printKv(t, "Date", "{s}", .{v});
            try printCountPair(t, "Track", tags.track_number, tags.track_total);
            try printCountPair(t, "Disc", tags.disc_number, tags.disc_total);
            if (tags.comment) |v| try printKv(t, "Comment", "{s}", .{v});
            if (tags.encoder) |v| try printKv(t, "Encoder", "{s}", .{v});
            for (tags.artworks.items, 0..) |art, idx| {
                var sz_buf: [32]u8 = undefined;
                const mime = if (art.mime_type.len > 0) art.mime_type else @tagName(art.format);
                try printKv(t, "Artwork", "#{d}: {s} ({s})", .{ idx + 1, mime, formatBytes(&sz_buf, art.data.len) });
            }
            if (tags.chapters.items.len > 0) {
                try printKv(t, "Chapters", "{d}", .{tags.chapters.items.len});
                for (tags.chapters.items, 0..) |ch, idx| {
                    var ch_dur_buf: [32]u8 = undefined;
                    const ch_time = formatDuration(&ch_dur_buf, @as(f64, @floatFromInt(ch.start_ms)) / 1000.0, true);
                    try styled(t, &.{.dim}, "    {d:>2}. {s}  ", .{ idx + 1, ch_time });
                    try writer.print("{s}\n", .{ch.title});
                }
            }
        }
        try writer.flush();
    }

    pub fn printErrorFmt(
        self: *const TermUi,
        writer: *Io.Writer,
        hint: ?[]const u8,
        comptime fmt: []const u8,
        fmt_args: anytype,
    ) !void {
        const t = self.stderrTerminal(writer);
        try styled(t, &.{ .bold, .red }, "error", .{});
        try writer.writeAll(": ");
        try writer.print(fmt, fmt_args);
        try writer.writeByte('\n');
        if (hint) |h| {
            try styled(t, &.{.dim}, "hint: {s}\n", .{h});
        }
        try writer.flush();
    }

    pub fn printBatchSummary(self: *const TermUi, writer: *Io.Writer, totals: BatchTotals) !void {
        if (self.display.quiet) return;
        const t = self.stderrTerminal(writer);
        const dot = if (self.stderrUnicode()) "·" else "|";
        const sep = if (self.stderrUnicode()) "─" else "-";

        var dur_buf: [32]u8 = undefined;
        var wall_buf: [32]u8 = undefined;
        var sz_buf: [32]u8 = undefined;
        const elapsed_sec = @as(f64, @floatFromInt(totals.total_elapsed_ns)) / 1.0e9;
        const speed_x = if (elapsed_sec > 0.0) totals.total_audio_sec / elapsed_sec else 0.0;

        try printRule(t, sep, 56);
        const status_color: Io.Terminal.Color = if (totals.failed == 0) .green else .yellow;
        try styled(t, &.{ .bold, status_color }, "Batch complete: {d}/{d} succeeded", .{
            totals.succeeded,
            totals.succeeded + totals.failed,
        });
        try writer.print(
            " {s} {s} audio in {s} ({d:.1}x) {s} {s}\n",
            .{
                dot,
                formatDuration(&dur_buf, totals.total_audio_sec, false),
                formatElapsed(&wall_buf, elapsed_sec),
                speed_x,
                dot,
                formatBytes(&sz_buf, totals.total_output_bytes),
            },
        );
        try writer.flush();
    }
};

pub const ProgressTracker = struct {
    ui: *const TermUi,
    writer: *Io.Writer,
    start_ts: Io.Timestamp = .{ .nanoseconds = 0 },
    last_draw_ts: Io.Timestamp = .{ .nanoseconds = 0 },
    total_frames: ?u64 = null,
    src_sample_rate: u32 = 48000,
    live_line_active: bool = false,
    last_live_cols: usize = 0,
    spinner_idx: usize = 0,
    last_osc_pct: u8 = 255,

    const refresh_interval_ns: i96 = 50 * std.time.ns_per_ms; // 20 Hz max

    pub fn init(ui: *const TermUi, writer: *Io.Writer) ProgressTracker {
        return .{ .ui = ui, .writer = writer };
    }

    pub fn beginTrack(self: *ProgressTracker, hdr: TrackHeader) !void {
        self.start_ts = Io.Clock.awake.now(self.ui.io);
        self.last_draw_ts = self.start_ts;
        self.total_frames = hdr.src.total_frames;
        self.src_sample_rate = @max(hdr.src.sample_rate, 1);
        self.live_line_active = false;
        self.last_live_cols = 0;
        self.spinner_idx = 0;
        self.last_osc_pct = 255;

        if (self.ui.display.quiet) return;

        const t = self.ui.stderrTerminal(self.writer);
        const arrow = if (self.ui.stderrUnicode()) "→" else "->";
        const dot = if (self.ui.stderrUnicode()) "·" else "|";

        // Line 1: [1/N] input -> output
        if (hdr.track_total > 1) {
            try styled(t, &.{ .bold, .blue }, "[{d}/{d}] ", .{ hdr.track_index + 1, hdr.track_total });
        }
        const input_label = if (args.isStdinPath(hdr.input_path))
            "stdin"
        else
            std.fs.path.basename(hdr.input_path);
        try styled(t, &.{.bold}, "{s}", .{input_label});
        try styled(t, &.{.dim}, "  {s}  ", .{arrow});
        try styled(t, &.{.cyan}, "{s}\n", .{hdr.output_path});

        // Line 2: source format + target encoder profile
        try setColorSafe(t, .dim);
        try self.writer.print("  {s} {s} {d} Hz {s} {d} ch {s} {d}-bit", .{
            hdr.src.format_name,
            dot,
            hdr.src.sample_rate,
            dot,
            hdr.src.channels,
            dot,
            hdr.src.bits_per_sample,
        });
        if (hdr.src.total_frames) |tf| {
            var dur_buf: [32]u8 = undefined;
            const dur_s = @as(f64, @floatFromInt(tf)) / @as(f64, @floatFromInt(self.src_sample_rate));
            try self.writer.print(" {s} {s}", .{ dot, formatDuration(&dur_buf, dur_s, false) });
        }
        if (hdr.enc_sample_rate != hdr.src.sample_rate) {
            try self.writer.print("  {s} {d} Hz", .{ arrow, hdr.enc_sample_rate });
        }

        var mode_buf: [48]u8 = undefined;
        const mode_str = formatRateMode(&mode_buf, hdr.settings.bitrate_mode, hdr.settings.bitrate_bps, hdr.settings.vbr_quality);
        try self.writer.print("  |  AAC-LC {s} {s}", .{ dot, mode_str });
        if (hdr.settings.fast) try self.writer.writeAll(" [fast]");
        if (hdr.settings.cutoff_hz != 0) {
            try self.writer.print(" [cutoff {d} Hz]", .{hdr.settings.cutoff_hz});
        }
        if (hdr.settings.no_delay) try self.writer.writeAll(" [no-delay]");
        try self.writer.print(" {s} {s}\n", .{ dot, hdr.container.label() });
        try setColorSafe(t, .reset);

        if (self.ui.use_osc_progress) {
            try self.emitOscProgress(if (hdr.src.total_frames != null) 1 else 3, 0);
        }
        try self.writer.flush();
    }

    pub fn update(self: *ProgressTracker, frames_read: u64, audio_bytes: u64) !void {
        if (!self.ui.liveProgressEnabled()) return;

        const now = Io.Clock.awake.now(self.ui.io);
        if (self.live_line_active and self.last_draw_ts.durationTo(now).nanoseconds < refresh_interval_ns) {
            return;
        }
        self.last_draw_ts = now;

        const elapsed_ns = self.start_ts.durationTo(now).nanoseconds;
        const elapsed_sec = @as(f64, @floatFromInt(@max(elapsed_ns, 1))) / 1.0e9;
        const audio_sec = @as(f64, @floatFromInt(frames_read)) / @as(f64, @floatFromInt(self.src_sample_rate));
        const speed_x = if (elapsed_sec > 0.0) audio_sec / elapsed_sec else 0.0;
        const kbps = if (audio_sec > 0.0) (@as(f64, @floatFromInt(audio_bytes * 8)) / 1000.0) / audio_sec else 0.0;

        const t = self.ui.stderrTerminal(self.writer);
        const max_cols: usize = @max(@as(usize, self.ui.cols) -| 1, 1);

        var spd_buf: [24]u8 = undefined;
        var kbps_buf: [24]u8 = undefined;
        const spd_str = std.fmt.bufPrint(&spd_buf, "  {d:>5.1}x", .{speed_x}) catch "";
        const kbps_str = std.fmt.bufPrint(&kbps_buf, "  {d:>5.1} kbps", .{kbps}) catch "";

        if (self.ui.stderr_is_tty) {
            try self.writer.writeByte('\r');
        }
        var visible_cols: usize = 0;

        if (self.total_frames) |tf| {
            const frac = if (tf > 0)
                std.math.clamp(@as(f64, @floatFromInt(frames_read)) / @as(f64, @floatFromInt(tf)), 0.0, 1.0)
            else
                0.0;
            const pct = frac * 100.0;
            const total_sec = @as(f64, @floatFromInt(tf)) / @as(f64, @floatFromInt(self.src_sample_rate));
            const eta_sec = if (speed_x > 0.01) @max(0.0, total_sec - audio_sec) / speed_x else 0.0;

            var pct_buf: [16]u8 = undefined;
            var cur_buf: [32]u8 = undefined;
            var tot_buf: [32]u8 = undefined;
            var dur_buf: [72]u8 = undefined;
            var eta_val_buf: [32]u8 = undefined;
            var eta_buf: [48]u8 = undefined;
            var bar_buf: [192]u8 = undefined;

            const pct_str = std.fmt.bufPrint(&pct_buf, " {d:>5.1}%", .{pct}) catch "";
            const dur_str = std.fmt.bufPrint(&dur_buf, "  {s}/{s}", .{
                formatDuration(&cur_buf, audio_sec, false),
                formatDuration(&tot_buf, total_sec, false),
            }) catch "";
            const eta_str = std.fmt.bufPrint(&eta_buf, "  ETA {s}", .{formatEta(&eta_val_buf, eta_sec)}) catch "";

            const layout = fitProgressLayout(max_cols, pct_str.len, dur_str.len, spd_str.len, kbps_str.len, eta_str.len);

            try self.writer.writeAll("  ");
            visible_cols += 2;
            if (layout.bar_width > 0) {
                const bar = renderBar(&bar_buf, frac, layout.bar_width, self.ui.stderrUnicode());
                try styled(t, &.{.cyan}, "{s}", .{bar});
                visible_cols += layout.bar_width;
            }
            if (visible_cols + pct_str.len <= max_cols) {
                try styled(t, &.{.bold}, "{s}", .{pct_str});
                visible_cols += pct_str.len;
            }
            if (layout.show_dur) {
                try self.writer.writeAll(dur_str);
                visible_cols += dur_str.len;
            }
            if (layout.show_spd) {
                try styled(t, &.{.green}, "{s}", .{spd_str});
                visible_cols += spd_str.len;
            }
            if (layout.show_kbps) {
                try self.writer.writeAll(kbps_str);
                visible_cols += kbps_str.len;
            }
            if (layout.show_eta) {
                try styled(t, &.{.dim}, "{s}", .{eta_str});
                visible_cols += eta_str.len;
            }

            if (self.ui.use_osc_progress) {
                const osc_pct: u8 = @intFromFloat(@round(pct));
                if (osc_pct != self.last_osc_pct) {
                    self.last_osc_pct = osc_pct;
                    try self.emitOscProgress(1, osc_pct);
                }
            }
        } else {
            const spin_utf8 = [_][]const u8{ "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏" };
            const spin_ascii = [_][]const u8{ "|", "/", "-", "\\" };
            const spin = if (self.ui.stderrUnicode())
                spin_utf8[self.spinner_idx % spin_utf8.len]
            else
                spin_ascii[self.spinner_idx % spin_ascii.len];
            self.spinner_idx +%= 1;

            var cur_buf: [32]u8 = undefined;
            const cur_str = formatDuration(&cur_buf, audio_sec, false);
            try styled(t, &.{.cyan}, "  {s} ", .{spin});
            visible_cols = 4;
            if (visible_cols + cur_str.len <= max_cols) {
                try self.writer.writeAll(cur_str);
                visible_cols += cur_str.len;
            }
            if (visible_cols + spd_str.len <= max_cols) {
                try styled(t, &.{.green}, "{s}", .{spd_str});
                visible_cols += spd_str.len;
            }
            if (visible_cols + kbps_str.len <= max_cols) {
                try self.writer.writeAll(kbps_str);
                visible_cols += kbps_str.len;
            }
        }

        if (self.ui.stderr_is_tty) {
            if (self.ui.stderr_mode == .escape_codes) {
                try self.writer.writeAll("\x1b[K");
            } else if (self.last_live_cols > visible_cols) {
                const pad = @min(self.last_live_cols - visible_cols, max_cols -| visible_cols);
                for (0..pad) |_| try self.writer.writeByte(' ');
            }
        } else {
            try self.writer.writeByte('\r');
        }
        try self.writer.flush();
        self.last_live_cols = visible_cols;
        self.live_line_active = true;
    }

    pub fn finishTrack(self: *ProgressTracker, summary: TrackSummary) !void {
        try self.clearLiveLine();
        if (self.ui.use_osc_progress) {
            try self.emitOscProgress(0, 0);
        }
        if (self.ui.display.quiet) {
            try self.writer.flush();
            return;
        }

        const t = self.ui.stderrTerminal(self.writer);
        const check = if (self.ui.stderrUnicode()) "✓" else "OK";
        const dot = if (self.ui.stderrUnicode()) "·" else "|";

        const audio_sec = summary.audioSec();
        const elapsed_sec = @as(f64, @floatFromInt(@max(summary.elapsed_ns, 1))) / 1.0e9;
        const speed_x = if (elapsed_sec > 0.0) audio_sec / elapsed_sec else 0.0;
        const effective_bytes = summary.effectiveBytes();
        const overall_kbps = if (audio_sec > 0.0) (@as(f64, @floatFromInt(effective_bytes * 8)) / 1000.0) / audio_sec else 0.0;
        const audio_kbps = if (audio_sec > 0.0) (@as(f64, @floatFromInt(summary.audio_bytes * 8)) / 1000.0) / audio_sec else 0.0;

        const raw_pcm_bytes: f64 = @as(f64, @floatFromInt(summary.src_input_frames)) *
            @as(f64, @floatFromInt(summary.channels)) *
            (@as(f64, @floatFromInt(@max(summary.src_bits_per_sample, 8))) / 8.0);
        const ratio = if (raw_pcm_bytes > 0.0) @as(f64, @floatFromInt(effective_bytes)) / raw_pcm_bytes else 0.0;

        var wall_buf: [32]u8 = undefined;
        var sz_buf: [32]u8 = undefined;

        try self.writer.writeAll("  ");
        try styled(t, &.{ .bold, .green }, "{s}", .{check});
        try self.writer.print(
            " Done in {s} ({d:.1}x) {s} {d:.1} kbps {s} {s} (ratio {d:.3})\n",
            .{
                formatElapsed(&wall_buf, elapsed_sec),
                speed_x,
                dot,
                overall_kbps,
                dot,
                formatBytes(&sz_buf, effective_bytes),
                ratio,
            },
        );

        if (self.ui.display.verbose) {
            const pkt_scale = if (summary.packets > 0 and summary.sample_rate > 0)
                (8.0 * @as(f64, @floatFromInt(summary.sample_rate))) / (1024.0 * 1000.0)
            else
                0.0;
            const min_inst_kbps = @as(f64, @floatFromInt(summary.min_packet_bytes)) * pkt_scale;
            const max_inst_kbps = @as(f64, @floatFromInt(summary.max_packet_bytes)) * pkt_scale;
            const overhead_pct = if (effective_bytes > 0 and effective_bytes >= summary.audio_bytes)
                @as(f64, @floatFromInt(effective_bytes - summary.audio_bytes)) * 100.0 / @as(f64, @floatFromInt(effective_bytes))
            else
                0.0;
            const dash = if (self.ui.stderrUnicode()) "–" else "-";

            try setColorSafe(t, .dim);
            try self.writer.print(
                "    Packets: {d} {s} Audio: {d:.1} kbps (instant {d:.1}{s}{d:.1} kbps) {s} Overhead: {d:.2}%\n",
                .{ summary.packets, dot, audio_kbps, min_inst_kbps, dash, max_inst_kbps, dot, overhead_pct },
            );
            try self.writer.print(
                "    Gapless: {d} samples {s} delay {d} {s} padding {d}\n",
                .{ summary.input_frames, dot, summary.encoder_delay_samples, dot, summary.padding_samples },
            );
            try setColorSafe(t, .reset);
        }

        try self.writer.flush();
    }

    pub fn failTrack(self: *ProgressTracker) void {
        self.clearLiveLine() catch {};
        if (self.ui.use_osc_progress) {
            self.emitOscProgress(0, 0) catch {};
        }
        self.writer.flush() catch {};
    }

    fn clearLiveLine(self: *ProgressTracker) !void {
        if (!self.live_line_active) return;
        if (!self.ui.stderr_is_tty) {
            self.live_line_active = false;
            self.last_live_cols = 0;
            return;
        }
        if (self.ui.stderr_mode == .escape_codes) {
            try self.writer.writeAll("\r\x1b[K");
        } else {
            const max_cols: usize = @max(@as(usize, self.ui.cols) -| 1, 1);
            const spaces = @min(self.last_live_cols, max_cols);
            try self.writer.writeByte('\r');
            for (0..spaces) |_| try self.writer.writeByte(' ');
            try self.writer.writeByte('\r');
        }
        self.last_live_cols = 0;
        self.live_line_active = false;
    }

    /// Windows Terminal / ConEmu OSC 9;4 progress bar sequence:
    ///   state 0 = hidden/clear, 1 = normal (0..100), 2 = error, 3 = indeterminate.
    fn emitOscProgress(self: *ProgressTracker, state: u8, pct: u8) !void {
        if (state == 0) {
            try self.writer.writeAll("\x1b]9;4;0;\x07");
        } else {
            try self.writer.print("\x1b]9;4;{d};{d}\x07", .{ state, @min(pct, 100) });
        }
    }
};

const ProgressLayout = struct {
    bar_width: usize,
    show_dur: bool,
    show_spd: bool,
    show_kbps: bool,
    show_eta: bool,
};

pub fn fitProgressLayout(
    max_cols: usize,
    pct_len: usize,
    dur_len: usize,
    spd_len: usize,
    kbps_len: usize,
    eta_len: usize,
) ProgressLayout {
    const min_bar: usize = if (max_cols >= 24) 10 else 0;
    var used: usize = 2 + pct_len;
    var layout: ProgressLayout = .{
        .bar_width = 0,
        .show_dur = false,
        .show_spd = false,
        .show_kbps = false,
        .show_eta = false,
    };

    if (used + spd_len + min_bar <= max_cols) {
        layout.show_spd = true;
        used += spd_len;
    }
    if (used + dur_len + min_bar <= max_cols) {
        layout.show_dur = true;
        used += dur_len;
    }
    if (used + kbps_len + min_bar <= max_cols) {
        layout.show_kbps = true;
        used += kbps_len;
    }
    if (used + eta_len + min_bar <= max_cols) {
        layout.show_eta = true;
        used += eta_len;
    }
    const avail = max_cols -| used;
    if (avail >= 4) {
        layout.bar_width = @min(avail, 32);
    }
    return layout;
}

fn setColorSafe(t: Io.Terminal, color: Io.Terminal.Color) !void {
    t.setColor(color) catch |err| switch (err) {
        error.WriteFailed => return error.WriteFailed,
        else => {},
    };
}

fn styled(t: Io.Terminal, colors: []const Io.Terminal.Color, comptime fmt: []const u8, fmt_args: anytype) !void {
    for (colors) |c| try setColorSafe(t, c);
    try t.writer.print(fmt, fmt_args);
    try setColorSafe(t, .reset);
}

fn printRule(t: Io.Terminal, sep: []const u8, len: usize) !void {
    try setColorSafe(t, .dim);
    for (0..len) |_| try t.writer.writeAll(sep);
    try t.writer.writeByte('\n');
    try setColorSafe(t, .reset);
}

fn printSectionTitle(t: Io.Terminal, title: []const u8) !void {
    try styled(t, &.{ .bold, .yellow }, "{s}\n", .{title});
}

fn printFlagRow(t: Io.Terminal, spec: []const u8, desc: []const u8) !void {
    try t.writer.writeAll("  ");
    try styled(t, &.{.cyan}, "{s}", .{spec});
    const pad: usize = if (spec.len < 24) 24 - spec.len else 2;
    for (0..pad) |_| try t.writer.writeByte(' ');
    try t.writer.print("{s}\n", .{desc});
}

fn printKv(t: Io.Terminal, key: []const u8, comptime fmt: []const u8, fmt_args: anytype) !void {
    try styled(t, &.{.dim}, "  {s:<14}", .{key});
    try t.writer.print(fmt, fmt_args);
    try t.writer.writeByte('\n');
}

fn printCountPair(t: Io.Terminal, label: []const u8, num_opt: ?u16, total_opt: ?u16) !void {
    if (num_opt) |num| {
        if (total_opt) |tot| {
            try printKv(t, label, "{d}/{d}", .{ num, tot });
        } else {
            try printKv(t, label, "{d}", .{num});
        }
    } else if (total_opt) |tot| {
        try printKv(t, label, "/{d}", .{tot});
    }
}

fn channelLabel(channels: u16) []const u8 {
    return switch (channels) {
        1 => "mono",
        2 => "stereo",
        3 => "3.0",
        4 => "4.0",
        5 => "5.0",
        6 => "5.1",
        8 => "7.1",
        else => "multichannel",
    };
}

fn queryTerminalCols(io: Io, file: Io.File) u16 {
    if (is_windows) {
        var info = std.os.windows.CONSOLE.USER_IO.GET_SCREEN_BUFFER_INFO;
        const res = info.operate(io, file) catch return 80;
        if (res == .SUCCESS and info.Data.dwWindowSize.X > 0) {
            return @intCast(info.Data.dwWindowSize.X);
        }
        return 80;
    } else {
        var ws: std.posix.winsize = .{ .row = 0, .col = 0, .xpixel = 0, .ypixel = 0 };
        const res = io.operate(.{ .device_io_control = .{
            .file = file,
            .code = std.posix.T.IOCGWINSZ,
            .arg = &ws,
        } }) catch return 80;
        if (res.device_io_control >= 0 and ws.col > 0) {
            return ws.col;
        }
        return 80;
    }
}

pub fn renderBar(buf: []u8, frac_in: f64, width_in: usize, use_unicode: bool) []const u8 {
    const frac = if (std.math.isFinite(frac_in)) std.math.clamp(frac_in, 0.0, 1.0) else 0.0;
    var w: Io.Writer = .fixed(buf);

    if (use_unicode) {
        const width = @min(width_in, buf.len / 3);
        if (width == 0) return "";
        const partials = [_][]const u8{ "", "▏", "▎", "▍", "▌", "▋", "▊", "▉" };
        const eighths_total: usize = @intFromFloat(@round(frac * @as(f64, @floatFromInt(width * 8))));
        const full_cells = @min(eighths_total / 8, width);
        const rem_eighths = if (full_cells < width) eighths_total % 8 else 0;

        for (0..full_cells) |_| w.writeAll("█") catch break;
        var filled = full_cells;
        if (rem_eighths > 0 and filled < width) {
            w.writeAll(partials[rem_eighths]) catch {};
            filled += 1;
        }
        while (filled < width) : (filled += 1) {
            w.writeAll("░") catch break;
        }
    } else {
        const width = @min(width_in, buf.len);
        if (width == 0) return "";
        if (width == 1) {
            w.writeByte(if (frac >= 0.5) '=' else ' ') catch {};
            return w.buffered();
        }
        const inner = width - 2;
        const filled: usize = @intFromFloat(@round(frac * @as(f64, @floatFromInt(inner))));
        w.writeByte('[') catch {};
        for (0..inner) |i| {
            const ch: u8 = if (i < filled) '=' else if (i == filled and frac > 0.0) '>' else ' ';
            w.writeByte(ch) catch break;
        }
        w.writeByte(']') catch {};
    }

    return w.buffered();
}

pub fn formatRateMode(buf: []u8, mode: libpomaac.BitrateMode, bitrate_bps: u32, vbr_quality: f32) []const u8 {
    var q_buf: [16]u8 = undefined;
    return switch (mode) {
        .tvbr => std.fmt.bufPrint(buf, "TVBR {s}", .{args.formatVbrQuality(&q_buf, vbr_quality)}) catch "TVBR",
        .cbr => std.fmt.bufPrint(buf, "CBR {d} kbps", .{bitrate_bps / 1000}) catch "CBR",
        .abr => std.fmt.bufPrint(buf, "ABR {d} kbps", .{bitrate_bps / 1000}) catch "ABR",
        .cvbr => std.fmt.bufPrint(buf, "CVBR {d} kbps", .{bitrate_bps / 1000}) catch "CVBR",
    };
}

fn clampSeconds(seconds_in: f64) f64 {
    if (!std.math.isFinite(seconds_in) or seconds_in <= 0.0) return 0.0;
    return @min(seconds_in, max_display_seconds);
}

pub fn formatDuration(buf: []u8, seconds_in: f64, millis: bool) []const u8 {
    const secs = clampSeconds(seconds_in);
    const scale: u64 = if (millis) 1000 else 10;
    const total_sub: u64 = @intFromFloat(@round(secs * @as(f64, @floatFromInt(scale))));
    const frac = total_sub % scale;
    const total_s = total_sub / scale;
    const s = total_s % 60;
    const m = (total_s / 60) % 60;
    const h = total_s / 3600;

    if (millis) {
        if (h > 0) return std.fmt.bufPrint(buf, "{d}:{d:0>2}:{d:0>2}.{d:0>3}", .{ h, m, s, frac }) catch "0:00.000";
        return std.fmt.bufPrint(buf, "{d:0>2}:{d:0>2}.{d:0>3}", .{ m, s, frac }) catch "00:00.000";
    }
    if (h > 0) return std.fmt.bufPrint(buf, "{d}:{d:0>2}:{d:0>2}.{d}", .{ h, m, s, frac }) catch "0:00.0";
    return std.fmt.bufPrint(buf, "{d:0>2}:{d:0>2}.{d}", .{ m, s, frac }) catch "00:00.0";
}

pub fn formatEta(buf: []u8, seconds_in: f64) []const u8 {
    const secs = clampSeconds(seconds_in);
    const total_tenths: u64 = @intFromFloat(@round(secs * 10.0));
    if (total_tenths < 600) {
        return std.fmt.bufPrint(buf, "{d:0>2}.{d}s", .{ total_tenths / 10, total_tenths % 10 }) catch "00.0s";
    }
    const total_s: u64 = @intFromFloat(@round(secs));
    const s = total_s % 60;
    const m = (total_s / 60) % 60;
    const h = total_s / 3600;
    if (h > 0) return std.fmt.bufPrint(buf, "{d}:{d:0>2}:{d:0>2}", .{ h, m, s }) catch "0:00:00";
    return std.fmt.bufPrint(buf, "{d}:{d:0>2}", .{ m, s }) catch "0:00";
}

pub fn formatElapsed(buf: []u8, seconds_in: f64) []const u8 {
    const secs = clampSeconds(seconds_in);
    if (secs < 60.0) {
        return std.fmt.bufPrint(buf, "{d:.2}s", .{secs}) catch "0.00s";
    }
    return formatDuration(buf, secs, false);
}

pub fn formatBytes(buf: []u8, bytes: u64) []const u8 {
    const b_f: f64 = @floatFromInt(bytes);
    if (bytes < 1024) {
        return std.fmt.bufPrint(buf, "{d} B", .{bytes}) catch "0 B";
    } else if (bytes < 1024 * 1024) {
        return std.fmt.bufPrint(buf, "{d:.1} KiB", .{b_f / 1024.0}) catch "0 KiB";
    } else if (bytes < 1024 * 1024 * 1024) {
        return std.fmt.bufPrint(buf, "{d:.2} MiB", .{b_f / (1024.0 * 1024.0)}) catch "0 MiB";
    }
    return std.fmt.bufPrint(buf, "{d:.2} GiB", .{b_f / (1024.0 * 1024.0 * 1024.0)}) catch "0 GiB";
}

test "ui formatters handle normal values, extreme durations, narrow layouts, and bar edge cases" {
    var buf: [192]u8 = undefined;

    try std.testing.expectEqualStrings("04:27.7", formatDuration(&buf, 267.74, false));
    try std.testing.expectEqualStrings("04:27.742", formatDuration(&buf, 267.742, true));
    try std.testing.expectEqualStrings("1:02:03.5", formatDuration(&buf, 3723.5, false));
    try std.testing.expectEqualStrings("00:00.0", formatDuration(&buf, std.math.nan(f64), false));
    // Extreme duration clamps cleanly without @intFromFloat overflow
    try std.testing.expect(formatDuration(&buf, 1.0e20, true).len > 0);
    try std.testing.expect(formatEta(&buf, 1.0e20).len > 0);

    try std.testing.expectEqualStrings("09.9s", formatEta(&buf, 9.94));
    try std.testing.expectEqualStrings("10.0s", formatEta(&buf, 9.96));
    try std.testing.expectEqualStrings("1:05", formatEta(&buf, 65.0));
    try std.testing.expectEqualStrings("0.97s", formatElapsed(&buf, 0.97));
    try std.testing.expectEqualStrings("01:05.0", formatElapsed(&buf, 65.0));

    try std.testing.expectEqualStrings("512 B", formatBytes(&buf, 512));
    try std.testing.expectEqualStrings("12.5 KiB", formatBytes(&buf, 12800));
    try std.testing.expectEqualStrings("6.39 MiB", formatBytes(&buf, 6_696_741));

    try std.testing.expectEqualStrings("TVBR 7.0", formatRateMode(&buf, .tvbr, 0, 7.0));
    try std.testing.expectEqualStrings("TVBR 7.25", formatRateMode(&buf, .tvbr, 0, 7.25));
    try std.testing.expectEqualStrings("CBR 128 kbps", formatRateMode(&buf, .cbr, 128_000, 7.0));

    // Progress layout never exceeds max_cols (including standard 80-col & narrow 40-col)
    for ([_]usize{ 119, 79, 59, 39, 19 }) |max_cols| {
        const l = fitProgressLayout(max_cols, 7, 17, 8, 12, 11);
        const total = 2 + l.bar_width + 7 +
            @as(usize, if (l.show_dur) 17 else 0) +
            @as(usize, if (l.show_spd) 8 else 0) +
            @as(usize, if (l.show_kbps) 12 else 0) +
            @as(usize, if (l.show_eta) 11 else 0);
        try std.testing.expect(total <= max_cols);
    }

    try std.testing.expectEqualStrings("[          ]", renderBar(&buf, 0.0, 12, false));
    try std.testing.expectEqualStrings("[          ]", renderBar(&buf, std.math.nan(f64), 12, false));
    try std.testing.expectEqualStrings("[=====>    ]", renderBar(&buf, 0.5, 12, false));
    try std.testing.expectEqualStrings("[==========]", renderBar(&buf, 1.0, 12, false));
    try std.testing.expectEqualStrings("", renderBar(&buf, 0.5, 0, false));
    try std.testing.expectEqualStrings("=", renderBar(&buf, 0.5, 1, false));

    var tiny: [6]u8 = undefined;
    try std.testing.expectEqualStrings("██", renderBar(&tiny, 1.0, 10, true));
    try std.testing.expectEqualStrings("░░░░", renderBar(&buf, 0.0, 4, true));
    try std.testing.expectEqualStrings("██░░", renderBar(&buf, 0.5, 4, true));
    try std.testing.expectEqualStrings("████", renderBar(&buf, 1.0, 4, true));
}

test "ProgressTracker emits clean CR-terminated progress when stderr is not a TTY" {
    const io = std.testing.io;
    const term_ui: TermUi = .{
        .io = io,
        .display = .{},
        .stdout_mode = .no_color,
        .stderr_mode = .no_color,
        .stderr_is_tty = false,
        // Even when `use_unicode` is true (POSIX or Windows with TTY stdout), non-TTY stderr must stay pure ASCII.
        .use_unicode = true,
        .use_osc_progress = false,
        .cols = 80,
    };
    try std.testing.expect(term_ui.liveProgressEnabled());
    try std.testing.expect(!term_ui.stderrUnicode());

    const quiet_ui: TermUi = .{
        .io = io,
        .display = .{ .quiet = true },
        .stdout_mode = .no_color,
        .stderr_mode = .no_color,
        .stderr_is_tty = false,
        .use_unicode = false,
        .use_osc_progress = false,
        .cols = 80,
    };
    try std.testing.expect(!quiet_ui.liveProgressEnabled());

    const no_prog_ui: TermUi = .{
        .io = io,
        .display = .{ .no_progress = true },
        .stdout_mode = .no_color,
        .stderr_mode = .no_color,
        .stderr_is_tty = false,
        .use_unicode = false,
        .use_osc_progress = false,
        .cols = 80,
    };
    try std.testing.expect(!no_prog_ui.liveProgressEnabled());

    // Unknown-duration piped progress (e.g. stdin FLAC/WAV)
    {
        var out_buf: [1024]u8 = undefined;
        var w: Io.Writer = .fixed(&out_buf);
        var tracker = ProgressTracker.init(&term_ui, &w);
        try tracker.beginTrack(.{
            .track_index = 0,
            .track_total = 1,
            .input_path = "-",
            .output_path = "out.aac",
            .src = .{
                .sample_rate = 48000,
                .channels = 2,
                .bits_per_sample = 16,
                .total_frames = null,
                .format_name = "FLAC",
            },
            .enc_sample_rate = 48000,
            .container = .adts,
            .settings = .{},
        });
        try tracker.update(48000 * 12, 12 * 24_000);
        try tracker.finishTrack(.{
            .input_frames = 48000 * 12,
            .src_input_frames = 48000 * 12,
            .packets = 563,
            .sample_rate = 48000,
            .channels = 2,
            .src_bits_per_sample = 16,
            .audio_bytes = 12 * 24_000,
            .output_file_bytes = 12 * 24_000,
            .min_packet_bytes = 400,
            .max_packet_bytes = 600,
            .elapsed_ns = 100 * std.time.ns_per_ms,
            .encoder_delay_samples = 2112,
            .padding_samples = 448,
        });

        const text = w.buffered();
        try std.testing.expect(std.mem.indexOf(u8, text, "stdin  ->  out.aac\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, text, "  | 00:12.0") != null);
        try std.testing.expect(std.mem.indexOf(u8, text, "kbps\r  OK Done in ") != null);
        try std.testing.expect(std.mem.indexOf(u8, text, "\x1b") == null);
    }

    // Known-duration non-TTY progress (regular file under muxtools)
    {
        var out_buf: [1024]u8 = undefined;
        var w: Io.Writer = .fixed(&out_buf);
        var tracker = ProgressTracker.init(&term_ui, &w);
        try tracker.beginTrack(.{
            .track_index = 0,
            .track_total = 1,
            .input_path = "song.wav",
            .output_path = "song.m4a",
            .src = .{
                .sample_rate = 48000,
                .channels = 2,
                .bits_per_sample = 16,
                .total_frames = 48000 * 20,
                .format_name = "WAV/RF64/W64",
            },
            .enc_sample_rate = 48000,
            .container = .m4a,
            .settings = .{},
        });
        try tracker.update(48000 * 10, 10 * 24_000);

        const text = w.buffered();
        try std.testing.expect(std.mem.indexOf(u8, text, " 50.0%") != null);
        try std.testing.expect(std.mem.indexOf(u8, text, "00:10.0/00:20.0") != null);
        try std.testing.expect(std.mem.endsWith(u8, text, "\r"));
    }
}
