//! Zero-allocation fork-join worker pool for multichannel `libpomaac` encoding.
//!
//! Spawns up to `max_workers - 1` persistent helper threads once during
//! `Encoder.init` and uses adaptive spin-then-futex synchronization so
//! intra-frame phases wake with sub-microsecond latency while idle pools park
//! at zero CPU.

const std = @import("std");
const builtin = @import("builtin");

pub const max_workers: usize = 8;

/// Adaptive spin window (~80-150 us on modern x86_64/ARM64) before parking on
/// the OS futex so back-to-back phases across an active AAC frame (including
/// sequential rate-allocation / bitstream serialization gaps) avoid kernel wakes.
const spin_iters: u32 = 4000;

/// Returns a handle to Zig 0.17.1's stateless OS futex implementation.
/// Note: relies on `std.Io.Threaded.futexWaitUncancelable`/`futexWake` ignoring
/// `userdata` and invoking `Thread.futex*` directly; re-verify on Zig upgrades.
fn futexIo() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

const TaskFn = *const fn (ctx: *anyopaque, index: usize, worker_id: usize) void;

fn noopTask(_: *anyopaque, _: usize, _: usize) void {}

pub const ChannelPool = struct {
    // Dispatch cache line (written by main thread before bumping `generation`).
    generation: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
    shutdown: std.atomic.Value(bool) = .init(false),
    task_count: u32 = 0,
    task_fn: TaskFn = &noopTask,
    task_ctx: *anyopaque = undefined,

    // Parked-worker counter on its own line so worker park/unpark doesn't dirty dispatch metadata.
    parked: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),

    // Work-stealing counter (contended by all workers during a phase).
    next_item: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),

    // Completion cache line (mutated once per worker at phase end; spun on by main).
    active_workers: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
    main_waiting: std.atomic.Value(u32) = .init(0),

    // Immutable after `create()`.
    num_helpers: usize = 0,
    helpers: [max_workers - 1]?std.Thread = @splat(null),

    /// Creates a heap-pinned pool with `total_threads` workers (1 main + `total_threads - 1`
    /// spawned helper threads, clamped to `1..max_workers`). Returns `null` when only 1
    /// thread is needed or when building in single-threaded mode.
    pub fn create(allocator: std.mem.Allocator, total_threads: usize) std.mem.Allocator.Error!?*ChannelPool {
        if (builtin.single_threaded or total_threads <= 1) return null;

        const target_helpers: usize = @min(total_threads, max_workers) - 1;
        const pool = try allocator.create(ChannelPool);
        pool.* = .{};

        var spawned: usize = 0;
        for (0..target_helpers) |i| {
            const worker_id = i + 1;
            const thr = std.Thread.spawn(.{}, workerMain, .{ pool, worker_id }) catch break;
            pool.helpers[spawned] = thr;
            spawned += 1;
        }
        pool.num_helpers = spawned;

        if (spawned == 0) {
            allocator.destroy(pool);
            return null;
        }
        return pool;
    }

    /// Gracefully wakes and joins every helper thread, then frees the pool.
    pub fn destroy(self: *ChannelPool, allocator: std.mem.Allocator) void {
        self.shutdown.store(true, .release);
        _ = self.generation.fetchAdd(1, .seq_cst);
        futexIo().futexWake(u32, &self.generation.raw, std.math.maxInt(u32));

        for (self.helpers[0..self.num_helpers]) |maybe_thr| {
            if (maybe_thr) |thr| thr.join();
        }
        allocator.destroy(self);
    }

    /// Total number of concurrent execution slots (`0` = caller, `1..num_helpers` = helpers).
    pub inline fn workerCount(self: *const ChannelPool) usize {
        return self.num_helpers + 1;
    }

    /// Runs `func(ctx, index, worker_id)` for every `index` in `0..count` across the
    /// calling thread (`worker_id == 0`) and spawned helpers (`worker_id >= 1`),
    /// blocking until all items complete. Zero heap allocations.
    ///
    /// Strictly single-caller and non-reentrant: callers must not invoke `parallelFor`
    /// concurrently from multiple threads or nested inside `func`.
    pub fn parallelFor(
        self: *ChannelPool,
        count: usize,
        ctx: anytype,
        comptime func: fn (@TypeOf(ctx), usize, usize) void,
    ) void {
        const CtxPtr = @TypeOf(ctx);
        comptime {
            const info = @typeInfo(CtxPtr);
            if (info != .pointer or info.pointer.size != .one) {
                @compileError("ChannelPool.parallelFor requires `ctx` to be a single-item pointer (*T or *const T)");
            }
        }
        if (count == 0) return;
        if (count == 1 or self.num_helpers == 0) {
            for (0..count) |i| func(ctx, i, 0);
            return;
        }

        const Wrapper = struct {
            fn call(raw: *anyopaque, idx: usize, wid: usize) void {
                const typed: CtxPtr = @ptrCast(@alignCast(raw));
                func(typed, idx, wid);
            }
        };

        // Leave headroom for up to `max_workers` overshoot `fetchAdd` increments past `count`.
        std.debug.assert(count <= std.math.maxInt(u32) - max_workers);
        self.task_count = @intCast(count);
        self.task_fn = &Wrapper.call;
        self.task_ctx = @ptrCast(@constCast(ctx));
        self.next_item.store(0, .monotonic);
        self.active_workers.store(@intCast(self.num_helpers), .monotonic);

        // Publish task payload and wake any parked helpers (seq_cst pairs with helper parked+gen check).
        _ = self.generation.fetchAdd(1, .seq_cst);
        if (self.parked.load(.seq_cst) > 0) {
            futexIo().futexWake(u32, &self.generation.raw, std.math.maxInt(u32));
        }

        // Calling thread participates as `worker_id = 0`.
        while (true) {
            const idx = self.next_item.fetchAdd(1, .monotonic);
            if (idx >= count) break;
            func(ctx, idx, 0);
        }

        // Wait until all helpers have exited the current generation's work loop.
        var rem = self.active_workers.load(.acquire);
        if (rem != 0) {
            var spins: u32 = 0;
            while (spins < spin_iters and rem != 0) : (spins += 1) {
                std.atomic.spinLoopHint();
                rem = self.active_workers.load(.acquire);
            }
            const io = futexIo();
            while (rem != 0) {
                self.main_waiting.store(1, .seq_cst);
                rem = self.active_workers.load(.seq_cst);
                if (rem != 0) {
                    io.futexWaitUncancelable(u32, &self.active_workers.raw, rem);
                    rem = self.active_workers.load(.acquire);
                }
                self.main_waiting.store(0, .release);
            }
        }
    }

    fn workerMain(self: *ChannelPool, worker_id: usize) void {
        const io = futexIo();
        var seen_gen: u32 = 0;

        while (true) {
            var cur_gen = self.generation.load(.acquire);
            if (cur_gen == seen_gen) {
                var spins: u32 = 0;
                while (spins < spin_iters) : (spins += 1) {
                    std.atomic.spinLoopHint();
                    cur_gen = self.generation.load(.acquire);
                    if (cur_gen != seen_gen) break;
                }
            }

            while (cur_gen == seen_gen) {
                _ = self.parked.fetchAdd(1, .seq_cst);
                cur_gen = self.generation.load(.seq_cst);
                if (cur_gen == seen_gen) {
                    io.futexWaitUncancelable(u32, &self.generation.raw, seen_gen);
                    cur_gen = self.generation.load(.acquire);
                }
                _ = self.parked.fetchSub(1, .release);
            }

            seen_gen = cur_gen;
            if (self.shutdown.load(.acquire)) return;

            const count = self.task_count;
            const fn_ptr = self.task_fn;
            const ctx_ptr = self.task_ctx;
            while (true) {
                const idx = self.next_item.fetchAdd(1, .monotonic);
                if (idx >= count) break;
                fn_ptr(ctx_ptr, idx, worker_id);
            }

            if (self.active_workers.fetchSub(1, .seq_cst) == 1) {
                if (self.main_waiting.load(.seq_cst) != 0) {
                    io.futexWake(u32, &self.active_workers.raw, 1);
                }
            }
        }
    }
};

/// Resolves the target thread count for an encoder instance given user `threads_opt`
/// (`0` = auto, `1` = single-threaded, `2..` = explicit) and channel geometry.
pub fn resolveThreadCount(threads_opt: u8, channels: u8, non_lfe_channels: u8) usize {
    if (builtin.single_threaded or channels <= 1) return 1;
    if (threads_opt == 1) return 1;
    if (threads_opt >= 2) {
        return @min(@as(usize, threads_opt), @min(@as(usize, channels), max_workers));
    }
    // Auto mode (`0`): stay single-threaded for mono/stereo/3.0 where per-phase work is
    // too small to justify thread sync; parallelize 4+ non-LFE channels (4.0/5.0/5.1/6.1/7.1).
    if (non_lfe_channels < 4) return 1;
    const cpu_count = std.Thread.getCpuCount() catch 1;
    if (cpu_count <= 1) return 1;
    return @min(@as(usize, non_lfe_channels), @min(cpu_count, max_workers));
}

test "ChannelPool executes repeated parallelFor batches deterministically with zero hot-path allocations" {
    const alloc = std.testing.allocator;
    const maybe_pool = try ChannelPool.create(alloc, 4);
    if (maybe_pool == null) return; // single-threaded build
    const pool = maybe_pool.?;
    defer pool.destroy(alloc);

    const Ctx = struct {
        out: [8]u64 = @splat(0),
        worker_seen: [8]usize = @splat(0),
        round: u64 = 0,

        fn run(self: *@This(), idx: usize, wid: usize) void {
            self.out[idx] += (idx + 1) * (self.round + 1);
            self.worker_seen[idx] = wid;
        }
    };

    var ctx: Ctx = .{};
    for (0..200) |r| {
        ctx.round = r;
        pool.parallelFor(8, &ctx, Ctx.run);
        for (ctx.worker_seen) |wid| {
            try std.testing.expect(wid < pool.workerCount());
        }
    }

    // Sum of (r + 1) for r in 0..200 is 200 * 201 / 2 = 20100.
    for (0..8) |i| {
        try std.testing.expectEqual(@as(u64, (i + 1) * 20100), ctx.out[i]);
    }

    // Edge cases: count == 0, count == 1, count < workerCount(), and wake after futex park.
    ctx.round = 0;
    pool.parallelFor(0, &ctx, Ctx.run);
    try std.testing.expectEqual(@as(u64, 20100), ctx.out[0]);

    pool.parallelFor(1, &ctx, Ctx.run);
    try std.testing.expectEqual(@as(u64, 20101), ctx.out[0]);
    try std.testing.expectEqual(@as(usize, 0), ctx.worker_seen[0]);

    pool.parallelFor(2, &ctx, Ctx.run);
    try std.testing.expectEqual(@as(u64, 20102), ctx.out[0]);
    try std.testing.expectEqual(@as(u64, 2 * 20100 + 2), ctx.out[1]);

    // Pause long enough for helpers to exhaust `spin_iters` and park on the OS futex, then wake cleanly.
    std.Io.sleep(std.testing.io, .fromMilliseconds(5), .awake) catch {};
    pool.parallelFor(8, &ctx, Ctx.run);
    try std.testing.expectEqual(@as(u64, 20103), ctx.out[0]);
    try std.testing.expectEqual(@as(u64, 8 * 20100 + 8), ctx.out[7]);
}

test "resolveThreadCount keeps 1..3 non-LFE channels single-threaded in auto mode and honors explicit counts" {
    try std.testing.expectEqual(@as(usize, 1), resolveThreadCount(0, 1, 1));
    try std.testing.expectEqual(@as(usize, 1), resolveThreadCount(0, 2, 2));
    try std.testing.expectEqual(@as(usize, 1), resolveThreadCount(0, 3, 3));
    try std.testing.expectEqual(@as(usize, 1), resolveThreadCount(1, 6, 5));
    try std.testing.expectEqual(@as(usize, 1), resolveThreadCount(4, 1, 1));
    if (!builtin.single_threaded) {
        try std.testing.expectEqual(@as(usize, 2), resolveThreadCount(2, 2, 2));
        try std.testing.expectEqual(@as(usize, 6), resolveThreadCount(16, 6, 5));
    }
}
