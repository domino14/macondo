//! Leaves by census (omgnums/DESIGN.md), the method of Andy Kurnia's
//! wolges as MAGPIE has it: a leave's value is the mean value of the full
//! racks holding it, a rack's value its best play's equity (score plus
//! the previous generation's leave) or its best exchange, less the mean
//! of every rack; each generation values the leaves against the one
//! before.
//!
//! MAGPIE values every rack on each board exactly, from the board's play
//! scores: the best score of a play using exactly each set of tiles,
//! found by listing every play the board has for any rack
//! (`PlayScores`). For equations that list takes hours a board, so
//! `generation` samples racks instead: dealt at random from the board's
//! unseen tiles, which picks racks as often as the pool can deal them,
//! each valued by `bestMoves` and counted toward every leave it holds.
//!
//! `PlayScores`' pool is the bag's tiles, each kind capped at a rack's
//! worth, so only tile sets the bag can deal are reached; a play's unknown
//! blank is recorded once whatever number it could be
//! (`Generator.generatePool`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const tiles = @import("tiles.zig");
const layout = @import("layout.zig");
const mv = @import("move.zig");
const movegen = @import("movegen.zig");
const autoplay = @import("autoplay.zig");
const leave = @import("leave.zig");
const Rack = tiles.Rack;

/// A set of at most a rack's tiles as a key: its kinds in order, 5 bits
/// each (the kind plus one, so no tile is 0).
pub fn key(set: *const Rack) u64 {
    var k: u64 = 0;
    for (set.*, 0..) |c, kind| for (0..c) |_| {
        k = (k << 5) | (kind + 1);
    };
    return k;
}

/// The bag's tiles, each kind capped at a rack's worth, with at most
/// `blanks` blanks.
pub fn pool(blanks: u8) Rack {
    var p: Rack = undefined;
    for (&p, tiles.distribution) |*c, n| c.* = @min(n, tiles.rack_size);
    p[tiles.blank_kind] = @min(p[tiles.blank_kind], blanks);
    return p;
}

pub const PlayScores = struct {
    gpa: Allocator,
    pool: Rack,
    /// The best score of each set of tiles played, by `key`.
    best: std.AutoHashMapUnmanaged(u64, i32) = .empty,
    /// Plays recorded, a set's repeats included.
    plays: u64 = 0,
    failed: bool = false,
    /// The most tiles a play places: a rack's worth, or fewer to measure.
    max_placed: u8 = tiles.rack_size,

    pub fn deinit(s: *PlayScores) void {
        s.best.deinit(s.gpa);
    }

    /// Every play on `board` from `pool`.
    pub fn of(gpa: Allocator, board: *const mv.Board, from: Rack) Allocator.Error!PlayScores {
        var s: PlayScores = .{ .gpa = gpa, .pool = from };
        errdefer s.deinit();
        for ([_]mv.Dir{ .across, .down }) |d| {
            for (0..layout.dim) |ln| try s.addLine(board, d, ln);
        }
        return s;
    }

    /// The plays whose main line is line `ln` in direction `d`.
    pub fn addLine(s: *PlayScores, board: *const mv.Board, d: mv.Dir, ln: usize) Allocator.Error!void {
        var out: std.ArrayList(mv.Move) = .empty;
        defer out.deinit(s.gpa);
        var g: movegen.Generator = .init(s.gpa, &layout.standard, board, &out);
        g.max_placed = s.max_placed;
        try g.generatePoolLine(s.pool, .{ .ctx = s, .record = record }, d, ln);
        if (s.failed) return error.OutOfMemory;
    }

    fn record(ctx: *anyopaque, left: *const Rack, score: i32) void {
        const s: *PlayScores = @ptrCast(@alignCast(ctx));
        s.plays += 1;
        var played: Rack = undefined;
        for (&played, s.pool, left.*) |*c, p, l| c.* = p - l;
        const e = s.best.getOrPut(s.gpa, key(&played)) catch {
            s.failed = true;
            return;
        };
        if (!e.found_existing or score > e.value_ptr.*) e.value_ptr.* = score;
    }

    /// The best score a play from `rack` can make: the best of the sets
    /// it holds. Slow (every subset); for tests.
    pub fn bestFor(s: *const PlayScores, rack: *const Rack) ?i32 {
        var sub: Rack = @splat(0);
        var best: ?i32 = null;
        subsets(s, rack, &sub, 0, &best);
        return best;
    }

    fn subsets(s: *const PlayScores, rack: *const Rack, sub: *Rack, k: usize, best: *?i32) void {
        if (k == tiles.num_kinds) {
            if (s.best.get(key(sub))) |v| {
                if (best.* == null or v > best.*.?) best.* = v;
            }
            return;
        }
        for (0..rack[k] + 1) |c| {
            sub[k] = @intCast(c);
            subsets(s, rack, sub, k + 1, best);
        }
        sub[k] = 0;
    }
};

/// The board of a self-play game once it holds at least `fill` tiles (or
/// its last board).
pub fn boardAt(g: *const autoplay.Game, fill: usize) mv.Board {
    var b = mv.empty_board;
    var spare: Rack = @splat(tiles.rack_size);
    var n: usize = 0;
    for (g.turns.items) |*t| {
        if (n >= fill) break;
        if (t.action != .play) continue;
        mv.apply(&t.move, &b, &spare);
        spare = @splat(tiles.rack_size);
        n += t.move.tiles_played;
    }
    return b;
}

pub const Options = struct {
    boards: u64,
    /// Racks dealt on each board.
    racks: u32 = 2000,
    /// Seeds the boards: board `i` comes from `seed` and `i` alone, so a
    /// generation is the same on any number of threads.
    seed: u64 = 1,
    threads: usize = 1,
    /// Each board is a self-play game stopped once it holds a number of
    /// tiles drawn from 0 to this.
    max_fill: u32 = 60,
    /// A leave dealt fewer times than this keeps its previous value.
    min_samples: u32 = 20,
};

pub const Progress = struct {
    ctx: *anyopaque,
    /// Boards done of the generation's; called under a lock.
    f: *const fn (ctx: *anyopaque, done: u64, total: u64) void,
};

pub const Stats = struct {
    /// The mean value of a rack, which every leave is measured from, in
    /// thousandths of a point.
    baseline: f64 = 0,
    /// Leaves valued this generation.
    valued: usize = 0,
    racks: u64 = 0,
};

/// One generation: leaves valued against `prev`'s, which self-play also
/// uses to make the boards. Stops early, with what it has, when `stop`
/// is set.
pub fn generation(
    gpa: Allocator,
    io: std.Io,
    opts: Options,
    prev: *const leave.Table,
    progress: ?Progress,
    stop: ?*const std.atomic.Value(bool),
    stats: *Stats,
) !leave.Table {
    var job: Job = .{ .gpa = gpa, .io = io, .opts = opts, .prev = prev, .progress = progress, .stop = stop };
    job.total = try .init(gpa);
    defer job.total.deinit(gpa);
    var group: std.Io.Group = .init;
    for (1..@max(1, @min(opts.threads, opts.boards))) |_| group.concurrent(io, Job.worker, .{&job}) catch break;
    Job.worker(&job);
    group.await(io) catch {};
    if (job.err) |e| return e;

    const next: leave.Table = .{ .values = try gpa.dupe(i32, prev.values), .fallback = prev.fallback };
    const empty = leave.rank(&@as(Rack, @splat(0))).?;
    const t = &job.total;
    stats.* = .{ .racks = t.count[empty] };
    if (t.count[empty] == 0) return next;
    stats.baseline = t.sum[empty] / @as(f64, @floatFromInt(t.count[empty]));
    for (next.values, t.sum, t.count) |*v, sum, n| {
        if (n < @max(1, opts.min_samples)) continue;
        v.* = @intFromFloat(@round(sum / @as(f64, @floatFromInt(n)) - stats.baseline));
        stats.valued += 1;
    }
    return next;
}

/// Each leave's sum of the values of the racks dealt holding it, and their
/// number.
const Sums = struct {
    sum: []f64,
    count: []u32,

    fn init(gpa: Allocator) Allocator.Error!Sums {
        const sum = try gpa.alloc(f64, leave.lattice_size);
        errdefer gpa.free(sum);
        const count = try gpa.alloc(u32, leave.lattice_size);
        @memset(sum, 0);
        @memset(count, 0);
        return .{ .sum = sum, .count = count };
    }

    fn deinit(s: *Sums, gpa: Allocator) void {
        gpa.free(s.sum);
        gpa.free(s.count);
    }
};

const Job = struct {
    gpa: Allocator,
    io: std.Io,
    opts: Options,
    prev: *const leave.Table,
    progress: ?Progress,
    stop: ?*const std.atomic.Value(bool),
    total: Sums = undefined,
    next: std.atomic.Value(u64) = .init(0),
    done: u64 = 0,
    mutex: std.Io.Mutex = .init,
    err: ?anyerror = null,

    fn worker(j: *Job) void {
        j.work() catch |e| {
            j.mutex.lockUncancelable(j.io);
            defer j.mutex.unlock(j.io);
            if (j.err == null) j.err = e;
        };
    }

    fn stopped(j: *const Job) bool {
        return if (j.stop) |s| s.load(.monotonic) else false;
    }

    fn work(j: *Job) !void {
        var mine: Sums = try .init(j.gpa);
        defer mine.deinit(j.gpa);
        while (!j.stopped()) {
            const i = j.next.fetchAdd(1, .monotonic);
            if (i >= j.opts.boards) break;
            try j.board(i, &mine);
            j.mutex.lockUncancelable(j.io);
            defer j.mutex.unlock(j.io);
            j.done += 1;
            if (j.progress) |p| p.f(p.ctx, j.done, j.opts.boards);
        }
        j.mutex.lockUncancelable(j.io);
        defer j.mutex.unlock(j.io);
        for (j.total.sum, j.total.count, mine.sum, mine.count) |*s, *n, ms, mn| {
            s.* += ms;
            n.* += mn;
        }
    }

    /// Board `i`: a self-play game stopped partway, and racks dealt from
    /// what's unseen there.
    fn board(j: *Job, i: u64, sums: *Sums) !void {
        var prng: std.Random.DefaultPrng = .init(mix(j.opts.seed ^ mix(i)));
        const r = prng.random();
        const fill = r.uintAtMost(u32, j.opts.max_fill);
        const bot: autoplay.Bot = .{ .table = j.prev, .weights = j.prev.fallback };
        var g: autoplay.Game = try .playBots(j.gpa, r.int(u64), .{ bot, bot });
        defer g.deinit();
        const b = boardAt(&g, fill);
        var unseen: [100]tiles.Kind = undefined;
        const n = unseenTiles(&b, &unseen);
        // A rack, and the opponent's and an exchange's worth in the bag.
        if (n < 2 * tiles.rack_size + 5) return;
        const lv: leave.Leave = .{ .table = j.prev };
        for (0..j.opts.racks) |_| {
            if (j.stopped()) return;
            var rack: Rack = @splat(0);
            for (0..tiles.rack_size) |d| {
                const k = d + r.uintLessThan(usize, n - d);
                std.mem.swap(tiles.Kind, &unseen[d], &unseen[k]);
                rack[unseen[d]] += 1;
            }
            var best: movegen.Best = .init(1, lv);
            try movegen.bestMoves(j.gpa, &layout.standard, &b, rack, &best);
            const v = rackValue(&rack, &lv, if (best.n > 0) best.items[0].equity else null);
            var it: Subsets = .init(&rack);
            while (it.next()) |sub| {
                const idx = leave.rank(sub) orelse continue;
                sums.sum[idx] += @floatFromInt(v);
                sums.count[idx] += 1;
            }
        }
    }
};

/// A rack's value: its best play's equity, or the best leave an exchange
/// keeps (any proper subset, the empty one worth 0), whichever is more.
pub fn rackValue(rack: *const Rack, lv: *const leave.Leave, best_play: ?i32) i32 {
    var v: i32 = 0;
    var it: Subsets = .init(rack);
    while (it.next()) |sub| {
        if (leave.rank(sub) == null) continue;
        v = @max(v, lv.value(sub));
    }
    return if (best_play) |p| @max(v, p) else v;
}

/// The sub-multisets of a rack, the empty one and the rack itself
/// included, each once.
pub const Subsets = struct {
    of: Rack,
    sub: Rack = @splat(0),
    kinds: [tiles.rack_size]tiles.Kind = undefined,
    n: usize = 0,
    started: bool = false,

    pub fn init(rack: *const Rack) Subsets {
        var s: Subsets = .{ .of = rack.* };
        for (rack.*, 0..) |c, k| if (c > 0) {
            s.kinds[s.n] = @intCast(k);
            s.n += 1;
        };
        return s;
    }

    /// An odometer over the kinds' counts.
    pub fn next(s: *Subsets) ?*const Rack {
        if (!s.started) {
            s.started = true;
            return &s.sub;
        }
        for (s.kinds[0..s.n]) |k| {
            if (s.sub[k] < s.of[k]) {
                s.sub[k] += 1;
                return &s.sub;
            }
            s.sub[k] = 0;
        }
        return null;
    }
};

/// The tiles not on the board, as kinds (a blank on the board is a blank,
/// a choice tile a choice tile).
pub fn unseenTiles(b: *const mv.Board, out: *[100]tiles.Kind) usize {
    var left = tiles.distribution;
    for (b) |q| if (q != tiles.empty) {
        left[tiles.kindOf(q)] -= 1;
    };
    var n: usize = 0;
    for (left, 0..) |c, k| for (0..c) |_| {
        out[n] = @intCast(k);
        n += 1;
    };
    return n;
}

fn mix(x: u64) u64 {
    var z = x +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

pub fn tilesOn(b: *const mv.Board) usize {
    var n: usize = 0;
    for (b) |q| n += @intFromBool(q != tiles.empty);
    return n;
}

const testing = std.testing;

test "a rack's subsets, each once" {
    const rack = try tiles.parseRack("112=");
    var it: Subsets = .init(&rack);
    var n: usize = 0;
    var keys: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer keys.deinit(testing.allocator);
    while (it.next()) |sub| {
        n += 1;
        for (sub, rack) |c, have| try testing.expect(c <= have);
        try keys.put(testing.allocator, key(sub), {});
    }
    // 3 counts of 1 (0-2), 2 of 2 and of = (0-1): 3 x 2 x 2.
    try testing.expectEqual(12, n);
    try testing.expectEqual(12, keys.count());
}

test "a generation values the leaves it deals often, the same on any threads" {
    var prev: leave.Table = try .init(testing.allocator);
    defer prev.deinit(testing.allocator);
    var tables: [2]leave.Table = undefined;
    for (&tables, [_]usize{ 1, 3 }) |*t, threads| {
        var st: Stats = .{};
        t.* = try generation(testing.allocator, testing.io, .{ .boards = 3, .racks = 30, .threads = threads, .min_samples = 5 }, &prev, null, null, &st);
        try testing.expect(st.valued > 0);
        try testing.expectEqual(90, st.racks);
        try testing.expect(st.baseline > 0);
    }
    defer for (&tables) |*t| t.deinit(testing.allocator);
    try testing.expectEqualSlices(i32, tables[0].values, tables[1].values);
    // The empty leave is the baseline.
    try testing.expectEqual(0, tables[0].values[0]);
}

test "a key is a set's kinds in order" {
    const a = try tiles.parseRack("12=");
    const b = try tiles.parseRack("=21");
    try testing.expectEqual(key(&a), key(&b));
    try testing.expect(key(&a) != key(&(try tiles.parseRack("12+"))));
    try testing.expectEqual(0, key(&(try tiles.parseRack(""))));
}

test "the play scores give each rack its best play" {
    // A self-play board and a pool with a blank, plays of up to 4 tiles
    // (a full rack's take hours), against the generator on random racks
    // dealt from that pool.
    var g: autoplay.Game = try .play(testing.allocator, 5);
    defer g.deinit();
    const board = boardAt(&g, 12);
    var s: PlayScores = .{ .gpa = testing.allocator, .pool = pool(1), .max_placed = 4 };
    defer s.deinit();
    for ([_]mv.Dir{ .across, .down }) |d| {
        for (0..layout.dim) |ln| try s.addLine(&board, d, ln);
    }
    try testing.expect(s.best.count() > 0);
    var prng: std.Random.DefaultPrng = .init(11);
    const r = prng.random();
    var bag: std.ArrayList(tiles.Kind) = .empty;
    defer bag.deinit(testing.allocator);
    for (s.pool, 0..) |n, k| for (0..n) |_| try bag.append(testing.allocator, @intCast(k));
    var out: std.ArrayList(mv.Move) = .empty;
    defer out.deinit(testing.allocator);
    for (0..40) |_| {
        r.shuffle(tiles.Kind, bag.items);
        var rack: Rack = @splat(0);
        for (bag.items[0..tiles.rack_size]) |k| rack[k] += 1;
        out.clearRetainingCapacity();
        var gen: movegen.Generator = .init(testing.allocator, &layout.standard, &board, &out);
        gen.max_placed = 4;
        try gen.generate(rack);
        var want: ?i32 = null;
        for (out.items) |m| {
            if (want == null or m.score > want.?) want = m.score;
        }
        try testing.expectEqual(want, s.bestFor(&rack));
    }
}
