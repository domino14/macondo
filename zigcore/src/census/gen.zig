//! Census leave generation: each generation values every leave exactly on
//! each of its boards (census.zig), from one table of play scores a board,
//! against the leaves of the generation before, and averages over the
//! boards.
//!
//! A full rack is valued the same way, with nothing left to draw: its mean
//! best equity over the boards whose pool can deal it, less the baseline
//! the leaves are measured from. That is the value of keeping every tile,
//! as a leave value is the value of keeping some; from the second
//! generation on, keeping the whole rack at the value the generation
//! before gave it is one of the plays a rack's best is taken over.
//!
//! The recipe is a comma-separated list of board counts, one a
//! generation; KxN is K generations of N boards. 3x256,2048 is the recipe
//! wolges measured best, and 4x256 a much faster one almost as good. Board
//! b is the same board in every generation, so later generations reuse
//! the play scores of earlier ones.
//!
//! Each board comes from a fresh game played greedily until the board
//! holds a target number of tiles, cycling through the fill levels from
//! two racks' worth of tiles to the most that still leaves a tile in the
//! bag. A game that ends first, or overshoots into an empty bag, is
//! replaced by another for the same target. A board's seed comes from the
//! run's seed and the board's number alone, so the result does not depend
//! on the thread count.
//!
//! Port of MAGPIE's census_gen.c (from wolges's census). The boards are
//! this engine's games, so they are not MAGPIE's for the same seed.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const tiles = @import("../data/tiles.zig");
const kwg_mod = @import("../data/kwg.zig");
const kwg_build = @import("../data/kwg_build.zig");
const movegen = @import("../movegen/movegen.zig");
const equity = @import("../equity/equity.zig");
const game_mod = @import("../game/game.zig");
const position = @import("../board/position.zig");
const move_mod = @import("../board/move.zig");
const lattice_mod = @import("lattice.zig");
const census = @import("census.zig");
const Lattice = lattice_mod.Lattice;
const AddTable = lattice_mod.AddTable;
const MachineLetter = tiles.MachineLetter;
const Move = move_mod.Move;

const rack_size = movegen.rack_tile_limit;
const max_letters = lattice_mod.max_letters;

/// A board slot plays this many games looking for one that stops in the
/// window before giving up.
const max_tries_per_board = 100_000;

pub const Error = Allocator.Error || error{ MalformedRecipe, UnsupportedGame, NoBoard, InvalidLattice, TooBig };

/// https://prng.di.unimi.it/splitmix64.c, as wolges's census_mix64.
pub fn mix64(v_in: u64) u64 {
    var v = v_in;
    v = (v ^ (v >> 30)) *% 0xbf58476d1ce4e5b9;
    v = (v ^ (v >> 27)) *% 0x94d049bb133111eb;
    return v ^ (v >> 31);
}

/// The board counts of a recipe ("3x256,2048"), one a generation; the
/// caller owns them.
pub fn parseRecipe(gpa: Allocator, recipe: []const u8) Error![]u64 {
    var counts: std.ArrayList(u64) = .empty;
    errdefer counts.deinit(gpa);
    var parts = std.mem.splitScalar(u8, recipe, ',');
    while (parts.next()) |part| {
        var gens: u64 = 1;
        var boards_text = part;
        if (std.mem.indexOfScalar(u8, part, 'x')) |x| {
            gens = std.fmt.parseInt(u64, part[0..x], 10) catch return error.MalformedRecipe;
            boards_text = part[x + 1 ..];
        }
        const boards = std.fmt.parseInt(u64, boards_text, 10) catch return error.MalformedRecipe;
        if (gens == 0 or boards == 0 or gens > 1000 or counts.items.len + gens > 1000) return error.MalformedRecipe;
        try counts.appendNTimes(gpa, boards, gens);
    }
    if (counts.items.len == 0) return error.MalformedRecipe;
    return counts.toOwnedSlice(gpa);
}

pub const Settings = struct {
    /// Board counts, one a generation (parseRecipe).
    boards: []const u64,
    seed: u64 = 0,
    threads: usize = 1,
    /// Play the boards greedily by score and start the first generation
    /// from leaves of zero, as wolges's recommended census does. Otherwise
    /// the boards are played by the position's leaves, and the first
    /// generation starts from them.
    null_start: bool = true,
};

/// What a generation found: each multiset's value (thousandths of a point,
/// unrounded) and whether any generation so far has valued it.
pub const Result = struct {
    exact: []const f64,
    ever_valued: []const bool,
    baseline: f64,
    valued: u32,
};

/// Called after each generation (index from 0); and after each board with
/// the boards done in the generation so far. Return false from `board` to
/// stop.
pub const Observer = struct {
    ctx: *anyopaque,
    generation: *const fn (ctx: *anyopaque, gen: usize, of: usize, boards: u64, r: *const Result) void,
    board: *const fn (ctx: *anyopaque, gen: usize, done: u64, of: u64) void,
};

/// A board's play scores, kept for later generations as their nonzero
/// entries only: most groups of tiles spell no word on a board.
const CacheEntry = struct {
    indexes: []u32 = &.{},
    values: []i32 = &.{},
    unseen: [max_letters]u8 = undefined,

    fn free(self: *CacheEntry, gpa: Allocator) void {
        gpa.free(self.indexes);
        gpa.free(self.values);
        self.* = .{};
    }
};

const Shared = struct {
    gpa: Allocator,
    io: Io,
    base: *const position.Position,
    settings: *const Settings,
    l: *const Lattice,
    add_table: *const AddTable,
    low_tiles: usize,
    high_tiles: usize,
    // This generation's.
    leave: []const i32,
    null_leave: bool,
    gen_boards: u64 = 0,
    gen_index: usize = 0,
    /// Boards made in earlier generations, whose play scores are cached.
    prior_max_boards: u64 = 0,
    /// Boards of this generation whose play scores later ones reuse.
    live_after: u64 = 0,
    cache: []CacheEntry,
    observer: ?Observer,

    mutex: Io.Mutex = .init,
    next_board: u64 = 0,
    completed: u64 = 0,
    failed: ?Error = null,
    stopped: bool = false,
    sum: []f64,
    count: []u32,
};

const Worker = struct {
    shared: *Shared,
    play_scores: []i32,
    rack_best: []i32,
    sums: []census.Sums,
    unseen: [max_letters]u8 = undefined,

    fn run(w: *Worker) void {
        const s = w.shared;
        while (true) {
            s.mutex.lockUncancelable(s.io);
            const stop = s.failed != null or s.stopped or s.next_board >= s.gen_boards;
            const b = s.next_board;
            s.next_board += 1;
            s.mutex.unlock(s.io);
            if (stop) return;
            w.valueBoard(b) catch |err| {
                s.mutex.lockUncancelable(s.io);
                defer s.mutex.unlock(s.io);
                if (s.failed == null) s.failed = err;
                return;
            };
        }
    }

    fn valueBoard(w: *Worker, board_index: u64) Error!void {
        const s = w.shared;
        const gpa = s.gpa;
        const l = s.l;
        const n = l.size();
        const reuse = board_index < s.prior_max_boards;
        const entry: ?*CacheEntry = if (s.cache.len > board_index and (reuse or board_index < s.live_after)) &s.cache[board_index] else null;
        if (reuse) {
            const e = entry.?;
            @memset(w.play_scores, 0);
            for (e.indexes, e.values) |i, v| w.play_scores[i] = v;
            w.unseen = e.unseen;
        } else {
            const window = s.high_tiles - s.low_tiles + 1;
            const target = s.low_tiles + @as(usize, @intCast(board_index % window));
            var g: game_mod.Game = undefined;
            var gen: movegen.Generator = .init(gpa, @constCast(&s.base.board), s.base.lexicon.kwg, s.base.dist);
            defer gen.deinit();
            if (!try playBoard(s.base, s.settings, s.high_tiles, &g, &gen, board_index, target)) return error.NoBoard;
            census.unseenTally(g.pos.dist, &g.pos.board, &w.unseen);
            // A word only raises an entry: anything can be exchanged away
            // for 0.
            @memset(w.play_scores, 0);
            gen.board = &g.pos.board;
            _ = census.buildPlayScores(&gen, l, w.unseen[0..l.num_letters], w.play_scores);
            if (entry) |e| {
                e.free(gpa);
                var nonzero: usize = 0;
                for (w.play_scores) |v| nonzero += @intFromBool(v != 0);
                e.indexes = try gpa.alloc(u32, nonzero);
                e.values = try gpa.alloc(i32, nonzero);
                var k: usize = 0;
                for (w.play_scores, 0..) |v, i| {
                    if (v == 0) continue;
                    e.indexes[k] = @intCast(i);
                    e.values[k] = v;
                    k += 1;
                }
                e.unseen = w.unseen;
            }
        }
        var pool: usize = 0;
        for (w.unseen[0..l.num_letters]) |c| pool += c;
        @memset(w.sums, .{});
        census.apportion(&.{
            .l = l,
            .add_table = s.add_table,
            .play_scores = w.play_scores,
            .leave = s.leave,
            .unseen = w.unseen[0..l.num_letters],
            .null_leave = s.null_leave,
            .superset_sum = pool >= census.superset_sum_pool_min,
        }, w.sums, w.rack_best);
        // The board's value of each leave, rounded to a thousandth, outside
        // the lock.
        for (w.sums) |*x| {
            if (x.den > 0) x.num = @round(x.num / x.den);
        }
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        for (w.sums[0..n], 0..) |x, i| {
            if (x.den > 0) {
                s.sum[i] += x.num;
                s.count[i] += 1;
            }
        }
        s.completed += 1;
        if (s.observer) |o| {
            o.board(o.ctx, s.gen_index, s.completed, s.gen_boards);
        }
    }
};

/// The seed of try `t` for board `b` of a run with seed `seed`, as the
/// game's 32 bytes: the 64-bit seed MAGPIE would use, then three more
/// mixed from it.
fn boardSeed(seed: u64, b: u64, t: u64) [32]u8 {
    const base = mix64(seed +% mix64(b));
    var v = if (t == 0) base else mix64(base +% t);
    var out: [32]u8 = undefined;
    for (0..4) |i| {
        std.mem.writeInt(u64, out[i * 8 ..][0..8], v, .little);
        v = mix64(v);
    }
    return out;
}

/// The window of board fills: two racks' worth of tiles to the most that
/// leaves a tile in the bag.
pub fn fillWindow(ld: *const tiles.LetterDistribution) struct { low: usize, high: usize } {
    return .{ .low = 2 * rack_size, .high = ld.total_tiles - 2 * rack_size - 1 };
}

/// Leaves in `g` board `board_index` of a census of `base` with
/// `settings` (the same in every generation). `gen` must be set up for
/// base's lexicon. Returns false if no game stops in the window.
pub fn boardFor(base: *const position.Position, settings: *const Settings, g: *game_mod.Game, gen: *movegen.Generator, board_index: u64) Allocator.Error!bool {
    const w = fillWindow(base.dist);
    const target = w.low + @as(usize, @intCast(board_index % (w.high - w.low + 1)));
    return playBoard(base, settings, w.high, g, gen, board_index, target);
}

/// Plays fresh games until one stops with between target and high_tiles
/// tiles on the board, left in `g`. Returns false if none does.
fn playBoard(base: *const position.Position, settings: *const Settings, high_tiles: usize, g: *game_mod.Game, gen: *movegen.Generator, board_index: u64, target: usize) Allocator.Error!bool {
    for (0..max_tries_per_board) |t| {
        g.* = .start(base, boardSeed(settings.seed, board_index, t), false);
        gen.board = &g.pos.board;
        while (g.playing) {
            const fill = g.pos.board.tiles_played;
            if (fill >= target) {
                if (fill <= high_tiles) return true;
                break;
            }
            if (settings.null_start) {
                const m = try bestByScore(g, gen);
                g.play(&m);
            } else {
                _ = try game_mod.playStaticTurn(g, gen);
            }
        }
    }
    return false;
}

/// The highest-scoring move (MAGPIE's MOVE_SORT_SCORE), ties broken as
/// MAGPIE breaks them.
fn bestByScore(g: *const game_mod.Game, gen: *movegen.Generator) Allocator.Error!Move {
    const ex = g.exchangeRules();
    gen.max_can_exchange = ex.max;
    var rack = g.pos.racks[g.on_turn];
    try gen.genAll(&rack, ex.allowed);
    var best = &gen.plays.items[0];
    for (gen.plays.items[1..]) |*m| {
        if (m.score > best.score or (m.score == best.score and equity.tiebreaksBetter(m, best))) best = m;
    }
    return best.*;
}

/// A census of `base`'s lexicon and letter distribution, its boards those
/// of games on base's board layout. With leaves (null_start false), base's
/// leaves start it. `observer` gets each generation's result.
pub fn run(gpa: Allocator, io: Io, base: *const position.Position, settings: *const Settings, observer: ?Observer) Error!void {
    if (base.lexicon.kwg.alpha) return error.UnsupportedGame;
    const ld = base.dist;
    const num_letters: usize = ld.size;
    var pool_tiles: usize = 0;
    for (ld.counts[0..num_letters]) |c| pool_tiles += @min(c, rack_size);
    if (num_letters > max_letters or pool_tiles > std.math.maxInt(u8)) return error.UnsupportedGame;
    // The window keeps a tile in the bag: below it the leaves aren't
    // consulted, and nothing is left to draw or exchange for.
    if (ld.total_tiles < 4 * rack_size + 1) return error.UnsupportedGame;
    const window = fillWindow(ld);
    const low_tiles = window.low;
    const high_tiles = window.high;
    if (!settings.null_start and base.leaves == null) return error.UnsupportedGame;

    var l: Lattice = try .init(gpa, num_letters, rack_size);
    defer l.deinit(gpa);
    const n = l.size();
    var at: AddTable = try .init(gpa, &l);
    defer at.deinit(gpa);

    const gens = settings.boards.len;
    // Which boards' play scores later generations reuse (wolges's
    // census_sheet_reuse_plan).
    const live_after = try gpa.alloc(u64, gens);
    defer gpa.free(live_after);
    @memset(live_after, 0);
    if (gens >= 2) {
        var gi = gens - 1;
        while (gi > 0) {
            gi -= 1;
            live_after[gi] = @max(settings.boards[gi + 1], live_after[gi + 1]);
        }
    }
    var cache_len: u64 = 0;
    var max_boards: u64 = 0;
    for (settings.boards, live_after) |b, la| {
        cache_len = @max(cache_len, @min(b, la));
        max_boards = @max(max_boards, b);
    }
    const cache = try gpa.alloc(CacheEntry, if (gens > 1) @intCast(cache_len) else 0);
    defer {
        for (cache) |*e| e.free(gpa);
        gpa.free(cache);
    }
    @memset(cache, .{});

    // The first generation's leaves: zero, or the position's.
    const leave = try gpa.alloc(i32, n);
    defer gpa.free(leave);
    if (settings.null_start) @memset(leave, 0) else lattice_mod.leavesFromKlv(&l, base.leaves.?, leave);
    // The leaves as the means found them, before the rounding the next
    // generation plays with: what the census writes.
    const exact = try gpa.alloc(f64, n);
    defer gpa.free(exact);
    for (exact, leave) |*e, v| e.* = @floatFromInt(v);
    const ever_valued = try gpa.alloc(bool, n);
    defer gpa.free(ever_valued);
    @memset(ever_valued, false);
    const sum = try gpa.alloc(f64, n);
    defer gpa.free(sum);
    const count = try gpa.alloc(u32, n);
    defer gpa.free(count);

    var shared: Shared = .{
        .gpa = gpa,
        .io = io,
        .base = base,
        .settings = settings,
        .l = &l,
        .add_table = &at,
        .low_tiles = low_tiles,
        .high_tiles = high_tiles,
        .leave = leave,
        .null_leave = true,
        .cache = cache,
        .observer = observer,
        .sum = sum,
        .count = count,
    };

    const threads: usize = @max(1, @min(settings.threads, max_boards));
    const workers = try gpa.alloc(Worker, threads);
    defer gpa.free(workers);
    var made: usize = 0;
    defer for (workers[0..made]) |*w| {
        gpa.free(w.play_scores);
        gpa.free(w.rack_best);
        gpa.free(w.sums);
    };
    for (workers) |*w| {
        const ps = try gpa.alloc(i32, n);
        errdefer gpa.free(ps);
        const rb = try gpa.alloc(i32, n);
        errdefer gpa.free(rb);
        w.* = .{ .shared = &shared, .play_scores = ps, .rack_best = rb, .sums = try gpa.alloc(census.Sums, n) };
        made += 1;
    }

    for (0..gens) |gi| {
        shared.null_leave = std.mem.allEqual(i32, leave, 0);
        shared.gen_boards = settings.boards[gi];
        shared.gen_index = gi;
        shared.live_after = live_after[gi];
        shared.next_board = 0;
        shared.completed = 0;
        @memset(sum, 0);
        @memset(count, 0);

        var group: Io.Group = .init;
        for (workers[1..]) |*w| group.concurrent(io, Worker.run, .{w}) catch break;
        workers[0].run();
        group.await(io) catch {};
        if (shared.failed) |err| return err;
        if (shared.completed < shared.gen_boards) return;
        shared.prior_max_boards = @max(shared.prior_max_boards, shared.gen_boards);

        // The empty leave's mean is the average best full-rack equity: the
        // baseline every leave is measured from. A leave this generation
        // didn't value keeps its value from the one before.
        const base_value: f64 = if (count[0] > 0) sum[0] / @as(f64, @floatFromInt(count[0])) else 0;
        var valued: u32 = 0;
        for (0..n) |i| {
            if (count[i] == 0) continue;
            ever_valued[i] = true;
            exact[i] = sum[i] / @as(f64, @floatFromInt(count[i])) - base_value;
            leave[i] = @intFromFloat(@round(exact[i]));
            valued += 1;
        }
        // Play scores no later generation reads.
        if (cache.len > 0) {
            for (cache[@min(live_after[gi], cache.len)..]) |*e| e.free(gpa);
        }
        if (observer) |o| o.generation(o.ctx, gi, gens, shared.gen_boards, &.{ .exact = exact, .ever_valued = ever_valued, .baseline = base_value, .valued = valued });
    }
}

/// The leaves of 1 to rack_size - 1 tiles that `r` valued, each within the
/// distribution, as KLV2 bytes: a KWG of the leaves and a value each (in
/// points, rounded to a thousandth). A leave never valued is left out, so
/// reads as 0. The caller owns the bytes.
pub fn klvBytes(gpa: Allocator, ld: *const tiles.LetterDistribution, r: *const Result) Error![]u8 {
    var l: Lattice = try .init(gpa, ld.size, rack_size);
    defer l.deinit(gpa);
    var words: kwg_build.WordList = .{};
    defer words.deinit(gpa);
    var values: std.ArrayList(f32) = .empty;
    defer values.deinit(gpa);
    var w: LeaveWalk = .{ .l = &l, .ld = ld };
    try w.walk(gpa, 0, 0, r, &words, &values);
    const nodes = try kwg_build.build(gpa, words.words(), .dawg_only);
    defer gpa.free(nodes);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try appendU32(gpa, &out, @intCast(nodes.len));
    for (nodes) |node| try appendU32(gpa, &out, node);
    try appendU32(gpa, &out, @intCast(values.items.len));
    for (values.items) |v| try appendU32(gpa, &out, @bitCast(v));
    return out.toOwnedSlice(gpa);
}

fn appendU32(gpa: Allocator, out: *std.ArrayList(u8), v: u32) Allocator.Error!void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    try out.appendSlice(gpa, &b);
}

/// Every leave of 1 to rack_size - 1 tiles in alphabetical order, as
/// MAGPIE's census_add_valued_leaves: a leave before the leaves it begins.
const LeaveWalk = struct {
    l: *const Lattice,
    ld: *const tiles.LetterDistribution,
    tally: [max_letters]u8 = @splat(0),
    word: [rack_size]MachineLetter = undefined,

    fn walk(self: *LeaveWalk, gpa: Allocator, len: usize, ml: usize, r: *const Result, words: *kwg_build.WordList, values: *std.ArrayList(f32)) Allocator.Error!void {
        if (len > 0) {
            const index = self.l.rank(self.tally[0..self.l.num_letters]);
            if (r.ever_valued[index]) {
                try words.append(gpa, self.word[0..len]);
                const thousandths: f64 = @round(r.exact[index]);
                try values.append(gpa, @floatCast(thousandths / 1000.0));
            }
        }
        if (len == rack_size - 1) return;
        for (ml..self.l.num_letters) |next| {
            if (self.tally[next] >= self.ld.counts[next]) continue;
            self.tally[next] += 1;
            self.word[len] = @intCast(next);
            try self.walk(gpa, len + 1, next, r, words, values);
            self.tally[next] -= 1;
        }
    }
};

/// The leaves of `klv_bytes` as MAGPIE's leave CSV: every leave of 1 to
/// rack_size - 1 tiles within the distribution, by length, then
/// alphabetically, with its value (0 for one the KLV doesn't hold).
pub fn csv(gpa: Allocator, ld: *const tiles.LetterDistribution, klv: *const kwg_mod.Klv, out: *std.Io.Writer) (Allocator.Error || std.Io.Writer.Error)!void {
    _ = gpa;
    var tally: [max_letters]u8 = @splat(0);
    var word: [rack_size]MachineLetter = undefined;
    for (1..rack_size) |len| try csvLength(ld, klv, out, len, 0, 0, &tally, &word);
}

fn csvLength(ld: *const tiles.LetterDistribution, klv: *const kwg_mod.Klv, out: *std.Io.Writer, len: usize, depth: usize, ml: usize, tally: *[max_letters]u8, word: *[rack_size]MachineLetter) std.Io.Writer.Error!void {
    if (depth == len) {
        for (word[0..len]) |t| try out.writeAll(ld.letters[t]);
        try out.print(",{d:.6}\n", .{klv.leaveValue(word[0..len])});
        return;
    }
    for (ml..ld.size) |next| {
        if (tally[next] >= ld.counts[next]) continue;
        tally[next] += 1;
        word[depth] = @intCast(next);
        try csvLength(ld, klv, out, len, depth + 1, next, tally, word);
        tally[next] -= 1;
    }
}

/// Mixes two leave tables leave by leave: `weight` of the second and the
/// rest of the first, rounded to a thousandth. A leave only one table
/// holds keeps that table's value. As KLV2 bytes; the caller owns them.
/// Port of MAGPIE's leave_blend.
pub fn blend(gpa: Allocator, first: *const kwg_mod.Klv, second: *const kwg_mod.Klv, weight: f64) (Allocator.Error || error{ TooBig, InvalidWeight })![]u8 {
    if (!(weight >= 0 and weight <= 1)) return error.InvalidWeight;
    var all: kwg_build.WordList = .{};
    defer all.deinit(gpa);
    for ([_]*const kwg_mod.Klv{ first, second }) |k| {
        var path: [max_letters]MachineLetter = undefined;
        try collectWords(gpa, k.kwg, k.kwg.dawgRoot(), &path, 0, &all);
    }
    var words = try all.sorted(gpa);
    defer words.deinit(gpa);
    const ws = words.words();
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    const nodes = try kwg_build.build(gpa, ws, .dawg_only);
    defer gpa.free(nodes);
    try appendU32(gpa, &out, @intCast(nodes.len));
    for (nodes) |node| try appendU32(gpa, &out, node);
    try appendU32(gpa, &out, @intCast(ws.len()));
    for (0..ws.len()) |i| {
        const w = ws.get(i);
        const a = lookup(first, w);
        const b = lookup(second, w);
        const v: i32 = if (a != null and b != null)
            @intFromFloat(@round((1.0 - weight) * @as(f64, @floatFromInt(a.?)) + weight * @as(f64, @floatFromInt(b.?))))
        else
            a orelse b.?;
        const f: f32 = @floatCast(@as(f64, @floatFromInt(v)) / 1000.0);
        try appendU32(gpa, &out, @bitCast(f));
    }
    return out.toOwnedSlice(gpa);
}

/// The leave's value in thousandths, if the table holds it.
fn lookup(k: *const kwg_mod.Klv, leave: []const MachineLetter) ?i32 {
    const idx = k.counts.wordIndex(k.kwg, k.kwg.dawgRoot(), leave);
    if (idx < 0 or idx >= k.values.len) return null;
    return lattice_mod.toThousandths(k.values[@intCast(idx)]);
}

fn collectWords(gpa: Allocator, k: kwg_mod.Kwg, start: u32, path: *[max_letters]MachineLetter, depth: usize, out: *kwg_build.WordList) Allocator.Error!void {
    if (start == 0) return;
    var i = start;
    while (true) : (i += 1) {
        path[depth] = k.tile(i);
        if (k.accepts(i)) try out.append(gpa, path[0 .. depth + 1]);
        if (k.arcIndex(i) != 0) try collectWords(gpa, k, k.arcIndex(i), path, depth + 1, out);
        if (k.isEnd(i)) return;
    }
}

// Tests ----------------------------------------------------------------------

const testing = std.testing;

test "recipes" {
    const gpa = testing.allocator;
    const r = try parseRecipe(gpa, "3x256,2048");
    defer gpa.free(r);
    try testing.expectEqualSlices(u64, &.{ 256, 256, 256, 2048 }, r);
    for ([_][]const u8{ "0x5", "3x", "2,,4", "4x2y", "", "5,0" }) |bad| {
        try testing.expectError(error.MalformedRecipe, parseRecipe(gpa, bad));
    }
}

test "mix64 is splitmix64's" {
    // The first outputs of splitmix64 seeded with 0 (its state advanced by
    // the golden gamma before each).
    try testing.expectEqual(0xe220a8397b1dcdaf, mix64(0x9e3779b97f4a7c15));
}

const data = @import("../data/data.zig");

/// A store serving the A/B lexicon (testdata/README.md) and nothing else.
const AbFiles = struct {
    var unused: u8 = 0;

    fn load(_: *anyopaque, gpa: Allocator, _: []const u8, rel: []const u8) data.LoadError![]align(4) u8 {
        const bytes: []const u8 = if (std.mem.eql(u8, rel, "lexica/gaddag/CSW21_ab.kwg"))
            @embedFile("testdata/CSW21_ab.kwg")
        else if (std.mem.eql(u8, rel, "letterdistributions/english_ab"))
            @embedFile("testdata/english_ab")
        else
            return error.FileNotFound;
        const out = try gpa.alignedAlloc(u8, .of(u32), bytes.len);
        @memcpy(out, bytes);
        return out;
    }

    fn store() data.Store {
        return .init(testing.allocator, .{ .ctx = &unused, .loadFn = load });
    }
};

const empty_ab = "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex CSW21_ab; ld english_ab;";

/// Keeps each generation's leaves.
const Kept = struct {
    gpa: Allocator,
    gens: std.ArrayList([]f64) = .empty,
    valued: []bool = &.{},
    baseline: f64 = 0,

    fn deinit(self: *Kept) void {
        for (self.gens.items) |g| self.gpa.free(g);
        self.gens.deinit(self.gpa);
        self.gpa.free(self.valued);
    }

    fn generation(ctx: *anyopaque, _: usize, _: usize, _: u64, r: *const Result) void {
        const self: *Kept = @ptrCast(@alignCast(ctx));
        self.gens.append(self.gpa, self.gpa.dupe(f64, r.exact) catch @panic("oom")) catch @panic("oom");
        self.gpa.free(self.valued);
        self.valued = self.gpa.dupe(bool, r.ever_valued) catch @panic("oom");
        self.baseline = r.baseline;
    }

    fn board(_: *anyopaque, _: usize, _: u64, _: u64) void {}

    fn observer(self: *Kept) Observer {
        return .{ .ctx = self, .generation = generation, .board = board };
    }

    fn last(self: *const Kept) Result {
        return .{ .exact = self.gens.items[self.gens.items.len - 1], .ever_valued = self.valued, .baseline = self.baseline, .valued = 0 };
    }
};

test "a census is the same on any number of threads" {
    // MAGPIE's test_census_command: 72 boards a generation cover each fill
    // level of the window once.
    const gpa = testing.allocator;
    var store = AbFiles.store();
    defer store.deinit();
    var pos: position.Position = undefined;
    try pos.fromCgp(empty_ab, &store, "");
    const boards = try parseRecipe(gpa, "2x72,80");
    defer gpa.free(boards);
    var one: Kept = .{ .gpa = gpa };
    defer one.deinit();
    var three: Kept = .{ .gpa = gpa };
    defer three.deinit();
    try run(gpa, testing.io, &pos, &.{ .boards = boards, .seed = 3, .threads = 1 }, one.observer());
    try run(gpa, testing.io, &pos, &.{ .boards = boards, .seed = 3, .threads = 3 }, three.observer());
    try testing.expectEqual(3, one.gens.items.len);
    for (one.gens.items, three.gens.items) |a, b| try testing.expectEqualSlices(f64, a, b);
    // Some leaves are worth something, and a generation changes them.
    var nonzero = false;
    for (one.gens.items[2]) |v| nonzero = nonzero or @abs(v) >= 1;
    try testing.expect(nonzero);
    try testing.expect(!std.mem.eql(f64, one.gens.items[0], one.gens.items[2]));

    // Written and read back: the leaves of 1 to 6 tiles of A and B, 27 of
    // them, each its value to the thousandth.
    const r = one.last();
    const bytes = try klvBytes(gpa, pos.dist, &r);
    defer gpa.free(bytes);
    const aligned = try gpa.alignedAlloc(u8, .of(u32), bytes.len);
    defer gpa.free(aligned);
    @memcpy(aligned, bytes);
    var klv: kwg_mod.Klv = try .init(gpa, aligned);
    defer klv.deinit(gpa);
    try testing.expectEqual(27, klv.values.len);
    var l: Lattice = try .init(gpa, pos.dist.size, rack_size);
    defer l.deinit(gpa);
    var t: [max_letters]u8 = @splat(0);
    var word: [rack_size]MachineLetter = undefined;
    for (1..rack_size) |len| {
        for (0..len + 1) |as| {
            t[1] = @intCast(as);
            t[2] = @intCast(len - as);
            for (0..len) |i| word[i] = if (i < as) 1 else 2;
            const want = @round(r.exact[l.rank(t[0..3])]) / 1000.0;
            try testing.expectApproxEqAbs(want, klv.leaveValue(word[0..len]), 1e-6);
        }
    }

    // A blend is the weighted mean, to the thousandth.
    const first_bytes = try klvBytes(gpa, pos.dist, &.{ .exact = one.gens.items[0], .ever_valued = one.valued, .baseline = 0, .valued = 0 });
    defer gpa.free(first_bytes);
    const first_aligned = try gpa.alignedAlloc(u8, .of(u32), first_bytes.len);
    defer gpa.free(first_aligned);
    @memcpy(first_aligned, first_bytes);
    var first: kwg_mod.Klv = try .init(gpa, first_aligned);
    defer first.deinit(gpa);
    const mixed = try blend(gpa, &klv, &first, 0.25);
    defer gpa.free(mixed);
    const mixed_aligned = try gpa.alignedAlloc(u8, .of(u32), mixed.len);
    defer gpa.free(mixed_aligned);
    @memcpy(mixed_aligned, mixed);
    var blended: kwg_mod.Klv = try .init(gpa, mixed_aligned);
    defer blended.deinit(gpa);
    for (1..rack_size) |len| {
        for (0..len + 1) |as| {
            for (0..len) |i| word[i] = if (i < as) 1 else 2;
            const want = 0.75 * klv.leaveValue(word[0..len]) + 0.25 * first.leaveValue(word[0..len]);
            try testing.expectApproxEqAbs(want, blended.leaveValue(word[0..len]), 0.0011);
        }
    }
    try testing.expectError(error.InvalidWeight, blend(gpa, &klv, &first, 1.5));
}

test "a one-board census values each rack at its best score less the baseline" {
    // MAGPIE's test_rack_values_match_movegen_ab: every rack of the A/B
    // lexicon, to the thousandth, against the move generator on the board.
    const gpa = testing.allocator;
    var store = AbFiles.store();
    defer store.deinit();
    var pos: position.Position = undefined;
    try pos.fromCgp(empty_ab, &store, "");
    var l: Lattice = try .init(gpa, pos.dist.size, rack_size);
    defer l.deinit(gpa);
    for (5..9) |seed| {
        const settings: Settings = .{ .boards = &.{1}, .seed = seed, .threads = 2 };
        var kept: Kept = .{ .gpa = gpa };
        defer kept.deinit();
        try run(gpa, testing.io, &pos, &settings, kept.observer());
        var g: game_mod.Game = undefined;
        var gen: movegen.Generator = .init(gpa, @constCast(&pos.board), pos.lexicon.kwg, pos.dist);
        defer gen.deinit();
        try testing.expect(try boardFor(&pos, &settings, &g, &gen, 0));
        var unseen: [max_letters]u8 = undefined;
        census.unseenTally(pos.dist, &g.pos.board, &unseen);
        var best: [rack_size + 1]i32 = undefined;
        var weighted: f64 = 0;
        var weights: f64 = 0;
        for (0..rack_size + 1) |as| {
            var rack: tiles.Rack = .{};
            for (0..rack_size) |i| rack.add(if (i < as) 1 else 2);
            try gen.genAll(&rack, false);
            var top: i32 = 0;
            for (gen.plays.items) |m| {
                if (m.kind == .play) top = @max(top, m.score);
            }
            best[as] = 1000 * top;
            var w: f64 = 1;
            for (0..as) |c| w *= @as(f64, @floatFromInt(unseen[1] - c)) / @as(f64, @floatFromInt(c + 1));
            for (0..rack_size - as) |c| w *= @as(f64, @floatFromInt(unseen[2] - c)) / @as(f64, @floatFromInt(c + 1));
            weighted += w * @as(f64, @floatFromInt(best[as]));
            weights += w;
        }
        const baseline = @round(weighted / weights);
        var differ = false;
        var t: [max_letters]u8 = @splat(0);
        for (0..rack_size + 1) |as| {
            t[1] = @intCast(as);
            t[2] = @intCast(rack_size - as);
            const index = l.rank(t[0..3]);
            try testing.expect(kept.valued[index]);
            try testing.expectApproxEqAbs(@as(f64, @floatFromInt(best[as])) - baseline, kept.gens.items[0][index], 1.0);
            differ = differ or best[as] != best[0];
        }
        // A board on which every rack scores the same would check nothing.
        try testing.expect(differ);
    }
}

const testdata = @import("../testing/testdata.zig");

test "a one-board census of CSW21 values each rack the board can deal" {
    // MAGPIE's test_rack_values_match_movegen_csw: the baseline is the same
    // for every rack of a board, so two racks' values differ by what their
    // best scores differ by; every rack the board's unseen tiles can deal
    // is valued, and no other.
    const gpa = testing.allocator;
    var store = testdata.store();
    defer store.deinit();
    var pos = try testdata.position(&store, "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex CSW21;");
    const settings: Settings = .{ .boards = &.{1}, .seed = 11, .threads = 4 };
    var kept: Kept = .{ .gpa = gpa };
    defer kept.deinit();
    try run(gpa, testing.io, &pos, &settings, kept.observer());
    const values = kept.gens.items[0];
    var g: game_mod.Game = undefined;
    var gen: movegen.Generator = .init(gpa, &pos.board, pos.lexicon.kwg, pos.dist);
    defer gen.deinit();
    try testing.expect(try boardFor(&pos, &settings, &g, &gen, 0));
    const nl = pos.dist.size;
    var unseen: [max_letters]u8 = undefined;
    census.unseenTally(pos.dist, &g.pos.board, &unseen);

    var l: Lattice = try .init(gpa, nl, rack_size);
    defer l.deinit(gpa);
    // The multisets of rack_size tiles within the unseen tally, letter by
    // letter.
    var ways: [rack_size + 1]u64 = @splat(0);
    ways[0] = 1;
    for (0..nl) |ml| {
        var t: usize = rack_size;
        while (t >= 1) : (t -= 1) {
            for (1..@min(unseen[ml], t) + 1) |c| ways[t] += ways[t - c];
        }
    }
    var valued: u64 = 0;
    for (kept.valued[l.fullRackStart()..]) |v| valued += @intFromBool(v);
    try testing.expectEqual(ways[rack_size], valued);

    var pool: std.ArrayList(MachineLetter) = .empty;
    defer pool.deinit(gpa);
    for (0..nl) |ml| try pool.appendNTimes(gpa, @intCast(ml), unseen[ml]);
    var prng: std.Random.DefaultPrng = .init(17);
    var first_best: i32 = 0;
    var first_value: f64 = 0;
    var differing: usize = 0;
    for (0..300) |i| {
        prng.random().shuffle(MachineLetter, pool.items);
        var rack: tiles.Rack = .fromLetters(pool.items[0..rack_size]);
        const index = l.rank(rack.counts[0..nl]);
        try gen.genAll(&rack, false);
        var top: i32 = 0;
        for (gen.plays.items) |m| {
            if (m.kind == .play) top = @max(top, m.score);
        }
        const best = 1000 * top;
        try testing.expect(kept.valued[index]);
        if (i == 0) {
            first_best = best;
            first_value = values[index];
        }
        try testing.expectApproxEqAbs(@as(f64, @floatFromInt(best - first_best)), values[index] - first_value, 1e-6);
        differing += @intFromBool(best != first_best);
    }
    try testing.expect(differing > 200);
}
