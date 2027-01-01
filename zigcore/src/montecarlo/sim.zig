//! Monte Carlo simulation: each candidate play is played, then the game is
//! rolled out a few plies with best static plays against a random opponent
//! rack, and the plays are ranked by how often the rollouts win. Port of
//! Macondo's montecarlo.Simmer, drawing the same tiles from the same seed
//! so that a single-threaded sim gives exactly the Go engine's statistics.
//!
//! Two ways to run: plain, every play rolled out once an iteration until
//! stopped (or a number of iterations), and best-arm identification (BAI),
//! which picks the plays to roll out and stops when the best is told apart.
//! Both run on any number of workers, each with its own game copies,
//! generator and random source, run as a std.Io group. A best-arm run gives
//! the same result on any number of workers; a plain run on one worker
//! gives exactly Go's single-threaded statistics, and on several workers
//! Go's statistics in distribution. Not with endgame leaves: their
//! searches share a transposition table (kept from sim to sim), and a
//! search for who wins finds the final spread's size, and gives up at
//! leaf_node_limit, depending on what the table already holds; so the
//! leaves' spreads, and the results, depend on the order the workers
//! searched in and on what was searched before.
//!
//! The opponent's racks can come from a read of their last play
//! (setPosterior). In a position with at most leaf_max_bag tiles in the
//! bag, a rollout that empties it stops there and searches the endgame
//! (endgame leaves); from any other position the rollouts play to the
//! end with static moves. A play that empties the bag can instead be
//! scored by every endgame it can lead to, searched after a first round
//! of rollouts if it is still in the running (leaf_enum,
//! enum_contention_z, splits.zig). Go's other stopping rules are not
//! ported.

const std = @import("std");
const atomic64 = @import("../atomic.zig");
const Allocator = std.mem.Allocator;
const tiles = @import("../data/tiles.zig");
const game_mod = @import("../game/game.zig");
const movegen = @import("../movegen/movegen.zig");
const carry_mod = @import("../movegen/carry.zig");
const cross_set = @import("../board/cross_set.zig");
const bai = @import("bai.zig");
const Move = @import("../board/move.zig").Move;
const endgame = @import("../endgame/endgame.zig");
const ttable = @import("../endgame/ttable.zig");
const zobrist_mod = @import("../endgame/zobrist.zig");
const summary_mod = @import("summary.zig");
const rollout_log = @import("rollout_log.zig");
const splits_mod = @import("splits.zig");
const Game = game_mod.Game;
const Position = @import("../board/position.zig").Position;
const Rng = game_mod.Rng;
const MachineLetter = tiles.MachineLetter;

/// Running mean and variance by Welford's algorithm, updated in the same
/// order of operations as Go's stats.Statistic so that the results are
/// the same to the last bit.
pub const Stat = struct {
    n: u64 = 0,
    old_m: f64 = 0,
    new_m: f64 = 0,
    old_s: f64 = 0,
    new_s: f64 = 0,

    pub fn push(self: *Stat, v: f64) void {
        self.n += 1;
        if (self.n == 1) {
            self.old_m = v;
            self.new_m = v;
            self.old_s = 0;
        } else {
            self.new_m = self.old_m + (v - self.old_m) / @as(f64, @floatFromInt(self.n));
            self.new_s = self.old_s + (v - self.old_m) * (v - self.new_m);
            self.old_m = self.new_m;
            self.old_s = self.new_s;
        }
    }

    pub fn mean(self: *const Stat) f64 {
        return if (self.n > 0) self.new_m else 0;
    }

    pub fn variance(self: *const Stat) f64 {
        if (self.n <= 1) return 0;
        return self.new_s / @as(f64, @floatFromInt(self.n - 1));
    }

    pub fn stdErr(self: *const Stat) f64 {
        return @sqrt(self.variance() / @as(f64, @floatFromInt(self.n)));
    }

    /// Adds the values `o` was made of (Chan et al.'s pairwise update).
    /// Into an empty statistic it is a copy, so a merge of one is exact.
    pub fn merge(self: *Stat, o: *const Stat) void {
        if (o.n == 0) return;
        if (self.n == 0) {
            self.* = o.*;
            return;
        }
        const na: f64 = @floatFromInt(self.n);
        const nb: f64 = @floatFromInt(o.n);
        const n = na + nb;
        const delta = o.new_m - self.new_m;
        const m = self.new_m + delta * nb / n;
        const s2 = self.new_s + o.new_s + delta * delta * na * nb / n;
        self.n += o.n;
        self.old_m = m;
        self.new_m = m;
        self.old_s = s2;
        self.new_s = s2;
    }
};

/// Spreads beyond this are looked up as this (equity.MaxRepresentedWinSpread).
pub const max_win_spread = 300;
/// Tiles unseen beyond this are looked up as this.
pub const max_win_unseen = 93;

/// The chance of winning by spread (from +300 down to -300) and tiles
/// unseen (0 to 93), for the player who just moved: winpct.csv.
pub const WinTable = struct {
    rows: [2 * max_win_spread + 1][max_win_unseen + 1]f32,

    pub const Error = error{InvalidData};

    /// Parses winpct.csv: a header row, then one row per spread with the
    /// spread first. Rows are taken in order (the spread column is not
    /// read), as Go's loader does.
    pub fn parse(self: *WinTable, text: []const u8) Error!void {
        self.rows = @splat(@splat(0));
        var lines = std.mem.splitScalar(u8, text, '\n');
        _ = lines.next() orelse return error.InvalidData;
        var r: usize = 0;
        while (lines.next()) |line_raw| {
            const line = std.mem.trimEnd(u8, line_raw, "\r");
            if (line.len == 0) continue;
            if (r >= self.rows.len) return error.InvalidData;
            var fields = std.mem.splitScalar(u8, line, ',');
            _ = fields.next();
            var c: usize = 0;
            while (fields.next()) |f| : (c += 1) {
                if (c >= self.rows[r].len) return error.InvalidData;
                self.rows[r][c] = std.fmt.parseFloat(f32, f) catch return error.InvalidData;
            }
            r += 1;
        }
        if (r != self.rows.len) return error.InvalidData;
    }

    /// The win probability of a rollout for the player whose sim it is,
    /// `spread` ahead with `leftover` equity on the racks. With an even
    /// number of plies the opponent moves next, so the table is read from
    /// their side. Port of rolloutWinPct.
    pub fn rolloutWin(self: *const WinTable, spread: i32, leftover: f64, game_over: bool, tiles_unseen_in: i32, plies_even: bool) f64 {
        if (game_over or tiles_unseen_in == 0) {
            if (spread == 0) return 0.5;
            return if (spread > 0) 1.0 else 0.0;
        }
        const tiles_unseen = @min(tiles_unseen_in, max_win_unseen);
        var s = spread + @as(i32, @intFromFloat(@round(leftover)));
        if (plies_even) s = -s;
        s = std.math.clamp(s, -max_win_spread, max_win_spread);
        var pct = self.rows[@intCast(max_win_spread - s)][@intCast(tiles_unseen)];
        if (plies_even) pct = 1 - pct;
        return pct;
    }
};

/// The most plies a rollout can have.
pub const max_plies = 32;

/// The nanoseconds since `start` (0 if the clock went back).
fn elapsedNs(io: std.Io, start: std.Io.Timestamp) u64 {
    const d = start.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
    return if (d > 0) @intCast(d) else 0;
}

/// An inferred leave of the opponent's, with its weight.
pub const Leave = @import("../rangefinder/infer.zig").Leave;

/// What one rollout came to.
pub const Rollout = struct {
    /// The play rolled out (its index in Sim.plays).
    play: u32 = 0,
    win: f64 = 0,
    /// Spread gained over the rollout plus the leftover leave values.
    equity: f64 = 0,
    leftover: f64 = 0,
    /// Whether an endgame search scored it (endgame leaves): its win and
    /// equity are the search's result.
    leaf: bool = false,
    /// How long it took, in nanoseconds, when the sim has a clock (a run
    /// on workers); 0 otherwise.
    ns: u64 = 0,
    /// Plies played, and by ply the score of the play made and whether it
    /// was a bingo (bit `ply`).
    plies: u8 = 0,
    scores: [max_plies]i32 = undefined,
    bingos: u32 = 0,
    /// Bit `ply`: the ply was a move of an endgame search's line (the
    /// rollout scored at the empty bag), not a move played on.
    searched: u32 = 0,
    /// With summaries (Sim.summarize): by ply, the move made, and the
    /// opponent's rack when they made their reply.
    played: [max_plies]summary_mod.Played = undefined,
    opp_rack: tiles.Rack = .{},

    fn record(self: *const Rollout) summary_mod.Record {
        return .{ .plies = self.plies, .played = self.played[0..self.plies], .scores = self.scores[0..self.plies], .bingos = self.bingos, .opp_rack = self.opp_rack };
    }
};

/// What a play's rollouts came to.
pub const PlayStats = struct {
    equity: Stat = .{},
    leftover: Stat = .{},
    win: Stat = .{},
    /// The wins of the rollouts an endgame search scored (Rollout.leaf):
    /// how many there were, and how they came out.
    endgame: Stat = .{},
    /// The time its rollouts took, in nanoseconds (Rollout.ns).
    ns: u64 = 0,
    /// By ply: the score of the play made and whether it was a bingo.
    /// A ply's count is the rollouts that reached it. `searched`: by its
    /// count, those that reached it along an endgame search's line.
    scores: []Stat,
    bingos: []Stat,
    searched: []Stat,

    fn add(self: *PlayStats, r: *const Rollout) void {
        for (0..r.plies) |ply| {
            self.scores[ply].push(@floatFromInt(r.scores[ply]));
            self.bingos[ply].push(@floatFromInt((r.bingos >> @intCast(ply)) & 1));
            if ((r.searched >> @intCast(ply)) & 1 == 1) self.searched[ply].push(1);
        }
        self.equity.push(r.equity);
        self.leftover.push(r.leftover);
        self.win.push(r.win);
        if (r.leaf) self.endgame.push(r.win);
        self.ns += r.ns;
    }

    fn reset(self: *PlayStats) void {
        self.equity = .{};
        self.leftover = .{};
        self.win = .{};
        self.endgame = .{};
        self.ns = 0;
        @memset(self.scores, .{});
        @memset(self.bingos, .{});
        @memset(self.searched, .{});
    }

    fn merge(self: *PlayStats, o: *const PlayStats) void {
        self.equity.merge(&o.equity);
        self.leftover.merge(&o.leftover);
        self.win.merge(&o.win);
        self.endgame.merge(&o.endgame);
        self.ns += o.ns;
        for (self.scores, o.scores) |*a, *b| a.merge(b);
        for (self.bingos, o.bingos) |*a, *b| a.merge(b);
        for (self.searched, o.searched) |*a, *b| a.merge(b);
    }
};

/// One candidate play and what its rollouts came to.
pub const Play = struct {
    move: Move,
    stats: PlayStats,
    ignored: bool = false,
    /// Given with `also`: the classic stopping rule never drops it, a
    /// best-arm run never merges it with a similar play, and it is topped
    /// up to the leader's samples when the run stops (AvoidPruningMoves).
    also: bool = false,
    /// Scored by every endgame it can lead to (Sim.leaf_enum).
    exact: ?Exact = null,
};

/// A play that empties the bag, scored by searching every endgame it can
/// lead to (Sim.leaf_enum): its win probability and equity, those of the
/// endgames weighed by how likely the sim's deal makes each, and where
/// its endgames' results are (Sim.enum_results, one for each of
/// Sim.enum_splits from `first`).
pub const Exact = struct {
    win: f64,
    equity: f64,
    first: u32,
    /// Its endgames, those it loses and ties, and how likely the deal is
    /// to lead to a loss or a tie (0 to 1).
    endgames: u32 = 0,
    lost: u32 = 0,
    tied: u32 = 0,
    lost_chance: f64 = 0,
    tied_chance: f64 = 0,
};

/// An enumerated endgame's result: the final spread for the sim's player,
/// and its line (in Sim.enum_lines) from the opponent's first move.
const EnumResult = struct { final: i32, start: u32, len: u8 };

/// `n` plays' statistics, `plies` plies each, in one allocation.
fn allocStats(gpa: Allocator, n: usize, plies: u32) Allocator.Error!struct { stats: []PlayStats, buf: []Stat } {
    const stats = try gpa.alloc(PlayStats, n);
    errdefer gpa.free(stats);
    const buf = try gpa.alloc(Stat, 3 * n * plies);
    @memset(buf, .{});
    for (stats, 0..) |*ps, i| {
        const b = buf[3 * i * plies ..][0 .. 3 * plies];
        ps.* = .{ .scores = b[0..plies], .bingos = b[plies .. 2 * plies], .searched = b[2 * plies ..] };
    }
    return .{ .stats = stats, .buf = buf };
}

/// Win probabilities this close (or both all but certain) rank the plays
/// by equity instead (winProbsIndistinguishable).
const win_sort_epsilon = 1e-9;
const min_reasonable_win = 0.005;

fn winsIndistinguishable(a: f64, b: f64) bool {
    if (@abs(a - b) <= win_sort_epsilon) return true;
    const both_won = a > 1 - min_reasonable_win and b > 1 - min_reasonable_win;
    const both_lost = a < min_reasonable_win and b < min_reasonable_win;
    return both_won or both_lost;
}

/// Whether `a` ranks above `b`: by win probability, then equity
/// (sortPlaysByWinRate).
pub fn ranksAbove(a: *const Play, b: *const Play) bool {
    const wa = a.stats.win.mean();
    const wb = b.stats.win.mean();
    if (!winsIndistinguishable(wa, wb)) return wa > wb;
    return a.stats.equity.mean() > b.stats.equity.mean();
}

pub const BaiOptions = struct {
    /// The error probability the stopping rule allows (0.01 for 99%).
    delta: f64,
    /// Rollouts every play gets before any is preferred.
    min_samples: u32 = default_bai_min_samples,
    /// The sim's budget, in rollouts per play on average.
    cap_per_play: u64 = default_bai_cap_per_play,
    /// Stops once the leading play has this many rollouts; 0 for never.
    best_play_cap: u64 = 0,
    /// Set to stop the run (a stop command, a time limit).
    stop: ?*const std.atomic.Value(bool) = null,
    /// Each sample a cycle of rollouts (MAGPIE's bag cycling, the elite
    /// bot's setting): one shuffle of the unseen tiles, rotated a rack
    /// at a time so that every unseen tile starts on the opponent's rack
    /// once. A sample's reward is its rollouts' mean; budgets and
    /// minimums still count rollouts.
    bag_cycle: bool = false,
};

/// The most rollouts a bag-cycled sample makes: rotations of 7 tiles over
/// the unseen tiles of the largest distribution.
pub const max_cycle = 32;

/// What a best-arm sample holds back until it folds: its rollouts.
pub const Sample = struct {
    n: u8 = 0,
    rollouts: [max_cycle]Rollout = undefined,
    /// With a rollout log: the sample's record, in Sim.log_held.
    log: ?u32 = null,
};

pub const RunOptions = struct {
    /// Iterations to run (counting those run before); 0 for no limit.
    iterations: u64 = 0,
    /// Set to stop the run (a stop command, a time limit).
    stop: ?*const std.atomic.Value(bool) = null,
    /// Set to end the run early, for another to go on from (a first
    /// round's share of a time limit).
    pause: ?*const std.atomic.Value(bool) = null,
};

fn isSet(flag: ?*const std.atomic.Value(bool)) bool {
    const f = flag orelse return false;
    return f.load(.monotonic);
}

pub const default_bai_min_samples = 128;
pub const default_bai_cap_per_play = 1500;
/// The weight of the spread term in a best-arm sim's reward (the win
/// probability's is 1), and the spread its sigmoid is scaled by.
pub const default_bai_spread_weight = 0.1;
pub const bai_spread_scale = 100.0;
/// A best-arm sim stops once the best play's reward is this close to 0 or
/// 1: a decided game.
const bai_cutoff = 0.005 / 100.0;
/// The fewest samples a play gets in a bag-cycled sim, so that its
/// variance is never estimated from one.
const bai_min_cycles = 2;

/// The delta of a stopping condition given as a confidence percentage:
/// 90, 95, 98, 99 or 999 (99.9).
pub fn stopDelta(condition: u32) ?f64 {
    return switch (condition) {
        90 => 0.10,
        95 => 0.05,
        98 => 0.02,
        99 => 0.01,
        999 => 0.001,
        else => null,
    };
}

/// What a rollout is worth to a best-arm sim: its win probability blended
/// with a sigmoid of the final spread, which ranks the plays of a decided
/// game and breaks near-ties toward spread (baiReward).
pub fn baiReward(win: f64, final_spread: f64, spread_weight: f64) f64 {
    if (spread_weight <= 0) return win;
    const x = final_spread / bai_spread_scale;
    const sig = if (x >= 0) 1 / (1 + @exp(-x)) else blk: {
        const e = @exp(x);
        break :blk e / (1 + e);
    };
    return (win + spread_weight * sig) / (1 + spread_weight);
}

/// Whether `m` plays all seven tiles (BingoPlayed).
fn isBingo(m: *const Move) bool {
    return m.kind == .play and m.tiles_played == game_mod.rack_tile_limit;
}

/// Whether two plays count as the same to the stopping rules: from the
/// same square in the same direction with the same tiles (similarPlayKey).
pub fn similarPlays(a: *const Move, b: *const Move) bool {
    if (a.kind != b.kind or a.row != b.row or a.col != b.col or a.vertical != b.vertical or
        a.tiles_played != b.tiles_played or a.len != b.len) return false;
    var x: [@import("../board/board.zig").max_dim]MachineLetter = undefined;
    var y: [@import("../board/board.zig").max_dim]MachineLetter = undefined;
    @memcpy(x[0..a.len], a.tileSlice());
    @memcpy(y[0..b.len], b.tileSlice());
    std.mem.sort(MachineLetter, x[0..a.len], {}, std.sort.asc(MachineLetter));
    std.mem.sort(MachineLetter, y[0..b.len], {}, std.sort.asc(MachineLetter));
    return std.mem.eql(MachineLetter, x[0..a.len], y[0..b.len]);
}

/// The random source of sim thread `thread` for a game seeded with `seed`
/// at turn `turn`: SHA-256 of the three (makeRNGs).
pub fn threadSeed(seed: [32]u8, turn: u64, thread: u64) [32]u8 {
    var buf: [48]u8 = undefined;
    buf[0..32].* = seed;
    std.mem.writeInt(u64, buf[32..40], turn, .big);
    std.mem.writeInt(u64, buf[40..48], thread, .big);
    var out: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(&buf, &out, .{});
    return out;
}

/// Endgame leaves (Go's endgame_leaf.go): in a sim of a position with at
/// most leaf_max_bag tiles in the bag, a rollout that empties the bag stops
/// there and scores the endgame with a quick result-only search instead of
/// playing it out with static moves: with both racks known, a search is the
/// right judge of who wins. Only endgames within Sim.leaf_margin points
/// (leaf_default_margin unless set) are searched (the others are taken to
/// be decided). With one or two tiles in the
/// bag a sim meets the same few endgames over and over, so each worker
/// keeps every result for the rest of the sim.
pub const leaf_max_bag = 2;
/// A worker keeps at most this many endgame-leaf results: from a bigger
/// bag (Sim.leaf_bag) the rollouts rarely meet the same endgame twice.
pub const leaf_cache_max = 1 << 18;
pub const leaf_plies = 2;
pub const leaf_default_margin = 100;
/// A search past this many positions gives up, and the rollout plays on
/// with static moves (Go stops one after 100 ms; a count of positions
/// doesn't depend on the machine's speed, though it depends on what the
/// shared table holds: see the top of this file).
pub const leaf_node_limit = 1_000_000;
/// How deep the endgames of enumerated plays (Sim.leaf_enum) are searched
/// unless set: deepening to it, and kept at the deepest depth finished if
/// leaf_node_limit stops the search first.
pub const leaf_enum_plies = 4;
pub const leaf_enum_default_close = 25;
/// The plays that empty the bag are enumerated after a first round of
/// rollouts (a best-arm run's minimum samples, a plain run's
/// enum_first_round iterations), and only those it leaves in the running:
/// a play given with `also`, or one whose win probability is within
/// enum_contention_z standard errors of the leader's. Over 27 positions
/// with one to five in the bag, five seeds each, a z of 3 never left out
/// the best of them (zigcore/DECISIONS.md).
pub const enum_contention_z = 3.0;
pub const enum_first_round = 128;
/// A first round cut short (by its share of a time limit) with fewer
/// rollouts a play than this ranks nothing: the plays are enumerated in
/// the candidates' order, all of them.
pub const enum_min_ranked = 8;

/// What a sim's endgame leaves are searched with: a transposition table
/// and its keys, shared by the workers (the table is lockless).
pub const EndgameLeaves = struct {
    tt: *ttable.Table,
    zobrist: *const zobrist_mod.Zobrist,
};

/// A leaf's position (the board, both racks, the scoreless turns) and the
/// spread of the player on turn, which its result depends on.
const LeafKey = struct { hash: u64, spread: i32 };

/// The key of the endgame `pos` (the player on turn first).
fn leafKey(lv: EndgameLeaves, pos: *const Position) LeafKey {
    const dim = pos.board.dim;
    return .{ .spread = pos.scores[0] - pos.scores[1], .hash = lv.zobrist.hash(pos.board.squares[0 .. dim * dim], &pos.racks[0], &pos.racks[1], pos.dist.size, false, pos.scoreless_turns) };
}
/// A cached leaf whose search gave up.
const leaf_failed = std.math.minInt(i32);

/// An endgame leaf's result for the sim's player: 1 for a win, 0 for a
/// loss, 0.5 for a tie, and the final spread the search reached (exact in
/// sign; its size, from a search for who wins, a close estimate).
/// A rollout scored at the empty bag: who won, the final spread, and the
/// line the search found (its moves, the player on turn's first), valid
/// until the worker's next endgame leaf.
/// An enumerated play's leaf (Sim.leaf_enum) carries the play's own win
/// and equity, every endgame it can lead to weighed, in `equity`.
const Leaf = struct { win: f64, final: i32, line: []const Move = &.{}, equity: ?f64 = null };

/// A cached leaf: its final spread and where its line is kept
/// (LeafStore.lines).
const LeafEntry = struct { final: i32, start: u32 = 0, len: u8 = 0 };

/// Endgame leaves' results (final spreads for the player on turn) and
/// their lines, kept by the sim for all its workers (under
/// Sim.leaf_mutex): the rollouts meet the same few endgames, each searched
/// once a sim rather than once a worker. On 16 threads, three to four
/// times fewer searches; as the shared table already made a repeat
/// cheap, sims with one to three in the bag took 11% less time.
const LeafStore = struct {
    results: std.AutoHashMapUnmanaged(LeafKey, LeafEntry) = .empty,
    lines: std.ArrayList(Move) = .empty,

    /// The leaf's final spread (leaf_failed for a search that gave up),
    /// its line copied into `line_buf`; null if it isn't kept.
    fn get(self: *const LeafStore, key: LeafKey, line_buf: []Move) ?struct { final: i32, len: usize } {
        const v = self.results.get(key) orelse return null;
        @memcpy(line_buf[0..v.len], self.lines.items[v.start..][0..v.len]);
        return .{ .final = v.final, .len = v.len };
    }

    /// Keeps a leaf's result and line, while there is room.
    fn put(self: *LeafStore, gpa: Allocator, key: LeafKey, final: i32, line: []const Move) Allocator.Error!void {
        if (self.results.count() >= leaf_cache_max or self.results.contains(key) or
            self.lines.items.len + line.len > leaf_lines_max) return;
        const start: u32 = @intCast(self.lines.items.len);
        try self.lines.appendSlice(gpa, line);
        try self.results.put(gpa, key, .{ .final = final, .start = start, .len = @intCast(line.len) });
    }

    fn count(self: *const LeafStore) usize {
        return self.results.count();
    }

    fn clearAndFree(self: *LeafStore, gpa: Allocator) void {
        self.results.clearAndFree(gpa);
        self.lines.clearAndFree(gpa);
    }
};

/// The size of the best-move cache of a worker's leaf searches, lanes and
/// plays as powers of two: 8 MB, a quarter of a full endgame solve's. As
/// fast as the full size for searches this short (from 32 MB down to 4
/// MB a worker, a five-in-the-bag sim took the same time), and 24 MB a
/// worker less.
const leaf_lane_bits = 16;
const leaf_play_bits = 17;

/// The most moves of a leaf's line counted as the rollout's plies.
const leaf_line_max = 8;

/// The most moves of lines a worker keeps for its cached leaves (at 32
/// bytes a move, 16 MB): past them, a leaf isn't cached. A line is
/// mostly a move or two, so leaf_cache_max is reached first; a smaller
/// store would stop caching sooner in a long sim, where most endgames
/// come back.
const leaf_lines_max = 1 << 19;

pub const Sim = struct {
    gpa: Allocator,
    plays: []Play,
    stat_buf: []Stat,
    plies: u32,
    win_table: *const WinTable,
    initial_player: u1,
    initial_spread: i32,
    workers: []Worker,
    /// Plain runs: iterations claimed by workers, and finished.
    claimed: atomic64.Value(u64) = .init(0),
    finished: atomic64.Value(u64) = .init(0),
    /// Iterations: of a plain run, finished; of a best-arm run, rollouts
    /// over plays.
    iterations: u64 = 0,
    /// What best-arm sims draw their samples from: SHA-256 of the game's
    /// seed and turn (startBAI).
    bai_seed: [32]u8,
    /// The play a best-arm run picked, which ranks first.
    winner: ?usize = null,
    /// The best-arm run in progress, for progress reports.
    bai_runner: ?*bai.Runner(Sample) = null,
    /// Rollouts a best-arm sample makes (more than one when bag-cycled).
    rotations: u32 = 1,
    /// What the opponent kept, read by inference: their rack is dealt as
    /// one of these leaves (drawn by weight) and tiles from the bag.
    posterior: ?Posterior = null,
    /// Tiles known to be on the opponent's rack (Go's SetKnownOppRack):
    /// without a posterior, their rack is dealt as these and tiles from
    /// the bag.
    known_opp: [tiles.max_rack_size]MachineLetter = undefined,
    known_opp_len: usize = 0,
    /// Keeps a progress report and a plain run's last merge apart, and
    /// guards bai_runner and plain_running.
    stats_mutex: std.Io.Mutex = .init,
    /// A plain run is in progress: the plays' statistics are the workers',
    /// merged when read.
    plain_running: bool = false,
    bai_stop: ?*const std.atomic.Value(bool) = null,
    /// Ends a best-arm run's first round early (Sim.first_round_stop).
    bai_pause: ?*const std.atomic.Value(bool) = null,
    /// Set (setEndgameLeaves) when the rollouts search their endgames.
    leaves: ?EndgameLeaves = null,
    /// The most tiles the bag may hold for the rollouts to search their
    /// endgames (leaf_max_bag unless set before setEndgameLeaves).
    leaf_bag: u32 = leaf_max_bag,
    /// A rollout whose last ply empties the bag searches that endgame too,
    /// rather than scoring the position its last ply left.
    leaf_last: bool = false,
    /// The most points the player on turn may lead or trail by, as the bag
    /// empties, for the endgame to be searched (leaf_default_margin unless
    /// set); one further apart is played out with static moves.
    leaf_margin: i32 = leaf_default_margin,
    /// How deep the searches of the endgames go (leaf_plies unless set):
    /// 0 plays them out greedily, with no search.
    leaf_depth: u32 = leaf_plies,
    /// The leaves' results so far, for every worker.
    leaf_store: LeafStore = .{},
    leaf_mutex: std.Io.Mutex = .init,
    /// Counts of the leaves: searched, found kept, and searches that gave
    /// up; and the time the searches took, in nanoseconds over the
    /// workers (with a clock).
    leaf_searches: atomic64.Value(u64) = .init(0),
    leaf_hits: atomic64.Value(u64) = .init(0),
    leaf_failures: atomic64.Value(u64) = .init(0),
    leaf_ns: atomic64.Value(u64) = .init(0),
    /// The `io` of the run in progress, plain or best-arm, and its stop
    /// flag (which the rollouts' endgame searches heed too).
    run_io: ?std.Io = null,
    run_stop: ?*const std.atomic.Value(bool) = null,
    /// Plays that empty the bag are scored by searching every endgame
    /// they can lead to, weighed by how likely the deal makes each, rather
    /// than by sampling them, when there are at most this many (which
    /// tiles the opponent holds: the player draws the rest); 0 never. Those
    /// within leaf_margin are searched leaf_enum_depth deep (deepening,
    /// and kept at the deepest depth finished), the others played out
    /// greedily. On the workers, after a first round of rollouts
    /// (enum_contention_z), or before any (enumerateLeaves).
    leaf_enum: u32 = 0,
    leaf_enum_depth: u32 = leaf_enum_plies,
    /// With a margin, each enumerated endgame is searched leaf_plies deep
    /// first, and leaf_enum_depth deep only if that finds it ends this
    /// close or closer (final spread); 0 searches them all deep. On 36
    /// positions with one to three in the bag, deepening those within 25
    /// came as close to a deep reference as deepening all of them (a mean
    /// error of 0.30 points of win %, against 1.77 for sampling with
    /// 2-ply searches) in 90% of the time; within 10, 0.42.
    leaf_enum_close: u32 = leaf_enum_default_close,
    /// Enumerated endgames the quick search settled (leaf_enum_close).
    enum_quick: atomic64.Value(u64) = .init(0),
    /// The most positions a leaf's search may visit.
    leaf_nodes: u64 = leaf_node_limit,
    /// Set to end the enumeration (a share of a time limit): the plays
    /// not yet scored are sampled.
    enum_stop: ?*const std.atomic.Value(bool) = null,
    /// Set to end the first round of rollouts, before the enumeration (a
    /// share of a time limit), leaving the enumeration time of its own.
    first_round_stop: ?*const std.atomic.Value(bool) = null,
    /// The endgames have been enumerated (or found not to apply).
    enum_done: bool = false,
    /// Plays that empty the bag, and those queued to be enumerated (all
    /// of them, or those the first round left in the running).
    enum_emptying: std.atomic.Value(u32) = .init(0),
    enum_queued: u32 = 0,
    /// An enumeration is under way: for progress reports.
    enum_running: std.atomic.Value(bool) = .init(false),
    /// The splits of the unseen tiles, and each enumerated play's results
    /// (Exact.first) and lines.
    enum_splits: []splits_mod.Split = &.{},
    enum_results: std.ArrayList(EnumResult) = .empty,
    enum_lines: std.ArrayList(Move) = .empty,
    /// Enumerated plays, endgames searched (for those plays and any the
    /// enumeration ran out of time for), and the time it took (wall
    /// clock, with a clock).
    enum_plays: u32 = 0,
    enum_searches: u64 = 0,
    enum_ns: u64 = 0,
    /// Endgames to enumerate, and those done so far: for progress
    /// reports while the enumeration runs.
    enum_total: atomic64.Value(u64) = .init(0),
    enum_finished: atomic64.Value(u64) = .init(0),
    /// The endgames each enumerated play has (the same for every one).
    enum_per_play: atomic64.Value(u64) = .init(0),
    /// When the first run's rollouts started (the awake clock, in ns; 0
    /// before): their speed is measured from then, not from a read or an
    /// enumeration before them.
    rollouts_start_ns: atomic64.Value(u64) = .init(0),
    /// The enumeration's time once the rollouts had started (ns), and when
    /// one under way then began (0 if none is): left out of the rollouts'
    /// time.
    enum_paused_ns: atomic64.Value(u64) = .init(0),
    enum_since_ns: atomic64.Value(u64) = .init(0),
    /// Set (summarize) when the rollouts are summarized: the workers' own
    /// summaries in plain runs, this one in best-arm runs (added to as
    /// samples fold, in order). summaryOf merges them.
    summarize: bool = false,
    bai_summary: ?summary_mod.Summary = null,
    /// A summary ran out of memory: it stopped being added to.
    summary_failed: bool = false,
    /// Set (setLog) when the rollouts are logged: Macondo's rollout log.
    log: ?*rollout_log.Log = null,
    /// Best-arm runs: the records of samples drawn but not yet folded,
    /// written as they fold (as Go writes its held samples' records), and
    /// the lock that guards the list.
    log_held: std.ArrayList(?[]u8) = .empty,
    log_held_mutex: std.Io.Mutex = .init,
    /// The best-arm run in progress's `io`, for the locks above.
    bai_io: ?std.Io = null,

    /// A sim of `moves` from `g` (whose seed is `seed` at turn `turn`),
    /// rolling each out `plies` plies (at most max_plies), on `threads`
    /// workers. Worker i is Go's sim thread i.
    pub fn create(gpa: Allocator, g: *const Game, seed: [32]u8, turn: u64, moves: []const Move, plies: u32, win_table: *const WinTable, threads: usize) Allocator.Error!*Sim {
        std.debug.assert(plies >= 1 and plies <= max_plies);
        const sim = try gpa.create(Sim);
        errdefer gpa.destroy(sim);
        const a = try allocStats(gpa, moves.len, plies);
        errdefer {
            gpa.free(a.buf);
            gpa.free(a.stats);
        }
        const plays = try gpa.alloc(Play, moves.len);
        errdefer gpa.free(plays);
        for (plays, moves, a.stats) |*p, m, ps| p.* = .{ .move = m, .stats = ps };
        gpa.free(a.stats);
        const workers = try gpa.alloc(Worker, @max(threads, 1));
        errdefer gpa.free(workers);
        sim.* = .{
            .gpa = gpa,
            .plays = plays,
            .stat_buf = a.buf,
            .plies = plies,
            .win_table = win_table,
            .initial_player = g.on_turn,
            .initial_spread = g.pos.scores[g.on_turn] - g.pos.scores[1 - g.on_turn],
            .workers = workers,
            .bai_seed = undefined,
        };
        var buf: [40]u8 = undefined;
        buf[0..32].* = seed;
        std.mem.writeInt(u64, buf[32..40], turn, .big);
        std.crypto.hash.sha2.Sha256.hash(&buf, &sim.bai_seed, .{});
        var made: usize = 0;
        errdefer for (workers[0..made]) |*w| w.deinit();
        for (workers, 0..) |*w, i| {
            try w.init(sim, g, threadSeed(seed, turn, i));
            w.index = i;
            made += 1;
            if (i == 0) {
                // Every copy draws the bag as it lies, after one shuffle
                // from thread 0's source (makeGameCopies).
                w.start.bag.shuffle(&w.rng);
            } else {
                w.start.bag = workers[0].start.bag;
            }
        }
        return sim;
    }

    /// A complete posterior over the opponent's leave
    /// (InferenceCompletePosterior), with its cumulative weights.
    pub const Posterior = struct {
        leaves: []const Leave,
        cdf: []f64,

        /// The leave a uniform draw from `rng` picks: the first whose
        /// cumulative weight is above it (weightedInferredDrawRacks).
        fn draw(self: *const Posterior, rng: *Rng) []const MachineLetter {
            const r = rng.random().float(f64) * self.cdf[self.cdf.len - 1];
            var lo: usize = 0;
            var hi: usize = self.cdf.len;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                if (self.cdf[mid] > r) hi = mid else lo = mid + 1;
            }
            return self.leaves[@min(lo, self.cdf.len - 1)].slice();
        }
    };

    /// Deals the opponent's racks from `leaves` (SetInferences with the
    /// complete posterior), which must outlive the sim. Leaves of no weight
    /// in all leave the racks random.
    pub fn setPosterior(self: *Sim, leaves: []const Leave) Allocator.Error!void {
        self.clearPosterior();
        if (leaves.len == 0) return;
        const cdf = try self.gpa.alloc(f64, leaves.len);
        var sum: f64 = 0;
        for (leaves, cdf) |l, *c| {
            sum += l.weight;
            c.* = sum;
        }
        if (!(sum > 0)) {
            self.gpa.free(cdf);
            return;
        }
        self.posterior = .{ .leaves = leaves, .cdf = cdf };
    }

    fn clearPosterior(self: *Sim) void {
        if (self.posterior) |p| self.gpa.free(p.cdf);
        self.posterior = null;
    }

    /// Whether the position has few enough tiles in the bag for endgame
    /// leaves (leaf_bag), counting the bag as it is once each iteration has
    /// dealt the opponent a full rack: a position whose
    /// opponent rack isn't known (a CGP with only the player's rack) still
    /// holds that rack's tiles in its bag (Go's egLeafBag).
    pub fn leavesApply(self: *const Sim) bool {
        const g = &self.workers[0].start;
        // The endgame search plays classic words only (as Go's).
        if (g.pos.lexicon.kwg.alpha) return false;
        const opp: i32 = g.pos.racks[1 - self.initial_player].num_tiles;
        return @max(0, g.tilesInBag() + opp - game_mod.rack_tile_limit) <= self.leaf_bag;
    }

    /// Has the rollouts search the endgames they reach (see leaf_max_bag),
    /// if the position has few enough tiles in the bag; `tt` must be sized.
    pub fn setEndgameLeaves(self: *Sim, leaves: EndgameLeaves) void {
        if (self.leavesApply()) self.leaves = leaves;
    }

    /// Deals the opponent `known` (at most a rack) and tiles from the bag
    /// each rollout, rather than a whole new rack. Call before running.
    pub fn setKnownOpp(self: *Sim, known: []const MachineLetter) void {
        std.debug.assert(known.len <= tiles.max_rack_size);
        @memcpy(self.known_opp[0..known.len], known);
        self.known_opp_len = known.len;
    }

    fn knownOpp(self: *const Sim) []const MachineLetter {
        return self.known_opp[0..self.known_opp_len];
    }

    /// Has the rollouts summarized (see summary.zig): where they played,
    /// what and for how much. Call before running.
    pub fn summarizeRollouts(self: *Sim) Allocator.Error!void {
        const dim = self.workers[0].start.pos.board.dim;
        for (self.workers) |*w| {
            if (w.summary == null) w.summary = try .init(self.gpa, self.plays.len, self.plies, dim);
        }
        if (self.bai_summary == null) self.bai_summary = try .init(self.gpa, self.plays.len, self.plies, dim);
        self.summarize = true;
    }

    /// The rollouts' summary so far, every worker's merged; null without
    /// summarizeRollouts. Not while the sim runs. The caller deinits it.
    pub fn summaryOf(self: *const Sim, gpa: Allocator) Allocator.Error!?summary_mod.Summary {
        if (!self.summarize) return null;
        const dim = self.workers[0].start.pos.board.dim;
        var s: summary_mod.Summary = try .init(gpa, self.plays.len, self.plies, dim);
        errdefer s.deinit();
        try s.merge(&self.bai_summary.?);
        for (self.workers) |*w| try s.merge(&w.summary.?);
        return s;
    }

    /// Logs every rollout from now on to `log` (Macondo's rollout log),
    /// which must outlive the runs; null stops logging.
    pub fn setLog(self: *Sim, log: ?*rollout_log.Log) void {
        self.log = log;
    }

    /// Lets go of what only the rollouts use, the endgame leaves'
    /// solvers, caches and results (tens of megabytes a worker), keeping
    /// what the sim's results are read from: for a sim that has finished.
    /// The workers make them again if it runs on.
    pub fn releaseLeaves(self: *Sim) void {
        for (self.workers) |*w| w.releaseLeaves();
        self.leaf_store.clearAndFree(self.gpa);
    }

    pub fn destroy(self: *Sim) void {
        const gpa = self.gpa;
        self.clearPosterior();
        if (self.bai_summary) |*b| b.deinit();
        for (self.log_held.items) |r| if (r) |b| gpa.free(b);
        self.log_held.deinit(gpa);
        for (self.workers) |*w| w.deinit();
        self.leaf_store.clearAndFree(gpa);
        gpa.free(self.enum_splits);
        self.enum_results.deinit(gpa);
        self.enum_lines.deinit(gpa);
        gpa.free(self.workers);
        gpa.free(self.stat_buf);
        gpa.free(self.plays);
        gpa.destroy(self);
    }

    /// Moves made (candidate plays and rollout plies), as Go counts nodes.
    /// Safe to call while the sim runs.
    pub fn nodes(self: *const Sim) u64 {
        var n: u64 = 0;
        for (self.workers) |*w| n += w.nodes.load(.monotonic);
        return n;
    }

    /// A job of enumerateLeaves: one endgame of one play.
    const EnumJob = struct {
        play: u32,
        split: u32,
        final: i32 = leaf_failed,
        len: u8 = 0,
        line: [leaf_line_max]Move = undefined,
        done: bool = false,
    };

    /// What the player doesn't see: the bag and the opponent's rack.
    fn unseenTiles(self: *const Sim) tiles.Rack {
        const g = &self.workers[0].start;
        var unseen = g.pos.racks[1 - self.initial_player];
        for (g.bag.tiles[0..g.bag.len]) |ml| unseen.add(ml);
        return unseen;
    }

    /// Whether `p` empties the bag, which holds `bag` tiles once the
    /// opponent's rack is dealt, and so can be enumerated.
    fn emptiesBag(p: *const Play, bag: u32) bool {
        return !p.ignored and p.move.kind == .play and p.move.tiles_played >= bag;
    }

    /// Makes the splits of the unseen tiles the enumeration scores the
    /// plays that empty the bag by (Sim.enum_splits), and counts those
    /// plays; returns the bag they empty, or null if nothing is to be
    /// enumerated (no endgame leaves, no play that empties the bag, or
    /// more splits than leaf_enum).
    fn prepareEnum(self: *Sim) Allocator.Error!?u32 {
        if (self.leaf_enum == 0 or self.leaves == null) return null;
        const unseen = self.unseenTiles();
        if (unseen.num_tiles <= game_mod.rack_tile_limit) return null;
        const bag = unseen.num_tiles - game_mod.rack_tile_limit;
        var emptying: u32 = 0;
        for (self.plays) |*p| {
            if (emptiesBag(p, bag)) emptying += 1;
        }
        self.enum_emptying.store(emptying, .monotonic);
        if (emptying == 0) return null;
        if (self.enum_splits.len == 0) {
            // The opponent's racks as the rollouts deal them: from the
            // read's leaves, the tiles known to be theirs, or at random.
            const gpa = self.gpa;
            var kept: std.ArrayList(splits_mod.Kept) = .empty;
            defer kept.deinit(gpa);
            if (self.posterior) |*p| {
                for (p.leaves) |*l| try kept.append(gpa, .{ .tiles = l.slice(), .weight = l.weight });
            } else if (self.known_opp_len > 0) {
                try kept.append(gpa, .{ .tiles = self.knownOpp() });
            }
            self.enum_splits = try splits_mod.make(gpa, &unseen, kept.items, self.leaf_enum) orelse return null;
        }
        return bag;
    }

    /// Scores the plays that empty the bag by every endgame they can lead
    /// to (leaf_enum), all of them in the candidates' order, searched on
    /// the workers; once a sim. A play whose endgames aren't all searched
    /// (`stop` set first) is sampled as the others are. (Runs enumerate
    /// after a first round of rollouts instead: see enum_contention_z.)
    pub fn enumerateLeaves(self: *Sim, io: ?std.Io, stop: ?*const std.atomic.Value(bool)) Allocator.Error!void {
        if (self.enum_done) return;
        self.enum_done = true;
        const bag = try self.prepareEnum() orelse return;
        var order: std.ArrayList(u32) = .empty;
        defer order.deinit(self.gpa);
        for (self.plays, 0..) |*p, i| {
            if (emptiesBag(p, bag)) try order.append(self.gpa, @intCast(i));
        }
        try self.enumeratePlays(io, stop, order.items);
    }

    /// The plays that empty the bag that a first round of rollouts leaves
    /// in the running (see enum_contention_z), best first by its win
    /// probabilities; all of them in the candidates' order if it was cut
    /// short before it could rank them. The caller frees them.
    fn contenders(self: *const Sim, bag: u32) Allocator.Error![]u32 {
        const gpa = self.gpa;
        var order: std.ArrayList(u32) = .empty;
        errdefer order.deinit(gpa);
        var thick = true;
        var leader: ?*const Play = null;
        for (self.plays, 0..) |*p, i| {
            if (p.ignored) continue;
            if (emptiesBag(p, bag)) {
                try order.append(gpa, @intCast(i));
                if (p.stats.win.n < enum_min_ranked) thick = false;
            }
            if (p.stats.win.n > 0 and (leader == null or p.stats.win.mean() > leader.?.stats.win.mean())) leader = p;
        }
        if (!thick or leader == null) return order.toOwnedSlice(gpa);
        const lead = leader.?;
        const lead_se = winError(&lead.stats.win);
        var n: usize = 0;
        for (order.items) |i| {
            const p = &self.plays[i];
            const gap = lead.stats.win.mean() - p.stats.win.mean();
            const se = winError(&p.stats.win);
            if (p.also or gap <= enum_contention_z * @sqrt(se * se + lead_se * lead_se)) {
                order.items[n] = i;
                n += 1;
            }
        }
        order.shrinkRetainingCapacity(n);
        const Ctx = struct {
            plays: []const Play,
            fn above(c: @This(), a: u32, b: u32) bool {
                return c.plays[a].stats.win.mean() > c.plays[b].stats.win.mean();
            }
        };
        std.sort.insertion(u32, order.items, Ctx{ .plays = self.plays }, Ctx.above);
        return order.toOwnedSlice(gpa);
    }

    /// The standard error of a win probability from its rollouts, a win
    /// and a loss added (so that one never seen to lose or win still has
    /// one).
    fn winError(st: *const Stat) f64 {
        const n: f64 = @floatFromInt(st.n);
        const p = (st.mean() * n + 1) / (n + 2);
        return @sqrt(p * (1 - p) / n);
    }

    /// Scores the plays `order` names (each empties the bag), in that
    /// order, by every endgame they can lead to; see enumerateLeaves.
    fn enumeratePlays(self: *Sim, io: ?std.Io, stop: ?*const std.atomic.Value(bool), order: []const u32) Allocator.Error!void {
        self.enum_queued = @intCast(order.len);
        if (order.len == 0) return;
        self.enum_running.store(true, .monotonic);
        defer self.enum_running.store(false, .monotonic);
        // The workers keep what they search in the leaf store, under its
        // lock if they run at once.
        const run_io = self.run_io;
        if (io) |x| self.run_io = x;
        defer self.run_io = run_io;
        const gpa = self.gpa;
        const started = if (io) |x| std.Io.Timestamp.now(x, .awake) else null;
        defer if (started) |t| {
            self.enum_ns = elapsedNs(io.?, t);
        };
        // Once the rollouts have started, their time leaves this out.
        const paused = if (io != null and self.rollouts_start_ns.load(.monotonic) != 0) started else null;
        if (paused) |t| self.enum_since_ns.store(@intCast(@max(t.nanoseconds, 1)), .monotonic);
        defer if (paused) |t| {
            // (A progress report between the two counts the enumeration's
            // time as the rollouts' for a moment.)
            self.enum_since_ns.store(0, .monotonic);
            _ = self.enum_paused_ns.fetchAdd(elapsedNs(io.?, t), .monotonic);
        };
        const unseen = self.unseenTiles();
        const sp = self.enum_splits;

        var jobs: std.ArrayList(EnumJob) = .empty;
        defer jobs.deinit(gpa);
        for (order) |i| {
            for (0..sp.len) |j| try jobs.append(gpa, .{ .play = i, .split = @intCast(j) });
        }
        self.enum_per_play.store(sp.len, .monotonic);
        self.enum_total.store(jobs.items.len, .monotonic);
        var claimed: std.atomic.Value(usize) = .init(0);
        var failed: std.atomic.Value(bool) = .init(false);
        const Ctx = struct {
            sim: *Sim,
            jobs: []EnumJob,
            unseen: *const tiles.Rack,
            claimed: *std.atomic.Value(usize),
            failed: *std.atomic.Value(bool),
            stop: ?*const std.atomic.Value(bool),

            fn run(c: *const @This(), worker: usize) void {
                const w = &c.sim.workers[worker];
                while (true) {
                    if (c.stop) |st| if (st.load(.monotonic)) return;
                    if (c.sim.enum_stop) |st| if (st.load(.monotonic)) return;
                    if (c.failed.load(.monotonic)) return;
                    const j = c.claimed.fetchAdd(1, .monotonic);
                    if (j >= c.jobs.len) return;
                    w.enumJob(&c.jobs[j], c.unseen) catch {
                        // (Memory is the only way it fails.)
                        c.failed.store(true, .monotonic);
                        return;
                    };
                }
            }
        };
        const ctx: Ctx = .{ .sim = self, .jobs = jobs.items, .unseen = &unseen, .claimed = &claimed, .failed = &failed, .stop = stop };
        if (io == null or self.workers.len == 1) {
            ctx.run(0);
        } else {
            var group: std.Io.Group = .init;
            for (1..self.workers.len) |w| group.concurrent(io.?, Ctx.run, .{ &ctx, w }) catch break;
            ctx.run(0);
            group.await(io.?) catch {};
        }
        if (failed.load(.monotonic)) return error.OutOfMemory;

        // Each play whose endgames were all searched: its win and equity,
        // and its endgames' results for the rollouts' lines.
        var at: usize = 0;
        while (at < jobs.items.len) : (at += sp.len) {
            const mine = jobs.items[at..][0..sp.len];
            var all = true;
            for (mine) |*job| {
                all = all and job.done;
                if (job.done) self.enum_searches += 1;
            }
            if (!all) continue;
            const first: u32 = @intCast(self.enum_results.items.len);
            var won: f64 = 0;
            var total: f64 = 0;
            var final: f64 = 0;
            var ex: Exact = .{ .win = 0, .equity = 0, .first = first, .endgames = @intCast(sp.len) };
            for (mine, sp) |*job, s| {
                total += s.weight;
                if (job.final > 0) won += s.weight;
                if (job.final < 0) {
                    ex.lost += 1;
                    ex.lost_chance += s.weight;
                } else if (job.final == 0) {
                    ex.tied += 1;
                    ex.tied_chance += s.weight;
                }
                final += s.weight * @as(f64, @floatFromInt(job.final));
                const start: u32 = @intCast(self.enum_lines.items.len);
                try self.enum_lines.appendSlice(gpa, job.line[0..job.len]);
                try self.enum_results.append(gpa, .{ .final = job.final, .start = start, .len = job.len });
            }
            // A progress report reads the plays under stats_mutex.
            if (io) |x| self.stats_mutex.lockUncancelable(x);
            defer if (io) |x| self.stats_mutex.unlock(x);
            // Over the weights' sum, which is 1 only to within rounding: a
            // play that wins (or loses) every endgame is exactly 100% (or
            // 0%), not a hair short of it.
            const n: u32 = @intCast(sp.len);
            ex.win = if (ex.lost == 0 and ex.tied == 0) 1 else if (ex.lost == n) 0 else (won + ex.tied_chance / 2) / total;
            ex.lost_chance /= total;
            ex.tied_chance /= total;
            ex.equity = final / total - @as(f64, @floatFromInt(self.initial_spread));
            self.plays[mine[0].play].exact = ex;
            self.enum_plays += 1;
        }
    }

    /// Notes when the rollouts start, the first time they do.
    fn markRolloutsStart(self: *Sim, io: std.Io) void {
        if (self.rollouts_start_ns.load(.monotonic) != 0) return;
        const now = std.Io.Timestamp.now(io, .awake).nanoseconds;
        self.rollouts_start_ns.store(@intCast(@max(now, 1)), .monotonic);
    }

    /// Milliseconds since the rollouts started (0 if they haven't). Safe
    /// to call while the sim runs.
    pub fn rolloutMs(self: *const Sim, io: std.Io) u64 {
        const start = self.rollouts_start_ns.load(.monotonic);
        if (start == 0) return 0;
        const now: u64 = @intCast(@max(std.Io.Timestamp.now(io, .awake).nanoseconds, 0));
        // Less an enumeration after the first round of rollouts.
        var paused = self.enum_paused_ns.load(.monotonic);
        const since = self.enum_since_ns.load(.monotonic);
        if (since != 0) paused += now -| since;
        return (now -| start -| paused) / std.time.ns_per_ms;
    }

    /// Keeps an endgame leaf's result (the final spread for the player on
    /// turn, leaf_failed for a search that gave up) and line for every
    /// worker, while there is room.
    fn keepLeaf(self: *Sim, key: LeafKey, final: i32, line: []const Move) Allocator.Error!void {
        if (self.run_io) |x| self.leaf_mutex.lockUncancelable(x);
        defer if (self.run_io) |x| self.leaf_mutex.unlock(x);
        try self.leaf_store.put(self.gpa, key, final, line);
    }

    /// The leaf of an enumerated play's rollout whose opponent holds `opp`.
    fn exactLeaf(self: *const Sim, ex: *const Exact, opp: *const tiles.Rack) ?Leaf {
        for (self.enum_splits, 0..) |*s, j| {
            if (s.opp.num_tiles != opp.num_tiles or !std.mem.eql(u8, &s.opp.counts, &opp.counts)) continue;
            const r = self.enum_results.items[ex.first + j];
            return .{ .win = ex.win, .final = r.final, .line = self.enum_lines.items[r.start..][0..r.len], .equity = ex.equity };
        }
        return null;
    }

    /// One iteration on worker 0, on the calling thread (a plain run).
    pub fn iterate(self: *Sim) Allocator.Error!void {
        try self.enumerateLeaves(null, null);
        try self.workers[0].iterate(null, self.iterations);
        self.iterations += 1;
        self.collect(null);
    }

    /// A plain run: each worker takes iterations (a new opponent rack,
    /// then a rollout of every play not ignored) until `opts` says to
    /// stop. The plays' statistics are then the workers' merged. With
    /// endgames to enumerate (leaf_enum), the first enum_first_round
    /// iterations run first, then the plays they leave in the running are
    /// enumerated and their rollouts so far scored again by their
    /// endgames.
    pub fn run(self: *Sim, io: std.Io, opts: RunOptions) Allocator.Error!void {
        self.stats_mutex.lockUncancelable(io);
        self.plain_running = true;
        self.stats_mutex.unlock(io);
        defer {
            self.stats_mutex.lockUncancelable(io);
            self.collectLocked(io);
            self.plain_running = false;
            self.stats_mutex.unlock(io);
        }
        self.run_io = io;
        defer self.run_io = null;
        self.run_stop = opts.stop;
        defer self.run_stop = null;
        self.markRolloutsStart(io);
        if (!self.enum_done) {
            self.enum_done = true;
            if (try self.prepareEnum()) |bag| {
                var first = self.iterations + enum_first_round;
                if (opts.iterations > 0) first = @min(first, opts.iterations);
                try self.runWorkers(io, .{ .iterations = first, .stop = opts.stop, .pause = self.first_round_stop });
                if (!isSet(opts.stop)) {
                    self.collect(io);
                    const order = try self.contenders(bag);
                    defer self.gpa.free(order);
                    try self.enumeratePlays(io, opts.stop, order);
                    try self.rescorePlain(io, order);
                }
            }
        }
        try self.runWorkers(io, opts);
    }

    /// The workers' iterations, until `opts` says to stop.
    fn runWorkers(self: *Sim, io: std.Io, opts: RunOptions) Allocator.Error!void {
        self.claimed.store(self.iterations, .monotonic);
        self.finished.store(self.iterations, .monotonic);
        // Set by the first worker to run out of memory; the others stop.
        var failed: std.atomic.Value(bool) = .init(false);
        if (self.workers.len == 1) {
            self.workers[0].loop(io, opts, &failed);
        } else {
            var group: std.Io.Group = .init;
            for (self.workers[1..]) |*w| group.concurrent(io, Worker.loop, .{ w, io, opts, &failed }) catch break;
            self.workers[0].loop(io, opts, &failed);
            group.await(io) catch {};
        }
        self.iterations = self.finished.load(.monotonic);
        if (failed.load(.monotonic)) return error.OutOfMemory;
    }

    /// A plain run's enumerated plays (those of `order` scored): their
    /// rollouts so far replaced by as many on worker 0 that meet their
    /// endgames (from new deals: a plain run's aren't kept), as if they
    /// had been enumerated from the start. Their summaries and rollout
    /// logs keep the rollouts as they were made.
    fn rescorePlain(self: *Sim, io: std.Io, order: []const u32) Allocator.Error!void {
        const w0 = &self.workers[0];
        for (order) |i| {
            if (self.plays[i].exact == null) continue;
            const n = self.plays[i].stats.win.n;
            for (self.workers) |*w| {
                w.mutex.lockUncancelable(io);
                defer w.mutex.unlock(io);
                w.stats[i].reset();
            }
            for (0..@intCast(n)) |_| {
                w0.dealOpponent();
                const start = std.Io.Timestamp.now(io, .awake);
                var r = try w0.rollout(i);
                r.ns = elapsedNs(io, start);
                w0.mutex.lockUncancelable(io);
                defer w0.mutex.unlock(io);
                w0.stats[i].add(&r);
            }
        }
        self.collect(io);
    }

    /// Makes the plays' statistics those of every worker merged. With
    /// `io` it locks what it reads and writes, so that it can run during a
    /// plain run, for a progress report.
    pub fn collect(self: *Sim, io: ?std.Io) void {
        if (io) |i| self.stats_mutex.lockUncancelable(i);
        defer if (io) |i| self.stats_mutex.unlock(i);
        self.collectLocked(io);
    }

    /// collect, stats_mutex held (with `io`, the workers' locks are taken
    /// as each is read). Only for plain runs: a best-arm run keeps its
    /// statistics on the plays, which this would wipe.
    fn collectLocked(self: *Sim, io: ?std.Io) void {
        for (self.plays) |*p| p.stats.reset();
        for (self.workers) |*w| {
            if (io) |i| w.mutex.lockUncancelable(i);
            for (self.plays, w.stats) |*p, *ws| p.stats.merge(ws);
            if (io) |i| w.mutex.unlock(i);
        }
    }

    /// What a progress report says: rollouts so far, and the best play by
    /// the statistics as they stand. Safe to call while the sim runs.
    pub const Progress = struct { rollouts: u64, best: ?Move, win: f64, equity: f64 };

    /// A candidate's statistics as they stood, copied out of the sim so
    /// that they can be reported without holding it up.
    pub const Snapshot = struct {
        move: Move,
        ignored: bool,
        win: Stat,
        equity: Stat,
        endgame: Stat,
        ns: u64,
        plies: usize,
        scores: [max_plies]Stat,
        bingos: [max_plies]Stat,
        searched: [max_plies]Stat,
        /// Scored by every endgame it can lead to (Play.exact).
        exact: ?Exact = null,

        pub fn of(p: *const Play) Snapshot {
            var s: Snapshot = .{ .move = p.move, .ignored = p.ignored, .exact = p.exact, .win = p.stats.win, .equity = p.stats.equity, .endgame = p.stats.endgame, .ns = p.stats.ns, .plies = p.stats.scores.len, .scores = undefined, .bingos = undefined, .searched = undefined };
            @memcpy(s.scores[0..s.plies], p.stats.scores);
            @memcpy(s.bingos[0..s.plies], p.stats.bingos);
            @memcpy(s.searched[0..s.plies], p.stats.searched);
            return s;
        }
    };

    /// The rollouts so far and the leader, and in `snaps` (as many as it
    /// holds) the candidates best first, as they stand. Safe to call while
    /// the sim runs.
    pub fn progress(self: *Sim, io: std.Io, order: []*const Play, snaps: []Snapshot) Progress {
        var res: Progress = .{ .rollouts = 0, .best = null, .win = 0, .equity = 0 };
        // Under stats_mutex, which keeps the runner from going away and a
        // plain run's last merge apart from this one.
        self.stats_mutex.lockUncancelable(io);
        defer self.stats_mutex.unlock(io);
        if (self.bai_runner) |r| {
            // The plays' statistics change at folds, under the runner's
            // lock.
            r.mutex.lockUncancelable(io);
            defer r.mutex.unlock(io);
            res.rollouts = r.total;
            self.fillProgress(&res, order, snaps);
        } else {
            // The workers' statistics merged during a plain run; otherwise
            // (before a run, or after one) the plays' are as they stand.
            if (self.plain_running) self.collectLocked(io);
            for (self.plays) |*p| res.rollouts += p.stats.win.n;
            self.fillProgress(&res, order, snaps);
        }
        return res;
    }

    fn fillProgress(self: *const Sim, res: *Progress, order: []*const Play, snaps: []Snapshot) void {
        self.ranked(order);
        for (snaps[0..@min(snaps.len, order.len)], order[0..@min(snaps.len, order.len)]) |*sn, p| sn.* = .of(p);
        if (order.len == 0 or order[0].stats.win.n == 0) return;
        res.best = order[0].move;
        res.win = order[0].stats.win.mean();
        res.equity = order[0].stats.equity.mean();
    }

    /// A best-arm run: samples are single rollouts of one play, and the
    /// runner picks which plays to roll out (mostly the leader and its
    /// closest challenger) and when the leader is told apart from the rest
    /// (Go's simBAI). Sample n of every play deals the opponent the same
    /// rack and the bag the same draws, on whichever worker it is drawn.
    pub fn runBai(self: *Sim, io: std.Io, opts: BaiOptions) !bai.Result {
        var runner = try bai.Runner(Sample).init(self.gpa, self.plays.len);
        defer runner.deinit();
        // Set and cleared under stats_mutex, which a progress report holds
        // while it reads the runner: cleared before the runner goes away.
        self.stats_mutex.lockUncancelable(io);
        self.bai_runner = &runner;
        self.stats_mutex.unlock(io);
        defer {
            self.stats_mutex.lockUncancelable(io);
            self.bai_runner = null;
            self.stats_mutex.unlock(io);
        }
        self.bai_stop = opts.stop;
        self.bai_io = io;
        defer self.bai_io = null;
        self.run_io = io;
        defer self.run_io = null;
        self.run_stop = opts.stop;
        defer self.run_stop = null;
        self.markRolloutsStart(io);
        self.rotations = 1;
        if (opts.bag_cycle and self.posterior == null and self.known_opp_len == 0) {
            const g = &self.workers[0].start;
            const unseen = g.bag.len + g.pos.racks[1 - self.initial_player].num_tiles;
            const rs = g.rackSize();
            if (unseen > rs) self.rotations = @intCast((unseen + rs - 1) / rs);
            std.debug.assert(self.rotations <= max_cycle);
        }
        // Minimums, budgets and round sizes count rollouts; a sample is
        // `rot` of them.
        const rot: u64 = self.rotations;
        const n: u64 = self.plays.len;
        var min_samples: u64 = (opts.min_samples + rot - 1) / rot;
        if (rot > 1 and min_samples < bai_min_cycles) min_samples = bai_min_cycles;
        const cb: bai.Callbacks(*Sim, Sample) = .{
            .ctx = self,
            .sample = baiSample,
            .commit = baiCommit,
            .similar = baiSimilar,
            .stop = if (opts.stop != null or self.first_round_stop != null) baiStop else null,
        };
        const run_opts: bai.Options = .{
            .delta = opts.delta,
            .sample_minimum = @intCast(min_samples),
            .cutoff = bai_cutoff,
            .sample_limit = (opts.cap_per_play * n + rot - 1) / rot,
            .best_arm_limit = if (opts.best_play_cap > 0) (opts.best_play_cap + rot - 1) / rot else 0,
            .round_size = @intCast(@max((bai.default_round_size + rot / 2) / rot, 1)),
        };
        var first_res: ?bai.Result = null;
        if (!self.enum_done) {
            self.enum_done = true;
            if (try self.prepareEnum()) |bag| {
                // The first round: every play's minimum samples, nothing
                // ending it sooner but a stop or its share of the time.
                var first = run_opts;
                first.delta = 0;
                first.cutoff = 0;
                first.best_arm_limit = 0;
                const initial = n * min_samples;
                first.sample_limit = if (run_opts.sample_limit > 0) @min(run_opts.sample_limit, initial) else initial;
                self.bai_pause = self.first_round_stop;
                const r = runner.run(io, self.workers.len, first, cb);
                self.bai_pause = null;
                first_res = try r;
                if (isSet(opts.stop)) {
                    first_res.?.status = .canceled;
                } else {
                    // Then the plays it leaves in the running, enumerated
                    // and their samples so far scored again by their
                    // endgames, and the run goes on.
                    first_res = null;
                    const order = try self.contenders(bag);
                    defer self.gpa.free(order);
                    try self.enumeratePlays(io, opts.stop, order);
                    try self.rescoreBai(io, &runner, order);
                }
            }
        }
        const res = first_res orelse try runner.run(io, self.workers.len, run_opts, cb);
        // Under stats_mutex: a progress report ranks the plays by it.
        self.stats_mutex.lockUncancelable(io);
        self.winner = res.best;
        self.stats_mutex.unlock(io);
        self.iterations = res.samples * rot / @max(n, 1);
        if (res.status != .canceled) {
            const best = try self.topUp(io, &runner, res.best, opts.stop);
            self.stats_mutex.lockUncancelable(io);
            self.winner = best;
            self.stats_mutex.unlock(io);
        }
        return res;
    }

    /// Gives every play given with `also` as many samples as the most
    /// sampled play has, once the run has stopped, so that its numbers are
    /// as good as the leaders' (Go's baiTopUp, after MAGPIE's
    /// sim_unpruned_to_winner). The samples are the play's next
    /// ones, on the same luck as the others' at the same ordinals, drawn
    /// ordinal by ordinal across the kept plays (a top-up cut short by
    /// `stop` leaves each a whole prefix) and committed in that order,
    /// whatever thread drew them. They go into the plays' statistics only.
    /// A kept play its top-up puts ahead of the winner, by the reward the
    /// run ran on, is the winner; returns the winner.
    fn topUp(self: *Sim, io: std.Io, runner: *const bai.Runner(Sample), best_in: usize, stop: ?*const std.atomic.Value(bool)) !usize {
        const gpa = self.gpa;
        const n = self.plays.len;
        var target: u64 = 0;
        for (0..n) |i| target = @max(target, runner.count(i));
        const Job = struct { arm: usize, ordinal: u64 };
        var jobs: std.ArrayList(Job) = .empty;
        defer jobs.deinit(gpa);
        const next = try gpa.alloc(u64, n);
        defer gpa.free(next);
        var open: usize = 0;
        for (self.plays, 0..) |*p, i| {
            next[i] = runner.count(i);
            if (p.also and next[i] < target) open += 1 else next[i] = target;
        }
        while (open > 0) {
            for (0..n) |i| {
                if (next[i] >= target) continue;
                try jobs.append(gpa, .{ .arm = i, .ordinal = next[i] });
                next[i] += 1;
                if (next[i] == target) open -= 1;
            }
        }
        // The top-up's rewards by play, for the winner.
        const sums = try gpa.alloc(f64, n);
        defer gpa.free(sums);
        @memset(sums, 0);
        const counts = try gpa.alloc(u64, n);
        defer gpa.free(counts);
        @memset(counts, 0);

        // In chunks, so that the held samples stay few.
        const chunk_len = @max(self.workers.len * 4, 1);
        const held = try gpa.alloc(Sample, chunk_len);
        defer gpa.free(held);
        const rewards = try gpa.alloc(f64, chunk_len);
        defer gpa.free(rewards);
        const done = try gpa.alloc(bool, chunk_len);
        defer gpa.free(done);
        var start: usize = 0;
        top: while (start < jobs.items.len) : (start += chunk_len) {
            const chunk = jobs.items[start..@min(start + chunk_len, jobs.items.len)];
            @memset(done, false);
            var claimed: std.atomic.Value(usize) = .init(0);
            // The first worker to fail records why; read after the await.
            var failing: std.atomic.Value(bool) = .init(false);
            var failed: ?anyerror = null;
            const Ctx = struct {
                sim: *Sim,
                chunk: []const Job,
                held: []Sample,
                rewards: []f64,
                done: []bool,
                claimed: *std.atomic.Value(usize),
                stop: ?*const std.atomic.Value(bool),
                failing: *std.atomic.Value(bool),
                failed: *?anyerror,

                fn run(c: *const @This(), worker: usize) void {
                    while (true) {
                        if (c.stop) |st| if (st.load(.monotonic)) return;
                        const j = c.claimed.fetchAdd(1, .monotonic);
                        if (j >= c.chunk.len) return;
                        c.rewards[j] = c.sim.baiSample(worker, c.chunk[j].arm, c.chunk[j].ordinal, &c.held[j]) catch |err| {
                            if (!c.failing.swap(true, .monotonic)) c.failed.* = err;
                            return;
                        };
                        c.done[j] = true;
                    }
                }
            };
            const ctx: Ctx = .{ .sim = self, .chunk = chunk, .held = held, .rewards = rewards, .done = done, .claimed = &claimed, .stop = stop, .failing = &failing, .failed = &failed };
            if (self.workers.len == 1) {
                ctx.run(0);
            } else {
                var group: std.Io.Group = .init;
                for (1..self.workers.len) |w| group.concurrent(io, Ctx.run, .{ &ctx, w }) catch break;
                ctx.run(0);
                group.await(io) catch {};
            }
            // In the jobs' order, up to the first not drawn; under
            // stats_mutex, which a progress report reads the plays under.
            self.stats_mutex.lockUncancelable(io);
            defer self.stats_mutex.unlock(io);
            for (chunk, 0..) |job, j| {
                if (!done[j]) {
                    // Drawn ahead of one cut short: its record is not
                    // written.
                    for (j..chunk.len) |k| if (done[k]) self.dropHeld(&held[k]);
                    break :top;
                }
                self.baiCommit(&held[j]);
                sums[job.arm] += rewards[j];
                counts[job.arm] += 1;
            }
            if (failed) |err| return err;
        }

        var best = best_in;
        var best_mean = runner.mean(best_in);
        for (self.plays, 0..) |*p, i| {
            if (!p.also or counts[i] == 0) continue;
            const c: f64 = @floatFromInt(runner.count(i));
            const mean = (runner.mean(i) * c + sums[i]) / (c + @as(f64, @floatFromInt(counts[i])));
            if (mean > best_mean) {
                best = i;
                best_mean = mean;
            }
        }
        return best;
    }

    /// Frees a held sample's record that won't be written.
    fn dropHeld(self: *Sim, held: *const Sample) void {
        const id = held.log orelse return;
        const io = self.bai_io;
        if (io) |x| self.log_held_mutex.lockUncancelable(x);
        defer if (io) |x| self.log_held_mutex.unlock(x);
        if (self.log_held.items[id]) |b| self.gpa.free(b);
        self.log_held.items[id] = null;
    }

    fn baiSample(self: *Sim, worker: usize, arm: usize, ordinal: u64, held: *Sample) anyerror!f64 {
        return self.drawSample(worker, arm, ordinal, held, true);
    }

    /// A best-arm run's enumerated plays (those of `order` scored): their
    /// samples so far drawn again, now meeting their endgames, into their
    /// statistics and the runner's, as if they had been enumerated from
    /// the start. Their summaries and rollout logs keep the rollouts as
    /// they were made. Between runs, on worker 0.
    fn rescoreBai(self: *Sim, io: std.Io, runner: *bai.Runner(Sample), order: []const u32) !void {
        // A progress report reads the plays' statistics under the
        // runner's lock.
        runner.mutex.lockUncancelable(io);
        defer runner.mutex.unlock(io);
        var values: std.ArrayList(f64) = .empty;
        defer values.deinit(self.gpa);
        for (order) |i| {
            if (self.plays[i].exact == null) continue;
            const p = &self.plays[i];
            p.stats.reset();
            values.clearRetainingCapacity();
            for (0..@intCast(runner.count(i))) |o| {
                var held: Sample = undefined;
                try values.append(self.gpa, try self.drawSample(0, i, o, &held, false));
                for (held.rollouts[0..held.n]) |*r| p.stats.add(r);
            }
            try runner.rescore(i, values.items);
        }
    }

    /// Sample `ordinal` of play `arm` on `worker`: its rollouts, held, and
    /// its reward; with `log`, its record held for the rollout log.
    fn drawSample(self: *Sim, worker: usize, arm: usize, ordinal: u64, held: *Sample, log: bool) anyerror!f64 {
        const w = &self.workers[worker];
        var buf: [40]u8 = undefined;
        buf[0..32].* = self.bai_seed;
        std.mem.writeInt(u64, buf[32..40], ordinal, .big);
        var seed: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(&buf, &seed, .{});
        // A cycle: the same shuffle of the unseen tiles, moved round by a
        // rack for each rollout. The sample is the rollouts' mean.
        var sum: f64 = 0;
        held.n = @intCast(self.rotations);
        held.log = null;
        for (0..self.rotations) |rotation| {
            var rng: Rng = .init(seed);
            // An inferred leave is drawn from the sample's source too.
            const known: []const MachineLetter = if (self.posterior) |*p| p.draw(&rng) else self.knownOpp();
            w.dealSeeded(rng, rotation, known);
            w.log_plays.clearRetainingCapacity();
            const start = if (self.bai_io) |io| std.Io.Timestamp.now(io, .awake) else null;
            var r = try w.rollout(arm);
            if (start) |t| r.ns = elapsedNs(self.bai_io.?, t);
            held.rollouts[rotation] = r;
            // A cycle's first rollout is its record (and says nothing of
            // the opponent's rack, which a cycle deals at random).
            if (log and self.log != null and rotation == 0) held.log = try self.holdRecord(w, ordinal, if (self.rotations == 1) known else &.{});
            sum += baiReward(r.win, r.equity + @as(f64, @floatFromInt(self.initial_spread)), default_bai_spread_weight);
        }
        return if (self.rotations == 1) sum else sum / @as(f64, @floatFromInt(self.rotations));
    }

    /// A best-arm sample's record, held until the sample folds; its index
    /// in log_held.
    fn holdRecord(self: *Sim, w: *Worker, ordinal: u64, inferred: []const MachineLetter) Allocator.Error!u32 {
        const log = self.log.?;
        var aw: std.Io.Writer.Allocating = .init(self.gpa);
        defer aw.deinit();
        rollout_log.writeStart(&aw.writer, ordinal, true) catch return error.OutOfMemory;
        aw.writer.writeAll(w.log_plays.items) catch return error.OutOfMemory;
        rollout_log.writeEnd(&aw.writer, log.ld, w.index, inferred) catch return error.OutOfMemory;
        const bytes = try aw.toOwnedSlice();
        errdefer self.gpa.free(bytes);
        if (self.bai_io) |io| self.log_held_mutex.lockUncancelable(io);
        defer if (self.bai_io) |io| self.log_held_mutex.unlock(io);
        try self.log_held.append(self.gpa, bytes);
        return @intCast(self.log_held.items.len - 1);
    }

    fn baiCommit(self: *Sim, held: *const Sample) void {
        if (held.log) |id| {
            const io = self.bai_io;
            if (io) |x| self.log_held_mutex.lockUncancelable(x);
            const bytes = self.log_held.items[id];
            self.log_held.items[id] = null;
            if (io) |x| self.log_held_mutex.unlock(x);
            if (bytes) |b| {
                self.log.?.write(io, b);
                self.gpa.free(b);
            }
        }
        for (held.rollouts[0..held.n]) |*r| {
            self.plays[r.play].stats.add(r);
            if (self.summarize and !self.summary_failed) {
                const rec = r.record();
                self.bai_summary.?.add(r.play, &rec) catch {
                    self.summary_failed = true;
                };
            }
        }
    }

    fn baiSimilar(self: *Sim, a: usize, b: usize) bool {
        // A play the caller asked to keep has to be beaten on its own.
        if (self.plays[a].also or self.plays[b].also) return false;
        return similarPlays(&self.plays[a].move, &self.plays[b].move);
    }

    fn baiStop(self: *Sim) bai.Status {
        if (isSet(self.bai_stop) or isSet(self.bai_pause)) return .canceled;
        return .none;
    }

    /// The plays best first (sortPlaysByWinRate with the ignored plays
    /// last; plays the comparison can't separate keep their order).
    pub fn ranked(self: *const Sim, out: []*const Play) void {
        std.debug.assert(out.len == self.plays.len);
        var n: usize = 0;
        for (self.plays) |*p| {
            if (!p.ignored) {
                out[n] = p;
                n += 1;
            }
        }
        const active = n;
        for (self.plays) |*p| {
            if (p.ignored) {
                out[n] = p;
                n += 1;
            }
        }
        const S = struct {
            fn lt(_: void, a: *const Play, b: *const Play) bool {
                return ranksAbove(a, b);
            }
        };
        std.sort.insertion(*const Play, out[0..active], {}, S.lt);
        std.sort.insertion(*const Play, out[active..], {}, S.lt);
        // A best-arm run's pick goes first: the best by the reward it ran
        // on, which can differ from the order above between plays it
        // could not tell apart.
        const w = &self.plays[self.winner orelse return];
        if (w.ignored) return;
        const i = std.mem.indexOfScalar(*const Play, out, w).?;
        std.mem.copyBackwards(*const Play, out[1 .. i + 1], out[0..i]);
        out[0] = w;
    }
};

/// One of a sim's workers: its game copies, generator and random source.
pub const Worker = struct {
    sim: *Sim,
    /// The position after this iteration's opponent rack was dealt: where
    /// every rollout starts.
    start: Game,
    /// The game a rollout is played on.
    work: Game,
    /// The worker's random source. It carries on from rollout to rollout
    /// (the games are reset, it isn't).
    rng: Rng,
    gen: *movegen.Generator,
    /// The rollout generator's memory of best plays by rack.
    carry: *carry_mod.Carry,
    /// The rollout games' memory of cross-sets by the words beside a
    /// square.
    cross_cache: *cross_set.Cache,
    /// Tests: a generator without the memory that checks every rollout
    /// move the memory helped find.
    check: ?*movegen.Generator = null,
    /// Plain runs: this worker's statistics, merged into the plays' when
    /// they are read, and the lock that keeps a reader out of them.
    stats: []PlayStats,
    stat_buf: []Stat,
    mutex: std.Io.Mutex = .init,
    nodes: atomic64.Value(u64) = .init(0),
    /// Endgame leaves: the searches' caches.
    leaf_workspace: ?endgame.Workspace = null,
    leaf_solver: ?*endgame.Solver = null,
    /// The line of the last leaf.
    leaf_line: [leaf_line_max]Move = undefined,
    /// Plain runs, with summaries: this worker's (under `mutex`).
    summary: ?summary_mod.Summary = null,
    /// With a rollout log: this worker's index (Go's thread), the record
    /// being written, the plays rolled out so far in it, the opponent's
    /// tiles dealt from what was known or inferred, and the rollout's
    /// moves.
    index: usize = 0,
    log_record: std.ArrayList(u8) = .empty,
    log_plays: std.ArrayList(u8) = .empty,
    log_known: [tiles.max_rack_size]MachineLetter = undefined,
    log_known_len: usize = 0,
    log_first: rollout_log.Ply = undefined,
    log_plies: [max_plies]rollout_log.Ply = undefined,

    fn init(self: *Worker, sim: *Sim, g: *const Game, seed: [32]u8) Allocator.Error!void {
        const gpa = sim.gpa;
        const a = try allocStats(gpa, sim.plays.len, sim.plies);
        errdefer {
            gpa.free(a.buf);
            gpa.free(a.stats);
        }
        const gen = try gpa.create(movegen.Generator);
        errdefer gpa.destroy(gen);
        // Each rollout points the generator at its own board first.
        gen.* = .init(gpa, @constCast(&g.pos.board), g.pos.lexicon.kwg, g.pos.dist);
        gen.word_map = g.pos.word_map;
        gen.rit = g.pos.rit;
        errdefer gen.deinit();
        const carry = try gpa.create(carry_mod.Carry);
        errdefer gpa.destroy(carry);
        carry.* = .init(gpa);
        gen.carry = carry;
        errdefer carry.deinit();
        const cross_cache = try gpa.create(cross_set.Cache);
        errdefer gpa.destroy(cross_cache);
        cross_cache.* = try .init(gpa, cross_set.Cache.default_index_bits);
        self.* = .{
            .sim = sim,
            .start = g.*,
            .work = undefined,
            .rng = .init(seed),
            .gen = gen,
            .carry = carry,
            .cross_cache = cross_cache,
            .stats = a.stats,
            .stat_buf = a.buf,
        };
        self.start.paired = false;
        self.start.cross_cache = cross_cache;
        self.start.bag.fixed_order = true;
    }

    /// Lets go of the endgame leaves' solver and caches, which only the
    /// rollouts use; made again if more are needed.
    fn releaseLeaves(self: *Worker) void {
        if (self.leaf_solver) |ls| ls.deinit();
        self.leaf_solver = null;
        if (self.leaf_workspace) |*w| w.deinit();
        self.leaf_workspace = null;
    }

    fn deinit(self: *Worker) void {
        const gpa = self.sim.gpa;
        self.releaseLeaves();
        if (self.summary) |*sm| sm.deinit();
        self.log_record.deinit(gpa);
        self.log_plays.deinit(gpa);
        self.cross_cache.deinit(gpa);
        gpa.destroy(self.cross_cache);
        self.carry.deinit();
        gpa.destroy(self.carry);
        self.gen.deinit();
        gpa.destroy(self.gen);
        gpa.free(self.stat_buf);
        gpa.free(self.stats);
        self.* = undefined;
    }

    /// Plain runs: iterations until the options say to stop.
    fn loop(self: *Worker, io: ?std.Io, opts: RunOptions, failed: *std.atomic.Value(bool)) void {
        const sim = self.sim;
        while (true) {
            if (isSet(opts.stop) or isSet(opts.pause)) return;
            if (failed.load(.monotonic)) return;
            const n = sim.claimed.fetchAdd(1, .monotonic);
            if (opts.iterations > 0 and n >= opts.iterations) return;
            self.iterate(io, n) catch {
                // (Memory is the only way it fails.)
                failed.store(true, .monotonic);
                return;
            };
            _ = sim.finished.fetchAdd(1, .monotonic);
        }
    }

    /// One iteration (number `iteration`, counting from 0) into this
    /// worker's statistics (locked as each rollout's result goes in, when
    /// there is `io`), and with a rollout log its record.
    pub fn iterate(self: *Worker, io: ?std.Io, iteration: u64) Allocator.Error!void {
        self.dealOpponent();
        self.log_plays.clearRetainingCapacity();
        defer if (self.sim.log) |log| self.writeRecord(io, log, iteration) catch log.fail(io);
        for (self.sim.plays, self.stats, 0..) |*p, *ws, i| {
            if (p.ignored) continue;
            const start = if (io) |x| std.Io.Timestamp.now(x, .awake) else null;
            var r = try self.rollout(i);
            if (start) |t| r.ns = elapsedNs(io.?, t);
            if (io) |x| self.mutex.lockUncancelable(x);
            defer if (io) |x| self.mutex.unlock(x);
            ws.add(&r);
            if (self.summary) |*sm| {
                const rec = r.record();
                try sm.add(i, &rec);
            }
        }
    }

    /// A plain run's record of an iteration: every play's rollout.
    fn writeRecord(self: *Worker, io: ?std.Io, log: *rollout_log.Log, iteration: u64) Allocator.Error!void {
        const gpa = self.sim.gpa;
        self.log_record.clearRetainingCapacity();
        var aw: std.Io.Writer.Allocating = .fromArrayList(gpa, &self.log_record);
        defer self.log_record = aw.toArrayList();
        const w = &aw.writer;
        rollout_log.writeStart(w, iteration, self.log_plays.items.len > 0) catch return error.OutOfMemory;
        w.writeAll(self.log_plays.items) catch return error.OutOfMemory;
        rollout_log.writeEnd(w, log.ld, self.index, self.log_known[0..self.log_known_len]) catch return error.OutOfMemory;
        log.write(io, aw.written());
    }

    /// The last rollout's play, as the log has it, after the others in
    /// log_plays.
    fn logPlay(self: *Worker, n_plies: usize, win: f64) Allocator.Error!void {
        const log = self.sim.log.?;
        var aw: std.Io.Writer.Allocating = .fromArrayList(self.sim.gpa, &self.log_plays);
        defer self.log_plays = aw.toArrayList();
        rollout_log.writePlay(&aw.writer, log.ld, &self.log_first, self.log_plies[0..n_plies], win) catch return error.OutOfMemory;
    }

    /// Throws the opponent's rack in and deals a new one (SetRandomRack
    /// with nothing known: Bag.Redraw).
    fn dealOpponent(self: *Worker) void {
        const g = &self.start;
        const opp = 1 - self.sim.initial_player;
        if (self.sim.posterior != null or self.sim.known_opp_len > 0) {
            // An inferred leave, drawn from the worker's source, or the
            // tiles known, and the rest of the rack (SetRandomRack with
            // known tiles).
            g.rng = self.rng;
            const known = if (self.sim.posterior) |*p| p.draw(&g.rng) else self.sim.knownOpp();
            @memcpy(self.log_known[0..known.len], known);
            self.log_known_len = known.len;
            var extra: [tiles.max_rack_size]MachineLetter = undefined;
            _ = g.setRandomRack(opp, known, &extra) catch unreachable;
            self.rng = g.rng;
            return;
        }
        self.log_known_len = 0;
        var old: [tiles.max_alphabet_size]MachineLetter = undefined;
        const n = g.pos.racks[opp].tiles(&old);
        g.rng = self.rng;
        g.putBack(old[0..n]);
        var drawn: [tiles.max_rack_size]MachineLetter = undefined;
        const k = g.drawAtMost(drawn[0..g.rackSize()]);
        g.pos.racks[opp] = .fromLetters(drawn[0..k]);
        self.rng = g.rng;
    }

    /// Deals the opponent a rack from the unseen tiles put in order and
    /// shuffled with `rng`, which the bag then draws with
    /// (SetRandomRackSeeded with nothing known; with a rotation,
    /// SetRandomRackCycled: the order moved round to the right by that many
    /// racks first).
    fn dealSeeded(self: *Worker, rng: Rng, rotation: usize, known: []const MachineLetter) void {
        const g = &self.start;
        const opp = 1 - self.sim.initial_player;
        var old: [tiles.max_alphabet_size]MachineLetter = undefined;
        const n = g.pos.racks[opp].tiles(&old);
        // Go puts them back with the last sample's source, but sorts the
        // bag next, which undoes any order that gave.
        g.bag.putBack(old[0..n]);
        std.mem.sort(MachineLetter, g.bag.tiles[0..g.bag.len], {}, std.sort.asc(MachineLetter));
        g.rng = rng;
        g.bag.shuffle(&g.rng);
        if (rotation > 0) {
            const t = g.bag.tiles[0..g.bag.len];
            const k = rotation * g.rackSize() % @max(t.len, 1);
            if (k > 0) {
                std.mem.reverse(MachineLetter, t);
                std.mem.reverse(MachineLetter, t[0..k]);
                std.mem.reverse(MachineLetter, t[k..]);
            }
        }
        if (known.len > 0) {
            // The known tiles out (the bag rebuilt and shuffled again), then
            // the rest of the rack from the end as it lies.
            g.removeTiles(known) catch unreachable;
            var rack: [tiles.max_rack_size]MachineLetter = undefined;
            @memcpy(rack[0..known.len], known);
            const want = @max(n, g.rackSize()) - known.len;
            const k = g.drawAtMost(rack[known.len..][0..@min(want, g.rackSize() - known.len)]);
            g.pos.racks[opp] = .fromLetters(rack[0 .. known.len + k]);
            self.rng = g.rng;
            return;
        }
        var drawn: [tiles.max_rack_size]MachineLetter = undefined;
        const k = g.drawAtMost(drawn[0..g.rackSize()]);
        g.pos.racks[opp] = .fromLetters(drawn[0..k]);
        self.rng = g.rng;
    }

    /// Plays play `index` from the start position and rolls the game out.
    fn rollout(self: *Worker, index: usize) Allocator.Error!Rollout {
        const sim = self.sim;
        const g = &self.work;
        g.* = self.start;
        g.rng = self.rng;
        defer self.rng = g.rng;
        self.gen.board = &g.pos.board;

        var r: Rollout = .{ .play = @intCast(index) };
        const logging = sim.log != null;
        if (logging) {
            const m = &sim.plays[index].move;
            const rack = g.pos.racks[g.on_turn];
            self.log_first = .{ .played = .of(m, &g.pos.board), .score = m.score, .rack = rack, .leave = m.leave(&rack, g.pos.dist), .bingo = isBingo(m) };
        }
        g.play(&sim.plays[index].move);
        _ = self.nodes.fetchAdd(1, .monotonic);
        // An enumerated play: its endgames were all searched before the
        // rollouts, and the play is scored by them all.
        var leaf: ?Leaf = if (sim.plays[index].exact) |*ex| sim.exactLeaf(ex, &g.pos.racks[1 - sim.initial_player]) else null;
        if (leaf == null) for (0..sim.plies) |ply| {
            const on_turn = g.on_turn;
            if (!g.playing) break;
            if (sim.leaves != null and g.tilesInBag() == 0) {
                // The bag is empty: search the endgame rather than play it
                // out with static moves.
                const sp = g.pos.scores[on_turn] - g.pos.scores[1 - on_turn];
                if (sp <= sim.leaf_margin and sp >= -sim.leaf_margin) {
                    leaf = try self.endgameLeaf(g);
                    if (leaf != null) break;
                }
            }
            const rack = g.pos.racks[on_turn];
            const best = try self.bestStaticTurn(g);
            if (sim.summarize) {
                r.played[ply] = .of(&best.move, &g.pos.board);
                if (ply == 0) r.opp_rack = rack;
            }
            if (logging) self.log_plies[ply] = .{ .played = .of(&best.move, &g.pos.board), .score = best.move.score, .rack = rack, .leave = best.move.leave(&rack, g.pos.dist), .bingo = isBingo(&best.move) };
            if (ply + 1 == sim.plies) g.playLast(&best.move) else g.play(&best.move);
            _ = self.nodes.fetchAdd(1, .monotonic);
            if (ply + 2 >= sim.plies) {
                // Our last turn or the opponent's: count what they keep.
                const leave = best.move.leave(&rack, g.pos.dist);
                var buf: [tiles.max_alphabet_size]MachineLetter = undefined;
                const v = if (g.pos.leaves) |klv| klv.leaveValue(buf[0..leave.tiles(&buf)]) else 0;
                if (on_turn == sim.initial_player) r.leftover += v else r.leftover -= v;
                if (logging) self.log_plies[ply].leftover = v;
            }
            r.scores[ply] = best.move.score;
            if (best.move.kind == .play and best.move.tiles_played == g.rackSize()) r.bingos |= @as(u32, 1) << @intCast(ply);
            r.plies += 1;
        };
        if (leaf == null and sim.leaf_last and sim.leaves != null and g.playing and g.tilesInBag() == 0) {
            // The last ply emptied the bag: search that endgame too.
            const sp = g.pos.scores[g.on_turn] - g.pos.scores[1 - g.on_turn];
            if (sp <= sim.leaf_margin and sp >= -sim.leaf_margin) leaf = try self.endgameLeaf(g);
        }
        const ip = sim.initial_player;
        const spread = g.pos.scores[ip] - g.pos.scores[1 - ip];
        // The rollout log has the plies played on, not the line's.
        const played_on = r.plies;
        if (leaf) |l| {
            // The search's line goes on as the rollout's next plies, so
            // that the play's figures by ply go on past the empty bag.
            for (l.line) |*m| {
                if (r.plies >= sim.plies or !g.playing) break;
                const ply = r.plies;
                if (sim.summarize) {
                    r.played[ply] = .of(m, &g.pos.board);
                    if (ply == 0) r.opp_rack = g.pos.racks[g.on_turn];
                }
                r.scores[ply] = m.score;
                if (m.kind == .play and m.tiles_played == game_mod.rack_tile_limit) r.bingos |= @as(u32, 1) << @intCast(ply);
                r.searched |= @as(u32, 1) << @intCast(ply);
                if (ply + 1 == sim.plies) g.playLast(m) else g.play(m);
                r.plies += 1;
            }
            // Scored at the empty bag by the search: who wins, and the
            // final spread it reaches (not the spread the endgame starts
            // from, which leaves out what moving first in it is worth, and
            // so flatters the play that empties the bag), no leftover.
            r.leftover = 0;
            r.equity = l.equity orelse @floatFromInt(l.final - sim.initial_spread);
            r.win = l.win;
            r.leaf = true;
            if (logging) try self.logPlay(played_on, r.win);
            return r;
        }
        r.equity = @as(f64, @floatFromInt(spread - sim.initial_spread)) + r.leftover;
        const unseen = g.tilesInBag() + g.pos.racks[1 - ip].num_tiles;
        r.win = sim.win_table.rolloutWin(spread, r.leftover, !g.playing, unseen, sim.plies % 2 == 0);
        if (logging) try self.logPlay(r.plies, r.win);
        return r;
    }

    /// The empty-bag position of `g` scored for the sim's player by a
    /// result-only search (see leaf_max_bag); null if the search gave up,
    /// the rollout then playing on. `g` is left as it was.
    fn endgameLeaf(self: *Worker, g: *const Game) Allocator.Error!?Leaf {
        const sim = self.sim;
        const lv = sim.leaves.?;
        const on = g.on_turn;
        if (g.pos.racks[on].num_tiles == 0 or g.pos.racks[1 - on].num_tiles == 0) return null;
        const pos = leafPosition(g);
        const spread = pos.scores[0] - pos.scores[1];
        const key = leafKey(lv, &pos);
        var line: []const Move = &.{};
        const io = sim.run_io;
        const kept = blk: {
            if (io) |x| sim.leaf_mutex.lockUncancelable(x);
            defer if (io) |x| sim.leaf_mutex.unlock(x);
            break :blk sim.leaf_store.get(key, &self.leaf_line);
        };
        const final = if (kept) |k| hit: {
            _ = sim.leaf_hits.fetchAdd(1, .monotonic);
            line = self.leaf_line[0..k.len];
            break :hit k.final;
        } else blk: {
            _ = sim.leaf_searches.fetchAdd(1, .monotonic);
            const started = if (io) |x| std.Io.Timestamp.now(x, .awake) else null;
            defer if (started) |t| {
                _ = sim.leaf_ns.fetchAdd(elapsedNs(io.?, t), .monotonic);
            };
            // Stopped (the time is up), the search gives up at once rather
            // than at its position limit (seconds, on a slow machine), and
            // the rollout plays on with static moves.
            const v = try self.searchLeafUntil(&pos, sim.leaf_depth, sim.run_stop, &line);
            if (v == leaf_failed) {
                const stopped = if (sim.run_stop) |st| st.load(.monotonic) else false;
                // Not this endgame's result: nothing is kept.
                if (stopped) return null;
                _ = sim.leaf_failures.fetchAdd(1, .monotonic);
            }
            break :blk if (v == leaf_failed) v else v + spread;
        };
        if (kept == null) try sim.keepLeaf(key, final, line);
        if (final == leaf_failed) return null;
        const win: f64 = if (final > 0) 1 else if (final < 0) 0 else 0.5;
        if (on != sim.initial_player) return .{ .win = 1 - win, .final = -final, .line = line };
        return .{ .win = win, .final = final, .line = line };
    }

    /// The endgame of `g` as the solver takes it: the player on turn first.
    fn leafPosition(g: *const Game) Position {
        const on = g.on_turn;
        var pos = g.pos;
        pos.racks = .{ g.pos.racks[on], g.pos.racks[1 - on] };
        pos.scores = .{ g.pos.scores[on], g.pos.scores[1 - on] };
        pos.scoreless_turns = g.scoreless_turns;
        pos.max_scoreless_turns = g.max_scoreless_turns;
        pos.last_move = null;
        return pos;
    }

    /// Searches one endgame of an enumerated play (Sim.enumerateLeaves):
    /// the play made with the opponent holding the job's split of the
    /// `unseen` tiles, the player drawing the rest.
    fn enumJob(self: *Worker, job: *Sim.EnumJob, unseen: *const tiles.Rack) Allocator.Error!void {
        const sim = self.sim;
        const g = &self.work;
        g.* = self.start;
        self.gen.board = &g.pos.board;
        const opp = 1 - sim.initial_player;
        const split = &sim.enum_splits[job.split];
        g.pos.racks[opp] = split.opp;
        // The bag: what the opponent doesn't hold, drawn whole by the play.
        g.bag.len = 0;
        for (unseen.counts, split.opp.counts, 0..) |u, o, ml| {
            for (0..u - o) |_| {
                g.bag.tiles[g.bag.len] = @intCast(ml);
                g.bag.len += 1;
            }
        }
        g.play(&sim.plays[job.play].move);
        std.debug.assert(g.tilesInBag() == 0 and g.on_turn == opp);
        const pos = leafPosition(g);
        const spread = pos.scores[0] - pos.scores[1];
        // Endgames further apart than the margin are taken to be decided,
        // and played out greedily.
        const depth: u32 = if (spread <= sim.leaf_margin and spread >= -sim.leaf_margin) sim.leaf_enum_depth else 0;
        var line: []const Move = &.{};
        const stop = sim.enum_stop;
        var v: i32 = leaf_failed;
        if (sim.leaf_enum_close > 0 and depth > leaf_plies) {
            // A quick search first: only an endgame it finds close is
            // searched deeper.
            v = try self.searchLeafUntil(&pos, leaf_plies, stop, &line);
            if (v != leaf_failed and @abs(v + spread) <= sim.leaf_enum_close) v = leaf_failed;
            if (v == leaf_failed) v = try self.searchLeafUntil(&pos, depth, stop, &line) else _ = sim.enum_quick.fetchAdd(1, .monotonic);
        } else v = try self.searchLeafUntil(&pos, depth, stop, &line);
        // Out of time: the play is sampled.
        if (stop) |st| if (st.load(.monotonic)) return;
        // A searched endgame is kept for the rollouts as well: those of a
        // play the enumeration runs out of time for read it rather than
        // search it again (as deep as the enumeration searched it).
        if (v != leaf_failed and depth > 0) try sim.keepLeaf(leafKey(sim.leaves.?, &pos), v + spread, line);
        if (v == leaf_failed and depth > 0) v = try self.searchLeaf(&pos, 0, &line);
        // (A playout always gives a value: both players hold tiles.)
        if (v == leaf_failed) return;
        // The opponent's gain is the sim's player's loss.
        job.final = -(v + spread);
        const n = @min(line.len, leaf_line_max);
        @memcpy(job.line[0..n], line[0..n]);
        job.len = @intCast(n);
        job.done = true;
        _ = sim.enum_finished.fetchAdd(1, .monotonic);
    }

    /// Searches the endgame `pos` (the player on turn first) `depth`
    /// plies deep, as the leaves are searched (see leaf_max_bag), deepening
    /// a ply or two at a time: what the player on turn gains on the spread
    /// by the game's end, and its line in `line` (in the worker's
    /// leaf_line). A search Sim.leaf_nodes stops is valued by the deepest
    /// depth it finished; leaf_failed if it finished none.
    fn searchLeaf(self: *Worker, pos: *const Position, depth: u32, line: *[]const Move) Allocator.Error!i32 {
        return self.searchLeafUntil(pos, depth, null, line);
    }

    /// searchLeaf, given up (leaf_failed) if `stop` is set while it
    /// searches.
    fn searchLeafUntil(self: *Worker, pos: *const Position, depth: u32, stop: ?*const std.atomic.Value(bool), line: *[]const Move) Allocator.Error!i32 {
        const sim = self.sim;
        const lv = sim.leaves.?;
        line.* = &.{};
        if (self.leaf_workspace == null) {
            self.leaf_workspace = .init(sim.gpa);
            self.leaf_workspace.?.lane_bits = leaf_lane_bits;
            self.leaf_workspace.?.play_bits = leaf_play_bits;
        }
        // A quick result-only search: no pruned word graph (a 2-ply
        // search costs less than making one), only the value, and no
        // sure bounds. A forced pass takes no ply, and the playouts
        // count what going out earns, as in MAGPIE's searches (Go's
        // spent a ply on the pass and picked by score alone, and
        // misjudged who wins far more often).
        const opts: endgame.Options = .{
            .first_win = true,
            .sure_out = false,
            .precise_pure = false,
            .clear_tt = false,
            .pruned_kwg = false,
            .node_limit = sim.leaf_nodes,
            .complete_line = false,
            // Deepening: a search stopped short has the depths before it,
            // and each depth orders the next one's moves (without it, the
            // leaves' searches took twice as long or more).
        };
        // One solver for the worker's leaves, readied for each (as the
        // pre-endgame's threads keep theirs): making one allocates its
        // memos and buffers afresh, which cost the sim more than many
        // of its searches.
        const solver = if (self.leaf_solver) |ls| reuse: {
            ls.reset(pos, opts);
            break :reuse ls;
        } else make: {
            self.leaf_solver = endgame.Solver.initIn(sim.gpa, pos, lv.zobrist, lv.tt, opts, &self.leaf_workspace.?, 0) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return leaf_failed,
            };
            break :make self.leaf_solver.?;
        };
        solver.stop = stop;
        defer solver.stop = null;
        if (depth == 0) {
            return solver.playoutValue() catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return leaf_failed,
            };
        }
        const res = solver.solve(depth, null, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return leaf_failed,
        };
        if (stop) |st| if (st.load(.monotonic)) return leaf_failed;
        // A search the node limit stopped: its deepest finished depth.
        if (res.depth == 0) return leaf_failed;
        // The line the search found: the rollout's next plies.
        const n = try solver.lineMoves(&res.line, &self.leaf_line);
        line.* = self.leaf_line[0..n];
        return res.value;
    }

    /// The best static move for the player on turn (GenBestStaticTurn).
    fn bestStaticTurn(self: *Worker, g: *Game) Allocator.Error!movegen.Generator.Best {
        if (g.pos.omgnums) return @import("../omgnums/engine.zig").bestTurn(self.sim.gpa, g);
        const ex = g.exchangeRules();
        self.gen.max_can_exchange = ex.max;
        const ctx = g.equityContext();
        var rack = g.pos.racks[g.on_turn];
        const best = try self.gen.genBest(&rack, ex.allowed, &ctx);
        if (self.check) |check| {
            check.board = &g.pos.board;
            check.max_can_exchange = ex.max;
            var r = g.pos.racks[g.on_turn];
            const want = try check.genBest(&r, ex.allowed, &ctx);
            const eq = @import("../equity/equity.zig");
            if (want.equity != best.equity or eq.tiebreaksBetter(&want.move, &best.move) or eq.tiebreaksBetter(&best.move, &want.move)) {
                std.debug.print("carry found {any} ({d}), plain generation {any} ({d})\n", .{ best.move, best.equity, want.move, want.equity });
                @panic("best-move memory changed the best move");
            }
        }
        return best;
    }
};

// Tests ----------------------------------------------------------------------

const testing = std.testing;
const testdata = @import("../testing/testdata.zig");

test "welford statistics" {
    var s: Stat = .{};
    try testing.expectEqual(0, s.mean());
    try testing.expectEqual(0, s.variance());
    for ([_]f64{ 2, 4, 4, 4, 5, 5, 7, 9 }) |v| s.push(v);
    try testing.expectEqual(5, s.mean());
    try testing.expectApproxEqAbs(32.0 / 7.0, s.variance(), 1e-12);
    try testing.expectApproxEqAbs(@sqrt(32.0 / 7.0 / 8.0), s.stdErr(), 1e-12);
}

test "rollout win lookup" {
    const t = try testing.allocator.create(WinTable);
    defer testing.allocator.destroy(t);
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(testing.allocator);
    try text.appendSlice(testing.allocator, "header\n");
    var s: i32 = max_win_spread;
    while (s >= -max_win_spread) : (s -= 1) {
        try text.print(testing.allocator, "{d}", .{s});
        // Win chance by spread only, plus a hint of the unseen count.
        for (0..max_win_unseen + 1) |u| {
            const v = 0.5 + @as(f64, @floatFromInt(s)) / 1000.0 + @as(f64, @floatFromInt(u)) / 1e6;
            try text.print(testing.allocator, ",{d:.6}", .{v});
        }
        try text.append(testing.allocator, '\n');
    }
    try t.parse(text.items);
    // Game over: decided by the spread.
    try testing.expectEqual(1.0, t.rolloutWin(3, -10, true, 20, false));
    try testing.expectEqual(0.5, t.rolloutWin(0, 10, false, 0, false));
    try testing.expectEqual(0.0, t.rolloutWin(-1, 0, false, 0, true));
    // Odd plies: our side of the table; the leftover is rounded in.
    const f32v = struct {
        fn v(spread: i32, u: u32) f64 {
            return @as(f32, @floatCast(0.5 + @as(f64, @floatFromInt(spread)) / 1000.0 + @as(f64, @floatFromInt(u)) / 1e6));
        }
    }.v;
    try testing.expectApproxEqAbs(f32v(23, 10), t.rolloutWin(20, 2.6, false, 10, false), 1e-6);
    // Even plies: the opponent's side, flipped.
    try testing.expectApproxEqAbs(1 - f32v(-20, 10), t.rolloutWin(20, 0, false, 10, true), 1e-6);
    // Clamped spread and unseen count.
    try testing.expectApproxEqAbs(f32v(300, 93), t.rolloutWin(900, 0, false, 100, false), 1e-6);
    try testing.expectError(error.InvalidData, t.parse("header\n1,0.5\n"));
}

test "thread seeds" {
    // sha256 of 32 zero bytes, turn 0 and thread 0, as Go's makeRNGs
    // derives it.
    var buf: [48]u8 = @splat(0);
    var want: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(&buf, &want, .{});
    try testing.expectEqual(want, threadSeed(@splat(0), 0, 0));
    buf[47] = 1;
    std.crypto.hash.sha2.Sha256.hash(&buf, &want, .{});
    try testing.expectEqual(want, threadSeed(@splat(0), 0, 1));
}

test "sim ranks a clearly better play first and repeats with a seed" {
    var store = testdata.store();
    defer store.deinit();
    var pos = try testdata.position(&store,
        \\15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 lex NWL20;
    );
    const wt = try testing.allocator.create(WinTable);
    defer testing.allocator.destroy(wt);
    const csv = try testdata.loadFile("strategy/default/winpct.csv");
    defer testing.allocator.free(csv);
    try wt.parse(csv);

    // A bingo against a pass.
    var g = try Game.fromPosition(&pos, @splat(3));
    var gen = movegen.Generator.init(testing.allocator, &pos.board, pos.lexicon.kwg, pos.dist);
    defer gen.deinit();
    var rack = pos.racks[0];
    try gen.genAll(&rack, false);
    var bingo: ?Move = null;
    for (gen.plays.items) |m| {
        if (m.kind == .play and m.tiles_played == 7) bingo = m;
    }
    const moves = [_]Move{ .pass(), bingo.? };

    var results: [2][2]f64 = undefined;
    for (&results) |*r| {
        var sim = try Sim.create(testing.allocator, &g, @splat(3), 0, &moves, 2, wt, 1);
        defer sim.destroy();
        for (0..40) |_| try sim.iterate();
        var order: [2]*const Play = undefined;
        sim.ranked(&order);
        try testing.expectEqual(.play, order[0].move.kind);
        try testing.expectEqual(40, sim.plays[1].stats.win.n);
        try testing.expectEqual(2 * 40 * 3, sim.nodes());
        r.* = .{ sim.plays[0].stats.equity.mean(), sim.plays[1].stats.win.mean() };
    }
    try testing.expectEqual(results[0], results[1]);
}

test "the best-move memory finds the moves a plain generation finds" {
    var store = testdata.store();
    defer store.deinit();
    const wt = try testing.allocator.create(WinTable);
    defer testing.allocator.destroy(wt);
    const csv = try testdata.loadFile("strategy/default/winpct.csv");
    defer testing.allocator.free(csv);
    try wt.parse(csv);
    // Positions from a static game: early, middle and late.
    var pos = try testdata.position(&store,
        \\15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL20;
    );
    for ([_]bool{ false, true }) |word_maps| {
        pos.word_map = if (word_maps) try store.wordMap(@import("build_options").data_path, "NWL20", pos.lexicon, pos.dist) else null;
        var g: Game = .start(&pos, @splat(9), false);
        var gen = movegen.Generator.init(testing.allocator, &g.pos.board, pos.lexicon.kwg, pos.dist);
        defer gen.deinit();
        gen.word_map = pos.word_map;
        var check = movegen.Generator.init(testing.allocator, &g.pos.board, pos.lexicon.kwg, pos.dist);
        defer check.deinit();
        check.word_map = pos.word_map;
        var hits: u64 = 0;
        var skipped: u64 = 0;
        var seeded: u64 = 0;
        var turn: usize = 0;
        while (g.playing and g.bag.len > 0) : (turn += 1) {
            if (turn % 4 == 1) {
                var rack = g.pos.racks[g.on_turn];
                try gen.genAll(&rack, false);
                const ctx = g.equityContext();
                const ranked = try testing.allocator.alloc(Move, @min(8, gen.plays.items.len));
                defer testing.allocator.free(ranked);
                // Any eight plays will do.
                @memcpy(ranked, gen.plays.items[0..ranked.len]);
                _ = ctx;
                var sim = try Sim.create(testing.allocator, &g, @splat(5), turn, ranked, 3, wt, 1);
                defer sim.destroy();
                sim.workers[0].check = &check;
                for (0..12) |_| try sim.iterate();
                hits += sim.workers[0].carry.rack_hits;
                skipped += sim.workers[0].carry.lanes_skipped;
                seeded += sim.workers[0].carry.seeded;
            }
            gen.board = &g.pos.board;
            _ = try game_mod.playStaticTurn(&g, &gen);
        }
        try testing.expect(hits > 100);
        try testing.expect(skipped > 100);
        try testing.expect(seeded > 10);
    }
}

/// A midgame NWL20 position, its 8 best plays by static equity and the
/// win table, for the multi-worker tests.
const MidgameFixture = struct {
    store: @import("../data/data.zig").Store,
    pos: @import("../board/position.zig").Position,
    game: Game,
    moves: [8]Move,
    wt: *WinTable,

    fn init(self: *MidgameFixture) !void {
        self.store = testdata.store();
        errdefer self.store.deinit();
        self.pos = try testdata.position(&self.store, "15/15/15/15/15/15/15/5TURnERY3/15/15/15/15/15/15/15 BEIMOQS/ 0/76 0 lex NWL20;");
        self.pos.word_map = try self.store.wordMap(@import("build_options").data_path, "NWL20", self.pos.lexicon, self.pos.dist);
        self.wt = try testing.allocator.create(WinTable);
        errdefer testing.allocator.destroy(self.wt);
        const csv = try testdata.loadFile("strategy/default/winpct.csv");
        defer testing.allocator.free(csv);
        try self.wt.parse(csv);
        self.game = try Game.fromPosition(&self.pos, @splat(7));
        var gen = movegen.Generator.init(testing.allocator, &self.pos.board, self.pos.lexicon.kwg, self.pos.dist);
        defer gen.deinit();
        var rack = self.pos.racks[0];
        try gen.genAll(&rack, false);
        const ctx = self.pos.equityContext();
        const Scored = struct { m: Move, eq: f64 };
        const all = try testing.allocator.alloc(Scored, gen.plays.items.len);
        defer testing.allocator.free(all);
        for (gen.plays.items, all) |m, *x| {
            const lv = m.leave(&rack, self.pos.dist);
            x.* = .{ .m = m, .eq = ctx.equity(&m, &lv) };
        }
        std.mem.sort(Scored, all, {}, struct {
            fn lt(_: void, a: Scored, b: Scored) bool {
                return @import("../equity/equity.zig").better(&a.m, a.eq, &b.m, b.eq);
            }
        }.lt);
        for (&self.moves, all[0..8]) |*d, x| d.* = x.m;
    }

    fn deinit(self: *MidgameFixture) void {
        testing.allocator.destroy(self.wt);
        self.store.deinit();
    }
};

test "a best-arm sim is the same on any number of workers" {
    var f: MidgameFixture = undefined;
    try f.init();
    defer f.deinit();
    var want: ?[8][3]f64 = null;
    var want_res: bai.Result = undefined;
    for ([_]usize{ 1, 2, 4 }) |threads| {
        var sim = try Sim.create(testing.allocator, &f.game, @splat(7), 0, &f.moves, 2, f.wt, threads);
        defer sim.destroy();
        const res = try sim.runBai(testing.io, .{ .delta = 0.01, .cap_per_play = 300, .min_samples = 32 });
        var got: [8][3]f64 = undefined;
        for (&got, sim.plays) |*g, *p| g.* = .{ @floatFromInt(p.stats.win.n), p.stats.win.mean(), p.stats.equity.mean() };
        if (want) |w| {
            try testing.expectEqual(want_res, res);
            try testing.expectEqual(w, got);
        } else {
            want = got;
            want_res = res;
            try testing.expect(res.samples >= 8 * 32);
        }
    }
}

test "a plain sim on several workers agrees with one, and stops when told" {
    var f: MidgameFixture = undefined;
    try f.init();
    defer f.deinit();
    var means: [2][8]f64 = undefined;
    for ([_]usize{ 1, 4 }, 0..) |threads, k| {
        var sim = try Sim.create(testing.allocator, &f.game, @splat(7), 0, &f.moves, 2, f.wt, threads);
        defer sim.destroy();
        try sim.run(testing.io, .{ .iterations = 400 });
        try testing.expectEqual(400, sim.iterations);
        for (sim.plays, 0..) |*p, i| {
            try testing.expectEqual(400, p.stats.win.n);
            means[k][i] = p.stats.equity.mean();
        }
        // Several workers shared the iterations (the Io may run fewer
        // than asked for at once, but not one).
        if (threads > 1) {
            var busy: usize = 0;
            for (sim.workers) |*w| busy += @intFromBool(w.stats[0].win.n > 0);
            try testing.expect(busy >= 2);
        }
    }
    // The same plays, measured on different draws: equal within a few
    // standard errors (equities spread by ~25 points: 400 rollouts give
    // a standard error of about 1.3 a play).
    for (means[0], means[1]) |a, b| try testing.expect(@abs(a - b) < 10);

    // No limit but a stop flag.
    var sim = try Sim.create(testing.allocator, &f.game, @splat(7), 0, &f.moves, 2, f.wt, 3);
    defer sim.destroy();
    var stop: std.atomic.Value(bool) = .init(false);
    const Stopper = struct {
        fn go(s: *std.atomic.Value(bool), sm: *Sim) void {
            while (sm.finished.load(.monotonic) < 50) std.Thread.yield() catch {};
            s.store(true, .monotonic);
        }
    };
    var t = try std.Thread.spawn(.{}, Stopper.go, .{ &stop, sim });
    try sim.run(testing.io, .{ .stop = &stop });
    t.join();
    try testing.expect(sim.iterations >= 50);
}

test "summaries count every rollout, and a best-arm run's are the same on any number of workers" {
    var f: MidgameFixture = undefined;
    try f.init();
    defer f.deinit();
    // A plain run on several workers: each play's rollouts, every ply.
    {
        var sim = try Sim.create(testing.allocator, &f.game, @splat(7), 0, &f.moves, 2, f.wt, 3);
        defer sim.destroy();
        try sim.summarizeRollouts();
        try sim.run(testing.io, .{ .iterations = 200 });
        var s = (try sim.summaryOf(testing.allocator)).?;
        defer s.deinit();
        for (0..sim.plays.len) |i| {
            for (0..2) |ply| {
                const t = s.plyTotals(i, ply);
                try testing.expectEqual(200, t.total);
                try testing.expectEqual(t.total, t.placements + t.single_tile + t.scoreless);
                var hist: u64 = 0;
                for (s.scoreHistogram(i, ply)) |c| hist += c;
                try testing.expectEqual(200, hist);
                var lanes: u64 = 0;
                for (s.laneStats(i, ply)) |l| lanes += l.count;
                try testing.expectEqual(t.placements, lanes);
                const fu = s.followups(i, ply).?;
                var counted: u64 = fu.other;
                var it = fu.moves.valueIterator();
                while (it.next()) |e| counted += e.count;
                try testing.expectEqual(200, counted);
            }
        }
        try testing.expectEqual(200 * sim.plays.len, s.racks);
        var held: u64 = 0;
        for (s.tile_count) |c| held += c;
        try testing.expectEqual(7 * s.racks, held);
    }
    // A best-arm run: the summary is the same on 1 and 4 workers.
    var want: ?[]u32 = null;
    defer if (want) |w| testing.allocator.free(w);
    for ([_]usize{ 1, 4 }) |threads| {
        var sim = try Sim.create(testing.allocator, &f.game, @splat(7), 0, &f.moves, 2, f.wt, threads);
        defer sim.destroy();
        try sim.summarizeRollouts();
        _ = try sim.runBai(testing.io, .{ .delta = 0.01, .cap_per_play = 200, .min_samples = 32 });
        var s = (try sim.summaryOf(testing.allocator)).?;
        defer s.deinit();
        for (sim.plays, 0..) |*p, i| try testing.expectEqual(p.stats.win.n, s.plyTotals(i, 0).total);
        if (want) |w| {
            try testing.expectEqualSlices(u32, w, s.heat);
        } else want = try testing.allocator.dupe(u32, s.heat);
    }
}

test "a progress report after a best-arm run leaves its statistics" {
    // A report between a best-arm run's end and the search's noticing it
    // once merged the workers' statistics (a plain run's) into the plays,
    // wiping the run's: under load, sims ended with every play at 0.
    var f: MidgameFixture = undefined;
    try f.init();
    defer f.deinit();
    var sim = try Sim.create(testing.allocator, &f.game, @splat(7), 0, &f.moves, 2, f.wt, 2);
    defer sim.destroy();
    // Before any run: nothing to report, and nothing changed.
    var order: [8]*const Play = undefined;
    var snaps: [8]Sim.Snapshot = undefined;
    _ = sim.progress(testing.io, &order, &snaps);
    _ = try sim.runBai(testing.io, .{ .delta = 0.01, .cap_per_play = 100, .min_samples = 16 });
    var want: [8]u64 = undefined;
    for (&want, sim.plays) |*w, *p| w.* = p.stats.win.n;
    try testing.expect(want[0] > 0);
    const pr = sim.progress(testing.io, &order, &snaps);
    for (want, sim.plays) |w, *p| try testing.expectEqual(w, p.stats.win.n);
    var total: u64 = 0;
    for (want) |w| total += w;
    try testing.expectEqual(total, pr.rollouts);
    for (&snaps) |*sn| try testing.expect(sn.win.n > 0);
}

test "an endgame leaf's equity is the searched final spread, not the spread the endgame starts from" {
    var store = testdata.store();
    defer store.deinit();
    // Five in the bag, 42 behind: some plays empty it, and the rollouts of
    // the others empty it soon after.
    var pos = try testdata.position(&store,
        \\UP2PERTAINS3/SOuTANE2FEWER1/3O7O3/3EH6T3/4O10/4OW9/4KA1QI5J/3VERBING3FE/3AD8AT/3L9R1/3V9C1/3E9I1/2ADDAX4CUE1/5HUE1ZOONs1/SIGLOI1MEANY3 EGILNRY/ 422/464 0 lex NWL23;
    );
    const wt = try testing.allocator.create(WinTable);
    defer testing.allocator.destroy(wt);
    const csv = try testdata.loadFile("strategy/default/winpct.csv");
    defer testing.allocator.free(csv);
    try wt.parse(csv);
    var z = try zobrist_mod.Zobrist.init(testing.allocator, pos.board.dim, @splat(0x5a));
    defer z.deinit(testing.allocator);
    var tt: ttable.Table = .{};
    defer tt.deinit(testing.allocator);
    try tt.resetPower(testing.allocator, 16);

    var g = try Game.fromPosition(&pos, @splat(5));
    var gen = movegen.Generator.init(testing.allocator, &pos.board, pos.lexicon.kwg, pos.dist);
    defer gen.deinit();
    var rack = pos.racks[0];
    try gen.genAll(&rack, false);
    // Two plays that empty the bag and two that don't.
    var moves: [4]Move = undefined;
    var emptying: usize = 0;
    var keeping: usize = 0;
    for (gen.plays.items) |m| {
        if (m.kind != .play) continue;
        if (m.tiles_played >= 5 and emptying < 2) {
            moves[emptying] = m;
            emptying += 1;
        } else if (m.tiles_played < 5 and keeping < 2) {
            moves[2 + keeping] = m;
            keeping += 1;
        }
    }
    try testing.expectEqual(2, emptying);
    try testing.expectEqual(2, keeping);

    var sim = try Sim.create(testing.allocator, &g, @splat(5), 0, &moves, 4, wt, 1);
    defer sim.destroy();
    sim.leaf_bag = 7;
    sim.setEndgameLeaves(.{ .tt = &tt, .zobrist = &z });
    try testing.expect(sim.leaves != null);
    const w = &sim.workers[0];
    var leaves: usize = 0;
    var searched: usize = 0;
    for (0..30) |_| {
        w.dealOpponent();
        for (0..moves.len) |i| {
            const r = try w.rollout(i);
            if (!r.leaf) {
                try testing.expectEqual(0, r.searched);
                continue;
            }
            leaves += 1;
            // The search's line goes on as the rollout's plies: after
            // those played on, every ply is the line's, to the sim's depth
            // or the line's end.
            if (r.searched != 0) {
                searched += 1;
                const first = @ctz(r.searched);
                try testing.expectEqual(r.plies - first, @popCount(r.searched));
                try testing.expect(r.plies <= sim.plies);
            }
            // Who wins and the final spread agree: the equity is the
            // search's final spread less the sim's starting one.
            const final = r.equity + @as(f64, @floatFromInt(sim.initial_spread));
            const want: f64 = if (final > 0) 1 else if (final < 0) 0 else 0.5;
            try testing.expectEqual(want, r.win);
            try testing.expectEqual(0, r.leftover);
        }
    }
    try testing.expect(leaves > 0);
    try testing.expect(searched > 0);

    // Let go of (a finished sim's), the leaves' solver, caches and
    // results are made again if the rollouts go on.
    try testing.expect(w.leaf_solver != null and sim.leaf_store.count() > 0);
    sim.releaseLeaves();
    try testing.expect(w.leaf_solver == null and w.leaf_workspace == null);
    try testing.expectEqual(0, sim.leaf_store.count());
    try testing.expectEqual(0, sim.leaf_store.lines.items.len);
    var again: usize = 0;
    for (0..10) |_| {
        w.dealOpponent();
        for (0..moves.len) |i| {
            if ((try w.rollout(i)).leaf) again += 1;
        }
    }
    try testing.expect(again > 0);
    try testing.expect(w.leaf_solver != null);
}

/// Two tiles in the bag, 23 ahead, and plays that empty it or don't: the
/// enumeration tests' position, with what a sim's endgame leaves need.
const EnumFixture = struct {
    store: @import("../data/data.zig").Store,
    pos: Position,
    game: Game,
    wt: *WinTable,
    z: zobrist_mod.Zobrist,
    tt: ttable.Table,
    /// Four plays that empty the bag, then two one-tile plays that don't.
    moves: [6]Move,

    fn init(self: *EnumFixture) !void {
        self.store = testdata.store();
        errdefer self.store.deinit();
        self.pos = try testdata.position(&self.store, "5WHEEP5/4BAILMENTS2/2C2F6O2/2O2E6I2/2R1AROINtS1G2/1QADIS6N2/2C9E2/2L3JOY1EVENT/2ED1ZOEAL1O3/3OBA3I1Y3/3POX3R1A3/3AT2H1I1G3/4T2U3E3/1GRISKiN7/DIED3T7 EFLRTUU/ 426/403 0 lex NWL23;");
        self.wt = try testing.allocator.create(WinTable);
        errdefer testing.allocator.destroy(self.wt);
        const csv = try testdata.loadFile("strategy/default/winpct.csv");
        defer testing.allocator.free(csv);
        try self.wt.parse(csv);
        self.z = try zobrist_mod.Zobrist.init(testing.allocator, self.pos.board.dim, @splat(0x5a));
        errdefer self.z.deinit(testing.allocator);
        self.tt = .{};
        errdefer self.tt.deinit(testing.allocator);
        try self.tt.resetPower(testing.allocator, 16);
        self.game = try Game.fromPosition(&self.pos, @splat(5));
        var gen = movegen.Generator.init(testing.allocator, &self.pos.board, self.pos.lexicon.kwg, self.pos.dist);
        defer gen.deinit();
        var rack = self.pos.racks[0];
        try gen.genAll(&rack, false);
        var emptying: usize = 0;
        var keeping: usize = 0;
        for (gen.plays.items) |m| {
            if (m.kind != .play) continue;
            if (m.tiles_played >= 2 and emptying < 4) {
                self.moves[emptying] = m;
                emptying += 1;
            } else if (m.tiles_played == 1 and keeping < 2) {
                self.moves[4 + keeping] = m;
                keeping += 1;
            }
        }
        try testing.expectEqual(4, emptying);
        try testing.expectEqual(2, keeping);
    }

    fn deinit(self: *EnumFixture) void {
        self.tt.deinit(testing.allocator);
        self.z.deinit(testing.allocator);
        testing.allocator.destroy(self.wt);
        self.store.deinit();
    }

    fn sim(self: *EnumFixture, threads: usize) !*Sim {
        const s = try Sim.create(testing.allocator, &self.game, @splat(5), 0, &self.moves, 2, self.wt, threads);
        errdefer s.destroy();
        s.setEndgameLeaves(.{ .tt = &self.tt, .zobrist = &self.z });
        try testing.expect(s.leaves != null);
        s.leaf_enum = 1000;
        return s;
    }

    /// The unseen tiles: the bag and the opponent's rack, as the sim's
    /// player sees them.
    fn unseen(self: *const EnumFixture) tiles.Rack {
        var u = self.game.pos.racks[1];
        for (self.game.bag.tiles[0..self.game.bag.len]) |ml| u.add(ml);
        return u;
    }

    /// The final spread for the player on turn of `m` made with the
    /// opponent holding `opp`, played out greedily by a solver of its own.
    fn playout(self: *EnumFixture, m: *const Move, opp: *const tiles.Rack) !i32 {
        var g = self.game;
        const u = self.unseen();
        g.pos.racks[1] = opp.*;
        g.bag.len = 0;
        for (u.counts, opp.counts, 0..) |n, o, ml| {
            for (0..n - o) |_| {
                g.bag.tiles[g.bag.len] = @intCast(ml);
                g.bag.len += 1;
            }
        }
        g.play(m);
        try testing.expectEqual(0, g.tilesInBag());
        const pos = Worker.leafPosition(&g);
        var tt: ttable.Table = .{};
        defer tt.deinit(testing.allocator);
        try tt.resetPower(testing.allocator, 10);
        const s = try endgame.Solver.init(testing.allocator, &pos, &self.z, &tt, .{ .first_win = true, .sure_out = false, .precise_pure = false, .pruned_kwg = false, .complete_line = false });
        defer s.deinit();
        const v = try s.playoutValue();
        // The opponent moves first in it: their gain is our loss.
        return -(v + pos.scores[0] - pos.scores[1]);
    }
};

test "a play that empties the bag is scored by every endgame it can lead to, each as likely as it is dealt" {
    var f: EnumFixture = undefined;
    try f.init();
    defer f.deinit();
    var sim = try f.sim(1);
    defer sim.destroy();
    // Played out greedily, the endgames' values can be checked one by one.
    sim.leaf_enum_depth = 0;
    try sim.enumerateLeaves(null, null);

    // The splits: every rack of seven of the nine unseen tiles, as likely
    // as the deal makes it.
    const u = f.unseen();
    try testing.expectEqual(9, u.num_tiles);
    try testing.expectEqual(splits_mod.countRacks(&u, 7, 1000), sim.enum_splits.len);
    var sum: f64 = 0;
    for (sim.enum_splits) |s| {
        try testing.expectApproxEqAbs(splits_mod.dealChance(&u, &s.opp, &.{}), s.weight, 1e-12);
        sum += s.weight;
    }
    try testing.expectApproxEqAbs(1, sum, 1e-12);

    // The plays that empty the bag are scored by their endgames; the
    // others are not.
    try testing.expectEqual(4, sim.enum_plays);
    for (sim.plays, 0..) |*p, i| {
        try testing.expectEqual(i < 4, p.exact != null);
        const ex = p.exact orelse continue;
        var win: f64 = 0;
        var final: f64 = 0;
        for (sim.enum_splits, 0..) |*s, j| {
            const want = try f.playout(&p.move, &s.opp);
            try testing.expectEqual(want, sim.enum_results.items[ex.first + j].final);
            win += s.weight * @as(f64, if (want > 0) 1 else if (want < 0) 0 else 0.5);
            final += s.weight * @as(f64, @floatFromInt(want));
        }
        try testing.expectApproxEqAbs(win, ex.win, 1e-12);
        try testing.expectApproxEqAbs(final - @as(f64, @floatFromInt(sim.initial_spread)), ex.equity, 1e-9);
    }

    // Each rollout of an enumerated play meets one of its endgames, and
    // counts the play's own win and equity, with the line of the
    // endgame it met; the other plays' rollouts are their own.
    const w = &sim.workers[0];
    for (0..40) |_| {
        w.dealOpponent();
        for (sim.plays, 0..) |*p, i| {
            const r = try w.rollout(i);
            if (p.exact) |ex| {
                try testing.expect(r.leaf);
                try testing.expectEqual(ex.win, r.win);
                try testing.expectEqual(ex.equity, r.equity);
                try testing.expect(r.plies <= sim.plies);
                try testing.expectEqual(@as(u32, (@as(u32, 1) << @intCast(r.plies)) - 1), r.searched);
            }
        }
    }
    // Enumerated once a sim.
    const n = sim.enum_results.items.len;
    try sim.enumerateLeaves(null, null);
    try testing.expectEqual(n, sim.enum_results.items.len);
}

test "enumerated endgames played out: the same on any number of workers, none past the limit or when stopped" {
    var f: EnumFixture = undefined;
    try f.init();
    defer f.deinit();
    var want: ?[6]?Exact = null;
    for ([_]usize{ 1, 4 }) |threads| {
        var sim = try f.sim(threads);
        defer sim.destroy();
        sim.leaf_enum_depth = 0;
        try sim.enumerateLeaves(testing.io, null);
        var got: [6]?Exact = undefined;
        for (&got, sim.plays) |*g, *p| g.* = p.exact;
        if (want) |wnt| {
            for (wnt, got) |a, b| {
                try testing.expectEqual(a == null, b == null);
                if (a) |x| {
                    try testing.expectEqual(x.win, b.?.win);
                    try testing.expectEqual(x.equity, b.?.equity);
                }
            }
        } else want = got;
    }
    // More endgames than the limit: the plays are sampled.
    {
        var sim = try f.sim(1);
        defer sim.destroy();
        const u = f.unseen();
        sim.leaf_enum = @intCast(splits_mod.countRacks(&u, 7, 1000) - 1);
        try sim.enumerateLeaves(null, null);
        try testing.expectEqual(0, sim.enum_plays);
        for (sim.plays) |*p| try testing.expect(p.exact == null);
    }
    // Stopped before it starts (a time limit): the plays are sampled.
    {
        var sim = try f.sim(2);
        defer sim.destroy();
        var stop: std.atomic.Value(bool) = .init(true);
        try sim.enumerateLeaves(testing.io, &stop);
        try testing.expectEqual(0, sim.enum_plays);
        for (sim.plays) |*p| try testing.expect(p.exact == null);
        // The rollouts of a play that empties the bag search its endgames
        // as they meet them.
        const w = &sim.workers[0];
        w.dealOpponent();
        const r = try w.rollout(0);
        try testing.expect(r.leaf);
        try testing.expectEqual(1, sim.leaf_searches.load(.monotonic));
    }
    // Without the endgame leaves, nothing is enumerated.
    {
        var sim = try Sim.create(testing.allocator, &f.game, @splat(5), 0, &f.moves, 2, f.wt, 1);
        defer sim.destroy();
        sim.leaf_enum = 1000;
        try sim.enumerateLeaves(null, null);
        try testing.expectEqual(0, sim.enum_plays);
    }
}

test "enumerated endgames are kept for the rollouts, so a play the enumeration didn't finish reads them" {
    var f: EnumFixture = undefined;
    try f.init();
    defer f.deinit();
    var sim = try f.sim(1);
    defer sim.destroy();
    sim.leaf_enum_depth = sim.leaf_depth;
    try sim.enumerateLeaves(null, null);
    // Counted as they are searched: every one, for the four plays.
    const n = sim.enum_splits.len;
    try testing.expectEqual(4 * n, sim.enum_total.load(.monotonic));
    try testing.expectEqual(4 * n, sim.enum_finished.load(.monotonic));
    try testing.expectEqual(4 * n, sim.enum_searches);
    // Each within the margin is in the store, with its winner.
    const lv = sim.leaves.?;
    const u = f.unseen();
    var kept: usize = 0;
    for (sim.plays[0..4]) |*p| {
        const ex = p.exact.?;
        for (sim.enum_splits, 0..) |*s, j| {
            var g = f.game;
            g.pos.racks[1] = s.opp;
            g.bag.len = 0;
            for (u.counts, s.opp.counts, 0..) |c, o, ml| {
                for (0..c - o) |_| {
                    g.bag.tiles[g.bag.len] = @intCast(ml);
                    g.bag.len += 1;
                }
            }
            g.play(&p.move);
            const pos = Worker.leafPosition(&g);
            const spread = pos.scores[0] - pos.scores[1];
            const e = sim.leaf_store.results.get(leafKey(lv, &pos));
            try testing.expectEqual(spread <= sim.leaf_margin and spread >= -sim.leaf_margin, e != null);
            const k = e orelse continue;
            kept += 1;
            try testing.expectEqual(std.math.sign(sim.enum_results.items[ex.first + j].final), -std.math.sign(k.final));
        }
    }
    try testing.expect(kept > 0);
    // A play whose enumeration didn't finish is sampled: its rollouts
    // read the endgames it searched, searching none again.
    sim.plays[0].exact = null;
    const w = &sim.workers[0];
    const searches = sim.leaf_searches.load(.monotonic);
    var hits: u64 = 0;
    for (0..20) |_| {
        w.dealOpponent();
        const before = sim.leaf_hits.load(.monotonic);
        const r = try w.rollout(0);
        if (r.leaf) hits += sim.leaf_hits.load(.monotonic) - before;
    }
    try testing.expect(hits > 0);
    try testing.expectEqual(searches, sim.leaf_searches.load(.monotonic));

    // On four workers at once (run with -Dtsan=true to check the store's
    // lock): the same endgames kept.
    var sim4 = try f.sim(4);
    defer sim4.destroy();
    sim4.leaf_enum_depth = sim4.leaf_depth;
    try sim4.enumerateLeaves(testing.io, null);
    try testing.expectEqual(4 * n, sim4.enum_finished.load(.monotonic));
    try testing.expectEqual(kept, sim4.leaf_store.count());
}

test "a stopped run's rollouts give up their endgame searches at once, keeping nothing" {
    var f: EnumFixture = undefined;
    try f.init();
    defer f.deinit();
    var sim = try f.sim(1);
    defer sim.destroy();
    sim.leaf_enum = 0;
    const w = &sim.workers[0];
    // Stopped: the search gives up, the rollout plays on, nothing kept
    // and no failure counted (the endgame wasn't too big, time was up).
    var stop: std.atomic.Value(bool) = .init(true);
    sim.run_stop = &stop;
    w.dealOpponent();
    const r = try w.rollout(0);
    try testing.expect(!r.leaf);
    // (Each ply it plays on tries again, and gives up again.)
    try testing.expect(sim.leaf_searches.load(.monotonic) >= 1);
    try testing.expectEqual(0, sim.leaf_failures.load(.monotonic));
    try testing.expectEqual(0, sim.leaf_store.count());
    // Running: the same endgame searched and kept.
    stop.store(false, .monotonic);
    const r2 = try w.rollout(0);
    try testing.expect(r2.leaf);
    try testing.expectEqual(1, sim.leaf_store.count());
    sim.run_stop = null;
}

test "endgame leaves shared by workers searching at once: each kept whole, as its own search found it" {
    var f: EnumFixture = undefined;
    try f.init();
    defer f.deinit();
    // The endgames of the plays that empty the bag, one by one.
    var ref = try f.sim(1);
    defer ref.destroy();
    ref.leaf_enum_depth = ref.leaf_depth;
    ref.leaf_enum_close = 0;
    try ref.enumerateLeaves(null, null);
    try testing.expectEqual(4, ref.enum_plays);

    // Rollouts on four workers meet the same endgames, searching them and
    // reading them back from the store at the same time (run with
    // -Dtsan=true to check for races).
    var sim = try f.sim(4);
    defer sim.destroy();
    sim.leaf_enum = 0;
    try sim.run(testing.io, .{ .iterations = 300 });
    const searches = sim.leaf_searches.load(.monotonic);
    try testing.expect(sim.leaf_hits.load(.monotonic) > 0);
    try testing.expectEqual(0, sim.leaf_failures.load(.monotonic));
    // Each endgame once (two workers may search one at once; one keeps it).
    const st = &sim.leaf_store;
    try testing.expect(st.count() > 0 and st.count() <= searches);
    // Lines laid end to end, none torn.
    var total: usize = 0;
    var it = st.results.valueIterator();
    while (it.next()) |e| {
        try testing.expect(e.start + e.len <= st.lines.items.len);
        total += e.len;
    }
    try testing.expectEqual(st.lines.items.len, total);

    // Every kept endgame of an emptying play is the one enumerated: the
    // same winner (a result-only search bounds a final spread it doesn't
    // need, so only its sign is compared).
    const lv = sim.leaves.?;
    const u = f.unseen();
    var met: usize = 0;
    for (ref.plays) |*p| {
        const ex = p.exact orelse continue;
        for (ref.enum_splits, 0..) |*s, j| {
            var g = f.game;
            g.pos.racks[1] = s.opp;
            g.bag.len = 0;
            for (u.counts, s.opp.counts, 0..) |n, o, ml| {
                for (0..n - o) |_| {
                    g.bag.tiles[g.bag.len] = @intCast(ml);
                    g.bag.len += 1;
                }
            }
            g.play(&p.move);
            const pos = Worker.leafPosition(&g);
            const kept = st.results.get(leafKey(lv, &pos)) orelse continue;
            met += 1;
            // The store is the opponent's (on turn); the enumeration ours.
            const want = ref.enum_results.items[ex.first + j].final;
            try testing.expectEqual(std.math.sign(want), -std.math.sign(kept.final));
        }
    }
    try testing.expect(met > 10);
}

test "enumerated endgames are dealt as the opponent's known tiles or read leaves say" {
    var f: EnumFixture = undefined;
    try f.init();
    defer f.deinit();
    const u = f.unseen();
    // A tile the opponent is known to hold: every split has it, and the
    // rollouts, dealt it, meet only those.
    var known: [1]MachineLetter = undefined;
    for (u.counts, 0..) |c, ml| {
        if (c > 0) {
            known[0] = @intCast(ml);
            break;
        }
    }
    {
        var sim = try f.sim(1);
        defer sim.destroy();
        sim.setKnownOpp(&known);
        sim.leaf_enum_depth = 0;
        try sim.enumerateLeaves(null, null);
        try testing.expectEqual(4, sim.enum_plays);
        var sum: f64 = 0;
        for (sim.enum_splits) |s| {
            try testing.expect(s.opp.counts[known[0]] > 0);
            try testing.expectApproxEqAbs(splits_mod.dealChance(&u, &s.opp, &known), s.weight, 1e-12);
            sum += s.weight;
        }
        try testing.expectApproxEqAbs(1, sum, 1e-12);
        const w = &sim.workers[0];
        for (0..20) |_| {
            w.dealOpponent();
            try testing.expect(w.start.pos.racks[1].counts[known[0]] > 0);
            const r = try w.rollout(0);
            try testing.expectEqual(sim.plays[0].exact.?.win, r.win);
        }
    }
    // A read: two leaves, one three times as likely as the other.
    {
        var leaves: [2]Leave = .{ .{ .weight = 3 }, .{ .weight = 1 } };
        var taken: tiles.Rack = .{};
        for (&leaves) |*l| {
            // Each leave two of the unseen tiles not taken yet.
            for (u.counts, 0..) |c, ml| {
                while (l.len < 2 and taken.counts[ml] < c) {
                    l.tiles[l.len] = @intCast(ml);
                    l.len += 1;
                    taken.add(@intCast(ml));
                }
            }
        }
        var sim = try f.sim(1);
        defer sim.destroy();
        try sim.setPosterior(&leaves);
        sim.leaf_enum_depth = 0;
        try sim.enumerateLeaves(null, null);
        try testing.expectEqual(4, sim.enum_plays);
        var sum: f64 = 0;
        for (sim.enum_splits) |s| {
            const want = (3 * splits_mod.dealChance(&u, &s.opp, leaves[0].slice()) + splits_mod.dealChance(&u, &s.opp, leaves[1].slice())) / 4;
            try testing.expectApproxEqAbs(want, s.weight, 1e-12);
            sum += s.weight;
        }
        try testing.expectApproxEqAbs(1, sum, 1e-12);
    }
}

test "a first round of rollouts leaves in the running the plays within three standard errors of the leader, best first" {
    var f: EnumFixture = undefined;
    try f.init();
    defer f.deinit();
    var sim = try f.sim(1);
    defer sim.destroy();
    const bag = (try sim.prepareEnum()).?;
    try testing.expectEqual(4, sim.enum_emptying.load(.monotonic));
    // Win probabilities over 128 rollouts: play 4 (which doesn't empty
    // the bag) leads at 0.60; a standard error is about 0.043.
    const wins = [_]f64{ 0.40, 0.55, 0.30, 0.50, 0.60, 0.20 };
    for (sim.plays, wins) |*p, w| {
        const won: usize = @intFromFloat(@round(w * 128));
        for (0..128) |k| p.stats.win.push(if (k < won) 1 else 0);
    }
    const order = try sim.contenders(bag);
    defer testing.allocator.free(order);
    // 0.30 is out (0.30 behind, seven errors); 0.40 too (0.20, over 3.3).
    try testing.expectEqualSlices(u32, &.{ 1, 3 }, order);

    // A play given with `also` is enumerated however far behind.
    sim.plays[2].also = true;
    const also = try sim.contenders(bag);
    defer testing.allocator.free(also);
    try testing.expectEqualSlices(u32, &.{ 1, 3, 2 }, also);
    sim.plays[2].also = false;

    // Too few rollouts to rank by (a first round cut short): every play
    // that empties the bag, in the candidates' order.
    var thin = try f.sim(1);
    defer thin.destroy();
    _ = (try thin.prepareEnum()).?;
    for (thin.plays, wins) |*p, w| {
        for (0..enum_min_ranked - 1) |_| p.stats.win.push(w);
    }
    const all = try thin.contenders(bag);
    defer testing.allocator.free(all);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3 }, all);
}

test "a best-arm run enumerating after its first round ends as one that enumerated first" {
    var f: EnumFixture = undefined;
    try f.init();
    defer f.deinit();
    // Played out greedily, the rollouts and the endgames are the same
    // whatever the shared table holds; every play kept, so that all four
    // that empty the bag are enumerated either way.
    const opts: BaiOptions = .{ .delta = 0.01, .cap_per_play = 400, .min_samples = 64 };
    var first = try f.sim(1);
    defer first.destroy();
    var after = try f.sim(3);
    defer after.destroy();
    for ([_]*Sim{ first, after }) |s| {
        s.leaf_depth = 0;
        s.leaf_enum_depth = 0;
        for (s.plays) |*p| p.also = true;
    }
    try first.enumerateLeaves(testing.io, null);
    const want = try first.runBai(testing.io, opts);
    const got = try after.runBai(testing.io, opts);
    try testing.expectEqual(4, after.enum_queued);
    try testing.expectEqual(4, after.enum_plays);
    try testing.expectEqual(want, got);
    try testing.expectEqual(first.winner, after.winner);
    for (first.plays, after.plays) |*a, *b| {
        try testing.expectEqual(a.stats.win.n, b.stats.win.n);
        try testing.expectEqual(a.stats.win.mean(), b.stats.win.mean());
        try testing.expectEqual(a.stats.equity.mean(), b.stats.equity.mean());
        try testing.expectEqual(a.exact == null, b.exact == null);
        // An enumerated play's every rollout is its endgames' value.
        if (b.exact) |ex| {
            try testing.expectEqual(ex.win, b.stats.win.mean());
            try testing.expectEqual(0, b.stats.win.variance());
        }
    }
    // The rollouts' time leaves out the enumeration between their rounds.
    try testing.expect(after.enum_paused_ns.load(.monotonic) > 0);
    try testing.expectEqual(0, first.enum_paused_ns.load(.monotonic));
}

test "a plain run enumerating after its first round scores those plays' rollouts so far by their endgames" {
    var f: EnumFixture = undefined;
    try f.init();
    defer f.deinit();
    var sim = try f.sim(2);
    defer sim.destroy();
    sim.leaf_depth = 0;
    sim.leaf_enum_depth = 0;
    for (sim.plays) |*p| p.also = true;
    try sim.run(testing.io, .{ .iterations = enum_first_round + 40 });
    try testing.expectEqual(enum_first_round + 40, sim.iterations);
    try testing.expectEqual(4, sim.enum_plays);
    for (sim.plays) |*p| {
        try testing.expectEqual(enum_first_round + 40, p.stats.win.n);
        if (p.exact) |ex| {
            try testing.expectEqual(ex.win, p.stats.win.mean());
            try testing.expectEqual(ex.equity, p.stats.equity.mean());
        }
    }
}

test "a first round cut short by its share of the time enumerates in the candidates' order; a stop, nothing" {
    var f: EnumFixture = undefined;
    try f.init();
    defer f.deinit();
    {
        var sim = try f.sim(2);
        defer sim.destroy();
        sim.leaf_depth = 0;
        sim.leaf_enum_depth = 0;
        var pause: std.atomic.Value(bool) = .init(true);
        sim.first_round_stop = &pause;
        _ = try sim.runBai(testing.io, .{ .delta = 0.01, .cap_per_play = 200, .min_samples = 64 });
        // No rollouts to rank by: all four, and the run went on.
        try testing.expectEqual(4, sim.enum_queued);
        try testing.expectEqual(4, sim.enum_plays);
        for (sim.plays[0..4]) |*p| try testing.expectEqual(p.exact.?.win, p.stats.win.mean());
        try testing.expect(sim.iterations > 0);
    }
    {
        var sim = try f.sim(2);
        defer sim.destroy();
        var stop: std.atomic.Value(bool) = .init(true);
        const res = try sim.runBai(testing.io, .{ .delta = 0.01, .cap_per_play = 200, .min_samples = 64, .stop = &stop });
        try testing.expectEqual(bai.Status.canceled, res.status);
        try testing.expectEqual(0, sim.enum_queued);
        for (sim.plays) |*p| try testing.expect(p.exact == null);
    }
}
