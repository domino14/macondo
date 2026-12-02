//! Macondo's fast ML bot (FAST_ML_BOT, ai/bot/mlrank.go): the best
//! candidates by static equity, each valued by the value net in the
//! position right after it, the best value played. Once the game is
//! decided the value head pins near +/-1 for every candidate, so among the
//! candidates it can't tell apart the best expected final spread wins.

const std = @import("std");
const Allocator = std.mem.Allocator;
const tiles = @import("../data/tiles.zig");
const move_mod = @import("../board/move.zig");
const position = @import("../board/position.zig");
const features = @import("../ml/features.zig");
const evaluator = @import("../ml/evaluator.zig");
const gosort = @import("../gocompat/gosort.zig");
const gomath = @import("../gocompat/gomath.zig");

const Move = move_mod.Move;

pub const Options = struct {
    net: *const evaluator.Evaluator,
    /// How many of the best moves by static equity the net values
    /// (MACONDO_ML_TOPN).
    candidates: usize = default_candidates,
    /// Once the best value is beyond this (or below its negative), the
    /// near-ties go by expected final spread; 0 turns the rule off
    /// (MACONDO_ML_DECIDED_THRESHOLD).
    decided: f32 = default_decided,
};

pub const default_candidates = 50;
pub const default_decided: f32 = 0.97;
/// The values the value head can't tell apart in a decided game.
const decided_tie_window: f32 = 0.01;

pub const Error = evaluator.Error || features.Error;

/// The features and the net's answers for a turn's candidates, kept from
/// turn to turn.
pub const Scratch = struct {
    batch: ?features.Batch = null,
    capacity: usize = 0,
    values: std.ArrayList(f32) = .empty,
    order: std.ArrayList(usize) = .empty,

    pub fn deinit(self: *Scratch, gpa: Allocator) void {
        if (self.batch) |*b| b.deinit(gpa);
        self.values.deinit(gpa);
        self.order.deinit(gpa);
    }

    fn ready(self: *Scratch, gpa: Allocator, lay: *const features.Layout, bytes: bool, n: usize) Allocator.Error!*features.Batch {
        if (self.batch) |*b| {
            if (b.bytes == bytes and self.capacity >= n and b.scalars.len == self.capacity * lay.num_scalars) return b;
            b.deinit(gpa);
            self.batch = null;
        }
        self.batch = try .init(gpa, lay, bytes, n);
        self.capacity = n;
        return &self.batch.?;
    }
};

/// The bot's pick among `moves` (best static equity first, at least one)
/// in `view` (the mover is player 0): the index of the move to play.
/// `hist` is what the features need of the game before it.
pub fn choose(gpa: Allocator, o: *const Options, view: *const position.Position, moves: []const Move, hist: features.History, s: *Scratch) Error!usize {
    const n = @min(o.candidates, moves.len);
    std.debug.assert(n >= 1);
    if (n == 1) return 0;
    const lay = try features.Layout.init(view.dist);
    if (!o.net.fits(&lay)) return error.BadModel;
    const batch = try s.ready(gpa, &lay, o.net.board_bytes, n);
    for (moves[0..n], 0..) |*m, i| {
        const leave = m.leave(&view.racks[0]);
        var mls: [tiles.max_alphabet_size]tiles.MachineLetter = undefined;
        const k = leave.tiles(&mls);
        const leave_value: f64 = if (view.leaves) |klv| klv.leaveValue(mls[0..k]) else 0;
        try batch.set(&lay, view, m, leave_value, hist, i);
    }
    try s.values.resize(gpa, 2 * n);
    const values = s.values.items[0..n];
    const spreads = s.values.items[n..];
    @memset(spreads, 0);
    try o.net.eval(&batch.view(&lay, n), .{ .value = values, .spread = spreads });
    try s.order.resize(gpa, n);
    const spread_now = view.scores[0] - view.scores[1];
    return rank(moves[0..n], values, if (o.net.has(.spread)) spreads else null, spread_now, o.decided, s.order.items)[0];
}

const RankCtx = struct { moves: []const Move, values: []const f32 };

/// Best value first; equal values (within 1e-6) prefer the play using
/// more tiles.
fn byValue(c: RankCtx, a: usize, b: usize) bool {
    const va: f64 = c.values[a];
    const vb: f64 = c.values[b];
    if (@abs(va - vb) < 1e-6) return c.moves[a].tiles_played > c.moves[b].tiles_played;
    return c.values[a] > c.values[b];
}

/// The mover's spread after `m` plus the spread head's predicted change to
/// the end of the game, in points.
fn expectedFinalSpread(m: *const Move, spread_now: i32, spread_out: f32) f64 {
    var after: f64 = @floatFromInt(spread_now);
    if (m.kind == .play) after += @floatFromInt(m.score);
    const x = @max(-0.999999, @min(0.999999, @as(f64, spread_out)));
    return after + @as(f64, features.spread_scale) * gomath.atanh(x);
}

const SpreadCtx = struct { moves: []const Move, spreads: []const f32, spread_now: i32 };

fn bySpread(c: SpreadCtx, a: usize, b: usize) bool {
    return expectedFinalSpread(&c.moves[a], c.spread_now, c.spreads[a]) >
        expectedFinalSpread(&c.moves[b], c.spread_now, c.spreads[b]);
}

/// The candidates' indexes, best first, in `order` (rankMLMoves).
pub fn rank(moves: []const Move, values: []const f32, spreads: ?[]const f32, spread_now: i32, threshold: f32, order: []usize) []usize {
    const n = moves.len;
    for (order[0..n], 0..) |*x, i| x.* = i;
    const idx = order[0..n];
    gosort.slice(usize, idx, RankCtx{ .moves = moves, .values = values }, byValue);
    const best = values[idx[0]];
    if (threshold > 0 and spreads != null and (best >= threshold or best <= -threshold)) {
        var k: usize = 0;
        while (k < n and values[idx[k]] >= best - decided_tie_window) k += 1;
        std.sort.insertion(usize, idx[0..k], SpreadCtx{ .moves = moves, .spreads = spreads.?, .spread_now = spread_now }, bySpread);
    }
    return idx;
}

const testing = std.testing;

fn play(score: i32, tiles_played: u8) Move {
    return .{ .kind = .play, .score = score, .tiles_played = tiles_played, .len = tiles_played };
}

test "rank: best value first, the play using more tiles on a tie" {
    const moves = [_]Move{ play(10, 2), play(20, 5), play(30, 3) };
    var order: [3]usize = undefined;
    const r = rank(&moves, &.{ 0.2, 0.5, 0.5000001 }, null, 0, default_decided, &order);
    try testing.expectEqualSlices(usize, &.{ 1, 2, 0 }, r);
}

test "rank: a decided game goes by expected final spread among near-ties" {
    // Down 250: every value near -1, the bingo's spread far better.
    const moves = [_]Move{ play(7, 1), play(176, 7), play(20, 2) };
    var order: [3]usize = undefined;
    const r = rank(&moves, &.{ -0.995, -0.999, -0.9999 }, &.{ -0.9, -0.5, -0.9 }, -250, default_decided, &order);
    try testing.expectEqual(1, r[0]);
    // With the rule off, the best value.
    const off = rank(&moves, &.{ -0.995, -0.999, -0.9999 }, &.{ -0.9, -0.5, -0.9 }, -250, 0, &order);
    try testing.expectEqual(0, off[0]);
}
