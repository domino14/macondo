//! Autoplay: whole games between two bots, as Macondo's autoplay
//! (automatic/game_runner.go) plays them, the game loop in the engine (a
//! turn through the protocol would cost more than a static turn's search).
//! Game i (or pair i) is dealt from the seed automatic.DeriveSeed gives it;
//! even games put the first bot in the first seat, odd games the second,
//! and a pair is one seed played twice, the bots swapping seats, from a
//! paired bag. Each turn and each finished game go to an observer, which
//! writes Macondo's autoplay log.

const std = @import("std");
const tiles = @import("../data/tiles.zig");
const position = @import("../board/position.zig");
const move_mod = @import("../board/move.zig");
const cross_set = @import("../board/cross_set.zig");
const movegen = @import("../movegen/movegen.zig");
const equity = @import("../equity/equity.zig");
const game_mod = @import("game.zig");
const filter_mod = @import("filter.zig");
const Allocator = std.mem.Allocator;
const Move = move_mod.Move;
const Game = game_mod.Game;

/// A bot: HastyBot (the best move by static equity), or a filtering bot.
pub const Player = union(enum) {
    static,
    filter: filter_mod.Filter,
};

/// One turn, for the log.
pub const Turn = struct {
    /// The bot that moved: 0 the first, 1 the second.
    bot: u1,
    /// The game's turn count after the move.
    turn: u32,
    /// The rack the move was made from.
    rack: tiles.Rack,
    move: Move,
    equity: f64,
    /// The mover's score after the move, and the opponent's.
    score: i32,
    opp_score: i32,
    /// Tiles in the bag before the move.
    bag: i32,
};

/// A finished game, by bot.
pub const End = struct {
    scores: [2]i32,
    bingos: [2]u32,
    turns: [2]u32,
    /// The bot that moved first.
    first: u1,
};

/// Moves with their static equity, best first (equity.better), for the
/// player on turn: every move, or in WordSmog the pool of the best (20, as
/// for one move): what a filtering bot goes down.
pub const Ranked = struct { m: Move, eq: f64 };

pub fn rankedForTurn(gpa: Allocator, g: *const Game, gen: *movegen.Generator, out: *std.ArrayList(Ranked)) Allocator.Error!void {
    const ex = g.exchangeRules();
    gen.max_can_exchange = ex.max;
    var rack = g.pos.racks[g.on_turn];
    const ctx = g.equityContext();
    gen.plays.clearRetainingCapacity();
    if (gen.kwg.alpha) {
        for (try gen.genTop(&rack, ex.allowed, &ctx, 20)) |t| try gen.plays.append(gpa, t.move);
    } else {
        try gen.genAll(&rack, ex.allowed);
    }
    out.clearRetainingCapacity();
    for (gen.plays.items) |*m| {
        const lv = m.leave(&rack);
        try out.append(gpa, .{ .m = m.*, .eq = if (m.kind == .pass) equity.static_pass_penalty else ctx.equity(m, &lv) });
    }
    std.mem.sort(Ranked, out.items, {}, struct {
        fn before(_: void, a: Ranked, b: Ranked) bool {
            return equity.better(&a.m, a.eq, &b.m, b.eq);
        }
    }.before);
}

/// Plays games between two bots on `base`'s layout and lexicon. One per
/// worker: it owns a move generator and caches.
pub const Runner = struct {
    gpa: Allocator,
    base: *const position.Position,
    players: [2]Player,
    gen: *movegen.Generator,
    cross_cache: cross_set.Cache,
    ranked: std.ArrayList(Ranked) = .empty,
    weights: std.ArrayList(f64) = .empty,

    pub fn init(gpa: Allocator, base: *const position.Position, players: [2]Player) Allocator.Error!Runner {
        const gen = try gpa.create(movegen.Generator);
        errdefer gpa.destroy(gen);
        gen.* = .init(gpa, @constCast(&base.board), base.lexicon.kwg, base.dist);
        gen.word_map = base.word_map;
        gen.rit = base.rit;
        return .{
            .gpa = gpa,
            .base = base,
            .players = players,
            .gen = gen,
            .cross_cache = try .init(gpa, cross_set.Cache.default_index_bits),
        };
    }

    pub fn deinit(self: *Runner) void {
        self.ranked.deinit(self.gpa);
        self.weights.deinit(self.gpa);
        self.cross_cache.deinit(self.gpa);
        self.gen.deinit();
        self.gpa.destroy(self.gen);
    }

    /// Plays game `gidx` from `seed` (paired: from a paired bag), telling
    /// `observer.turn` each turn. The moves, in order, go to `moves` if
    /// given (for a pair's divergence).
    pub fn play(self: *Runner, gidx: u64, seed: [32]u8, paired: bool, observer: anytype, moves: ?*std.ArrayList(Move)) Allocator.Error!End {
        var g: Game = .start(self.base, seed, paired);
        g.cross_cache = &self.cross_cache;
        self.gen.board = &g.pos.board;
        const first: u1 = @intCast(gidx % 2);
        // Each seat's rolls, from the game's seed.
        var prngs: [2]std.Random.DefaultPrng = undefined;
        for (&prngs, 0..) |*r, s| r.* = .init(std.mem.readInt(u64, seed[0..8], .little) ^ (gidx *% 0x9e3779b97f4a7c15) ^ s);
        var end: End = .{ .scores = .{ 0, 0 }, .bingos = .{ 0, 0 }, .turns = .{ 0, 0 }, .first = first };
        while (g.playing) {
            const seat = g.on_turn;
            const bot: u1 = first ^ seat;
            const rack = g.pos.racks[seat];
            const bag = g.tilesInBag();
            var chosen: Move = undefined;
            var eq: f64 = 0;
            switch (self.players[bot]) {
                .static => {
                    const ex = g.exchangeRules();
                    self.gen.max_can_exchange = ex.max;
                    const ctx = g.equityContext();
                    var r = rack;
                    const best = try self.gen.genBest(&r, ex.allowed, &ctx);
                    chosen = best.move;
                    eq = best.equity;
                },
                .filter => |*f| {
                    try rankedForTurn(self.gpa, &g, self.gen, &self.ranked);
                    var random = prngs[seat].random();
                    const pick = try filter_mod.choose(f, &g.pos.board, g.pos.dist, self.ranked.items, .fromRandom(&random), null, &self.weights, self.gpa);
                    if (pick) |i| {
                        chosen = self.ranked.items[i].m;
                        eq = self.ranked.items[i].eq;
                    } else chosen = .pass();
                },
            }
            g.play(&chosen);
            if (moves) |list| try list.append(self.gpa, chosen);
            end.turns[bot] += 1;
            if (chosen.kind == .play and chosen.tiles_played == game_mod.rack_tile_limit) end.bingos[bot] += 1;
            if (@TypeOf(observer) != @TypeOf(null)) observer.turn(.{
                .bot = bot,
                .turn = g.turn,
                .rack = rack,
                .move = chosen,
                .equity = eq,
                .score = g.pos.scores[seat],
                .opp_score = g.pos.scores[1 - seat],
                .bag = bag,
            });
        }
        for (0..2) |s| end.scores[first ^ @as(u1, @intCast(s))] = g.pos.scores[s];
        return end;
    }
};

/// Whether a pair's two games ever chose differently.
pub fn diverge(a: []const Move, b: []const Move) bool {
    if (a.len != b.len) return true;
    for (a, b) |*x, *y| {
        if (x.kind != y.kind or !std.mem.eql(tiles.MachineLetter, x.tileSlice(), y.tileSlice())) return true;
        if (x.kind == .play and (x.row != y.row or x.col != y.col or x.vertical != y.vertical)) return true;
    }
    return false;
}

// Tests ----------------------------------------------------------------------

const testing = std.testing;
const testdata = @import("../testing/testdata.zig");

test "seeded games repeat; a pair of HastyBots never diverges" {
    var store = testdata.store();
    defer store.deinit();
    var p = try testdata.position(&store, "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL23;");
    const level1: Player = .{ .filter = .{ .findability = .{ .base = 0.2, .long = 0.07, .parallel = 0.15 } } };
    var runner: Runner = try .init(testing.allocator, &p, .{ .static, level1 });
    defer runner.deinit();
    const seed = game_mod.deriveSeed(7, 0);
    const a = try runner.play(0, seed, false, null, null);
    const b = try runner.play(0, seed, false, null, null);
    try testing.expectEqual(a, b);
    // The bot that moves first alternates with the game's index.
    try testing.expectEqual(@as(u1, 0), a.first);
    try testing.expectEqual(@as(u1, 1), (try runner.play(1, seed, false, null, null)).first);

    var hasty: Runner = try .init(testing.allocator, &p, .{ .static, .static });
    defer hasty.deinit();
    var moves: [2]std.ArrayList(Move) = .{ .empty, .empty };
    defer for (&moves) |*m| m.deinit(testing.allocator);
    var ends: [2]End = undefined;
    for (0..2) |half| ends[half] = try hasty.play(half, seed, true, null, &moves[half]);
    try testing.expect(!diverge(moves[0].items, moves[1].items));
    // The same tiles to the same seats: each bot scores what the other did.
    try testing.expectEqual(ends[0].scores[0], ends[1].scores[1]);
    try testing.expectEqual(ends[0].scores[1], ends[1].scores[0]);
}
