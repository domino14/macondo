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
const elite = @import("elite.zig");
const gorand = @import("../gocompat/gorand.zig");
const gomath = @import("../gocompat/gomath.zig");
const Allocator = std.mem.Allocator;
const Move = move_mod.Move;
const Game = game_mod.Game;

/// A player's own equity values (Macondo's leaveFile, pegFile and
/// NO_LEAVE_BOT), in place of the position's: they value its moves, its
/// searches' moves for both sides, and its reads.
pub const Values = struct {
    leaves: ?*const @import("../data/kwg.zig").Klv,
    peg: []const f64,
    /// The rack info table made from `leaves`, if any.
    rit: ?*const @import("../data/rit.zig").Rit,
};

/// A bot: HastyBot (the best move by static equity), a filtering bot, or
/// a searching bot (game/elite.zig), which sees only its own rack.
pub const Player = union(enum) {
    static,
    filter: filter_mod.Filter,
    search: elite.Options,
    random: Random,
};

/// Macondo's RANDOM_BOT_WITH_TEMPERATURE: while more than `bag` tiles are
/// in the bag, a softmax over static equity (`temperature` in points)
/// across the best `top_n` moves, drawn from the game's seed; then the
/// best move.
pub const Random = struct {
    temperature: f64,
    bag: i32,
    top_n: usize = 50,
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
    /// The game's sampled opening plies, when the run samples openings.
    opening_plies: ?u32 = null,
    /// A searching bot's read, graded on the leave the opponent kept.
    read: ?elite.Read = null,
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

const Quick = struct { move: Move, equity: f64 };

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

/// Random openings, as Macondo's autoplay samples them (OpeningConfig in
/// automatic/game_runner.go): each game's first K plies are sampled
/// instead of played by the bots, K the rounded draw of an exponential of
/// mean `mean`. A sampled ply is, with probability `uniform`, any move
/// alike; else a softmax over static equity (`temperature` in points; the
/// best move below 1e-6) across the best `top_n`. Drawn with Go's
/// math/rand seeded from the game's seed, as Macondo draws them, so a
/// pair's two games sample the same opening.
pub const Openings = struct {
    mean: f64,
    temperature: f64 = 0,
    top_n: usize = 50,
    uniform: f64 = 0,

    /// The game's K.
    fn plies(o: Openings, rng: *gorand.Rand) u32 {
        if (o.mean <= 0) return 0;
        return @intFromFloat(@round(rng.expFloat64() * o.mean));
    }
};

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
    /// For searching bots (setSearch): what the games' searches read, and
    /// the game's own table, kept from game to game.
    shared: ?elite.Shared = null,
    state: ?elite.State = null,
    /// Each bot's quick endgames (needs setSearch), if it plays them: not
    /// a searching bot's that solves its endgames.
    quick: [2]?elite.QuickEndgame = .{ null, null },
    /// Each bot's own equity values, if not the position's.
    values: [2]?Values = .{ null, null },
    openings: ?Openings = null,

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

    /// Readies the runner for searching bots, each game's endgame table
    /// `tt_bytes` (at least 2^24 entries) once a search needs one.
    pub fn setSearch(self: *Runner, shared: elite.Shared, tt_bytes: u64) void {
        self.shared = shared;
        if (self.state == null) self.state = .init(self.gpa, tt_bytes);
    }

    pub fn deinit(self: *Runner) void {
        if (self.state) |*st| st.deinit();
        self.ranked.deinit(self.gpa);
        self.weights.deinit(self.gpa);
        self.cross_cache.deinit(self.gpa);
        self.gen.deinit();
        self.gpa.destroy(self.gen);
    }

    /// Plays game `gidx` from `seed` (paired: from a paired bag), telling
    /// `observer.turn` each turn. The moves, in order, go to `moves` if
    /// given (for a pair's divergence).
    pub fn play(self: *Runner, gidx: u64, seed: [32]u8, paired: bool, observer: anytype, moves: ?*std.ArrayList(Move)) !End {
        var g: Game = .start(self.base, seed, paired);
        g.cross_cache = &self.cross_cache;
        self.gen.board = &g.pos.board;
        const first: u1 = @intCast(gidx % 2);
        // Each seat's rolls, from the game's seed.
        var prngs: [2]std.Random.DefaultPrng = undefined;
        for (&prngs, 0..) |*r, s| r.* = .init(std.mem.readInt(u64, seed[0..8], .little) ^ (gidx *% 0x9e3779b97f4a7c15) ^ s);
        var end: End = .{ .scores = .{ 0, 0 }, .bingos = .{ 0, 0 }, .turns = .{ 0, 0 }, .first = first };
        // The last move as the player to move saw it, for a read.
        var last: ?position.LastMove = null;
        // What each seat kept on its last move (none after a pass), sorted:
        // the truth a read is graded on, and an oracle deals.
        var kept: [2]?KeptLeave = .{ null, null };
        var opening_rng: gorand.Rand = undefined;
        var opening_plies: ?u32 = null;
        if (self.openings) |o| {
            opening_rng = .init(@bitCast(std.mem.readInt(u64, seed[0..8], .little)));
            opening_plies = o.plies(&opening_rng);
        }
        while (g.playing) {
            const seat = g.on_turn;
            const bot: u1 = first ^ seat;
            self.install(&g, bot);
            const rack = g.pos.racks[seat];
            const bag = g.tilesInBag();
            var chosen: Move = undefined;
            var eq: f64 = 0;
            var read: ?elite.Read = null;
            if (opening_plies != null and g.turn < opening_plies.?) {
                const r = try self.sampleOpening(&g, self.openings.?, &opening_rng);
                chosen = r.m;
                eq = r.eq;
            } else {
                const truth: ?[]const tiles.MachineLetter = if (kept[1 - seat]) |*k| k.slice() else null;
                const c = try self.chooseMove(&g, bot, last, truth, prngs[seat].random(), turnSeed(seed, g.turn));
                chosen = c.move;
                eq = c.equity;
                read = c.read;
            }
            last = seen(&chosen);
            kept[seat] = if (chosen.kind == .pass) null else .of(chosen.leave(&rack));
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
                .opening_plies = opening_plies,
                .read = read,
            });
        }
        for (0..2) |s| end.scores[first ^ @as(u1, @intCast(s))] = g.pos.scores[s];
        return end;
    }

    /// A bot's choice for one turn.
    pub const Choice = struct { move: Move, equity: f64, read: ?elite.Read = null };

    /// `bot`'s move in `g` (its seat on turn, its equity values installed):
    /// its quick endgame if it plays one, else its own choice. `last` is
    /// the opponent's last move as the bot saw it, `truth` what they kept
    /// on it (a read's grade, an oracle's deal), `random` the seat's rolls
    /// and `search_seed` its searches' seed.
    pub fn chooseMove(self: *Runner, g: *Game, bot: u1, last: ?position.LastMove, truth: ?[]const tiles.MachineLetter, random: std.Random, search_seed: [32]u8) !Choice {
        if (try self.quickMove(bot, g, last)) |m| return .{ .move = m.move, .equity = m.equity };
        const rack = g.pos.racks[g.on_turn];
        switch (self.players[bot]) {
            .static => return self.staticBest(g, rack),
            .filter => |*f| {
                try rankedForTurn(self.gpa, g, self.gen, &self.ranked);
                var rnd = random;
                const pick = try filter_mod.choose(f, &g.pos.board, g.pos.dist, self.ranked.items, .fromRandom(&rnd), null, &self.weights, self.gpa);
                if (pick) |i| return .{ .move = self.ranked.items[i].m, .equity = self.ranked.items[i].eq };
                return .{ .move = .pass(), .equity = 0 };
            },
            .random => |r| {
                if (g.tilesInBag() <= r.bag) return self.staticBest(g, rack);
                try rankedForTurn(self.gpa, g, self.gen, &self.ranked);
                const all = self.ranked.items;
                var rnd = random;
                const pick = try self.softmaxPick(all[0..@min(r.top_n, all.len)], r.temperature, rnd.float(f64));
                return .{ .move = pick.m, .equity = pick.eq };
            },
            .search => |*o| {
                const shared = self.shared orelse return error.NoSearchSetUp;
                const view = viewFor(g, last);
                const c = try elite.turn(self.gpa, shared, &self.state.?, &view, search_seed, g.turn, o.*, truth);
                return .{ .move = c.move, .equity = c.equity, .read = c.read };
            },
        }
    }

    /// The best move by static equity.
    fn staticBest(self: *Runner, g: *const Game, rack: tiles.Rack) !Choice {
        const ex = g.exchangeRules();
        self.gen.max_can_exchange = ex.max;
        const ctx = g.equityContext();
        var r = rack;
        const best = try self.gen.genBest(&r, ex.allowed, &ctx);
        return .{ .move = best.move, .equity = best.equity };
    }

    /// Values `bot`'s moves with its own equity values, or the position's.
    pub fn install(self: *Runner, g: *Game, bot: u1) void {
        const v: Values = self.values[bot] orelse .{ .leaves = self.base.leaves, .peg = self.base.peg, .rit = self.base.rit };
        g.pos.leaves = v.leaves;
        g.pos.peg = v.peg;
        g.pos.rit = v.rit;
        self.gen.rit = v.rit;
    }

    /// A sampled opening move (Openings), as Macondo's sampleOpeningMove
    /// and ChooseMoveWithExplorationRand draw it.
    fn sampleOpening(self: *Runner, g: *const Game, o: Openings, rng: *gorand.Rand) !Ranked {
        try rankedForTurn(self.gpa, g, self.gen, &self.ranked);
        const all = self.ranked.items;
        if (o.uniform > 0 and rng.float64() < o.uniform) return all[rng.intn(all.len)];
        const moves = all[0..@min(if (o.top_n == 0) 50 else o.top_n, all.len)];
        if (o.temperature < 1e-6) return moves[0];
        return self.softmaxPick(moves, o.temperature, rng.float64());
    }

    /// A move of `moves` (best first) by a softmax over their equity at
    /// `temperature`, `u` the uniform draw: Macondo's
    /// ChooseMoveWithExplorationRand.
    fn softmaxPick(self: *Runner, moves: []const Ranked, temperature: f64, u: f64) !Ranked {
        if (temperature < 1e-6) return moves[0];
        const probs = &self.weights;
        probs.clearRetainingCapacity();
        var sum: f64 = 0;
        for (moves) |m| {
            const p = gomath.exp((m.eq - moves[0].eq) / temperature);
            try probs.append(self.gpa, p);
            sum += p;
        }
        for (probs.items) |*p| p.* /= sum;
        var cdf: f64 = 0;
        for (moves, probs.items) |m, p| {
            cdf += p;
            if (u < cdf) return m;
        }
        return moves[moves.len - 1];
    }

    /// `bot`'s quick endgame move, if it plays one this turn.
    fn quickMove(self: *Runner, bot: u1, g: *const Game, last: ?position.LastMove) !?Quick {
        const q = self.quick[bot] orelse return null;
        if (g.tilesInBag() > 0) return null;
        switch (self.players[bot]) {
            .search => |o| if (o.searches.endgame) return null,
            else => {},
        }
        const view = viewFor(g, last);
        if (!q.applies(&view)) return null;
        const shared = self.shared orelse return error.NoSearchSetUp;
        const m = try elite.quickEndgame(self.gpa, shared, &self.state.?, &view, q) orelse return null;
        return .{ .move = m, .equity = elite.staticEquity(&view, &m) };
    }
};

/// A leave's tiles, sorted.
const KeptLeave = struct {
    tiles: [game_mod.rack_tile_limit]tiles.MachineLetter = undefined,
    len: u8 = 0,

    fn of(r: tiles.Rack) KeptLeave {
        var k: KeptLeave = .{};
        var buf: [tiles.max_alphabet_size * 8]tiles.MachineLetter = undefined;
        const n = r.tiles(&buf);
        @memcpy(k.tiles[0..n], buf[0..n]);
        k.len = @intCast(n);
        return k;
    }

    fn slice(k: *const KeptLeave) []const tiles.MachineLetter {
        return k.tiles[0..k.len];
    }
};

/// The game as the player on turn sees it, as player 0: their rack, the
/// opponent's rack full but unknown (its tiles unseen, out of the bag), and
/// the opponent's last move.
pub fn viewFor(g: *const Game, last: ?position.LastMove) position.Position {
    const s = g.on_turn;
    var v = g.pos;
    v.racks = .{ g.pos.racks[s], .{} };
    v.scores = .{ g.pos.scores[s], g.pos.scores[1 - s] };
    v.scoreless_turns = g.scoreless_turns;
    v.max_scoreless_turns = g.max_scoreless_turns;
    v.full_racks = true;
    v.last_move = last;
    return v;
}

/// A move as the opponent sees it: an exchange's tiles unknown, only
/// their number.
fn seen(m: *const Move) position.LastMove {
    var lm = m.*;
    if (lm.kind == .exchange) @memset(lm.tiles[0..lm.len], 0);
    return .{ .move = lm, .score = m.score };
}

/// The seed of a searching bot's turn: SHA-256 of the game's seed and the
/// turn's number, big-endian.
pub fn turnSeed(seed: [32]u8, turn_no: u32) [32]u8 {
    var buf: [36]u8 = undefined;
    buf[0..32].* = seed;
    std.mem.writeInt(u32, buf[32..36], turn_no, .big);
    var out: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(&buf, &out, .{});
    return out;
}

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
