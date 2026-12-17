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
const mlbot = @import("mlbot.zig");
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

/// A bot: HastyBot (the best move by static equity), a filtering bot, a
/// searching bot (game/elite.zig), which sees only its own rack, or the
/// ML bot (game/mlbot.zig).
pub const Player = union(enum) {
    static,
    filter: filter_mod.Filter,
    search: elite.Options,
    random: Random,
    ml: mlbot.Options,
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
        const lv = m.leave(&rack, g.pos.dist);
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
/// best move below 1e-6) across the best `top_n`. Drawn from the game's
/// seed, so a pair's two games sample the same opening.
pub const Openings = struct {
    mean: f64,
    temperature: f64 = 0,
    top_n: usize = 50,
    uniform: f64 = 0,

    /// The game's K.
    fn plies(o: Openings, rng: std.Random) u32 {
        if (o.mean <= 0) return 0;
        return @intFromFloat(@round(rng.floatExp(f64) * o.mean));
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
    /// Each searching bot's last read in the game, for its two-turn reads:
    /// of the opponent's play before their last (or before a pass of
    /// theirs since).
    prev_reads: [2]?@import("../rangefinder/infer.zig").Result = .{ null, null },
    openings: ?Openings = null,
    /// The ML bot's features and the net's answers, and its candidates.
    ml_scratch: mlbot.Scratch = .{},
    ml_moves: std.ArrayList(Move) = .empty,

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
        self.forgetReads();
        if (self.state) |*st| st.deinit();
        self.ranked.deinit(self.gpa);
        self.weights.deinit(self.gpa);
        self.ml_scratch.deinit(self.gpa);
        self.ml_moves.deinit(self.gpa);
        self.cross_cache.deinit(self.gpa);
        self.gen.deinit();
        self.gpa.destroy(self.gen);
    }

    /// Plays game `gidx` from `seed` (paired: from a paired bag), telling
    /// `observer.turn` each turn. The moves, in order, go to `moves` if
    /// given (for a pair's divergence).
    pub fn play(self: *Runner, gidx: u64, seed: [32]u8, paired: bool, observer: anytype, moves: ?*std.ArrayList(Move)) !End {
        var g: Game = .start(self.base, seed, paired);
        self.forgetReads();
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
        // Each seat's turns since its last bingo (all of them before one):
        // what the ML bot's features know of the opponent's history.
        var since_bingo: [2]u32 = .{ 0, 0 };
        var opening_prng: std.Random.DefaultPrng = undefined;
        var opening_plies: ?u32 = null;
        if (self.openings) |o| {
            opening_prng = .init(std.mem.readInt(u64, seed[0..8], .little));
            opening_plies = o.plies(opening_prng.random());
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
                const r = try self.sampleOpening(&g, self.openings.?, opening_prng.random());
                chosen = r.m;
                eq = r.eq;
            } else {
                // An observer that looks at each position before its move
                // (game/pegfit.zig's) gets it here.
                if (@TypeOf(observer) != @TypeOf(null) and @hasDecl(@TypeOf(observer.*), "before")) try observer.before(&g, gidx);
                const truth: ?[]const tiles.MachineLetter = if (kept[1 - seat]) |*k| k.slice() else null;
                const c = try self.chooseMove(&g, bot, last, truth, prngs[seat].random(), turnSeed(seed, g.turn), since_bingo[1 - seat]);
                chosen = c.move;
                eq = c.equity;
                read = c.read;
            }
            last = seen(&chosen);
            since_bingo[seat] = if (chosen.kind == .play and chosen.tiles_played == game_mod.rack_tile_limit) 0 else since_bingo[seat] + 1;
            kept[seat] = if (chosen.kind == .pass) null else .of(chosen.leave(&rack, g.pos.dist));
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
    /// and `search_seed` its searches' seed; `opp_since_bingo` the
    /// opponent's turns since their last bingo (the ML bot's features).
    pub fn chooseMove(self: *Runner, g: *Game, bot: u1, last: ?position.LastMove, truth: ?[]const tiles.MachineLetter, random: std.Random, search_seed: [32]u8, opp_since_bingo: u32) !Choice {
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
            .ml => |*o| {
                // An empty bag: the best move by static equity, as Macondo's
                // ML bot plays its endgames.
                if (g.tilesInBag() == 0) return self.staticBest(g, rack);
                try rankedForTurn(self.gpa, g, self.gen, &self.ranked);
                const all = self.ranked.items;
                if (all.len == 0) return .{ .move = .pass(), .equity = 0 };
                const n = @min(o.candidates, all.len);
                try self.ml_moves.resize(self.gpa, n);
                for (all[0..n], self.ml_moves.items) |r, *m| m.* = r.m;
                const view = viewFor(g, last);
                const i = try mlbot.choose(self.gpa, o, &view, self.ml_moves.items, .{ .opp_turns_since_bingo = opp_since_bingo }, &self.ml_scratch);
                return .{ .move = all[i].m, .equity = all[i].eq };
            },
            .search => |*o| {
                const shared = self.shared orelse return error.NoSearchSetUp;
                const view = viewFor(g, last);
                // After a pass the opponent holds the rack the bot's last
                // read was of.
                const held = if (last) |lm| lm.move.kind == .pass or lm.phony else false;
                var c = try elite.turn(self.gpa, shared, &self.state.?, &view, search_seed, g.turn, o.*, .{
                    .truth = truth,
                    .prev_read = if (self.prev_reads[bot]) |*r| r else null,
                    .held = held,
                });
                // The read to carry from next: this turn's, or none if it
                // made none (it would be of an older play), but after a
                // pass the one it had.
                if (c.kept != null or !held) {
                    if (self.prev_reads[bot]) |*r| r.deinit(self.gpa);
                    self.prev_reads[bot] = c.kept;
                    c.kept = null;
                }
                if (c.kept) |*k| k.deinit(self.gpa);
                return .{ .move = c.move, .equity = c.equity, .read = c.read };
            },
        }
    }

    /// Lets go of the bots' last reads (a new game).
    fn forgetReads(self: *Runner) void {
        for (&self.prev_reads) |*r| {
            if (r.*) |*x| x.deinit(self.gpa);
            r.* = null;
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
    fn sampleOpening(self: *Runner, g: *const Game, o: Openings, rng: std.Random) !Ranked {
        try rankedForTurn(self.gpa, g, self.gen, &self.ranked);
        const all = self.ranked.items;
        if (o.uniform > 0 and rng.float(f64) < o.uniform) return all[rng.uintLessThan(u32, @intCast(all.len))];
        const moves = all[0..@min(if (o.top_n == 0) 50 else o.top_n, all.len)];
        if (o.temperature < 1e-6) return moves[0];
        return self.softmaxPick(moves, o.temperature, rng.float(f64));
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
            const p = @exp((m.eq - moves[0].eq) / temperature);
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
    const level1: Player = .{ .filter = .{ .costs = .{ .word = 9.326052133700504, .long = 46.170007928467186, .find_slope = 17.36197562 }, .temperature = 4.9159 } };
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

test "two-turn reads: a carried read and the leave the opponent really kept" {
    var store = testdata.store();
    defer store.deinit();
    var p = try testdata.position(&store, "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL23;");
    var z = try @import("../endgame/zobrist.zig").Zobrist.init(testing.allocator, p.board.dim, @splat(0x5a));
    defer z.deinit(testing.allocator);
    const shared: elite.Shared = .{ .io = testing.io, .win_table = try store.winTable(@import("build_options").data_path), .zobrist = &z };
    // A 1-ply sim bot carrying at power 1, against HastyBot: a few games
    // with a small read, the mechanics only (a read that small misleads:
    // its own lift on the true leave is below 0). Whether carrying helps
    // is measured with real reads in autoplay's log (its carryBits
    // column), the games played at once.
    var reader: elite.Options = .{
        .searches = .{ .endgame = false, .peg = false, .fixed_plies = 1 },
        .candidates = 3,
        .cap = 8,
        .best_cap = 16,
        .leaves = false,
        .infer_budget = 12,
        .read = .{ .sim_iters = 20 },
        .carry_power = 1,
    };
    const games: u64 = 6;
    const Stats = struct {
        reads: usize = 0,
        carried: usize = 0,
        bits: f64 = 0,
        up: usize = 0,
        /// The raw reads' own lift on the true leave (log2 post / prior),
        /// on the turns carried.
        lift: f64 = 0,
        lifted: usize = 0,
        rows: std.ArrayList(Turn) = .empty,
        pub fn turn(s: *@This(), t: Turn) void {
            s.rows.append(testing.allocator, t) catch unreachable;
            const r = t.read orelse return;
            s.reads += 1;
            const b = r.carry_bits orelse return;
            if (r.grade) |g| if (!std.math.isNan(g.lift_bits)) {
                s.lift += g.lift_bits;
                s.lifted += 1;
            };
            s.carried += 1;
            s.bits += b;
            if (b > 0) s.up += 1;
        }
    };
    var stats: [2]Stats = .{ .{}, .{} };
    defer for (&stats) |*s| s.rows.deinit(testing.allocator);
    for (0..2) |run| {
        var runner: Runner = try .init(testing.allocator, &p, .{ .{ .search = reader }, .static });
        defer runner.deinit();
        runner.setSearch(shared, 0);
        for (0..games) |gi| _ = try runner.play(gi, game_mod.deriveSeed(11, gi), false, &stats[run], null);
    }
    const s = &stats[0];
    std.debug.print("\n  two-turn reads: {d} games, {d} reads, {d} carried; true leave's share moved {d:.3} bits a carried read on average, up in {d}; the raw reads' own lift on it {d:.3} bits\n", .{
        games,                                                               s.reads, s.carried, if (s.carried > 0) s.bits / @as(f64, @floatFromInt(s.carried)) else 0, s.up,
        if (s.lifted > 0) s.lift / @as(f64, @floatFromInt(s.lifted)) else 0,
    });
    // Carried reads happen, graded, and the games replay.
    try testing.expect(s.carried > 0);
    try testing.expectEqual(s.rows.items.len, stats[1].rows.items.len);
    for (s.rows.items, stats[1].rows.items) |a, b| {
        try testing.expect(@import("../preendgame/peg.zig").sameMove(&a.move, &b.move));
        try testing.expectEqual(a.equity, b.equity);
    }

    // Carrying changes the sims' deals, so the games: the same bot without it.
    reader.carry_power = 0;
    var plain: Stats = .{};
    defer plain.rows.deinit(testing.allocator);
    var runner: Runner = try .init(testing.allocator, &p, .{ .{ .search = reader }, .static });
    defer runner.deinit();
    runner.setSearch(shared, 0);
    for (0..games) |gi| _ = try runner.play(gi, game_mod.deriveSeed(11, gi), false, &plain, null);
    try testing.expectEqual(0, plain.carried);
    var same = plain.rows.items.len == s.rows.items.len;
    if (same) for (plain.rows.items, s.rows.items) |a, b| {
        if (!@import("../preendgame/peg.zig").sameMove(&a.move, &b.move)) same = false;
    };
    try testing.expect(!same);
}

/// The best move by static equity for the player on turn in `g` (HastyBot's).
fn hastyMove(gpa: Allocator, g: *const Game, last: ?position.LastMove) !Move {
    const view = viewFor(g, last);
    const ranked = try @import("ranked.zig").rankedMoves(gpa, &view, 1);
    defer gpa.free(ranked);
    return ranked[0].m;
}

/// The share of `leaves`' weight on leaves holding all of `want` (sorted),
/// or on the one equal to it.
fn shareWith(leaves: []const @import("../rangefinder/infer.zig").Leave, want: []const tiles.MachineLetter, exact: bool) f64 {
    var total: f64 = 0;
    var hit: f64 = 0;
    for (leaves) |*l| {
        total += l.weight;
        const ok = if (exact) std.mem.eql(tiles.MachineLetter, l.slice(), want) else holdsAll(l.slice(), want);
        if (ok) hit += l.weight;
    }
    return if (total > 0) hit / total else 0;
}

fn holdsAll(leave: []const tiles.MachineLetter, want: []const tiles.MachineLetter) bool {
    var i: usize = 0;
    for (want) |t| {
        while (i < leave.len and leave[i] < t) i += 1;
        if (i == leave.len or leave[i] != t) return false;
        i += 1;
    }
    return true;
}

/// 1 + the leaves weighed more than the one equal to `want`; 0 if none is.
fn rankOf(leaves: []const @import("../rangefinder/infer.zig").Leave, want: []const tiles.MachineLetter) usize {
    var w: ?f64 = null;
    for (leaves) |*l| if (std.mem.eql(tiles.MachineLetter, l.slice(), want)) {
        w = l.weight;
    };
    const ww = w orelse return 0;
    var r: usize = 1;
    for (leaves) |l| if (l.weight > ww) {
        r += 1;
    };
    return r;
}

fn letters(ts: []const tiles.MachineLetter, ld: *const tiles.LetterDistribution, buf: []u8) []const u8 {
    var n: usize = 0;
    for (ts) |t| {
        const s = ld.letter(t, false);
        @memcpy(buf[n..][0..s.len], s);
        n += s.len;
    }
    return buf[0..n];
}

test "two-turn reads: a scenario, the tiles of the earlier leave kept" {
    const infer_mod = @import("../rangefinder/infer.zig");
    const carry_mod = @import("../rangefinder/carry.zig");
    const gpa = testing.allocator;
    var store = testdata.store();
    defer store.deinit();
    // The opponent moves first. The test knows both racks; the reads see
    // only ours.
    var p = try testdata.position(&store, "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 EIRSTVZ/AEINOUW 0/0 0 lex NWL23;");
    const ld = p.dist;
    var g: Game = try .fromPosition(&p, game_mod.deriveSeed(6, 0));
    const win_table = try store.winTable(@import("build_options").data_path);
    const debug = @import("builtin").mode == .debug;
    const ro: infer_mod.Options = if (debug) .{ .budget = 60, .sim_iters = 60, .threads = 4 } else .{ .threads = 8 };
    var b1: [64]u8 = undefined;
    var b2: [64]u8 = undefined;
    var b3: [64]u8 = undefined;
    var b4: [64]u8 = undefined;
    const print = std.debug.print;

    // 1. Their first play, keeping L1.
    const rack1 = g.pos.racks[g.on_turn];
    const m1 = try hastyMove(gpa, &g, null);
    const l1 = KeptLeave.of(m1.leave(&rack1, ld));
    var rb: [16]tiles.MachineLetter = undefined;
    print("\n  1. They hold {s}, play {s} (score {d}), keeping {s}.\n", .{
        letters(rb[0..rack1.tiles(&rb)], ld, &b1),
        blk: {
            var w: std.Io.Writer = .fixed(&b2);
            try m1.formatOn(&g.pos.board, ld, &w);
            break :blk w.buffered();
        },
        m1.score,
        letters(l1.slice(), ld, &b3),
    });
    g.play(&m1);
    var last = seen(&m1);

    // 2. Our read of it.
    var view = viewFor(&g, last);
    var read1 = try infer_mod.infer(gpa, testing.io, &view, game_mod.deriveSeed(6, 1), 1, win_table, ro);
    defer read1.deinit(gpa);
    print("  2. Our read of it: {d} leaves; the one kept ranks {d}, share {d:.4} (prior {d:.4}).\n", .{
        read1.leaves.len, rankOf(read1.leaves, l1.slice()), shareWith(read1.leaves, l1.slice(), true), read1.prior(l1.slice()) orelse 0,
    });
    const ours = try hastyMove(gpa, &g, last);
    g.play(&ours);
    last = seen(&ours);

    // 3. Their rack now: L1 and what they drew. Their second play keeps L2.
    const rack2 = g.pos.racks[g.on_turn];
    var r2: [16]tiles.MachineLetter = undefined;
    const n2 = rack2.tiles(&r2);
    const before_m2 = g;
    const m2 = try hastyMove(gpa, &g, last);
    const l2 = KeptLeave.of(m2.leave(&rack2, ld));
    print("  3. They hold {s} (their {s} and what they drew), play {s}, keeping {s}.\n", .{
        letters(r2[0..n2], ld, &b1),  letters(l1.slice(), ld, &b2),
        blk: {
            var w: std.Io.Writer = .fixed(&b3);
            try m2.formatOn(&g.pos.board, ld, &w);
            break :blk w.buffered();
        },
        letters(l2.slice(), ld, &b4),
    });
    g.play(&m2);
    view = viewFor(&g, seen(&m2));
    var read2 = try infer_mod.infer(gpa, testing.io, &view, game_mod.deriveSeed(6, 3), 3, win_table, ro);
    defer read2.deinit(gpa);
    const carried = (try carry_mod.carry(gpa, &read2, &read1, 1)).?;
    defer gpa.free(carried);

    // 4. Their second leave, read alone and carried.
    print("  4. Our read of it: the leave kept ranks {d}, share {d:.4}; carried, ranks {d}, share {d:.4}.\n", .{
        rankOf(read2.leaves, l2.slice()), shareWith(read2.leaves, l2.slice(), true),
        rankOf(carried, l2.slice()),      shareWith(carried, l2.slice(), true),
    });
    // Each tile of L1 they still hold: the chance the read gives it.
    var kept_from_l1: [game_mod.rack_tile_limit]tiles.MachineLetter = undefined;
    var nk: usize = 0;
    {
        var have: [tiles.max_alphabet_size]u8 = @splat(0);
        for (l2.slice()) |t| have[t] += 1;
        for (l1.slice()) |t| if (have[t] > 0) {
            have[t] -= 1;
            kept_from_l1[nk] = t;
            nk += 1;
        };
    }
    for (kept_from_l1[0..nk]) |t| {
        print("     {s}, kept since their first play: held in {d:.3} of the read, {d:.3} carried.\n", .{
            ld.letter(t, false), shareWith(read2.leaves, &.{t}, false), shareWith(carried, &.{t}, false),
        });
    }
    try testing.expect(rankOf(carried, l2.slice()) > 0);

    // 5. Had their second turn been a phony taken back, showing two of
    // their tiles: they hold the rack of 3, and every leave dealt holds
    // the two shown.
    var g2 = before_m2;
    g2.on_turn = 1 - g2.on_turn;
    const our_view = viewFor(&g2, null);
    const unseen = our_view.unseenRack(0);
    var shown: [2]tiles.MachineLetter = .{ r2[0], r2[n2 - 1] };
    std.mem.sort(tiles.MachineLetter, &shown, {}, std.sort.asc(tiles.MachineLetter));
    const held = (try carry_mod.held(gpa, &read1, unseen.counts[0..ld.size], game_mod.rack_tile_limit, &shown, 1)).?;
    defer gpa.free(held);
    for (held) |*l| try testing.expect(holdsAll(l.slice(), &shown));
    // Knowing only the shown tiles, the same with every leave's likelihood
    // 1: the read's prior with them.
    var flat = read1;
    const flat_leaves = try gpa.dupe(infer_mod.Leave, read1.leaves);
    defer gpa.free(flat_leaves);
    for (flat_leaves, read1.info) |*l, in| l.weight = in.prior;
    flat.leaves = flat_leaves;
    const base = (try carry_mod.held(gpa, &flat, unseen.counts[0..ld.size], game_mod.rack_tile_limit, &shown, 1)).?;
    defer gpa.free(base);
    // The leave dealt that is theirs: L1 and the shown tiles it lacks.
    var truth: [game_mod.rack_tile_limit]tiles.MachineLetter = undefined;
    var nt: usize = l1.len;
    @memcpy(truth[0..l1.len], l1.slice());
    {
        var have: [tiles.max_alphabet_size]u8 = @splat(0);
        for (l1.slice()) |t| have[t] += 1;
        for (shown) |t| {
            if (have[t] > 0) have[t] -= 1 else {
                truth[nt] = t;
                nt += 1;
            }
        }
    }
    std.mem.sort(tiles.MachineLetter, truth[0..nt], {}, std.sort.asc(tiles.MachineLetter));
    print("  5. Instead a phony shows {s}: every leave dealt holds it; theirs, {s}, ranks {d}, share {d:.4} carried, against {d}, {d:.4} knowing only the tiles shown.\n", .{
        letters(&shown, ld, &b1),   letters(truth[0..nt], ld, &b2),
        rankOf(held, truth[0..nt]), shareWith(held, truth[0..nt], true),
        rankOf(base, truth[0..nt]), shareWith(base, truth[0..nt], true),
    });
    try testing.expect(rankOf(held, truth[0..nt]) > 0);
}
