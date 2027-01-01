//! `autoplay` and `autoplayer`: games between bots, their logs; and a
//! bot's own turn, `go turn` and `go auto`.

const std = @import("std");
const atomic64 = @import("../atomic.zig");
const Writer = std.Io.Writer;
const data = @import("../data/data.zig");
const tiles = @import("../data/tiles.zig");
const mlbot = @import("../game/mlbot.zig");
const cross_set = @import("../board/cross_set.zig");
const Position = @import("../board/position.zig").Position;
const movegen = @import("../movegen/movegen.zig");
const Move = @import("../board/move.zig").Move;
const game_mod = @import("../game/game.zig");
const filter_mod = @import("../game/filter.zig");
const autoplay_mod = @import("../game/autoplay.zig");
const pegfit_mod = @import("../game/pegfit.zig");
const elite = @import("../game/elite.zig");
const sim_mod = @import("../montecarlo/sim.zig");
const endgame = @import("../endgame/endgame.zig");

const Error = @import("engine.zig").Error;
const Engine = @import("engine.zig").Engine;
const Background = @import("engine.zig").Background;
const fail = @import("params.zig").fail;
const failNull = @import("params.zig").failNull;
const isMoveToken = @import("params.zig").isMoveToken;
const Params = @import("params.zig").Params;
const stopCondition = @import("params.zig").stopCondition;
const filterOption = @import("gen.zig").filterOption;
const goSim = @import("sim.zig").goSim;
const elite_sim_cap = @import("sim.zig").elite_sim_cap;
const default_sim_best_cap = @import("sim.zig").default_sim_best_cap;
const goEndgame = @import("endgame.zig").goEndgame;
const goPeg = @import("peg.zig").goPeg;
const readOption = @import("infer.zig").readOption;
const valueNet = @import("results.zig").valueNet;
const TestEngine = @import("testing.zig").TestEngine;

/// `autoplay games <n> seed <master> [pairs] [moves]`: plays n games
/// between static players (HastyBot) on the position's layout and
/// lexicon, game i seeded with automatic.DeriveSeed(master, i) as the
/// Go engine's autoplay seeds it (with `pairs`, pair i's two games
/// share that seed in paired-bag mode). Writes `game <i> score <a> <b>
/// turns <t>` per game (with `moves`, each move first as `move <i>
/// <move> score <s> equity <e>`), then `autoplayok games <n>`.
///
/// With `log`, the bots `autoplayer` set play, in the background on
/// `threads` workers (the Threads option's by default; `stop` ends it
/// after the games under way), and the lines are Macondo's autoplay
/// log: `logturn <row>` per turn, `loggame <row>` per game (with
/// `pairs`, the pair and whether its games diverged), rows as
/// automatic/game_runner.go writes them; then `autoplayok games <n>`.
/// With `pairs`, games is the number of games, two per pair. With
/// `openings <mean> <temperature> <topn> <uniform>`, each game's first
/// plies are sampled (autoplay.Openings), and each row ends with their
/// number.
pub fn autoplay(self: *Engine, args: []const u8, out: *Writer) Error!void {
    const p = &(self.position orelse return fail(out, "no-position", ""));
    var games: u64 = 1;
    var master: u64 = 1;
    var pairs = false;
    var show_moves = false;
    var log = false;
    var threads: u32 = self.options.threads;
    var game_hash_mb: u64 = default_game_hash_mb;
    var openings: ?autoplay_mod.Openings = null;
    var pegfit: ?pegfit_mod.Settings = null;
    var tokens = std.mem.tokenizeAny(u8, args, " \t\r");
    while (tokens.next()) |key| {
        if (std.mem.eql(u8, key, "openings")) {
            var v: [4]f64 = undefined;
            for (&v) |*x| {
                const t = tokens.next() orelse return fail(out, "bad-autoplay", key);
                x.* = std.fmt.parseFloat(f64, t) catch return fail(out, "bad-autoplay", key);
                if (!(x.* >= 0) or std.math.isInf(x.*)) return fail(out, "bad-autoplay", key);
            }
            if (v[2] != @trunc(v[2]) or v[2] > 100_000 or v[3] > 1) return fail(out, "bad-autoplay", key);
            openings = .{ .mean = v[0], .temperature = v[1], .top_n = @intFromFloat(v[2]), .uniform = v[3] };
        } else if (std.mem.eql(u8, key, "pegfit")) {
            const rollouts = tokens.next() orelse return fail(out, "bad-autoplay", key);
            const values = tokens.next() orelse return fail(out, "bad-autoplay", key);
            const ro = std.fmt.parseInt(u32, rollouts, 10) catch return fail(out, "bad-autoplay", key);
            const va = std.fmt.parseInt(usize, values, 10) catch return fail(out, "bad-autoplay", key);
            if (ro == 0 or ro > 100_000 or va <= movegen.rack_tile_limit or va > pegfit_mod.max_values) return fail(out, "bad-autoplay", key);
            pegfit = .{ .rollouts = ro, .values = va };
        } else if (std.mem.eql(u8, key, "pairs")) {
            pairs = true;
        } else if (std.mem.eql(u8, key, "moves")) {
            show_moves = true;
        } else if (std.mem.eql(u8, key, "log")) {
            log = true;
        } else if (std.mem.eql(u8, key, "gamehash")) {
            const v = tokens.next() orelse return fail(out, "bad-autoplay", key);
            game_hash_mb = std.fmt.parseInt(u64, v, 10) catch return fail(out, "bad-autoplay", key);
            if (game_hash_mb == 0 or game_hash_mb > 1 << 20) return fail(out, "bad-autoplay", key);
        } else if (std.mem.eql(u8, key, "games") or std.mem.eql(u8, key, "seed") or std.mem.eql(u8, key, "threads")) {
            const v = tokens.next() orelse return fail(out, "bad-autoplay", key);
            const n = std.fmt.parseInt(u64, v, 10) catch return fail(out, "bad-autoplay", key);
            switch (key[0]) {
                'g' => games = n,
                's' => master = n,
                else => threads = @intCast(std.math.clamp(n, 1, 1024)),
            }
        } else return fail(out, "bad-autoplay", key);
    }
    if (log) {
        if (pairs and games % 2 != 0) return fail(out, "bad-autoplay", "odd-pairs");
        if (pegfit != null and (pairs or openings != null)) return fail(out, "bad-autoplay", "pegfit");
        return startAutoplay(self, p, games, master, pairs, threads, game_hash_mb, openings, pegfit, out);
    }
    if (openings != null) return fail(out, "bad-autoplay", "openings");
    if (pegfit != null) return fail(out, "bad-autoplay", "pegfit");

    const gen = try self.gpa.create(movegen.Generator);
    defer self.gpa.destroy(gen);
    gen.* = .init(self.gpa, &p.board, p.lexicon.kwg, p.dist);
    defer gen.deinit();
    gen.word_map = p.word_map;
    gen.rit = p.rit;
    var cross_cache: cross_set.Cache = try .init(self.gpa, cross_set.Cache.default_index_bits);
    defer cross_cache.deinit(self.gpa);
    for (0..@intCast(games)) |gi| {
        const seed = game_mod.deriveSeed(master, if (pairs) gi / 2 else gi);
        var g: game_mod.Game = .start(p, seed, pairs);
        g.cross_cache = &cross_cache;
        gen.board = &g.pos.board;
        while (g.playing) {
            const best = try game_mod.playStaticTurn(&g, gen);
            if (show_moves) {
                try out.print("move {d} ", .{gi});
                // The board shows the move: its through tiles are there.
                try best.move.formatOn(&g.pos.board, p.dist, out);
                try out.print(" score {d} equity {d}\n", .{ best.move.score, best.equity });
            }
        }
        try out.print("game {d} score {d} {d} turns {d}\n", .{ gi, g.pos.scores[0], g.pos.scores[1], g.turn });
    }
    try out.print("autoplayok games {d}\n", .{games});
}

/// `autoplayer <1|2> <name> gen [softmax <temperature>] [wordcost <p>]
/// [longcost <p>] [findslope <p>] [commonwords <lexicon>] [twos 0|1]`:
/// the bot `autoplay ... log`
/// plays as player 1 or 2 (the name its log gives), with the options
/// of `go gen`: HastyBot, or a filtering bot. `autoplayer <1|2> <name>
/// auto [...]`: a searching bot (autoSearcher). Either takes quick
/// endgames (PlayerOptions).
pub fn autoplayer(self: *Engine, args: []const u8, out: *Writer) Error!void {
    var params: Params = .init(args);
    const which = (try params.int(u2, 1, 2)) orelse return fail(out, "bad-autoplayer", "player");
    const name = params.it.next() orelse return fail(out, "bad-autoplayer", "name");
    if (name.len > AutoPlayer.max_name) return fail(out, "bad-autoplayer", "name");
    const mode = params.it.next() orelse return fail(out, "bad-autoplayer", "mode");
    var ap: AutoPlayer = .{};
    var quick: PlayerOptions = .{};
    if (std.mem.eql(u8, mode, "auto")) {
        ap.player = .{ .search = try autoSearcher(&params, &quick, out) orelse return };
    } else if (std.mem.eql(u8, mode, "gen")) {
        ap.player = try autoFilter(self, &params, &quick, out) orelse return;
    } else if (std.mem.eql(u8, mode, "ml")) {
        ap.player = try autoMl(&params, &quick, &ap, out) orelse return;
    } else return fail(out, "bad-autoplayer", mode);
    if (quick.values.none and (quick.values.leaves.len > 0 or quick.values.peg.len > 0))
        return fail(out, "bad-autoplayer", "noleave");
    ap.quick = quick.get();
    ap.values = quick.values;
    @memcpy(ap.name_buf[0..name.len], name);
    ap.name_len = name.len;
    self.autoplayers[which - 1] = ap;
}

/// A searching bot's options (game/elite.zig): `endgame`, `peg` and
/// `sim` 0 to go without that search (the best move by static equity
/// instead), `depth <n>` every sim that deep, `minplies <n>` sims before
/// the late game at least that deep (default 2), and the sim's
/// `candidates`, `stopcondition`, `cap`, `bestcap`, `cycle 0|1`,
/// `leaves 0|1`, `leafbag <n>`, `leafplies <n>` and `inferbudget <n>`
/// (a read first; default none), as `go sim` takes them; and quick
/// endgames (PlayerOptions) for a bot without the endgame. Null after
/// writing an error.
fn autoSearcher(params: *Params, quick: *PlayerOptions, out: *Writer) Error!?elite.Options {
    var o: elite.Options = .{};
    while (params.it.next()) |key| {
        if (try quick.parse(params, key)) |ok| {
            if (!ok) return failNull(elite.Options, out, "bad-autoplayer", key);
        } else if (std.mem.eql(u8, key, "endgame") or std.mem.eql(u8, key, "peg") or std.mem.eql(u8, key, "sim") or
            std.mem.eql(u8, key, "cycle") or std.mem.eql(u8, key, "leaves"))
        {
            const on = (try params.int(u1, 0, 1) orelse return failNull(elite.Options, out, "bad-autoplayer", key)) == 1;
            if (std.mem.eql(u8, key, "endgame")) o.searches.endgame = on;
            if (std.mem.eql(u8, key, "peg")) o.searches.peg = on;
            if (std.mem.eql(u8, key, "sim")) o.searches.sim = on;
            if (std.mem.eql(u8, key, "cycle")) o.cycle = on;
            if (std.mem.eql(u8, key, "leaves")) o.leaves = on;
        } else if (std.mem.eql(u8, key, "depth")) {
            o.searches.fixed_plies = try params.int(u32, 1, sim_mod.max_plies) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
        } else if (std.mem.eql(u8, key, "minplies")) {
            o.searches.min_plies = try params.int(u32, 1, sim_mod.max_plies) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
        } else if (std.mem.eql(u8, key, "candidates")) {
            o.candidates = try params.int(usize, 1, 1000) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
        } else if (std.mem.eql(u8, key, "stopcondition")) {
            const v = params.it.next() orelse return failNull(elite.Options, out, "bad-autoplayer", key);
            o.stop = stopCondition(v) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
        } else if (std.mem.eql(u8, key, "cap")) {
            o.cap = try params.int(u64, 1, std.math.maxInt(u64)) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
        } else if (std.mem.eql(u8, key, "bestcap")) {
            o.best_cap = try params.int(u64, 0, std.math.maxInt(u64)) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
        } else if (std.mem.eql(u8, key, "inferbudget")) {
            o.infer_budget = try params.int(u32, 0, 1_000_000) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
        } else if (std.mem.eql(u8, key, "leafbag")) {
            o.leaf_bag = try params.int(u32, 0, 100) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
        } else if (std.mem.eql(u8, key, "leafplies")) {
            o.leaf_depth = try params.int(u32, 0, endgame.max_variant) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
        } else if (try readOption(params, key, &o.read)) |ok| {
            if (!ok) return failNull(elite.Options, out, "bad-autoplayer", key);
        } else if (std.mem.eql(u8, key, "oracle")) {
            o.oracle = true;
        } else if (std.mem.eql(u8, key, "carry")) {
            o.carry_power = params.float(0, 100) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
        } else if (std.mem.eql(u8, key, "carrybag")) {
            o.carry_min_bag = try params.int(i32, 0, 1000) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
        } else return failNull(elite.Options, out, "bad-autoplayer", key);
    }
    return o;
}

/// HastyBot or a filtering bot, from `go gen`'s options, and its
/// quick endgames (PlayerOptions). Null after writing an error.
/// The ML bot's options (game/mlbot.zig): `model <name>` (default: the
/// option Model), `candidates <n>` (50) and `decided <x>` (0.97; 0:
/// off), and quick endgames (PlayerOptions). Its net is opened when a
/// run starts. Null after writing an error.
fn autoMl(params: *Params, quick: *PlayerOptions, ap: *AutoPlayer, out: *Writer) Error!?autoplay_mod.Player {
    var o: mlbot.Options = .{ .net = undefined };
    while (params.it.next()) |key| {
        if (try quick.parse(params, key)) |ok| {
            if (!ok) return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
        } else if (std.mem.eql(u8, key, "model")) {
            const name = params.it.next() orelse return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
            if (name.len > AutoPlayer.max_name) return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
            @memcpy(ap.model_buf[0..name.len], name);
            ap.model_len = name.len;
        } else if (std.mem.eql(u8, key, "candidates")) {
            o.candidates = try params.int(usize, 1, 1000) orelse return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
        } else if (std.mem.eql(u8, key, "decided")) {
            const x = params.float(0, 1) orelse return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
            o.decided = @floatCast(x);
        } else return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
    }
    return .{ .ml = o };
}

fn autoFilter(self: *Engine, params: *Params, quick: *PlayerOptions, out: *Writer) Error!?autoplay_mod.Player {
    var filt: filter_mod.Filter = .{};
    var random: ?autoplay_mod.Random = null;
    while (params.it.next()) |key| {
        if (try quick.parse(params, key)) |ok| {
            if (!ok) return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
        } else if (filterOption(params, key, &filt)) |ok| {
            if (!ok) return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
        } else if (std.mem.eql(u8, key, "commonwords")) {
            const lex_name = params.it.next() orelse return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
            const lex = self.store.lexicon(self.options.data_path, lex_name) catch |err| {
                try self.dataError(err, out);
                return null;
            };
            filt.common = lex.kwg;
        } else if (std.mem.eql(u8, key, "twos")) {
            filt.twos = (try params.int(u1, 0, 1) orelse return failNull(autoplay_mod.Player, out, "bad-autoplayer", key)) == 1;
        } else if (std.mem.eql(u8, key, "random")) {
            const temperature = params.float(0, 1e9) orelse return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
            const bag = try params.int(i32, 0, 1000) orelse return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
            random = .{ .temperature = temperature, .bag = bag };
        } else return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
    }
    if (random) |r| {
        if (filt.active()) return failNull(autoplay_mod.Player, out, "bad-autoplayer", "random");
        return .{ .random = r };
    }
    return if (filt.active()) .{ .filter = filt } else .static;
}

fn startAutoplay(self: *Engine, p: *const Position, games: u64, master: u64, pairs: bool, threads: u32, game_hash_mb: u64, openings: ?autoplay_mod.Openings, pegfit: ?pegfit_mod.Settings, out: *Writer) Error!void {
    const run = try self.gpa.create(AutoplayRun);
    run.* = .{
        .engine = self,
        .base = p.*,
        .names = undefined,
        .players = undefined,
        .games = games,
        .master = master,
        .pairs = pairs,
        .threads = threads,
        .openings = openings,
        .pegfit = pegfit,
    };
    var searching = false;
    for (0..2) |i| {
        run.names[i] = self.autoplayers[i].name(@intCast(i));
        var pl = self.autoplayers[i].player;
        switch (pl) {
            .static, .random => {},
            .filter => |*f| {
                f.game_lexicon = p.lexicon.kwg;
                f.anagrams = p.lexicon.kwg.alpha;
            },
            .search => |o| {
                searching = true;
                if (o.infer_budget > 0) run.log_reads = true;
                if (o.infer_budget > 0 and o.carry_power > 0) run.log_carry = true;
            },
            .ml => |*o| o.net = try valueNet(self, p, self.autoplayers[i].model(), out) orelse {
                self.gpa.destroy(run);
                return;
            },
        }
        run.players[i] = pl;
        run.quick[i] = self.autoplayers[i].quick;
        if (run.quick[i] != null) searching = true;
        run.values[i] = playerValues(self, p, &self.autoplayers[i].values) catch |err| {
            self.gpa.destroy(run);
            return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => |e| self.dataError(e, out),
            };
        };
    }
    if (searching) {
        // Each game's endgame table, a setting of the run.
        const win_table = self.store.winTable(self.options.data_path) catch |err| {
            self.gpa.destroy(run);
            return self.dataError(err, out);
        };
        try self.ensureZobrist(p.board.dim);
        run.search = .{ .io = self.io, .win_table = win_table, .zobrist = &self.zobrist.? };
        run.tt_bytes = game_hash_mb << 20;
    }
    self.startSearch(&run.bg, AutoplayRun.runBg);
}

/// `go turn <1|2> [seed <s>] [turn <n>]`: autoplayer 1's or 2's move
/// for the player to move, as its turn in the engine's autoplay plays
/// it (its quick endgames, its own equity values; a searching bot sees
/// only its own rack and the last move), for a game another program
/// referees. Its rolls and searches are seeded by `seed` and the turn
/// number `turn`. Writes `info turn eq <equity>`, the move's equity as
/// the bot valued it (the autoplay log's), then `bestmove <move>`,
/// before taking the next command.
pub fn goTurn(self: *Engine, p: *const Position, params: *Params, out: *Writer) Error!void {
    const which = (try params.int(u2, 1, 2)) orelse return fail(out, "bad-go", "player");
    var seed: u64 = 1;
    var turn: u32 = 0;
    var opp_since_bingo: u32 = 0;
    while (params.it.next()) |key| {
        if (std.mem.eql(u8, key, "seed")) {
            seed = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "turn")) {
            turn = try params.int(u32, 0, 10_000) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "oppbingo")) {
            opp_since_bingo = try params.int(u32, 0, 10_000) orelse return fail(out, "bad-go", key);
        } else return fail(out, "bad-go", key);
    }
    if (p.racks[0].num_tiles == 0) return fail(out, "bad-position", "no-rack");
    const ap = &self.autoplayers[which - 1];
    var player = ap.player;
    switch (player) {
        .filter => |*f| {
            f.game_lexicon = p.lexicon.kwg;
            f.anagrams = p.lexicon.kwg.alpha;
        },
        .ml => |*o| o.net = try valueNet(self, p, ap.model(), out) orelse return,
        else => {},
    }
    const values = playerValues(self, p, &ap.values) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => |e| self.dataError(e, out),
    };
    var runner: autoplay_mod.Runner = try .init(self.gpa, p, .{ player, player });
    defer runner.deinit();
    runner.quick[0] = ap.quick;
    runner.values[0] = values;
    if (player == .search or ap.quick != null) {
        const win_table = self.store.winTable(self.options.data_path) catch |err| return self.dataError(err, out);
        try self.ensureZobrist(p.board.dim);
        runner.setSearch(.{ .io = self.io, .win_table = win_table, .zobrist = &self.zobrist.? }, default_game_hash_mb << 20);
    }
    const game_seed = game_mod.deriveSeed(seed, turn);
    var g = game_mod.Game.fromPosition(p, game_seed) catch return fail(out, "bad-position", "tiles");
    // The opponent holds a full rack, its unknown tiles out of the bag,
    // as in the refereed game: with the bag empty, every unseen tile.
    if (p.full_racks) g.fillRack(1);
    g.turn = turn;
    if (!g.playing) return fail(out, "bad-position", "game-over");
    try self.provenance(p, out);
    runner.install(&g, 0);
    var prng: std.Random.DefaultPrng = .init(std.mem.readInt(u64, game_seed[0..8], .little));
    const c = runner.chooseMove(&g, 0, p.last_move, null, prng.random(), autoplay_mod.turnSeed(game_seed, turn), opp_since_bingo) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return fail(out, "turn-failed", @errorName(err)),
    };
    try out.print("info turn eq {d}\nbestmove ", .{c.equity});
    try c.move.formatOn(&p.board, p.dist, out);
    try out.writeAll("\n");
}

/// An autoplayer's own equity values (ValueFiles) for a run on `p`, or
/// null for the position's.
fn playerValues(self: *Engine, p: *const Position, files: *const ValueFiles) data.Error!?autoplay_mod.Values {
    if (!files.any()) return null;
    if (files.none) return .{ .leaves = null, .peg = &.{}, .rit = null };
    var v: autoplay_mod.Values = .{ .leaves = p.leaves, .peg = p.peg, .rit = p.rit };
    const data_path = self.options.data_path;
    if (files.leaves.get()) |f| {
        const l = try self.store.namedLeaves(data_path, p.lexiconName(), f);
        v.leaves = &l.klv;
        // A rack table holds one leave file's values.
        v.rit = null;
        if (p.word_map) |w| v.rit = try self.store.rackInfoTable(data_path, p.lexiconName(), p.lexicon, l, w, p.dist, self.options.rack_tables);
    }
    if (files.peg.get()) |f| v.peg = try self.store.namedPreEndgame(data_path, p.lexiconName(), f);
    return v;
}

/// `go auto`: the elite bot's turn. With seven tiles or fewer unseen,
/// the endgame; with eight, the pre-endgame; else a sim with inference
/// first (SIU.md). `movetime` caps the whole turn (default 180 s).
pub fn goAuto(self: *Engine, p: *const Position, params: *Params, out: *Writer) Error!void {
    const gpa = self.gpa;
    var turn_ms: u64 = default_auto_ms;
    var infer_budget: u32 = default_auto_infer_budget;
    var infer_ms: ?u64 = null;
    // Parameters handed on as given, and those the chosen mode alone
    // takes, by mode.
    var common: std.ArrayList(u8) = .empty;
    defer common.deinit(gpa);
    var sim_args: std.ArrayList(u8) = .empty;
    defer sim_args.deinit(gpa);
    var depth: ?u32 = null;
    var firstwin = false;
    while (params.it.next()) |key| {
        if (std.mem.eql(u8, key, "movetime")) {
            turn_ms = try params.int(u64, 1, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "inferbudget")) {
            infer_budget = try params.int(u32, 0, 1_000_000) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "infertime")) {
            infer_ms = try params.int(u64, 1, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "useinference")) {
            // Always, unless `inferbudget 0`.
        } else if (std.mem.eql(u8, key, "depth")) {
            depth = try params.int(u32, 1, endgame.max_variant) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "firstwin")) {
            firstwin = true;
        } else if (std.mem.eql(u8, key, "threads") or std.mem.eql(u8, key, "top")) {
            const v = params.it.next() orelse return fail(out, "bad-go", key);
            try common.print(gpa, " {s} {s}", .{ key, v });
        } else if (std.mem.eql(u8, key, "only") or std.mem.eql(u8, key, "also")) {
            try common.print(gpa, " {s}", .{key});
            while (params.it.peek()) |t| {
                if (!isMoveToken(t)) break;
                try common.print(gpa, " {s}", .{params.it.next().?});
            }
        } else if (std.mem.eql(u8, key, "seed") or std.mem.eql(u8, key, "candidates") or std.mem.eql(u8, key, "iterations") or
            std.mem.eql(u8, key, "stopcondition") or std.mem.eql(u8, key, "leaves") or std.mem.eql(u8, key, "cap") or
            std.mem.eql(u8, key, "bestcap") or std.mem.eql(u8, key, "summaries") or std.mem.eql(u8, key, "infertau") or
            std.mem.eql(u8, key, "infertaucap") or std.mem.eql(u8, key, "inferiterations") or std.mem.eql(u8, key, "inferplays") or
            std.mem.eql(u8, key, "inferplies") or std.mem.eql(u8, key, "inferrounds") or std.mem.eql(u8, key, "carry") or
            std.mem.eql(u8, key, "carrybag") or std.mem.eql(u8, key, "leafbag") or std.mem.eql(u8, key, "leafplies") or
            std.mem.eql(u8, key, "leafmargin") or std.mem.eql(u8, key, "leafnodes") or std.mem.eql(u8, key, "leafenum") or
            std.mem.eql(u8, key, "leafenumplies") or std.mem.eql(u8, key, "leafenumclose"))
        {
            const v = params.it.next() orelse return fail(out, "bad-go", key);
            try sim_args.print(gpa, " {s} {s}", .{ key, v });
        } else return fail(out, "bad-go", key);
    }
    if (p.racks[0].num_tiles == 0) return fail(out, "bad-position", "no-rack");
    var args: std.ArrayList(u8) = .empty;
    defer args.deinit(gpa);
    // The elite bot's choice of search (game/elite.zig), its sims five
    // plies deep before the late game.
    const pl = elite.plan(p, .{ .min_plies = default_auto_sim_plies });
    const search_endgame = pl.phase == .endgame;
    const search_peg = pl.phase == .peg;
    const mode: []const u8 = @tagName(pl.phase);
    if (search_endgame) {
        // A move that goes out and wins is played at once. Deepening, so
        // that a search the movetime stops plays the deepest depth it
        // finished: at `depth` alone, one stopped before it finishes has
        // no move, and its bestmove is a pass.
        const plies = depth orelse pl.plies;
        try args.print(gpa, "depth {d} winout id movetime {d}{s}{s}", .{ plies, turn_ms, if (firstwin) " firstwin" else "", common.items });
    } else if (search_peg) {
        // Deepening, so that a search the movetime stops plays the deepest
        // depth it finished; its endgames at the depth alone, which was
        // faster than deepening them (DECISIONS.md, Time limits).
        const plies: u32 = depth orelse pl.plies;
        try args.print(gpa, "depth {d} cutoff id movetime {d}{s}", .{ plies, turn_ms, common.items });
    } else {
        // The read gets at most a fifth of the turn.
        const plies = if (depth) |d| @min(d, sim_mod.max_plies) else pl.plies;
        try args.print(gpa, "candidates {d} depth {d} stopcondition 99 cap {d} bestcap {d} cycle 1 movetime {d}", .{
            default_auto_candidates, plies, elite_sim_cap, default_sim_best_cap, turn_ms,
        });
        if (infer_budget > 0) try args.print(gpa, " inferbudget {d} infertime {d}", .{ infer_budget, infer_ms orelse @min(default_auto_infer_ms, turn_ms / 5 + 1) });
        // The analyzer's endgame searches (gameanalysis/analyzer.go):
        // from 7 or fewer in the bag the rollouts search, 2 plies deep,
        // the endgames they reach, and get them right about 99 times in
        // 100 against 94 for a greedy playout alone, but a sim takes
        // about 17 times as long, so one with a movetime gets that many
        // times fewer rollouts.
        // For the bot (`go auto`, the Lambda's BestBot), uncomment:
        // try args.appendSlice(gpa, " leafbag 7");
        try args.print(gpa, "{s}{s}", .{ sim_args.items, common.items });
    }
    try out.print("info string mode {s}\n", .{mode});
    var sub: Params = .init(args.items);
    if (search_endgame) return goEndgame(self, p, &sub, out);
    if (search_peg) return goPeg(self, p, &sub, out);
    return goSim(self, p, &sub, out);
}

/// A bot for `autoplay ... log`.
pub const AutoPlayer = struct {
    name_buf: [max_name]u8 = undefined,
    name_len: usize = 0,
    player: autoplay_mod.Player = .static,
    quick: ?elite.QuickEndgame = null,
    values: ValueFiles = .{},
    /// The ML bot's net, if not the option Model.
    model_buf: [max_name]u8 = undefined,
    model_len: usize = 0,

    const max_name = 64;

    fn model(self: *const AutoPlayer) []const u8 {
        return self.model_buf[0..self.model_len];
    }

    /// Its name, or p1/p2 when none was given.
    fn name(self: *const AutoPlayer, i: u1) []const u8 {
        if (self.name_len > 0) return self.name_buf[0..self.name_len];
        return if (i == 0) "p1" else "p2";
    }
};

/// What either kind of autoplayer takes. Quick endgames
/// (elite.QuickEndgame): `quick <plies>` searches close endgames that
/// deep, `quickmargin <points>` those whose spread is at most that either
/// way (default 0, every one). Its own equity values (autoplay.Values): `leavefile <file>` and
/// `pegfile <file>` from the lexicon's strategy folders (Macondo's
/// leaveFile and pegFile), or `noleave`, no leave values or pre-endgame
/// table (Macondo's NO_LEAVE_BOT).
const PlayerOptions = struct {
    plies: u32 = 0,
    margin: u32 = 0,
    values: ValueFiles = .{},

    /// Whether `key` (its value next in `params`) is one of these: null if
    /// not, false if its value is bad.
    fn parse(q: *PlayerOptions, params: *Params, key: []const u8) Error!?bool {
        if (std.mem.eql(u8, key, "leavefile") or std.mem.eql(u8, key, "pegfile")) {
            const file = params.it.next() orelse return false;
            if (file.len > ValueFiles.max_name) return false;
            const f = if (key[0] == 'l') &q.values.leaves else &q.values.peg;
            @memcpy(f.buf[0..file.len], file);
            f.len = file.len;
        } else if (std.mem.eql(u8, key, "noleave")) {
            q.values.none = true;
        } else if (std.mem.eql(u8, key, "quick")) {
            q.plies = try params.int(u32, 1, endgame.max_variant) orelse return false;
        } else if (std.mem.eql(u8, key, "quickmargin")) {
            q.margin = try params.int(u32, 0, 100_000) orelse return false;
        } else return null;
        return true;
    }

    fn get(q: PlayerOptions) ?elite.QuickEndgame {
        if (q.plies == 0) return null;
        return .{ .plies = q.plies, .margin = q.margin };
    }
};

/// The files an autoplayer's equity values come from (PlayerOptions),
/// read when a run starts, against its position's lexicon.
const ValueFiles = struct {
    leaves: Name = .{},
    peg: Name = .{},
    /// No leave values or pre-endgame table.
    none: bool = false,

    const max_name = 64;
    const Name = struct {
        buf: [max_name]u8 = undefined,
        len: usize = 0,

        fn get(n: *const Name) ?[]const u8 {
            return if (n.len > 0) n.buf[0..n.len] else null;
        }
    };

    fn any(v: *const ValueFiles) bool {
        return v.none or v.leaves.len > 0 or v.peg.len > 0;
    }
};

/// `autoplay ... log` running in the background: workers take the next
/// game (or pair) until all are played or it is stopped, and write each
/// game's log lines at once.
const AutoplayRun = struct {
    bg: Background = .{ .destroy = destroyBg, .kind = .autoplay },
    engine: *Engine,
    base: Position,
    names: [2][]const u8,
    players: [2]autoplay_mod.Player,
    games: u64,
    master: u64,
    pairs: bool,
    threads: u32,
    /// For searching bots: what their searches read, and each game's
    /// endgame table size.
    search: ?elite.Shared = null,
    tt_bytes: u64 = 0,
    quick: [2]?elite.QuickEndgame = .{ null, null },
    values: [2]?autoplay_mod.Values = .{ null, null },
    openings: ?autoplay_mod.Openings = null,
    /// Fits a pre-endgame table (game/pegfit.zig): each game's positions'
    /// `pegfit` lines in place of its turns' rows.
    pegfit: ?pegfit_mod.Settings = null,
    /// A bot reads: each row has Macondo's read columns.
    log_reads: bool = false,
    /// A bot carries its reads: each row also has `carryBits`.
    log_carry: bool = false,
    /// The next game, or pair, to play.
    next: atomic64.Value(u64) = .init(0),
    played: atomic64.Value(u64) = .init(0),
    err: ?anyerror = null,
    err_mutex: std.Io.Mutex = .init,

    fn destroyBg(bg: *Background) void {
        const r: *AutoplayRun = @alignCast(@fieldParentPtr("bg", bg));
        r.engine.gpa.destroy(r);
    }

    fn runBg(bg: *Background) void {
        const r: *AutoplayRun = @alignCast(@fieldParentPtr("bg", bg));
        const io = r.engine.io;
        var group: std.Io.Group = .init;
        for (1..r.threads) |_| group.concurrent(io, worker, .{r}) catch break;
        worker(r);
        group.await(io) catch {};
        const e = r.engine;
        e.out_mutex.lockUncancelable(io);
        defer e.out_mutex.unlock(io);
        defer r.bg.done.store(true, .release);
        const out = e.out;
        defer out.flush() catch {};
        if (r.err) |err| out.print("info string error autoplay-failed {t}\n", .{err}) catch {};
        out.print("autoplayok games {d}\n", .{r.played.load(.monotonic)}) catch {};
    }

    fn fail(r: *AutoplayRun, err: anyerror) void {
        const io = r.engine.io;
        r.err_mutex.lockUncancelable(io);
        defer r.err_mutex.unlock(io);
        if (r.err == null) r.err = err;
        r.bg.stop.store(true, .monotonic);
    }

    fn worker(r: *AutoplayRun) void {
        r.work() catch |err| r.fail(err);
    }

    fn work(r: *AutoplayRun) !void {
        const gpa = r.engine.gpa;
        var runner: autoplay_mod.Runner = try .init(gpa, &r.base, r.players);
        defer runner.deinit();
        if (r.search) |sh| runner.setSearch(sh, r.tt_bytes);
        runner.quick = r.quick;
        runner.values = r.values;
        runner.openings = r.openings;
        // A fit's rollouts: bots of their own, set up as the games' are.
        var fit_runner: ?autoplay_mod.Runner = null;
        defer if (fit_runner) |*fr| fr.deinit();
        var fitter: ?pegfit_mod.Fitter = null;
        if (r.pegfit) |settings| {
            fit_runner = try .init(gpa, &r.base, r.players);
            if (r.search) |sh| fit_runner.?.setSearch(sh, r.tt_bytes);
            fit_runner.?.quick = r.quick;
            fit_runner.?.values = r.values;
            fitter = .init(gpa, &fit_runner.?, settings, r.master);
        }
        var buf: std.Io.Writer.Allocating = .init(gpa);
        defer buf.deinit();
        var moves: [2]std.ArrayList(Move) = .{ .empty, .empty };
        defer for (&moves) |*m| m.deinit(gpa);
        const units = if (r.pairs) r.games / 2 else r.games;
        while (!r.bg.stop.load(.monotonic)) {
            const u = r.next.fetchAdd(1, .monotonic);
            if (u >= units) break;
            const seed = game_mod.deriveSeed(r.master, u);
            buf.clearRetainingCapacity();
            var log: TurnLog = .{ .run = r, .seed = &seed, .out = &buf.writer };
            if (r.pairs) {
                var ends: [2]autoplay_mod.End = undefined;
                for (0..2) |half| {
                    moves[half].clearRetainingCapacity();
                    ends[half] = try runner.play(2 * u + half, seed, true, &log, &moves[half]);
                    if (log.err) |err| return err;
                }
                const divergent = autoplay_mod.diverge(moves[0].items, moves[1].items);
                for (ends) |end| {
                    try r.writeGame(&buf.writer, &seed, end);
                    try buf.writer.print(",{d},{}\n", .{ u, divergent });
                }
            } else if (fitter) |*f| {
                var fit_log: FitLog = .{ .fitter = f, .out = &buf.writer };
                const end = try runner.play(u, seed, false, &fit_log, null);
                try r.writeGame(&buf.writer, &seed, end);
                try buf.writer.writeAll("\n");
            } else {
                const end = try runner.play(u, seed, false, &log, null);
                if (log.err) |err| return err;
                try r.writeGame(&buf.writer, &seed, end);
                try buf.writer.writeAll("\n");
            }
            const e = r.engine;
            e.out_mutex.lockUncancelable(e.io);
            defer e.out_mutex.unlock(e.io);
            try e.out.writeAll(buf.written());
            try e.out.flush();
            _ = r.played.fetchAdd(if (r.pairs) 2 else 1, .monotonic);
        }
    }

    /// `loggame <id>,<score>,<score>,<bingos>,<bingos>,<turns>,<turns>,<first>`,
    /// by bot (Macondo's gameSummary), without the line's end.
    fn writeGame(r: *const AutoplayRun, w: *Writer, seed: *const [32]u8, end: autoplay_mod.End) Writer.Error!void {
        try w.writeAll("loggame ");
        try writeGameId(w, seed);
        try w.print(",{d},{d},{d},{d},{d},{d},{s}", .{
            end.scores[0], end.scores[1], end.bingos[0], end.bingos[1], end.turns[0], end.turns[1], r.names[end.first],
        });
    }

    /// A fit's game: each position's `pegfit` line (Fitter.position), no
    /// turn rows.
    const FitLog = struct {
        fitter: *pegfit_mod.Fitter,
        out: *Writer,

        pub fn before(self: *FitLog, g: *const game_mod.Game, gidx: u64) !void {
            try self.fitter.position(g, gidx, self.out);
        }

        pub fn turn(_: *FitLog, _: autoplay_mod.Turn) void {}
    };

    /// Writes each turn's `logturn` row: Macondo's
    /// `playerID,gameID,turn,rack,play,score,totalscore,tilesplayed,leave,equity,tilesremaining,oppscore`.
    const TurnLog = struct {
        run: *const AutoplayRun,
        seed: *const [32]u8,
        out: *Writer,
        err: ?Writer.Error = null,

        pub fn turn(self: *TurnLog, t: autoplay_mod.Turn) void {
            self.write(t) catch |err| {
                self.err = err;
            };
        }

        fn write(self: *TurnLog, t: autoplay_mod.Turn) Writer.Error!void {
            const ld = self.run.base.dist;
            const w = self.out;
            try w.print("logturn p{d},", .{@as(u32, t.bot) + 1});
            try writeGameId(w, self.seed);
            try w.print(",{d},", .{t.turn});
            try writeRackLetters(t.rack, ld, w);
            try w.writeByte(',');
            try writeShortMove(&t.move, ld, w);
            const tiles_played: u32 = switch (t.move.kind) {
                .play => t.move.tiles_played,
                .exchange => t.move.len,
                .pass => 0,
            };
            try w.print(",{d},{d},{d},", .{ t.move.score, t.score, tiles_played });
            try writeRackLetters(t.move.leave(&t.rack, ld), ld, w);
            try w.print(",{d:.3},{d},{d}", .{ t.equity, t.bag, t.opp_score });
            if (self.run.log_reads) try writeReadColumns(t, ld, w);
            if (self.run.log_carry) {
                try w.writeByte(',');
                if (t.read) |r| if (r.carry_bits) |b| try w.print("{d:.4}", .{b});
            }
            if (t.opening_plies) |k| try w.print(",{d}", .{k});
            try w.writeByte('\n');
        }
    };
};

/// Macondo's read columns (automatic.InferenceLogColumns): `inferCount,
/// trueLeave,truePost,truePrior,liftBits,trueRank,inferLeaves,trueMeasured`,
/// the read's leaves and its grade on the leave the opponent kept; empty
/// for a turn without a read, all but the count for one without a grade.
fn writeReadColumns(t: autoplay_mod.Turn, ld: *const tiles.LetterDistribution, w: *Writer) Writer.Error!void {
    const r = t.read orelse return w.writeAll(",,,,,,,,");
    try w.print(",{d}", .{r.leaves});
    const g = r.grade orelse return w.writeAll(",,,,,,,");
    try w.writeByte(',');
    for (r.truthSlice()) |ml| try w.writeAll(ld.letter(ml, false));
    try w.print(",{d},{d},", .{ g.posterior, g.prior });
    if (std.math.isNan(g.lift_bits)) try w.writeAll("NaN") else try w.print("{d:.4}", .{g.lift_bits});
    try w.print(",{d},{d},{s}", .{ g.rank, r.leaves, if (g.measured) "true" else "false" });
}

/// A seeded game's ID, as Macondo's SetUidFromSeed: `seed:` and the seed
/// in unpadded URL-safe base64.
fn writeGameId(w: *Writer, seed: *const [32]u8) Writer.Error!void {
    var b64: [std.base64.url_safe_no_pad.Encoder.calcSize(32)]u8 = undefined;
    try w.writeAll("seed:");
    try w.writeAll(std.base64.url_safe_no_pad.Encoder.encode(&b64, seed));
}

/// A rack's letters, blanks first, nothing for none (word-golib's Rack
/// String).
fn writeRackLetters(r: tiles.Rack, ld: *const tiles.LetterDistribution, w: *Writer) Writer.Error!void {
    var buf: [tiles.max_alphabet_size * 8]tiles.MachineLetter = undefined;
    const n = r.tiles(&buf);
    for (buf[0..n]) |ml| try w.writeAll(ld.letter(ml, false));
}

/// Macondo's Move.ShortDescription: ` 8D FARLE` (the coordinates padded
/// to three), `(exch ABC)`, `(Pass)`.
fn writeShortMove(m: *const Move, ld: *const tiles.LetterDistribution, w: *Writer) Writer.Error!void {
    switch (m.kind) {
        .pass => try w.writeAll("(Pass)"),
        .exchange => {
            try w.writeAll("(exch ");
            for (m.tileSlice()) |ml| try w.writeAll(ld.letter(ml, false));
            try w.writeByte(')');
        },
        .play => {
            var cb: [8]u8 = undefined;
            const col_letter: u8 = 'A' + m.col;
            const coords = if (m.vertical)
                std.fmt.bufPrint(&cb, "{c}{d}", .{ col_letter, @as(u32, m.row) + 1 }) catch unreachable
            else
                std.fmt.bufPrint(&cb, "{d}{c}", .{ @as(u32, m.row) + 1, col_letter }) catch unreachable;
            for (coords.len..3) |_| try w.writeByte(' ');
            try w.writeAll(coords);
            try w.writeByte(' ');
            for (m.tileSlice()) |ml| try w.writeAll(ld.letter(ml, true));
        },
    }
}

/// Each autoplay game's endgame table, in MB (`autoplay ... gamehash`).
const default_game_hash_mb = 256;

/// `go auto`'s turn limit in ms (the bot Lambda's), its sims' candidates
/// and depth before the late game, and its reads' budget and time limit.
pub const default_auto_ms = 180_000;
const default_auto_candidates = 100;
const default_auto_sim_plies = 5;
const default_auto_infer_budget = 1000;
const default_auto_infer_ms = 20_000;

// Tests ----------------------------------------------------------------------

const testing = std.testing;

test "autoplay log: bots set with autoplayer, games and pairs, Macondo's rows" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("setoption name Threads value 2");
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL23;");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("autoplayer 3 X gen");
    try t.send("autoplayer 1 HastyBot sim");
    try t.send("autoplayer 1 HastyBot gen softmax 0");
    try t.send("autoplay games 3 pairs log");
    try t.send("autoplayer 1 HastyBot gen");
    try t.send("autoplayer 2 Level1Probabilistic gen softmax 4.9159 wordcost 9.326052133700504 longcost 46.170007928467186 findslope 17.36197562");
    try t.send("autoplay games 4 seed 7 pairs log");
    try testing.expect(t.engine.search != null);
    t.engine.waitSearch();
    var lines = t.lines();
    try testing.expectEqualStrings("info string error bad-autoplayer player", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplayer sim", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplayer softmax", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplay odd-pairs", TestEngine.nextLine(&lines));
    var turns: usize = 0;
    var games: usize = 0;
    var first_names: [2]usize = .{ 0, 0 };
    var last: []const u8 = "";
    while (lines.next()) |l| {
        if (l.len == 0) continue;
        last = l;
        if (std.mem.startsWith(u8, l, "logturn ")) {
            // p1 or p2, the game, the turn, the rack, the move, and seven
            // more columns.
            try testing.expect(std.mem.startsWith(u8, l, "logturn p1,seed:") or std.mem.startsWith(u8, l, "logturn p2,seed:"));
            try testing.expectEqual(@as(usize, 11), std.mem.count(u8, l, ","));
            turns += 1;
        } else if (std.mem.startsWith(u8, l, "loggame seed:")) {
            // Scores, bingos and turns by bot, who went first, the pair,
            // and whether its games diverged.
            try testing.expectEqual(@as(usize, 9), std.mem.count(u8, l, ","));
            if (std.mem.indexOf(u8, l, ",HastyBot,") != null) first_names[0] += 1;
            if (std.mem.indexOf(u8, l, ",Level1Probabilistic,") != null) first_names[1] += 1;
            games += 1;
        }
    }
    try testing.expectEqual(@as(usize, 4), games);
    // Each bot goes first in one game of each pair.
    try testing.expectEqual([2]usize{ 2, 2 }, first_names);
    try testing.expect(turns > 4 * 10);
    try testing.expectEqualStrings("autoplayok games 4", last);
}

test "autoplay log: a searching bot's games are the same on any number of workers" {
    // A one-ply sim bot against HastyBot, a pair, on one worker and then on
    // two (the endgame's turns are game/elite.zig's tests): each game's searches are its own and seeded
    // by the game and the turn, so the rows are the same, in any order.
    var rows: [2]std.ArrayList([]const u8) = .{ .empty, .empty };
    defer for (&rows) |*r| {
        for (r.items) |l| testing.allocator.free(l);
        r.deinit(testing.allocator);
    };
    for ([_][]const u8{ "1", "2" }, &rows) |threads, *out| {
        var t: TestEngine = undefined;
        try t.init();
        defer t.deinit();
        try t.send("setoption name EndgameHash value 16");
        try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL23;");
        if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
        try t.send("autoplayer 1 HastyBot gen");
        try t.send("autoplayer 2 SimBot auto depth 1 candidates 3 cap 8 bestcap 16 endgame 0 peg 0 leaves 0 bogus");
        try t.send("autoplayer 2 SimBot auto depth 1 leafbag 101");
        try t.send("autoplayer 2 SimBot auto depth 1 leafbag 7 leafplies 1");
        try t.send("autoplayer 2 SimBot auto depth 1 candidates 3 cap 8 bestcap 16 endgame 0 peg 0 leaves 0");
        var buf: [64]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&buf, "autoplay games 2 seed 3 pairs log threads {s}", .{threads}));
        t.engine.waitSearch();
        var lines = t.lines();
        try testing.expectEqualStrings("info string error bad-autoplayer bogus", TestEngine.nextLine(&lines));
        try testing.expectEqualStrings("info string error bad-autoplayer leafbag", TestEngine.nextLine(&lines));
        var games: usize = 0;
        while (lines.next()) |l| {
            if (std.mem.startsWith(u8, l, "loggame ")) games += 1;
            if (std.mem.startsWith(u8, l, "logturn ") or std.mem.startsWith(u8, l, "loggame ")) try out.append(testing.allocator, try testing.allocator.dupe(u8, l));
            if (std.mem.startsWith(u8, l, "autoplayok")) try testing.expectEqualStrings("autoplayok games 2", l);
        }
        try testing.expectEqual(@as(usize, 2), games);
        std.mem.sort([]const u8, out.items, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);
    }
    try testing.expectEqual(rows[0].items.len, rows[1].items.len);
    for (rows[0].items, rows[1].items) |a, b| try testing.expectEqualStrings(a, b);
}

/// The sorted rows of `autoplay games <games> seed 5 log threads <threads>`
/// between the autoplayers `players` set, and its games' count.
fn autoplayRows(players: []const []const u8, games: u32, threads: u32, rows: *std.ArrayList([]const u8)) !usize {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL23;");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    for (players) |p| try t.send(p);
    var buf: [80]u8 = undefined;
    try t.send(try std.fmt.bufPrint(&buf, "autoplay games {d} seed 5 log threads {d}", .{ games, threads }));
    t.engine.waitSearch();
    var lines = t.lines();
    var n: usize = 0;
    while (lines.next()) |l| {
        if (std.mem.startsWith(u8, l, "info string error")) return error.TestUnexpectedResult;
        if (std.mem.startsWith(u8, l, "loggame ")) n += 1;
        if (std.mem.startsWith(u8, l, "logturn ") or std.mem.startsWith(u8, l, "loggame ")) try rows.append(testing.allocator, try testing.allocator.dupe(u8, l));
    }
    std.mem.sort([]const u8, rows.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);
    return n;
}

test "autoplay log: quick endgames, the same on any number of workers" {
    var rows: [3]std.ArrayList([]const u8) = .{ .empty, .empty, .empty };
    defer for (&rows) |*r| {
        for (r.items) |l| testing.allocator.free(l);
        r.deinit(testing.allocator);
    };
    const quick = [_][]const u8{ "autoplayer 1 A gen quick 2", "autoplayer 2 B gen quick 2 quickmargin 500" };
    try testing.expectEqual(@as(usize, 12), try autoplayRows(&quick, 12, 1, &rows[0]));
    try testing.expectEqual(@as(usize, 12), try autoplayRows(&quick, 12, 3, &rows[1]));
    try testing.expectEqual(rows[0].items.len, rows[1].items.len);
    for (rows[0].items, rows[1].items) |a, b| try testing.expectEqualStrings(a, b);
    // HastyBot's own endgames differ.
    const hasty = [_][]const u8{ "autoplayer 1 A gen", "autoplayer 2 B gen" };
    _ = try autoplayRows(&hasty, 12, 1, &rows[2]);
    var same = rows[0].items.len == rows[2].items.len;
    if (same) for (rows[0].items, rows[2].items) |a, b| {
        if (!std.mem.eql(u8, a, b)) same = false;
    };
    try testing.expect(!same);

    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("autoplayer 1 A gen quick 0");
    try t.send("autoplayer 1 A auto quickprune 2");
    var lines = t.lines();
    try testing.expectEqualStrings("info string error bad-autoplayer quick", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplayer quickprune", TestEngine.nextLine(&lines));
}

/// The `pegfit` lines of an `autoplay ... pegfit` run, sorted.
fn pegfitRows(games: u32, threads: u32, rows: *std.ArrayList([]const u8)) !void {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL23;");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("autoplayer 1 A gen quick 2 quickmargin 60 pegfile quackle_preendgame.json");
    try t.send("autoplayer 2 B gen quick 2 quickmargin 60 pegfile quackle_preendgame.json");
    var buf: [96]u8 = undefined;
    try t.send(try std.fmt.bufPrint(&buf, "autoplay games {d} seed 5 log threads {d} pegfit 3 13", .{ games, threads }));
    t.engine.waitSearch();
    var lines = t.lines();
    while (lines.next()) |l| {
        if (std.mem.startsWith(u8, l, "info string error")) return error.TestUnexpectedResult;
        if (std.mem.startsWith(u8, l, "pegfit ")) try rows.append(testing.allocator, try testing.allocator.dupe(u8, l));
    }
    std.mem.sort([]const u8, rows.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);
}

test "autoplay pegfit: each position's classes rolled out, the same on any number of workers" {
    var rows: [2]std.ArrayList([]const u8) = .{ .empty, .empty };
    defer for (&rows) |*r| {
        for (r.items) |l| testing.allocator.free(l);
        r.deinit(testing.allocator);
    };
    try pegfitRows(6, 1, &rows[0]);
    try pegfitRows(6, 3, &rows[1]);
    try testing.expect(rows[0].items.len > 0);
    try testing.expectEqual(rows[0].items.len, rows[1].items.len);
    for (rows[0].items, rows[1].items) |a, b| try testing.expectEqualStrings(a, b);
    // `pegfit <game> <turn> <bag> <spread> <rollouts>`, then two classes or
    // more, in order, each one a placement's index from the bag (the bag
    // less 7 to 1 tiles, plus 7) or the base class, 13.
    for (rows[0].items) |l| {
        var f = std.mem.tokenizeScalar(u8, l, ' ');
        _ = f.next();
        _ = f.next();
        _ = f.next();
        const bag = try std.fmt.parseInt(i32, f.next().?, 10);
        _ = f.next();
        try testing.expectEqualStrings("3", f.next().?);
        try testing.expect(bag >= 1 and bag <= 12);
        var classes: usize = 0;
        var last: i32 = -1;
        while (f.next()) |c| {
            var parts = std.mem.splitScalar(u8, c, ':');
            const k = try std.fmt.parseInt(i32, parts.next().?, 10);
            try testing.expect(k > last);
            try testing.expect(k == 13 or (k >= bag and k <= bag + 6));
            _ = try std.fmt.parseFloat(f64, parts.next().?);
            _ = try std.fmt.parseInt(i32, parts.next().?, 10);
            const wins = try std.fmt.parseFloat(f64, parts.next().?);
            try testing.expect(wins >= 0 and wins <= 3);
            last = k;
            classes += 1;
        }
        try testing.expect(classes >= 2);
    }
    // Not for pairs, nor sampled openings, nor without a log.
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL23;");
    for ([_][]const u8{
        "autoplay games 2 seed 1 log pairs pegfit 3 13",
        "autoplay games 2 seed 1 pegfit 3 13",
        "autoplay games 2 seed 1 log pegfit 0 13",
        "autoplay games 2 seed 1 log pegfit 3 7",
    }) |cmd| {
        try t.clear();
        try t.send(cmd);
        try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error bad-autoplay") != null);
    }
}

test "autoplay log: a player's own leave values and pre-endgame table" {
    var rows: [4]std.ArrayList([]const u8) = .{ .empty, .empty, .empty, .empty };
    defer for (&rows) |*r| {
        for (r.items) |l| testing.allocator.free(l);
        r.deinit(testing.allocator);
    };
    const runs = [_][2][]const u8{
        .{ "autoplayer 1 A gen", "autoplayer 2 B gen" },
        // The lexicon's own leaves, by their legacy name: the same games.
        .{ "autoplayer 1 A gen leavefile leaves.klv2", "autoplayer 2 B gen" },
        .{ "autoplayer 1 A gen pegfile quackle_preendgame.json", "autoplayer 2 B gen" },
        .{ "autoplayer 1 A gen noleave", "autoplayer 2 B gen" },
    };
    for (runs, &rows) |players, *r| try testing.expectEqual(@as(usize, 16), try autoplayRows(&players, 16, 2, r));
    const same = struct {
        fn f(a: []const []const u8, b: []const []const u8) bool {
            if (a.len != b.len) return false;
            for (a, b) |x, y| if (!std.mem.eql(u8, x, y)) return false;
            return true;
        }
    }.f;
    try testing.expect(same(rows[0].items, rows[1].items));
    try testing.expect(!same(rows[0].items, rows[2].items));
    try testing.expect(!same(rows[0].items, rows[3].items));

    // Refused: no file named, a name that leaves its folder, a file that
    // isn't there, and no leaves with a leave file.
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL23;");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.clear();
    try t.send("autoplayer 1 A gen pegfile");
    try t.send("autoplayer 1 A gen noleave pegfile quackle_preendgame.json");
    try t.send("autoplayer 1 A gen pegfile ../default/preendgame.json");
    try t.send("autoplay games 2 seed 1 log");
    try t.send("autoplayer 1 A auto sim 0 leavefile nosuch.klv2");
    try t.send("autoplay games 2 seed 1 log");
    var lines = t.lines();
    try testing.expectEqualStrings("info string error bad-autoplayer pegfile", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplayer noleave", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-name", TestEngine.nextLine(&lines));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info string error data-not-found "));
}

test "autoplay log: the random bot, seeded, its softmax while the bag is full" {
    var rows: [4]std.ArrayList([]const u8) = .{ .empty, .empty, .empty, .empty };
    defer for (&rows) |*r| {
        for (r.items) |l| testing.allocator.free(l);
        r.deinit(testing.allocator);
    };
    const random = [_][]const u8{ "autoplayer 1 A gen random 1 60", "autoplayer 2 B gen" };
    try testing.expectEqual(@as(usize, 12), try autoplayRows(&random, 12, 1, &rows[0]));
    try testing.expectEqual(@as(usize, 12), try autoplayRows(&random, 12, 3, &rows[1]));
    // Temperature 0 is HastyBot.
    const cold = [_][]const u8{ "autoplayer 1 A gen random 0 60", "autoplayer 2 B gen" };
    const hasty = [_][]const u8{ "autoplayer 1 A gen", "autoplayer 2 B gen" };
    _ = try autoplayRows(&cold, 12, 1, &rows[2]);
    _ = try autoplayRows(&hasty, 12, 1, &rows[3]);
    const same = struct {
        fn f(a: []const []const u8, b: []const []const u8) bool {
            if (a.len != b.len) return false;
            for (a, b) |x, y| if (!std.mem.eql(u8, x, y)) return false;
            return true;
        }
    }.f;
    try testing.expect(same(rows[0].items, rows[1].items));
    try testing.expect(same(rows[2].items, rows[3].items));
    try testing.expect(!same(rows[0].items, rows[3].items));

    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("autoplayer 1 A gen random 1");
    try t.send("autoplayer 1 A gen random 1 60 softmax 5");
    var lines = t.lines();
    try testing.expectEqualStrings("info string error bad-autoplayer random", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplayer random", TestEngine.nextLine(&lines));
}

test "autoplay log: a bot's reads graded on the leave kept, and an oracle" {
    var rows: [2]std.ArrayList([]const u8) = .{ .empty, .empty };
    defer for (&rows) |*r| {
        for (r.items) |l| testing.allocator.free(l);
        r.deinit(testing.allocator);
    };
    const reader = "autoplayer 1 A auto sim 1 endgame 0 peg 0 depth 1 candidates 3 cap 8 bestcap 16 leaves 0 inferbudget 8 inferiterations 20";
    const reads = [_][]const u8{ reader, "autoplayer 2 B gen" };
    try testing.expectEqual(@as(usize, 2), try autoplayRows(&reads, 2, 1, &rows[0]));
    var graded: usize = 0;
    for (rows[0].items) |l| {
        if (!std.mem.startsWith(u8, l, "logturn ")) continue;
        var fields: [32][]const u8 = undefined;
        var n: usize = 0;
        var it = std.mem.splitScalar(u8, l["logturn ".len..], ',');
        while (it.next()) |f| : (n += 1) fields[n] = f;
        // Macondo's 12 columns and the 8 read columns, on every row.
        try testing.expectEqual(@as(usize, 20), n);
        if (std.mem.eql(u8, fields[0], "p2")) {
            for (fields[12..20]) |f| try testing.expectEqualStrings("", f);
        } else if (fields[13].len > 0) {
            // The leave kept, its share of the read, its prior, the rank,
            // the read's leaves.
            graded += 1;
            const count = try std.fmt.parseInt(usize, fields[12], 10);
            try testing.expect(count > 0);
            try testing.expectEqualStrings(fields[12], fields[18]);
            const post = try std.fmt.parseFloat(f64, fields[14]);
            const prior = try std.fmt.parseFloat(f64, fields[15]);
            try testing.expect(post >= 0 and post <= 1 and prior > 0 and prior <= 1);
            const rank = try std.fmt.parseInt(usize, fields[17], 10);
            try testing.expect((post > 0) == (rank > 0));
            try testing.expect(std.mem.eql(u8, fields[19], "true") or std.mem.eql(u8, fields[19], "false"));
        }
    }
    try testing.expect(graded > 0);

    // The oracle deals what the opponent kept: other games.
    const oracle = [_][]const u8{ reader ++ " oracle", "autoplayer 2 B gen" };
    _ = try autoplayRows(&oracle, 2, 1, &rows[1]);
    var same = rows[0].items.len == rows[1].items.len;
    if (same) for (rows[0].items, rows[1].items) |a, b| {
        if (!std.mem.eql(u8, a, b)) same = false;
    };
    try testing.expect(!same);

    // Carrying: a 21st column, how far the carry moved the leave kept,
    // on a carried turn of the reader's; empty on the other's rows.
    var carried: std.ArrayList([]const u8) = .empty;
    defer {
        for (carried.items) |l| testing.allocator.free(l);
        carried.deinit(testing.allocator);
    }
    const carrying = [_][]const u8{ reader ++ " carry 1", "autoplayer 2 B gen" };
    _ = try autoplayRows(&carrying, 2, 1, &carried);
    var moved: usize = 0;
    for (carried.items) |l| {
        if (!std.mem.startsWith(u8, l, "logturn ")) continue;
        var fields: [32][]const u8 = undefined;
        var n: usize = 0;
        var it = std.mem.splitScalar(u8, l["logturn ".len..], ',');
        while (it.next()) |f| : (n += 1) fields[n] = f;
        try testing.expectEqual(@as(usize, 21), n);
        if (fields[20].len == 0) continue;
        try testing.expectEqualStrings("p1", fields[0]);
        _ = try std.fmt.parseFloat(f64, fields[20]);
        moved += 1;
    }
    try testing.expect(moved > 0);
}

test "autoplay: each game's endgame table, a setting of the run" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL23;");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.clear();
    try t.send("autoplay games 2 seed 1 log gamehash 0");
    try t.send("autoplay games 2 seed 1 log gamehash many");
    var lines = t.lines();
    try testing.expectEqualStrings("info string error bad-autoplay gamehash", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplay gamehash", TestEngine.nextLine(&lines));
    // A searching bot's games with a table of its own size.
    try t.clear();
    try t.send("autoplayer 1 A auto sim 0");
    try t.send("autoplay games 2 seed 1 log gamehash 512");
    t.engine.waitSearch();
    try testing.expect(std.mem.endsWith(u8, t.out.written(), "autoplayok games 2\n"));
}

test "go turn: an autoplayer's move in a game another program referees" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/4AGHA7/15/15/15/15/15/15/15 ADEEISV/ABELOWX 0/16 0 lex NWL23; lm 8E.AGHA 16;");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.clear();
    // HastyBot: the best move by static equity, ties to the lower row.
    try t.send("autoplayer 1 H gen");
    try t.send("go turn 1 seed 5 turn 1");
    // A filtering bot and the random bot roll from the seed and the turn:
    // the same move twice.
    try t.send("autoplayer 2 R gen random 30 0");
    try t.send("go turn 2 seed 5 turn 1");
    try t.send("go turn 2 seed 5 turn 1");
    try t.send("go turn 3");
    try t.send("go turn 1 seed x");
    var lines = t.lines();
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info turn eq "));
    try testing.expectEqualStrings("bestmove 7G.ADVISEE", TestEngine.nextLine(&lines));
    const eq = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, eq, "info turn eq "));
    const a = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, a, "bestmove "));
    try testing.expectEqualStrings(eq, TestEngine.nextLine(&lines));
    try testing.expectEqualStrings(a, TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-go player", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-go seed", TestEngine.nextLine(&lines));
}

test "go turn: the opponent's hidden tiles are on their rack, not in the bag" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // Seven unseen tiles and the opponent's rack hidden: the bag is empty,
    // so HastyBot values moves by score alone (no leaves).
    const pos = "position cgp 15/15/9SUDD2/11RE2/8VOGUE2/9HOBS2/11B3/6WAP1AIVER/5FOLAcIN2U/1JUNTA5G2N/4ARREAR2M1D/CLOT3Y2WHEEL/I1FIXATIOn2Z1E/NA3YEN4E1T/QI1ICE1G1DAKS1S EEILORT/ 248/474 0 lex NWL23;";
    try t.send("setoption name FullRacks value true");
    try t.send(pos);
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.clear();
    try t.send("autoplayer 1 H gen");
    try t.send("go turn 1");
    // Without full racks the hidden tiles count as the bag's (as Macondo
    // reads a CGP), and the leaves count (and a pre-endgame table would:
    // none here, whatever the default's values).
    try t.send("setoption name FullRacks value false");
    try t.send("setoption name PreEndgameTable value none");
    try t.send(pos);
    try t.send("go turn 1");
    var lines = t.lines();
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info turn eq "));
    try testing.expectEqualStrings("bestmove 2E.ETOILE", TestEngine.nextLine(&lines));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info turn eq "));
    try testing.expectEqualStrings("bestmove 12G.O(Y)", TestEngine.nextLine(&lines));
}

test "go auto: the elite bot's search for the position" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // Early in the game: a read of the opponent's leave, then a sim.
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 -lex NWL20 moves 8H.ZA rack.AEINRST");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("go auto candidates 3 cap 20 bestcap 40 inferbudget 5 seed 3");
    t.engine.waitSearch();
    var lines = t.lines();
    try testing.expectEqualStrings("info string mode sim", TestEngine.nextLine(&lines));
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "\ninfo infer leaves ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "\nbestmove ") != null);

    // The bag empty, a play that goes out and wins: played at once.
    try t.clear();
    try t.send("position cgp 6QAT6/7RECANteR/2P11E/2FA2HOLING2C/2UN6AI1PO/2IT4DEBT1OM/3I2ADOS3OM/3R1FLAX2NIDI/3EWE1HYENA2T/1E1DAW3SOYUZ1/1E2G8O1/1JIVER5SNUB/1I3E6UKE/1T3E7S1/5L9 AIL/ 391/381 0 -lex NWL20");
    try t.send("go auto");
    t.engine.waitSearch();
    lines = t.lines();
    try testing.expectEqualStrings("info string mode endgame", TestEngine.nextLine(&lines));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info endgame depth 1 move A13.AIL spread 33 exact 0 nodes 0 "));
    try testing.expectEqualStrings("bestmove A13.AIL", TestEngine.nextLine(&lines));

    // An endgame too deep for its movetime (a BestBot turn on Woogles,
    // 7.7 s on 4 threads at 13 plies): it plays the deepest depth it
    // finished. Searched at its depth alone, it had no move, and passed.
    try t.clear();
    try t.send("position cgp 7O1KI3B/7D1IN3L/6MA1NO2YA/2ZEE1IS2S2AH/4FAG3I2C1/5R3UT2H1/5R3NE2T1/3QuANGOS2MEW/3I1NU2E2AD1/5T3EL1E2/5L4O1N2/3POYOU2P1A2/2GI4BREAD2/3C1X2I1D1E2/1URALITES3s2 EEIJOOT/ 546/199 0 lex NWL23;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") == null) {
        try t.send("go auto threads 1 movetime 1000");
        t.engine.waitSearch();
        try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error") == null);
        try testing.expect(std.mem.indexOf(u8, t.out.written(), "\ninfo endgame depth ") != null);
        try testing.expect(std.mem.indexOf(u8, t.out.written(), "\nbestmove pass") == null);
        try testing.expect(std.mem.indexOf(u8, t.out.written(), "\nbestmove ") != null);
    }

    // The sim's endgame searches, from a bag of 7: taken on.
    try t.clear();
    try t.send("position cgp UP2PERTAINS3/SOuTANE2FEWER1/3O7O3/3EH6T3/4O10/4OW9/4KA1QI5J/3VERBING3FE/3AD8AT/3L9R1/3V9C1/3E9I1/2ADDAX4CUE1/5HUE1ZOONs1/SIGLOI1MEANY3 EGILNRY/ 422/464 0 lex NWL23;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") == null) {
        try t.send("go auto candidates 3 cap 20 bestcap 40 inferbudget 0 seed 3 leafbag 7 leafplies 1");
        t.engine.waitSearch();
        try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error") == null);
        try testing.expect(std.mem.indexOf(u8, t.out.written(), "\nbestmove ") != null);
    }

    // The sim's enumerated endgames (Woogles 8uqr76g6p2, three in the
    // bag): passed on, and CANN, which draws them all, enumerated.
    try t.clear();
    try t.send("position cgp 7O2AHOLD/1P4YUP1IO3/1U4AMA1NE3/1T4JAR1ED3/1T4E1GOE4/GO5SOX5/A3H1VAE6/W2LOGONS6/S1QIN1LI7/IBIDEM1FIZ5/E3YU1I1ERF3/5T1E7/1sTIVIEST6/5N9/4BEAU7 ?ACNNRW/ 365/345 0 lex CSW24;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") == null) {
        try t.send("go auto cap 20 bestcap 40 inferbudget 0 seed 1 leafbag 7 leafmargin 100 leafnodes 1000000 leafenum 100 leafenumplies 4 leafenumclose 25 only F3.CANN only D12.W(I)N");
        t.engine.waitSearch();
        try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error") == null);
        try testing.expect(std.mem.indexOf(u8, t.out.written(), " enumplays 1 enumendgames 64 ") != null);
        // The one play that empties the bag leads, and is in the running.
        try testing.expect(std.mem.indexOf(u8, t.out.written(), " enumqueued 1 enumemptying 1") != null);
        try testing.expect(std.mem.indexOf(u8, t.out.written(), "\nbestmove ") != null);
    }

    // Refused: a parameter go auto doesn't take, or one without its value.
    for ([_][]const u8{ "go auto winout", "go auto cap", "go auto leafbag" }) |cmd| {
        try t.clear();
        try t.send(cmd);
        try testing.expect(t.engine.search == null);
        try testing.expect(std.mem.startsWith(u8, t.out.written(), "info string error bad-go "));
        try testing.expect(std.mem.indexOf(u8, t.out.written(), "bestmove") == null);
    }

    // A rack the tiles left can't make.
    try t.clear();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 -lex NWL20 moves 8H.ZA rack.ZEINRST");
    try testing.expectEqualStrings("info string error bad-move rack.ZEINRST\n", t.out.written());
}
