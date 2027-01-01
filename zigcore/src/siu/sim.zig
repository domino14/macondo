//! `go sim`: the Monte Carlo sim running in the background, its rollout
//! log and its `info sim` lines.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const data = @import("../data/data.zig");
const tiles = @import("../data/tiles.zig");
const board_mod = @import("../board/board.zig");
const Position = @import("../board/position.zig").Position;
const movegen = @import("../movegen/movegen.zig");
const Move = @import("../board/move.zig").Move;
const game_mod = @import("../game/game.zig");
const sim_mod = @import("../montecarlo/sim.zig");
const infer_mod = @import("../rangefinder/infer.zig");
const endgame = @import("../endgame/endgame.zig");
const bai_mod = @import("../montecarlo/bai.zig");
const peg = @import("../preendgame/peg.zig");
const summary_mod = @import("../montecarlo/summary.zig");
const rollout_log = @import("../montecarlo/rollout_log.zig");

const threads_max = @import("engine.zig").threads_max;
const Error = @import("engine.zig").Error;
const Engine = @import("engine.zig").Engine;
const Background = @import("engine.zig").Background;
const fail = @import("params.zig").fail;
const Params = @import("params.zig").Params;
const stopCondition = @import("params.zig").stopCondition;
const moveOn = @import("params.zig").moveOn;
const writeRack = @import("params.zig").writeRack;
const positionTurn = @import("params.zig").positionTurn;
const rankedMoves = @import("params.zig").rankedMoves;
const isAlso = @import("params.zig").isAlso;
const findMove = @import("params.zig").findMove;
const writeInferSummary = @import("infer.zig").writeInferSummary;
const readOption = @import("infer.zig").readOption;
const InferSearch = @import("infer.zig").InferSearch;
const CarryOptions = @import("infer.zig").CarryOptions;
const Carried = @import("infer.zig").Carried;
const carryRead = @import("infer.zig").carryRead;
const TestEngine = @import("testing.zig").TestEngine;

/// `go sim`: a Monte Carlo sim of the best plays by static equity (or
/// of the moves given), on the `Threads` option's workers, in the
/// background. Plain, it rolls every play out until stopped (or for
/// `iterations`); with `stopcondition` it is a best-arm run.
/// `movetime` stops it after that many milliseconds. With two tiles or
/// fewer in the bag the rollouts search the endgames they reach
/// (`leaves 0` plays them out instead; `leafbag <n>`: with n or fewer,
/// and the endgames their last plies reach too; `leafplies <n>`: the
/// searches n plies deep, 0 to play them out greedily; `leafmargin <n>`:
/// only endgames whose player on turn leads or trails by n points or
/// fewer, 100 by default, are searched; `leafnodes <n>`: the most
/// positions a search visits). `leafenum <n>`: a play that empties the
/// bag is scored by every endgame it can lead to, if there are at most n
/// (`leafenumplies`, `leafenumclose`: how deep they are searched, and
/// which; see Sim.leaf_enum). Progress lines as it
/// runs, then a status line, one `info sim` line per play, best first, and
/// `bestmove`.
pub fn goSim(self: *Engine, p: *const Position, params: *Params, out: *Writer) Error!void {
    var plies: u32 = 2;
    var iterations: u64 = 0;
    var num_plays: usize = 15;
    var seed: u64 = 1;
    var stop: ?u32 = null;
    var cap: u64 = default_sim_cap;
    var best_cap: u64 = default_sim_best_cap;
    var time_ms: u64 = 0;
    var cycle = false;
    var infer_budget: u32 = 0;
    var read_opts: infer_mod.Options = .{};
    var infer_ms: u64 = 0;
    var budget_given = false;
    var use_read = false;
    var last_read = false;
    var carry: CarryOptions = .{};
    var leaves = true;
    var leaf_bag: ?u32 = null;
    var leaf_depth: ?u32 = null;
    var leaf_margin: ?u32 = null;
    var leaf_enum: ?u32 = null;
    var leaf_enum_depth: ?u32 = null;
    var leaf_enum_close: ?u32 = null;
    var leaf_nodes: ?u64 = null;
    var summarize = true;
    var log_path: ?[]const u8 = null;
    var top: usize = std.math.maxInt(usize);
    var threads = self.options.threads;
    var only: std.ArrayList([]const u8) = .empty;
    defer only.deinit(self.gpa);
    var also: std.ArrayList([]const u8) = .empty;
    defer also.deinit(self.gpa);
    while (params.it.next()) |key| {
        if (std.mem.eql(u8, key, "depth")) {
            plies = try params.int(u32, 1, sim_mod.max_plies) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "iterations")) {
            iterations = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "candidates")) {
            num_plays = try params.int(usize, 1, 1000) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "seed")) {
            seed = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "stopcondition")) {
            const v = params.it.next() orelse return fail(out, "bad-go", key);
            stop = stopCondition(v) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "movetime")) {
            time_ms = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "threads")) {
            threads = try params.int(u32, 1, threads_max) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "useinference")) {
            use_read = true;
        } else if (std.mem.eql(u8, key, "lastread")) {
            last_read = true;
        } else if (std.mem.eql(u8, key, "only")) {
            try params.moves(self.gpa, &only);
        } else if (std.mem.eql(u8, key, "also")) {
            try params.moves(self.gpa, &also);
        } else if (std.mem.eql(u8, key, "cap")) {
            cap = try params.int(u64, 1, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "bestcap")) {
            best_cap = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "cycle")) {
            cycle = (try params.int(u32, 0, 1) orelse return fail(out, "bad-go", key)) == 1;
        } else if (std.mem.eql(u8, key, "inferbudget")) {
            infer_budget = try params.int(u32, 0, 1_000_000) orelse return fail(out, "bad-go", key);
            budget_given = true;
        } else if (std.mem.eql(u8, key, "infertime")) {
            infer_ms = try params.int(u64, 1, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
        } else if (try readOption(params, key, &read_opts)) |ok| {
            if (!ok) return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "carry") or std.mem.eql(u8, key, "carrybag")) {
            _ = carry.parse(key, params) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "leaves")) {
            leaves = (try params.int(u32, 0, 1) orelse return fail(out, "bad-go", key)) == 1;
        } else if (std.mem.eql(u8, key, "leafbag")) {
            leaf_bag = try params.int(u32, 0, 100) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "leafplies")) {
            leaf_depth = try params.int(u32, 0, endgame.max_variant) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "leafmargin")) {
            leaf_margin = try params.int(u32, 0, 10_000) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "leafenum")) {
            leaf_enum = try params.int(u32, 0, 10_000) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "leafenumplies")) {
            leaf_enum_depth = try params.int(u32, 0, endgame.max_variant) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "leafenumclose")) {
            leaf_enum_close = try params.int(u32, 0, 10_000) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "leafnodes")) {
            leaf_nodes = try params.int(u64, 1, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "top")) {
            top = try params.int(usize, 1, std.math.maxInt(usize)) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "summaries")) {
            summarize = (try params.int(u32, 0, 1) orelse return fail(out, "bad-go", key)) == 1;
        } else if (std.mem.eql(u8, key, "log")) {
            log_path = params.it.next() orelse return fail(out, "bad-go", key);
        } else if (!try params.ignore(key, out)) return fail(out, "bad-go", key);
    }
    if (p.racks[0].num_tiles > p.board.rules.rack_size) return fail(out, "rack-too-big", "");
    if (p.omgnums) {
        // OMGNums has no endgame search or inference yet: rollouts play
        // their endgames out, and the opponent's racks are dealt at random.
        leaves = false;
        leaf_enum = 0;
        infer_budget = 0;
        infer_ms = 0;
        use_read = false;
        if (last_read) return fail(out, "unsupported-variant", "omgnums");
    }
    const win_table = self.store.winTable(self.options.data_path) catch |err| return self.dataError(err, out);
    if (log_path != null and self.store.source.createFn == null) return fail(out, "cannot-log", "");
    // `lastread`: the last `go infer`'s read, of this position, dealt
    // from instead of reading again.
    const read_from: ?*InferSearch = if (!last_read) null else blk: {
        const prev = self.last_read orelse return fail(out, "no-read", "");
        const rs: *InferSearch = @alignCast(@fieldParentPtr("bg", prev));
        if (rs.key == 0 or rs.key != self.position_key) return fail(out, "no-read", "other-position");
        if (rs.result == null and rs.carried == null) return fail(out, "no-read", "");
        break :blk rs;
    };

    // The candidates: those given, else the best by static equity and
    // any added.
    const ranked = try rankedMoves(self.gpa, p, num_plays);
    defer self.gpa.free(ranked);
    var cands: std.ArrayList(Move) = .empty;
    defer cands.deinit(self.gpa);
    if (only.items.len == 0) {
        for (ranked[0..@min(num_plays, ranked.len)]) |r| try cands.append(self.gpa, r.m);
    }
    for ([_][]const []const u8{ only.items, also.items }) |texts| {
        for (texts) |text| {
            const m = findMove(p, ranked, text) orelse return fail(out, "bad-move", text);
            for (cands.items) |*c| {
                if (peg.sameMove(c, &m)) break;
            } else try cands.append(self.gpa, m);
        }
    }
    if (p.racks[1].num_tiles > p.board.rules.rack_size) return fail(out, "bad-position", "opponent-rack");
    try self.provenance(p, out);

    const moves = try cands.toOwnedSlice(self.gpa);
    errdefer self.gpa.free(moves);
    const game_seed = game_mod.deriveSeed(seed, 0);
    const g = try self.gpa.create(game_mod.Game);
    errdefer self.gpa.destroy(g);
    g.* = game_mod.Game.fromPosition(p, game_seed) catch return fail(out, "bad-position", "");
    const turn = positionTurn(p);
    const sim = try sim_mod.Sim.create(self.gpa, g, game_seed, turn, moves, plies, win_table, threads);
    errdefer sim.destroy();
    // The plays given with `also` are kept: never merged with similar
    // ones by a best-arm run, and topped up to the leader's samples
    // when it stops (Macondo's AvoidPruningMoves).
    for (also.items) |text| {
        const m = findMove(p, ranked, text).?;
        for (sim.plays) |*play| {
            if (peg.sameMove(&play.move, &m)) play.also = true;
        }
    }
    if (summarize) try sim.summarizeRollouts();
    // The rollout log, written as the sim goes.
    var log: ?*RolloutLog = null;
    if (log_path) |path| {
        const stream = self.store.source.createFn.?(self.store.source.ctx, path) catch return fail(out, "log-failed", path);
        errdefer stream.close();
        const l = try self.gpa.create(RolloutLog);
        errdefer self.gpa.destroy(l);
        l.* = .{ .stream = stream, .path = undefined, .path_len = @min(path.len, 256), .log = .{ .ctx = undefined, .writeFn = RolloutLog.write, .ld = p.dist } };
        @memcpy(l.path[0..l.path_len], path[0..l.path_len]);
        l.log.ctx = l;
        sim.setLog(&l.log);
        log = l;
    }
    errdefer if (log) |l| l.destroy(self.gpa);
    // The tiles known to be on the opponent's rack are dealt to them
    // every rollout (an inference's read takes their place).
    var known: [tiles.max_rack_size]tiles.MachineLetter = undefined;
    sim.setKnownOpp(known[0..p.racks[1].tiles(&known)]);
    if (leaf_bag) |n| {
        sim.leaf_bag = n;
        sim.leaf_last = true;
    }
    if (leaf_depth) |d| sim.leaf_depth = d;
    if (leaf_margin) |m| sim.leaf_margin = @intCast(m);
    if (leaf_enum) |v| sim.leaf_enum = v;
    if (leaf_enum_depth) |v| sim.leaf_enum_depth = v;
    if (leaf_enum_close) |v| sim.leaf_enum_close = v;
    if (leaf_nodes) |v| sim.leaf_nodes = v;
    if (leaves and sim.leavesApply()) {
        // The endgame leaves' searches share the engine's table, kept
        // from sim to sim as Go keeps its (and with the pre-endgame's,
        // which value positions alike: Engine.quickTable).
        try self.quickTable(p);
        sim.setEndgameLeaves(.{ .tt = &self.tt, .zobrist = &self.zobrist.? });
    }
    // The read first: `inferbudget` mini-sims (`infertime` a cap on
    // them); `infertime` alone, as many as fit in that time;
    // `useinference` alone, the default budget.
    const timed_read = !budget_given and infer_ms > 0;
    // At most half the sim's own time limit, whatever the read was given:
    // a sim whose time all went to its read has no rollouts, and so no
    // win % or equity for any play.
    if (time_ms > 0) {
        const half = @max(time_ms / 2, 1);
        infer_ms = if (infer_ms > 0) @min(infer_ms, half) else half;
    }
    if (!budget_given and use_read and !timed_read) infer_budget = (infer_mod.Options{}).budget;
    var reading: ?Search.Reading = null;
    if (read_from) |rs| {
        // The read moves to the sim (whose `result` queries then
        // answer from it).
        const copy = try self.gpa.create(Position);
        copy.* = p.*;
        reading = .{ .pos = copy, .seed = game_seed, .turn = turn, .opts = rs.opts, .win_table = win_table, .ready = true };
        reading.?.result = rs.result;
        reading.?.carried = rs.carried;
        reading.?.carry_power = rs.carry.power;
        rs.result = null;
        rs.carried = null;
        self.dropRead();
    } else if (infer_budget > 0 or timed_read) {
        const copy = try self.gpa.create(Position);
        copy.* = p.*;
        reading = .{ .pos = copy, .seed = game_seed, .turn = turn, .opts = read_opts, .win_table = win_table };
        reading.?.opts.budget = if (timed_read) 0 else infer_budget;
        if (timed_read) reading.?.opts.time_ms = infer_ms;
        reading.?.opts.threads = threads;
        // A two-turn read: the earlier position read too (a read given
        // a time shares it with it, but for one held over).
        const earlier: ?*const Position = if (self.earlier) |*e| e else null;
        if (carry.applies(earlier, p)) {
            const ep = try self.gpa.create(Position);
            ep.* = earlier.?.*;
            reading.?.earlier = ep;
            reading.?.carry_power = carry.power;
            if (timed_read and !CarryOptions.holds(p)) reading.?.opts.time_ms = @max(infer_ms / 2, 1);
        }
    }
    errdefer if (reading) |*r| {
        self.gpa.destroy(r.pos);
        if (r.earlier) |ep| self.gpa.destroy(ep);
        if (r.result) |*res| res.deinit(self.gpa);
        if (r.carried) |*c| c.deinit(self.gpa);
    };
    const snaps = try self.gpa.alloc(sim_mod.Sim.Snapshot, moves.len);
    errdefer self.gpa.free(snaps);
    // The moves given with `also`, reported whether or not in the top.
    const also_moves = try self.gpa.alloc(Move, also.items.len);
    errdefer self.gpa.free(also_moves);
    for (also.items, also_moves) |text, *m| m.* = findMove(p, ranked, text).?;
    const search = try self.gpa.create(Search);
    search.* = .{
        .engine = self,
        .dist = p.dist,
        .board = p.board,
        .rack = p.racks[0],
        .top = top,
        .snaps = snaps,
        .also = also_moves,
        .game = g,
        .moves = moves,
        .sim = sim,
        .bai = if (stop) |c| .{ .delta = sim_mod.stopDelta(c).?, .cap_per_play = cap, .best_play_cap = best_cap, .bag_cycle = cycle } else null,
        .iterations = iterations,
        .time_ms = time_ms,
        .started = std.Io.Clock.Timestamp.now(self.io, .awake),
        .playing = g.playing,
        .reading = reading,
        .infer_ms = infer_ms,
        .log = log,
    };
    sim.enum_stop = &search.enum_stop;
    sim.first_round_stop = &search.first_round_stop;
    self.startSearch(&search.bg, Search.runBg);
}

/// `info sim move <m> score <n> leave <tiles> wp <x> wpse <x> eq <x> eqse
/// <x> iters <n> [endgames <n> endgamewp <pct>] [rollouttime <ms>] [pruned
/// 1] ply<k>score <x> ply<k>sd <x> ply<k>bingo <pct> ply<k>iters <n>
/// [ply<k>searched <n>] ...`,
/// `rack` the rack the move is made from: `endgames` the rollouts an
/// endgame search scored and their win %, `rollouttime` the time its
/// rollouts took (on any thread), `ply<k>iters` the rollouts that reached
/// ply k, `ply<k>searched` those of them that reached it along an endgame
/// search's line.
pub fn writeSimLine(sn: *const sim_mod.Sim.Snapshot, rack: *const tiles.Rack, b: *const board_mod.Board, ld: *const tiles.LetterDistribution, out: *Writer) Writer.Error!void {
    try out.writeAll("info sim move ");
    try sn.move.formatOn(b, ld, out);
    try out.print(" score {d} leave ", .{sn.move.score});
    try writeRack(sn.move.leave(rack, ld), ld, out);
    try out.print(" wp {d} wpse {d} eq {d} eqse {d} iters {d}", .{ sn.win.mean() * 100, stdErr(&sn.win) * 100, sn.equity.mean(), stdErr(&sn.equity), sn.win.n });
    if (sn.endgame.n > 0) try out.print(" endgames {d} endgamewp {d}", .{ sn.endgame.n, sn.endgame.mean() * 100 });
    if (sn.ns > 0) try out.print(" rollouttime {d}", .{@as(f64, @floatFromInt(sn.ns)) / 1e6});
    if (sn.ignored) try out.writeAll(" pruned 1");
    if (sn.exact) |ex| try out.print(" exact 1 exactendgames {d} exactlost {d} exacttied {d} exactlostpct {d} exacttiedpct {d}", .{ ex.endgames, ex.lost, ex.tied, ex.lost_chance * 100, ex.tied_chance * 100 });
    for (sn.scores[0..sn.plies], sn.bingos[0..sn.plies], sn.searched[0..sn.plies], 1..) |*sc, *bi, *se, k| {
        if (sc.n == 0) break;
        try out.print(" ply{d}score {d} ply{d}sd {d} ply{d}bingo {d} ply{d}iters {d}", .{ k, sc.mean(), k, @sqrt(sc.variance()), k, bi.mean() * 100, k, sc.n });
        if (se.n > 0) try out.print(" ply{d}searched {d}", .{ k, se.n });
    }
    try out.writeAll("\n");
}

fn stdErr(s: *const sim_mod.Stat) f64 {
    return if (s.n == 0) 0 else s.stdErr();
}

/// A sim running in the background: it owns its game, moves and sim.
/// A sim's rollout log (`go sim ... log <path>`): the file, and what the
/// sim writes to it.
const RolloutLog = struct {
    stream: data.Stream,
    path: [256]u8,
    path_len: usize,
    log: rollout_log.Log,
    closed: bool = false,

    fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void {
        const self: *RolloutLog = @ptrCast(@alignCast(ctx));
        return self.stream.write(bytes);
    }

    fn close(self: *RolloutLog) void {
        if (self.closed) return;
        self.stream.close();
        self.closed = true;
    }

    fn destroy(self: *RolloutLog, gpa: Allocator) void {
        self.close();
        gpa.destroy(self);
    }
};

pub const Search = struct {
    bg: Background = .{ .destroy = destroyBg, .kind = .sim },
    engine: *Engine,
    dist: *const tiles.LetterDistribution,
    /// The position's board, which the moves are written on, and the rack
    /// they are made from.
    board: board_mod.Board,
    rack: tiles.Rack,
    game: *game_mod.Game,
    /// How many candidates the lines report, best first, and where a
    /// progress report copies them.
    top: usize,
    snaps: []sim_mod.Sim.Snapshot,
    /// The moves `also` gave: reported even outside the top.
    also: []Move,
    moves: []Move,
    sim: *sim_mod.Sim,
    bai: ?sim_mod.BaiOptions,
    iterations: u64,
    time_ms: u64,
    started: std.Io.Clock.Timestamp,
    /// False if the game is already over: nothing to sim.
    playing: bool,
    /// The time limit, not `stop`, stopped it.
    timed_out: bool = false,
    /// The sim is done.
    computed: std.Io.Event = .unset,
    bai_result: ?bai_mod.Result = null,
    err: ?anyerror = null,
    /// Inference first, the sim dealing the opponent's racks from what it
    /// reads.
    reading: ?Reading = null,
    /// The read's own time limit, in ms from the start (0: none), the flag
    /// that ends it (on `stop` too), and whether it is under way.
    infer_ms: u64 = 0,
    infer_stop: std.atomic.Value(bool) = .init(false),
    inferring: std.atomic.Value(bool) = .init(false),
    /// Ends the enumeration of endgames (Sim.leaf_enum) at half the time
    /// limit (what is left of it after a read), or on `stop`: the rollouts
    /// get the rest.
    enum_stop: std.atomic.Value(bool) = .init(false),
    /// Ends the first round of rollouts before the enumeration at a
    /// quarter of that time (Sim.first_round_stop).
    first_round_stop: std.atomic.Value(bool) = .init(false),
    /// The rollouts' summary, merged from the workers' when first asked
    /// for.
    summary: ?summary_mod.Summary = null,
    /// `log <path>`: the rollout log.
    log: ?*RolloutLog = null,

    const Reading = struct {
        pos: *Position,
        seed: [32]u8,
        turn: u64,
        opts: infer_mod.Options,
        win_table: *const sim_mod.WinTable,
        result: ?infer_mod.Result = null,
        /// A two-turn read (`carry`): the earlier position, its power, and
        /// what it carried.
        earlier: ?*Position = null,
        carry_power: f64 = 0,
        carried: ?Carried = null,
        /// The read made already (`lastread`): written and dealt from.
        ready: bool = false,
    };

    /// How often progress lines are written.
    const progress_ms = 1000;

    fn destroyBg(bg: *Background) void {
        destroy(@alignCast(@fieldParentPtr("bg", bg)));
    }

    fn runBg(bg: *Background) void {
        run(@alignCast(@fieldParentPtr("bg", bg)));
    }

    fn destroy(s: *Search) void {
        const gpa = s.engine.gpa;
        gpa.free(s.snaps);
        gpa.free(s.also);
        if (s.summary) |*sm| sm.deinit();
        s.sim.destroy();
        if (s.log) |l| l.destroy(gpa);
        if (s.reading) |*r| {
            if (r.result) |*res| res.deinit(gpa);
            if (r.carried) |*c| c.deinit(gpa);
            if (r.earlier) |ep| gpa.destroy(ep);
            gpa.destroy(r.pos);
        }
        gpa.destroy(s.game);
        gpa.free(s.moves);
        gpa.destroy(s);
    }

    /// The index of the candidate `text` names, or null.
    pub fn findPlay(s: *const Search, text: []const u8) ?usize {
        const m = moveOn(&s.board, s.dist, text) orelse return null;
        for (s.moves, 0..) |*c, i| {
            if (peg.sameMove(c, &m)) return i;
        }
        return null;
    }

    fn compute(s: *Search) void {
        const io = s.engine.io;
        defer s.computed.set(io);
        if (!s.playing) return;
        if (s.reading) |*r| s.infer(r);
        if (s.bai) |opts_in| {
            var opts = opts_in;
            opts.stop = &s.bg.stop;
            s.bai_result = s.sim.runBai(io, opts) catch |e| {
                s.err = e;
                return;
            };
        } else {
            s.sim.run(io, .{ .iterations = s.iterations, .stop = &s.bg.stop }) catch |e| {
                s.err = e;
            };
        }
    }

    /// Reads the opponent's leave and has the sim deal from it; a position
    /// with nothing to read (no last move, a pass, a bingo, an empty bag)
    /// is simmed with random racks, as the elite bot does.
    fn infer(s: *Search, r: *Reading) void {
        const e = s.engine;
        defer s.inferring.store(false, .release);
        var line: [256]u8 = undefined;
        var opts = r.opts;
        opts.stop = &s.infer_stop;
        // After a pass or a phony taken back, a two-turn read holds the
        // earlier read over.
        const held = r.earlier != null and CarryOptions.holds(r.pos);
        if (r.ready) {
            // The read made already: its lines, as if read now.
            if (r.result) |*res| {
                var w: Writer = .fixed(&line);
                writeInferSummary(res, &w) catch return;
                e.writeLine(std.mem.trimEnd(u8, w.buffered(), "\n")) catch {};
            }
            if (r.carried) |*c| {
                var w: Writer = .fixed(&line);
                c.write(r.carry_power, &w) catch return;
                e.writeLine(std.mem.trimEnd(u8, w.buffered(), "\n")) catch {};
            }
        } else if (!held) {
            const res = infer_mod.infer(e.gpa, e.io, r.pos, r.seed, r.turn, r.win_table, opts) catch |err| {
                if (err == error.OutOfMemory) {
                    s.err = err;
                    return;
                }
                const text = std.fmt.bufPrint(&line, "info infer skipped {t}", .{err}) catch return;
                e.writeLine(text) catch {};
                return;
            };
            r.result = res;
            var w: Writer = .fixed(&line);
            // Stopped without a `stop`: by a time limit, the read's or the
            // search's. (A flag of this task's own: the timer's is the
            // other thread's.)
            if (res.stopped) w.print("info infer status {s}\n", .{if (s.bg.requested.load(.seq_cst)) "stopped" else "movetime"}) catch return;
            writeInferSummary(&res, &w) catch return;
            e.writeLine(std.mem.trimEnd(u8, w.buffered(), "\n")) catch {};
        }
        if (r.earlier != null and !r.ready) {
            const ep = r.earlier.?;
            r.carried = carryRead(e.gpa, e.io, ep, r.pos, if (r.result) |*x| x else null, r.seed, r.win_table, opts, r.carry_power) catch |err| {
                s.err = err;
                return;
            };
            if (r.carried) |*c| {
                var w: Writer = .fixed(&line);
                c.write(r.carry_power, &w) catch return;
                e.writeLine(std.mem.trimEnd(u8, w.buffered(), "\n")) catch {};
            } else if (held) e.writeLine("info infer skipped NothingToCarry") catch {};
        }
        const posterior = if (r.carried) |c| c.leaves else if (r.result) |x| x.leaves else return;
        s.sim.setPosterior(posterior) catch |err| {
            s.err = err;
        };
    }

    fn run(s: *Search) void {
        const io = s.engine.io;
        if (s.reading != null and s.playing) s.inferring.store(true, .release);
        var computing = io.concurrent(compute, .{s}) catch null;
        if (computing == null) compute(s);
        const order = s.engine.gpa.alloc(*const sim_mod.Play, s.moves.len) catch null;
        defer if (order) |o| s.engine.gpa.free(o);
        var next_progress: i64 = progress_ms;
        // When the read ended (0 without one): the sim proper's start.
        var sim_from: ?i64 = null;
        while (!s.computed.isSet()) {
            const now = s.elapsedMs();
            const inferring = s.inferring.load(.acquire);
            if (!inferring and sim_from == null) sim_from = if (s.reading != null) now else 0;
            var wait_ms: i64 = @max(next_progress - now, 1);
            if (s.time_ms > 0) {
                const left = @as(i64, @intCast(s.time_ms)) - now;
                if (left <= 0) {
                    // (`requested` is set first by a `stop`, and read here
                    // on the thread that reports the status.)
                    if (!s.bg.requested.load(.seq_cst)) s.timed_out = true;
                    s.bg.stop.store(true, .monotonic);
                } else wait_ms = @min(wait_ms, left);
                // The endgames' enumeration gets at most half the time the
                // read left.
                if (sim_from) |from| if (!s.enum_stop.load(.monotonic)) {
                    const enum_left = from + @divTrunc(@as(i64, @intCast(s.time_ms)) - from, 2) - now;
                    if (enum_left <= 0) s.enum_stop.store(true, .monotonic) else wait_ms = @min(wait_ms, enum_left);
                };
                // The first round before it at most a quarter.
                if (sim_from) |from| if (!s.first_round_stop.load(.monotonic)) {
                    const first_left = from + @divTrunc(@as(i64, @intCast(s.time_ms)) - from, 4) - now;
                    if (first_left <= 0) s.first_round_stop.store(true, .monotonic) else wait_ms = @min(wait_ms, first_left);
                };
            }
            if (s.bg.stop.load(.monotonic)) {
                s.enum_stop.store(true, .monotonic);
                s.first_round_stop.store(true, .monotonic);
            }
            if (inferring) {
                // The read ends on `stop`, at the time limit, or at its own.
                if (s.bg.stop.load(.monotonic)) s.infer_stop.store(true, .monotonic);
                if (s.infer_ms > 0 and !s.infer_stop.load(.monotonic)) {
                    const left = @as(i64, @intCast(s.infer_ms)) - now;
                    if (left <= 0) {
                        s.infer_stop.store(true, .monotonic);
                    } else wait_ms = @min(wait_ms, left);
                }
                // Soon enough for a `stop` to reach the read.
                wait_ms = @min(wait_ms, 50);
            }
            s.computed.waitTimeout(io, .{ .duration = .{ .raw = .fromMilliseconds(wait_ms), .clock = .awake } }) catch {};
            if (s.computed.isSet()) break;
            if (s.elapsedMs() < next_progress) continue;
            next_progress += progress_ms;
            // No sim to report while the read is under way.
            if (!inferring) if (order) |o| s.writeProgress(o);
        }
        if (computing) |*f| f.await(io);
        // Done: the results are read from the plays' stats and the
        // summaries, not the endgame leaves' caches.
        s.sim.releaseLeaves();
        // The log's last record is in: the file is closed before the
        // result says the sim is done.
        if (s.log) |l| l.close();
        s.writeResult(order);
    }

    fn elapsedMs(s: *const Search) i64 {
        return s.started.durationTo(std.Io.Clock.Timestamp.now(s.engine.io, .awake)).raw.toMilliseconds();
    }

    /// `info time <ms> nodes <n> nps <n> iters <rollouts> wp <x> eq <e>
    /// best <move>`, then the best `top` candidates' `info sim move` lines.
    fn writeProgress(s: *Search, order: []*const sim_mod.Play) void {
        const e = s.engine;
        // The candidates copied out under the sim's lock, written after it.
        const pr = s.sim.progress(e.io, order, s.snaps);
        const ms = @max(s.elapsedMs(), 1);
        const nodes = s.sim.nodes();
        // The speed is the rollouts': from when they started, not from a
        // read or an enumeration of endgames before them.
        const rollout_ms = s.sim.rolloutMs(e.io);
        const nps: u64 = if (rollout_ms > 0) nodes * 1000 / rollout_ms else 0;
        e.out_mutex.lockUncancelable(e.io);
        defer e.out_mutex.unlock(e.io);
        const out = e.out;
        out.print("info progress time {d} nodes {d} nps {d} iters {d} rolloutms {d}", .{ ms, nodes, nps, pr.rollouts, rollout_ms }) catch return;
        // The enumerated endgames searched so far, of all those to search,
        // whether the enumeration is under way (the rollouts wait for
        // it), and the plays that empty the bag (those the first round
        // left in the running are enumerated).
        const enum_jobs = s.sim.enum_total.load(.monotonic);
        if (enum_jobs > 0) out.print(" enumsearches {d} enumjobs {d} enumendgames {d} enumrunning {d} enumemptying {d}", .{ s.sim.enum_finished.load(.monotonic), enum_jobs, s.sim.enum_per_play.load(.monotonic), @intFromBool(s.sim.enum_running.load(.monotonic)), s.sim.enum_emptying.load(.monotonic) }) catch return;
        if (pr.best) |m| {
            out.print(" wp {d} eq {d} best ", .{ pr.win * 100, pr.equity }) catch return;
            m.formatOn(&s.board, s.dist, out) catch return;
        }
        out.writeAll("\n") catch return;
        // The best `top` candidates as they stand, and any given with
        // `also` outside them.
        for (s.snaps[0..@min(s.snaps.len, order.len)], 0..) |*sn, i| {
            if (i < s.top or isAlso(s.also, &sn.move)) writeSimLine(sn, &s.rack, &s.board, s.dist, out) catch return;
        }
        out.flush() catch {};
    }

    /// Why the sim stopped.
    fn status(s: *const Search) []const u8 {
        if (!s.playing) return "decided";
        if (s.timed_out) return "movetime";
        if (s.bai_result) |res| return switch (res.status) {
            .timeout => "movetime",
            .canceled => "stop",
            else => res.status.name(),
        };
        if (s.bg.stop.load(.monotonic)) return "stop";
        return "iterations";
    }

    /// The status line, the per-play lines, best first, and bestmove.
    fn writeResult(s: *Search, order_buf: ?[]*const sim_mod.Play) void {
        const e = s.engine;
        e.out_mutex.lockUncancelable(e.io);
        defer e.out_mutex.unlock(e.io);
        // Done once the bestmove is flushed, before the lock is let go.
        defer s.bg.done.store(true, .release);
        const out = e.out;
        defer out.flush() catch {};
        if (s.err) |err| out.print("info string error sim-failed {t}\n", .{err}) catch {};
        if (s.log) |l| if (l.log.failed) out.print("info string error log-failed {s}\n", .{l.path[0..l.path_len]}) catch {};
        const order = order_buf orelse {
            out.writeAll("bestmove pass\n") catch {};
            return;
        };
        s.sim.ranked(order);
        var rollouts: u64 = 0;
        for (order) |play| rollouts += play.stats.win.n;
        const iters = if (s.bai_result) |res| res.samples else rollouts;
        out.print("info sim status {s} iters {d} rollouts {d} time {d} threads {d} nodes {d} rolloutms {d}", .{ s.status(), iters, rollouts, s.elapsedMs(), s.sim.workers.len, s.sim.nodes(), s.sim.rolloutMs(e.io) }) catch return;
        if (s.sim.leaves != null) {
            const sim = s.sim;
            out.print(" leafsearches {d} leafhits {d} leaffailures {d} leaftime {d}", .{ sim.leaf_searches.load(.monotonic), sim.leaf_hits.load(.monotonic), sim.leaf_failures.load(.monotonic), sim.leaf_ns.load(.monotonic) / std.time.ns_per_ms }) catch return;
            if (sim.enum_searches > 0) out.print(" enumplays {d} enumendgames {d} enumsearches {d} enumquick {d} enumtime {d} enumqueued {d} enumemptying {d}", .{ sim.enum_plays, sim.enum_splits.len, sim.enum_searches, sim.enum_quick.load(.monotonic), sim.enum_ns / std.time.ns_per_ms, sim.enum_queued, sim.enum_emptying.load(.monotonic) }) catch return;
        }
        out.writeAll("\n") catch return;
        for (order, 0..) |play, i| {
            if (i < s.top or isAlso(s.also, &play.move)) writeSimLine(&.of(play), &s.rack, &s.board, s.dist, out) catch return;
        }
        out.writeAll("bestmove ") catch return;
        if (order.len > 0) order[0].move.formatOn(&s.board, s.dist, out) catch return else out.writeAll("pass") catch return;
        out.writeAll("\n") catch {};
    }
};

/// A best-arm sim's budget in rollouts per play: no practical limit for
/// `go sim` (each caller names its cap), the elite bot's for `go auto`;
/// and the rollouts after which it settles for the leading play.
const default_sim_cap = 10_000_000;
pub const elite_sim_cap = 1000;
pub const default_sim_best_cap = 10000;

// Tests ----------------------------------------------------------------------

const testing = std.testing;

test "go sim also: a kept play topped up to the leader's samples" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("setoption name Threads value 1");
    try t.send("position cgp 15/15/15/15/15/15/15/3TRAINS6/15/15/15/15/15/15/15 DGLMOSU/ 0/14 0 lex NWL20;");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    // Without it, the tenth play gets few samples; kept, as many as the
    // most sampled play.
    var iters: [2]u64 = undefined;
    for ([_][]const u8{ "", " also C3.MOULDS" }, 0..) |also, k| {
        try t.clear();
        var cmd: [256]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&cmd, "go sim seed 3 depth 2 candidates 10 stopcondition 99 cap 300 bestcap 0{s}", .{also}));
        t.engine.waitSearch();
        const out = t.out.written();
        const final = std.mem.indexOf(u8, out, "info sim status ") orelse return error.TestUnexpectedResult;
        var most: u64 = 0;
        var kept: u64 = 0;
        var lines = std.mem.splitScalar(u8, out[final..], '\n');
        while (lines.next()) |l| {
            if (!std.mem.startsWith(u8, l, "info sim move ")) continue;
            const at = std.mem.indexOf(u8, l, " iters ").?;
            const n = try std.fmt.parseInt(u64, std.mem.sliceTo(l[at + 7 ..], ' '), 10);
            most = @max(most, n);
            if (std.mem.startsWith(u8, l, "info sim move C3.MOULDS ")) kept = n;
        }
        try testing.expect(kept > 0);
        if (k == 1) try testing.expectEqual(most, kept);
        iters[k] = kept;
    }
    try testing.expect(iters[0] < iters[1]);
}

test "go sim log: the rollout log written as the sim goes" {
    const testdata = @import("../testing/testdata.zig");
    const build_options = @import("build_options");
    const gpa = testing.allocator;
    // What the engine streams, kept in memory.
    const Sink = struct {
        bytes: std.ArrayList(u8) = .empty,
        path: [64]u8 = undefined,
        path_len: usize = 0,
        closed: bool = false,
        fn create(ctx: *anyopaque, path: []const u8) data.SaveError!data.Stream {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            @memcpy(self.path[0..path.len], path);
            self.path_len = path.len;
            return .{ .ctx = self, .writeFn = write, .closeFn = close };
        }
        fn write(ctx: *anyopaque, b: []const u8) data.SaveError!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.bytes.appendSlice(gpa, b) catch return error.WriteFailed;
        }
        fn close(ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.closed = true;
        }
    };
    var sink: Sink = .{};
    defer sink.bytes.deinit(gpa);
    var source = testdata.file_source;
    source.ctx = &sink;
    source.createFn = Sink.create;
    var out: Writer.Allocating = .init(gpa);
    defer out.deinit();
    var engine = try Engine.init(gpa, testing.io, "0.0.0", source, &out.writer);
    defer engine.deinit();
    var buf: [256]u8 = undefined;
    _ = try engine.handle(try std.fmt.bufPrint(&buf, "setoption name DataPath value {s}", .{build_options.data_path}));
    _ = try engine.handle("setoption name Threads value 1");
    _ = try engine.handle("position cgp 15/15/15/15/15/15/15/6SCATTER2/15/15/15/15/15/15/15 AEINRST/ 0/20 0 lex NWL20;");
    if (std.mem.indexOf(u8, out.written(), "data-not-found") != null) return error.SkipZigTest;
    _ = try engine.handle("go sim depth 2 candidates 3 iterations 2 log sim.yaml");
    engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, out.written(), "bestmove ") != null);
    try testing.expectEqualStrings("sim.yaml", sink.path[0..sink.path_len]);
    // Two records of three plays each, then the file closed with the
    // search.
    const log = sink.bytes.items;
    try testing.expect(std.mem.startsWith(u8, log, "- iteration: 0\n  plays:\n    - play: ' H8 (C)"));
    try testing.expect(std.mem.indexOf(u8, log, "- iteration: 1\n") != null);
    try testing.expectEqual(@as(usize, 6), std.mem.count(u8, log, "    - play: "));
    try testing.expectEqual(@as(usize, 2), std.mem.count(u8, log, "  thread: 0\n"));
    try testing.expect(sink.closed);

    // Without a way to write files, the sim doesn't start.
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/6SCATTER2/15/15/15/15/15/15/15 AEINRST/ 0/20 0 lex NWL20;");
    try t.clear();
    try t.send("go sim depth 2 iterations 2 log sim.yaml");
    try testing.expectEqualStrings("info string error cannot-log\n", t.out.written());
}

/// The number after `key` in a result line's `key value` pairs.
fn simToken(line: []const u8, key: []const u8) !f64 {
    var it = std.mem.tokenizeScalar(u8, line, ' ');
    while (it.next()) |tok| {
        if (!std.mem.eql(u8, tok, key)) continue;
        return std.fmt.parseFloat(f64, it.next() orelse return error.TestUnexpectedResult);
    }
    return error.TestUnexpectedResult;
}

test "go sim leafbag, leafplies: rollouts from a bigger bag judge the endgames they reach" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // Five in the bag: the rollouts empty it, and their endgames are
    // played out statically, searched, or played out greedily.
    try t.send("position cgp UP2PERTAINS3/SOuTANE2FEWER1/3O7O3/3EH6T3/4O10/4OW9/4KA1QI5J/3VERBING3FE/3AD8AT/3L9R1/3V9C1/3E9I1/2ADDAX4CUE1/5HUE1ZOONs1/SIGLOI1MEANY3 EGILNRY/ 422/464 0 lex NWL23;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;
    // The final win percentages of the three plays, for each way.
    var wps: [4][]const u8 = undefined;
    var bufs: [4][256]u8 = undefined;
    for ([_][]const u8{ "", " leafbag 7", " leafbag 7 leafplies 1", " leafbag 7 leafplies 0" }, 0..) |extra, k| {
        try t.clear();
        var cmd: [128]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&cmd, "go sim seed 3 depth 4 candidates 3 iterations 40 top 3{s}", .{extra}));
        t.engine.waitSearch();
        var w: std.Io.Writer = .fixed(&bufs[k]);
        var after_status = false;
        var rollouts: f64 = 0;
        var lines = t.lines();
        while (lines.next()) |l| {
            if (std.mem.startsWith(u8, l, "info sim status ")) after_status = true;
            if (!after_status or !std.mem.startsWith(u8, l, "info sim move ")) continue;
            const at = std.mem.indexOf(u8, l, " wp ") orelse return error.TestUnexpectedResult;
            const end = std.mem.indexOfScalarPos(u8, l, at + 4, ' ').?;
            try w.print("{s} ", .{l[at + 4 .. end]});
            // The rollouts that reached each ply: fewer or as many each ply
            // after the last (a rollout whose bag the play empties may go
            // straight to its endgame search, reaching none).
            const iters = try simToken(l, "iters");
            var last = iters;
            for (1..5) |ply| {
                var key: [16]u8 = undefined;
                const n = simToken(l, try std.fmt.bufPrint(&key, "ply{d}iters", .{ply})) catch break;
                try testing.expect(n <= last);
                last = n;
            }
            try testing.expect(try simToken(l, "rollouttime") > 0);
            // The rollouts an endgame search scored: none when the
            // endgames are played out statically.
            const endgames = simToken(l, "endgames") catch 0;
            try testing.expect(endgames <= iters);
            if (k == 0) try testing.expectEqual(0, endgames);
            if (k == 1) try testing.expect(endgames > 0);
            if (endgames > 0) {
                const ewp = try simToken(l, "endgamewp");
                try testing.expect(ewp >= 0 and ewp <= 100);
            }
            rollouts += iters;
        }
        wps[k] = w.buffered();
        try testing.expect(wps[k].len > 0);
        // The status line's rollouts are the plays'.
        const st = std.mem.indexOf(u8, t.out.written(), "info sim status ") orelse return error.TestUnexpectedResult;
        const st_end = std.mem.indexOfScalarPos(u8, t.out.written(), st, '\n').?;
        try testing.expectEqual(rollouts, try simToken(t.out.written()[st..st_end], "rollouts"));
    }
    // Each way of judging the endgames changes what the rollouts count.
    for (0..4) |i| {
        for (i + 1..4) |k| try testing.expect(!std.mem.eql(u8, wps[i], wps[k]));
    }
    try t.clear();
    try t.send("go sim depth 2 iterations 2 leafplies 26");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error bad-go leafplies") != null);
}

test "go sim leafmargin: endgames further apart are searched too" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // Six in the bag, the player on turn down 101: by default the endgames
    // after a bingo are searched, few of those after the smaller plays.
    try t.send("position cgp 6EIGHTVO2/12KI1/12EN1/13bY/12LOO/12AX1/5Q6B2/A2MOURN3FROG/U2I1I6U2/l2L1Z3JIBS2/D2L8C2/E1MELAENAS1FAWN/SPUD1INOSITE3/TA7GOTTA1/10READD ACINORT/ 321/422 0 lex NWL23;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;
    var searched: [2]f64 = .{ 0, 0 };
    for ([_][]const u8{ "", " leafmargin 1000" }, 0..) |extra, k| {
        try t.clear();
        var cmd: [128]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&cmd, "go sim seed 3 depth 5 candidates 15 iterations 4 leafbag 7{s}", .{extra}));
        t.engine.waitSearch();
        var after_status = false;
        var lines = t.lines();
        while (lines.next()) |l| {
            if (std.mem.startsWith(u8, l, "info sim status ")) after_status = true;
            if (!after_status or !std.mem.startsWith(u8, l, "info sim move ")) continue;
            searched[k] += simToken(l, "endgames") catch 0;
        }
    }
    try testing.expect(searched[1] > searched[0]);
    try t.clear();
    try t.send("go sim depth 2 iterations 2 leafmargin -1");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error bad-go leafmargin") != null);
}

test "go sim leafenum: a play that empties the bag is scored by every endgame it can lead to" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // Woogles 8uqr76g6p2: HastyBot to play ?ACNNRW, three in the bag. F3
    // CANN draws them all. With RRT drawn (3 deals in 120) the endgame is
    // a tie, which needs a setup play at its third ply ((F)LACK eW
    // (GAWSIE)R R(A)T ED): searched 2 plies and played out greedily, it is
    // a win, and CANN wins every time; searched 4, it wins 98.75%.
    try t.send("position cgp 7O2AHOLD/1P4YUP1IO3/1U4AMA1NE3/1T4JAR1ED3/1T4E1GOE4/GO5SOX5/A3H1VAE6/W2LOGONS6/S1QIN1LI7/IBIDEM1FIZ5/E3YU1I1ERF3/5T1E7/1sTIVIEST6/5N9/4BEAU7 ?ACNNRW/ 365/345 0 lex CSW24;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;
    for ([_]struct { plies: u32, wp: f64 }{ .{ .plies = 2, .wp = 100 }, .{ .plies = 4, .wp = 98.75 } }) |c| {
        try t.clear();
        var cmd: [160]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&cmd, "go sim seed 1 depth 2 iterations 3 leafbag 7 leafenum 100 leafenumplies {d} only F3.CANN only D12.W(I)N", .{c.plies}));
        t.engine.waitSearch();
        var after_status = false;
        var seen: usize = 0;
        var lines = t.lines();
        while (lines.next()) |l| {
            if (std.mem.startsWith(u8, l, "info sim status ")) {
                after_status = true;
                // The unseen tiles split 64 ways (three of them R); one
                // play empties the bag.
                try testing.expectEqual(1, try simToken(l, "enumplays"));
                try testing.expectEqual(64, try simToken(l, "enumendgames"));
                try testing.expectEqual(64, try simToken(l, "enumsearches"));
            }
            if (!after_status or !std.mem.startsWith(u8, l, "info sim move ")) continue;
            seen += 1;
            if (std.mem.startsWith(u8, l, "info sim move F3.CANN ")) {
                try testing.expect(std.mem.indexOf(u8, l, " exact 1") != null);
                try testing.expectApproxEqAbs(c.wp, try simToken(l, "wp"), 1e-9);
                // Winning every endgame, it wins 100%, not a hair less (the
                // deals' weights add up to 1 only to within rounding).
                if (c.plies == 2) try testing.expectEqual(100, try simToken(l, "wp"));
                // Every rollout is one of the endgames, scored by them all.
                try testing.expectEqual(0, try simToken(l, "wpse"));
                try testing.expectEqual(3, try simToken(l, "endgames"));
                // What it measured: 64 endgames; at 4 plies the one tie,
                // 3 deals in 120.
                try testing.expectEqual(64, try simToken(l, "exactendgames"));
                try testing.expectEqual(0, try simToken(l, "exactlost"));
                try testing.expectEqual(@as(f64, if (c.plies == 4) 1 else 0), try simToken(l, "exacttied"));
                try testing.expectApproxEqAbs(@as(f64, if (c.plies == 4) 2.5 else 0), try simToken(l, "exacttiedpct"), 1e-9);
            } else {
                // W(I)N plays two tiles and keeps one in the bag: sampled.
                try testing.expect(std.mem.indexOf(u8, l, " exact 1") == null);
            }
        }
        try testing.expectEqual(2, seen);
    }
    // With a time limit, the enumeration gets half of it: searched 25
    // plies deep, the 8 plays of 15 that empty the bag take half a minute,
    // and those not scored in time are sampled.
    try t.clear();
    try t.send("go sim seed 1 depth 2 candidates 15 stopcondition 99 leafbag 7 leafenum 100 leafenumplies 25 leafenumclose 0 movetime 1000");
    t.engine.waitSearch();
    {
        const out = t.out.written();
        const at = std.mem.indexOf(u8, out, "info sim status ") orelse return error.TestUnexpectedResult;
        const st = out[at..std.mem.indexOfScalarPos(u8, out, at, '\n').?];
        try testing.expect(try simToken(st, "time") < 5000);
        try testing.expect(try simToken(st, "enumtime") < 2000);
        const plays = simToken(st, "enumplays") catch 0;
        try testing.expect(plays < 8);
        var exact: f64 = 0;
        var lines = t.lines();
        var after_status = false;
        while (lines.next()) |l| {
            if (std.mem.startsWith(u8, l, "info sim status ")) after_status = true;
            if (after_status and std.mem.startsWith(u8, l, "info sim move ") and std.mem.indexOf(u8, l, " exact 1") != null) exact += 1;
        }
        try testing.expectEqual(plays, exact);
    }
    try t.clear();
    try t.send("go sim depth 2 iterations 2 leafenum -1");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error bad-go leafenum") != null);
    try t.clear();
    try t.send("go sim depth 2 iterations 2 leafenumplies 26");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error bad-go leafenumplies") != null);
}

test "go sim runs in the background" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("setoption name Threads value 2");
    try t.send("position cgp 15/15/15/15/15/15/15/5TURnERY3/15/15/15/15/15/15/15 BEIMOQS/ 0/76 0 lex NWL20;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;

    // No limit: runs until stopped. Commands other than stop, isready and
    // quit are refused meanwhile.
    try t.send("go sim depth 2 candidates 5");
    try testing.expect(t.engine.search != null);
    try t.send("isready");
    try t.send("gen");
    try t.send("stop");
    t.engine.waitSearch();
    var lines = t.lines();
    var saw_ready = false;
    var saw_busy = false;
    var saw_status = false;
    var plays: usize = 0;
    var last: []const u8 = "";
    while (lines.next()) |l| {
        if (l.len == 0) continue;
        if (std.mem.eql(u8, l, "readyok")) saw_ready = true;
        if (std.mem.eql(u8, l, "info string error busy gen")) saw_busy = true;
        if (std.mem.startsWith(u8, l, "info sim status stop iters ")) saw_status = true;
        // The final set: after the status line.
        if (saw_status and std.mem.startsWith(u8, l, "info sim move ")) plays += 1;
        last = l;
    }
    try testing.expect(saw_ready and saw_busy and saw_status);
    try testing.expectEqual(5, plays);
    try testing.expect(std.mem.startsWith(u8, last, "bestmove "));

    // `top`: the best two of five, each with its score and leave, live
    // (a progress report after a second) and at the end.
    try t.clear();
    try t.send("go sim depth 2 candidates 5 top 2 movetime 1500");
    t.engine.waitSearch();
    {
        var it = t.lines();
        var live: usize = 0;
        var final: usize = 0;
        var after_status = false;
        while (it.next()) |l| {
            if (std.mem.startsWith(u8, l, "info sim status ")) after_status = true;
            if (!std.mem.startsWith(u8, l, "info sim move ")) continue;
            try testing.expect(std.mem.indexOf(u8, l, " score ") != null and std.mem.indexOf(u8, l, " leave ") != null);
            if (after_status) final += 1 else live += 1;
        }
        try testing.expectEqual(2, final);
        try testing.expect(live >= 2 and live % 2 == 0);
    }
    // A move given with `also` is reported though outside the top.
    try t.clear();
    try t.send("go sim depth 1 candidates 5 top 1 iterations 20 also ex.BEIMOQS");
    t.engine.waitSearch();
    {
        var it = t.lines();
        var final: usize = 0;
        var saw_also = false;
        var after_status = false;
        while (it.next()) |l| {
            if (std.mem.startsWith(u8, l, "info sim status ")) after_status = true;
            if (!after_status or !std.mem.startsWith(u8, l, "info sim move ")) continue;
            final += 1;
            if (std.mem.startsWith(u8, l, "info sim move ex.BEIMOQS ")) saw_also = true;
        }
        try testing.expectEqual(2, final);
        try testing.expect(saw_also);
    }

    // An iteration cap, then a time limit, end it by themselves; a move
    // given is simmed with the best.
    try t.clear();
    try t.send("go sim depth 2 candidates 4 iterations 30 also ex.BEIMOQS");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info sim status iterations iters 150 rollouts 150 time ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " threads 2 nodes ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " rolloutms ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "iters 30 ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " ply1score ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " ply2bingo ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info sim move ex.BEIMOQS ") != null);
    try t.clear();
    try t.send("go sim depth 2 candidates 4 movetime 300");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info sim status movetime ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "bestmove ") != null);
    // After a search the engine takes commands again.
    try t.clear();
    try t.send("isready");
    try testing.expectEqualStrings("readyok\n", t.out.written());
}

test "go sim lastread: a sim deals from the read already made" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    const board = "15/14R/2P11E/2FA2HOLING2C/2UN6AI1PO/2IT4DEBT1OM/3I2ADOS3OM/3R1FLAX2NIDI/3EWE1HYENA2T/3DAW3SOYUZ1/4G8O1/1JIVE6SNUB/12UKE/13S1/15";
    var cmd: [400]u8 = undefined;
    const position = try std.fmt.bufPrint(&cmd, "position cgp {s} AEILNRT/ 285/316 0 -lex NWL20 -lm 12B.JIVE 36", .{board});
    try t.send(position);
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    // Nothing read yet.
    try t.clear();
    try t.send("go sim depth 1 candidates 2 iterations 2 lastread");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error no-read") != null);

    // A read not kept isn't dealt from.
    try t.send("go infer budget 20 iterations 10");
    t.engine.waitSearch();
    try t.send("go gen top 1");
    t.engine.waitSearch();
    try testing.expect(t.engine.last_read == null);
    try t.clear();
    try t.send("go sim depth 1 candidates 2 iterations 2 lastread");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error no-read") != null);

    try t.clear();
    try t.send("go infer budget 20 iterations 10 keep 1");
    t.engine.waitSearch();
    const out = t.out.written();
    const at = std.mem.indexOf(u8, out, "info infer leaves ") orelse return error.TestUnexpectedResult;
    var summary_buf: [256]u8 = undefined;
    const summary = summary_buf[0 .. std.mem.indexOfScalarPos(u8, out, at, '\n').? - at];
    @memcpy(summary, out[at..][0..summary.len]);
    // Another search, and the position again (as an app sends it before
    // each search), keep it.
    try t.send("go gen top 3");
    t.engine.waitSearch();
    try t.send(position);
    try t.clear();
    try t.send("go sim depth 1 candidates 2 iterations 2 lastread");
    t.engine.waitSearch();
    // The read's own summary line, not a new read's.
    const sim_out = t.out.written();
    try testing.expect(std.mem.indexOf(u8, sim_out, summary) != null);
    try testing.expectEqual(1, std.mem.count(u8, sim_out, "info infer leaves "));
    try testing.expect(std.mem.indexOf(u8, sim_out, "bestmove ") != null);
    // The sim answers for the read now.
    try t.clear();
    try t.send("result leaves top 1");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info infer leave ") != null);
    // A read is dealt from once.
    try t.clear();
    try t.send("go sim depth 1 candidates 2 iterations 2 lastread");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error no-read") != null);

    // At most one read kept: a new `go infer` lets the last one go, kept
    // or not.
    try t.send("go infer budget 20 iterations 10 keep 1");
    t.engine.waitSearch();
    try t.send("go infer budget 20 iterations 10 keep 1");
    t.engine.waitSearch();
    const kept = t.engine.last_read;
    try testing.expect(kept != null and kept == t.engine.finished);
    try t.send("go infer budget 20 iterations 10");
    t.engine.waitSearch();
    try testing.expect(t.engine.last_read == null);
    // A refused one too.
    try t.send("go infer budget 20 iterations 10 keep 1");
    t.engine.waitSearch();
    try t.send("go infer budget 0 keep 1");
    try testing.expect(t.engine.last_read == null);

    // A read of another position isn't dealt from.
    try t.send("go infer budget 20 iterations 10 keep 1");
    t.engine.waitSearch();
    try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s} AEILNRT/ 285/317 0 -lex NWL20 -lm 12B.JIVE 36", .{board}));
    try t.clear();
    try t.send("go sim depth 1 candidates 2 iterations 2 lastread");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error no-read other-position") != null);
    // And a new game drops it.
    try t.send(position);
    try t.send("go infer budget 20 iterations 10 keep 1");
    t.engine.waitSearch();
    try t.send("go gen top 1");
    t.engine.waitSearch();
    try testing.expect(t.engine.last_read != null);
    try t.send("siunewgame");
    try testing.expect(t.engine.last_read == null);
    try t.send(position);
    try t.clear();
    try t.send("go sim depth 1 candidates 2 iterations 2 lastread");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error no-read") != null);
}
