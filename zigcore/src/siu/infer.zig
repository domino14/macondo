//! `go infer` and `minisim`: inference reads (two-turn reads with
//! `carry`), running in the background, and the `result` queries of
//! their leaves.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const tiles = @import("../data/tiles.zig");
const Position = @import("../board/position.zig").Position;
const movegen = @import("../movegen/movegen.zig");
const Move = @import("../board/move.zig").Move;
const game_mod = @import("../game/game.zig");
const sim_mod = @import("../montecarlo/sim.zig");
const classic = @import("../montecarlo/classic.zig");
const infer_mod = @import("../rangefinder/infer.zig");
const carry_mod = @import("../rangefinder/carry.zig");

const threads_max = @import("engine.zig").threads_max;
const Error = @import("engine.zig").Error;
const Engine = @import("engine.zig").Engine;
const Background = @import("engine.zig").Background;
const fail = @import("params.zig").fail;
const Params = @import("params.zig").Params;
const writeLetters = @import("params.zig").writeLetters;
const positionTurn = @import("params.zig").positionTurn;
const rankedMoves = @import("params.zig").rankedMoves;
const writeKebab = @import("params.zig").writeKebab;
const writeSimLine = @import("sim.zig").writeSimLine;
const Search = @import("sim.zig").Search;
const TestEngine = @import("testing.zig").TestEngine;

/// `go infer`: what the opponent kept after the position's last move
/// (CGP lm, or the last of `position ... moves`), as a probability
/// over every leave they could have kept, then `bestmove none`.
pub fn goInfer(self: *Engine, p: *const Position, params: *Params, out: *Writer) Error!void {
    var opts: infer_mod.Options = .{ .threads = self.options.threads };
    var seed: u64 = 1;
    var trace = false;
    var keep = false;
    var top: usize = default_infer_leaves;
    var time_ms: u64 = 0;
    var budget_given = false;
    var carry: CarryOptions = .{};
    while (params.it.next()) |key| {
        if (std.mem.eql(u8, key, "tau") or std.mem.eql(u8, key, "taucap")) {
            const v = params.it.next() orelse return fail(out, "bad-go", key);
            const x = std.fmt.parseFloat(f64, v) catch return fail(out, "bad-go", key);
            if (!(x >= 0)) return fail(out, "bad-go", key);
            if (key.len == 3) opts.tau = x else opts.tau_cap = x;
        } else if (std.mem.eql(u8, key, "budget")) {
            opts.budget = try params.int(u32, 1, 1_000_000) orelse return fail(out, "bad-go", key);
            budget_given = true;
        } else if (std.mem.eql(u8, key, "seed")) {
            seed = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "iterations")) {
            opts.sim_iters = try params.int(u64, 1, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "plays")) {
            opts.mini_plays = try params.int(u32, 1, classic.max_plays - 1) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "plies")) {
            opts.mini_plies = try params.int(u32, 1, sim_mod.max_plies) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "rounds")) {
            opts.max_rounds = try params.int(u32, 0, 100) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "trace")) {
            trace = (try params.int(u32, 0, 1) orelse return fail(out, "bad-go", key)) == 1;
        } else if (std.mem.eql(u8, key, "keep")) {
            keep = (try params.int(u32, 0, 1) orelse return fail(out, "bad-go", key)) == 1;
        } else if (std.mem.eql(u8, key, "top")) {
            top = try params.int(usize, 1, std.math.maxInt(usize)) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "movetime")) {
            time_ms = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "threads")) {
            opts.threads = try params.int(usize, 1, threads_max) orelse return fail(out, "bad-go", key);
        } else if (carry.parse(key, params)) |ok| {
            if (!ok) {
                if (!try params.ignore(key, out)) return fail(out, "bad-go", key);
            }
        } else return fail(out, "bad-go", key);
    }
    // A time and no budget: as many mini-sims as fit in the time.
    if (!budget_given and time_ms > 0) {
        opts.budget = 0;
        opts.time_ms = time_ms;
    }
    const win_table = self.store.winTable(self.options.data_path) catch |err| return self.dataError(err, out);
    // Nothing to read: refused, before the search starts; but after a
    // pass or a phony taken back, a two-turn read holds the earlier
    // read over.
    const earlier: ?*const Position = if (self.earlier) |*e| e else null;
    infer_mod.check(p) catch |err| if (!(err == error.MoveNotSupported and carry.applies(earlier, p) and CarryOptions.holds(p))) {
        try out.writeAll("info string error cannot-infer ");
        try writeKebab(out, @errorName(err));
        return out.writeAll("\n");
    };
    try self.provenance(p, out);
    const search = try self.gpa.create(InferSearch);
    search.* = .{
        .engine = self,
        .dist = p.dist,
        .pos = p.*,
        .seed = game_mod.deriveSeed(seed, 0),
        .turn = positionTurn(p),
        .win_table = win_table,
        .opts = opts,
        .trace = trace,
        .top = top,
        .time_ms = time_ms,
        .started = std.Io.Clock.Timestamp.now(self.io, .awake),
        .earlier = if (carry.applies(earlier, p)) earlier.?.* else null,
        .carry = carry,
        .key = self.position_key,
        .keep = keep,
    };
    search.opts.stop = &search.bg.stop;
    self.startSearch(&search.bg, InferSearch.runBg);
}

pub fn writeInferSummary(res: *const infer_mod.Result, out: *Writer) Writer.Error!void {
    return writeInferSummaryAs("", res, out);
}

/// `info infer [read <which>] leaves ...`: a read's summary (`read
/// earlier` for a two-turn read's earlier read).
fn writeInferSummaryAs(which: []const u8, res: *const infer_mod.Result, out: *Writer) Writer.Error!void {
    try out.writeAll("info infer ");
    if (which.len > 0) try out.print("read {s} ", .{which});
    try out.print("leaves {d} kept {d} tau {d} sims {d} measured {d} enumerated {d} known {d}", .{ res.leaves.len, res.rack_length, res.tau, res.sims, res.measured, @intFromBool(res.enumerated), res.known });
    if (res.bits) |b| try out.print(" bits {d}", .{b});
    try out.writeAll("\n");
}

/// Debug: the inference's mini-sim on the position: the top plays by
/// static equity, simmed on one thread under the classic Stop99 rule
/// (checked every 64 iterations), reported as `go sim` reports.
pub fn miniSim(self: *Engine, args: []const u8, out: *Writer) Error!void {
    const p = &(self.position orelse return fail(out, "no-position", ""));
    var plies: u32 = 2;
    var iterations: u64 = 200;
    var num_plays: usize = 10;
    var seed: u64 = 1;
    var tokens = std.mem.tokenizeAny(u8, args, " \t\r");
    while (tokens.next()) |key| {
        const v = tokens.next() orelse return fail(out, "bad-minisim", key);
        const n = std.fmt.parseInt(u64, v, 10) catch return fail(out, "bad-minisim", key);
        if (std.mem.eql(u8, key, "plies") and n >= 1 and n <= sim_mod.max_plies) {
            plies = @intCast(n);
        } else if (std.mem.eql(u8, key, "iterations")) {
            iterations = n;
        } else if (std.mem.eql(u8, key, "plays") and n >= 1 and n <= classic.max_plays) {
            num_plays = @intCast(n);
        } else if (std.mem.eql(u8, key, "seed")) {
            seed = n;
        } else return fail(out, "bad-minisim", key);
    }
    if (p.racks[0].num_tiles > movegen.rack_tile_limit) return fail(out, "rack-too-big", "");
    const win_table = self.store.winTable(self.options.data_path) catch |err| return self.dataError(err, out);
    const ranked = try rankedMoves(self.gpa, p, num_plays);
    defer self.gpa.free(ranked);
    const moves = try self.gpa.alloc(Move, @min(num_plays, ranked.len));
    defer self.gpa.free(moves);
    for (moves, ranked[0..moves.len]) |*m, r| m.* = r.m;
    const game_seed = game_mod.deriveSeed(seed, 0);
    var g = game_mod.Game.fromPosition(p, game_seed) catch return fail(out, "bad-position", "");
    const sim = try sim_mod.Sim.create(self.gpa, &g, game_seed, 0, moves, plies, win_table, 1);
    defer sim.destroy();
    if (g.playing) try classic.run(sim, iterations, .{});
    const order = try self.gpa.alloc(*const sim_mod.Play, sim.plays.len);
    defer self.gpa.free(order);
    sim.ranked(order);
    for (order) |play| try writeSimLine(&.of(play), &p.racks[0], &p.board, p.dist, out);
    try out.writeAll("bestmove ");
    if (order.len > 0) try order[0].move.formatOn(&p.board, p.dist, out) else try out.writeAll("pass");
    try out.writeAll("\n");
}

/// `result leave <tiles> ...`, `result leaves [contains <tiles>] [top
/// <n>]` and `result leavetiles`, after `go infer` or a sim's read.
pub fn inferQuery(self: *Engine, fin: *Background, by_name: bool, by_tile: bool, it: *std.mem.TokenIterator(u8, .any), out: *Writer) Error!void {
    var dist: *const tiles.LetterDistribution = undefined;
    // The read, and its two-turn posterior when it carried.
    var res: ?*const infer_mod.Result = null;
    var carried: ?*const Carried = null;
    switch (fin.kind) {
        .infer => {
            const s: *InferSearch = @alignCast(@fieldParentPtr("bg", fin));
            dist = s.dist;
            if (s.result) |*r| res = r;
            if (s.carried) |*c| carried = c;
        },
        .sim => {
            const s: *Search = @alignCast(@fieldParentPtr("bg", fin));
            dist = s.dist;
            const r = if (s.reading) |*r| r else return fail(out, "no-result", "");
            if (r.result) |*x| res = x;
            if (r.carried) |*c| carried = c;
        },
        else => return fail(out, "no-result", ""),
    }
    if (res == null and carried == null) return fail(out, "no-result", "");
    const alpha = (res orelse &carried.?.earlier).alpha;
    var ranked = try InferRanking.of(self.gpa, res, carried);
    defer ranked.deinit(self.gpa);
    if (by_tile) {
        // Each tile's chance of being kept, and how many are expected.
        var present: [tiles.max_alphabet_size]f64 = @splat(0);
        var expected: [tiles.max_alphabet_size]f64 = @splat(0);
        for (ranked.leaves, 0..) |*l, i| {
            const p = ranked.prob(i);
            var last: ?tiles.MachineLetter = null;
            for (l.slice()) |t| {
                expected[t] += p;
                if (last != t) present[t] += p;
                last = t;
            }
        }
        for (present[0..alpha], expected[0..alpha], 0..) |p, e, t| {
            if (p <= 0) continue;
            try out.print("info infer leavetile {s} prob {d} expected {d}\n", .{ dist.letter(@intCast(t), false), p, e });
        }
        return;
    }
    if (by_name) {
        var any = false;
        while (it.next()) |text| {
            const leave = parseLeave(dist, text) orelse return fail(out, "bad-tiles", text);
            try ranked.writeLookup(leave.slice(), dist, out);
            any = true;
        }
        if (!any) return fail(out, "bad-result", "tiles");
        return;
    }
    var want: ?infer_mod.Leave = null;
    var top: usize = default_infer_leaves;
    while (it.next()) |key| {
        if (std.mem.eql(u8, key, "contains")) {
            const text = it.next() orelse return fail(out, "bad-result", key);
            want = parseLeave(dist, text) orelse return fail(out, "bad-tiles", text);
        } else if (std.mem.eql(u8, key, "top")) {
            const text = it.next() orelse return fail(out, "bad-result", key);
            top = std.fmt.parseInt(usize, text, 10) catch return fail(out, "bad-result", text);
        } else return fail(out, "bad-result", key);
    }
    var matched: usize = 0;
    var mass: f64 = 0;
    for (ranked.order) |i| {
        const l = &ranked.leaves[i];
        if (want) |w| if (!containsTiles(l.slice(), w.slice())) continue;
        if (matched < top) try ranked.writeLeave(i, dist, out);
        matched += 1;
        mass += ranked.prob(i);
    }
    try out.print("info infer matched {d} prob {d}\n", .{ matched, mass });
}

/// A read's settings past its budget (infer.Options), for the searches
/// that read first: `infertau <x>` pins its temperature (0, the default,
/// by the tiles in the bag), `infertaucap <x>` caps it (0 for no cap;
/// 0.1 by default), `inferiterations <n>` a mini-sim's iterations (200),
/// `inferplays <n>` its plays (10), `inferplies <n>` its plies (2),
/// `inferrounds <n>` the refinement rounds (6).
/// Null if `key` is none of these, false if its value is bad.
pub fn readOption(params: *Params, key: []const u8, o: *infer_mod.Options) Error!?bool {
    if (std.mem.eql(u8, key, "infertau") or std.mem.eql(u8, key, "infertaucap")) {
        const v = params.it.next() orelse return false;
        const x = std.fmt.parseFloat(f64, v) catch return false;
        if (!(x >= 0) or std.math.isInf(x)) return false;
        if (key.len == "infertau".len) o.tau = x else o.tau_cap = x;
    } else if (std.mem.eql(u8, key, "inferiterations")) {
        o.sim_iters = try params.int(u64, 1, std.math.maxInt(u64)) orelse return false;
    } else if (std.mem.eql(u8, key, "inferplays")) {
        o.mini_plays = try params.int(u32, 1, classic.max_plays - 1) orelse return false;
    } else if (std.mem.eql(u8, key, "inferplies")) {
        o.mini_plies = try params.int(u32, 1, sim_mod.max_plies) orelse return false;
    } else if (std.mem.eql(u8, key, "inferrounds")) {
        o.max_rounds = try params.int(u32, 0, 100) orelse return false;
    } else return null;
    return true;
}

/// `go infer` running in the background, stopped by `stop` or after
/// `time_ms` (between batches of mini-sims).
pub const InferSearch = struct {
    bg: Background = .{ .destroy = destroyBg, .kind = .infer },
    engine: *Engine,
    dist: *const tiles.LetterDistribution,
    /// The position read (the inference reads it as it goes).
    pos: Position,
    seed: [32]u8,
    turn: u64,
    win_table: *const sim_mod.WinTable,
    opts: infer_mod.Options,
    trace: bool,
    top: usize,
    time_ms: u64,
    started: std.Io.Clock.Timestamp,
    timed_out: bool = false,
    computed: std.Io.Event = .unset,
    result: ?infer_mod.Result = null,
    err: ?anyerror = null,
    /// A two-turn read (`carry`): the earlier position, when the read
    /// carries from it, and what it carried.
    earlier: ?Position = null,
    carry: CarryOptions = .{},
    carried: ?Carried = null,
    /// The position read (Engine.position_key), and whether the read is
    /// kept once done (`keep 1`, for `go sim lastread`).
    key: u64 = 0,
    keep: bool = false,

    fn destroyBg(bg: *Background) void {
        const s: *InferSearch = @alignCast(@fieldParentPtr("bg", bg));
        const gpa = s.engine.gpa;
        if (s.result) |*r| r.deinit(gpa);
        if (s.carried) |*c| c.deinit(gpa);
        gpa.destroy(s);
    }

    fn runBg(bg: *Background) void {
        const s: *InferSearch = @alignCast(@fieldParentPtr("bg", bg));
        const io = s.engine.io;
        var computing = io.concurrent(compute, .{s}) catch null;
        if (computing == null) compute(s);
        while (!s.computed.isSet()) {
            var timeout: std.Io.Timeout = .none;
            if (s.time_ms > 0) {
                const left = @as(i64, @intCast(s.time_ms)) - s.started.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.toMilliseconds();
                if (left <= 0) {
                    // (`requested` is set first by a `stop`.)
                    if (!s.bg.requested.load(.seq_cst)) s.timed_out = true;
                    s.bg.stop.store(true, .monotonic);
                } else timeout = .{ .duration = .{ .raw = .fromMilliseconds(left), .clock = .awake } };
            }
            if (s.bg.stop.load(.monotonic)) break;
            s.computed.waitTimeout(io, timeout) catch {};
        }
        if (computing) |*f| f.await(io);
        s.writeResult();
    }

    fn compute(s: *InferSearch) void {
        defer s.computed.set(s.engine.io);
        const gpa = s.engine.gpa;
        // After a pass or a phony taken back, only the earlier read.
        const held = s.earlier != null and CarryOptions.holds(&s.pos);
        var opts = s.opts;
        // A read given a time shares it with the earlier read.
        if (s.earlier != null and !held and opts.budget == 0 and opts.time_ms > 0) opts.time_ms = @max(opts.time_ms / 2, 1);
        if (!held) s.result = infer_mod.infer(gpa, s.engine.io, &s.pos, s.seed, s.turn, s.win_table, opts) catch |err| {
            s.err = err;
            return;
        };
        if (s.earlier) |*e| {
            s.carried = carryRead(gpa, s.engine.io, e, &s.pos, if (s.result) |*r| r else null, s.seed, s.win_table, opts, s.carry.power) catch |err| {
                s.err = err;
                return;
            };
            if (held and s.carried == null) s.err = error.NothingToCarry;
        }
    }

    fn writeResult(s: *InferSearch) void {
        const e = s.engine;
        e.out_mutex.lockUncancelable(e.io);
        defer e.out_mutex.unlock(e.io);
        defer s.bg.done.store(true, .release);
        const out = e.out;
        defer out.flush() catch {};
        s.write(out) catch {};
    }

    fn write(s: *InferSearch, out: *Writer) Writer.Error!void {
        const carried: ?*const Carried = if (s.carried) |*c| c else null;
        const res: ?*const infer_mod.Result = if (s.result) |*r| r else if (carried == null) {
            if (s.err.? == error.Stopped) {
                try out.print("info infer status {s}\n", .{if (s.timed_out) "movetime" else "stopped"});
            } else {
                try out.writeAll("info string error infer-failed ");
                try writeKebab(out, @errorName(s.err.?));
                try out.writeAll("\n");
            }
            return out.writeAll("bestmove none\n");
        } else null;
        if (res) |r| {
            if (s.trace) {
                for (r.draws) |*d| {
                    try out.print("info infer draw round {d} leave ", .{d.round});
                    try writeLetters(d.leave.slice(), s.dist, out);
                    try out.print(" likelihood {d}\n", .{d.likelihood});
                }
            }
            // Stopped short: the read from what was measured.
            if (r.stopped) try out.print("info infer status {s}\n", .{if (s.timed_out) "movetime" else "stopped"});
            try writeInferSummary(r, out);
        } else if (carried.?.earlier.stopped) try out.print("info infer status {s}\n", .{if (s.timed_out) "movetime" else "stopped"});
        if (carried) |c| try c.write(s.carry.power, out);
        // The most likely first (equal weights in Macondo's order), as many
        // as `top` asks for: the two-turn read's when it carried.
        var ranked = InferRanking.of(s.engine.gpa, res, carried) catch return out.writeAll("info string error out-of-memory\nbestmove none\n");
        defer ranked.deinit(s.engine.gpa);
        for (ranked.order[0..@min(s.top, ranked.order.len)]) |i| try ranked.writeLeave(i, s.dist, out);
        try out.writeAll("bestmove none\n");
    }
};

/// `carry <power>` and `carrybag <n>`: two-turn reads, from the position
/// `position ... earlier` gave (Macondo's MACONDO_CARRY_POWER and
/// MACONDO_CARRY_MINBAG; autoplay's `carry`).
pub const CarryOptions = struct {
    power: f64 = 0,
    min_bag: i32 = 0,

    /// Reads `carry` or `carrybag`'s value; false for any other key.
    pub fn parse(co: *CarryOptions, key: []const u8, params: *Params) ?bool {
        if (std.mem.eql(u8, key, "carry")) {
            co.power = params.float(0, 100) orelse return null;
        } else if (std.mem.eql(u8, key, "carrybag")) {
            const v = params.it.next() orelse return null;
            co.min_bag = std.fmt.parseInt(i32, v, 10) catch return null;
        } else return false;
        return true;
    }

    /// Whether a read at `p` carries from `earlier`: a power, an earlier
    /// position, and at least `carrybag` tiles in the bag.
    pub fn applies(co: CarryOptions, earlier: ?*const Position, p: *const Position) bool {
        return co.power > 0 and earlier != null and p.tilesInBag() >= co.min_bag;
    }

    /// Whether the opponent's last move at `p` left the rack they held
    /// after the earlier play (a pass, or a phony taken back): the earlier
    /// read is held over.
    pub fn holds(p: *const Position) bool {
        const lm = p.last_move orelse return false;
        return lm.move.kind == .pass or lm.phony;
    }
};

/// A two-turn read: the posterior dealt from and listed, and the earlier
/// read it came from.
pub const Carried = struct {
    /// This turn's read reweighted by the earlier one (its leaves, in its
    /// order), or with `held` the earlier read held over (its leaves, with
    /// the tiles known since).
    leaves: []infer_mod.Leave,
    held: bool,
    earlier: infer_mod.Result,

    pub fn deinit(c: *Carried, gpa: Allocator) void {
        gpa.free(c.leaves);
        c.earlier.deinit(gpa);
    }

    /// `info infer earlier ...` (the earlier read's summary) and `info
    /// infer carry power <p> held <0|1> leaves <n>`.
    pub fn write(c: *const Carried, power: f64, out: *Writer) Writer.Error!void {
        try writeInferSummaryAs("earlier", &c.earlier, out);
        try out.print("info infer-carry power {d} held {d} leaves {d}\n", .{ power, @intFromBool(c.held), c.leaves.len });
    }
};

/// Reads `earlier` (the opponent's play before their last) with `opts`,
/// and reweights `cur`, this turn's read, by it (rangefinder/carry.zig);
/// with no read this turn because the opponent passed or a phony of
/// theirs was taken back, holds the earlier read over to the rack they
/// hold now. Null when there is nothing to carry: the earlier read or
/// this turn's failed, or no leave of the earlier read fits.
pub fn carryRead(gpa: Allocator, io: ?std.Io, earlier: *const Position, p: *const Position, cur: ?*const infer_mod.Result, seed: [32]u8, win_table: *const sim_mod.WinTable, opts: infer_mod.Options, power: f64) Allocator.Error!?Carried {
    if (cur == null and !CarryOptions.holds(p)) return null;
    var prev = infer_mod.infer(gpa, io, earlier, seed, positionTurn(earlier), win_table, opts) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    errdefer prev.deinit(gpa);
    const leaves = if (cur) |c| try carry_mod.carry(gpa, c, &prev, power) else blk: {
        const unseen = p.unseenRack(0);
        var known: [movegen.rack_tile_limit]tiles.MachineLetter = undefined;
        const n_known = p.racks[1].tiles(&known);
        break :blk try carry_mod.held(gpa, &prev, unseen.counts[0..p.dist.size], @min(movegen.rack_tile_limit, unseen.num_tiles), known[0..n_known], power);
    };
    const l = leaves orelse {
        prev.deinit(gpa);
        return null;
    };
    return .{ .leaves = l, .held = cur == null, .earlier = prev };
}

/// An inference's leaves, most likely first (equal weights in Macondo's
/// order), for its leave lines: a read's, or a two-turn read's posterior
/// (`leaves`), with `res` the read whose leaves they are, reweighted, or
/// null for an earlier read held over (its lines say `held`).
const InferRanking = struct {
    leaves: []const infer_mod.Leave,
    res: ?*const infer_mod.Result,
    /// Indices into leaves, most likely first.
    order: []u32,
    /// Each leave's rank, from 1, by index.
    rank: []u32,
    total: f64,

    fn init(gpa: Allocator, leaves: []const infer_mod.Leave, res: ?*const infer_mod.Result) Allocator.Error!InferRanking {
        const order = try gpa.alloc(u32, leaves.len);
        errdefer gpa.free(order);
        const rank = try gpa.alloc(u32, leaves.len);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        std.mem.sort(u32, order, leaves, struct {
            fn before(ls: []const infer_mod.Leave, a: u32, b: u32) bool {
                return ls[a].weight > ls[b].weight;
            }
        }.before);
        for (order, 0..) |i, r| rank[i] = @intCast(r + 1);
        var total: f64 = 0;
        for (leaves) |*l| total += l.weight;
        return .{ .leaves = leaves, .res = res, .order = order, .rank = rank, .total = total };
    }

    /// The ranking of a read, or of its carried posterior when it has one.
    fn of(gpa: Allocator, res: ?*const infer_mod.Result, carried: ?*const Carried) Allocator.Error!InferRanking {
        if (carried) |c| return init(gpa, c.leaves, if (c.held) null else res);
        return init(gpa, res.?.leaves, res);
    }

    fn deinit(self: *InferRanking, gpa: Allocator) void {
        gpa.free(self.order);
        gpa.free(self.rank);
    }

    fn prob(self: *const InferRanking, i: usize) f64 {
        return if (self.total > 0) self.leaves[i].weight / self.total else 0;
    }

    /// `info infer leave <tiles> prob <p> weight <w> rank <r> prior <x>
    /// likelihood <y>` and where the weight came from: `measured <n>`
    /// (mini-sims of it), `imputed 1`, `valued 1` (an exchange's) or `known
    /// 1`. An earlier read held over has only `held 1` after the rank.
    fn writeLeave(self: *const InferRanking, i: usize, dist: *const tiles.LetterDistribution, out: *Writer) Writer.Error!void {
        const l = &self.leaves[i];
        try out.writeAll("info infer leave ");
        try writeLetters(l.slice(), dist, out);
        try out.print(" prob {d} weight {d} rank {d}", .{ self.prob(i), l.weight, self.rank[i] });
        const res = self.res orelse return out.writeAll(" held 1\n");
        const in = res.info[i];
        try out.print(" prior {d} likelihood {d} {t}", .{ in.prior, in.likelihood, in.source });
        if (in.source == .measured) try out.print(" {d}", .{in.count}) else try out.writeAll(" 1");
        try out.writeAll("\n");
    }

    /// The line for any leave: as listed, or why it isn't (`excluded
    /// ruled-out` or `negligible`, with what was measured, or `excluded
    /// impossible`).
    fn writeLookup(self: *const InferRanking, leave: []const tiles.MachineLetter, dist: *const tiles.LetterDistribution, out: *Writer) Writer.Error!void {
        const res = self.res orelse {
            // Held over: listed or not.
            for (self.leaves, 0..) |*l, i| {
                if (std.mem.eql(tiles.MachineLetter, l.slice(), leave)) return self.writeLeave(i, dist, out);
            }
            try out.writeAll("info infer leave ");
            try writeLetters(leave, dist, out);
            return out.writeAll(" excluded unlisted held 1\n");
        };
        switch (res.lookup(leave)) {
            .listed => |i| return self.writeLeave(i, dist, out),
            .dropped => |m| {
                try out.writeAll("info infer leave ");
                try writeLetters(leave, dist, out);
                try out.print(" excluded {s} prior {d} likelihood {d} measured {d}\n", .{ if (m.likelihood > 0) "negligible" else "ruled-out", res.prior(leave) orelse 0, m.likelihood, m.count });
            },
            .negligible => |p| {
                try out.writeAll("info infer leave ");
                try writeLetters(leave, dist, out);
                try out.print(" excluded negligible prior {d} imputed 1\n", .{p});
            },
            .impossible => {
                try out.writeAll("info infer leave ");
                try writeLetters(leave, dist, out);
                try out.writeAll(" excluded impossible\n");
            },
        }
    }
};

/// How many of the leaves an inference read `go infer` lists by default.
const default_infer_leaves = 100;

/// A leave as written (`?` for a blank), sorted; null for letters not in
/// the distribution, a blank's letter, or more than a rack's tiles.
fn parseLeave(ld: *const tiles.LetterDistribution, text: []const u8) ?infer_mod.Leave {
    var l: infer_mod.Leave = .{};
    const n = ld.toMachineLetters(text, &l.tiles) catch return null;
    if (n == 0) return null;
    for (l.tiles[0..n]) |t| if (tiles.isBlanked(t)) return null;
    l.len = @intCast(n);
    std.mem.sort(tiles.MachineLetter, l.tiles[0..n], {}, std.sort.asc(tiles.MachineLetter));
    return l;
}

/// Whether sorted `leave` holds every tile of sorted `want`.
fn containsTiles(leave: []const tiles.MachineLetter, want: []const tiles.MachineLetter) bool {
    var i: usize = 0;
    for (want) |t| {
        while (i < leave.len and leave[i] < t) i += 1;
        if (i == leave.len or leave[i] != t) return false;
        i += 1;
    }
    return true;
}

// Tests ----------------------------------------------------------------------

const testing = std.testing;

test "go infer: the bag is the tiles unseen less the opponent's rack, known or not" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // The temperature follows the bag (13 tiles here), and one tile known
    // on the opponent's rack doesn't put the other six in it.
    const board = "15/14R/2P11E/2FA2HOLING2C/2UN6AI1PO/2IT4DEBT1OM/3I2ADOS3OM/3R1FLAX2NIDI/3EWE1HYENA2T/3DAW3SOYUZ1/4G8O1/1JIVE6SNUB/12UKE/13S1/15";
    var taus: [2][]const u8 = undefined;
    var bufs: [2][64]u8 = undefined;
    for ([_][]const u8{ "", "E" }, 0..) |opp, i| {
        try t.clear();
        var cmd: [400]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s} AEILNRT/{s} 285/316 0 -lex NWL20 -lm 12B.JIVE 36", .{ board, opp }));
        if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
        try t.send("go infer budget 1 taucap 0");
        t.engine.waitSearch();
        const out = t.out.written();
        const at = std.mem.indexOf(u8, out, " tau ") orelse return error.TestUnexpectedResult;
        const tau = std.mem.sliceTo(out[at + 5 ..], ' ');
        @memcpy(bufs[i][0..tau.len], tau);
        taus[i] = bufs[i][0..tau.len];
    }
    try testing.expectEqualStrings(taus[0], taus[1]);
    // The known tile is in the read's every leave.
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " known 1 bits ") != null);

    // Nothing to read: the opponent's whole rack known, or more of it
    // known than they kept.
    for ([_][2][]const u8{ .{ "ACEEGOQ", "rack-known" }, .{ "EERR", "known-not-kept" } }) |c| {
        try t.clear();
        var cmd: [400]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s} AEILNRT/{s} 285/316 0 -lex NWL20 -lm 12B.JIVE 36", .{ board, c[0] }));
        try t.send("go infer");
        var want: [64]u8 = undefined;
        try testing.expectEqualStrings(try std.fmt.bufPrint(&want, "info string error cannot-infer {s}\n", .{c[1]}), t.out.written());
    }
}

test "go infer, go sim: two-turn reads from position ... earlier" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // The opponent played 12B.JIVE; we 13E.RATLINE; then they played
    // H12.C(L)OG, or passed.
    const x = "15/14R/2P11E/2FA2HOLING2C/2UN6AI1PO/2IT4DEBT1OM/3I2ADOS3OM/3R1FLAX2NIDI/3EWE1HYENA2T/3DAW3SOYUZ1/4G8O1/1JIVE6SNUB/12UKE/13S1/15 AEILNRT/ 285/316 0 -lex NWL20 -lm 12B.JIVE 36";
    var cmd: [1200]u8 = undefined;
    try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s}", .{x}));
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    const read = "go infer budget 40 iterations 10 top 1";
    // The earlier read on its own.
    try t.clear();
    try t.send(read);
    t.engine.waitSearch();
    // The summary after `info infer `.
    const at = std.mem.indexOf(u8, t.out.written(), "info infer leaves ") orelse return error.TestUnexpectedResult;
    var alone_buf: [256]u8 = undefined;
    const alone_line = std.mem.sliceTo(t.out.written()[at + "info infer ".len ..], '\n');
    const alone = alone_buf[0..alone_line.len];
    @memcpy(alone, alone_line);

    // After their play: the read reweighted by the earlier one, which is
    // the read above.
    try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s} moves 13E.RATLINE H12.C(L)OG rack.EELRTTV earlier {s}", .{ x, x }));
    try t.clear();
    try t.send(read);
    t.engine.waitSearch();
    var plain_buf: [256]u8 = undefined;
    const plain_at = std.mem.indexOf(u8, t.out.written(), "info infer leave ") orelse return error.TestUnexpectedResult;
    const plain_line = std.mem.sliceTo(t.out.written()[plain_at..], '\n');
    const plain = plain_buf[0..plain_line.len];
    @memcpy(plain, plain_line);
    try t.clear();
    try t.send(read ++ " carry 1");
    t.engine.waitSearch();
    var out = t.out.written();
    try testing.expect(std.mem.indexOf(u8, out, "info infer leaves ") != null);
    var want: [300]u8 = undefined;
    try testing.expect(std.mem.indexOf(u8, out, try std.fmt.bufPrint(&want, "info infer read earlier {s}\n", .{alone})) != null);
    try testing.expect(std.mem.indexOf(u8, out, "info infer-carry power 1 held 0 leaves ") != null);
    const carried_at = std.mem.indexOf(u8, out, "info infer leave ") orelse return error.TestUnexpectedResult;
    try testing.expect(!std.mem.eql(u8, std.mem.sliceTo(out[carried_at..], '\n'), plain));
    // The queries answer from it.
    try t.clear();
    try t.send("result leavetiles");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info infer leavetile ") != null);
    // Too few tiles in the bag for `carrybag`: the read alone.
    try t.clear();
    try t.send(read ++ " carry 1 carrybag 50");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info infer-carry ") == null);

    // After a pass: nothing to read, but the earlier read held over.
    try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s} moves 13E.RATLINE pass rack.EELRTTV earlier {s}", .{ x, x }));
    try t.clear();
    try t.send(read);
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "cannot-infer move-not-supported") != null);
    try t.clear();
    try t.send(read ++ " carry 1");
    t.engine.waitSearch();
    out = t.out.written();
    try testing.expect(std.mem.indexOf(u8, out, "info infer-carry power 1 held 1 leaves ") != null);
    try testing.expect(std.mem.indexOf(u8, out, " held 1\n") != null);
    try t.clear();
    try t.send("result leaves contains A top 1");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info infer matched ") != null);
    // A sim deals from it.
    try t.clear();
    try t.send("go sim depth 1 candidates 2 iterations 4 inferbudget 40 inferiterations 10 carry 1");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info infer-carry power 1 held 1 ") != null);

    // The earlier position must say the play it read.
    try t.clear();
    try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s} earlier {s}", .{ x, x[0..std.mem.indexOf(u8, x, " -lm").?] }));
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "earlier-without-last-move") != null);
}

test "go infer and go sim: a read given a time and no budget" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    const board = "15/14R/2P11E/2FA2HOLING2C/2UN6AI1PO/2IT4DEBT1OM/3I2ADOS3OM/3R1FLAX2NIDI/3EWE1HYENA2T/3DAW3SOYUZ1/4G8O1/1JIVE6SNUB/12UKE/13S1/15";
    var cmd: [400]u8 = undefined;
    try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s} AEILNRT/ 285/316 0 -lex NWL20 -lm 12B.JIVE 36", .{board}));
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    // A budget decides however long the time.
    try t.clear();
    try t.send("go infer budget 7 iterations 10 movetime 600000");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " sims 7 ") != null);
    // A time alone: as many as fit in it (here, not the default 200), and
    // it ends about then.
    try t.clear();
    const start = std.Io.Clock.Timestamp.now(testing.io, .awake);
    try t.send("go infer iterations 10 movetime 1500");
    t.engine.waitSearch();
    const ms = start.durationTo(std.Io.Clock.Timestamp.now(testing.io, .awake)).raw.toMilliseconds();
    const out = t.out.written();
    const at = std.mem.indexOf(u8, out, " sims ") orelse return error.TestUnexpectedResult;
    const sims = try std.fmt.parseInt(u32, std.mem.sliceTo(out[at + 6 ..], ' '), 10);
    try testing.expect(sims > 0 and sims != 200);
    try testing.expect(ms < 1500 + 1000);
    // In a sim, `infertime` alone reads first.
    try t.clear();
    try t.send("go sim depth 1 candidates 2 iterations 2 infertime 1000 inferiterations 10");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info infer leaves ") != null);
    // A read with more to do than the sim's own time holds gets half of
    // it, and the sim the rest: every play has rollouts.
    for ([_][]const u8{ "inferbudget 1000000", "infertime 600000", "inferbudget 1000000 infertime 600000" }) |args| {
        try t.clear();
        var buf: [160]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&buf, "go sim depth 1 candidates 2 stopcondition 99 movetime 2000 inferiterations 10 {s}", .{args}));
        t.engine.waitSearch();
        const w = t.out.written();
        try testing.expect(std.mem.indexOf(u8, w, "info infer leaves ") != null);
        try testing.expect(std.mem.indexOf(u8, w, "info sim move ") != null);
        try testing.expect(std.mem.indexOf(u8, w, " iters 0") == null);
    }
    // A read in a sim, given what `go infer` was, reads the same.
    var lines: [2][1024]u8 = undefined;
    var reads: [2][]const u8 = undefined;
    for ([_][]const u8{
        "infer seed 1 budget 60 iterations 20 plays 4 plies 1 rounds 2",
        "sim seed 1 depth 1 candidates 2 iterations 2 inferbudget 60 inferiterations 20 inferplays 4 inferplies 1 inferrounds 2",
    }, 0..) |args, i| {
        try t.clear();
        var buf: [200]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&buf, "go {s}", .{args}));
        t.engine.waitSearch();
        const line = summaryLine(t.out.written());
        @memcpy(lines[i][0..line.len], line);
        reads[i] = lines[i][0..line.len];
    }
    try testing.expect(reads[0].len > 0);
    try testing.expectEqualStrings(reads[0], reads[1]);
    for ([_][]const u8{ "inferplays 0", "inferplies 0", "inferrounds 101" }) |args| {
        try t.clear();
        var buf: [128]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&buf, "go sim depth 1 inferbudget 10 {s}", .{args}));
        try testing.expect(std.mem.indexOf(u8, t.out.written(), "bad-go") != null);
    }
    // `inferbudget 0`: no read, whatever else asks for one.
    for ([_][]const u8{ "inferbudget 0", "useinference inferbudget 0", "inferbudget 0 infertime 1000" }) |args| {
        try t.clear();
        var buf: [128]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&buf, "go sim depth 1 candidates 2 iterations 2 {s}", .{args}));
        t.engine.waitSearch();
        const w = t.out.written();
        try testing.expect(std.mem.indexOf(u8, w, "bestmove ") != null);
        try testing.expect(std.mem.indexOf(u8, w, "info infer") == null);
    }
}

test "go infer: a phony's tiles stay known until played" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // They phony BAILI (taken back: five of their tiles now known, from
    // the phony alone), we pass, they play BI: they still hold A, I and L,
    // and every leave the read weighs holds them, the read only over its
    // two other tiles.
    const empty = "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15";
    var cmd: [400]u8 = undefined;
    try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s} / 0/0 0 -lex NWL23 moves phony.8D.BAILI pass 8G.BI", .{empty}));
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("go infer budget 30 iterations 20");
    t.engine.waitSearch();
    std.debug.print("\nafter phony.8D.BAILI pass 8G.BI:\n{s}", .{summaryLine(t.out.written())});
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " kept 5 ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " known 3 ") != null);
    try expectLeaveTiles(&t, &.{ .{ 'A', 1 }, .{ 'I', 1 }, .{ 'L', 1 } });

    // We pass again, they play LI over the B (LIB): only the A is still
    // known, and every leave holds it.
    try t.clear();
    try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s} / 0/0 0 -lex NWL23 moves phony.8D.BAILI pass 8G.BI pass G6.LI(B)", .{empty}));
    try t.send("go infer budget 30 iterations 20");
    t.engine.waitSearch();
    std.debug.print("after phony.8D.BAILI pass 8G.BI pass G6.LI(B):\n{s}", .{summaryLine(t.out.written())});
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " known 1 ") != null);
    try expectLeaveTiles(&t, &.{.{ 'A', 1 }});
}

/// The read's summary line in `out`, with its newline.
fn summaryLine(out: []const u8) []const u8 {
    const at = std.mem.indexOf(u8, out, "info infer leaves ") orelse return "";
    const end = std.mem.indexOfScalarPos(u8, out, at, '\n') orelse out.len;
    return out[at..@min(out.len, end + 1)];
}

/// Prints `result leavetiles` and checks that each tile `want` names is
/// kept at least as often as it says.
fn expectLeaveTiles(t: *TestEngine, want: []const struct { u8, f64 }) !void {
    try t.clear();
    try t.send("result leavetiles");
    const out = t.out.written();
    std.debug.print("{s}", .{out});
    for (want) |w| {
        var key: [32]u8 = undefined;
        const k = try std.fmt.bufPrint(&key, "leavetile {c} prob ", .{w[0]});
        const at = std.mem.indexOf(u8, out, k) orelse return error.TestUnexpectedResult;
        const prob = try std.fmt.parseFloat(f64, std.mem.sliceTo(out[at + k.len ..], ' '));
        try testing.expect(prob >= w[1] - 1e-9);
    }
}

test "go infer runs in the background: a read, stop and movetime" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // The opponent opened with ZA: what did they keep?
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 -lex NWL20 moves 8H.ZA");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("go infer budget 20 top 3");
    t.engine.waitSearch();
    var lines = t.lines();
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info infer leaves "));
    for (0..3) |_| try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info infer leave "));
    try testing.expectEqualStrings("bestmove none", TestEngine.nextLine(&lines));

    // The whole budget takes seconds: stop, and a time limit, end it.
    try t.clear();
    try t.send("go infer");
    try testing.expect(t.engine.search != null);
    try t.send("isready");
    try t.send("stop");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "readyok\n") != null);
    // Stopped short, the read is from what was measured.
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info infer status stopped\ninfo infer leaves ") != null);
    try testing.expect(std.mem.endsWith(u8, t.out.written(), "bestmove none\n"));
    try t.clear();
    try t.send("go infer movetime 100");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info infer status movetime\ninfo infer leaves ") != null);
    try testing.expect(std.mem.endsWith(u8, t.out.written(), "bestmove none\n"));

    // Nothing to read: refused.
    try t.clear();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 -lex NWL20");
    try t.send("go infer");
    try testing.expectEqualStrings("info string error cannot-infer no-last-move\n", t.out.written());
}

test "a sim's read: its temperature pinned or capped, a mini-sim's iterations" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 /AEINRST 0/0 0 -lex NWL20 moves 8H.ZA");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    const cases = [_]struct { args: []const u8, tau: []const u8 }{
        // By the bag (93 tiles), its schedule's 0.021...
        .{ .args = "", .tau = " tau 0.021" },
        .{ .args = " infertau 0.3 infertaucap 0", .tau = " tau 0.3 " },
        .{ .args = " infertau 0.3", .tau = " tau 0.1 " },
        .{ .args = " infertaucap 0.01 inferiterations 20", .tau = " tau 0.01 " },
    };
    for (cases) |c| {
        try t.clear();
        var buf: [160]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&buf, "go sim inferbudget 8{s} candidates 2 iterations 4 depth 1 seed 1", .{c.args}));
        t.engine.waitSearch();
        const w = t.out.written();
        const at = std.mem.indexOf(u8, w, "info infer leaves ") orelse return error.TestUnexpectedResult;
        const line = w[at .. std.mem.indexOfScalarPos(u8, w, at, '\n') orelse w.len];
        if (std.mem.indexOf(u8, line, c.tau) == null) {
            std.debug.print("{s}: {s}\n", .{ c.args, line });
            return error.TestUnexpectedResult;
        }
    }
    try t.clear();
    try t.send("go sim inferbudget 8 infertau -1");
    try t.send("autoplayer 1 A auto inferbudget 8 inferiterations 0");
    try t.send("autoplayer 1 A auto inferbudget 8 infertau 0.05 infertaucap 0.2 inferiterations 50");
    // Two-turn reads: a power and the least bag.
    try t.send("autoplayer 1 A auto inferbudget 8 carry 0.5 carrybag 20");
    try t.send("autoplayer 1 A auto carry -1");
    try t.send("autoplayer 1 A auto carrybag x");
    var lines = t.lines();
    try testing.expectEqualStrings("info string error bad-go infertau", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplayer inferiterations", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplayer carry", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplayer carrybag", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("", TestEngine.nextLine(&lines));
}
