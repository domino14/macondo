//! `go peg`: the pre-endgame search running in the background, and its
//! explanations.

const std = @import("std");
const Writer = std.Io.Writer;
const tiles = @import("../data/tiles.zig");
const board_mod = @import("../board/board.zig");
const Position = @import("../board/position.zig").Position;
const movegen = @import("../movegen/movegen.zig");
const Move = @import("../board/move.zig").Move;
const endgame = @import("../endgame/endgame.zig");
const peg = @import("../preendgame/peg.zig");

const threads_max = @import("engine.zig").threads_max;
const Error = @import("engine.zig").Error;
const Engine = @import("engine.zig").Engine;
const Background = @import("engine.zig").Background;
const fail = @import("params.zig").fail;
const Params = @import("params.zig").Params;
const Line = @import("params.zig").Line;
const moveOn = @import("params.zig").moveOn;
const writeRack = @import("params.zig").writeRack;
const writeDraw = @import("params.zig").writeDraw;
const isAlso = @import("params.zig").isAlso;
const placedPlay = @import("params.zig").placedPlay;
const writeKebab = @import("params.zig").writeKebab;
const TestEngine = @import("testing.zig").TestEngine;

/// `go peg`: every play of the player on turn valued by the endgames
/// it leads to for each ordering of the unseen tiles (see
/// preendgame/peg.zig and SIU.md), in the background. The opponent's
/// tiles in the CGP are known to be on their rack.
pub fn goPeg(self: *Engine, p: *const Position, params: *Params, out: *Writer) Error!void {
    const gpa = self.gpa;
    var opts: peg.Options = .{ .threads = self.options.threads };
    var only: std.ArrayList([]const u8) = .empty;
    defer only.deinit(gpa);
    var also: std.ArrayList([]const u8) = .empty;
    defer also.deinit(gpa);
    var outcomes = false;
    var max_plays: usize = std.math.maxInt(usize);
    var time_ms: u64 = 0;
    while (params.it.next()) |key| {
        if (std.mem.eql(u8, key, "model")) {
            const v = params.it.next() orelse return fail(out, "bad-go", key);
            opts.model = std.meta.stringToEnum(peg.Model, v) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "id")) {
            opts.iterative_deepening = true;
        } else if (std.mem.eql(u8, key, "endgameid")) {
            opts.endgame_deepening = true;
        } else if (std.mem.eql(u8, key, "notiebreak")) {
            opts.tiebreak = false;
        } else if (std.mem.eql(u8, key, "cutoff")) {
            opts.early_cutoff = true;
        } else if (std.mem.eql(u8, key, "skiploss")) {
            opts.skip_loss = true;
        } else if (std.mem.eql(u8, key, "skipdeeppass")) {
            opts.skip_deep_pass = true;
        } else if (std.mem.eql(u8, key, "outcomes")) {
            outcomes = true;
        } else if (std.mem.eql(u8, key, "depth")) {
            opts.plies = try params.int(u32, 1, endgame.max_variant) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "maxtilesleft")) {
            opts.max_tiles_left = try params.int(i32, -1, 100) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "nested")) {
            opts.nested_depth_limit = try params.int(i32, -1, 100) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "top")) {
            max_plays = try params.int(usize, 1, std.math.maxInt(usize)) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "movetime")) {
            time_ms = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "threads")) {
            opts.threads = try params.int(u32, 1, threads_max) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "only")) {
            try params.moves(gpa, &only);
        } else if (std.mem.eql(u8, key, "also")) {
            // Solved whatever they leave, never cut, always reported.
            try params.moves(gpa, &also);
        } else if (std.mem.eql(u8, key, "eventuality")) {
            const v = params.it.next() orelse return fail(out, "bad-go", key);
            var ev: peg.Draw = .{};
            ev.len = @intCast(p.dist.toMachineLetters(v, &ev.tiles) catch return fail(out, "bad-go", key));
            opts.eventuality = ev;
        } else if (!try params.ignore(key, out)) return fail(out, "bad-go", key);
    }
    if (p.racks[1].num_tiles > movegen.rack_tile_limit) return fail(out, "bad-position", "opponent-rack");
    if (p.lexicon.kwg.alpha) return fail(out, "unsupported-variant", "wordsmog");
    const only_moves = peg.findMoves(gpa, p, only.items) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return fail(out, "bad-move", "only"),
    };
    // The search owns these once it starts.
    var started = false;
    defer if (!started) gpa.free(only_moves);
    const also_moves = try gpa.alloc(Move, also.items.len);
    defer if (!started) gpa.free(also_moves);
    for (also.items, also_moves) |text, *m| m.* = try givenPegMove(gpa, p, text) orelse return fail(out, "bad-move", text);

    // The table and the nested pre-endgames' results are kept from the
    // last `go peg` where they hold (Engine.quickTable, peg.NestedCache).
    try self.quickTable(p);
    const search = try gpa.create(PegSearch);
    defer if (!started) gpa.destroy(search);
    search.* = .{
        .engine = self,
        .dist = p.dist,
        .board = p.board,
        .solver = undefined,
        .only = only_moves,
        .also = also_moves,
        .known = undefined,
        .outcomes = outcomes,
        .max_plays = max_plays,
        .time_ms = time_ms,
        .started = undefined,
    };
    const num_known = p.racks[1].tiles(&search.known);
    opts.only = search.only;
    opts.also = search.also;
    opts.known_opp = search.known[0..num_known];
    opts.cache = &self.peg_cache;
    opts.practical_cache = &self.practical_cache;
    opts.progress = .{ .ctx = search, .report = PegSearch.report };
    search.solver = peg.Solver.init(gpa, p, &self.zobrist.?, &self.tt, opts) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => |e| {
            try out.writeAll("info string error bad-go ");
            try writeKebab(out, @errorName(e));
            return out.writeAll("\n");
        },
    };
    try self.provenance(p, out);
    search.started = std.Io.Clock.Timestamp.now(self.io, .awake);
    started = true;
    self.startSearch(&search.bg, PegSearch.runBg);
}

/// The `info peg eventuality` lines of an explanation, each move
/// written on the board it is made on.
fn writeExplanation(e: *const peg.Explanation, root: *const board_mod.Board, ld: *const tiles.LetterDistribution, out: *Writer) Writer.Error!void {
    var line: Line = .{ .board = root.*, .ld = ld };
    try out.writeAll("info peg-eventuality step play move ");
    try line.write(&e.play, out);
    try out.print(" outcome {s} rack ", .{e.outcome.name()});
    try writeRack(e.rack_before, ld, out);
    try out.writeAll(" opprack ");
    try writeRack(e.opp_rack, ld, out);
    try out.writeAll(" bag ");
    try writeDraw(e.bag_before, ld, out);
    const two_sided = e.turns.len > 0 or e.outcome == .mixed;
    if (two_sided) {
        try out.writeAll(" model practical");
        if (e.outcome == .mixed) try writeChance(e.chance, out);
    }
    try out.writeAll("\ninfo peg-eventuality step drawn rack ");
    try writeRack(e.rack_after, ld, out);
    try out.writeAll(" bag ");
    try writeDraw(e.bag_after, ld, out);
    try out.writeAll("\n");
    if (two_sided) return writeTurns(e, root, ld, out);
    if (e.replies == 0) return;
    try out.writeAll("info peg-eventuality step reply move ");
    if (e.decisive) |*d| try line.write(d, out) else try out.writeAll("none");
    try out.print(" tried {d}", .{e.replies});
    if (e.decisive != null) {
        try out.writeAll(" opprack ");
        try writeRack(e.opp_rack_after, ld, out);
        try out.writeAll(" bag ");
        try writeDraw(e.bag_after_reply, ld, out);
    }
    try out.writeAll("\n");
    for (e.levels) |*l| {
        try out.print("info peg-eventuality step nested depth {d} rack ", .{l.depth});
        try writeRack(l.our_rack, ld, out);
        try out.writeAll(" opprack ");
        try writeRack(l.opp_rack, ld, out);
        try out.writeAll(" bag ");
        try writeDraw(l.bag, ld, out);
        try out.writeAll(" unseen ");
        try writeRack(.{ .counts = l.unseen }, ld, out);
        try out.writeAll(" best ");
        try line.write(&l.best, out);
        try out.print(" verdict {s}\n", .{l.verdict.name()});
        for (l.subs) |sv| {
            try out.print("info peg-eventuality step nested depth {d} bag ", .{l.depth});
            try writeDraw(sv.draw, ld, out);
            try out.print(" count {d} outcome {s}{s}\n", .{ sv.count, sv.outcome.name(), if (sv.actual) " actual 1" else "" });
        }
        if (l.reply) |*r| {
            try out.print("info peg-eventuality step nested depth {d} reply ", .{l.depth});
            try line.write(r, out);
            try out.writeAll("\n");
        }
    }
}

/// ` win <p> draw <p> loss <p>`: chances, to a ten-thousandth.
fn writeChance(c: peg.Chance, out: *Writer) Writer.Error!void {
    const r = struct {
        fn f(x: f64) f64 {
            return @abs(@round(x * 1e4) / 1e4);
        }
    }.f;
    try out.print(" win {d} draw {d} loss {d}", .{ r(c.win), r(c.draw()), r(c.loss) });
}

/// The practical model's explanation: each turn with tiles in the bag that
/// the play and the plays tied for best lead to for this ordering, and
/// those plays (their chances the solving player's), each move written on
/// the board it is made on.
fn writeTurns(e: *const peg.Explanation, root: *const board_mod.Board, ld: *const tiles.LetterDistribution, out: *Writer) Writer.Error!void {
    var first: usize = 0;
    for (e.turns, 0..) |*t, i| {
        try out.print("info peg-eventuality step turn id {d} ", .{i});
        if (t.from) |c| try out.print("from {d} ", .{c});
        try out.print("side {s} rack ", .{if (t.us) "us" else "opp"});
        try writeRack(t.rack, ld, out);
        try out.writeAll(" opprack ");
        try writeRack(t.opp_rack, ld, out);
        try out.writeAll(" bag ");
        try writeDraw(t.bag, ld, out);
        try out.writeAll(" unseen ");
        try writeRack(.{ .counts = t.unseen }, ld, out);
        try out.print(" points {d} of {d} tied {d}\n", .{ @round(t.points * 1000) / 1000, t.total, t.tied });
    }
    while (first < e.choices.len) : (first += 1) {
        const c = &e.choices[first];
        var line: Line = .{ .board = root.*, .ld = ld };
        e.play.placeOn(&line.board);
        placeBefore(e, c.turn, &line.board);
        try out.print("info peg-eventuality step choice id {d} turn {d} move ", .{ first, c.turn });
        try line.write(&c.move, out);
        try writeChance(c.chance, out);
        try out.writeAll("\n");
    }
}

/// Places the choices that lead to turn `turn`.
fn placeBefore(e: *const peg.Explanation, turn: u32, b: *board_mod.Board) void {
    const c = e.turns[turn].from orelse return;
    placeBefore(e, e.choices[c].turn, b);
    e.choices[c].move.placeOn(b);
}

/// `go peg` running in the background: the solve (and, for an
/// eventuality, its explanation) on its own task, stopped by `stop` or
/// after `time_ms`; a progress line after each endgame depth but the last.
pub const PegSearch = struct {
    bg: Background = .{ .destroy = destroyBg, .kind = .peg },
    engine: *Engine,
    dist: *const tiles.LetterDistribution,
    board: board_mod.Board,
    solver: peg.Solver,
    /// The solver's options point into these.
    only: []Move,
    also: []Move,
    known: [movegen.rack_tile_limit]tiles.MachineLetter,
    outcomes: bool,
    max_plays: usize,
    time_ms: u64,
    started: std.Io.Clock.Timestamp,
    /// The time limit, not `stop`, stopped it.
    timed_out: bool = false,
    /// The solve is done.
    computed: std.Io.Event = .unset,
    result: ?peg.Result = null,
    solve_ms: i64 = 0,
    explanation: ?peg.Explanation = null,
    err: ?anyerror = null,
    /// The best play of the last depth reported, its depth and points
    /// (under the output lock).
    best: ?Move = null,
    best_depth: u32 = 0,
    best_points: f64 = 0,

    fn destroyBg(bg: *Background) void {
        const s: *PegSearch = @alignCast(@fieldParentPtr("bg", bg));
        const gpa = s.engine.gpa;
        if (s.explanation) |*e| e.deinit(gpa);
        if (s.result) |*r| r.deinit(gpa);
        s.solver.deinit();
        gpa.free(s.only);
        gpa.free(s.also);
        gpa.destroy(s);
    }

    fn runBg(bg: *Background) void {
        const s: *PegSearch = @alignCast(@fieldParentPtr("bg", bg));
        const io = s.engine.io;
        var computing = io.concurrent(compute, .{s}) catch null;
        if (computing == null) compute(s);
        var next_progress: i64 = progress_ms;
        while (!s.computed.isSet()) {
            const now = s.elapsedMs();
            var wait_ms: i64 = @max(next_progress - now, 1);
            if (s.time_ms > 0) {
                const left = @as(i64, @intCast(s.time_ms)) - now;
                if (left <= 0) {
                    // (`requested` is set first by a `stop`.)
                    if (!s.bg.requested.load(.seq_cst)) s.timed_out = true;
                    s.bg.stop.store(true, .monotonic);
                } else wait_ms = @min(wait_ms, left);
            }
            if (s.bg.stop.load(.monotonic)) break;
            s.computed.waitTimeout(io, .{ .duration = .{ .raw = .fromMilliseconds(wait_ms), .clock = .awake } }) catch {};
            if (s.computed.isSet()) break;
            if (s.elapsedMs() >= next_progress) {
                next_progress += progress_ms;
                s.writeProgress();
            }
        }
        if (computing) |*f| f.await(io);
        s.writeResult();
    }

    /// `info time <ms> nodes <n> nps <n> endgames <n>` (the endgames'
    /// positions, and the endgames solved), how far through its depth the
    /// search is (`searching <plies> stage <solve|tiebreak> done <n> total
    /// <n> unit <plays|orderings|replies>`), and the last depth's best play
    /// (`depth <d> points <p> best <m>`) once there is one: once a second.
    fn writeProgress(s: *PegSearch) void {
        const e = s.engine;
        e.out_mutex.lockUncancelable(e.io);
        defer e.out_mutex.unlock(e.io);
        const out = e.out;
        const ms = @max(s.elapsedMs(), 1);
        const pr = s.solver.progressSoFar();
        out.print("info progress time {d} nodes {d} nps {d} endgames {d}", .{ ms, pr.nodes, @divTrunc(@as(i64, @intCast(pr.nodes)) * 1000, ms), pr.endgames }) catch return;
        if (pr.searching > 0 and pr.total > 0) {
            out.print(" searching {d} stage {s} done {d} total {d} unit {s}", .{ pr.searching, if (pr.tiebreak) "tiebreak" else "solve", pr.done, pr.total, @tagName(pr.unit) }) catch return;
        }
        if (s.best) |*m| {
            out.print(" depth {d} points {d} best ", .{ s.best_depth, s.best_points }) catch return;
            m.formatOn(&s.board, s.dist, out) catch return;
        }
        out.writeAll("\n") catch return;
        out.flush() catch {};
    }

    /// How often progress lines are written.
    const progress_ms = 1000;

    fn elapsedMs(s: *const PegSearch) i64 {
        return s.started.durationTo(std.Io.Clock.Timestamp.now(s.engine.io, .awake)).raw.toMilliseconds();
    }

    fn compute(s: *PegSearch) void {
        const e = s.engine;
        defer s.computed.set(e.io);
        s.result = s.solver.solve(e.io, &s.bg.stop) catch |err| {
            s.err = err;
            return;
        };
        s.solve_ms = s.elapsedMs();
        const res = &s.result.?;
        if (s.solver.opts.eventuality == null or res.plays.len == 0 or res.stopped) return;
        s.explanation = s.solver.explain(&res.plays[0], &s.bg.stop) catch |err| {
            // Stopped while explaining: the results stand without it.
            if (err != error.Stopped) s.err = err;
            return;
        };
    }

    /// For a depth before the last: each play's results at that depth,
    /// `info pegplay depth <d> move <m> ...` (as `info peg move` has
    /// them, `top` and `also` as for those), then `info peg depth <d>
    /// endgames <n> time <ms> best <move> points <p>`.
    fn report(ctx: ?*anyopaque, r: *const peg.Result) void {
        const s: *PegSearch = @ptrCast(@alignCast(ctx.?));
        if (r.plies >= s.solver.opts.plies or r.plays.len == 0) return;
        const e = s.engine;
        e.out_mutex.lockUncancelable(e.io);
        defer e.out_mutex.unlock(e.io);
        const out = e.out;
        for (r.plays, 0..) |*p, i| {
            if (i >= s.max_plays and !isAlso(s.also, &p.move)) continue;
            out.print("info pegplay depth {d} move ", .{r.plies}) catch return;
            p.move.formatOn(&s.board, s.dist, out) catch return;
            writePlay(p, out) catch return;
        }
        s.best = r.plays[0].move;
        s.best_depth = r.plies;
        s.best_points = r.plays[0].points;
        out.print("info peg depth {d} endgames {d} time {d} best ", .{ r.plies, r.endgames, s.elapsedMs() }) catch return;
        r.plays[0].move.formatOn(&s.board, s.dist, out) catch return;
        out.print(" points {d}\n", .{s.best_points}) catch return;
        out.flush() catch {};
    }

    /// `result outcomes <m>`: each ordering's result for the play; with
    /// `by_tile` (`result pegtiles <m>`), the orderings by each tile the
    /// player on turn draws after the play (an ordering counts for every
    /// tile drawn).
    pub fn query(s: *PegSearch, by_tile: bool, text: []const u8, out: *Writer) Writer.Error!void {
        const res = if (s.result) |*r| r else return fail(out, "no-result", "");
        const m = moveOn(&s.board, s.dist, text) orelse return fail(out, "bad-move", text);
        const r = for (res.plays) |*r| {
            if (peg.sameMove(&r.move, &m)) break r;
        } else return fail(out, "bad-move", text);
        if (r.cut) return fail(out, "no-result", "cut");
        if (!by_tile) {
            for (r.outcomes) |o| {
                try out.print("info outcome move {s} bag ", .{text});
                try writeDraw(o.draw, s.dist, out);
                try writeOutcome(&o, out);
            }
            return;
        }
        var counts: [tiles.max_alphabet_size][3]f64 = @splat(@splat(0));
        for (r.outcomes) |o| {
            const ct: f64 = @floatFromInt(o.count);
            const ks: [3]f64 = .{ ct * o.chance.win, ct * o.chance.draw(), ct * o.chance.loss };
            const drawn = o.draw.slice()[0..@min(r.move.tiles_played, o.draw.len)];
            var seen: [tiles.max_alphabet_size]bool = @splat(false);
            for (drawn) |ml| {
                if (seen[ml]) continue;
                seen[ml] = true;
                for (&counts[ml], ks) |*x, v| x.* += v;
            }
        }
        for (counts, 0..) |c, ml| {
            if (c[0] + c[1] + c[2] == 0) continue;
            try out.print("info pegtile move {s} tile {s}", .{ text, s.dist.letter(@intCast(ml), false) });
            try writeRecord(c, out);
            try out.writeAll("\n");
        }
    }

    /// The end of an `info outcome` line: ` outcome <win|draw|loss> count
    /// <n>`, or, where the players' choices among plays tied for best
    /// decide it, ` outcome mixed count <n> win <p> draw <p> loss <p>`.
    fn writeOutcome(o: *const peg.PlayOutcome, out: *Writer) Writer.Error!void {
        try out.print(" outcome {s} count {d}", .{ o.outcome.name(), o.count });
        if (o.outcome == .mixed) try writeChance(o.chance, out);
        try out.writeAll("\n");
    }

    /// ` win <n> draw <n> loss <n>`: orderings, to a thousandth (the
    /// practical model's are sums of chances).
    fn writeRecord(c: [3]f64, out: *Writer) Writer.Error!void {
        for ([_][]const u8{ "win", "draw", "loss" }, c) |name, v| {
            try out.print(" {s} {d}", .{ name, @abs(@round(v * 1000) / 1000) });
        }
    }

    /// A play's results after its move on an `info peg move` or `info
    /// pegplay` line: ` points <p> win <n> draw <n> loss <n> [spread
    /// <n>]`, or ` cut 1`; and the line's end.
    fn writePlay(r: *const peg.PlayResult, out: *Writer) Writer.Error!void {
        if (r.cut) return out.writeAll(" cut 1\n");
        try out.print(" points {d}", .{r.points});
        try writeRecord(r.record(), out);
        if (r.spread) |sp| try out.print(" spread {d}", .{sp});
        try out.writeAll("\n");
    }

    fn writeResult(s: *PegSearch) void {
        const e = s.engine;
        e.out_mutex.lockUncancelable(e.io);
        defer e.out_mutex.unlock(e.io);
        // Done once the bestmove is flushed, before the lock is let go.
        defer s.bg.done.store(true, .release);
        const out = e.out;
        defer out.flush() catch {};
        s.write(out) catch {};
    }

    fn write(s: *PegSearch, out: *Writer) Writer.Error!void {
        const res = if (s.result) |*r| r else {
            try out.print("info string error peg-failed {t}\n", .{s.err.?});
            return out.writeAll("bestmove pass\n");
        };
        if (s.err) |err| try out.print("info string error peg-failed {t}\n", .{err});
        var total: u64 = 0;
        for (s.solver.perms.items) |perm| total += perm.count;
        const status = if (!res.stopped) "done" else if (s.timed_out) "movetime" else "stopped";
        try out.print("info peg status {s} depth {d} endgames {d} time {d} orderings {d}", .{ status, res.plies, res.endgames, s.solve_ms, total });
        if (s.solver.opts.model != .pessimistic) try out.print(" model {t}", .{s.solver.opts.model});
        try out.writeAll("\n");
        for (res.plays, 0..) |*r, i| {
            if (i >= s.max_plays and !isAlso(s.also, &r.move)) continue;
            try out.writeAll("info peg move ");
            try r.move.formatOn(&s.board, s.dist, out);
            try writePlay(r, out);
            if (r.cut or !s.outcomes) continue;
            for (r.outcomes) |o| {
                try out.writeAll("info outcome move ");
                try r.move.formatOn(&s.board, s.dist, out);
                try out.writeAll(" bag ");
                try writeDraw(o.draw, s.dist, out);
                try writeOutcome(&o, out);
            }
        }
        if (s.explanation) |*x| try writeExplanation(x, &s.board, s.dist, out);
        try out.writeAll("bestmove ");
        if (res.plays.len == 0) return out.writeAll("pass\n");
        try res.plays[0].move.formatOn(&s.board, s.dist, out);
        try out.writeAll("\n");
    }
};

/// A pre-endgame's `also` move: as the move generator has it, or, a tile
/// play it doesn't find, as placedPlay takes it (a phony that stood).
fn givenPegMove(gpa: std.mem.Allocator, p: *const Position, text: []const u8) error{OutOfMemory}!?Move {
    const found = peg.findMoves(gpa, p, &.{text}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.MoveNotFound => {
            const m = moveOn(&p.board, p.dist, text) orelse return null;
            return if (m.kind == .play) placedPlay(p, m) else null;
        },
        else => return null,
    };
    defer gpa.free(found);
    return found[0];
}

// Tests ----------------------------------------------------------------------

const testing = std.testing;

test "go peg also: a phony that stood is solved" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/3Q7U3/3U2TAURINE2/1CHANSONS2W3/2AI6JO3/DIRL1PO3IN3/E1D2EF3V4/F1I2p1TRAIK3/O1L2T4E4/ABy1PIT2BRIG2/ME1MOZELLE5/1GRADE1O1NOH3/WE3R1V7/AT5E7/G6D7 ENOSTXY/AACEISU 356/378 0 lex NWL20;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;
    // QX isn't a word: the move generator doesn't make it.
    try t.send("go peg depth 1 also 2D.(Q)X");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info peg move 2D.(Q)X ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "bestmove ") != null);
    // `also` is the one way to keep a play; `avoid` is gone.
    try t.clear();
    try t.send("go peg depth 1 avoid 2D.(Q)X");
    try testing.expectEqualStrings("info string error bad-go avoid\n", t.out.written());
}

test "go peg with a known opponent rack" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // The opponent holds AACEISU, written on their rack, so the Y is in
    // the bag: STEY, STYE and XYST win, STEY by the most (Macondo's
    // TestKnownTilesPEG).
    try t.send("position cgp 15/3Q7U3/3U2TAURINE2/1CHANSONS2W3/2AI6JO3/DIRL1PO3IN3/E1D2EF3V4/F1I2p1TRAIK3/O1L2T4E4/ABy1PIT2BRIG2/ME1MOZELLE5/1GRADE1O1NOH3/WE3R1V7/AT5E7/G6D7 ENOSTXY/AACEISU 356/378 0 lex NWL20;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;
    try t.send("go peg depth 2 top 1 outcomes");
    t.engine.waitSearch();
    try t.send("go peg maxtiles 9");
    var lines = t.lines();
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info peg status done depth 2 endgames "));
    try testing.expectEqualStrings("info peg move N3.STEY points 1 win 1 draw 0 loss 0 spread 10", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info outcome move N3.STEY bag Y outcome win count 1", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("bestmove N3.STEY", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-go maxtiles", TestEngine.nextLine(&lines));
}

test "go peg also: a play solved whatever it leaves, and reported" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // Two in the bag: with maxtilesleft 0 only plays that empty it are
    // solved; A(T) plays one tile and leaves one.
    try t.send("position cgp 1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/ 370/341 0 lex CSW19;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;
    try t.send("go peg depth 1 top 1 maxtilesleft 0");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info peg move 1A.A(T) ") == null);
    try t.clear();
    try t.send("go peg depth 1 top 1 maxtilesleft 0 also 1A.A(T)");
    t.engine.waitSearch();
    var lines = t.lines();
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info peg status done "));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info peg move "));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info peg move 1A.A(T) points "));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "bestmove "));
}

/// The endgames of a `go peg`'s `info peg status done` line.
fn doneEndgames(t: *TestEngine) !u64 {
    var lines = t.lines();
    while (lines.next()) |l| {
        if (!std.mem.startsWith(u8, l, "info peg status done ")) continue;
        var it = std.mem.tokenizeScalar(u8, l, ' ');
        while (it.next()) |w| {
            if (std.mem.eql(u8, w, "endgames")) return std.fmt.parseInt(u64, it.next() orelse "", 10);
        }
    }
    return error.NoStatus;
}

test "go peg keeps its table and nested results for the next go peg" {
    const pos = "position cgp 1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/ 370/341 0 lex CSW19;";
    // On its own, the eventuality solves its nested pre-endgames.
    const cold = blk: {
        var t: TestEngine = undefined;
        try t.init();
        defer t.deinit();
        try t.send(pos);
        if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;
        try t.send("go peg only 6F.(A)X(E) eventuality EI depth 2");
        t.engine.waitSearch();
        break :blk try doneEndgames(&t);
    };
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send(pos);
    try t.send("go peg only 6F.(A)X(E) depth 2");
    t.engine.waitSearch();
    try testing.expect(t.engine.peg_cache.count() > 0);
    const tag = t.engine.tt_quick;
    try testing.expect(tag != 0);
    // After the play's solve, the eventuality finds them.
    try t.clear();
    try t.send("go peg only 6F.(A)X(E) eventuality EI depth 2");
    t.engine.waitSearch();
    try testing.expect(try doneEndgames(&t) < cold);
    try testing.expectEqual(tag, t.engine.tt_quick);
    // A `go endgame` values positions otherwise: the next quick search
    // makes the table anew.
    try t.send("position cgp 5BERGS5/4PA3U5/2QAID3R5/3BEE3F2S2/1P1ET2VIATIC2/MA1TAW3c2H2/ES3IS2E2A2/AT1FOLIA4V2/LI1L1EX1E6/1N1O1D2N2Y3/1GNU2C1JETE3/2ER2OHO2N3/2O3GOY6/1INDOW1U7/4DORR7 IKLMTZ/ 0/0 0 -lex NWL20");
    try t.send("go endgame depth 2");
    t.engine.waitSearch();
    try testing.expectEqual(0, t.engine.tt_quick);
}

test "go peg explains an eventuality" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/ 370/341 0 lex CSW19;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;
    // We draw the I, the opponent the last E (one of two unseen: the
    // ordering counts twice), and bingoes.
    try t.send("go peg only 6F.(A)X(E) eventuality IE depth 1");
    t.engine.waitSearch();
    var lines = t.lines();
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info peg status done depth 1 endgames "));
    try testing.expectEqualStrings("info peg move 6F.(A)X(E) points 0 win 0 draw 0 loss 2", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info peg-eventuality step play move 6F.(A)X(E) outcome loss rack AEFGSTX opprack EOORRST bag IE", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info peg-eventuality step drawn rack AEFGIST bag E", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info peg-eventuality step reply move L2.TOREROS tried 1 opprack E bag -", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("bestmove 6F.(A)X(E)", TestEngine.nextLine(&lines));
}

test "go peg model practical: chances, and the turns that tied plays lead to" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/ 370/341 0 lex CSW19;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;
    // We draw the O, and the opponent, the S in the bag, has three plays
    // that each win one of the 8 orderings they can't tell apart; one of
    // them loses to us here.
    const solve = "go peg model practical depth 1 skipdeeppass outcomes only 14C.S(I) eventuality OS";
    try t.send(solve);
    t.engine.waitSearch();
    try testing.expect(t.engine.practical_cache.count() > 0);
    var lines = t.lines();
    const status = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, status, "info peg status done depth 1 endgames ") and std.mem.endsWith(u8, status, " orderings 2 model practical"));
    const rest = [_][]const u8{
        "info peg move 14C.S(I) points 0.667 win 0.667 draw 0 loss 1.333",
        "info outcome move 14C.S(I) bag OS outcome mixed count 2 win 0.3333 draw 0 loss 0.6667",
        "info peg-eventuality step play move 14C.S(I) outcome mixed rack AEFGSTX opprack EEIORRT bag OS model practical win 0.3333 draw 0 loss 0.6667",
        "info peg-eventuality step drawn rack AEFGOTX bag S",
        "info peg-eventuality step turn id 0 side opp rack EEIORRT opprack AEFGOTX bag S unseen AEFGOSTX points 1 of 8 tied 3",
        "info peg-eventuality step choice id 0 turn 0 move 15A.TRO(K)E win 0 draw 0 loss 1",
        "info peg-eventuality step choice id 1 turn 0 move 15A.TRI(K)E win 0 draw 0 loss 1",
        "info peg-eventuality step choice id 2 turn 0 move 7L.O(NO) win 1 draw 0 loss 0",
        "bestmove 14C.S(I)",
    };
    for (rest) |want| try testing.expectEqualStrings(want, TestEngine.nextLine(&lines));
    try t.clear();
    try t.send("result pegtiles 14C.S(I)");
    try testing.expectEqualStrings("info pegtile move 14C.S(I) tile O win 0.667 draw 0 loss 1.333\nresultok\n", t.out.written());
    // The pessimistic result is the worst of them.
    try t.clear();
    try t.send("go peg model pessimistic depth 1 only 14C.S(I) eventuality OS");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info peg move 14C.S(I) points 0 win 0 draw 0 loss 2\n") != null);
    try t.clear();
    try t.send("go peg model hopeful");
    try testing.expectEqualStrings("info string error bad-go model\n", t.out.written());
}

test "go peg runs in the background: progress, stop and movetime" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/3Q7U3/3U2TAURINE2/1CHANSONS2W3/2AI6JO3/DIRL1PO3IN3/E1D2EF3V4/F1I2p1TRAIK3/O1L2T4E4/ABy1PIT2BRIG2/ME1MOZELLE5/1GRADE1O1NOH3/WE3R1V7/AT5E7/G6D7 ENOSTXY/AACEISU 356/378 0 lex NWL20;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;

    // Deepening to 2 plies (`id`): depth 1's plays (the best, as `top 1`
    // says) and its line, then the result.
    try t.send("go peg depth 2 top 1 id");
    t.engine.waitSearch();
    var lines = t.lines();
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info pegplay depth 1 move "));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info peg depth 1 endgames "));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info peg status done depth 2 endgames "));
    try testing.expectEqualStrings("info peg move N3.STEY points 1 win 1 draw 0 loss 0 spread 10", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("bestmove N3.STEY", TestEngine.nextLine(&lines));
    // Without it, depth 2 alone, to the same result; and so with the
    // endgames inside deepening (`endgameid`).
    for ([_][]const u8{ "go peg depth 2 top 1", "go peg depth 2 top 1 endgameid" }) |go| {
        try t.clear();
        try t.send(go);
        t.engine.waitSearch();
        try testing.expect(std.mem.indexOf(u8, t.out.written(), " depth 1 ") == null);
        try testing.expect(std.mem.indexOf(u8, t.out.written(), "info peg status done depth 2 endgames ") != null);
        try testing.expect(std.mem.indexOf(u8, t.out.written(), "info peg move N3.STEY points 1 win 1 draw 0 loss 0 spread 10\nbestmove N3.STEY\n") != null);
    }

    // Every ordering at 6 plies (the opponent's rack unknown) takes far
    // longer than the test: stop ends it with what it has, and only stop,
    // isready and quit are taken meanwhile.
    try t.send("position cgp 15/3Q7U3/3U2TAURINE2/1CHANSONS2W3/2AI6JO3/DIRL1PO3IN3/E1D2EF3V4/F1I2p1TRAIK3/O1L2T4E4/ABy1PIT2BRIG2/ME1MOZELLE5/1GRADE1O1NOH3/WE3R1V7/AT5E7/G6D7 ENOSTXY/ 356/378 0 lex NWL20;");
    try t.clear();
    try t.send("go peg depth 6 id");
    try testing.expect(t.engine.search != null);
    try t.send("isready");
    try t.send("gen");
    try t.send("stop");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "readyok\n") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error busy gen\n") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info peg status stopped ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "\nbestmove ") != null);

    // A time limit stops it by itself.
    try t.clear();
    try t.send("go peg depth 6 movetime 200 id");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info peg status movetime ") != null);
    try testing.expect(std.mem.endsWith(u8, t.out.written(), "\n") and std.mem.indexOf(u8, t.out.written(), "bestmove ") != null);
    // After a search the engine takes commands again.
    try t.clear();
    try t.send("isready");
    try testing.expectEqualStrings("readyok\n", t.out.written());
}
