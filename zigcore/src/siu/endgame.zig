//! `go endgame`: the endgame search running in the background.

const std = @import("std");
const atomic64 = @import("../atomic.zig");
const Writer = std.Io.Writer;
const tiles = @import("../data/tiles.zig");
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
const placedPlay = @import("params.zig").placedPlay;
const writeKebab = @import("params.zig").writeKebab;
const TestEngine = @import("testing.zig").TestEngine;

/// `go endgame [depth <n>] [movetime <ms>] [firstwin] [...]`:
/// solves the endgame (the bag empty: the opponent holds whatever is
/// unseen) on the `Threads` option's threads, in the background,
/// deepening to `depth` plies (default: until the value is exact) or
/// until `stop` or `movetime`. After each depth, `info endgame depth
/// <d> move <m> spread <v> exact <0|1> nodes <n> time <ms> line ...`
/// (v: the change in the spread of the player on turn; exact: the value
/// is proven), then `bestmove`. The engine's own flags (see SIU.md)
/// turn its search's refinements off.
pub fn goEndgame(self: *Engine, p: *const Position, params: *Params, out: *Writer) Error!void {
    var plies: u32 = endgame.max_variant;
    var time_ms: u64 = 0;
    var top: usize = 1;
    var stable: u32 = 0;
    var only: std.ArrayList([]const u8) = .empty;
    defer only.deinit(self.gpa);
    var also: std.ArrayList([]const u8) = .empty;
    defer also.deinit(self.gpa);
    // No iterative deepening unless asked for (`id`).
    var opts: endgame.Options = .{ .tt_bytes = @as(u64, self.options.hash_mb) << 20, .threads = self.options.threads, .iterative_deepening = false };
    while (params.it.next()) |key| {
        if (std.mem.eql(u8, key, "depth")) {
            plies = try params.int(u32, 1, endgame.max_variant) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "top")) {
            top = try params.int(usize, 1, 1000) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "only")) {
            try params.moves(self.gpa, &only);
        } else if (std.mem.eql(u8, key, "also")) {
            try params.moves(self.gpa, &also);
        } else if (std.mem.eql(u8, key, "movetime")) {
            time_ms = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "threads")) {
            opts.threads = try params.int(u32, 1, threads_max) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "firstwin")) {
            opts.first_win = true;
        } else if (std.mem.eql(u8, key, "winout")) {
            opts.win_out = true;
        } else if (std.mem.eql(u8, key, "stable")) {
            stable = try params.int(u32, 2, endgame.max_variant) orelse return fail(out, "bad-go", key);
        } else if (endgameFlag(key, &opts)) {
            // An engine flag.
        } else if (!try params.ignore(key, out)) return fail(out, "bad-go", key);
    }
    const unseen = p.unseenBy(0);
    if (unseen > movegen.rack_tile_limit) return fail(out, "bad-go", "bag-not-empty");
    // Not yet in WordSmog (nor is Go's).
    if (p.lexicon.kwg.alpha) return fail(out, "unsupported-variant", "wordsmog");
    // The moves given, read on the board.
    const given = try self.gpa.alloc(Move, only.items.len + also.items.len);
    var given_owned = true;
    defer if (given_owned) self.gpa.free(given);
    // A tile play is taken if the player can place it (placedPlay), a
    // phony that stood included.
    for (given, 0..) |*m, i| {
        const text = if (i < only.items.len) only.items[i] else also.items[i - only.items.len];
        m.* = moveOn(&p.board, p.dist, text) orelse return fail(out, "bad-move", text);
        if (m.kind == .play) m.* = placedPlay(p, m.*) orelse return fail(out, "bad-move", text);
    }
    try self.ensureZobrist(p.board.dim);
    if (self.endgame_workspace == null) self.endgame_workspace = .init(self.gpa);
    // Its searches value positions otherwise than the quick ones that
    // keep the table (Engine.quickTable): theirs is made anew after it.
    self.tt_quick = 0;
    // The solver keeps a pointer to its position: the search owns it.
    const search = try self.gpa.create(EndgameSearch);
    errdefer self.gpa.destroy(search);
    search.* = .{
        .engine = self,
        .dist = p.dist,
        .pos = p.*,
        .solver = undefined,
        .plies = plies,
        .time_ms = time_ms,
        .started = undefined,
        .top = top,
        .given = given,
        .num_only = only.items.len,
        .stable = stable,
    };
    given_owned = false;
    // With the bag empty the opponent holds what the player can't see.
    if (search.pos.racks[1].num_tiles != unseen) search.pos.racks[1] = search.pos.unseenRack(0);
    search.solver = endgame.Solver.initIn(self.gpa, &search.pos, &self.zobrist.?, &self.tt, opts, &self.endgame_workspace.?, 0) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => |e| {
            try out.writeAll("info string error bad-go ");
            try writeKebab(out, @errorName(e));
            return out.writeAll("\n");
        },
    };
    search.solver.io = self.io;
    search.solver.stop = &search.bg.stop;
    try self.provenance(p, out);
    search.started = std.Io.Clock.Timestamp.now(self.io, .awake);
    self.startSearch(&search.bg, EndgameSearch.runBg);
}

/// The endgame's own flags (SIU.md), set on `opts`; false for another word.
fn endgameFlag(key: []const u8, opts: *endgame.Options) bool {
    const Flag = enum { noforcedpass, noprecisepure, nosureout, alldepths, id, noheur, nolists, magpieorder, goorder, nofirstreply, nosibling, nolazyorder, nocap, abdada, pvsplit, gooutreply, nopruned, noaspiration, nooutreply, nokeepone, noshortcuts, checklists };
    const f = std.meta.stringToEnum(Flag, key) orelse return false;
    switch (f) {
        .noforcedpass => opts.forced_pass = false,
        .noprecisepure => opts.precise_pure = false,
        .nosureout => opts.sure_out = false,
        .alldepths => opts.every_depth = true,
        .id => opts.iterative_deepening = true,
        .noheur => opts.heuristics = false,
        .nolists => opts.lists = false,
        .magpieorder => opts.magpie_ordering = true,
        .goorder => opts.magpie_ordering = false,
        .nofirstreply => opts.first_reply = false,
        .nosibling => opts.sibling = false,
        .nolazyorder => opts.lazy_order = false,
        .nocap => opts.capped_first_depth = false,
        .abdada => opts.parallel = .abdada,
        .pvsplit => opts.parallel = .pv_split,
        .gooutreply => opts.go_out_reply = true,
        .nopruned => opts.pruned_kwg = false,
        .noaspiration => opts.aspiration = false,
        .nooutreply => opts.out_reply = false,
        .nokeepone => opts.keep_one = false,
        .noshortcuts => opts.child_shortcuts = false,
        .checklists => opts.check_lists = true,
    }
    return true;
}

/// `go endgame` running in the background, stopped by `stop` or after
/// `time_ms`; a line after each depth.
const EndgameSearch = struct {
    bg: Background = .{ .destroy = destroyBg, .kind = .endgame },
    engine: *Engine,
    dist: *const tiles.LetterDistribution,
    /// The position solved (the opponent's rack filled in); the solver
    /// points into it.
    pos: Position,
    solver: *endgame.Solver,
    plies: u32,
    time_ms: u64,
    started: std.Io.Clock.Timestamp,
    /// When the next progress line is due, in ms from `started`.
    next_progress_ms: i64 = progress_ms,
    /// The first move of the last depth reported (null before the first),
    /// that depth and its value (under the output lock).
    best: ?Move = null,
    best_depth: u32 = 0,
    best_value: i16 = 0,
    best_nodes: u64 = 0,
    /// Positions searched so far, by every solve and thread.
    progress: atomic64.Value(u64) = .init(0),
    err: ?anyerror = null,
    /// How many of the best moves to solve, each in a solve of its own
    /// that leaves the ones found out; then the value of each move of
    /// `given` past `num_only` (`also`) not found already. The first
    /// `num_only` (`only`) are the only moves searched.
    top: usize,
    given: []Move,
    num_only: usize,
    /// Stop once the best move has been the same for this many depths in
    /// a row (0: never); `same` counts them.
    stable: u32,
    same: u32 = 0,
    /// The lines found, best first, then the moves given.
    variations: std.ArrayList(Variation) = .empty,

    const Variation = struct {
        moves: [endgame.max_variant]Move,
        len: usize,
        searched: usize,
        depth: u32,
        value: i16,
        exact: bool,
        nodes: u64,
    };

    fn destroyBg(bg: *Background) void {
        const s: *EndgameSearch = @alignCast(@fieldParentPtr("bg", bg));
        const gpa = s.engine.gpa;
        s.variations.deinit(gpa);
        gpa.free(s.given);
        s.solver.deinit();
        gpa.destroy(s);
    }

    /// Whether more than the best line is asked for.
    fn several(s: *const EndgameSearch) bool {
        return s.top > 1 or s.given.len > s.num_only;
    }

    fn runBg(bg: *Background) void {
        const s: *EndgameSearch = @alignCast(@fieldParentPtr("bg", bg));
        s.solver.progress = &s.progress;
        s.solveAll() catch |err| {
            if (err != error.Stopped) s.err = err;
        };
        s.writeResult();
    }

    /// `info time <ms> nodes <n> nps <n>`, and the last depth's best move
    /// (`depth <d> spread <v> best <m>`) once there is one: once a second.
    fn writeProgress(s: *EndgameSearch) void {
        const e = s.engine;
        e.out_mutex.lockUncancelable(e.io);
        defer e.out_mutex.unlock(e.io);
        const out = e.out;
        const ms = @max(s.elapsedMs(), 1);
        // (Each thread publishes its count every so many nodes: the last
        // depth's count is the floor.)
        const nodes = @max(s.progress.load(.monotonic), s.best_nodes);
        out.print("info progress time {d} nodes {d} nps {d}", .{ ms, nodes, @divTrunc(@as(i64, @intCast(nodes)) * 1000, ms) }) catch return;
        if (s.best) |*m| {
            out.print(" depth {d} spread {d} best ", .{ s.best_depth, s.best_value }) catch return;
            m.formatOn(&s.pos.board, s.dist, out) catch return;
        }
        out.writeAll("\n") catch return;
        out.flush() catch {};
    }

    /// How often progress lines are written.
    const progress_ms = 1000;

    fn elapsedMs(s: *const EndgameSearch) i64 {
        return s.started.durationTo(std.Io.Clock.Timestamp.now(s.engine.io, .awake)).raw.toMilliseconds();
    }

    /// The best line, the next best leaving it out, and so on (each line
    /// reported as it deepens only for the best), within `time_ms` in all;
    /// then each move of `also` not found, alone, as deep as the best line
    /// was, with `time_ms` of its own (Go's -also-solve-var), whatever
    /// stopped the solves before it but `stop`. A solve stopped before its
    /// first depth gives no line.
    fn solveAll(s: *EndgameSearch) !void {
        const gpa = s.engine.gpa;
        var found: std.ArrayList(Move) = .empty;
        defer found.deinit(gpa);
        s.solver.root_only = s.given[0..s.num_only];
        const deadline = s.deadlineFromNow();
        var also_plies = s.plies;
        for (0..s.top) |k| {
            s.solver.root_skip = found.items;
            const res = s.timedSolve(s.plies, k == 0, deadline) catch |err| switch (err) {
                error.NoRootMoves => if (k == 0) return err else break,
                else => return err,
            };
            if (res.depth == 0) break;
            if (k == 0) also_plies = @min(res.depth, s.plies);
            const v = try s.keep(&res);
            try found.append(gpa, if (v.len > 0) v.moves[0] else Move.pass());
            // The table holds good for the next solve.
            s.solver.opts.clear_tt = false;
        }
        s.solver.root_skip = &.{};
        for (s.given[s.num_only..]) |*m| {
            if (inList(found.items, m)) continue;
            // The time, or `stable`, stopped the solves before; a `stop`
            // (now or while the flag is let down) stops the search.
            if (s.bg.requested.load(.seq_cst)) return error.Stopped;
            s.bg.stop.store(false, .seq_cst);
            if (s.bg.requested.load(.seq_cst)) return error.Stopped;
            s.solver.root_only = m[0..1];
            const res = s.timedSolve(also_plies, false, s.deadlineFromNow()) catch |err| switch (err) {
                // Not a move the player can make.
                error.NoRootMoves => continue,
                else => return err,
            };
            if (res.depth == 0) continue;
            _ = try s.keep(&res);
            s.solver.opts.clear_tt = false;
        }
    }

    /// `time_ms` from now, in ms from `started` (null: no limit).
    fn deadlineFromNow(s: *const EndgameSearch) ?i64 {
        return if (s.time_ms > 0) s.elapsedMs() + @as(i64, @intCast(s.time_ms)) else null;
    }

    /// A solve to `plies` (reported as it deepens if `reporting`) on a task
    /// of its own, while this one writes a progress line each second and,
    /// at `deadline` (ms from `started`), stops it: the deepest depth it
    /// finished is its result. Without concurrency the solve runs here,
    /// with no time limit.
    fn timedSolve(s: *EndgameSearch, plies: u32, reporting: bool, deadline: ?i64) endgame.Error!endgame.Result {
        const io = s.engine.io;
        var job: Job = .{ .s = s, .plies = plies, .reporting = reporting };
        var future = io.concurrent(Job.run, .{&job}) catch {
            Job.run(&job);
            return job.result;
        };
        while (!job.done.isSet()) {
            const now = s.elapsedMs();
            var wait_ms: i64 = @max(s.next_progress_ms - now, 1);
            if (deadline) |d| {
                if (now >= d) s.bg.stop.store(true, .seq_cst) else wait_ms = @min(wait_ms, d - now);
            }
            job.done.waitTimeout(io, .{ .duration = .{ .raw = .fromMilliseconds(wait_ms), .clock = .awake } }) catch {};
            if (job.done.isSet()) break;
            if (s.elapsedMs() >= s.next_progress_ms) {
                s.next_progress_ms += progress_ms;
                s.writeProgress();
            }
        }
        future.await(io);
        return job.result;
    }

    /// One solve, run by timedSolve.
    const Job = struct {
        s: *EndgameSearch,
        plies: u32,
        reporting: bool,
        result: endgame.Error!endgame.Result = error.Stopped,
        done: std.Io.Event = .unset,

        fn run(j: *Job) void {
            defer j.done.set(j.s.engine.io);
            j.result = j.s.solver.solve(j.plies, if (j.reporting) report else null, j.s);
        }
    };

    fn inList(list: []const Move, m: *const Move) bool {
        for (list) |*x| {
            if (peg.sameMove(x, m)) return true;
        }
        return false;
    }

    fn keep(s: *EndgameSearch, res: *const endgame.Result) !*const Variation {
        var v: Variation = .{ .moves = undefined, .len = 0, .searched = res.line.searched, .depth = res.depth, .value = res.value, .exact = res.exact, .nodes = res.nodes };
        v.len = try s.solver.lineMoves(&res.line, &v.moves);
        try s.variations.append(s.engine.gpa, v);
        return &s.variations.items[s.variations.items.len - 1];
    }

    /// `info endgame depth <d> move <m> spread <v> exact <0|1> nodes <n>
    /// time <ms> line <moves>`, a `|` where the search's moves end.
    fn report(ctx: ?*anyopaque, r: *const endgame.Result) void {
        const s: *EndgameSearch = @ptrCast(@alignCast(ctx.?));
        const e = s.engine;
        e.out_mutex.lockUncancelable(e.io);
        defer e.out_mutex.unlock(e.io);
        s.write(r, e.out) catch |err| {
            s.err = err;
        };
        e.out.flush() catch {};
    }

    fn write(s: *EndgameSearch, r: *const endgame.Result, out: *Writer) !void {
        var moves: [endgame.max_variant]Move = undefined;
        const n = try s.solver.lineMoves(&r.line, &moves);
        const best = if (n > 0) moves[0] else Move.pass();
        s.same = if (s.best != null and peg.sameMove(&s.best.?, &best)) s.same + 1 else 1;
        s.best = best;
        s.best_depth = r.depth;
        s.best_value = r.value;
        s.best_nodes = r.nodes;
        // The same best move depth after depth: settle for it.
        if (s.stable > 0 and s.same >= s.stable) s.bg.stop.store(true, .monotonic);
        try out.print("info endgame depth {d} move ", .{r.depth});
        var first: Line = .{ .board = s.pos.board, .ld = s.dist };
        try first.write(&s.best.?, out);
        try out.print(" spread {d} exact {d} nodes {d} time {d} line", .{ r.value, @intFromBool(r.exact), r.nodes, s.elapsedMs() });
        var line: Line = .{ .board = s.pos.board, .ld = s.dist };
        for (moves[0..n], 0..) |*m, i| {
            try out.writeAll(if (i == r.line.searched) " | " else " ");
            try line.write(m, out);
        }
        try out.writeAll("\n");
    }

    fn writeResult(s: *EndgameSearch) void {
        const e = s.engine;
        e.out_mutex.lockUncancelable(e.io);
        defer e.out_mutex.unlock(e.io);
        defer s.bg.done.store(true, .release);
        const out = e.out;
        defer out.flush() catch {};
        if (s.err) |err| out.print("info string error endgame-failed {t}\n", .{err}) catch {};
        if (s.several()) {
            for (s.variations.items, 1..) |*v, k| s.writeVariation(k, v, out) catch return;
        }
        out.writeAll("bestmove ") catch return;
        if (s.best) |*m| m.formatOn(&s.pos.board, s.dist, out) catch return else out.writeAll("pass") catch return;
        out.writeAll("\n") catch {};
    }

    /// `info endgame rank <k> depth <d> move <m> spread <v> exact <0|1>
    /// nodes <n> time <ms> line <moves>`.
    fn writeVariation(s: *EndgameSearch, k: usize, v: *const Variation, out: *Writer) Writer.Error!void {
        const first = if (v.len > 0) v.moves[0] else Move.pass();
        try out.print("info endgame rank {d} depth {d} move ", .{ k, v.depth });
        try first.formatOn(&s.pos.board, s.dist, out);
        try out.print(" spread {d} exact {d} nodes {d} time {d} line", .{ v.value, @intFromBool(v.exact), v.nodes, s.elapsedMs() });
        var line: Line = .{ .board = s.pos.board, .ld = s.dist };
        for (v.moves[0..v.len], 0..) |*m, i| {
            try out.writeAll(if (i == v.searched) " | " else " ");
            try line.write(m, out);
        }
        try out.writeAll("\n");
    }
};

// Tests ----------------------------------------------------------------------

const testing = std.testing;

test "go endgame runs in the background: depth, movetime and stop" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // The CGP spec's endgame example, re-lexiconed; the opponent's rack is
    // left out: it is what is unseen.
    try t.send("position cgp 5BERGS5/4PA3U5/2QAID3R5/3BEE3F2S2/1P1ET2VIATIC2/MA1TAW3c2H2/ES3IS2E2A2/AT1FOLIA4V2/LI1L1EX1E6/1N1O1D2N2Y3/1GNU2C1JETE3/2ER2OHO2N3/2O3GOY6/1INDOW1U7/4DORR7 IKLMTZ/ 0/0 0 -lex NWL20");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;
    // Deepening (`id`): depth 1 first.
    try t.send("go endgame depth 2 id");
    t.engine.waitSearch();
    var lines = t.lines();
    const d1 = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, d1, "info endgame depth 1 move "));
    try testing.expect(std.mem.indexOf(u8, d1, " exact ") != null and std.mem.indexOf(u8, d1, " line ") != null);
    var l = TestEngine.nextLine(&lines);
    while (std.mem.startsWith(u8, l, "info endgame")) l = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, l, "bestmove "));
    // Without it, the depth alone.
    try t.clear();
    try t.send("go endgame depth 2");
    t.engine.waitSearch();
    lines = t.lines();
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info endgame depth 2 move "));
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info endgame depth 1 ") == null);

    // The three best moves and a pass: numbered lines, values falling.
    try t.clear();
    try t.send("go endgame depth 2 top 3 also pass");
    t.engine.waitSearch();
    var values: [4]i32 = undefined;
    var n: usize = 0;
    lines = t.lines();
    while (lines.next()) |x| {
        if (!std.mem.startsWith(u8, x, "info endgame rank ")) continue;
        var f = std.mem.tokenizeScalar(u8, x, ' ');
        var k: usize = 0;
        while (f.next()) |tok| : (k += 1) {
            if (k == 3) try testing.expectEqual(n + 1, try std.fmt.parseInt(usize, tok, 10));
            if (k == 9) values[n] = try std.fmt.parseInt(i32, tok, 10);
            if (k == 7 and n == 3) try testing.expectEqualStrings("pass", tok);
        }
        n += 1;
    }
    try testing.expectEqual(4, n);
    try testing.expect(values[0] >= values[1] and values[1] >= values[2]);

    // The time running out on the best line, a move of `also` is solved
    // after it, as deep, with a time of its own (never a line of depth 0),
    // unless it is the best line's move (on a slow machine, which finishes
    // only depth 1 in the time, it is).
    try t.clear();
    try t.send("go endgame depth 25 movetime 100 id also pass");
    t.engine.waitSearch();
    if (std.mem.indexOf(u8, t.out.written(), "info endgame rank 1 depth 1 move pass ") == null)
        try testing.expect(std.mem.indexOf(u8, t.out.written(), "info endgame rank 2 depth ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " move pass spread ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " depth 0 ") == null);
    // A `stop` stops it all: no move of `also` after it, and no line of
    // depth 0 for a solve stopped before its first depth.
    try t.clear();
    try t.send("go endgame noheur id also pass");
    try t.send("stop");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "bestmove ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " move pass spread ") == null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " depth 0 ") == null);

    // A time limit, and stop, end a search to the longest line.
    try t.clear();
    try t.send("go endgame movetime 200 noheur id");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "bestmove ") != null);
    try t.clear();
    try t.send("go endgame noheur id");
    try t.send("isready");
    try t.send("stop");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "readyok\n") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "bestmove ") != null);
}

test "go endgame also: a one-tile play written either way" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // A Woogles game whose analysis failed: the move generator writes a
    // one-tile play once (an O on G9 is 9G.O(OF), not G8.(S)O; one on D9
    // is 9C.(N)O, not D8.(T)O(O)), and a move given the other way was
    // matched with none of the moves the endgame searched.
    try t.send("position cgp 15/8AVERTS1/2e9R2/2XU7HIT1/2U7C1V2/2LI5JA1I2/2T4LOUP1ADO/GLITZ1SOFTEN1EE/2N4OF4C1/2GOOP1N5O1/4RiDEABLE1R1/BEMEAN1Y3AUA1/IWI10T1/D1GREW1ADMAN1E1/I6HEIRESS1 OQ/ 448/384 0 lex CSW24;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;
    // The best move, given down: solved once, as the best.
    try t.clear();
    try t.send("go endgame depth 3 also G8.(S)O");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info endgame rank 1 depth 3 move 9G.O(OF) ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info endgame rank 2 ") == null);
    // Another, given down: solved, and written as generated.
    try t.clear();
    try t.send("go endgame depth 3 also D8.(T)O(O)");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info endgame rank 1 depth 3 move 9G.O(OF) ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info endgame rank 2 depth 3 move 9C.(N)O ") != null);
    // A phony that stood (NQ, TQO) is solved as given, as Go's
    // -also-solve-var did; a move the player can't make is refused.
    try t.clear();
    try t.send("go endgame depth 3 also 9C.(N)Q");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info endgame rank 2 depth 3 move 9C.(N)Q ") != null);
    try t.clear();
    try t.send("go endgame depth 3 also 9C.(N)Z");
    try testing.expectEqualStrings("info string error bad-move 9C.(N)Z\n", t.out.written());
}

test "setoption EndgameHash: a new size drops the table" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    t.engine.tt.deinit(t.engine.gpa);
    t.engine.tt = .{};
    try t.engine.tt.reset(t.engine.gpa, 1 << 20);
    try t.send("setoption name EndgameHash value 256");
    try testing.expect(t.engine.tt.slots.len > 0);
    try t.send("setoption name EndgameHash value 8");
    try testing.expectEqual(0, t.engine.tt.slots.len);
    try testing.expectEqual(8, t.engine.options.hash_mb);
}
