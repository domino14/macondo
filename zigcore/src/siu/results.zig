//! `result` queries of the last search, and the commands that print or
//! change the position: play, takeback, cgp, crosssets, winpct, leave,
//! mlvec, mleval.

const std = @import("std");
const Writer = std.Io.Writer;
const tiles = @import("../data/tiles.zig");
const board_mod = @import("../board/board.zig");
const ml_features = @import("../ml/features.zig");
const ml_evaluator = @import("../ml/evaluator.zig");
const cross_set = @import("../board/cross_set.zig");
const move_mod = @import("../board/move.zig");
const Position = @import("../board/position.zig").Position;
const sim_mod = @import("../montecarlo/sim.zig");
const summary_mod = @import("../montecarlo/summary.zig");

const Error = @import("engine.zig").Error;
const Engine = @import("engine.zig").Engine;
const fail = @import("params.zig").fail;
const parseRack = @import("params.zig").parseRack;
const Search = @import("sim.zig").Search;
const PegSearch = @import("peg.zig").PegSearch;
const inferQuery = @import("infer.zig").inferQuery;
const TestEngine = @import("testing.zig").TestEngine;

/// `result <kind> [<argument> ...]`: what the last search kept (SIU
/// section 8), then `resultok`.
pub fn result(self: *Engine, args: []const u8, out: *Writer) Error!void {
    defer out.writeAll("resultok\n") catch {};
    var it = std.mem.tokenizeAny(u8, args, " \t\r");
    const kind = it.next() orelse return fail(out, "bad-result", "");
    const Kind = enum { heatmap, followups, lanes, scores, tiles, outcomes, pegtiles, leave, leaves, leavetiles };
    const k = std.meta.stringToEnum(Kind, kind) orelse return fail(out, "unsupported-result", kind);
    const fin = self.finished orelse return fail(out, "no-result", "");
    switch (k) {
        .leave, .leaves, .leavetiles => return inferQuery(self, fin, k == .leave, k == .leavetiles, &it, out),
        .outcomes, .pegtiles => {
            if (fin.kind != .peg) return fail(out, "no-result", "");
            const ps: *PegSearch = @alignCast(@fieldParentPtr("bg", fin));
            const text = it.next() orelse return fail(out, "bad-result", "move");
            return ps.query(k == .pegtiles, text, out);
        },
        else => {},
    }
    if (fin.kind != .sim) return fail(out, "no-result", "");
    const s: *Search = @alignCast(@fieldParentPtr("bg", fin));
    if (s.summary == null) {
        if (s.sim.summary_failed) return fail(out, "no-result", "out-of-memory");
        s.summary = try s.sim.summaryOf(self.gpa) orelse return fail(out, "no-result", "no-summaries");
    }
    const sm = &s.summary.?;
    if (k == .tiles) {
        for (sm.tile_present, sm.tile_count, 0..) |n, c, ml| {
            if (n == 0) continue;
            try out.print("info tiles tile {s} present {d} count {d}\n", .{ s.dist.letter(@intCast(ml), false), n, c });
        }
        return out.print("info tiles racks {d}\n", .{sm.racks});
    }
    const given = it.next() orelse return fail(out, "bad-result", "move");
    const play = s.findPlay(given) orelse return fail(out, "bad-move", given);
    // The candidate as the engine writes it.
    var move_buf: [64]u8 = undefined;
    var mw: Writer = .fixed(&move_buf);
    try s.moves[play].formatOn(&s.board, s.dist, &mw);
    const text = mw.buffered();
    const ply_text = it.next() orelse return fail(out, "bad-result", "ply");
    const ply = std.fmt.parseInt(usize, ply_text, 10) catch return fail(out, "bad-result", ply_text);
    if (ply == 0 or ply > sm.plies) return fail(out, "bad-result", ply_text);
    const totals = sm.plyTotals(play, ply - 1);
    switch (k) {
        .heatmap => {
            try out.print("info heatmap move {s} ply {d} total {d} counts", .{ text, ply, totals.total });
            for (sm.heatMap(play, ply - 1)) |c| try out.print(" {d}", .{c});
            try out.writeAll("\n");
        },
        .scores => {
            try out.print("info scores move {s} ply {d} total {d} counts", .{ text, ply, totals.total });
            for (sm.scoreHistogram(play, ply - 1), 0..) |c, score| {
                if (c > 0) try out.print(" {d}:{d}", .{ score, c });
            }
            try out.writeAll("\n");
        },
        .lanes => {
            for (sm.laneStats(play, ply - 1), 0..) |*l, i| {
                if (l.count == 0) continue;
                try out.print("info lane move {s} ply {d} lane ", .{ text, ply });
                if (i < sm.dim) try out.print("{d}", .{i + 1}) else try out.print("{c}", .{@as(u8, @intCast('A' + i - sm.dim))});
                try out.print(" count {d} meanscore {d} maxscore {d} bingos {d} best ", .{ l.count, @as(f64, @floatFromInt(l.total_score)) / @as(f64, @floatFromInt(l.count)), l.max_score, l.bingos });
                try writePlayed(&l.best.?, s.dist, out);
                try out.writeAll("\n");
            }
            try out.print("info lanes move {s} ply {d} total {d} placements {d} single {d} scoreless {d}\n", .{ text, ply, totals.total, totals.placements, totals.single_tile, totals.scoreless });
        },
        .followups => {
            const fu = sm.followups(play, ply - 1) orelse return fail(out, "no-result", "ply");
            const sorted = try fu.sorted(self.gpa);
            defer self.gpa.free(sorted);
            for (sorted) |*f| {
                try out.print("info followup move {s} ply {d} reply ", .{ text, ply });
                try writePlayed(&f.shown, s.dist, out);
                try out.print(" count {d} score {d} bingo {d}\n", .{ f.count, f.score, @intFromBool(f.bingo) });
            }
            try out.print("info followups move {s} ply {d} total {d} other {d}\n", .{ text, ply, fu.total, fu.other });
        },
        else => unreachable,
    }
}

/// Debug: `play <move> [rack <tiles>]` plays a tile play for the player
/// on turn the way games and sims do, the cross-sets brought up to
/// date incrementally rather than worked out again; with `rack`, the
/// mover's rack afterwards (what they drew). Writes `playok score <s>`.
pub fn playMove(self: *Engine, args: []const u8, out: *Writer) Error!void {
    const p = &(self.position orelse return fail(out, "no-position", ""));
    var tokens = std.mem.tokenizeAny(u8, args, " \t\r");
    const text = tokens.next() orelse return fail(out, "bad-play", "");
    var parsed = move_mod.parse(text, p.dist, p.board.dim) catch return fail(out, "bad-play", text);
    parsed.resolveOn(&p.board) catch return fail(out, "bad-play", text);
    var rack: ?tiles.Rack = null;
    if (tokens.next()) |key| {
        if (!std.mem.eql(u8, key, "rack")) return fail(out, "bad-play", key);
        rack = parseRack(p.dist, tokens.next() orelse "") orelse return fail(out, "bad-play", "rack");
    }
    if (tokens.next() != null) return fail(out, "bad-play", "");
    if (self.cross_cache == null) self.cross_cache = try .init(self.gpa, cross_set.Cache.default_index_bits);
    var next = p.*;
    const score = next.playMove(&parsed, &self.cross_cache.?) orelse return fail(out, "bad-play", text);
    if (rack) |r| next.racks[1] = r;
    p.* = next;
    try out.print("playok score {d}\n", .{score});
}

/// Debug: `takeback [rack <tiles>]` takes the last move back (from the
/// CGP's lm or the last `play`), as inference does; with `rack`, the
/// rack of the player then on turn, which is otherwise unknown. Writes
/// `takebackok`.
pub fn takeBack(self: *Engine, args: []const u8, out: *Writer) Writer.Error!void {
    const p = &(self.position orelse return fail(out, "no-position", ""));
    var tokens = std.mem.tokenizeAny(u8, args, " \t\r");
    var rack: ?tiles.Rack = null;
    if (tokens.next()) |key| {
        if (!std.mem.eql(u8, key, "rack")) return fail(out, "bad-takeback", key);
        rack = parseRack(p.dist, tokens.next() orelse "") orelse return fail(out, "bad-takeback", "rack");
    }
    if (tokens.next() != null) return fail(out, "bad-takeback", "");
    var before = p.beforeLastMove() orelse return fail(out, "no-last-move", "");
    if (rack) |r| before.racks[0] = r;
    p.* = before;
    try out.writeAll("takebackok\n");
}

/// Debug: `cgp` writes the position's first four CGP fields (board,
/// racks, scores, turns without a score) as `cgp <fields>`.
pub fn printCgp(self: *Engine, out: *Writer) Writer.Error!void {
    const p = &(self.position orelse return fail(out, "no-position", ""));
    try out.writeAll("cgp ");
    try @import("../board/cgp.zig").writeFields(&p.board, p.dist, p.racks, p.scores, p.scoreless_turns, out);
    try out.writeAll("\n");
}

/// Debug: every square's cross-set, cross-score, anchor and extension
/// sets, in both directions, then `crosssetsok`.
pub fn printCrossSets(self: *Engine, out: *Writer) Writer.Error!void {
    const p = &(self.position orelse return fail(out, "no-position", ""));
    const b = &p.board;
    for (0..b.dim) |r| {
        for (0..b.dim) |c| {
            for ([_]board_mod.Direction{ .horizontal, .vertical }) |d| {
                try out.print("cs {d} {d} {c} set {x} score {d} anchor {d} lext {x} rext {x}\n", .{
                    r,                     c,                      @as(u8, if (d == .horizontal) 'h' else 'v'),
                    b.crossSet(r, c, d),   b.crossScore(r, c, d),  @intFromBool(b.isAnchor(r, c, d)),
                    b.leftExtSet(r, c, d), b.rightExtSet(r, c, d),
                });
            }
        }
    }
    try out.writeAll("crosssetsok\n");
}

/// Debug: `leave <tiles>` prints the value of keeping the tiles, from
/// the leave values the position's lexicon is played with (0 if none).
pub fn printWinPct(self: *Engine, args: []const u8, out: *Writer) Error!void {
    const table = self.store.winTable(self.options.data_path) catch |err| return self.dataError(err, out);
    return printWinPctFor(table, args, out);
}

/// Debug: `mlvec [oppbingo <n>] <move>`, the value net's features of
/// a move in the position (the opponent's turns since their last
/// bingo given, 0 if not): `mlvec planes` and the indexes of the board
/// planes' ones, `mlvec scalars` and the scalars' bits (hex f32s),
/// then `mlvecok`.
pub fn printMlVector(self: *Engine, args: []const u8, out: *Writer) Error!void {
    const p = &(self.position orelse return fail(out, "no-position", ""));
    var tokens = std.mem.tokenizeAny(u8, args, " \t\r");
    var hist: ml_features.History = .{};
    var text = tokens.next() orelse return fail(out, "bad-mlvec", "");
    if (std.mem.eql(u8, text, "oppbingo")) {
        const n = tokens.next() orelse return fail(out, "bad-mlvec", text);
        hist.opp_turns_since_bingo = std.fmt.parseInt(u32, n, 10) catch return fail(out, "bad-mlvec", n);
        text = tokens.next() orelse return fail(out, "bad-mlvec", "");
    }
    if (tokens.next() != null) return fail(out, "bad-mlvec", "");
    var parsed = move_mod.parse(text, p.dist, p.board.dim) catch return fail(out, "bad-mlvec", text);
    parsed.resolveOn(&p.board) catch return fail(out, "bad-mlvec", text);
    var m = parsed.move;
    if (m.kind == .play) m.score = m.scoreOn(&p.board, p.dist);
    const leave = m.leave(&p.racks[0], p.dist);
    var mls: [tiles.max_alphabet_size]tiles.MachineLetter = undefined;
    const n = leave.tiles(&mls);
    const leave_value: f64 = if (p.leaves) |klv| klv.leaveValue(mls[0..n]) else 0;
    const lay = ml_features.Layout.init(p.dist) catch return fail(out, "bad-mlvec", "distribution");
    const planes = try self.gpa.alloc(u8, lay.plane_len);
    defer self.gpa.free(planes);
    const fplanes = try self.gpa.alloc(f32, lay.plane_len);
    defer self.gpa.free(fplanes);
    const scalars = try self.gpa.alloc(f32, lay.num_scalars);
    defer self.gpa.free(scalars);
    const fscalars = try self.gpa.alloc(f32, lay.num_scalars);
    defer self.gpa.free(fscalars);
    const scratch = try self.gpa.create(board_mod.Board);
    defer self.gpa.destroy(scratch);
    ml_features.build(u8, &lay, p, &m, leave_value, hist, scratch, planes, scalars) catch return fail(out, "bad-mlvec", "board");
    ml_features.build(f32, &lay, p, &m, leave_value, hist, scratch, fplanes, fscalars) catch return fail(out, "bad-mlvec", "board");
    // The byte planes and the float planes are the same features.
    for (planes, fplanes) |b, f| std.debug.assert(@as(f32, @floatFromInt(b)) == f);
    std.debug.assert(std.mem.eql(f32, scalars, fscalars));
    try out.writeAll("mlvec planes");
    for (planes, 0..) |b, i| if (b != 0) try out.print(" {d}", .{i});
    try out.writeAll("\nmlvec scalars");
    for (scalars) |v| try out.print(" {x:0>8}", .{@as(u32, @bitCast(v))});
    try out.writeAll("\nmlvecok\n");
}

/// The value net of the option Model, for the position's lexicon;
/// null (and an error written) if there is none.
pub fn valueNet(self: *Engine, p: *const Position, model_in: []const u8, out: *Writer) Error!?*const ml_evaluator.Evaluator {
    const model = if (model_in.len > 0) model_in else self.options.model;
    if (model.len == 0) {
        try fail(out, "no-model", "");
        return null;
    }
    const on_triton = self.options.triton_url.len > 0;
    const backend = (if (on_triton) self.triton_backend else self.ml_backend) orelse {
        try fail(out, "no-model-backend", "");
        return null;
    };
    const ev = backend.open(.{
        .data_path = self.options.data_path,
        .lexicon = p.lexiconName(),
        .name = model,
        .version = if (self.options.model_version.len > 0 or on_triton) self.options.model_version else "1",
        .ort_library = self.options.onnx_library,
        .ort_threads = self.options.onnx_threads,
        .triton_url = self.options.triton_url,
        .triton_gzip = self.options.triton_gzip,
    }) catch |err| {
        try out.print("info string error model-failed {s} {t}: {s}\n", .{ model, err, backend.lastError() });
        return null;
    };
    const lay = ml_features.Layout.init(p.dist) catch {
        try out.print("info string error model-failed {s} distribution\n", .{model});
        return null;
    };
    if (!ev.fits(&lay)) {
        try out.print("info string error model-failed {s} BadModel: it takes {d} planes and {d} scalars; {s} positions have {d} and {d}\n", .{ model, ev.planes, ev.scalars, p.dist.name, lay.num_planes, lay.num_scalars });
        return null;
    }
    return ev;
}

/// `mleval [oppbingo <n>] <move> ...`, the value net's answers for
/// moves in the position, evaluated as one batch: `mleval <move> value
/// <v> spread <s> [oppbingoprob <b>] [oppscore <o>]` (the outputs' f32
/// bits in hex; spread 0 if the model has none, the others where it
/// has them) for each, then `mlevalok`.
pub fn printMlEval(self: *Engine, args: []const u8, out: *Writer) Error!void {
    const p = &(self.position orelse return fail(out, "no-position", ""));
    var tokens = std.mem.tokenizeAny(u8, args, " \t\r");
    var hist: ml_features.History = .{};
    var moves: std.ArrayList(move_mod.Move) = .empty;
    defer moves.deinit(self.gpa);
    var texts: std.ArrayList([]const u8) = .empty;
    defer texts.deinit(self.gpa);
    while (tokens.next()) |t| {
        if (std.mem.eql(u8, t, "oppbingo")) {
            const n = tokens.next() orelse return fail(out, "bad-mleval", t);
            hist.opp_turns_since_bingo = std.fmt.parseInt(u32, n, 10) catch return fail(out, "bad-mleval", n);
            continue;
        }
        var parsed = move_mod.parse(t, p.dist, p.board.dim) catch return fail(out, "bad-mleval", t);
        parsed.resolveOn(&p.board) catch return fail(out, "bad-mleval", t);
        var m = parsed.move;
        if (m.kind == .play) m.score = m.scoreOn(&p.board, p.dist);
        try moves.append(self.gpa, m);
        try texts.append(self.gpa, t);
    }
    if (moves.items.len == 0) return fail(out, "bad-mleval", "");
    const lay = ml_features.Layout.init(p.dist) catch return fail(out, "bad-mleval", "distribution");
    const ev = try valueNet(self, p, "", out) orelse return;
    const n = moves.items.len;
    const values = try self.gpa.alloc(f32, 4 * n);
    defer self.gpa.free(values);
    @memset(values, 0);
    const outs: ml_evaluator.Outputs = .{
        .value = values[0..n],
        .spread = values[n .. 2 * n],
        .opp_bingo_prob = values[2 * n .. 3 * n],
        .opp_score = values[3 * n ..],
    };
    var batch = ml_features.Batch.init(self.gpa, &lay, ev.board_bytes, n) catch return error.OutOfMemory;
    defer batch.deinit(self.gpa);
    for (moves.items, 0..) |*m, i| {
        const leave = m.leave(&p.racks[0], p.dist);
        var mls: [tiles.max_alphabet_size]tiles.MachineLetter = undefined;
        const k = leave.tiles(&mls);
        const leave_value: f64 = if (p.leaves) |klv| klv.leaveValue(mls[0..k]) else 0;
        batch.set(&lay, p, m, leave_value, hist, i) catch return fail(out, "bad-mleval", "board");
    }
    ev.eval(&batch.view(&lay, n), outs) catch |err| {
        try out.print("info string error model-failed {s} {t}\n", .{ self.options.model, err });
        return;
    };
    for (texts.items, 0..) |t, i| {
        try out.print("mleval {s} value {x:0>8} spread {x:0>8}", .{ t, @as(u32, @bitCast(outs.value[i])), @as(u32, @bitCast(outs.spread[i])) });
        if (ev.has(.opp_bingo_prob)) try out.print(" oppbingoprob {x:0>8}", .{@as(u32, @bitCast(outs.opp_bingo_prob[i]))});
        if (ev.has(.opp_score)) try out.print(" oppscore {x:0>8}", .{@as(u32, @bitCast(outs.opp_score[i]))});
        try out.writeByte('\n');
    }
    try out.writeAll("mlevalok\n");
}

pub fn printLeave(self: *Engine, args: []const u8, out: *Writer) Error!void {
    const p = &(self.position orelse return fail(out, "no-position", ""));
    const text = std.mem.trim(u8, args, " \t\r");
    var mls: [32]tiles.MachineLetter = undefined;
    const n = p.dist.toMachineLetters(text, &mls) catch return fail(out, "bad-tiles", text);
    for (mls[0..n]) |ml| if (tiles.isBlanked(ml)) return fail(out, "bad-tiles", text);
    std.mem.sort(tiles.MachineLetter, mls[0..n], {}, std.sort.asc(tiles.MachineLetter));
    const klv = p.leaves orelse return out.writeAll("leave 0\n");
    // The leave file holds f32s; print the f32 exactly.
    const v: f32 = @floatCast(klv.leaveValue(mls[0..n]));
    try out.print("leave {d}\n", .{v});
}

/// `winpct <spread> <unseen>`: the win table's chance of winning
/// `spread` ahead with `unseen` tiles unseen (the bag and the opponent's
/// rack), the spread clamped to the table's, as `winpct <p>`.
fn printWinPctFor(table: *const sim_mod.WinTable, args: []const u8, out: *Writer) Writer.Error!void {
    var it = std.mem.tokenizeAny(u8, args, " \t\r");
    const spread_text = it.next() orelse return fail(out, "bad-winpct", "");
    const unseen_text = it.next() orelse return fail(out, "bad-winpct", "");
    const spread = std.fmt.parseInt(i32, spread_text, 10) catch return fail(out, "bad-winpct", spread_text);
    const unseen = std.fmt.parseInt(i32, unseen_text, 10) catch return fail(out, "bad-winpct", unseen_text);
    if (unseen < 0 or unseen > sim_mod.max_win_unseen) return fail(out, "bad-winpct", unseen_text);
    const s = std.math.clamp(spread, -sim_mod.max_win_spread, sim_mod.max_win_spread);
    try out.print("winpct {d}\n", .{table.rows[@intCast(sim_mod.max_win_spread - s)][@intCast(unseen)]});
}

/// A move a rollout made, in SIU notation, with the letters it played
/// through in parentheses.
fn writePlayed(p: *const summary_mod.Played, ld: *const tiles.LetterDistribution, out: *Writer) Writer.Error!void {
    switch (p.kind) {
        .pass => return out.writeAll("pass"),
        .exchange => {
            try out.writeAll("ex.");
            for (p.tiles[0..p.len]) |ml| try out.writeAll(ld.letter(ml, false));
        },
        .play => {
            const col: u8 = 'A' + p.col;
            if (p.vertical) try out.print("{c}{d}.", .{ col, @as(u32, p.row) + 1 }) else try out.print("{d}{c}.", .{ @as(u32, p.row) + 1, col });
            var open = false;
            for (p.tiles[0..p.len], 0..) |ml, i| {
                const through = p.through >> @intCast(i) & 1 == 1;
                if (through != open) try out.writeByte(if (through) '(' else ')');
                open = through;
                try out.writeAll(ld.letter(ml, true));
            }
            if (open) try out.writeByte(')');
        },
    }
}

// Tests ----------------------------------------------------------------------

const testing = std.testing;

test "winpct: the win table's chance, the spread clamped" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("winpct 0 93");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("winpct 10000 7");
    try t.send("winpct -10000 7");
    try t.send("winpct 5 94");
    try t.send("winpct x 7");
    var lines = t.lines();
    const even = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, even, "winpct 0.5") or std.mem.startsWith(u8, even, "winpct 0.4"));
    try testing.expectEqualStrings("winpct 1", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("winpct 0", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-winpct 94", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-winpct x", TestEngine.nextLine(&lines));
}

test "result queries after a sim and a pre-endgame" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("result tiles");
    try t.send("position cgp 15/15/15/15/15/15/15/5TURnERY3/15/15/15/15/15/15/15 BEIMOQS/ 0/76 0 -lex NWL20");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("go sim depth 2 candidates 3 iterations 40");
    t.engine.waitSearch();
    try t.clear();
    try t.send("result heatmap G6.SQ(U)IB 1");
    try t.send("result lanes G6.SQ(U)IB 2");
    try t.send("result followups G6.SQ(U)IB 1");
    try t.send("result scores G6.SQ(U)IB 1");
    try t.send("result tiles");
    try t.send("result heatmap G6.SQ(U)IB 3");
    try t.send("result heatmap 8D.BOMB 1");
    try t.send("result outcomes G6.SQ(U)IB");
    var lines = t.lines();
    const heat = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, heat, "info heatmap move G6.SQ(U)IB ply 1 total 40 counts "));
    var sum: u64 = 0;
    var it = std.mem.tokenizeScalar(u8, heat[std.mem.indexOf(u8, heat, "counts ").? + "counts ".len ..], ' ');
    var squares: usize = 0;
    while (it.next()) |c| : (squares += 1) sum += try std.fmt.parseInt(u64, c, 10);
    try testing.expectEqual(225, squares);
    try testing.expect(sum >= 40);
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));
    var l = TestEngine.nextLine(&lines);
    while (std.mem.startsWith(u8, l, "info lane ")) l = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, l, "info lanes move G6.SQ(U)IB ply 2 total 40 placements "));
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));
    l = TestEngine.nextLine(&lines);
    while (std.mem.startsWith(u8, l, "info followup ")) l = TestEngine.nextLine(&lines);
    try testing.expectEqualStrings("info followups move G6.SQ(U)IB ply 1 total 40 other 0", l);
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info scores move G6.SQ(U)IB ply 1 total 40 counts "));
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));
    l = TestEngine.nextLine(&lines);
    while (std.mem.startsWith(u8, l, "info tiles tile ")) l = TestEngine.nextLine(&lines);
    try testing.expectEqualStrings("info tiles racks 120", l);
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-result 3", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-move 8D.BOMB", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error no-result", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));

    // A pre-endgame: one tile in the bag, the opponent known to hold five
    // of the eight unseen (ACEIS; the bag holds one of AUY): each play's
    // orderings, and the orderings by the tile drawn.
    try t.send("position cgp 15/3Q7U3/3U2TAURINE2/1CHANSONS2W3/2AI6JO3/DIRL1PO3IN3/E1D2EF3V4/F1I2p1TRAIK3/O1L2T4E4/ABy1PIT2BRIG2/ME1MOZELLE5/1GRADE1O1NOH3/WE3R1V7/AT5E7/G6D7 ENOSTXY/ACEIS 356/378 0 lex NWL20;");
    try t.send("go peg depth 1");
    t.engine.waitSearch();
    try t.clear();
    try t.send("result outcomes N3.STEY");
    try t.send("result pegtiles N3.STEY");
    try t.send("result heatmap N3.STEY 1");
    lines = t.lines();
    var orderings: u64 = 0;
    l = TestEngine.nextLine(&lines);
    while (std.mem.startsWith(u8, l, "info outcome move N3.STEY bag ")) : (l = TestEngine.nextLine(&lines)) {
        orderings += try std.fmt.parseInt(u64, l[std.mem.lastIndexOfScalar(u8, l, ' ').? + 1 ..], 10);
    }
    // The A, the U or the Y in the bag.
    try testing.expectEqual(3, orderings);
    try testing.expectEqualStrings("resultok", l);
    // STEY draws the bag's one tile: each ordering counts once.
    var by_tile: u64 = 0;
    l = TestEngine.nextLine(&lines);
    while (std.mem.startsWith(u8, l, "info pegtile move N3.STEY tile ")) : (l = TestEngine.nextLine(&lines)) {
        var f = std.mem.tokenizeScalar(u8, l, ' ');
        var k: usize = 0;
        while (f.next()) |tok| : (k += 1) {
            if (k == 7 or k == 9 or k == 11) by_tile += try std.fmt.parseInt(u64, tok, 10);
        }
    }
    try testing.expectEqual(3, by_tile);
    try testing.expectEqualStrings("resultok", l);
    try testing.expectEqualStrings("info string error no-result", TestEngine.nextLine(&lines));
}

test "result leave, leaves and leavetiles: a read's leaves after it" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // Nothing read yet.
    try t.send("result leavetiles");
    try testing.expectEqualStrings("info string error no-result\nresultok\n", t.out.written());
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 -lex NWL20 moves 8H.ZA");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.clear();
    try t.send("go infer budget 20 top 2");
    t.engine.waitSearch();
    var lines = t.lines();
    const summary = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, summary, "info infer leaves "));
    try testing.expect(std.mem.indexOf(u8, summary, " bits ") != null);
    // Each leave with its rank, prior and likelihood, and where its
    // weight came from.
    const first = try testing.allocator.dupe(u8, TestEngine.nextLine(&lines));
    defer testing.allocator.free(first);
    try testing.expect(std.mem.indexOf(u8, first, " weight 1 rank 1 prior ") != null);
    try testing.expect(std.mem.endsWith(u8, first, " imputed 1") or std.mem.indexOf(u8, first, " measured ") != null);
    try testing.expect(std.mem.indexOf(u8, TestEngine.nextLine(&lines), " rank 2 ") != null);
    try testing.expectEqualStrings("bestmove none", TestEngine.nextLine(&lines));
    var fields = std.mem.tokenizeScalar(u8, first, ' ');
    for (0..3) |_| _ = fields.next();
    const top_leave = fields.next().?;

    // Any leave, after the read: the top one as listed, ones they can't
    // have kept.
    try t.clear();
    var cmd: [64]u8 = undefined;
    try t.send(try std.fmt.bufPrint(&cmd, "result leave {s} ZZZZZ QQ", .{top_leave}));
    lines = t.lines();
    try testing.expectEqualStrings(first, TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info infer leave ZZZZZ excluded impossible", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info infer leave QQ excluded impossible", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));

    // The likeliest leaves holding some tiles, and their chance.
    try t.clear();
    try t.send(try std.fmt.bufPrint(&cmd, "result leaves contains {s} top 1", .{top_leave[0..1]}));
    lines = t.lines();
    try testing.expectEqualStrings(first, TestEngine.nextLine(&lines));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info infer matched "));
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));
    try t.clear();
    try t.send("result leaves contains Z");
    try testing.expectEqualStrings("info infer matched 0 prob 0\nresultok\n", t.out.written());

    // Each tile's chance of being kept: five tiles expected in all.
    try t.clear();
    try t.send("result leavetiles");
    lines = t.lines();
    var expected: f64 = 0;
    while (lines.next()) |l| {
        if (std.mem.eql(u8, l, "resultok")) break;
        var f = std.mem.tokenizeScalar(u8, l, ' ');
        try testing.expectEqualStrings("info", f.next().?);
        try testing.expectEqualStrings("infer", f.next().?);
        try testing.expectEqualStrings("leavetile", f.next().?);
        _ = f.next();
        try testing.expectEqualStrings("prob", f.next().?);
        const prob = try std.fmt.parseFloat(f64, f.next().?);
        try testing.expect(prob > 0 and prob <= 1 + 1e-9);
        try testing.expectEqualStrings("expected", f.next().?);
        expected += try std.fmt.parseFloat(f64, f.next().?);
    }
    try testing.expectApproxEqAbs(5, expected, 1e-9);

    // Bad tiles, and a sim's results asked of a read.
    try t.clear();
    try t.send("result leave A1");
    try t.send("result heatmap 8H.ZA 1");
    try testing.expectEqualStrings("info string error bad-tiles A1\nresultok\ninfo string error no-result\nresultok\n", t.out.written());

    // A sim's own read answers the same queries; a sim without one doesn't.
    try t.clear();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 /AEINRST 0/0 0 -lex NWL20 moves 8H.ZA");
    try t.send("go sim inferbudget 10 candidates 2 iterations 4 depth 1 seed 1");
    t.engine.waitSearch();
    try t.clear();
    try t.send("result leaves top 1");
    lines = t.lines();
    try testing.expect(std.mem.indexOf(u8, TestEngine.nextLine(&lines), " rank 1 prior ") != null);
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info infer matched "));
    try t.clear();
    try t.send("go sim candidates 2 iterations 4 depth 1 seed 1");
    t.engine.waitSearch();
    try t.clear();
    try t.send("result leavetiles");
    try testing.expectEqualStrings("info string error no-result\nresultok\n", t.out.written());
}
