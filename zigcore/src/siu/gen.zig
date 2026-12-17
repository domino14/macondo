//! `go gen` (the best moves by static equity, or a filtering bot's
//! move) and the debug move lists `gen` and `gen raw`.

const std = @import("std");
const Writer = std.Io.Writer;
const Position = @import("../board/position.zig").Position;
const movegen = @import("../movegen/movegen.zig");
const Move = @import("../board/move.zig").Move;
const equity = @import("../equity/equity.zig");
const filter_mod = @import("../game/filter.zig");
const peg = @import("../preendgame/peg.zig");

const Error = @import("engine.zig").Error;
const Engine = @import("engine.zig").Engine;
const fail = @import("params.zig").fail;
const Params = @import("params.zig").Params;
const writeRack = @import("params.zig").writeRack;
const Ranked = @import("params.zig").Ranked;
const rankedMoves = @import("params.zig").rankedMoves;
const isAlso = @import("params.zig").isAlso;
const findMove = @import("params.zig").findMove;
const TestEngine = @import("testing.zig").TestEngine;

/// A filtering bot's costs and temperature (game/filter.zig), for `go
/// gen` and `autoplayer`: `softmax <temperature>`, `wordcost <p>`,
/// `longcost <p>`, `findslope <p>`. Null if `key` isn't one of them,
/// false for a bad value.
pub fn filterOption(params: *Params, key: []const u8, filt: *filter_mod.Filter) ?bool {
    const Key = enum { softmax, wordcost, longcost, findslope };
    const k = std.meta.stringToEnum(Key, key) orelse return null;
    const x = params.float(0, 1e9) orelse return false;
    switch (k) {
        .softmax => {
            if (!(x > 0)) return false;
            filt.temperature = x;
        },
        .wordcost => filt.costs.word = x,
        .longcost => filt.costs.long = x,
        .findslope => filt.costs.find_slope = x,
    }
    return true;
}

/// `go gen [top <n>]`: the best moves by static equity (score,
/// leave value, and the opening, pre-endgame and endgame adjustments).
/// With a filtering bot's options (filterOption, `commonwords
/// <lexicon>`, `twos 1`), its move (game/filter.zig), rolled from
/// `seed`; `trace 1` writes each move it could choose first.
pub fn goGen(self: *Engine, p: *const Position, params: *Params, out: *Writer) Error!void {
    var top: usize = 1;
    var also: std.ArrayList([]const u8) = .empty;
    defer also.deinit(self.gpa);
    var filt: filter_mod.Filter = .{};
    var common_name: ?[]const u8 = null;
    var seed: u64 = 1;
    var trace = false;
    while (params.it.next()) |key| {
        if (filterOption(params, key, &filt)) |ok| {
            if (!ok) return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "commonwords")) {
            common_name = params.it.next() orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "twos") or std.mem.eql(u8, key, "trace")) {
            const on = (try params.int(u1, 0, 1) orelse return fail(out, "bad-go", key)) == 1;
            if (key[1] == 'w') filt.twos = on else trace = on;
        } else if (std.mem.eql(u8, key, "seed")) {
            seed = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "also")) {
            try params.moves(self.gpa, &also);
        } else if (std.mem.eql(u8, key, "top")) {
            top = try params.int(usize, 1, 100_000) orelse return fail(out, "bad-go", key);
        } else if (std.mem.eql(u8, key, "movetime") or std.mem.eql(u8, key, "threads")) {
            // Answered at once, on one thread.
            _ = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
        } else if (!try params.ignore(key, out)) return fail(out, "bad-go", key);
    }
    var rack = p.racks[0];
    if (rack.num_tiles > p.board.rules.rack_size) return fail(out, "rack-too-big", "");
    if (common_name) |name| {
        const lex = self.store.lexicon(self.options.data_path, name) catch |err| return self.dataError(err, out);
        filt.common = lex.kwg;
    }
    if (filt.active()) {
        filt.game_lexicon = p.lexicon.kwg;
        filt.anagrams = p.lexicon.kwg.alpha;
        try self.provenance(p, out);
        return filteredGen(self, p, &filt, seed, trace, out);
    }
    try self.provenance(p, out);
    // OMGNums' moves come from its own generator, through rankedMoves.
    if (top == 1 and also.items.len == 0 and !p.omgnums) {
        var gen = movegen.Generator.init(self.gpa, @constCast(&p.board), p.lexicon.kwg, p.dist);
        defer gen.deinit();
        gen.word_map = p.word_map;
        gen.rit = p.rit;
        const ex = movegen.exchangeRules(p.unseenBy(0), p.lexiconName());
        gen.max_can_exchange = ex.max;
        const ctx = p.equityContext();
        const best = try gen.genBest(&rack, ex.allowed, &ctx);
        try writeGenLine(p, &best.move, best.equity, out);
        try out.writeAll("bestmove ");
        try best.move.formatOn(&p.board, p.dist, out);
        return out.writeAll("\n");
    }
    const ranked = try rankedMoves(self.gpa, p, top);
    defer self.gpa.free(ranked);
    var given: std.ArrayList(Move) = .empty;
    defer given.deinit(self.gpa);
    for (also.items) |text| try given.append(self.gpa, findMove(p, ranked, text) orelse return fail(out, "bad-move", text));
    for (ranked, 0..) |*r, i| {
        if (i < top or isAlso(given.items, &r.m)) try writeGenLine(p, &r.m, r.eq, out);
    }
    // Moves given that the list doesn't hold (placedPlay), after it.
    const ctx = p.equityContext();
    for (given.items) |*m| {
        for (ranked) |*r| {
            if (peg.sameMove(&r.m, m)) break;
        } else {
            const lv = m.leave(&p.racks[0], p.dist);
            try writeGenLine(p, m, if (m.kind == .pass) equity.static_pass_penalty else ctx.equity(m, &lv), out);
        }
    }
    try out.writeAll("bestmove ");
    if (ranked.len > 0) try ranked[0].m.formatOn(&p.board, p.dist, out) else try out.writeAll("pass");
    try out.writeAll("\n");
}

/// A filtering bot's move, from the moves by equity (in WordSmog, Go's
/// pool for one move); a pass if its list rules out every one.
fn filteredGen(self: *Engine, p: *const Position, filt: *const filter_mod.Filter, seed: u64, trace: bool, out: *Writer) Error!void {
    const ranked = try rankedMoves(self.gpa, p, 1);
    defer self.gpa.free(ranked);
    var prng: std.Random.DefaultPrng = .init(seed);
    var random = prng.random();
    const rolls: filter_mod.Rolls = .fromRandom(&random);
    const Trace = struct {
        p: *const Position,
        ranked: []const Ranked,
        out: *Writer,
        err: ?Writer.Error = null,

        pub fn look(t: *@This(), l: filter_mod.Look) void {
            t.write(l) catch |e| {
                t.err = e;
            };
        }

        fn write(t: *@This(), l: filter_mod.Look) Writer.Error!void {
            try t.out.writeAll("info filter move ");
            try t.ranked[l.index].m.formatOn(&t.p.board, t.p.dist, t.out);
            try t.out.print(" eq {d} cost {d} prob {d}\n", .{ t.ranked[l.index].eq, l.cost, l.prob });
        }
    };
    var tr: Trace = .{ .p = p, .ranked = ranked, .out = out };
    var weights: std.ArrayList(f64) = .empty;
    defer weights.deinit(self.gpa);
    const pick = if (trace)
        try filter_mod.choose(filt, &p.board, p.dist, ranked, rolls, &tr, &weights, self.gpa)
    else
        try filter_mod.choose(filt, &p.board, p.dist, ranked, rolls, null, &weights, self.gpa);
    if (tr.err) |e| return e;
    try out.writeAll("bestmove ");
    if (pick) |i| {
        try ranked[i].m.formatOn(&p.board, p.dist, out);
    } else try out.writeAll("pass");
    try out.writeAll("\n");
}

fn writeGenLine(p: *const Position, m: *const Move, eq: f64, out: *Writer) Writer.Error!void {
    try out.writeAll("info gen move ");
    try m.formatOn(&p.board, p.dist, out);
    try out.print(" score {d} eq {d} leave ", .{ m.score, eq });
    try writeRack(m.leave(&p.racks[0], p.dist), p.dist, out);
    try out.writeAll("\n");
}

/// Debug: `gen raw` lists every tile play for the player on turn in
/// the order the move generator makes them (rows, then columns; anchor
/// by anchor), with their scores, then `genok count <n>`. Searches that
/// keep the first of equal moves depend on this order.
pub fn printRawMoves(self: *Engine, out: *Writer) Error!void {
    const p = &(self.position orelse return fail(out, "no-position", ""));
    var gen = movegen.Generator.init(self.gpa, &p.board, p.lexicon.kwg, p.dist);
    defer gen.deinit();
    var rack = p.racks[0];
    try gen.genAll(&rack, false);
    var n: usize = 0;
    for (gen.plays.items) |*m| {
        if (m.kind != .play) continue;
        try out.writeAll("move ");
        try m.formatOn(&p.board, p.dist, out);
        try out.print(" score {d}\n", .{m.score});
        n += 1;
    }
    try out.print("genok count {d}\n", .{n});
}

/// Debug: every move for the player on turn with its score and static
/// equity (a pass gets the static pass penalty, as in the Go static
/// player's move list), best first, then `genok count <n>`.
pub fn printMoves(self: *Engine, out: *Writer) Error!void {
    const p = &(self.position orelse return fail(out, "no-position", ""));
    const ranked = try rankedMoves(self.gpa, p, 0);
    defer self.gpa.free(ranked);
    for (ranked) |*r| {
        try out.writeAll("move ");
        try r.m.formatOn(&p.board, p.dist, out);
        try out.print(" score {d} equity {d}\n", .{ r.m.score, r.eq });
    }
    try out.print("genok count {d}\n", .{ranked.len});
}

// Tests ----------------------------------------------------------------------

const testing = std.testing;

test "go gen, top and gen with equities" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("go gen");
    try t.send("go mystery");
    // The opening: FERAL and FARLE score 24, but FERAL puts a vowel next
    // to a double-letter square. The lexicon from the option.
    try t.send("setoption name Lexicon value NWL23");
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEFLR/ 0/0 0");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("go gen");
    try t.send("go gen top 3 movetime 10 bogus 1");
    try t.send("go gen top 3 depth 4");
    try t.send("go gen also 8D.FERAL");
    try t.send("gen");
    var lines = t.lines();
    try testing.expectEqualStrings("info string error no-position", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error unsupported-mode mystery", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info gen move 8D.FARLE score 24 eq 24 leave -", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("bestmove 8D.FARLE", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-go bogus", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string ignored depth", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info gen move 8D.FARLE score 24 eq 24 leave -", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info gen move 8D.FLARE score 24 eq 24 leave -", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info gen move 8D.FERAL score 24 eq 23.3 leave -", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("bestmove 8D.FARLE", TestEngine.nextLine(&lines));
    // The best, and the move given, though third.
    try testing.expectEqualStrings("info gen move 8D.FARLE score 24 eq 24 leave -", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info gen move 8D.FERAL score 24 eq 23.3 leave -", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("bestmove 8D.FARLE", TestEngine.nextLine(&lines));
    // gen: best first, FARLE before FLARE on the tiebreak (same score,
    // same square, F-A before F-L).
    try testing.expectEqualStrings("move 8D.FARLE score 24 equity 24", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("move 8D.FLARE score 24 equity 24", TestEngine.nextLine(&lines));
}

test "go gen as a filtering bot: common words, costs and a roll, a trace" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/7CAT5/15/15/15/15/15/15/15 BDEORST/ 0/0 0 lex NWL23;");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    // Common words only: DEBTORS down column K, making CATS, is the best
    // move (STROBED there makes CATE, not a common word).
    try t.send("go gen commonwords ECWL twos 1");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    // Level 1: a seeded roll picks a small play.
    try t.send("go gen softmax 4.9159 wordcost 9.326052133700504 longcost 46.170007928467186 findslope 17.36197562 seed 3");
    try t.send("go gen softmax 4.9159 wordcost 9.326052133700504 longcost 46.170007928467186 findslope 17.36197562 seed 3 trace 1");
    try t.send("go gen softmax 0");
    try t.send("go gen commonwords NOWORDS");
    var lines = t.lines();
    try testing.expectEqualStrings("bestmove K2.DEBTORS", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("bestmove I7.B(A)", TestEngine.nextLine(&lines));
    // The same roll, every move it could choose said first, with its cost
    // and probability: all of them, with no word list.
    var looked: usize = 0;
    var l = TestEngine.nextLine(&lines);
    while (std.mem.startsWith(u8, l, "info filter move ")) : (l = TestEngine.nextLine(&lines)) looked += 1;
    try testing.expectEqual(@as(usize, 1096), looked);
    try testing.expectEqualStrings("bestmove I7.B(A)", l);
    try testing.expectEqualStrings("info string error bad-go softmax", TestEngine.nextLine(&lines));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info string error data-not-found"));
}

test "go gen as a filtering bot: a long word is seven letters, in Spanish too" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // Spanish exchanges down to one tile in the bag; its four-letter plays
    // are no long words for all that: the long-word cost never applies.
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 CASA/ 0/0 0 lex FILE2017; ld spanish;");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("go gen longcost 100 seed 1 trace 1");
    var lines = t.lines();
    var l = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, l, "info filter move "));
    // The best move by equity, taken.
    try testing.expect(std.mem.endsWith(u8, l, " cost 0 prob 1"));
    var looked: usize = 0;
    while (std.mem.startsWith(u8, l, "info filter move ")) : (l = TestEngine.nextLine(&lines)) {
        try testing.expect(std.mem.indexOf(u8, l, " cost 0 ") != null);
        looked += 1;
    }
    try testing.expect(looked > 1);
    try testing.expect(std.mem.startsWith(u8, l, "bestmove "));
}

test "the move actually played: a vertical opening, a pass, a phony" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // The engine lists openings across only, by symmetry; a pass only when
    // there is nothing else; and no phony. Each is still the move played.
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEFOOTX/ 0/0 0 -lex CSW24");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("go gen also H8.AFOOT pass 8H.FOXTOEA");
    // AFOOT down from the centre scores as AFOOT across from it would.
    for ([_][]const u8{ "info gen move H8.AFOOT score 18 ", "info gen move pass score 0 ", "info gen move 8H.FOXTOEA score 86 " }) |want|
        try testing.expect(std.mem.indexOf(u8, t.out.written(), want) != null);
    // Simmed with the engine's own.
    try t.clear();
    try t.send("go sim candidates 2 iterations 4 depth 1 seed 1 also H8.AFOOT pass 8H.FOXTOEA");
    t.engine.waitSearch();
    for ([_][]const u8{ "info sim move H8.AFOOT ", "info sim move pass ", "info sim move 8H.FOXTOEA " }) |want|
        try testing.expect(std.mem.indexOf(u8, t.out.written(), want) != null);
    // Not placeable: off the centre, tiles not on the rack.
    try t.clear();
    try t.send("go gen also 9H.AFOOT");
    try t.send("go gen also H8.ZOOT");
    for ([_][]const u8{ "info string error bad-move 9H.AFOOT\n", "info string error bad-move H8.ZOOT\n" }) |want|
        try testing.expect(std.mem.indexOf(u8, t.out.written(), want) != null);
}

test "WordSmog: best plays, a given play checked, sims only" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/6CAT6/15/15/15/15/15/15/15 AEIRST?/ 0/0 0 -lex NWL23 -var wordsmog");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try testing.expectEqualStrings("", t.out.written());
    // The best: AEIRST with the blank as B, through CAT.
    try t.send("go gen top 2");
    var lines = t.lines();
    try testing.expectEqualStrings("info gen move 8A.AEIRST(CAT)b score 86 eq 86 leave -", TestEngine.nextLine(&lines));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info gen move 8A."));
    try testing.expectEqualStrings("bestmove 8A.AEIRST(CAT)b", TestEngine.nextLine(&lines));

    // A play outside the best hundred, taken on its own (CITS's tiles);
    // one whose tiles aren't on the rack, refused.
    try t.clear();
    try t.send("go sim candidates 1 iterations 4 depth 1 seed 1 also G8.(C)ITS");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info sim move G8.(C)ITS score 7 ") != null);
    try t.clear();
    try t.send("go sim candidates 1 iterations 4 also G8.(C)ZZ");
    try testing.expectEqualStrings("info string error bad-move G8.(C)ZZ\n", t.out.written());

    // No endgame or pre-endgame search: go auto sims.
    try t.clear();
    try t.send("go peg");
    try testing.expectEqualStrings("info string error unsupported-variant wordsmog\n", t.out.written());
    try t.clear();
    try t.send("position cgp 6QAT6/7RECANteR/2P11E/2FA2HOLING2C/2UN6AI1PO/2IT4DEBT1OM/3I2ADOS3OM/3R1FLAX2NIDI/3EWE1HYENA2T/1E1DAW3SOYUZ1/1E2G8O1/1JIVER5SNUB/1I3E6UKE/1T3E7S1/5L9 AIL/ 391/381 0 -lex NWL23 -var wordsmog");
    try t.send("go endgame");
    try testing.expectEqualStrings("info string error unsupported-variant wordsmog\n", t.out.written());
    try t.clear();
    try t.send("go auto movetime 2000");
    t.engine.waitSearch();
    lines = t.lines();
    try testing.expectEqualStrings("info string mode sim", TestEngine.nextLine(&lines));
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "\nbestmove ") != null);
}

test "OMGNums: no endgame, pre-endgame or inference search; go auto sims" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 123+=?×5/4567−=÷0 0/0 0 -var omgnums");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try testing.expectEqualStrings("", t.out.written());
    for ([_][]const u8{ "go endgame", "go peg", "go infer" }) |go| {
        try t.clear();
        try t.send(go);
        try testing.expectEqualStrings("info string error unsupported-variant omgnums\n", t.out.written());
    }
    try t.clear();
    try t.send("go auto movetime 500");
    t.engine.waitSearch();
    var lines = t.lines();
    try testing.expectEqualStrings("info string mode sim", TestEngine.nextLine(&lines));
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "\nbestmove ") != null);
}
