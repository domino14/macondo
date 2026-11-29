//! Macondo's filtering bots (ai/bot/filters.go): the weaker bot levels.
//! They go down the moves in order of equity and take the first that
//! passes, or pass if none does. A tile play passes when every word it
//! forms is on a common-word list (if the bot has one) and a roll comes in
//! under its findability: a base chance, times a lower one for each word
//! after the first, and for a long main word, times how findable its tiles
//! are (Zyzzyva's combinations) and a long-word chance. An exchange passes
//! on a roll under the base chance; a pass always does.
//!
//! The numbers come from the interface (Macondo keeps its table of bot
//! levels); the rolls come in through `Rolls`, one per move looked at.

const std = @import("std");
const tiles = @import("../data/tiles.zig");
const kwg_mod = @import("../data/kwg.zig");
const alpha = @import("../data/alpha.zig");
const board_mod = @import("../board/board.zig");
const move_mod = @import("../board/move.zig");
const MachineLetter = tiles.MachineLetter;
const LetterDistribution = tiles.LetterDistribution;
const Kwg = kwg_mod.Kwg;
const Board = board_mod.Board;
const Move = move_mod.Move;

pub const Findability = struct {
    base: f64,
    long: f64,
    parallel: f64,
};

pub const Filter = struct {
    /// Null: no findability rolls (the common-word bots of full strength).
    findability: ?Findability = null,
    /// The common-word list every formed word must be on, if any.
    common: ?Kwg = null,
    /// With a common-word list, also let through any word of this many
    /// letters or fewer in `game_lexicon` (Macondo's lexicon.Hybrid).
    twos: bool = false,
    /// The game's lexicon, for `twos`.
    game_lexicon: ?Kwg = null,
    /// WordSmog: a word is on a list when an anagram of it is.
    anagrams: bool = false,
    /// A main word this long or longer is a long word: the game's
    /// exchange limit (seven; one in Spanish), as Macondo has it.
    long_word: usize = 7,

    pub fn active(self: *const Filter) bool {
        return self.findability != null or self.common != null;
    }
};

/// The rolls, uniform in [0, 1): one per move looked at.
pub const Rolls = struct {
    ctx: *anyopaque,
    nextFn: *const fn (ctx: *anyopaque) f64,

    pub fn next(self: Rolls) f64 {
        return self.nextFn(self.ctx);
    }

    /// Rolls from a std.Random.
    pub fn fromRandom(r: *std.Random) Rolls {
        return .{ .ctx = r, .nextFn = struct {
            fn f(ctx: *anyopaque) f64 {
                const rr: *std.Random = @ptrCast(@alignCast(ctx));
                return rr.float(f64);
            }
        }.f };
    }
};

/// What the filter made of one move, for a trace.
pub const Look = struct {
    /// The move's index in the list.
    index: usize,
    /// Its chance of being taken (0 for a word off the list).
    chance: f64,
    roll: f64,
    taken: bool,
};

/// The index of the first of `moves` (best first; each with an `m: Move`
/// field) the filter takes, or null for a pass. `observer`, if given, is
/// called for each move looked at.
pub fn choose(f: *const Filter, b: *const Board, ld: *const LetterDistribution, moves: anytype, rolls: Rolls, observer: anytype) ?usize {
    const combos = SubCombos.init(ld);
    for (moves, 0..) |*r, i| {
        // A roll for every move, as Macondo draws one before looking.
        const roll = rolls.next();
        const c = chance(f, b, ld, &combos, &r.m);
        const taken = roll < c;
        if (@TypeOf(observer) != @TypeOf(null)) observer.look(.{ .index = i, .chance = c, .roll = roll, .taken = taken });
        if (taken) return i;
    }
    return null;
}

/// A move's chance of being taken. A pass's is 1 (its roll can't reach
/// it); an exchange's the base chance.
fn chance(f: *const Filter, b: *const Board, ld: *const LetterDistribution, combos: *const SubCombos, m: *const Move) f64 {
    const base = if (f.findability) |fd| fd.base else 1;
    switch (m.kind) {
        .pass => return 1,
        .exchange => return base,
        .play => {},
    }
    var words: Words = undefined;
    formedWords(b, m, &words);
    if (f.common) |common| {
        for (0..words.n) |w| {
            if (!onList(f, common, words.word(w))) return 0;
        }
    }
    const fd = f.findability orelse return 1;
    var ans = fd.base * std.math.pow(f64, fd.parallel, @floatFromInt(words.n - 1));
    const main = words.word(0);
    if (main.len >= f.long_word) {
        ans *= probableFindability(main.len, combos.combinations(ld, main, true)) * fd.long;
    }
    return ans;
}

fn onList(f: *const Filter, common: Kwg, word: []const MachineLetter) bool {
    if (f.anagrams) {
        var t: alpha.Tally = @splat(0);
        alpha.addWord(&t, word);
        if (hasAnagram(common, common.dawgRoot(), &t, word.len)) return true;
        if (!f.twos or word.len > 2) return false;
        const game = f.game_lexicon orelse return false;
        // The game's lexicon is its alpha DAWG.
        return alpha.accepts(&game, &t, tiles.max_alphabet_size);
    }
    if (common.acceptsWord(word)) return true;
    if (!f.twos or word.len > 2) return false;
    const game = f.game_lexicon orelse return false;
    return game.acceptsWord(word);
}

/// Whether some arrangement of the tallied letters (`left` of them) is a
/// word in the DAWG list at `node`.
fn hasAnagram(k: Kwg, node: u32, t: *alpha.Tally, left: usize) bool {
    if (node == 0) return false;
    var i = node;
    while (true) : (i += 1) {
        const tile = k.tile(i);
        if (tile != 0 and t[tile] > 0) {
            if (left == 1) {
                if (k.accepts(i)) return true;
            } else {
                t[tile] -= 1;
                const found = hasAnagram(k, k.arcIndex(i), t, left - 1);
                t[tile] += 1;
                if (found) return true;
            }
        }
        if (k.isEnd(i)) return false;
    }
}

/// The words a tile play forms, its main word first, letters undesignated
/// (Macondo's FormedWords).
pub const Words = struct {
    letters: [board_mod.max_dim + 1][board_mod.max_dim]MachineLetter,
    lens: [board_mod.max_dim + 1]u8,
    n: usize,

    pub fn word(self: *const Words, i: usize) []const MachineLetter {
        return self.letters[i][0..self.lens[i]];
    }
};

pub fn formedWords(b: *const Board, m: *const Move, out: *Words) void {
    out.n = 1;
    out.lens[0] = 0;
    const dr: usize = if (m.vertical) 1 else 0;
    const dc: usize = 1 - dr;
    for (m.tileSlice(), 0..) |ml, i| {
        const row = m.row + dr * i;
        const col = m.col + dc * i;
        if (ml == 0) {
            out.letters[0][out.lens[0]] = tiles.unblank(b.getLetter(row, col));
            out.lens[0] += 1;
            continue;
        }
        const letter = tiles.unblank(ml);
        out.letters[0][out.lens[0]] = letter;
        out.lens[0] += 1;
        // The word across the tile, in the other direction.
        const cr: isize = @intCast(dc);
        const cc: isize = @intCast(dr);
        var r0: isize = @intCast(row);
        var c0: isize = @intCast(col);
        while (b.posExists(r0 - cr, c0 - cc) and b.hasLetter(@intCast(r0 - cr), @intCast(c0 - cc))) {
            r0 -= cr;
            c0 -= cc;
        }
        var n: u8 = 0;
        var r = r0;
        var c = c0;
        while (b.posExists(r, c)) : ({
            r += cr;
            c += cc;
        }) {
            const here = r == row and c == col;
            if (!here and !b.hasLetter(@intCast(r), @intCast(c))) break;
            out.letters[out.n][n] = if (here) letter else tiles.unblank(b.getLetter(@intCast(r), @intCast(c)));
            n += 1;
        }
        if (n >= 2) {
            out.lens[out.n] = n;
            out.n += 1;
        }
    }
}

/// min(log10(combos) / (len - 1), 1).
fn probableFindability(word_len: usize, combos: u64) f64 {
    return @min(std.math.log10(@as(f64, @floatFromInt(combos))) / @as(f64, @floatFromInt(word_len - 1)), 1.0);
}

/// Binomial coefficients up to the most frequent letter's count, for
/// Zyzzyva's combinations (Macondo's createSubCombos).
const SubCombos = struct {
    max: usize,
    c: [max_freq + 1][max_freq + 1]u64,

    const max_freq = 64;

    fn init(ld: *const LetterDistribution) SubCombos {
        var s: SubCombos = .{ .max = 0, .c = undefined };
        for (ld.counts[0..ld.size]) |n| s.max = @max(s.max, n);
        s.max = @min(s.max, max_freq);
        for (0..s.max + 1) |i| {
            for (0..s.max + 1) |j| {
                s.c[i][j] = if (i == j or j == 0) 1 else if (i == 0) 0 else s.c[i - 1][j - 1] + s.c[i - 1][j];
            }
        }
        return s;
    }

    fn choose(s: *const SubCombos, n: usize, k: usize) u64 {
        if (n > s.max or k > s.max) return 0;
        return s.c[n][k];
    }

    /// The ways to draw the word's letters from the bag, with up to two of
    /// them blanks (Zyzzyva's, as Macondo has it).
    fn combinations(s: *const SubCombos, ld: *const LetterDistribution, word: []const MachineLetter, with_blanks: bool) u64 {
        var letters: [board_mod.max_dim]MachineLetter = undefined;
        var counts: [board_mod.max_dim]usize = undefined;
        var nl: usize = 0;
        for (word) |ml| {
            const j = std.mem.indexOfScalar(MachineLetter, letters[0..nl], ml) orelse blk: {
                letters[nl] = ml;
                counts[nl] = 0;
                nl += 1;
                break :blk nl - 1;
            };
            counts[j] += 1;
        }
        const product = struct {
            fn f(ss: *const SubCombos, l: *const LetterDistribution, ls: []const MachineLetter, cs: []const usize) u64 {
                var p: u64 = 1;
                for (ls, cs) |ml, k| p *%= ss.choose(l.counts[ml], k);
                return p;
            }
        }.f;
        var total = product(s, ld, letters[0..nl], counts[0..nl]);
        if (!with_blanks) return total;
        const blanks = ld.counts[0];
        // One blank.
        for (0..nl) |i| {
            counts[i] -= 1;
            total +%= s.choose(blanks, 1) *% product(s, ld, letters[0..nl], counts[0..nl]);
            counts[i] += 1;
        }
        // Two blanks.
        for (0..nl) |i| {
            counts[i] -= 1;
            for (i..nl) |j| {
                if (counts[j] == 0) continue;
                counts[j] -= 1;
                total +%= s.choose(blanks, 2) *% product(s, ld, letters[0..nl], counts[0..nl]);
                counts[j] += 1;
            }
            counts[i] += 1;
        }
        return total;
    }
};

// Tests ----------------------------------------------------------------------

const testing = std.testing;
const testdata = @import("../testing/testdata.zig");

const English = struct {
    ld: LetterDistribution,

    fn load() !English {
        const bytes = try testdata.loadFile("letterdistributions/english");
        defer testing.allocator.free(bytes);
        return .{ .ld = try LetterDistribution.parse(testing.allocator, "english", bytes) };
    }

    fn deinit(self: *English) void {
        self.ld.deinit(testing.allocator);
    }

    fn word(self: *const English, text: []const u8, buf: []MachineLetter) ![]const MachineLetter {
        return buf[0..try self.ld.toMachineLetters(text, buf)];
    }
};

// From Macondo's filters_test.go.
test "combinations" {
    var e = try English.load();
    defer e.deinit();
    const s = SubCombos.init(&e.ld);
    try testing.expectEqual(@as(u64, 1121), s.combinations(&e.ld, &.{ 1, 5, 8, 10 }, true));
    var buf: [16]MachineLetter = undefined;
    // AEHJ without blanks: 9 * 12 * 2 * 1.
    try testing.expectEqual(@as(u64, 216), s.combinations(&e.ld, try e.word("AEHJ", &buf), false));
    // QI: 1 * 9, then one blank for either letter (2 * (9 + 1)), then
    // both (1).
    try testing.expectEqual(@as(u64, 9 + 20 + 1), s.combinations(&e.ld, try e.word("QI", &buf), true));
    // More Zs than the bag has: only with blanks.
    try testing.expectEqual(@as(u64, 1), s.combinations(&e.ld, try e.word("ZZZ", &buf), true));
}

test "probable findability" {
    try testing.expectEqual(@as(f64, 1), probableFindability(7, 100_000_000));
    try testing.expectApproxEqAbs(@as(f64, 0.5), probableFindability(7, 1000), 1e-12);
    // No way to draw it: never found.
    try testing.expect(probableFindability(7, 0) < 0);
}

/// Rolls from a list, for tests.
const FixedRolls = struct {
    values: []const f64,
    i: usize = 0,

    fn rolls(self: *FixedRolls) Rolls {
        return .{ .ctx = self, .nextFn = struct {
            fn f(ctx: *anyopaque) f64 {
                const fr: *FixedRolls = @ptrCast(@alignCast(ctx));
                defer fr.i += 1;
                return fr.values[fr.i];
            }
        }.f };
    }
};

const Ranked = struct { m: Move };

fn playOn(p: anytype, text: []const u8) !Move {
    var parsed = try move_mod.parse(text, p.dist, p.board.dim);
    try parsed.resolveOn(&p.board);
    return parsed.move;
}

test "formed words" {
    var store = testdata.store();
    defer store.deinit();
    // CAT across at 8H; a play down through its A and one beside it.
    var p = try testdata.position(&store, "15/15/15/15/15/15/15/7CAT5/15/15/15/15/15/15/15 BDEORST/ 0/0 0 lex NWL23;");
    var words: Words = undefined;
    var buf: [16]MachineLetter = undefined;
    var e = try English.load();
    defer e.deinit();

    // Down column I through the A: the main word only.
    var m = try playOn(&p, "I7.B(A)D");
    formedWords(&p.board, &m, &words);
    try testing.expectEqual(@as(usize, 1), words.n);
    try testing.expectEqualSlices(MachineLetter, try e.word("BAD", &buf), words.word(0));

    // OD across under the A and the T: AO and TD down, phony or not.
    m = try playOn(&p, "9I.OD");
    formedWords(&p.board, &m, &words);
    try testing.expectEqual(@as(usize, 3), words.n);
    try testing.expectEqualSlices(MachineLetter, try e.word("OD", &buf), words.word(0));
    try testing.expectEqualSlices(MachineLetter, try e.word("AO", &buf), words.word(1));
    try testing.expectEqualSlices(MachineLetter, try e.word("TD", &buf), words.word(2));
}

test "common words, twos, findability and rolls" {
    var store = testdata.store();
    defer store.deinit();
    var p = try testdata.position(&store, "15/15/15/15/15/15/15/7CAT5/15/15/15/15/15/15/15 BDEORST/ 0/0 0 lex NWL23;");
    const ecwl = store.lexicon(testdata.data_path, "ECWL") catch return error.SkipZigTest;
    const moves = [_]Ranked{
        .{ .m = try playOn(&p, "9I.OD") }, // AO, TD: off any list
        .{ .m = try playOn(&p, "I7.B(A)D") }, // BAD: common
        .{ .m = Move.pass() },
    };
    var f: Filter = .{ .common = ecwl.kwg };
    var fr: FixedRolls = .{ .values = &.{ 0, 0, 0 } };
    try testing.expectEqual(@as(?usize, 1), choose(&f, &p.board, p.dist, &moves, fr.rolls(), null));
    try testing.expectEqual(@as(usize, 2), fr.i);

    // Findability: BAD (one word) at base 0.5: a roll of 0.6 misses it,
    // and the pass is taken.
    f.findability = .{ .base = 0.5, .long = 1, .parallel = 1 };
    fr = .{ .values = &.{ 0, 0.6, 0.99 } };
    try testing.expectEqual(@as(?usize, 2), choose(&f, &p.board, p.dist, &moves, fr.rolls(), null));
    fr = .{ .values = &.{ 0, 0.4, 0.99 } };
    try testing.expectEqual(@as(?usize, 1), choose(&f, &p.board, p.dist, &moves, fr.rolls(), null));

    // Twos: any two of the game's lexicon passes (OD), a phony doesn't
    // (AO), and a longer word must still be common.
    f = .{ .common = ecwl.kwg, .twos = true, .game_lexicon = p.lexicon.kwg };
    var words: Words = undefined;
    formedWords(&p.board, &moves[0].m, &words);
    try testing.expect(onList(&f, ecwl.kwg, words.word(0)));
    try testing.expect(!onList(&f, ecwl.kwg, words.word(1)));
    f.twos = false;
    try testing.expect(!onList(&f, ecwl.kwg, words.word(0)) or ecwl.kwg.acceptsWord(words.word(0)));
}

test "anagrams on a word list" {
    var store = testdata.store();
    defer store.deinit();
    const lex = store.lexicon(testdata.data_path, "NWL23") catch return error.SkipZigTest;
    var e = try English.load();
    defer e.deinit();
    var buf: [16]MachineLetter = undefined;
    for ([_]struct { []const u8, bool }{
        .{ "TAC", true }, // CAT, ACT
        .{ "RTSEAIN", true },
        .{ "QZ", false },
        .{ "ZZZZ", false },
    }) |case| {
        const w = try e.word(case[0], &buf);
        var t: alpha.Tally = @splat(0);
        alpha.addWord(&t, w);
        try testing.expectEqual(case[1], hasAnagram(lex.kwg, lex.kwg.dawgRoot(), &t, w.len));
    }
}
