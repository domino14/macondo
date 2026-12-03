//! Macondo's filtering bots (ai/bot/filters.go): the weaker bot levels.
//! A level values each move at its equity less what the move costs it to
//! find, in equity points: a cost for each word a tile play forms after the
//! first, and for a long main word (seven letters or more) a fixed cost and
//! one that grows as its tiles get harder to draw (Zyzzyva's combinations).
//! With a temperature it chooses by a softmax over the values, else it takes
//! the move of the highest value. A common-word list rules out any play
//! forming a word off it. The bot passes only with no other move: the move
//! list holds a pass only when there is no tile play or exchange, and a list
//! can rule out every play.
//!
//! The numbers come from the interface (Macondo keeps its table of bot
//! levels); the softmax's roll comes in through `Rolls`.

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

/// What a move costs a level to find, in equity points. Exchanges and
/// passes cost nothing.
pub const Costs = struct {
    /// Each word a tile play forms after the first.
    word: f64 = 0,
    /// A main word of `long_word` letters or more.
    long: f64 = 0,
    /// A long main word, for each unit of -ln of its probable findability:
    /// min(log10(draws) / (length - 1), 1), the draws counted Zyzzyva's way
    /// with up to two blanks.
    find_slope: f64 = 0,
};

pub const Filter = struct {
    costs: Costs = .{},
    /// Equity points per unit of log weight: move i is chosen with
    /// probability proportional to exp(v_i / temperature), v_i its equity
    /// less its costs. Null: the move of the highest value (of equals, the
    /// first by equity).
    temperature: ?f64 = null,
    /// The common-word list every formed word must be on, if any.
    common: ?Kwg = null,
    /// With a common-word list, also let through any word of this many
    /// letters or fewer in `game_lexicon` (Macondo's lexicon.Hybrid).
    twos: bool = false,
    /// The game's lexicon, for `twos`.
    game_lexicon: ?Kwg = null,
    /// WordSmog: a word is on a list when an anagram of it is.
    anagrams: bool = false,
    /// A main word this long or longer is a long word: seven letters, a
    /// full rack, in every game.
    long_word: usize = 7,

    pub fn active(self: *const Filter) bool {
        return self.temperature != null or self.common != null or !std.meta.eql(self.costs, Costs{});
    }
};

/// The rolls, uniform in [0, 1): one a turn, with a softmax.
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

/// A move the bot could choose, for a trace.
pub const Look = struct {
    /// The move's index in the list.
    index: usize,
    cost: f64,
    /// The probability it was chosen with (with no temperature, 1 for the
    /// move taken and 0 for the others).
    prob: f64,
    taken: bool,
};

/// The index of the move of `moves` (best first; each with an `m: Move`
/// and an `eq: f64` field) the bot chooses, or null for a pass when the
/// list rules out every move. `observer`, if given, is called for each
/// move it could choose. `scratch` holds the moves' values and weights.
pub fn choose(f: *const Filter, b: *const Board, ld: *const LetterDistribution, moves: anytype, rolls: Rolls, observer: anytype, scratch: *std.ArrayList(f64), gpa: std.mem.Allocator) std.mem.Allocator.Error!?usize {
    const combos = SubCombos.init(ld);
    scratch.clearRetainingCapacity();
    try scratch.ensureTotalCapacity(gpa, 2 * moves.len);
    var top: ?usize = null;
    for (moves, 0..) |*r, i| {
        const c = cost(f, b, ld, &combos, &r.m);
        scratch.appendAssumeCapacity(c);
        if (c == std.math.inf(f64)) continue;
        if (top == null or r.eq - c > moves[top.?].eq - scratch.items[top.?]) top = i;
    }
    const best = top orelse return null;
    const costs = scratch.items[0..moves.len];
    var pick = best;
    var sum: f64 = 1;
    if (f.temperature) |t| {
        const max = moves[best].eq - costs[best];
        sum = 0;
        for (moves, costs) |*r, c| {
            const w = if (c == std.math.inf(f64)) 0 else @exp((r.eq - c - max) / t);
            scratch.appendAssumeCapacity(w);
            sum += w;
        }
        const weights = scratch.items[moves.len..];
        const target = rolls.next() * sum;
        var acc: f64 = 0;
        for (weights, 0..) |w, i| {
            if (w == 0) continue;
            pick = i;
            acc += w;
            if (acc > target) break;
        }
    }
    if (@TypeOf(observer) != @TypeOf(null)) {
        for (costs, 0..) |c, i| {
            if (c == std.math.inf(f64)) continue;
            const prob = if (f.temperature != null) scratch.items[moves.len + i] / sum else @as(f64, @floatFromInt(@intFromBool(i == pick)));
            observer.look(.{ .index = i, .cost = c, .prob = prob, .taken = i == pick });
        }
    }
    return pick;
}

/// What a move costs the bot to find: infinite for a play forming a word
/// off its list.
fn cost(f: *const Filter, b: *const Board, ld: *const LetterDistribution, combos: *const SubCombos, m: *const Move) f64 {
    if (m.kind != .play) return 0;
    var words: Words = undefined;
    formedWords(b, m, &words);
    if (f.common) |common| {
        for (0..words.n) |w| {
            if (!onList(f, common, words.word(w))) return std.math.inf(f64);
        }
    }
    var c = f.costs.word * @as(f64, @floatFromInt(words.n - 1));
    const main = words.word(0);
    if (main.len >= f.long_word) {
        c += f.costs.long;
        if (f.costs.find_slope != 0) {
            const pf = probableFindability(main.len, combos.combinations(ld, main, true));
            // A word its tiles can't make is never found.
            c += if (pf > 0) -f.costs.find_slope * @log(pf) else std.math.inf(f64);
        }
    }
    return c;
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

const Ranked = struct { m: Move, eq: f64 = 0 };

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

test "common words, twos, costs, the best value" {
    var store = testdata.store();
    defer store.deinit();
    var p = try testdata.position(&store, "15/15/15/15/15/15/15/7CAT5/15/15/15/15/15/15/15 BDEORST/ 0/0 0 lex NWL23;");
    const ecwl = store.lexicon(testdata.data_path, "ECWL") catch return error.SkipZigTest;
    const moves = [_]Ranked{
        .{ .m = try playOn(&p, "9I.OD"), .eq = 10 }, // AO, TD: off any list
        .{ .m = try playOn(&p, "I7.B(A)D"), .eq = 0 }, // BAD: common
    };
    var scratch: std.ArrayList(f64) = .empty;
    defer scratch.deinit(testing.allocator);
    var fr: FixedRolls = .{ .values = &.{} };
    // No temperature: the best value, and no roll.
    var f: Filter = .{ .common = ecwl.kwg };
    try testing.expectEqual(@as(?usize, 1), try choose(&f, &p.board, p.dist, &moves, fr.rolls(), null, &scratch, testing.allocator));
    // Nothing on the list: a pass.
    try testing.expectEqual(@as(?usize, null), try choose(&f, &p.board, p.dist, moves[0..1], fr.rolls(), null, &scratch, testing.allocator));
    // OD makes three words: two extra at 4 points each leave it 2 points
    // ahead of BAD, at 6 each 2 behind.
    f = .{ .costs = .{ .word = 4 } };
    try testing.expectEqual(@as(?usize, 0), try choose(&f, &p.board, p.dist, &moves, fr.rolls(), null, &scratch, testing.allocator));
    f.costs.word = 6;
    try testing.expectEqual(@as(?usize, 1), try choose(&f, &p.board, p.dist, &moves, fr.rolls(), null, &scratch, testing.allocator));
    try testing.expectEqual(@as(usize, 0), fr.i);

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

test "softmax: probabilities by value, one roll, off-list words never" {
    var store = testdata.store();
    defer store.deinit();
    var p = try testdata.position(&store, "15/15/15/15/15/15/15/7CAT5/15/15/15/15/15/15/15 BDEORST/ 0/0 0 lex NWL23;");
    var scratch: std.ArrayList(f64) = .empty;
    defer scratch.deinit(testing.allocator);
    // Equities made up: at temperature 5, weights e^2, e^0, e^-1.
    const moves = [_]Ranked{
        .{ .m = try playOn(&p, "I7.B(A)D"), .eq = 10 },
        .{ .m = try playOn(&p, "I7.B(A)DE"), .eq = 0 },
        .{ .m = Move.pass(), .eq = -5 },
    };
    const sum: f64 = @exp(2.0) + 1 + @exp(-1.0);
    const p0 = @exp(2.0) / sum;
    const p1 = 1 / sum;
    var f: Filter = .{ .temperature = 5 };
    for ([_]struct { f64, usize }{
        .{ 0, 0 },
        .{ p0 - 1e-9, 0 },
        .{ p0 + 1e-9, 1 },
        .{ p0 + p1 + 1e-9, 2 },
        .{ 0.999999, 2 },
    }) |case| {
        var fr: FixedRolls = .{ .values = &.{case[0]} };
        try testing.expectEqual(@as(?usize, case[1]), try choose(&f, &p.board, p.dist, &moves, fr.rolls(), null, &scratch, testing.allocator));
        // One roll a turn.
        try testing.expectEqual(@as(usize, 1), fr.i);
    }

    const two = [_]Ranked{
        .{ .m = try playOn(&p, "9I.OD"), .eq = 0 }, // OD, AO, TD
        .{ .m = try playOn(&p, "I7.B(A)D"), .eq = 0 },
    };
    const expectSplit = struct {
        fn check(fl: *const Filter, pp: anytype, ms: []const Ranked, q0: f64, sc: *std.ArrayList(f64)) !void {
            var fr: FixedRolls = .{ .values = &.{q0 - 1e-9} };
            try testing.expectEqual(@as(?usize, 0), try choose(fl, &pp.board, pp.dist, ms, fr.rolls(), null, sc, testing.allocator));
            fr = .{ .values = &.{q0 + 1e-9} };
            try testing.expectEqual(@as(?usize, 1), try choose(fl, &pp.board, pp.dist, ms, fr.rolls(), null, sc, testing.allocator));
        }
    }.check;
    // Two extra words at 5 points each, at temperature 5: e^-2 against 1.
    f = .{ .costs = .{ .word = 5 }, .temperature = 5 };
    try expectSplit(&f, &p, &two, @exp(-2.0) / (@exp(-2.0) + 1), &scratch);
    // With long words from three letters, BAD is one, OD (two letters)
    // isn't: a long-word cost of 5 gives BAD e^-1.
    f = .{ .costs = .{ .long = 5 }, .temperature = 5, .long_word = 3 };
    try expectSplit(&f, &p, &two, 1.0 / (1.0 + @exp(-1.0)), &scratch);
    // The findability slope: 10 points a unit of -ln findability, at
    // temperature 5, weighs a long word by its findability squared.
    f = .{ .costs = .{ .find_slope = 10 }, .temperature = 5 };
    const long = [_]Ranked{
        .{ .m = try playOn(&p, "I7.B(A)D"), .eq = 0 },
        .{ .m = try playOn(&p, "K2.DEBTORS"), .eq = 0 },
    };
    var words: Words = undefined;
    formedWords(&p.board, &long[1].m, &words);
    const pf = probableFindability(7, SubCombos.init(p.dist).combinations(p.dist, words.word(0), true));
    try testing.expect(pf > 0 and pf < 1);
    try expectSplit(&f, &p, &long, 1 / (1 + pf * pf), &scratch);

    // A common-word list: OD's phony cross-words rule it out, whatever its
    // equity and the roll.
    const ecwl = store.lexicon(testdata.data_path, "ECWL") catch return error.SkipZigTest;
    const listed = [_]Ranked{
        .{ .m = try playOn(&p, "9I.OD"), .eq = 1000 },
        .{ .m = try playOn(&p, "I7.B(A)D"), .eq = 0 },
    };
    f = .{ .common = ecwl.kwg, .temperature = 5 };
    var fr: FixedRolls = .{ .values = &.{0} };
    try testing.expectEqual(@as(?usize, 1), try choose(&f, &p.board, p.dist, &listed, fr.rolls(), null, &scratch, testing.allocator));
}
