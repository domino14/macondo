//! The leave census on one board: how much each set of kept tiles is worth
//! there, exactly, against the leaves of the generation before (gen.zig
//! averages the boards).
//!
//! First the board's play scores: for every multiset P of at most a rack's
//! tiles, the best score of a play placing exactly P, from the tiles not
//! on the board, found in one move generation with the whole pool as the
//! rack (Generator.genCensus), each word spelled once and its blank
//! spellings recorded by arithmetic (recordBlankVariants). Any group of
//! tiles can be exchanged away for nothing, so no play score is below 0.
//!
//! Then each full rack R the pool can deal is valued as the best
//! play_scores[P] + leave[K] over its splits R = P + K, and that value,
//! weighted by the ways to draw R, is added to every subrack of R
//! (apportion). A leave's value on the board is its racks' weighted mean.
//!
//! Port of MAGPIE's census (src/impl/census.c, census_play_scores.c),
//! itself a port of Andy Kurnia's in wolges (src/census.rs; the method and
//! its measurements are in lab/leavegen.txt). Values are in thousandths of
//! a point, as MAGPIE's Equity, so that results can be compared.

const std = @import("std");
const Allocator = std.mem.Allocator;
const tiles = @import("../data/tiles.zig");
const board_mod = @import("../board/board.zig");
const movegen = @import("../movegen/movegen.zig");
const lattice_mod = @import("lattice.zig");
const Lattice = lattice_mod.Lattice;
const AddTable = lattice_mod.AddTable;
const MachineLetter = tiles.MachineLetter;
const Rack = tiles.Rack;

pub const max_letters = lattice_mod.max_letters;
const rack_size = movegen.rack_tile_limit;

/// Below every reachable equity, and far enough above minInt that adding a
/// leave to it can't overflow.
pub const unplayable: i32 = std.math.minInt(i32) / 2;

/// A placed tile of a play, for recordBlankVariants: its letter and how
/// much the play's score drops if that tile is a blank.
pub const PlacedTile = struct {
    ml: MachineLetter,
    blank_drop: i32,
};

/// The tiles not on the board: the distribution less every board tile, a
/// played blank counting as a blank (racks are unseen).
pub fn unseenTally(ld: *const tiles.LetterDistribution, b: *const board_mod.Board, out: []u8) void {
    for (0..ld.size) |ml| out[ml] = ld.counts[ml];
    for (0..b.dim) |row| {
        for (0..b.dim) |col| {
            const on = b.getLetter(row, col);
            if (on == 0) continue;
            const t: usize = if (tiles.isBlanked(on)) 0 else on;
            if (out[t] > 0) out[t] -= 1;
        }
    }
}

const BlankRun = struct {
    ml: MachineLetter,
    start: u8,
    count: u8,
    /// How many of the run must be blanks, for want of real copies.
    forced: u8,
};

const BlankContext = struct {
    l: *const Lattice,
    play_scores: []i32,
    real_score: i32,
    placed: []const PlacedTile,
    runs: []const BlankRun,
};

/// Records, into play_scores, every way a play could be spelled with
/// blanks: play_scores[rank of the placed multiset] = max(itself, score).
/// The play was generated with a blank only where no real copy of its
/// letter is left, and real_score counts every placed tile at face value.
/// Blanking a placed tile only removes its own face value (a blank keeps
/// every multiplier and the bingo), so the drops are independent and add
/// up; for each count of blanks spent on one letter, the cheapest
/// positions are blanked first. `unseen[ml]` is the pool's count of each
/// letter, and num_blanks the blanks it can spend on one play. Sorts
/// `placed`.
pub fn recordBlankVariants(l: *const Lattice, play_scores: []i32, real_score: i32, placed: []PlacedTile, unseen: []const u8, num_blanks: usize) void {
    if (placed.len == 0 or placed.len > l.rack_size) return;
    std.sort.insertion(PlacedTile, placed, {}, struct {
        fn lt(_: void, a: PlacedTile, b: PlacedTile) bool {
            if (a.ml != b.ml) return a.ml < b.ml;
            return a.blank_drop < b.blank_drop;
        }
    }.lt);
    var runs: [max_letters]BlankRun = undefined;
    var n_runs: usize = 0;
    var total_forced: usize = 0;
    var i: usize = 0;
    while (i < placed.len) {
        const ml = placed[i].ml;
        const start = i;
        while (i < placed.len and placed[i].ml == ml) i += 1;
        const count = i - start;
        const real_available = @min(unseen[ml], l.rack_size);
        const forced = if (count > real_available) count - real_available else 0;
        total_forced += forced;
        runs[n_runs] = .{ .ml = ml, .start = @intCast(start), .count = @intCast(count), .forced = @intCast(forced) };
        n_runs += 1;
    }
    if (total_forced > num_blanks) return;
    const ctx: BlankContext = .{ .l = l, .play_scores = play_scores, .real_score = real_score, .placed = placed, .runs = runs[0..n_runs] };
    blankVariants(&ctx, @as(isize, @intCast(n_runs)) - 1, num_blanks - total_forced, 0, 0, 0, 0);
}

/// Chooses the blanks of runs run_idx and before; the runs after are
/// chosen. The blank sorts before every letter, so the tiles at or after a
/// run's letter are the real copies of it and of the runs after it,
/// real_after of them, and those runs' rank terms sum to rank_terms.
fn blankVariants(ctx: *const BlankContext, run_idx: isize, leftover: usize, blanks_total: usize, drop_total: i32, real_after: usize, rank_terms: u32) void {
    const l = ctx.l;
    if (run_idx < 0) {
        const n = blanks_total + real_after;
        const r = @as(u32, @intCast(l.size_offsets[n])) + rank_terms + l.rankTerm(0, n, blanks_total);
        const value = ctx.real_score - drop_total;
        if (value > ctx.play_scores[r]) ctx.play_scores[r] = value;
        return;
    }
    const run = &ctx.runs[@intCast(run_idx)];
    const max_extra = @min(run.count - run.forced, leftover);
    var run_drop: i32 = 0;
    for (ctx.placed[run.start .. run.start + run.forced]) |p| run_drop += p.blank_drop;
    for (0..max_extra + 1) |extra| {
        if (extra > 0) run_drop += ctx.placed[run.start + run.forced + extra - 1].blank_drop;
        const in_run = run.forced + extra;
        const real = run.count - in_run;
        blankVariants(ctx, run_idx - 1, leftover - extra, blanks_total + in_run, drop_total + run_drop, real_after + real, rank_terms + l.rankTerm(run.ml, real_after + real, real));
    }
}

/// What genCensus's plays raise: the lattice's play scores, over the pool
/// `unseen`, with num_blanks blanks to spell with.
const PlayScoresSink = struct {
    l: *const Lattice,
    play_scores: []i32,
    unseen: []const u8,
    num_blanks: usize,
    plays: u64 = 0,

    fn record(ctx: *anyopaque, placed: []const movegen.CensusTile, score: i32, word_mul: i32) void {
        const self: *PlayScoresSink = @ptrCast(@alignCast(ctx));
        self.plays += 1;
        var p: [rack_size]PlacedTile = undefined;
        for (placed, 0..) |t, i| {
            // A blank keeps every multiplier: only its own face value
            // comes off, in the main word and in its cross word.
            p[i] = .{ .ml = t.ml, .blank_drop = 1000 * t.letter_score * (word_mul + t.cross_word_mul) };
        }
        recordBlankVariants(self.l, self.play_scores, 1000 * score, p[0..placed.len], self.unseen, self.num_blanks);
    }
};

/// Raises play_scores[P], for every multiset P of at most a rack's tiles,
/// to the best score of a play placing exactly P, drawing its tiles from
/// `unseen`. The caller starts play_scores at 0 (exchanging P away) or at
/// `unplayable`. `gen` must be set up for the board (cross-sets and
/// anchors up to date) and its lexicon. Returns the number of plays found.
pub fn buildPlayScores(gen: *movegen.Generator, l: *const Lattice, unseen: []const u8, play_scores: []i32) u64 {
    var pool: Rack = .{};
    for (0..l.num_letters) |ml| {
        for (0..@min(unseen[ml], rack_size)) |_| pool.add(@intCast(ml));
    }
    var sink: PlayScoresSink = .{ .l = l, .play_scores = play_scores, .unseen = unseen, .num_blanks = @min(unseen[0], rack_size) };
    gen.genCensus(&pool, .{ .ctx = &sink, .record = PlayScoresSink.record });
    return sink.plays;
}

/// A subrack's sums over the racks it is in: their weighted best values and
/// their weights.
pub const Sums = struct {
    num: f64 = 0,
    den: f64 = 0,
};

/// From a pool of this many unseen tiles the superset sum (one sweep of the
/// lattice a letter) apportions faster than pushing each drawable rack into
/// its subracks; wolges timed the crossover on English. Both give the same
/// sums but for the order of their additions, so the switch is MAGPIE's.
pub const superset_sum_pool_min = 36;

pub const ApportionArgs = struct {
    l: *const Lattice,
    add_table: *const AddTable,
    /// play_scores[P]: the best score of a play placing exactly P, never
    /// below 0.
    play_scores: []const i32,
    /// leave[K]: the value of keeping K, from the generation before.
    leave: []const i32,
    /// The board's unseen pool.
    unseen: []const u8,
    /// Whether every leave value is 0.
    null_leave: bool,
    /// Seed the full racks and fold them down with a superset sum, instead
    /// of pushing every drawable rack into its subracks.
    superset_sum: bool,
};

const LetterCount = struct { ml: usize, count: usize };

const Apportion = struct {
    args: *const ApportionArgs,
    suffix_capacity: [max_letters + 1]u32,
    sums: []Sums,
    /// Each full rack's best, filled beforehand (max over subsets), or
    /// null to search each rack's splits.
    rack_best: ?[]const i32,
    letters: [max_letters]LetterCount = undefined,

    /// The best play_scores[P] + leave[K] over the splits of the rack's
    /// first letter_idx nonzero letters, P and K holding the rest so far.
    fn bestSplit(self: *const Apportion, letter_idx: usize, played_index: u32, keep_index: u32, best: *i32) void {
        const a = self.args;
        if (letter_idx == 0) {
            const v = a.play_scores[played_index] + a.leave[keep_index];
            if (v > best.*) best.* = v;
            return;
        }
        const letter = self.letters[letter_idx - 1];
        var played = played_index;
        for (0..letter.count + 1) |played_count| {
            var keep = keep_index;
            for (0..letter.count - played_count) |_| keep = a.add_table.add(keep, letter.ml);
            self.bestSplit(letter_idx - 1, played, keep, best);
            if (played_count < letter.count) played = a.add_table.add(played, letter.ml);
        }
    }

    /// Adds the rack's weighted value to every subrack of its first
    /// letter_idx nonzero letters.
    fn toSubracks(self: *Apportion, letter_idx: usize, subrack_index: u32, weight: f64, weighted: f64) void {
        if (letter_idx == 0) {
            self.sums[subrack_index].num += weighted;
            self.sums[subrack_index].den += weight;
            return;
        }
        const letter = self.letters[letter_idx - 1];
        var index = subrack_index;
        for (0..letter.count + 1) |c| {
            self.toSubracks(letter_idx - 1, index, weight, weighted);
            if (c < letter.count) index = self.args.add_table.add(index, letter.ml);
        }
    }

    /// Every full rack the pool can deal, `remaining` tiles still to draw
    /// from letter ml on: weight is the ways to draw what is drawn so far,
    /// index its rank, n_letters its nonzero letters so far.
    fn drawable(self: *Apportion, ml: usize, remaining: usize, weight: f64, index: u32, n_letters: usize) void {
        const a = self.args;
        if (remaining == 0) {
            var best: i32 = undefined;
            if (self.rack_best) |rb| {
                best = rb[index];
            } else {
                best = unplayable;
                self.bestSplit(n_letters, 0, 0, &best);
            }
            const b: f64 = @floatFromInt(best);
            if (a.superset_sum) {
                // Seeds the superset sum at the full rack.
                self.sums[index] = .{ .num = weight * b, .den = weight };
            } else {
                self.toSubracks(n_letters, 0, weight, weight * b);
            }
            return;
        }
        if (ml == a.l.num_letters or self.suffix_capacity[ml] < remaining) return;
        self.drawable(ml + 1, remaining, weight, index, n_letters);
        const unseen: usize = a.unseen[ml];
        const capacity = @min(unseen, remaining);
        var binomial: f64 = 1.0;
        var drawn = index;
        for (1..capacity + 1) |count| {
            binomial = binomial * @as(f64, @floatFromInt(unseen - count + 1)) / @as(f64, @floatFromInt(count));
            drawn = a.add_table.add(drawn, ml);
            self.letters[n_letters] = .{ .ml = ml, .count = count };
            self.drawable(ml + 1, remaining - count, weight * binomial, drawn, n_letters + 1);
        }
    }

    /// Folds every multiset's sums into each of its subsets, one sweep of
    /// the lattice a letter.
    fn sumOverSupersets(self: *Apportion) void {
        const at = self.args.add_table;
        const full = self.args.l.fullRackStart();
        for (0..self.args.l.num_letters) |ml| {
            var index = full;
            while (index > 0) {
                index -= 1;
                const sup = at.add(index, ml);
                self.sums[index].num += self.sums[sup].num;
                self.sums[index].den += self.sums[sup].den;
            }
        }
    }
};

/// For every full rack R the board's pool can deal, best(R) is the largest
/// play_scores[P] + leave[K] over R = P + K, and its weight w(R) the number
/// of ways to draw R from the pool. Adds w(R) * best(R) to sums[S].num and
/// w(R) to sums[S].den for every subrack S of R, the empty set and R
/// included. `sums` must start at zero; rack_best is scratch, one entry a
/// multiset. Port of census_apportion without its scatter, which finds the
/// same bests faster: the racks' splits are searched (or, with leaves of
/// zero, the play scores' max over subsets taken).
pub fn apportion(args: *const ApportionArgs, sums: []Sums, rack_best: []i32) void {
    const l = args.l;
    const use_max = args.null_leave and args.superset_sum;
    if (use_max) lattice_mod.maxOverSubsets(l, args.add_table, args.play_scores, rack_best);
    var a: Apportion = .{ .args = args, .suffix_capacity = undefined, .sums = sums, .rack_best = if (use_max) rack_best else null };
    a.suffix_capacity[l.num_letters] = 0;
    var ml = l.num_letters;
    while (ml > 0) {
        ml -= 1;
        a.suffix_capacity[ml] = a.suffix_capacity[ml + 1] + @min(args.unseen[ml], l.rack_size);
    }
    a.drawable(0, l.rack_size, 1.0, 0, 0);
    if (args.superset_sum) a.sumOverSupersets();
}

// Tests ----------------------------------------------------------------------

const testing = std.testing;
const testdata = @import("../testing/testdata.zig");

fn choose(n: usize, k: usize) f64 {
    if (k > n) return 0;
    var r: f64 = 1;
    for (0..k) |i| r = r * @as(f64, @floatFromInt(n - i)) / @as(f64, @floatFromInt(i + 1));
    return r;
}

fn within(a: []const u8, b: []const u8) bool {
    for (a, b) |x, y| if (x > y) return false;
    return true;
}

/// The best play_scores[P] + leave[K] over every split of rack into P + K.
fn naiveBest(l: *const Lattice, play_scores: []const i32, leave: []const i32, rack: []const u8) i32 {
    var played: [max_letters]u8 = undefined;
    var kept: [max_letters]u8 = undefined;
    var best: i32 = unplayable;
    for (0..l.size()) |index| {
        l.unrank(@intCast(index), &played);
        if (!within(played[0..l.num_letters], rack)) continue;
        for (0..l.num_letters) |ml| kept[ml] = rack[ml] - played[ml];
        best = @max(best, play_scores[index] + leave[l.rank(kept[0..l.num_letters])]);
    }
    return best;
}

test "apportion matches the naive sums" {
    // MAGPIE's test_apportion_matches_naive.
    const nl = 5;
    var l: Lattice = try .init(testing.allocator, nl, 4);
    defer l.deinit(testing.allocator);
    var at: AddTable = try .init(testing.allocator, &l);
    defer at.deinit(testing.allocator);
    const n = l.size();
    const gpa = testing.allocator;
    const play_scores = try gpa.alloc(i32, n);
    defer gpa.free(play_scores);
    const leave = try gpa.alloc(i32, n);
    defer gpa.free(leave);
    const rack_best = try gpa.alloc(i32, n);
    defer gpa.free(rack_best);
    const sums = try gpa.alloc(Sums, n);
    defer gpa.free(sums);
    const want = try gpa.alloc(Sums, n);
    defer gpa.free(want);
    var prng: std.Random.DefaultPrng = .init(42);
    const r = prng.random();
    var rack: [max_letters]u8 = undefined;
    var sub: [max_letters]u8 = undefined;
    for (0..40) |trial| {
        const null_leave = trial % 4 == 0;
        var unseen: [max_letters]u8 = undefined;
        for (0..nl) |ml| unseen[ml] = r.uintLessThan(u8, 6);
        for (0..n) |i| {
            // Small whole values keep every sum exact in a double.
            play_scores[i] = if (r.uintLessThan(u8, 3) == 0) @as(i32, r.uintLessThan(u8, 50)) else 0;
            leave[i] = if (null_leave) 0 else r.intRangeAtMost(i32, -20, 20);
        }
        play_scores[0] = 0;
        leave[0] = 0;
        @memset(want, .{});
        for (l.fullRackStart()..n) |ri| {
            l.unrank(@intCast(ri), &rack);
            var w: f64 = 1;
            for (0..nl) |ml| w *= choose(unseen[ml], rack[ml]);
            if (w == 0) continue;
            const best: f64 = @floatFromInt(naiveBest(&l, play_scores, leave, rack[0..nl]));
            for (0..n) |si| {
                l.unrank(@intCast(si), &sub);
                if (!within(sub[0..nl], rack[0..nl])) continue;
                want[si].num += w * best;
                want[si].den += w;
            }
        }
        for ([_]bool{ false, true }) |superset_sum| {
            @memset(sums, .{});
            apportion(&.{ .l = &l, .add_table = &at, .play_scores = play_scores, .leave = leave, .unseen = unseen[0..nl], .null_leave = null_leave, .superset_sum = superset_sum }, sums, rack_best);
            for (want, sums) |w, s| {
                try testing.expectEqual(w.num, s.num);
                try testing.expectEqual(w.den, s.den);
            }
        }
    }
}

/// Every choice of which placed tiles are blanks, each letter keeping at
/// most min(unseen, rack_size) real copies and the play at most num_blanks
/// blanks.
fn naiveBlankVariants(l: *const Lattice, play_scores: []i32, real_score: i32, placed: []const PlacedTile, unseen: []const u8, num_blanks: usize) void {
    var blanked: u32 = 0;
    while (blanked < (@as(u32, 1) << @intCast(placed.len))) : (blanked += 1) {
        var tally: [max_letters]u8 = @splat(0);
        var value = real_score;
        for (placed, 0..) |p, i| {
            if (blanked & (@as(u32, 1) << @intCast(i)) != 0) {
                tally[0] += 1;
                value -= p.blank_drop;
            } else tally[p.ml] += 1;
        }
        var possible = tally[0] <= num_blanks;
        for (1..l.num_letters) |ml| {
            if (tally[ml] > @min(unseen[ml], l.rack_size)) possible = false;
        }
        if (!possible) continue;
        const rk = l.rank(tally[0..l.num_letters]);
        if (value > play_scores[rk]) play_scores[rk] = value;
    }
}

test "blank variants match the naive ones" {
    // MAGPIE's test_blank_variants_match_naive.
    const nl = 5;
    var l: Lattice = try .init(testing.allocator, nl, 5);
    defer l.deinit(testing.allocator);
    const n = l.size();
    const play_scores = try testing.allocator.alloc(i32, n);
    defer testing.allocator.free(play_scores);
    const want = try testing.allocator.alloc(i32, n);
    defer testing.allocator.free(want);
    @memset(play_scores, 0);
    @memset(want, 0);
    var prng: std.Random.DefaultPrng = .init(7);
    const r = prng.random();
    for (0..2000) |_| {
        var unseen: [max_letters]u8 = undefined;
        for (0..nl) |ml| unseen[ml] = r.uintLessThan(u8, 4);
        const num_blanks: usize = unseen[0];
        const n_placed = 1 + r.uintLessThan(usize, 5);
        var placed: [max_letters]PlacedTile = undefined;
        var of_letter: [max_letters]u8 = @splat(0);
        var blanks_needed: usize = 0;
        for (0..n_placed) |i| {
            const ml: MachineLetter = 1 + r.uintLessThan(MachineLetter, 4);
            placed[i] = .{ .ml = ml, .blank_drop = r.uintLessThan(u8, 30) };
            of_letter[ml] += 1;
            if (of_letter[ml] > unseen[ml]) blanks_needed += 1;
        }
        // A play the generator could have made: blanks only for the copies
        // the pool lacks.
        if (blanks_needed > num_blanks) continue;
        const real_score: i32 = 100 + @as(i32, r.uintLessThan(u8, 50));
        var copy = placed;
        recordBlankVariants(&l, play_scores, real_score, copy[0..n_placed], unseen[0..nl], num_blanks);
        naiveBlankVariants(&l, want, real_score, placed[0..n_placed], unseen[0..nl], num_blanks);
        try testing.expectEqualSlices(i32, want, play_scores);
    }
}

const position_mod = @import("../board/position.zig");

/// For random racks drawn from the board's unseen pool, play_scores[P]
/// must be the best score genAll finds for a play placing exactly P, for
/// every nonempty P within the rack. MAGPIE's
/// assert_play_scores_match_movegen, on its CSW21 positions.
fn checkPlayScores(pos: *position_mod.Position, l: *const Lattice, play_scores: []i32, r: std.Random) !void {
    const gpa = testing.allocator;
    const nl = l.num_letters;
    var unseen: [max_letters]u8 = undefined;
    unseenTally(pos.dist, &pos.board, &unseen);
    @memset(play_scores, unplayable);
    var gen: movegen.Generator = .init(gpa, &pos.board, pos.lexicon.kwg, pos.dist);
    defer gen.deinit();
    try testing.expect(buildPlayScores(&gen, l, unseen[0..nl], play_scores) > 0);

    var pool: std.ArrayList(MachineLetter) = .empty;
    defer pool.deinit(gpa);
    for (0..nl) |ml| try pool.appendNTimes(gpa, @intCast(ml), unseen[ml]);
    var best_by: std.AutoHashMapUnmanaged(u32, i32) = .empty;
    defer best_by.deinit(gpa);
    for (0..40) |_| {
        r.shuffle(MachineLetter, pool.items);
        var rack: Rack = .fromLetters(pool.items[0..rack_size]);
        try gen.genAll(&rack, false);
        best_by.clearRetainingCapacity();
        for (gen.plays.items) |*m| {
            if (m.kind != .play) continue;
            var t: [max_letters]u8 = @splat(0);
            for (m.tiles[0..m.len]) |ml| {
                if (ml == 0) continue;
                t[if (tiles.isBlanked(ml)) 0 else ml] += 1;
            }
            const e = try best_by.getOrPut(gpa, l.rank(t[0..nl]));
            if (!e.found_existing or m.score * 1000 > e.value_ptr.*) e.value_ptr.* = m.score * 1000;
        }
        // Every nonempty sub-multiset of the rack, as a mixed-radix counter.
        var sub: [max_letters]u8 = @splat(0);
        while (true) {
            var ml: usize = 0;
            while (ml < nl and sub[ml] == rack.counts[ml]) : (ml += 1) sub[ml] = 0;
            if (ml == nl) break;
            sub[ml] += 1;
            const index = l.rank(sub[0..nl]);
            try testing.expectEqual(best_by.get(index) orelse unplayable, play_scores[index]);
        }
    }
}

pub const test_cgps = [_][]const u8{
    // MAGPIE's DOUG_V_EMELY, VS_ANDY, VS_FRENTZ, NOAH_VS_PETER and
    // GUY_VS_BOT positions (test/test_constants.h).
    "15/15/15/15/15/15/15/3WINDY7/15/15/15/15/15/15/15 ADEEGIL/AEILOUY 0/32 0 lex CSW21;",
    "12T2/11JOB1/11ORE1/B10LIDO/AEGISES1MAUT2R/G5THEW4I/N4ZA2LIFT1g/I5GYP5I/O13N/7DRUtHERS/7A1MOOL2/7C3EF2/7I7/7T7/7E7 UV/DENQRUW 277/240 0 lex CSW21;",
    "15/4EN9/4NONVIRILE2/3ADO9/3WOK9/3AW10/4E10/3CRAAlED5/4S1XI7/5YEP1GOR3/2JIBE1EUOI4/1SAFE10/2IF2ACErBER2/GUL1TUM8/2STERILE6 ADDIPYZ/HHLRTTU 320/373 0 lex CSW21;",
    "15/9O5/7GIP5/7H1E3T1/7E5E1/5CUTTY3EF/7T6O/7OR4UP/7SEMINAL1/4AX2S4V1/2DILUTION3AE/8L5V/8D5I/8e5T/8R5E AFK/ABIMQSW 172/249 0 lex CSW21;",
    "15/15/15/15/15/15/1FlAREUP7/7AGAVE3/15/15/15/15/15/15/15 AEINNO?/AHIOSTU 0/86 0 lex CSW21;",
};

test "play scores are the move generator's best for each placed set" {
    var store = testdata.store();
    defer store.deinit();
    var prng: std.Random.DefaultPrng = .init(11);
    var l: ?Lattice = null;
    defer if (l) |*x| x.deinit(testing.allocator);
    var play_scores: []i32 = &.{};
    defer testing.allocator.free(play_scores);
    for (test_cgps) |text| {
        var pos = try testdata.position(&store, text);
        if (l == null) {
            l = try .init(testing.allocator, pos.dist.size, rack_size);
            play_scores = try testing.allocator.alloc(i32, l.?.size());
        }
        try checkPlayScores(&pos, &l.?, play_scores, prng.random());
    }
}

fn checksum(values: []const i32) u64 {
    var c: u64 = 0;
    for (values, 0..) |v, i| c +%= @as(u64, i + 1) *% @as(u64, @bitCast(@as(i64, v)));
    return c;
}

test "a board's census is MAGPIE's" {
    // MAGPIE's census_play_scores_build and census_apportion (scatter on)
    // on its test positions, with Macondo's CSW21 word graph and leaves:
    // the play scores and each leave's value on the board, round(num /
    // den), as checksums (each value times its rank plus one, summed), from
    // leaves of zero and from the lexicon's. Made with a driver linking
    // MAGPIE 2faa457d (zigcore/bench/magpie_census.c).
    const Want = struct { plays: u32, play_sum: u64, valued: u32, null_sum: u64, leaves_sum: u64 };
    const want = [test_cgps.len]Want{
        .{ .plays = 329934, .play_sum = 82433403737128000, .valued = 3816957, .null_sum = 364979168861520236, .leaves_sum = 381416122437904867 },
        .{ .plays = 31541, .play_sum = 3401934137204000, .valued = 258920, .null_sum = 21565612376898609, .leaves_sum = 20272200276839687 },
        .{ .plays = 11391, .play_sum = 774008080736000, .valued = 161260, .null_sum = 12212125776271058, .leaves_sum = 11186333153732574 },
        .{ .plays = 138859, .play_sum = 31746490655577000, .valued = 951743, .null_sum = 144875041058090132, .leaves_sum = 145329455471028661 },
        .{ .plays = 319867, .play_sum = 70135431070148000, .valued = 3511676, .null_sum = 415475464447115765, .leaves_sum = 404789017148485500 },
    };
    const gpa = testing.allocator;
    var store = testdata.store();
    defer store.deinit();
    var pos = try testdata.position(&store, test_cgps[0]);
    const nl = pos.dist.size;
    var l: Lattice = try .init(gpa, nl, rack_size);
    defer l.deinit(gpa);
    var at: AddTable = try .init(gpa, &l);
    defer at.deinit(gpa);
    const n = l.size();
    const play_scores = try gpa.alloc(i32, n);
    defer gpa.free(play_scores);
    const leave = try gpa.alloc(i32, n);
    defer gpa.free(leave);
    const zero = try gpa.alloc(i32, n);
    defer gpa.free(zero);
    @memset(zero, 0);
    const rack_best = try gpa.alloc(i32, n);
    defer gpa.free(rack_best);
    const sums = try gpa.alloc(Sums, n);
    defer gpa.free(sums);
    const values = try gpa.alloc(i32, n);
    defer gpa.free(values);
    lattice_mod.leavesFromKlv(&l, pos.leaves.?, leave);
    try testing.expectEqual(349443502711770, checksum(leave));
    for (test_cgps, want) |text, w| {
        pos = try testdata.position(&store, text);
        var unseen: [max_letters]u8 = undefined;
        unseenTally(pos.dist, &pos.board, &unseen);
        @memset(play_scores, 0);
        var gen: movegen.Generator = .init(gpa, &pos.board, pos.lexicon.kwg, pos.dist);
        defer gen.deinit();
        _ = buildPlayScores(&gen, &l, unseen[0..nl], play_scores);
        var nonzero: u32 = 0;
        for (play_scores) |v| nonzero += @intFromBool(v != 0);
        try testing.expectEqual(w.plays, nonzero);
        try testing.expectEqual(w.play_sum, checksum(play_scores));
        var pool: usize = 0;
        for (unseen[0..nl]) |c| pool += c;
        for ([_]bool{ true, false }) |null_leave| {
            @memset(sums, .{});
            apportion(&.{ .l = &l, .add_table = &at, .play_scores = play_scores, .leave = if (null_leave) zero else leave, .unseen = unseen[0..nl], .null_leave = null_leave, .superset_sum = pool >= superset_sum_pool_min }, sums, rack_best);
            var valued: u32 = 0;
            for (sums, values) |s, *v| {
                v.* = 0;
                if (s.den > 0) {
                    v.* = @intFromFloat(@round(s.num / s.den));
                    valued += 1;
                }
            }
            try testing.expectEqual(w.valued, valued);
            try testing.expectEqual(if (null_leave) w.null_sum else w.leaves_sum, checksum(values));
        }
    }
}
