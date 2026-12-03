//! Two-turn reads. A read of the opponent's play says what they kept; our
//! read of their play before says what they kept then, and their rack this
//! turn was that leave and the tiles they drew to it. carry reweights this
//! turn's read by the earlier one (Macondo's rangefinder.CarryFrom). When
//! they have made no play to read since (they passed, or a phony of theirs
//! was taken back), they hold the rack they had after the earlier play, and
//! held carries that read over to their rack now.
//!
//! Both raise the earlier read's likelihood ratio, its posterior over its
//! prior normalized to mean 1 under the prior, to a power: 1 takes it at its
//! word, less tempers it. A leave the earlier read never weighed counts as
//! uninformative (ratio 1).

const std = @import("std");
const tiles = @import("../data/tiles.zig");
const infer = @import("infer.zig");
const game_mod = @import("../game/game.zig");
const Allocator = std.mem.Allocator;
const MachineLetter = tiles.MachineLetter;
const Leave = infer.Leave;
const Result = infer.Result;

const rack_size = game_mod.rack_tile_limit;
const max_alpha = tiles.max_alphabet_size;

/// A leave as a map key: its sorted tiles and its length in one word.
fn key(sorted: []const MachineLetter) u64 {
    var k: u64 = sorted.len;
    for (sorted) |t| k = (k << 8) | t;
    return k;
}

/// The earlier read's likelihood ratios by leave, normalized to mean 1
/// under its prior and raised to `power`.
const Lik = struct {
    map: std.AutoHashMapUnmanaged(u64, f64) = .empty,

    /// Null when the read has no leave of weight to go by.
    fn init(gpa: Allocator, prev: *const Result, power: f64) Allocator.Error!?Lik {
        var l: Lik = .{};
        errdefer l.map.deinit(gpa);
        var sum_post: f64 = 0;
        var sum_prior: f64 = 0;
        for (prev.leaves, prev.info) |*lv, in| {
            if (!(in.prior > 0) or lv.len != prev.rack_length) continue;
            try l.map.put(gpa, key(lv.slice()), lv.weight / in.prior);
            sum_post += lv.weight;
            sum_prior += in.prior;
        }
        if (!(sum_post > 0)) {
            l.map.deinit(gpa);
            return null;
        }
        const norm = sum_prior / sum_post;
        var it = l.map.valueIterator();
        while (it.next()) |v| v.* = std.math.pow(f64, v.* * norm, power);
        return l;
    }

    fn deinit(l: *Lik, gpa: Allocator) void {
        l.map.deinit(gpa);
    }

    /// The ratio of a leave (sorted); 1 for one the read never weighed.
    fn of(l: *const Lik, sorted: []const MachineLetter) f64 {
        return l.map.get(key(sorted)) orelse 1;
    }
};

/// This turn's read `cur` reweighted by `prev`, the read of the opponent's
/// play before (made when we were last to move): each leave L's weight
/// times the mean of prev's likelihood ratio over the ways to pick
/// prev's leave size of L's rack (L and the tiles played), each way
/// weighted by its hypergeometric share Π C(R_x, L'_x) / C(|R|, |L'|).
/// The leaves are cur's, weights relative to the heaviest; the caller owns
/// them. Null when either read is an exchange's or empty, or `power` isn't
/// positive. `cur` and `prev` are left as they are.
pub fn carry(gpa: Allocator, cur: *const Result, prev: *const Result, power: f64) Allocator.Error!?[]Leave {
    if (!(power > 0) or cur.exchange or prev.exchange or cur.leaves.len == 0 or prev.leaves.len == 0) return null;
    var lik = try Lik.init(gpa, prev, power) orelse return null;
    defer lik.deinit(gpa);
    const out = try gpa.dupe(Leave, cur.leaves);
    errdefer gpa.free(out);
    var max_w: f64 = 0;
    for (out) |*l| {
        var rack: [2 * rack_size]MachineLetter = undefined;
        const n = l.len + cur.n_played;
        @memcpy(rack[0..l.len], l.slice());
        @memcpy(rack[l.len..n], cur.playedTiles());
        std.mem.sort(MachineLetter, rack[0..n], {}, std.sort.asc(MachineLetter));
        l.weight *= lift(rack[0..n], prev.rack_length, &lik);
        max_w = @max(max_w, l.weight);
    }
    if (!(max_w > 0)) {
        gpa.free(out);
        return null;
    }
    for (out) |*l| l.weight /= max_w;
    return out;
}

/// The mean of `lik` over the size-`a` sub-multisets of `rack` (sorted),
/// each weighted by its hypergeometric share (Go's carryLift); 1 when there
/// are none.
fn lift(rack: []const MachineLetter, a: usize, lik: *const Lik) f64 {
    if (a == 0 or a > rack.len) return 1;
    var letters: [2 * rack_size]MachineLetter = undefined;
    var counts: [2 * rack_size]u8 = undefined;
    var k: usize = 0;
    for (rack, 0..) |t, i| {
        if (i == 0 or t != rack[i - 1]) {
            letters[k] = t;
            counts[k] = 0;
            k += 1;
        }
        counts[k - 1] += 1;
    }
    var w: Walk = .{ .letters = letters[0..k], .counts = counts[0..k], .lik = lik };
    w.walk(0, a, 1);
    return if (w.wsum > 0) w.total / w.wsum else 1;
}

const Walk = struct {
    letters: []const MachineLetter,
    counts: []const u8,
    lik: *const Lik,
    sub: [rack_size]MachineLetter = undefined,
    n: usize = 0,
    total: f64 = 0,
    wsum: f64 = 0,

    fn walk(self: *Walk, j: usize, left: usize, w: f64) void {
        if (left == 0) {
            const l = self.lik.of(self.sub[0..self.n]);
            self.total += w * l;
            self.wsum += w;
            return;
        }
        if (j == self.letters.len) return;
        var c: usize = @min(self.counts[j], left);
        while (true) : (c -= 1) {
            for (0..c) |_| {
                self.sub[self.n] = self.letters[j];
                self.n += 1;
            }
            self.walk(j + 1, left - c, w * choose(self.counts[j], c));
            self.n -= c;
            if (c == 0) break;
        }
    }
};

fn choose(n: usize, k: usize) f64 {
    if (k > n) return 0;
    var c: f64 = 1;
    for (0..k) |i| c = c * @as(f64, @floatFromInt(n - i)) / @as(f64, @floatFromInt(i + 1));
    return c;
}

/// The opponent holds the rack they had after the play `prev` read: they
/// passed, or a phony of theirs was taken back. That rack was their leave
/// then and the tiles they drew to it; given the leave, those are a uniform
/// draw of the rest of their rack from every tile unseen now but the leave.
/// So the posterior over the leave is its chance from the tiles unseen now
/// (`unseen`, by tile: the bag and their rack, as the player to move sees
/// them), times prev's likelihood ratio, times the chance that the draw
/// holds the `known` tiles (a phony's, sorted) the leave doesn't. Each leave
/// returned is prev's with those known tiles added: the sim deals it and
/// draws the rest of their `rack_tiles`. Two of prev's leaves can become the
/// same one (AB from A with a B known, or B with an A): it is returned once,
/// its weight the sum, the leaves in tile order. Weights relative to the
/// heaviest; the caller owns them. Null when prev is an exchange's or empty, `power`
/// isn't positive, or no leave of it can be theirs now.
pub fn held(gpa: Allocator, prev: *const Result, unseen: []const u8, rack_tiles: usize, known: []const MachineLetter, power: f64) Allocator.Error!?[]Leave {
    if (!(power > 0) or prev.exchange or prev.leaves.len == 0 or unseen.len > max_alpha) return null;
    var lik = try Lik.init(gpa, prev, power) orelse return null;
    defer lik.deinit(gpa);
    var out: std.ArrayList(Leave) = .empty;
    errdefer out.deinit(gpa);
    var max_w: f64 = 0;
    for (prev.leaves) |*l| {
        // Their leave then must be among the tiles unseen now.
        var rest: [max_alpha]u8 = @splat(0);
        @memcpy(rest[0..unseen.len], unseen);
        var fits = true;
        for (l.slice()) |t| {
            if (t >= unseen.len or rest[t] == 0) {
                fits = false;
                break;
            }
            rest[t] -= 1;
        }
        if (!fits or l.len > rack_tiles) continue;
        const prior = infer.combinatorialPrior(l.slice(), unseen);
        if (!(prior > 0)) continue;
        // The known tiles the leave doesn't hold, drawn since.
        var missing: [rack_size]MachineLetter = undefined;
        var m: usize = 0;
        var have: [max_alpha]u8 = @splat(0);
        for (l.slice()) |t| have[t] += 1;
        for (known) |t| {
            if (have[t] > 0) {
                have[t] -= 1;
            } else {
                missing[m] = t;
                m += 1;
            }
        }
        const draws = rack_tiles - l.len;
        const p_known = containsChance(rest[0..unseen.len], draws, missing[0..m]);
        const w = prior * lik.of(l.slice()) * p_known;
        if (!(w > 0)) continue;
        var dealt: Leave = .{ .len = @intCast(l.len + m), .weight = w };
        @memcpy(dealt.tiles[0..l.len], l.slice());
        @memcpy(dealt.tiles[l.len..dealt.len], missing[0..m]);
        std.mem.sort(MachineLetter, dealt.tiles[0..dealt.len], {}, std.sort.asc(MachineLetter));
        try out.append(gpa, dealt);
        max_w = @max(max_w, w);
    }
    if (out.items.len == 0) {
        out.deinit(gpa);
        return null;
    }
    // Each leave once.
    std.mem.sort(Leave, out.items, {}, struct {
        fn before(_: void, a: Leave, b: Leave) bool {
            return std.mem.order(MachineLetter, a.slice(), b.slice()) == .lt;
        }
    }.before);
    var n: usize = 0;
    for (out.items) |l| {
        if (n > 0 and std.mem.eql(MachineLetter, out.items[n - 1].slice(), l.slice())) {
            out.items[n - 1].weight += l.weight;
        } else {
            out.items[n] = l;
            n += 1;
        }
    }
    out.shrinkRetainingCapacity(n);
    max_w = 0;
    for (out.items) |l| max_w = @max(max_w, l.weight);
    for (out.items) |*l| l.weight /= max_w;
    return try out.toOwnedSlice(gpa);
}

/// The chance that `draws` tiles drawn at random from `pool` (by tile)
/// hold every tile of `need` (sorted): the draws holding at least as many
/// of each tile of need, over all draws.
fn containsChance(pool: []const u8, draws: usize, need: []const MachineLetter) f64 {
    if (need.len == 0) return 1;
    if (need.len > draws) return 0;
    var total: usize = 0;
    for (pool) |c| total += c;
    if (draws > total) return 0;
    // The tiles needed, each with how many and how many there are.
    var letters: [rack_size]MachineLetter = undefined;
    var want: [rack_size]usize = undefined;
    var k: usize = 0;
    for (need, 0..) |t, i| {
        if (i == 0 or t != need[i - 1]) {
            letters[k] = t;
            want[k] = 0;
            k += 1;
        }
        want[k - 1] += 1;
    }
    var others = total;
    for (letters[0..k]) |t| others -= pool[t];
    const Count = struct {
        letters: []const MachineLetter,
        want: []const usize,
        pool: []const u8,
        others: usize,
        fn go(c: @This(), j: usize, left: usize) f64 {
            if (j == c.letters.len) return choose(c.others, left);
            const have = c.pool[c.letters[j]];
            var sum: f64 = 0;
            var n = c.want[j];
            while (n <= @min(have, left)) : (n += 1) sum += choose(have, n) * c.go(j + 1, left - n);
            return sum;
        }
    };
    const ways = (Count{ .letters = letters[0..k], .want = want[0..k], .pool = pool, .others = others }).go(0, draws);
    return ways / choose(total, draws);
}

// Tests ----------------------------------------------------------------------
// Each puts one of the carry's assumptions in numbers worked out by hand, on
// a three-tile alphabet: A = 1, B = 2, C = 3.

const testing = std.testing;
const A: MachineLetter = 1;
const B: MachineLetter = 2;
const C: MachineLetter = 3;

fn leaveOf(t: []const MachineLetter, weight: f64) Leave {
    var l: Leave = .{ .len = @intCast(t.len), .weight = weight };
    @memcpy(l.tiles[0..t.len], t);
    return l;
}

/// A read over one-tile leaves `ts`, their weights and priors as given.
fn readOf(leaves: []Leave, info: []infer.LeaveInfo, played: []const MachineLetter) Result {
    var r: Result = .{ .leaves = leaves, .info = info, .measurements = &.{}, .draws = &.{}, .rack_length = leaves[0].len, .tau = 0, .sims = 0, .measured = 0, .enumerated = false };
    @memcpy(r.played[0..played.len], played);
    r.n_played = @intCast(played.len);
    return r;
}

fn infoOf(prior: f64) infer.LeaveInfo {
    return .{ .prior = prior, .likelihood = 1, .source = .measured };
}

// The earlier read kept A (posterior 0.9) or B (0.1), each of prior 0.5:
// likelihood ratios 1.8 and 0.2.
fn prevRead(leaves: *[2]Leave, info: *[2]infer.LeaveInfo) Result {
    leaves.* = .{ leaveOf(&.{A}, 0.9), leaveOf(&.{B}, 0.1) };
    info.* = .{ infoOf(0.5), infoOf(0.5) };
    return readOf(leaves, info, &.{});
}

test "carry: this turn's rack is the earlier leave and its draws" {
    var pl: [2]Leave = undefined;
    var pi: [2]infer.LeaveInfo = undefined;
    const prev = prevRead(&pl, &pi);
    // This turn they played C and kept A or B, alike so far: their rack was
    // AC or BC. AC's one-tile picks are A (ratio 1.8) and C (never weighed:
    // 1), mean 1.4; BC's are B (0.2) and C (1), mean 0.6.
    var cl = [_]Leave{ leaveOf(&.{A}, 1), leaveOf(&.{B}, 1) };
    var ci = [_]infer.LeaveInfo{ infoOf(0.5), infoOf(0.5) };
    const cur = readOf(&cl, &ci, &.{C});
    const out = (try carry(testing.allocator, &cur, &prev, 1)).?;
    defer testing.allocator.free(out);
    try testing.expectApproxEqAbs(1.0, out[0].weight, 1e-12);
    try testing.expectApproxEqAbs(0.6 / 1.4, out[1].weight, 1e-12);
    // The read itself is left as it was (the next turn carries from it).
    try testing.expectEqual(1.0, cur.leaves[1].weight);

    // A power below 1 tempers the earlier read: at 0.5, sqrt(1.8) and
    // sqrt(0.2) (normalized as before), means (1.342 + 1) / 2 and
    // (0.447 + 1) / 2.
    const half = (try carry(testing.allocator, &cur, &prev, 0.5)).?;
    defer testing.allocator.free(half);
    const hi: f64 = (@sqrt(1.8) + 1.0) / 2.0;
    const lo: f64 = (@sqrt(0.2) + 1.0) / 2.0;
    try testing.expectApproxEqAbs(lo / hi, half[1].weight, 1e-12);
}

test "carry: an earlier read that learned nothing changes nothing" {
    // Posterior = prior: every ratio 1, every lift 1.
    var pl = [_]Leave{ leaveOf(&.{A}, 1), leaveOf(&.{B}, 3) };
    var pi = [_]infer.LeaveInfo{ infoOf(0.25), infoOf(0.75) };
    const prev = readOf(&pl, &pi, &.{});
    var cl = [_]Leave{ leaveOf(&.{A}, 0.5), leaveOf(&.{B}, 1) };
    var ci = [_]infer.LeaveInfo{ infoOf(0.5), infoOf(0.5) };
    const cur = readOf(&cl, &ci, &.{C});
    const out = (try carry(testing.allocator, &cur, &prev, 1)).?;
    defer testing.allocator.free(out);
    try testing.expectApproxEqAbs(0.5, out[0].weight, 1e-12);
    try testing.expectApproxEqAbs(1.0, out[1].weight, 1e-12);
}

test "carry: none for an exchange's read, or a power of 0" {
    var pl: [2]Leave = undefined;
    var pi: [2]infer.LeaveInfo = undefined;
    var prev = prevRead(&pl, &pi);
    var cl = [_]Leave{ leaveOf(&.{A}, 1), leaveOf(&.{B}, 1) };
    var ci = [_]infer.LeaveInfo{ infoOf(0.5), infoOf(0.5) };
    var cur = readOf(&cl, &ci, &.{C});
    try testing.expectEqual(null, try carry(testing.allocator, &cur, &prev, 0));
    cur.exchange = true;
    try testing.expectEqual(null, try carry(testing.allocator, &cur, &prev, 1));
    cur.exchange = false;
    prev.exchange = true;
    try testing.expectEqual(null, try carry(testing.allocator, &cur, &prev, 1));
}

test "held: after a pass, the earlier read with the prior of the tiles unseen now" {
    var pl: [2]Leave = undefined;
    var pi: [2]infer.LeaveInfo = undefined;
    const prev = prevRead(&pl, &pi);
    // Unseen now: one A, three B, four C; their rack two tiles. A's chance
    // from those is 1/8, B's 3/8: weights 1/8 * 1.8 and 3/8 * 0.2.
    const unseen = [_]u8{ 0, 1, 3, 4 };
    const out = (try held(testing.allocator, &prev, &unseen, 2, &.{}, 1)).?;
    defer testing.allocator.free(out);
    try testing.expectEqual(2, out.len);
    try testing.expectApproxEqAbs((3.0 / 8.0 * 0.2) / (1.0 / 8.0 * 1.8), out[1].weight, 1e-12);

    // A leave we have since seen every copy of can't be theirs.
    const no_a = [_]u8{ 0, 0, 3, 4 };
    const left = (try held(testing.allocator, &prev, &no_a, 2, &.{}, 1)).?;
    defer testing.allocator.free(left);
    try testing.expectEqual(1, left.len);
    try testing.expectEqualSlices(MachineLetter, &.{B}, left[0].slice());
}

test "held: a phony's tiles are on their rack, the leave's or drawn since" {
    var pl: [2]Leave = undefined;
    var pi: [2]infer.LeaveInfo = undefined;
    const prev = prevRead(&pl, &pi);
    const unseen = [_]u8{ 0, 1, 3, 4 };
    // The phony showed an A. Kept A: it's that A. Kept B: the A was drawn,
    // the one draw from the seven others (one A among them): 1/7.
    const out = (try held(testing.allocator, &prev, &unseen, 2, &.{A}, 1)).?;
    defer testing.allocator.free(out);
    try testing.expectEqualSlices(MachineLetter, &.{A}, out[0].slice());
    try testing.expectEqualSlices(MachineLetter, &.{ A, B }, out[1].slice());
    try testing.expectApproxEqAbs((3.0 / 8.0 * 0.2 / 7.0) / (1.0 / 8.0 * 1.8), out[1].weight, 1e-12);
}

test "held: two earlier leaves that become the same leave are one" {
    var pl: [2]Leave = undefined;
    var pi: [2]infer.LeaveInfo = undefined;
    const prev = prevRead(&pl, &pi);
    const unseen = [_]u8{ 0, 1, 3, 4 };
    // The phony showed an A and a B: kept A, the B was drawn; kept B, the
    // A. Either way AB, once, its weight the two summed (the only leave, so
    // 1).
    const out = (try held(testing.allocator, &prev, &unseen, 2, &.{ A, B }, 1)).?;
    defer testing.allocator.free(out);
    try testing.expectEqual(1, out.len);
    try testing.expectEqualSlices(MachineLetter, &.{ A, B }, out[0].slice());
    try testing.expectEqual(1.0, out[0].weight);
}

test "containsChance: draws holding the tiles needed" {
    // Two of {A, A, B, B}: at least one A, 5 of the 6 draws; both As, 1.
    const pool = [_]u8{ 0, 2, 2 };
    try testing.expectApproxEqAbs(5.0 / 6.0, containsChance(&pool, 2, &.{A}), 1e-12);
    try testing.expectApproxEqAbs(1.0 / 6.0, containsChance(&pool, 2, &.{ A, A }), 1e-12);
    try testing.expectEqual(0, containsChance(&pool, 1, &.{ A, B }));
    try testing.expectEqual(1, containsChance(&pool, 2, &.{}));
}
