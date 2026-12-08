//! The ways a play that empties the bag can leave the game: which of the
//! unseen tiles the opponent holds and which the player draws, each as
//! likely as a sim deals it. A sim scores such a play by searching every
//! one of these endgames rather than by sampling them (Sim.leaf_enum).

const std = @import("std");
const Allocator = std.mem.Allocator;
const tiles = @import("../data/tiles.zig");
const MachineLetter = tiles.MachineLetter;
const Rack = tiles.Rack;

/// A rack's worth of tiles (the opponent's in an endgame).
pub const rack_size = 7;

/// One way the unseen tiles split: the opponent's rack (the player draws
/// the rest), and how likely the sim's deal makes it.
pub const Split = struct {
    opp: Rack,
    weight: f64,
};

/// A leave the opponent may have kept, as the sim deals from it: these
/// tiles, then the rest of the rack at random from the unseen tiles.
pub const Kept = struct {
    tiles: []const MachineLetter,
    weight: f64 = 1,
};

/// How many distinct racks of `k` tiles `pool` holds: a bound on the
/// splits before making them. Saturates at max_count.
pub fn countRacks(pool: *const Rack, k: usize, max_count: u64) u64 {
    // Distinct multisets of size k, by letter: ways[j] after letter x is
    // the count of size-j multisets from the letters so far.
    var ways: [rack_size + 1]u64 = @splat(0);
    if (k > rack_size) return 0;
    ways[0] = 1;
    for (pool.counts) |c| {
        if (c == 0) continue;
        var next: [rack_size + 1]u64 = @splat(0);
        for (0..k + 1) |j| {
            var t: usize = 0;
            while (t <= c and j + t <= k) : (t += 1) next[j + t] = @min(max_count, next[j + t] + ways[j]);
        }
        ways = next;
    }
    return ways[k];
}

/// The racks of `k` tiles `pool` holds, each once, in machine-letter
/// order, appended to `out`.
pub fn racks(gpa: Allocator, pool: *const Rack, k: usize, out: *std.ArrayList(Rack)) Allocator.Error!void {
    var cur: Rack = .{};
    try walk(gpa, pool, k, 0, &cur, out);
}

fn walk(gpa: Allocator, pool: *const Rack, k: usize, from: usize, cur: *Rack, out: *std.ArrayList(Rack)) Allocator.Error!void {
    if (cur.num_tiles == k) return out.append(gpa, cur.*);
    var ml = from;
    while (ml < pool.counts.len) : (ml += 1) {
        if (cur.counts[ml] >= pool.counts[ml]) continue;
        cur.add(@intCast(ml));
        try walk(gpa, pool, k, ml, cur, out);
        cur.take(@intCast(ml));
    }
}

fn choose(n: usize, k: usize) f64 {
    if (k > n) return 0;
    var r: f64 = 1;
    for (0..k) |i| r = r * @as(f64, @floatFromInt(n - i)) / @as(f64, @floatFromInt(i + 1));
    return r;
}

/// How likely the deal makes `opp` the opponent's rack when it gives them
/// `kept`, then fills their rack at random from what else is unseen
/// (`unseen`, which holds `opp`): 0 if `opp` doesn't hold `kept`.
pub fn dealChance(unseen: *const Rack, opp: *const Rack, kept: []const MachineLetter) f64 {
    // A blank's designation is not a tile of its own.
    var k: Rack = .{};
    for (kept) |ml| k.add(if (tiles.isBlanked(ml)) 0 else ml);
    if (k.num_tiles > opp.num_tiles) return 0;
    var ways: f64 = 1;
    for (unseen.counts, opp.counts, k.counts) |u, o, kc| {
        if (kc > o or o > u) return 0;
        ways *= choose(u - kc, o - kc);
    }
    return ways / choose(unseen.num_tiles - k.num_tiles, opp.num_tiles - k.num_tiles);
}

/// Every split of `unseen` into an opponent's rack of rack_size tiles and
/// the rest, weighted by how likely the sim's deal makes it: from
/// `kept` (the leaves an inference read, or the tiles known to be on the
/// opponent's rack), else at random. Weights of no kept leave or none at
/// all leave the deal at random. Splits the deal can't make are left out;
/// the weights add up to 1. Null if there are more than `max_splits`.
pub fn make(gpa: Allocator, unseen: *const Rack, kept: []const Kept, max_splits: usize) Allocator.Error!?[]Split {
    if (unseen.num_tiles <= rack_size) return null;
    if (countRacks(unseen, rack_size, max_splits + 1) > max_splits) return null;
    var opps: std.ArrayList(Rack) = .empty;
    defer opps.deinit(gpa);
    try racks(gpa, unseen, rack_size, &opps);
    var total_kept: f64 = 0;
    for (kept) |kp| total_kept += kp.weight;
    const random = !(total_kept > 0);
    var out: std.ArrayList(Split) = .empty;
    errdefer out.deinit(gpa);
    var sum: f64 = 0;
    for (opps.items) |*opp| {
        var w: f64 = 0;
        if (random) {
            w = dealChance(unseen, opp, &.{});
        } else {
            for (kept) |kp| {
                if (kp.weight > 0) w += kp.weight * dealChance(unseen, opp, kp.tiles);
            }
        }
        if (!(w > 0)) continue;
        try out.append(gpa, .{ .opp = opp.*, .weight = w });
        sum += w;
    }
    if (!(sum > 0)) {
        out.deinit(gpa);
        return null;
    }
    for (out.items) |*s| s.weight /= sum;
    return try out.toOwnedSlice(gpa);
}

// Tests ----------------------------------------------------------------------

const testing = std.testing;

fn rackOf(s: []const u8) Rack {
    // Test racks: 'A' is 1, ..., '?' the blank (0).
    var r: Rack = .{};
    for (s) |c| r.add(if (c == '?') 0 else @intCast(c - 'A' + 1));
    return r;
}

test "countRacks counts the distinct racks a pool holds" {
    // Ten unseen tiles, three of them R: the racks of 3 (the draws of the
    // player who empties a bag of three).
    const u = rackOf("ACDEKLRRRT");
    // Of the 7 other letters choose 3, plus R with 2 others, RR with 1,
    // RRR: 35 + 21 + 7 + 1.
    try testing.expectEqual(64, countRacks(&u, 3, 1000));
    // A rack of 7 is the other side of a rack of 3.
    try testing.expectEqual(64, countRacks(&u, 7, 1000));
    try testing.expectEqual(10, countRacks(&u, 7, 10));
    try testing.expectEqual(1, countRacks(&u, 0, 1000));
    try testing.expectEqual(1, countRacks(&rackOf("AAAAAAA"), 7, 1000));
}

test "racks makes each rack once and agrees with the count" {
    var out: std.ArrayList(Rack) = .empty;
    defer out.deinit(testing.allocator);
    const u = rackOf("?ACDEKLRRRTW");
    try racks(testing.allocator, &u, 7, &out);
    try testing.expectEqual(countRacks(&u, 7, 1 << 20), out.items.len);
    for (out.items, 0..) |a, i| {
        try testing.expectEqual(7, a.num_tiles);
        for (a.counts, u.counts) |c, uc| try testing.expect(c <= uc);
        for (out.items[i + 1 ..]) |b| try testing.expect(!std.mem.eql(u8, &a.counts, &b.counts));
    }
}

test "a random deal weighs each split by how many ways it is dealt" {
    const u = rackOf("ACDEKLRRRT");
    const s = (try make(testing.allocator, &u, &.{}, 1000)).?;
    defer testing.allocator.free(s);
    try testing.expectEqual(64, s.len);
    var sum: f64 = 0;
    for (s) |x| {
        sum += x.weight;
        // The weight is the share of the C(10, 7) = 120 deals.
        var ways: f64 = 1;
        for (u.counts, x.opp.counts) |uc, oc| ways *= choose(uc, oc);
        try testing.expectApproxEqAbs(ways / 120, x.weight, 1e-12);
    }
    try testing.expectApproxEqAbs(1, sum, 1e-12);
    // The opponent holding all three R: the player draws three of the
    // other seven, C(7, 3) = 35 ways out of 120... and the opponent
    // holding ACDEKLR (the game's), as the player drew RRT: 3 ways.
    for (s) |x| {
        if (std.mem.eql(u8, &x.opp.counts, &rackOf("ACDEKLR").counts)) try testing.expectApproxEqAbs(3.0 / 120.0, x.weight, 1e-12);
    }
    // Too many splits: none.
    try testing.expect(try make(testing.allocator, &u, &.{}, 63) == null);
    // The bag already empty: nothing to split.
    try testing.expect(try make(testing.allocator, &rackOf("ACDEKLR"), &.{}, 1000) == null);
}

test "known tiles and inferred leaves weigh the splits as the sim deals them" {
    const u = rackOf("ACDEKLRRRT");
    // The opponent is known to hold K: only racks with K, each as likely
    // as its other six tiles are among the 9 left.
    const k = [_]MachineLetter{11}; // K
    const s = (try make(testing.allocator, &u, &.{.{ .tiles = &k }}, 1000)).?;
    defer testing.allocator.free(s);
    var sum: f64 = 0;
    for (s) |x| {
        try testing.expect(x.opp.counts[11] == 1);
        var ways: f64 = 1;
        var rest = x.opp;
        rest.take(11);
        var pool = u;
        pool.take(11);
        for (pool.counts, rest.counts) |pc, rc| ways *= choose(pc, rc);
        try testing.expectApproxEqAbs(ways / choose(9, 6), x.weight, 1e-12);
        sum += x.weight;
    }
    try testing.expectApproxEqAbs(1, sum, 1e-12);

    // Two inferred leaves, three to one: each rack's weight is the leaves'
    // chances of dealing it, weighed.
    const a = [_]MachineLetter{ 18, 18 }; // RR
    const b = [_]MachineLetter{ 1, 3 }; // AC
    const kept = [_]Kept{ .{ .tiles = &a, .weight = 3 }, .{ .tiles = &b, .weight = 1 } };
    const s2 = (try make(testing.allocator, &u, &kept, 1000)).?;
    defer testing.allocator.free(s2);
    sum = 0;
    for (s2) |x| {
        const want = (3 * dealChance(&u, &x.opp, &a) + dealChance(&u, &x.opp, &b)) / 4;
        try testing.expectApproxEqAbs(want, x.weight, 1e-12);
        try testing.expect(x.opp.counts[18] >= 2 or (x.opp.counts[1] >= 1 and x.opp.counts[3] >= 1));
        sum += x.weight;
    }
    try testing.expectApproxEqAbs(1, sum, 1e-12);

    // Leaves of no weight: the deal is random.
    const none = [_]Kept{.{ .tiles = &a, .weight = 0 }};
    const s3 = (try make(testing.allocator, &u, &none, 1000)).?;
    defer testing.allocator.free(s3);
    try testing.expectEqual(64, s3.len);
}

test "dealChance: a blank's designation is the blank" {
    const u = rackOf("?ABCDEFGH");
    const opp = rackOf("?ABCDEF");
    // A designated blank (bit 7) is kept as the blank.
    const kept = [_]MachineLetter{ 0x80 | 5, 1 };
    try testing.expectApproxEqAbs(1.0 / choose(7, 5), dealChance(&u, &opp, &kept), 1e-12);
}
