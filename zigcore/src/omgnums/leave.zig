//! A heuristic leave: points for the tiles kept (omgnums/DESIGN.md). Guesses,
//! to be replaced by leaves trained in self-play.

const std = @import("std");
const tiles = @import("tiles.zig");
const Klv = @import("../data/kwg.zig").Klv;
const Rack = tiles.Rack;

/// Leave values, and the equity they add to (score plus leave), are in
/// thousandths of a point.
pub const scale: i32 = 1000;

/// The heuristic leave's weights, in points: DESIGN.md's table, the
/// defaults.
pub const Weights = struct {
    /// Each blank.
    blank: i32 = 12,
    /// No `=` kept, one, two, and each beyond two.
    eq_none: i32 = -6,
    eq_one: i32 = 3,
    eq_two: i32 = 1,
    eq_extra: i32 = -4,
    /// Each choice tile.
    choice: i32 = 2,
    /// Each 0-3; each 10, 12, 20; each 11, 14, 15, 16, 18; each 13, 17, 19.
    small: i32 = 1,
    big: i32 = -1,
    bigger: i32 = -2,
    biggest: i32 = -3,
    /// Times the gap between numbers and symbols (operators, `=`, plus one).
    balance: i32 = -2,
    /// Each copy of an operator beyond the first.
    dup_op: i32 = -2,
};

/// A leave for the move generator: weights, a table, KLV2 leaves (the
/// engine's, by machine letter: omgnums/klv.zig), or the endgame's.
pub const Leave = union(enum) {
    heuristic: Weights,
    table: *const Table,
    klv: *const Klv,
    endgame,

    pub fn value(self: *const Leave, r: *const Rack) i32 {
        return switch (self.*) {
            .heuristic => |*w| weighted(w, r),
            .table => |t| t.value(r),
            .klv => |k| klvValue(k, r),
            .endgame => endgame(r),
        };
    }
};

/// A leave's KLV2 value in thousandths; 0 for a full rack, which no
/// play leaves.
pub fn klvValue(k: *const Klv, r: *const Rack) i32 {
    var word: [max_leave]u8 = undefined;
    var n: usize = 0;
    for (r.*, 0..) |c, kind| for (0..c) |_| {
        if (n == max_leave) return 0;
        word[n] = @intCast(kind);
        n += 1;
    };
    return @intFromFloat(@round(k.leaveValue(word[0..n]) * @as(f64, @floatFromInt(scale))));
}

/// The most tiles a leave keeps: a play places at least one.
pub const max_leave = tiles.rack_size - 1;

/// C(n, k) for n up to the lattice's largest and k up to `max_leave`.
const binom: [tiles.num_kinds + max_leave + 1][max_leave + 1]u32 = blk: {
    @setEvalBranchQuota(10000);
    var c: [tiles.num_kinds + max_leave + 1][max_leave + 1]u32 = undefined;
    for (0..c.len) |n| for (0..max_leave + 1) |k| {
        c[n][k] = if (k == 0) 1 else if (n == 0) 0 else c[n - 1][k - 1] + c[n - 1][k];
    };
    break :blk c;
};

/// Every set of 0 to `max_leave` tiles over the 29 kinds, blanks
/// included, has a rank below this: C(29 + 7, 7).
pub const lattice_size: u32 = binom[tiles.num_kinds + max_leave][max_leave];

/// A leave's rank: by size, then within a size the combinatorial number
/// system on its kinds in order (the i-th kind plus i, counting from 0,
/// makes them strictly increasing). Sets of more than `max_leave` tiles
/// have none.
pub fn rank(r: *const Rack) ?u32 {
    var n: u32 = 0;
    var within: u32 = 0;
    for (r.*, 0..) |c, kind| for (0..c) |_| {
        if (n == max_leave) return null;
        n += 1;
        within += binom[kind + n - 1][n];
    };
    // The sets of fewer tiles: sum over j < n of C(29 + j - 1, j).
    const before = if (n == 0) 0 else binom[tiles.num_kinds + n - 1][n - 1];
    return before + within;
}

/// Leave values by rank, in thousandths of a point; a leave never valued
/// takes the heuristic's value.
pub const Table = struct {
    values: []i32,
    fallback: Weights = .{},

    pub const unvalued = std.math.minInt(i32);

    /// Every leave unvalued.
    pub fn init(gpa: std.mem.Allocator) std.mem.Allocator.Error!Table {
        const v = try gpa.alloc(i32, lattice_size);
        @memset(v, unvalued);
        return .{ .values = v };
    }

    pub fn deinit(t: *Table, gpa: std.mem.Allocator) void {
        gpa.free(t.values);
    }

    pub fn value(t: *const Table, r: *const Rack) i32 {
        const i = rank(r) orelse return weighted(&t.fallback, r);
        const v = t.values[i];
        return if (v == unvalued) weighted(&t.fallback, r) else v;
    }

    pub fn valued(t: *const Table) usize {
        var n: usize = 0;
        for (t.values) |v| n += @intFromBool(v != unvalued);
        return n;
    }
};

/// The heuristic leave with the default weights.
pub fn heuristic(r: *const Rack) i32 {
    return weighted(&.{}, r);
}

pub fn weighted(w: *const Weights, r: *const Rack) i32 {
    var total: i32 = 0;
    for (r.*) |c| total += c;
    if (total == 0) return 0;
    var v: i32 = 0;
    v += w.blank * @as(i32, r[tiles.blank_kind]);
    const eqs: i32 = r[tiles.equals];
    v += switch (eqs) {
        0 => w.eq_none,
        1 => w.eq_one,
        else => w.eq_two + w.eq_extra * (eqs - 2),
    };
    const choices: i32 = @as(i32, r[tiles.plus_minus]) + r[tiles.times_divide];
    v += w.choice * choices;
    var numbers: i32 = 0;
    for (0..21) |n| {
        const c: i32 = r[tiles.number(@intCast(n))];
        numbers += c;
        v += c * switch (n) {
            0...3 => w.small,
            10, 12, 20 => w.big,
            11, 14, 15, 16, 18 => w.bigger,
            13, 17, 19 => w.biggest,
            else => 0,
        };
    }
    var operators: i32 = choices;
    for ([_]tiles.Face{ tiles.plus, tiles.minus, tiles.times, tiles.divide }) |f| {
        const c: i32 = r[f];
        operators += c;
        if (c > 1) v += w.dup_op * (c - 1);
    }
    v += w.balance * @as(i32, @intCast(@abs(numbers - (operators + eqs + 1))));
    return v * scale;
}

/// With the bag empty: the tiles kept count against you, twice (the
/// opponent gains them when they go out).
pub fn endgame(r: *const Rack) i32 {
    var v: i32 = 0;
    for (r.*, 0..) |c, k| v += @as(i32, c) * tiles.values[k];
    return -2 * v * scale;
}

test "leaves of up to 3 tiles rank densely, by size" {
    const t = std.testing;
    try t.expectEqual(8_347_680, lattice_size);
    try t.expectEqual(0, rank(&@as(Rack, @splat(0))));
    const seen = try t.allocator.alloc(bool, binom[tiles.num_kinds + 3][3]);
    defer t.allocator.free(seen);
    @memset(seen, false);
    var r: Rack = @splat(0);
    var last_size: usize = 0;
    var last_rank: u32 = 0;
    for (0..tiles.num_kinds + 1) |a| for (a..tiles.num_kinds + 1) |b| for (b..tiles.num_kinds + 1) |c| {
        // Kind num_kinds is "no tile": sets of 0 to 3.
        r = @splat(0);
        for ([_]usize{ a, b, c }) |k| if (k < tiles.num_kinds) {
            r[k] += 1;
        };
        const i = rank(&r).?;
        try t.expect(i < seen.len);
        var size: usize = 0;
        for (r) |n| size += n;
        if (size > last_size) {
            try t.expect(i > last_rank);
            last_size = size;
        }
        last_rank = @max(last_rank, i);
        seen[i] = true;
    };
    for (seen) |x| try t.expect(x);
    const full = try tiles.parseRack("1234567=");
    try t.expectEqual(null, rank(&full));
    const seven = try tiles.parseRack("???????");
    try t.expect(rank(&seven).? < lattice_size);
}

test "a table gives its values and the heuristic's for the rest" {
    const t = std.testing;
    var tab: Table = try .init(t.allocator);
    defer tab.deinit(t.allocator);
    const a = try tiles.parseRack("12=");
    tab.values[rank(&a).?] = 7250;
    try t.expectEqual(7250, tab.value(&a));
    const b = try tiles.parseRack("12+");
    try t.expectEqual(heuristic(&b), tab.value(&b));
    try t.expectEqual(1, tab.valued());
}

test "a blank and an = are worth keeping, 13 17 19 aren't" {
    const t = std.testing;
    try t.expect(heuristic(&(try tiles.parseRack("?="))) > heuristic(&(try tiles.parseRack("[13][17]"))));
    try t.expectEqual(0, heuristic(&(try tiles.parseRack(""))));
    // 1 + 1 (two small numbers), +3 (one =), +2 (choice tile), and -2
    // for 2 numbers against 2 symbols: 5 points.
    try t.expectEqual(5000, heuristic(&(try tiles.parseRack("12=~+"))));
}
