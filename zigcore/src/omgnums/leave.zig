//! A heuristic leave: points for the tiles kept (omgnums/DESIGN.md). Guesses,
//! to be replaced by leaves trained in self-play.

const std = @import("std");
const tiles = @import("tiles.zig");
const Rack = tiles.Rack;

/// The heuristic leave's weights: DESIGN.md's table, the defaults.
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

/// A leave for the move generator: weights, or the endgame's.
pub const Leave = union(enum) {
    heuristic: Weights,
    endgame,

    pub fn value(self: *const Leave, r: *const Rack) i32 {
        return switch (self.*) {
            .heuristic => |*w| weighted(w, r),
            .endgame => endgame(r),
        };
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
    return v;
}

/// With the bag empty: the tiles kept count against you, twice (the
/// opponent gains them when they go out).
pub fn endgame(r: *const Rack) i32 {
    var v: i32 = 0;
    for (r.*, 0..) |c, k| v += @as(i32, c) * tiles.values[k];
    return -2 * v;
}

test "a blank and an = are worth keeping, 13 17 19 aren't" {
    const t = std.testing;
    try t.expect(heuristic(&(try tiles.parseRack("?="))) > heuristic(&(try tiles.parseRack("[13][17]"))));
    try t.expectEqual(0, heuristic(&(try tiles.parseRack(""))));
    // 1 + 1 (two small numbers), +3 (one =), +2 (choice tile), and -2
    // for 2 numbers against 2 symbols.
    try t.expectEqual(5, heuristic(&(try tiles.parseRack("12=~+"))));
}
