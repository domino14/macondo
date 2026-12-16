//! A heuristic leave: points for the tiles kept (omgnums/DESIGN.md). Guesses,
//! to be replaced by leaves trained in self-play.

const std = @import("std");
const tiles = @import("tiles.zig");
const Rack = tiles.Rack;

pub fn heuristic(r: *const Rack) i32 {
    var total: i32 = 0;
    for (r.*) |c| total += c;
    if (total == 0) return 0;
    var v: i32 = 0;
    v += 12 * @as(i32, r[tiles.blank_kind]);
    const eqs: i32 = r[tiles.equals];
    v += switch (eqs) {
        0 => -6,
        1 => 3,
        else => 1 - 4 * (eqs - 2),
    };
    const choices: i32 = @as(i32, r[tiles.plus_minus]) + r[tiles.times_divide];
    v += 2 * choices;
    var numbers: i32 = 0;
    for (0..21) |n| {
        const c: i32 = r[tiles.number(@intCast(n))];
        numbers += c;
        v += c * @as(i32, switch (n) {
            0...3 => 1,
            10, 12, 20 => -1,
            11, 14, 15, 16, 18 => -2,
            13, 17, 19 => -3,
            else => 0,
        });
    }
    var operators: i32 = choices;
    for ([_]tiles.Face{ tiles.plus, tiles.minus, tiles.times, tiles.divide }) |f| {
        const c: i32 = r[f];
        operators += c;
        if (c > 1) v -= 2 * (c - 1);
    }
    v -= 2 * @as(i32, @intCast(@abs(numbers - (operators + eqs + 1))));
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
