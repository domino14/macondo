//! The OMGNums board's premium squares (omgnums/RULES.md).

const std = @import("std");

pub const dim = 15;
pub const num_squares = dim * dim;
pub const center = 7 * dim + 7;

pub const Premium = enum(u8) {
    none,
    /// Orange, and the star: the tile's value ×2.
    double_piece,
    /// Blue: the tile's value ×3.
    triple_piece,
    /// Yellow: the line ×2.
    double_equation,
    /// Red: the line ×3.
    triple_equation,

    pub fn pieceMultiplier(p: Premium) u8 {
        return switch (p) {
            .double_piece => 2,
            .triple_piece => 3,
            else => 1,
        };
    }

    pub fn equationMultiplier(p: Premium) u8 {
        return switch (p) {
            .double_equation => 2,
            .triple_equation => 3,
            else => 1,
        };
    }
};

pub const Layout = [num_squares]Premium;

/// A layout from 15 rows of 15 of `R Y B O * .` (the star is a double
/// piece square).
pub fn parse(comptime rows: [dim]*const [dim]u8) Layout {
    var l: Layout = undefined;
    for (rows, 0..) |row, r| {
        for (row, 0..) |c, col| l[r * dim + col] = switch (c) {
            'R' => .triple_equation,
            'Y' => .double_equation,
            'B' => .triple_piece,
            'O', '*' => .double_piece,
            '.' => .none,
            else => @compileError("bad layout square"),
        };
    }
    return l;
}

pub const standard: Layout = parse(.{
    "R..O...R...O..R",
    ".Y...B...B...Y.",
    "..Y...O.O...Y..",
    "O..Y...O...Y..O",
    "....B.....B....",
    ".B...B...B...B.",
    "..O...O.O...O..",
    "R..O...*...O..R",
    "..O...O.O...O..",
    ".B...B...B...B.",
    "....B.....B....",
    "O..Y...O...Y..O",
    "..Y...O.O...Y..",
    ".Y...B...B...Y.",
    "R..O...R...O..R",
});

test "the standard board is symmetric" {
    for (0..dim) |r| for (0..dim) |c| {
        const p = standard[r * dim + c];
        try std.testing.expectEqual(p, standard[c * dim + r]);
        try std.testing.expectEqual(p, standard[(dim - 1 - r) * dim + c]);
        try std.testing.expectEqual(p, standard[r * dim + (dim - 1 - c)]);
    };
    try std.testing.expectEqual(Premium.double_piece, standard[center]);
    try std.testing.expectEqual(Premium.triple_piece, standard[4 * dim + 4]);
}
