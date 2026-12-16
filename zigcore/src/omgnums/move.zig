//! Boards and moves, shared by the move generators.

const std = @import("std");
const tiles = @import("tiles.zig");
const layout = @import("layout.zig");
const Square = tiles.Square;
const dim = layout.dim;

pub const Board = [layout.num_squares]Square;
pub const empty_board: Board = @splat(tiles.empty);

pub const Dir = enum { across, down };

pub const Move = struct {
    dir: Dir,
    /// The main line's first square.
    row: u8,
    col: u8,
    /// The main line from there: what each square gets, `empty` where it
    /// plays through a board tile.
    squares: [dim]Square,
    len: u8,
    tiles_played: u8,
    score: i32,

    pub fn line(self: *const Move) []const Square {
        return self.squares[0..self.len];
    }

    /// `8H 3+4=7` across (row, then column), `H8 3+4=7` down, with `.`
    /// for a board tile played through.
    pub fn write(self: *const Move, w: *std.Io.Writer) std.Io.Writer.Error!void {
        const c: u8 = 'A' + self.col;
        switch (self.dir) {
            .across => try w.print("{d}{c} ", .{ self.row + 1, c }),
            .down => try w.print("{c}{d} ", .{ c, self.row + 1 }),
        }
        for (self.line()) |sq| try tiles.writeSquare(w, sq);
    }
};

/// The square at `pos` on `line` (a row across, a column down).
pub inline fn at(dir: Dir, ln: usize, pos: usize) usize {
    return switch (dir) {
        .across => ln * dim + pos,
        .down => pos * dim + ln,
    };
}

pub inline fn other(dir: Dir) Dir {
    return if (dir == .across) .down else .across;
}

/// The unbroken line through square `idx` in direction `dir`: its first
/// position along the line and its length.
pub fn extent(b: *const Board, dir: Dir, idx: usize) struct { usize, usize, usize } {
    const ln, const pos = switch (dir) {
        .across => .{ idx / dim, idx % dim },
        .down => .{ idx % dim, idx / dim },
    };
    var s = pos;
    while (s > 0 and b[at(dir, ln, s - 1)] != tiles.empty) s -= 1;
    var e = pos;
    while (e + 1 < dim and b[at(dir, ln, e + 1)] != tiles.empty) e += 1;
    return .{ ln, s, e - s + 1 };
}

/// Puts `text` (tiles' text form) on the board from (row, col), 0-based.
pub fn place(b: *Board, dir: Dir, row: usize, col: usize, text: []const u8) tiles.ParseError!void {
    var sq: [dim]Square = undefined;
    const n = try tiles.parseSquares(text, &sq);
    for (sq[0..n], 0..) |q, i| {
        if (q != tiles.empty) b[at(dir, if (dir == .across) row else col, (if (dir == .across) col else row) + i)] = q;
    }
}

/// Puts the move's tiles on the board and takes them off the rack.
pub fn apply(m: *const Move, b: *Board, rack: *tiles.Rack) void {
    const ln: usize = if (m.dir == .across) m.row else m.col;
    const s: usize = if (m.dir == .across) m.col else m.row;
    for (m.line(), 0..) |q, i| {
        if (q == tiles.empty) continue;
        b[at(m.dir, ln, s + i)] = q;
        rack[tiles.kindOf(q)] -= 1;
    }
}
