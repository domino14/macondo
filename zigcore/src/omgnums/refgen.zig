//! The reference move generator: every placement, every arrangement of
//! rack tiles, every meaning of each blank and choice tile, each line
//! checked by `equation.check` and scored as omgnums/RULES.md says. Slow on
//! purpose: the fast generator is tested against it.

const std = @import("std");
const Allocator = std.mem.Allocator;
const tiles = @import("tiles.zig");
const layout = @import("layout.zig");
const equation = @import("equation.zig");
const Square = tiles.Square;
const Face = tiles.Face;
const Layout = layout.Layout;
const dim = layout.dim;

const mv = @import("move.zig");
pub const Board = mv.Board;
pub const empty_board = mv.empty_board;
pub const Dir = mv.Dir;
pub const Move = mv.Move;
const at = mv.at;
const other = mv.other;
const extent = mv.extent;

const Gen = struct {
    gpa: Allocator,
    lay: *const Layout,
    orig: *const Board,
    /// `orig` with the move being built on it.
    b: Board,
    rack: tiles.Rack,
    out: *std.ArrayList(Move),
    dir: Dir = .across,
    line: usize = 0,
    start: usize = 0,
    len: usize = 0,
    holes: [dim]usize = undefined,
    n_holes: usize = 0,

    fn fill(self: *Gen, k: usize) Allocator.Error!void {
        if (k == self.n_holes) return self.leaf();
        const idx = at(self.dir, self.line, self.holes[k]);
        for (0..tiles.num_kinds) |kind| {
            if (self.rack[kind] == 0) continue;
            self.rack[kind] -= 1;
            for (tiles.designations(@intCast(kind))) |f| {
                self.b[idx] = tiles.square(@intCast(kind), f);
                try self.fill(k + 1);
            }
            self.b[idx] = tiles.empty;
            self.rack[kind] += 1;
        }
    }

    /// Whether the line is a valid equation, and its score.
    fn lineScore(self: *const Gen, dir: Dir, ln: usize, s: usize, n: usize) ?i32 {
        var faces: [dim]Face = undefined;
        var sum: i32 = 0;
        var mult: i32 = 1;
        for (0..n) |p| {
            const idx = at(dir, ln, s + p);
            const sq = self.b[idx];
            faces[p] = tiles.face(sq);
            var v: i32 = tiles.squareValue(sq);
            if (self.orig[idx] == tiles.empty) {
                const prem = self.lay[idx];
                v *= prem.pieceMultiplier();
                mult *= prem.equationMultiplier();
            }
            sum += v;
        }
        if (equation.check(faces[0..n]) != .valid) return null;
        return sum * mult;
    }

    fn leaf(self: *Gen) Allocator.Error!void {
        const cross = other(self.dir);
        if (self.n_holes == 1 and self.dir == .down) {
            // A one-tile play with a line across is listed across.
            const idx = at(self.dir, self.line, self.holes[0]);
            if (extent(&self.b, cross, idx)[2] >= 2) return;
        }
        var score = self.lineScore(self.dir, self.line, self.start, self.len) orelse return;
        for (self.holes[0..self.n_holes]) |pos| {
            const ln, const s, const n = extent(&self.b, cross, at(self.dir, self.line, pos));
            if (n < 2) continue;
            score += self.lineScore(cross, ln, s, n) orelse return;
        }
        if (self.n_holes == tiles.rack_size) score += tiles.bingo_bonus;
        var m: Move = .{
            .dir = self.dir,
            .row = @intCast(if (self.dir == .across) self.line else self.start),
            .col = @intCast(if (self.dir == .across) self.start else self.line),
            .squares = @splat(tiles.empty),
            .len = @intCast(self.len),
            .tiles_played = @intCast(self.n_holes),
            .score = score,
        };
        for (self.holes[0..self.n_holes]) |pos| m.squares[pos - self.start] = self.b[at(self.dir, self.line, pos)];
        try self.out.append(self.gpa, m);
    }
};

/// Appends every legal tile play for `rack` on `board` to `out`.
pub fn generate(gpa: Allocator, lay: *const Layout, board: *const Board, rack: tiles.Rack, out: *std.ArrayList(Move)) Allocator.Error!void {
    var in_rack: usize = 0;
    for (rack) |c| in_rack += c;
    const first = std.mem.allEqual(Square, board, tiles.empty);
    var g: Gen = .{ .gpa = gpa, .lay = lay, .orig = board, .b = board.*, .rack = rack, .out = out };
    for ([_]Dir{ .across, .down }) |dir| {
        g.dir = dir;
        for (0..dim) |ln| {
            g.line = ln;
            for (0..dim) |s| {
                if (s > 0 and board[at(dir, ln, s - 1)] != tiles.empty) continue;
                var holes: usize = if (board[at(dir, ln, s)] == tiles.empty) 1 else 0;
                for (s + 1..dim) |e| {
                    if (board[at(dir, ln, e)] == tiles.empty) holes += 1;
                    if (holes > in_rack) break;
                    if (e + 1 < dim and board[at(dir, ln, e + 1)] != tiles.empty) continue;
                    if (holes == 0) continue;
                    if (!placeable(board, first, dir, ln, s, e)) continue;
                    g.start = s;
                    g.len = e - s + 1;
                    g.n_holes = 0;
                    for (s..e + 1) |p| if (board[at(dir, ln, p)] == tiles.empty) {
                        g.holes[g.n_holes] = p;
                        g.n_holes += 1;
                    };
                    try g.fill(0);
                }
            }
        }
    }
}

/// The first play covers the star; a later one touches a board tile.
fn placeable(board: *const Board, first: bool, dir: Dir, ln: usize, s: usize, e: usize) bool {
    if (first) {
        for (s..e + 1) |p| if (at(dir, ln, p) == layout.center) return true;
        return false;
    }
    for (s..e + 1) |p| {
        const idx = at(dir, ln, p);
        if (board[idx] != tiles.empty) return true;
        if (extent(board, other(dir), idx)[2] >= 2) return true;
    }
    return false;
}

// Tests.

const testing = std.testing;

const place = mv.place;

const Gened = struct {
    moves: std.ArrayList(Move) = .empty,
    texts: std.ArrayList([]u8) = .empty,

    fn deinit(self: *Gened) void {
        for (self.texts.items) |t| testing.allocator.free(t);
        self.texts.deinit(testing.allocator);
        self.moves.deinit(testing.allocator);
    }

    fn find(self: *const Gened, text: []const u8) ?Move {
        for (self.texts.items, self.moves.items) |t, m| if (std.mem.eql(u8, t, text)) return m;
        return null;
    }
};

fn gen(board: *const Board, rack: []const u8) !Gened {
    var g: Gened = .{};
    errdefer g.deinit();
    try generate(testing.allocator, &layout.standard, board, try tiles.parseRack(rack), &g.moves);
    for (g.moves.items) |*m| {
        var w: std.Io.Writer.Allocating = .init(testing.allocator);
        errdefer w.deinit();
        try m.write(&w.writer);
        try g.texts.append(testing.allocator, try w.toOwnedSlice());
    }
    // No move twice.
    const sorted = try testing.allocator.dupe([]u8, g.texts.items);
    defer testing.allocator.free(sorted);
    std.mem.sort([]u8, sorted, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    for (sorted[1..], sorted[0..sorted.len -| 1]) |a, b| try testing.expect(!std.mem.eql(u8, a, b));
    return g;
}

test "first play: 6=6 three ways, each way across and down" {
    var g = try gen(&empty_board, "66=");
    defer g.deinit();
    try testing.expectEqual(6, g.moves.items.len);
    // The star triples whichever tile covers it.
    try testing.expectEqual(9, g.find("8F 6=6").?.score);
    try testing.expectEqual(7, g.find("8G 6=6").?.score);
    try testing.expectEqual(9, g.find("8H 6=6").?.score);
    try testing.expectEqual(7, g.find("H7 6=6").?.score);
}

test "a blank is whatever the line needs" {
    var g = try gen(&empty_board, "?=5");
    defer g.deinit();
    // 5=?5 and ?5=5, three places each, across and down.
    try testing.expectEqual(12, g.moves.items.len);
    try testing.expectEqual(7, g.find("8F ?5=5").?.score);
    try testing.expectEqual(3, g.find("8F 5=?5").?.score);
}

test "a choice tile plays as either operator and scores 1" {
    var g = try gen(&empty_board, "22~+4=");
    defer g.deinit();
    // 2=2 (6 placements), and 2+2=4, 4=2+2, 2=4-2, 4-2=2 (10 each).
    try testing.expectEqual(46, g.moves.items.len);
    // 1 + 1 + (1×3 on the star) + 1 + 2.
    try testing.expectEqual(8, g.find("8F 2~+2=4").?.score);
    try testing.expect(g.find("8F 4~-2=2") != null);
    try testing.expect(g.find("8F 2~-2=4") == null);
}

test "a bingo adds 40" {
    var g = try gen(&empty_board, "12+34=46");
    defer g.deinit();
    // On the red square, with 3 on orange and 6 on the star:
    // (1 + 1 + 2 + 1×2 + 2 + 1 + 2 + 2×3) × 3 + 40.
    try testing.expectEqual(91, g.find("8A 12+34=46").?.score);
}

test "a hook scores both equations" {
    var b = empty_board;
    try place(&b, .down, 7, 7, "5*0=0");
    var g = try gen(&b, "4-1=3");
    defer g.deinit();
    // 4-1=3 across row 7, its 1 on top of 5*0=0, making 15*0=0:
    // (2 + 2×2 + 1 + 1×2 + 1) + (1 + 2 + 2 + 1 + 1 + 1).
    const m = g.find("7F 4-1=3").?;
    try testing.expectEqual(18, m.score);
    try testing.expectEqual(5, m.tiles_played);
}

test "no parallel plays" {
    var b = empty_board;
    try place(&b, .across, 7, 5, "3+4=7");
    var g = try gen(&b, "1=1");
    defer g.deinit();
    for (g.moves.items) |m| {
        // Every tile laid beside 3+4=7 would make a 2-tile line.
        if (m.dir == .across) try testing.expect(m.row != 6 and m.row != 8);
    }
    // Through its = instead.
    try testing.expect(g.find("I7 1.1") != null);
}

test "a play through board tiles extends their equation" {
    var b = empty_board;
    try place(&b, .across, 7, 5, "3+4=7");
    var g = try gen(&b, "9-+3");
    defer g.deinit();
    // An example: 9-3+4=7+3.
    try testing.expect(g.find("8D 9-.....+3") != null);
    // A digit beside a board digit joins it: 2+3=5 becomes 52+3=55.
    var b2 = empty_board;
    try place(&b2, .across, 7, 5, "2+3=5");
    var g2 = try gen(&b2, "55");
    defer g2.deinit();
    try testing.expect(g2.find("8E 5.....5") != null);
}
