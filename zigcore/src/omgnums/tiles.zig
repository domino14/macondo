//! OMGNums tiles: faces, rack tiles, the distribution and tile values, and
//! a text form for tests (omgnums/DESIGN.md).
//!
//! A face is what a tile reads as on the board: a number 0–20 or one of
//! `+ - × ÷ =`. A rack tile (`Kind`) is a face tile, a blank, or one of
//! the two choice tiles (`+/-`, `×/÷`). A board square holds the face it
//! was played as and where it came from (a blank, a choice tile, or a
//! tile of that face).

const std = @import("std");

/// 1..21 are the numbers 0..20, then the operators and `=`. 0 is none.
pub const Face = u8;
pub const num_faces = 26;
pub const plus: Face = 22;
pub const minus: Face = 23;
pub const times: Face = 24;
pub const divide: Face = 25;
pub const equals: Face = 26;

pub inline fn number(n: u8) Face {
    std.debug.assert(n <= 20);
    return n + 1;
}

pub inline fn isNumber(f: Face) bool {
    return f >= 1 and f <= 21;
}

/// 0–9.
pub inline fn isDigit(f: Face) bool {
    return f >= 1 and f <= 10;
}

pub inline fn numberValue(f: Face) u8 {
    std.debug.assert(isNumber(f));
    return f - 1;
}

/// `+ - × ÷`.
pub inline fn isOperator(f: Face) bool {
    return f >= plus and f <= divide;
}

/// A board square: 0 is empty, else a face and its source bits.
pub const Square = u8;
pub const empty: Square = 0;
pub const from_blank: Square = 0x80;
pub const from_choice: Square = 0x40;

pub inline fn face(sq: Square) Face {
    return sq & 0x3f;
}

/// A rack tile. Faces are their own kinds.
pub const Kind = u8;
pub const blank_kind: Kind = 0;
pub const plus_minus: Kind = 27;
pub const times_divide: Kind = 28;
pub const num_kinds = 29;

/// Counts by kind.
pub const Rack = [num_kinds]u8;

pub const rack_size = 8;
pub const bingo_bonus = 40;

/// The 100 tiles.
pub const distribution: [num_kinds]u8 = blk: {
    var d: [num_kinds]u8 = @splat(0);
    d[blank_kind] = 4;
    const numbers = [21]u8{ 5, 6, 6, 5, 5, 4, 4, 4, 4, 4, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1 };
    for (numbers, 0..) |c, n| d[number(n)] = c;
    d[plus] = 4;
    d[minus] = 4;
    d[times] = 4;
    d[divide] = 4;
    d[equals] = 11;
    d[plus_minus] = 5;
    d[times_divide] = 4;
    break :blk d;
};

pub const values: [num_kinds]u8 = blk: {
    var v: [num_kinds]u8 = @splat(0);
    const numbers = [21]u8{ 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 4, 3, 6, 4, 4, 4, 6, 4, 7, 5 };
    for (numbers, 0..) |x, n| v[number(n)] = x;
    v[plus] = 2;
    v[minus] = 2;
    v[times] = 2;
    v[divide] = 2;
    v[equals] = 1;
    v[plus_minus] = 1;
    v[times_divide] = 1;
    break :blk v;
};

/// The rack tile a square's tile goes back to.
pub fn kindOf(sq: Square) Kind {
    if (sq & from_blank != 0) return blank_kind;
    const f = face(sq);
    if (sq & from_choice != 0) return if (f == plus or f == minus) plus_minus else times_divide;
    return f;
}

pub fn squareValue(sq: Square) u8 {
    return values[kindOf(sq)];
}

const all_faces: [num_faces]Face = blk: {
    var a: [num_faces]Face = undefined;
    for (&a, 1..) |*f, i| f.* = i;
    break :blk a;
};

/// The faces a rack tile can be played as.
pub fn designations(k: Kind) []const Face {
    return switch (k) {
        blank_kind => &all_faces,
        plus_minus => &.{ plus, minus },
        times_divide => &.{ times, divide },
        else => all_faces[k - 1 ..][0..1],
    };
}

/// The square a rack tile makes played as `f`.
pub fn square(k: Kind, f: Face) Square {
    return switch (k) {
        blank_kind => f | from_blank,
        plus_minus, times_divide => f | from_choice,
        else => f,
    };
}

// The text form.

pub const ParseError = error{BadTile};

fn operatorFace(c: u8) ?Face {
    return switch (c) {
        '+' => plus,
        '-' => minus,
        '*', 'x' => times,
        '/' => divide,
        '=' => equals,
        else => null,
    };
}

/// One face at `s[i.*..]`: a digit, `[n]` or an operator.
fn parseFace(s: []const u8, i: *usize) ParseError!Face {
    if (i.* >= s.len) return error.BadTile;
    const c = s[i.*];
    if (c >= '0' and c <= '9') {
        i.* += 1;
        return number(c - '0');
    }
    if (c == '[') {
        const close = std.mem.indexOfScalarPos(u8, s, i.*, ']') orelse return error.BadTile;
        const n = std.fmt.parseInt(u8, s[i.* + 1 .. close], 10) catch return error.BadTile;
        if (n > 20) return error.BadTile;
        i.* = close + 1;
        return number(n);
    }
    if (operatorFace(c)) |f| {
        i.* += 1;
        return f;
    }
    return error.BadTile;
}

/// Squares from text such as `15*0=0`, `?7-~-[13]`; `.` is `empty`
/// (for a played-through square in a move). Returns how many it wrote.
pub fn parseSquares(s: []const u8, out: []Square) ParseError!usize {
    var i: usize = 0;
    var n: usize = 0;
    while (i < s.len) : (n += 1) {
        if (n == out.len) return error.BadTile;
        switch (s[i]) {
            '.' => {
                i += 1;
                out[n] = empty;
            },
            '?' => {
                i += 1;
                out[n] = (try parseFace(s, &i)) | from_blank;
            },
            '~' => {
                i += 1;
                const f = try parseFace(s, &i);
                if (!isOperator(f)) return error.BadTile;
                out[n] = f | from_choice;
            },
            else => out[n] = try parseFace(s, &i),
        }
    }
    return n;
}

/// A rack from text such as `?~+5=[13]`.
pub fn parseRack(s: []const u8) ParseError!Rack {
    var r: Rack = @splat(0);
    var i: usize = 0;
    while (i < s.len) {
        switch (s[i]) {
            '?' => {
                i += 1;
                r[blank_kind] += 1;
            },
            '~' => {
                i += 1;
                const f = try parseFace(s, &i);
                if (f == plus or f == minus) {
                    r[plus_minus] += 1;
                } else if (f == times or f == divide) {
                    r[times_divide] += 1;
                } else return error.BadTile;
            },
            else => r[try parseFace(s, &i)] += 1,
        }
    }
    return r;
}

pub fn writeFace(w: *std.Io.Writer, f: Face) std.Io.Writer.Error!void {
    if (isDigit(f)) return w.writeByte('0' + numberValue(f));
    if (isNumber(f)) return w.print("[{d}]", .{numberValue(f)});
    try w.writeByte(switch (f) {
        plus => '+',
        minus => '-',
        times => '*',
        divide => '/',
        equals => '=',
        else => unreachable,
    });
}

pub fn writeSquare(w: *std.Io.Writer, sq: Square) std.Io.Writer.Error!void {
    if (sq == empty) return w.writeByte('.');
    if (sq & from_blank != 0) try w.writeByte('?');
    if (sq & from_choice != 0) try w.writeByte('~');
    try writeFace(w, face(sq));
}

const testing = std.testing;

test "the distribution is the 100 tiles" {
    var total: u32 = 0;
    for (distribution) |c| total += c;
    try testing.expectEqual(100, total);
    var numbers: u32 = 0;
    for (1..22) |f| numbers += distribution[f];
    try testing.expectEqual(60, numbers);
}

test "text form round trip" {
    var sq: [16]Square = undefined;
    const n = try parseSquares("?7-~-[13]=.2x~/", &sq);
    try testing.expectEqual(9, n);
    try testing.expectEqual(number(7) | from_blank, sq[0]);
    try testing.expectEqual(minus | from_choice, sq[2]);
    try testing.expectEqual(number(13), sq[3]);
    try testing.expectEqual(empty, sq[5]);
    var buf: [64]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    for (sq[0..n]) |s| try writeSquare(&w, s);
    try testing.expectEqualStrings("?7-~-[13]=.2*~/", w.buffered());

    const r = try parseRack("?~+~/5=[13]5");
    try testing.expectEqual(1, r[blank_kind]);
    try testing.expectEqual(1, r[plus_minus]);
    try testing.expectEqual(1, r[times_divide]);
    try testing.expectEqual(2, r[number(5)]);
    try testing.expectEqual(1, r[number(13)]);
}

test "a choice tile scores 1 and goes back as itself" {
    try testing.expectEqual(1, squareValue(minus | from_choice));
    try testing.expectEqual(2, squareValue(minus));
    try testing.expectEqual(0, squareValue(number(19) | from_blank));
    try testing.expectEqual(7, squareValue(number(19)));
    try testing.expectEqual(times_divide, kindOf(divide | from_choice));
}
