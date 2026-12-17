//! Whether a line of faces is a valid OMGNums equation, by the grammar and
//! arithmetic of omgnums/RULES.md. A plain reading of the rules, for the
//! reference generator; the fast generator checks lines as it lays them.

const std = @import("std");
const tiles = @import("tiles.zig");
const Face = tiles.Face;

pub const Verdict = enum {
    valid,
    /// No `=`.
    no_equals,
    /// Not in the grammar: an empty side, two operators together, a
    /// side ending in an operator, a 4-digit number, a leading zero,
    /// `-0`, a big tile beside another number, and so on.
    syntax,
    divide_by_zero,
    /// Grammatical, but the sides differ.
    unequal,
};

/// An exact fraction in lowest terms, with a positive denominator. A line
/// is at most 15 tiles, so the numbers stay far inside `i128`.
const Rational = struct {
    n: i128,
    d: i128 = 1,

    fn norm(n: i128, d: i128) Rational {
        const g: i128 = @intCast(std.math.gcd(@abs(n), @abs(d)));
        const s: i128 = if (d < 0) -1 else 1;
        return .{ .n = @divExact(n, g) * s, .d = @divExact(d, g) * s };
    }

    fn add(a: Rational, b: Rational) Rational {
        return norm(a.n * b.d + b.n * a.d, a.d * b.d);
    }

    fn mul(a: Rational, b: Rational) Rational {
        return norm(a.n * b.n, a.d * b.d);
    }

    fn div(a: Rational, b: Rational) ?Rational {
        if (b.n == 0) return null;
        return norm(a.n * b.d, a.d * b.n);
    }

    fn eql(a: Rational, b: Rational) bool {
        return a.n == b.n and a.d == b.d;
    }
};

const SideError = error{ Syntax, DivideByZero };

/// The number at `f[i.*..]`: one tile 0–20, or 1 to 3 digit tiles with
/// no leading zero.
fn readNumber(f: []const Face, i: *usize) SideError!i128 {
    var j = i.*;
    while (j < f.len and tiles.isNumber(f[j])) j += 1;
    const run = f[i.*..j];
    i.* = j;
    if (run.len == 0) return error.Syntax;
    if (run.len == 1) return tiles.numberValue(run[0]);
    if (run.len > 3) return error.Syntax;
    var v: i128 = 0;
    for (run) |t| {
        if (!tiles.isDigit(t)) return error.Syntax;
        v = v * 10 + tiles.numberValue(t);
    }
    if (tiles.numberValue(run[0]) == 0) return error.Syntax;
    return v;
}

/// side := [ "-" ] number ( op number )*, with no `-` before a lone 0;
/// × and ÷ before + and -, each left to right.
fn evalSide(f: []const Face) SideError!Rational {
    var i: usize = 0;
    var sign: i128 = 1;
    if (f.len > 0 and f[0] == tiles.minus) {
        sign = -1;
        i = 1;
    }
    const first = try readNumber(f, &i);
    if (sign < 0 and first == 0) return error.Syntax;
    var sum: Rational = .{ .n = 0 };
    var term: Rational = .{ .n = sign * first };
    while (i < f.len) {
        const op = f[i];
        i += 1;
        const x: Rational = .{ .n = try readNumber(f, &i) };
        switch (op) {
            tiles.plus, tiles.minus => {
                sum = sum.add(term);
                term = .{ .n = if (op == tiles.plus) x.n else -x.n };
            },
            tiles.times => term = term.mul(x),
            tiles.divide => term = term.div(x) orelse return error.DivideByZero,
            else => unreachable, // readNumber stops only at a non-number
        }
    }
    return sum.add(term);
}

pub fn check(f: []const Face) Verdict {
    if (std.mem.indexOfScalar(Face, f, tiles.equals) == null) return .no_equals;
    var first: ?Rational = null;
    var unequal = false;
    var div0 = false;
    var sides = std.mem.splitScalar(Face, f, tiles.equals);
    while (sides.next()) |side| {
        if (side.len == 0) return .syntax;
        const v = evalSide(side) catch |e| switch (e) {
            error.Syntax => return .syntax,
            error.DivideByZero => {
                div0 = true;
                continue;
            },
        };
        if (first) |a| {
            if (!a.eql(v)) unequal = true;
        } else first = v;
    }
    if (div0) return .divide_by_zero;
    return if (unequal) .unequal else .valid;
}

const testing = std.testing;

fn checkText(s: []const u8) !Verdict {
    var sq: [32]tiles.Square = undefined;
    const n = try tiles.parseSquares(s, &sq);
    var f: [32]Face = undefined;
    for (sq[0..n], f[0..n]) |q, *o| o.* = tiles.face(q);
    return check(f[0..n]);
}

test "valid equations" {
    const ok = [_][]const u8{
        "6=6",
        "6=6=6",
        "2+2=4=8/2",
        "7*2=5+9",
        "9/3+5=4*2",
        "3+4=7",
        "9-3+4=7+3",
        "7-7=6*0",
        "8*3/6=1+1+2",
        "7-4+5=3+5",
        "4*3+4=16",
        "4*9/2+5=23",
        "0/5=0",
        "3+2*1=[10]*1-5",
        "12/3+2*1=[10]*1-5+1", // 12 from two digit tiles
        "[12]/3+2*1=[10]*1-5+1", // and from the 12 tile
        "4+5=3*3/1=81/9",
        "2/3=4/6",
        "6/4=3/2",
        "1/3*3=1",
        "-6=4-[10]",
        "-5=-5",
        "-[13]=-[13]",
        "[15]*0=0",
        "120=[12]*[10]",
        "999=999",
        "0=0",
    };
    for (ok) |s| testing.expectEqual(Verdict.valid, try checkText(s)) catch |e| {
        std.debug.print("{s}\n", .{s});
        return e;
    };
}

test "invalid equations" {
    const cases = [_]struct { []const u8, Verdict }{
        .{ "34", .no_equals },
        .{ "3+4", .no_equals },
        .{ "=", .syntax },
        .{ "6=", .syntax },
        .{ "=6", .syntax },
        .{ "6==6", .syntax },
        .{ "-7=6+-[13]", .syntax }, // a sign only starts a side
        .{ "2*-4=-8", .syntax },
        .{ "+5=5", .syntax }, // no leading plus
        .{ "-0=0", .syntax }, // no negative zero
        .{ "0=-0", .syntax },
        .{ "05=5", .syntax }, // no leading zeros
        .{ "00=0", .syntax },
        .{ "012=[12]", .syntax },
        .{ "1000=1000", .syntax }, // at most 3 digits
        .{ "1[10]=110", .syntax }, // a big tile touches no other number
        .{ "[10]0=100", .syntax },
        .{ "3+*4=7", .syntax },
        .{ "3+4+=7", .syntax },
        .{ "--5=5", .syntax },
        .{ "5/0=1", .divide_by_zero },
        .{ "0/0=0", .divide_by_zero },
        .{ "3+4=8", .unequal },
        .{ "6=6=7", .unequal },
        .{ "4*3+4=28", .unequal }, // × first
        .{ "-6=4+[10]", .unequal },
    };
    for (cases) |c| testing.expectEqual(c[1], try checkText(c[0])) catch |e| {
        std.debug.print("{s}\n", .{c[0]});
        return e;
    };
}
