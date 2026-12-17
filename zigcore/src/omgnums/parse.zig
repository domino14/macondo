//! Reading a line a tile at a time, for the move generator: `State.push`
//! takes the next face and gives the state after it, or null once no
//! continuation can make a valid equation (two operators together, a
//! fourth digit, a leading zero, `-0`, division by zero, a finished side
//! that differs from the first). `accepts` says whether the line read so
//! far is a valid equation.
//!
//! It reads the same grammar as `equation.check` (omgnums/RULES.md), written
//! independently so that the reference generator, which uses that, checks
//! this.

const std = @import("std");
const tiles = @import("tiles.zig");
const Face = tiles.Face;

/// An exact fraction in lowest terms with a positive denominator. Whole
/// numbers, nearly all of them, skip the gcd.
///
/// A line is at most 15 tiles, and a number is below 1000 (at most 20 a
/// tile), so the product of a side's numbers is below 10^11 (999·999·999·99)
/// and of a line's below 10^12. A side's value in lowest terms has a
/// denominator below that product and a numerator below its terms times
/// it, so values, and the difference of two sides, fit in `i64`; the
/// cross products of fractions are taken in `i128` before they are
/// reduced.
pub const Rational = struct {
    n: i64,
    d: i64 = 1,

    pub fn int(n: i64) Rational {
        return .{ .n = n };
    }

    fn norm(n: i128, d: i128) Rational {
        const g: i128 = @intCast(std.math.gcd(@abs(n), @abs(d)));
        const s: i128 = if (d < 0) -1 else 1;
        return .{ .n = @intCast(@divExact(n, g) * s), .d = @intCast(@divExact(d, g) * s) };
    }

    inline fn wide(x: i64) i128 {
        return x;
    }

    pub fn add(a: Rational, b: Rational) Rational {
        if (a.d == 1 and b.d == 1) return .{ .n = a.n + b.n };
        return norm(wide(a.n) * b.d + wide(b.n) * a.d, wide(a.d) * b.d);
    }

    pub fn mul(a: Rational, b: Rational) Rational {
        if (a.d == 1 and b.d == 1) return .{ .n = a.n * b.n };
        return norm(wide(a.n) * b.n, wide(a.d) * b.d);
    }

    pub fn div(a: Rational, b: Rational) ?Rational {
        if (b.n == 0) return null;
        if (b.d == 1 and a.d == 1 and @rem(a.n, b.n) == 0) return .{ .n = @divExact(a.n, b.n) };
        return norm(wide(a.n) * b.d, wide(a.d) * b.n);
    }

    pub fn eql(a: Rational, b: Rational) bool {
        return a.n == b.n and a.d == b.d;
    }
};

pub const Phase = enum(u8) {
    /// Before a side's first tile: a number or a `-`.
    side_start,
    /// After a side's leading `-`: a number.
    after_sign,
    /// After an operator: a number.
    after_op,
    /// In a number: more digits, an operator or `=`.
    in_number,
};

/// A blank played as a number and left unknown: the number `N` it is in
/// is `na + nb·d` for the blank's value `d`, and `N` appears once in its
/// side, as `coef·N` or `coef/N`. So when that side is compared with
/// another, `N`, and from it `d`, can be solved for: no value, one, or
/// (when `coef` is 0) every value the square allows.
pub const Stage = enum(u8) {
    /// No unknown.
    none,
    /// In the number being read.
    number,
    /// In the term being read (`term` is `coef`).
    term,
    /// In the side being read (`coef` is set).
    side,
    /// In the first side, whose value is `first + coef·N` (or `/N`).
    first,
    /// The last push solved it: the values are in `solved`, and the rest
    /// of the state is to be read again with the blank set.
    solved,
};

pub const State = struct {
    phase: Phase = .side_start,
    /// The `=`s read.
    eqs: u8 = 0,
    /// The side began with `-`.
    signed: bool = false,
    /// The number being read is the side's first.
    first_number: bool = true,
    num: i32 = 0,
    num_len: u8 = 0,
    /// The number is one 10–20 tile.
    num_big: bool = false,
    /// The number's first digit is 0.
    lead0: bool = false,
    /// The term so far, its sign included, and how the number being read
    /// joins it (× or ÷).
    term: Rational = .int(1),
    join: Face = tiles.times,
    /// The side's finished terms.
    sum: Rational = .int(0),
    /// The first side's value, once `eqs` > 0.
    first: Rational = .int(0),

    // The unknown blank, if any.
    unk: Stage = .none,
    /// The blank was the number's first tile.
    blank_first: bool = false,
    /// `N` divides (`coef/N`) rather than multiplies.
    inverse: bool = false,
    /// The blank's values are 0–`dmax`; `d_nonzero` if 0 isn't one (a
    /// leading zero), `n_nonzero` if `N` can't be 0 (`-0`, `÷0`).
    dmax: u8 = 0,
    d_nonzero: bool = false,
    n_nonzero: bool = false,
    na: i32 = 0,
    nb: i32 = 0,
    coef: Rational = .int(0),
    /// With `unk == .solved`: a bit per value of the blank.
    solved: u32 = 0,

    /// Puts the number being read into the term; false if that can't be
    /// part of an equation.
    fn closeNumber(t: *State) bool {
        if (t.unk == .number) {
            t.dmax = if (t.num_len == 1) 20 else 9;
            t.d_nonzero = t.blank_first and t.num_len > 1;
            t.inverse = t.join == tiles.divide;
            t.n_nonzero = (t.first_number and t.signed) or t.inverse;
            t.na = t.num;
            t.unk = .term;
            return true;
        }
        if (t.first_number and t.signed and t.num == 0) return false; // -0
        const x: Rational = .int(t.num);
        t.term = if (t.join == tiles.times) t.term.mul(x) else t.term.div(x) orelse return false;
        return true;
    }

    /// Puts the term into the side's sum.
    fn closeTerm(t: *State) void {
        if (t.unk == .term) {
            t.coef = t.term;
            t.unk = .side;
        } else t.sum = t.sum.add(t.term);
    }

    /// Compares the side just finished (its value `sum`, with the unknown
    /// if `unk == .side`) with the first: false if they can't be equal.
    fn closeSide(t: *State) bool {
        if (t.eqs == 0) {
            t.first = t.sum;
            if (t.unk == .side) t.unk = .first;
            return true;
        }
        if (t.unk == .first) return t.solve(t.first, t.sum);
        if (t.unk == .side) return t.solve(t.sum, t.first);
        return t.sum.eql(t.first);
    }

    /// The blank's values for which `a + coef·N` (or `coef/N`) is `v`.
    fn solve(t: *State, a: Rational, v: Rational) bool {
        const diff = v.add(.{ .n = -a.n, .d = a.d });
        var mask: u32 = 0;
        if (t.coef.n == 0) {
            if (diff.n == 0) {
                for (0..t.dmax + 1) |d| {
                    if (t.d_nonzero and d == 0) continue;
                    if (t.n_nonzero and t.na + t.nb * @as(i32, @intCast(d)) == 0) continue;
                    mask |= @as(u32, 1) << @intCast(d);
                }
            }
        } else {
            // `N` = diff/coef, or coef/diff: a quotient that needn't be
            // a line's value, so taken in `i128` and not reduced.
            const num: i128, const den: i128 = if (t.inverse)
                .{ Rational.wide(t.coef.n) * diff.d, Rational.wide(t.coef.d) * diff.n }
            else
                .{ Rational.wide(diff.n) * t.coef.d, Rational.wide(diff.d) * t.coef.n };
            const whole = den != 0 and @rem(num, den) == 0;
            const q: i128 = if (whole) @divExact(num, den) else -1;
            if (q >= 0 and q <= 999) {
                const big_n: i32 = @intCast(q);
                const rest = big_n - t.na;
                if (@rem(rest, t.nb) == 0) {
                    const d = @divExact(rest, t.nb);
                    if (d >= 0 and d <= t.dmax and !(t.d_nonzero and d == 0) and !(t.n_nonzero and big_n == 0))
                        mask = @as(u32, 1) << @intCast(d);
                }
            }
        }
        t.unk = .solved;
        t.solved = mask;
        return mask != 0;
    }

    pub fn push(s: State, f: Face) ?State {
        var t = s;
        if (tiles.isNumber(f)) {
            const v = tiles.numberValue(f);
            if (s.phase == .in_number) {
                if (s.num_big or !tiles.isDigit(f) or s.num_len == 3 or s.lead0) return null;
                t.num = s.num * 10 + v;
                t.num_len += 1;
                if (s.unk == .number) t.nb = s.nb * 10;
            } else {
                t.phase = .in_number;
                t.num = v;
                t.num_len = 1;
                t.num_big = !tiles.isDigit(f);
                t.lead0 = v == 0;
            }
            return t;
        }
        switch (s.phase) {
            .side_start => {
                if (f != tiles.minus) return null;
                t.phase = .after_sign;
                t.signed = true;
                t.term = .int(-1);
                return t;
            },
            .after_sign, .after_op => return null,
            .in_number => {},
        }
        if (!t.closeNumber()) return null;
        t.first_number = false;
        switch (f) {
            tiles.plus, tiles.minus => {
                t.closeTerm();
                t.term = .int(if (f == tiles.plus) 1 else -1);
                t.join = tiles.times;
            },
            tiles.times, tiles.divide => t.join = f,
            tiles.equals => {
                t.closeTerm();
                if (!t.closeSide()) return null;
                t.eqs = s.eqs + 1;
                t.phase = .side_start;
                t.signed = false;
                t.first_number = true;
                t.term = .int(1);
                t.join = tiles.times;
                t.sum = .int(0);
                return t;
            },
            else => unreachable,
        }
        t.phase = .after_op;
        return t;
    }

    /// A blank as a number, its value unknown. Only one unknown at a time:
    /// with one already, the caller tries a blank's values one by one.
    pub fn pushUnknown(s: State) ?State {
        std.debug.assert(s.unk == .none);
        var t = s;
        if (s.phase == .in_number) {
            if (s.num_big or s.num_len == 3 or s.lead0) return null;
            t.num = s.num * 10;
            t.num_len += 1;
            t.blank_first = false;
        } else {
            t.phase = .in_number;
            t.num = 0;
            t.num_len = 1;
            t.num_big = false;
            t.lead0 = false;
            t.blank_first = true;
        }
        t.nb = 1;
        t.unk = .number;
        return t;
    }

    pub fn accepts(s: *const State) bool {
        std.debug.assert(s.unk == .none);
        if (s.phase != .in_number or s.eqs == 0) return false;
        var t = s.*;
        if (!t.closeNumber()) return false;
        t.closeTerm();
        return t.closeSide();
    }

    /// With an unknown: the blank's values that make the line read so far
    /// a valid equation, a bit each.
    pub fn acceptsWith(s: *const State) u32 {
        std.debug.assert(s.unk != .none and s.unk != .solved);
        if (s.phase != .in_number or s.eqs == 0) return 0;
        var t = s.*;
        if (!t.closeNumber()) return 0;
        t.closeTerm();
        _ = t.closeSide();
        return t.solved;
    }
};

const testing = std.testing;
const equation = @import("equation.zig");

/// Fewer random lines in a debug build.
const samples: usize = if (@import("builtin").mode == .debug) 20_000 else 300_000;

fn read(faces: []const Face) bool {
    var s: State = .{};
    for (faces) |f| s = s.push(f) orelse return false;
    return s.accepts();
}

test "reads every short line as equation.check does" {
    // Every line of up to 4 faces, and a sample of longer ones.
    var faces: [9]Face = undefined;
    var n: usize = 1;
    while (n <= 4) : (n += 1) {
        var idx: [9]usize = @splat(0);
        while (true) {
            for (faces[0..n], idx[0..n]) |*f, i| f.* = @intCast(i + 1);
            const want = equation.check(faces[0..n]) == .valid;
            testing.expectEqual(want, read(faces[0..n])) catch |e| {
                std.debug.print("{any}\n", .{faces[0..n]});
                return e;
            };
            var k: usize = 0;
            while (k < n) : (k += 1) {
                idx[k] += 1;
                if (idx[k] < tiles.num_faces) break;
                idx[k] = 0;
            }
            if (k == n) break;
        }
    }
    var prng: std.Random.DefaultPrng = .init(1);
    const r = prng.random();
    // Lines that look like equations: mostly digits, some operators.
    const pool = [_]Face{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 13, 21, tiles.plus, tiles.minus, tiles.times, tiles.divide, tiles.equals, tiles.equals };
    var valid: usize = 0;
    for (0..samples) |_| {
        const len = r.intRangeAtMost(usize, 3, 9);
        for (faces[0..len]) |*f| f.* = pool[r.uintLessThan(usize, pool.len)];
        const want = equation.check(faces[0..len]) == .valid;
        if (want) valid += 1;
        try testing.expectEqual(want, read(faces[0..len]));
    }
    try testing.expect(valid > samples / 2000);
}

test "an unknown blank is solved as trying each value would" {
    var prng: std.Random.DefaultPrng = .init(2);
    const r = prng.random();
    const pool = [_]Face{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 13, 21, tiles.plus, tiles.minus, tiles.times, tiles.divide, tiles.equals, tiles.equals };
    var faces: [9]Face = undefined;
    var solutions: usize = 0;
    for (0..samples) |_| {
        const len = r.intRangeAtMost(usize, 3, 9);
        for (faces[0..len]) |*f| f.* = pool[r.uintLessThan(usize, pool.len)];
        const at = r.uintLessThan(usize, len);
        // By trying each value.
        var want: u32 = 0;
        for (0..21) |d| {
            faces[at] = tiles.number(@intCast(d));
            if (read(faces[0..len])) want |= @as(u32, 1) << @intCast(d);
        }
        // By solving.
        var got: u32 = 0;
        var s: State = .{};
        const ok = for (faces[0..len], 0..) |f, i| {
            const n = (if (i == at) s.pushUnknown() else s.push(f)) orelse break false;
            if (n.unk == .solved) {
                // Read the rest with each value.
                var m = n.solved;
                while (m != 0) : (m &= m - 1) {
                    faces[at] = tiles.number(@intCast(@ctz(m)));
                    if (read(faces[0..len])) got |= m & (~m + 1);
                }
                break false;
            }
            s = n;
        } else true;
        if (ok) got = s.acceptsWith();
        testing.expectEqual(want, got) catch |e| {
            std.debug.print("{any} unknown at {d}\n", .{ faces[0..len], at });
            return e;
        };
        if (want != 0) solutions += 1;
    }
    try testing.expect(solutions > samples / 300);
}
