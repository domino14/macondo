//! The OMGNums move generator (omgnums/DESIGN.md).
//!
//! Cross-sets first: for each empty square and direction, the faces its
//! cross line accepts, and that line's score without the new tile. Then,
//! from each square a main line can start on, it lays tiles left to right,
//! reading the line with `parse.State` as it goes, so a branch ends at the
//! first tile no equation can continue from. A blank played as a number
//! where nothing crosses isn't tried as each of 0–20: it is left unknown,
//! and the number it makes is solved for when its side is compared with
//! another (see `Unknown`).
//!
//! It lists exactly what `refgen` lists, which the tests check on random
//! games.

const std = @import("std");
const Allocator = std.mem.Allocator;
const tiles = @import("tiles.zig");
const layout = @import("layout.zig");
const mv = @import("move.zig");
const parse = @import("parse.zig");
const Leave = @import("leave.zig").Leave;
const Square = tiles.Square;
const Face = tiles.Face;
const Board = mv.Board;
const Dir = mv.Dir;
const Move = mv.Move;
const at = mv.at;
const dim = layout.dim;
const num_squares = layout.num_squares;

/// A bit per face.
pub const FaceSet = u32;
const all_faces: FaceSet = ((1 << (tiles.num_faces + 1)) - 1) & ~@as(FaceSet, 1);
const number_faces: FaceSet = ((1 << 22) - 1) & ~@as(FaceSet, 1);

inline fn bit(f: Face) FaceSet {
    return @as(FaceSet, 1) << @intCast(f);
}

/// What a square offers a main line in one direction.
pub const Cross = struct {
    /// The faces the cross line accepts; `all_faces` with no cross line.
    allowed: FaceSet = all_faces,
    /// A cross line forms (the square has a tile beside it the other way).
    crossed: bool = false,
    /// The values of the cross line's board tiles.
    sum: i32 = 0,
};

pub const Generator = struct {
    gpa: Allocator,
    lay: *const Layout,
    board: *const Board,
    out: *std.ArrayList(Move),
    cross: [2][num_squares]Cross = undefined,
    first: bool = false,
    rack: tiles.Rack = undefined,
    in_rack: u8 = 0,

    // The line being laid.
    dir: Dir = .across,
    line: usize = 0,
    start: usize = 0,
    /// The board with the move so far on it.
    b: Board = undefined,
    /// Empty squares before the line connects, from each position: how
    /// many tiles it takes to get there (a board tile, a crossed square,
    /// or the star on the first play).
    need: [dim + 1]u8 = undefined,
    /// A board `=` at or after each position.
    eq_ahead: [dim + 1]bool = undefined,
    /// With `best`, moves go to it instead of `out`.
    best: ?*Best = null,
    /// With `recorder`, plays go to it instead (`generatePool`).
    recorder: ?Recorder = null,
    /// The most tiles a play places.
    max_placed: u8 = tiles.rack_size,

    const Layout = layout.Layout;

    pub fn init(gpa: Allocator, lay: *const Layout, board: *const Board, out: *std.ArrayList(Move)) Generator {
        var g: Generator = .{ .gpa = gpa, .lay = lay, .board = board, .out = out };
        g.first = std.mem.allEqual(Square, board, tiles.empty);
        for ([_]Dir{ .across, .down }) |d| {
            for (0..num_squares) |idx| g.cross[@backingInt(d)][idx] = crossAt(board, d, idx);
        }
        return g;
    }

    /// Appends every legal tile play for `rack` to `out`.
    pub fn generate(self: *Generator, rack: tiles.Rack) Allocator.Error!void {
        for ([_]Dir{ .across, .down }) |d| {
            for (0..dim) |ln| try self.generateLine(rack, d, ln);
        }
    }

    /// The plays whose main line is line `ln` in direction `d`.
    pub fn generateLine(self: *Generator, rack: tiles.Rack, d: Dir, ln: usize) Allocator.Error!void {
        self.rack = rack;
        var n: usize = 0;
        for (rack) |c| n += c;
        self.in_rack = @intCast(@min(n, self.max_placed));
        self.b = self.board.*;
        self.dir = d;
        self.line = ln;
        self.computeNeed();
        for (0..dim) |s| {
            if (s > 0 and self.board[at(d, ln, s - 1)] != tiles.empty) continue;
            if (self.need[s] > self.in_rack) continue;
            self.start = s;
            try self.extend(s, .{}, .{});
        }
    }

    /// Every play from `pool` (of any size: at most a rack's worth of it
    /// placed), each given to `recorder` with what it leaves of the pool
    /// and its score, not listed. For the census: a play whose unknown
    /// blank could be several numbers is recorded once, as its tiles and
    /// score are the same whatever the blank means.
    pub fn generatePool(self: *Generator, pool: tiles.Rack, recorder: Recorder) Allocator.Error!void {
        for ([_]Dir{ .across, .down }) |d| {
            for (0..dim) |ln| try self.generatePoolLine(pool, recorder, d, ln);
        }
    }

    /// `generatePool`'s plays on one line.
    pub fn generatePoolLine(self: *Generator, pool: tiles.Rack, recorder: Recorder, d: Dir, ln: usize) Allocator.Error!void {
        self.recorder = recorder;
        defer self.recorder = null;
        try self.generateLine(pool, d, ln);
    }

    fn computeNeed(self: *Generator) void {
        const inf = 255;
        self.need[dim] = inf;
        self.eq_ahead[dim] = false;
        var p: usize = dim;
        while (p > 0) {
            p -= 1;
            const idx = at(self.dir, self.line, p);
            self.eq_ahead[p] = self.eq_ahead[p + 1] or tiles.face(self.board[idx]) == tiles.equals;
            if (self.board[idx] != tiles.empty) {
                self.need[p] = 0;
            } else if (self.anchor(idx)) {
                self.need[p] = 1;
            } else {
                self.need[p] = if (self.need[p + 1] == inf) inf else self.need[p + 1] + 1;
            }
        }
    }

    inline fn anchor(self: *const Generator, idx: usize) bool {
        if (self.first) return idx == layout.center;
        return self.cross[@backingInt(self.dir)][idx].crossed;
    }

    /// The move so far.
    const Path = struct {
        holes: u8 = 0,
        connected: bool = false,
        /// The main line's tile values (piece premiums in) and its
        /// equation multiplier.
        sum: i32 = 0,
        mult: i32 = 1,
        /// The cross lines' scores.
        cross: i32 = 0,
        /// The square of the blank left unknown, while there is one.
        unknown_at: u16 = 0,
    };

    /// Lays the square at `pos` and goes on.
    fn extend(self: *Generator, pos: usize, st: parse.State, path: Path) Allocator.Error!void {
        const idx = at(self.dir, self.line, pos);
        const bsq = self.board[idx];
        if (bsq != tiles.empty) {
            var p = path;
            p.connected = true;
            p.sum += tiles.squareValue(bsq);
            return self.after(pos, st.push(tiles.face(bsq)) orelse return, p);
        }
        if (path.holes == self.in_rack) return;
        if (!path.connected and path.holes + self.need[pos] > self.in_rack) return;
        // A line needs an `=`.
        if (st.eqs == 0 and self.rack[tiles.equals] == 0 and self.rack[tiles.blank_kind] == 0 and !self.eq_ahead[pos]) return;
        const c = &self.cross[@backingInt(self.dir)][idx];
        if (c.allowed == 0) return;
        const prem = self.lay[idx];
        const pm: i32 = prem.pieceMultiplier();
        const em: i32 = prem.equationMultiplier();
        // The kinds on the rack.
        var kinds: u32 = 0;
        for (self.rack, 0..) |n, k| kinds |= @as(u32, @intFromBool(n != 0)) << @intCast(k);
        while (kinds != 0) : (kinds &= kinds - 1) {
            const k: usize = @ctz(kinds);
            const kind: tiles.Kind = @intCast(k);
            self.rack[k] -= 1;
            defer self.rack[k] += 1;
            const v: i32 = tiles.values[kind];
            var p = path;
            p.holes += 1;
            p.connected = path.connected or self.anchor(idx);
            p.sum += v * pm;
            p.mult *= em;
            if (c.crossed) p.cross += (c.sum + v * pm) * em;
            // A blank as a number, where nothing crosses: left unknown,
            // unless there already is an unknown.
            const unknown = kind == tiles.blank_kind and !c.crossed and st.unk == .none;
            if (unknown) {
                if (st.pushUnknown()) |st2| {
                    self.b[idx] = tiles.from_blank;
                    var pu = p;
                    pu.unknown_at = @intCast(idx);
                    try self.after(pos, st2, pu);
                }
            }
            for (tiles.designations(kind)) |f| {
                if (c.allowed & bit(f) == 0) continue;
                if (unknown and tiles.isNumber(f)) continue;
                const st2 = st.push(f) orelse continue;
                self.b[idx] = tiles.square(kind, f);
                try self.after(pos, st2, p);
            }
            self.b[idx] = tiles.empty;
        }
    }

    /// After the square at `pos`: the move if it ends here, and longer ones.
    fn after(self: *Generator, pos: usize, st: parse.State, path: Path) Allocator.Error!void {
        if (st.unk == .solved) {
            // Go on with each value the unknown blank can have.
            const idx = path.unknown_at;
            var m = st.solved;
            while (m != 0) : (m &= m - 1) {
                self.b[idx] = tiles.number(@intCast(@ctz(m))) | tiles.from_blank;
                try self.after(pos, self.reread(pos), path);
            }
            self.b[idx] = tiles.from_blank;
            return;
        }
        const next = pos + 1;
        const ends = next == dim or self.board[at(self.dir, self.line, next)] == tiles.empty;
        if (ends and path.holes > 0 and path.connected) {
            if (st.unk == .none) {
                if (st.accepts()) try self.emit(pos, path);
            } else {
                const idx = path.unknown_at;
                var m = st.acceptsWith();
                if (self.recorder != null and m != 0) m &= ~(m - 1);
                while (m != 0) : (m &= m - 1) {
                    self.b[idx] = tiles.number(@intCast(@ctz(m))) | tiles.from_blank;
                    try self.emit(pos, path);
                }
                self.b[idx] = tiles.from_blank;
            }
        }
        if (next < dim) try self.extend(next, st, path);
    }

    /// The line from its start to `pos`, read again now that every tile
    /// on it is known.
    fn reread(self: *const Generator, pos: usize) parse.State {
        var st: parse.State = .{};
        for (self.start..pos + 1) |p| {
            st = st.push(tiles.face(self.b[at(self.dir, self.line, p)])) orelse unreachable;
        }
        return st;
    }

    fn emit(self: *Generator, end: usize, path: Path) Allocator.Error!void {
        if (path.holes == 1 and self.dir == .down) {
            // A one-tile play with a line across is listed across.
            for (self.start..end + 1) |p| {
                const idx = at(self.dir, self.line, p);
                if (self.board[idx] == tiles.empty and self.cross[@backingInt(Dir.down)][idx].crossed) return;
            }
        }
        var m: Move = .{
            .dir = self.dir,
            .row = @intCast(if (self.dir == .across) self.line else self.start),
            .col = @intCast(if (self.dir == .across) self.start else self.line),
            .squares = @splat(tiles.empty),
            .len = @intCast(end - self.start + 1),
            .tiles_played = path.holes,
            .score = path.sum * path.mult + path.cross,
        };
        if (path.holes == tiles.rack_size) m.score += tiles.bingo_bonus;
        if (self.recorder) |r| return r.record(r.ctx, &self.rack, m.score);
        var equity: i32 = 0;
        if (self.best) |best| {
            // `rack` holds what the move leaves.
            equity = m.score * leave_mod.scale + best.leave.value(&self.rack);
            if (!best.wants(equity)) return;
        }
        for (self.start..end + 1) |p| {
            const idx = at(self.dir, self.line, p);
            if (self.board[idx] == tiles.empty) m.squares[p - self.start] = self.b[idx];
        }
        if (self.best) |best| return best.add(.{ .move = m, .equity = equity });
        try self.out.append(self.gpa, m);
    }

    /// Puts the best `best.k` tile plays by equity (score plus the leave)
    /// in `best`. Bounds first: for each square a main line can start on,
    /// at most what a play from there can score, by matching the rack's
    /// tile values to the squares' multipliers, highest to highest, and
    /// ignoring whether the line is an equation, plus the bingo, plus the
    /// best leave of that many tiles. The search takes the start squares
    /// from the highest bound down, and stops when the next can't beat the
    /// worst of the best so far.
    pub fn bestMoves(self: *Generator, rack: tiles.Rack, best: *Best) Allocator.Error!void {
        self.rack = rack;
        self.in_rack = 0;
        for (rack) |c| self.in_rack += c;
        self.b = self.board.*;
        self.best = best;
        defer self.best = null;
        const best_leave = bestLeaves(rack, &best.leave);
        var values: [tiles.rack_size]i32 = undefined;
        var nv: usize = 0;
        for (rack, 0..) |c, k| for (0..c) |_| {
            values[nv] = tiles.values[k];
            nv += 1;
        };
        std.mem.sort(i32, values[0..nv], {}, std.sort.desc(i32));

        const Start = struct { dir: Dir, line: u8, start: u8, bound: i32 };
        var starts: [2 * dim * dim]Start = undefined;
        var n: usize = 0;
        for ([_]Dir{ .across, .down }) |d| {
            self.dir = d;
            for (0..dim) |ln| {
                self.line = ln;
                self.computeNeed();
                for (0..dim) |s| {
                    if (s > 0 and self.board[at(d, ln, s - 1)] != tiles.empty) continue;
                    if (self.need[s] > self.in_rack) continue;
                    const bound = self.startBound(s, values[0..nv], &best_leave) orelse continue;
                    starts[n] = .{ .dir = d, .line = @intCast(ln), .start = @intCast(s), .bound = bound };
                    n += 1;
                }
            }
        }
        std.mem.sort(Start, starts[0..n], {}, struct {
            fn gt(_: void, a: Start, b: Start) bool {
                return a.bound > b.bound;
            }
        }.gt);
        for (starts[0..n]) |st| {
            if (!best.wants(st.bound)) break;
            self.dir = st.dir;
            self.line = st.line;
            self.start = st.start;
            self.computeNeed();
            try self.extend(st.start, .{}, .{});
        }
    }

    /// The most equity a play whose main line starts at `s` can have, or
    /// null if none can be made there.
    fn startBound(self: *const Generator, s: usize, values: []const i32, best_leave: *const [tiles.rack_size + 1]i32) ?i32 {
        var weights: [tiles.rack_size]i32 = undefined;
        var pms: [tiles.rack_size]i32 = undefined;
        var crossed: [tiles.rack_size]bool = undefined;
        var ems: [tiles.rack_size]i32 = undefined;
        var h: usize = 0;
        var board_sum: i32 = 0;
        var cross_sums: i32 = 0;
        var mult: i32 = 1;
        var connected = false;
        var bound: ?i32 = null;
        // The tiles of a bingo: the rack's and the board's on its line.
        var all: Tally = .ofRack(&self.rack);
        for (s..dim) |e| {
            const idx = at(self.dir, self.line, e);
            if (self.board[idx] != tiles.empty) {
                board_sum += tiles.squareValue(self.board[idx]);
                connected = true;
                all.addFace(tiles.face(self.board[idx]));
            } else {
                const c = &self.cross[@backingInt(self.dir)][idx];
                if (c.allowed == 0 or h == self.in_rack) break;
                const prem = self.lay[idx];
                pms[h] = prem.pieceMultiplier();
                ems[h] = prem.equationMultiplier();
                crossed[h] = c.crossed;
                if (c.crossed) cross_sums += c.sum * ems[h];
                mult *= ems[h];
                h += 1;
                connected = connected or self.anchor(idx);
            }
            const ends = e + 1 == dim or self.board[at(self.dir, self.line, e + 1)] == tiles.empty;
            if (!ends or !connected or h == 0 or e == s) continue;
            // Each new tile counts in the main line (times its
            // multiplier) and in its cross line.
            for (0..h) |i| weights[i] = pms[i] * mult + (if (crossed[i]) pms[i] * ems[i] else 0);
            std.mem.sort(i32, weights[0..h], {}, std.sort.desc(i32));
            var points = board_sum * mult + cross_sums;
            for (weights[0..h], values[0..h]) |w, v| points += w * v;
            if (h == tiles.rack_size) {
                // No equation, whatever the order, can use them all.
                if (!all.canBalance()) continue;
                points += tiles.bingo_bonus;
            }
            const b = points * leave_mod.scale + best_leave[self.in_rack - h];
            if (bound == null or b > bound.?) bound = b;
        }
        return bound;
    }
};

/// Tiles by what they can be in an equation: a digit, a number of two
/// digits (a 10–20 tile), an operator, which a minus can be, or `=`.
const Tally = struct {
    digits: u8 = 0,
    bigs: u8 = 0,
    ops: u8 = 0,
    /// Of `ops`, those that can be `-`.
    minuses: u8 = 0,
    eqs: u8 = 0,
    blanks: u8 = 0,

    fn ofRack(r: *const tiles.Rack) Tally {
        var t: Tally = .{ .blanks = r[tiles.blank_kind] };
        for (1..tiles.num_faces + 1) |f| for (0..r[f]) |_| t.addFace(@intCast(f));
        t.ops += r[tiles.plus_minus] + r[tiles.times_divide];
        t.minuses += r[tiles.plus_minus];
        return t;
    }

    fn addFace(t: *Tally, f: Face) void {
        if (tiles.isDigit(f)) {
            t.digits += 1;
        } else if (tiles.isNumber(f)) {
            t.bigs += 1;
        } else if (f == tiles.equals) {
            t.eqs += 1;
        } else {
            t.ops += 1;
            if (f == tiles.minus) t.minuses += 1;
        }
    }

    /// Whether some equation could be made of exactly these tiles, by
    /// counting: an equation of `T` numbers and `E` `=`s has `E + 1`
    /// sides, `T - E - 1` operators between numbers, and `M` more, the
    /// minus signs that start sides; a number is a 10–20 tile or one to
    /// three digits. A blank can be any of them.
    fn canBalance(t: Tally) bool {
        var bd: u8 = 0;
        while (bd <= t.blanks) : (bd += 1) {
            var bb: u8 = 0;
            while (bd + bb <= t.blanks) : (bb += 1) {
                var be: u8 = 0;
                while (bd + bb + be <= t.blanks) : (be += 1) {
                    const bo = t.blanks - bd - bb - be;
                    const d: i32 = t.digits + bd;
                    const g: i32 = t.bigs + bb;
                    const e: i32 = t.eqs + be;
                    const o: i32 = t.ops + bo;
                    if (e == 0) continue;
                    const max_m = @min(e + 1, t.minuses + bo);
                    var m: i32 = 0;
                    while (m <= max_m) : (m += 1) {
                        const n = o + e + 1 - m;
                        if (n >= @max(g + @divFloor(d + 2, 3), e + 1) and n <= g + d) return true;
                    }
                }
            }
        }
        return false;
    }
};

/// A move and its equity, in thousandths of a point.
pub const Scored = struct { move: Move, equity: i32 };

/// Where `generatePool` sends each play: what it leaves of the pool, and
/// its score.
pub const Recorder = struct {
    ctx: *anyopaque,
    record: *const fn (ctx: *anyopaque, left: *const tiles.Rack, score: i32) void,
};

/// The best `k` moves found so far, best first.
pub const Best = struct {
    k: usize,
    leave: Leave,
    items: [max_k]Scored = undefined,
    n: usize = 0,

    pub const max_k = 32;

    pub fn init(k: usize, leave: Leave) Best {
        std.debug.assert(k >= 1 and k <= max_k);
        return .{ .k = k, .leave = leave };
    }

    pub fn moves(self: *const Best) []const Scored {
        return self.items[0..self.n];
    }

    /// Whether a move of this equity would be kept.
    pub fn wants(self: *const Best, equity: i32) bool {
        return self.n < self.k or equity > self.items[self.n - 1].equity;
    }

    fn add(self: *Best, m: Scored) void {
        var i = if (self.n < self.k) self.n else self.n - 1;
        if (self.n < self.k) self.n += 1;
        while (i > 0 and self.items[i - 1].equity < m.equity) : (i -= 1) self.items[i] = self.items[i - 1];
        self.items[i] = m;
    }
};

/// The best leave of each size from `rack`.
fn bestLeaves(rack: tiles.Rack, leave: *const Leave) [tiles.rack_size + 1]i32 {
    var best: [tiles.rack_size + 1]i32 = @splat(std.math.minInt(i32));
    var keep: tiles.Rack = @splat(0);
    subLeaves(&rack, &keep, 0, 0, leave, &best);
    return best;
}

fn subLeaves(rack: *const tiles.Rack, keep: *tiles.Rack, k: usize, size: usize, leave: *const Leave, best: *[tiles.rack_size + 1]i32) void {
    if (k == tiles.num_kinds) {
        best[size] = @max(best[size], leave.value(keep));
        return;
    }
    for (0..rack[k] + 1) |c| {
        keep[k] = @intCast(c);
        subLeaves(rack, keep, k + 1, size + c, leave, best);
    }
    keep[k] = 0;
}

/// The best `best.k` tile plays for `rack` on `board`.
pub fn bestMoves(gpa: Allocator, lay: *const layout.Layout, board: *const Board, rack: tiles.Rack, best: *Best) Allocator.Error!void {
    var out: std.ArrayList(Move) = .empty;
    var g: Generator = .init(gpa, lay, board, &out);
    try g.bestMoves(rack, best);
}

/// The cross-set of `idx` for a main line in direction `d`.
pub fn crossAt(board: *const Board, d: Dir, idx: usize) Cross {
    if (board[idx] != tiles.empty) return .{ .allowed = 0 };
    const cd = mv.other(d);
    const ln, const pos = switch (cd) {
        .across => .{ idx / dim, idx % dim },
        .down => .{ idx % dim, idx / dim },
    };
    var s = pos;
    while (s > 0 and board[at(cd, ln, s - 1)] != tiles.empty) s -= 1;
    var e = pos;
    while (e + 1 < dim and board[at(cd, ln, e + 1)] != tiles.empty) e += 1;
    if (s == e) return .{};
    var c: Cross = .{ .allowed = 0, .crossed = true };
    for (s..e + 1) |p| {
        if (p != pos) c.sum += tiles.squareValue(board[at(cd, ln, p)]);
    }
    // A 2-tile line is never an equation.
    if (e - s + 1 < 3) return c;
    var f: Face = 1;
    while (f <= tiles.num_faces) : (f += 1) {
        var st: parse.State = .{};
        const ok = for (s..e + 1) |p| {
            const q = if (p == pos) f else tiles.face(board[at(cd, ln, p)]);
            st = st.push(q) orelse break false;
        } else st.accepts();
        if (ok) c.allowed |= bit(f);
    }
    return c;
}

/// Appends every legal tile play for `rack` on `board` to `out`.
pub fn generate(gpa: Allocator, lay: *const layout.Layout, board: *const Board, rack: tiles.Rack, out: *std.ArrayList(Move)) Allocator.Error!void {
    var g: Generator = .init(gpa, lay, board, out);
    try g.generate(rack);
}

// Tests.

const testing = std.testing;
const refgen = @import("refgen.zig");

/// The comparisons with the reference take minutes in a debug build;
/// there only the quick ones run. `zig test -O ReleaseSafe
/// src/omgnums/omgnums.zig` runs them all (about 2.5 minutes).
const thorough = @import("builtin").mode != .debug;

/// The moves as sorted `text score` lines.
fn texts(gpa: Allocator, moves: []const Move) ![][]u8 {
    const out = try gpa.alloc([]u8, moves.len);
    for (moves, out) |*m, *o| {
        var w: std.Io.Writer.Allocating = .init(gpa);
        errdefer w.deinit();
        try m.write(&w.writer);
        try w.writer.print(" {d}", .{m.score});
        o.* = try w.toOwnedSlice();
    }
    std.mem.sort([]u8, out, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    return out;
}

fn freeTexts(gpa: Allocator, t: [][]u8) void {
    for (t) |s| gpa.free(s);
    gpa.free(t);
}

/// The two generators list the same moves, with the same scores.
fn expectSame(board: *const Board, rack: tiles.Rack) !void {
    const gpa = testing.allocator;
    var fast: std.ArrayList(Move) = .empty;
    defer fast.deinit(gpa);
    var slow: std.ArrayList(Move) = .empty;
    defer slow.deinit(gpa);
    try generate(gpa, &layout.standard, board, rack, &fast);
    try refgen.generate(gpa, &layout.standard, board, rack, &slow);
    const a = try texts(gpa, fast.items);
    defer freeTexts(gpa, a);
    const b = try texts(gpa, slow.items);
    defer freeTexts(gpa, b);
    var i: usize = 0;
    var j: usize = 0;
    var bad = false;
    while (i < a.len or j < b.len) {
        const c: std.math.Order = if (i == a.len) .gt else if (j == b.len) .lt else std.mem.order(u8, a[i], b[j]);
        switch (c) {
            .eq => {
                i += 1;
                j += 1;
            },
            .lt => {
                std.debug.print("only the fast generator: {s}\n", .{a[i]});
                i += 1;
                bad = true;
            },
            .gt => {
                std.debug.print("only the reference: {s}\n", .{b[j]});
                j += 1;
                bad = true;
            },
        }
    }
    if (bad) {
        printPosition(board, rack);
        return error.TestUnexpectedResult;
    }
}

fn printPosition(board: *const Board, rack: tiles.Rack) void {
    var buf: [64]u8 = undefined;
    for (0..dim) |r| {
        var w: std.Io.Writer = .fixed(&buf);
        for (0..dim) |c| {
            const q = board[r * dim + c];
            if (q == tiles.empty) w.writeAll(" .") catch {} else {
                w.writeByte(' ') catch {};
                tiles.writeSquare(&w, q) catch {};
            }
        }
        std.debug.print("{s}\n", .{w.buffered()});
    }
    std.debug.print("rack:", .{});
    for (rack, 0..) |n, k| for (0..n) |_| std.debug.print(" {d}", .{k});
    std.debug.print("\n", .{});
}

const Game = struct {
    board: Board = mv.empty_board,
    bag: std.ArrayList(tiles.Kind) = .empty,
    racks: [2]tiles.Rack = .{ @splat(0), @splat(0) },

    fn init(r: std.Random) !Game {
        var g: Game = .{};
        for (tiles.distribution, 0..) |n, k| for (0..n) |_| try g.bag.append(testing.allocator, @intCast(k));
        r.shuffle(tiles.Kind, g.bag.items);
        for (&g.racks) |*rk| g.draw(rk);
        return g;
    }

    fn deinit(g: *Game) void {
        g.bag.deinit(testing.allocator);
    }

    fn count(rk: tiles.Rack) usize {
        var n: usize = 0;
        for (rk) |c| n += c;
        return n;
    }

    fn draw(g: *Game, rk: *tiles.Rack) void {
        while (count(rk.*) < tiles.rack_size) rk[g.bag.pop() orelse return] += 1;
    }
};

/// Plays a game, picking among each turn's best few, and calls `check`
/// on each position before its move. Returns the turns played.
fn playGame(r: std.Random, max_turns: usize, ctx: anytype, comptime check: fn (@TypeOf(ctx), *const Board, tiles.Rack) anyerror!void) !usize {
    var g: Game = try .init(r);
    defer g.deinit();
    var moves: std.ArrayList(Move) = .empty;
    defer moves.deinit(testing.allocator);
    var scoreless: usize = 0;
    var turn: usize = 0;
    while (turn < max_turns and scoreless < 6) : (turn += 1) {
        const rk = &g.racks[turn % 2];
        if (Game.count(rk.*) == 0) break;
        try check(ctx, &g.board, rk.*);
        moves.clearRetainingCapacity();
        try generate(testing.allocator, &layout.standard, &g.board, rk.*, &moves);
        if (moves.items.len == 0) {
            scoreless += 1;
            if (g.bag.items.len >= 5) {
                // Exchange the lot.
                for (rk, 0..) |n, k| for (0..n) |_| try g.bag.append(testing.allocator, @intCast(k));
                rk.* = @splat(0);
                r.shuffle(tiles.Kind, g.bag.items);
                g.draw(rk);
            }
            continue;
        }
        scoreless = 0;
        std.mem.sort(Move, moves.items, {}, struct {
            fn gt(_: void, a: Move, b: Move) bool {
                return a.score > b.score;
            }
        }.gt);
        const m = moves.items[r.uintLessThan(usize, @min(5, moves.items.len))];
        mv.apply(&m, &g.board, rk);
        g.draw(rk);
    }
    return turn;
}

fn checkSame(_: void, board: *const Board, rack: tiles.Rack) anyerror!void {
    // The reference takes seconds a blank; leave them out.
    var rk = rack;
    rk[tiles.blank_kind] = 0;
    try expectSame(board, rk);
}

test "lists what the reference lists, through random games" {
    var prng: std.Random.DefaultPrng = .init(7);
    if (thorough) {
        for (0..2) |_| _ = try playGame(prng.random(), 40, {}, checkSame);
    } else _ = try playGame(prng.random(), 8, {}, checkSame);
}

fn checkSameBlank(n: *usize, board: *const Board, rack: tiles.Rack) anyerror!void {
    // One blank at most (the reference takes seconds for one), and only
    // so many positions.
    if (rack[tiles.blank_kind] == 0 or n.* == 0) return;
    n.* -= 1;
    var rk = rack;
    rk[tiles.blank_kind] = 1;
    try expectSame(board, rk);
}

test "lists what the reference lists, through random games, with a blank" {
    var prng: std.Random.DefaultPrng = .init(11);
    if (!thorough) return;
    var left: usize = 6;
    while (left > 0) _ = try playGame(prng.random(), 40, &left, checkSameBlank);
}

test "lists what the reference lists: blanks" {
    var b = mv.empty_board;
    if (thorough) try expectSame(&b, try tiles.parseRack("?1+3=5*7"));
    try expectSame(&b, try tiles.parseRack("??1+=6"));
    try mv.place(&b, .across, 7, 5, "3+4=7");
    try mv.place(&b, .down, 3, 9, "12/3=");
    try expectSame(&b, try tiles.parseRack("?2~+5=6"));
    try expectSame(&b, try tiles.parseRack("??/2="));
}

test "lists what the reference lists: four blanks" {
    // The most a rack can have. The reference takes about a second for
    // four blanks alone, so the racks are short.
    try expectSame(&mv.empty_board, try tiles.parseRack("????"));
    if (!thorough) return;
    var b = mv.empty_board;
    try mv.place(&b, .across, 7, 5, "3+4=7");
    try mv.place(&b, .down, 3, 9, "12/3=");
    try mv.place(&b, .across, 10, 2, "[10]-2=8");
    try expectSame(&b, try tiles.parseRack("????"));
    try expectSame(&mv.empty_board, try tiles.parseRack("????="));
    try expectSame(&b, try tiles.parseRack("????1"));
}

const leave_mod = @import("leave.zig");

fn checkBest(_: void, board: *const Board, rack: tiles.Rack) anyerror!void {
    const gpa = testing.allocator;
    var all: std.ArrayList(Move) = .empty;
    defer all.deinit(gpa);
    try generate(gpa, &layout.standard, board, rack, &all);
    var eq = try gpa.alloc(i32, all.items.len);
    defer gpa.free(eq);
    for (all.items, eq) |*m, *e| {
        var left = rack;
        for (m.line()) |q| if (q != tiles.empty) {
            left[tiles.kindOf(q)] -= 1;
        };
        e.* = m.score * leave_mod.scale + leave_mod.heuristic(&left);
    }
    std.mem.sort(i32, eq, {}, std.sort.desc(i32));
    for ([_]usize{ 1, 5 }) |k| {
        var best: Best = .init(k, .{ .heuristic = .{} });
        try bestMoves(gpa, &layout.standard, board, rack, &best);
        const want = eq[0..@min(k, eq.len)];
        try testing.expectEqual(want.len, best.n);
        for (want, best.moves()) |w, got| try testing.expectEqual(w, got.equity);
    }
}

test "the best moves are the best of all the moves" {
    var prng: std.Random.DefaultPrng = .init(5);
    const games: usize = if (thorough) 10 else 2;
    for (0..games) |_| _ = try playGame(prng.random(), 40, {}, checkBest);
}

test "tiles that can and can't balance" {
    const ok = [_][]const u8{ "1+2=3", "12=12", "-1=-1", "1=1=1", "123=123", "??=", "5*[13]=65" };
    const bad = [_][]const u8{ "1+2+3", "12", "[10][11][12]=", "1++=2", "++==" };
    for (ok) |r| try testing.expect(Tally.ofRack(&try tiles.parseRack(r)).canBalance());
    for (bad) |r| try testing.expect(!Tally.ofRack(&try tiles.parseRack(r)).canBalance());
}
