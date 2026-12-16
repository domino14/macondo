//! Toward leaves by census (omgnums/HANDOFF.md): a board's play scores,
//! the best score of a play using exactly each set of tiles, for every
//! set a rack could play. The census values each rack from these, as the
//! best over its splits of a play's score plus the kept tiles' leave.
//!
//! The pool is the bag's tiles, each kind capped at a rack's worth, so
//! only tile sets the bag can deal are reached; a play's unknown blank is
//! recorded once whatever number it could be (`Generator.generatePool`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const tiles = @import("tiles.zig");
const layout = @import("layout.zig");
const mv = @import("move.zig");
const movegen = @import("movegen.zig");
const autoplay = @import("autoplay.zig");
const Rack = tiles.Rack;

/// A set of at most a rack's tiles as a key: its kinds in order, 5 bits
/// each (the kind plus one, so no tile is 0).
pub fn key(set: *const Rack) u64 {
    var k: u64 = 0;
    for (set.*, 0..) |c, kind| for (0..c) |_| {
        k = (k << 5) | (kind + 1);
    };
    return k;
}

/// The bag's tiles, each kind capped at a rack's worth, with at most
/// `blanks` blanks.
pub fn pool(blanks: u8) Rack {
    var p: Rack = undefined;
    for (&p, tiles.distribution) |*c, n| c.* = @min(n, tiles.rack_size);
    p[tiles.blank_kind] = @min(p[tiles.blank_kind], blanks);
    return p;
}

pub const PlayScores = struct {
    gpa: Allocator,
    pool: Rack,
    /// The best score of each set of tiles played, by `key`.
    best: std.AutoHashMapUnmanaged(u64, i32) = .empty,
    /// Plays recorded, a set's repeats included.
    plays: u64 = 0,
    failed: bool = false,
    /// The most tiles a play places: a rack's worth, or fewer to measure.
    max_placed: u8 = tiles.rack_size,

    pub fn deinit(s: *PlayScores) void {
        s.best.deinit(s.gpa);
    }

    /// Every play on `board` from `pool`.
    pub fn of(gpa: Allocator, board: *const mv.Board, from: Rack) Allocator.Error!PlayScores {
        var s: PlayScores = .{ .gpa = gpa, .pool = from };
        errdefer s.deinit();
        for ([_]mv.Dir{ .across, .down }) |d| {
            for (0..layout.dim) |ln| try s.addLine(board, d, ln);
        }
        return s;
    }

    /// The plays whose main line is line `ln` in direction `d`.
    pub fn addLine(s: *PlayScores, board: *const mv.Board, d: mv.Dir, ln: usize) Allocator.Error!void {
        var out: std.ArrayList(mv.Move) = .empty;
        defer out.deinit(s.gpa);
        var g: movegen.Generator = .init(s.gpa, &layout.standard, board, &out);
        g.max_placed = s.max_placed;
        try g.generatePoolLine(s.pool, .{ .ctx = s, .record = record }, d, ln);
        if (s.failed) return error.OutOfMemory;
    }

    fn record(ctx: *anyopaque, left: *const Rack, score: i32) void {
        const s: *PlayScores = @ptrCast(@alignCast(ctx));
        s.plays += 1;
        var played: Rack = undefined;
        for (&played, s.pool, left.*) |*c, p, l| c.* = p - l;
        const e = s.best.getOrPut(s.gpa, key(&played)) catch {
            s.failed = true;
            return;
        };
        if (!e.found_existing or score > e.value_ptr.*) e.value_ptr.* = score;
    }

    /// The best score a play from `rack` can make: the best of the sets
    /// it holds. Slow (every subset); for tests.
    pub fn bestFor(s: *const PlayScores, rack: *const Rack) ?i32 {
        var sub: Rack = @splat(0);
        var best: ?i32 = null;
        subsets(s, rack, &sub, 0, &best);
        return best;
    }

    fn subsets(s: *const PlayScores, rack: *const Rack, sub: *Rack, k: usize, best: *?i32) void {
        if (k == tiles.num_kinds) {
            if (s.best.get(key(sub))) |v| {
                if (best.* == null or v > best.*.?) best.* = v;
            }
            return;
        }
        for (0..rack[k] + 1) |c| {
            sub[k] = @intCast(c);
            subsets(s, rack, sub, k + 1, best);
        }
        sub[k] = 0;
    }
};

/// The board of a self-play game once it holds at least `fill` tiles (or
/// its last board).
pub fn boardAt(g: *const autoplay.Game, fill: usize) mv.Board {
    var b = mv.empty_board;
    var spare: Rack = @splat(tiles.rack_size);
    var n: usize = 0;
    for (g.turns.items) |*t| {
        if (n >= fill) break;
        if (t.action != .play) continue;
        mv.apply(&t.move, &b, &spare);
        spare = @splat(tiles.rack_size);
        n += t.move.tiles_played;
    }
    return b;
}

pub fn tilesOn(b: *const mv.Board) usize {
    var n: usize = 0;
    for (b) |q| n += @intFromBool(q != tiles.empty);
    return n;
}

const testing = std.testing;

test "a key is a set's kinds in order" {
    const a = try tiles.parseRack("12=");
    const b = try tiles.parseRack("=21");
    try testing.expectEqual(key(&a), key(&b));
    try testing.expect(key(&a) != key(&(try tiles.parseRack("12+"))));
    try testing.expectEqual(0, key(&(try tiles.parseRack(""))));
}

test "the play scores give each rack its best play" {
    // A self-play board and a pool with a blank, plays of up to 4 tiles
    // (a full rack's take hours), against the generator on random racks
    // dealt from that pool.
    var g: autoplay.Game = try .play(testing.allocator, 5);
    defer g.deinit();
    const board = boardAt(&g, 12);
    var s: PlayScores = .{ .gpa = testing.allocator, .pool = pool(1), .max_placed = 4 };
    defer s.deinit();
    for ([_]mv.Dir{ .across, .down }) |d| {
        for (0..layout.dim) |ln| try s.addLine(&board, d, ln);
    }
    try testing.expect(s.best.count() > 0);
    var prng: std.Random.DefaultPrng = .init(11);
    const r = prng.random();
    var bag: std.ArrayList(tiles.Kind) = .empty;
    defer bag.deinit(testing.allocator);
    for (s.pool, 0..) |n, k| for (0..n) |_| try bag.append(testing.allocator, @intCast(k));
    var out: std.ArrayList(mv.Move) = .empty;
    defer out.deinit(testing.allocator);
    for (0..40) |_| {
        r.shuffle(tiles.Kind, bag.items);
        var rack: Rack = @splat(0);
        for (bag.items[0..tiles.rack_size]) |k| rack[k] += 1;
        out.clearRetainingCapacity();
        var gen: movegen.Generator = .init(testing.allocator, &layout.standard, &board, &out);
        gen.max_placed = 4;
        try gen.generate(rack);
        var want: ?i32 = null;
        for (out.items) |m| {
            if (want == null or m.score > want.?) want = m.score;
        }
        try testing.expectEqual(want, s.bestFor(&rack));
    }
}
