//! Self-play: two copies of a bot that makes the best play by equity
//! (score plus the heuristic leave), or exchanges when keeping some tiles
//! is worth more, under the rules of omgnums/RULES.md.

const std = @import("std");
const Allocator = std.mem.Allocator;
const tiles = @import("tiles.zig");
const layout = @import("layout.zig");
const mv = @import("move.zig");
const movegen = @import("movegen.zig");
const leave = @import("leave.zig");
const Rack = tiles.Rack;
const Move = mv.Move;

pub const Turn = struct {
    player: u1,
    rack: Rack,
    action: enum { play, exchange, pass },
    move: Move = undefined,
    thrown: Rack = @splat(0),
    score: i32 = 0,
    total: i32,
};

pub const Game = struct {
    gpa: Allocator,
    board: mv.Board = mv.empty_board,
    bag: std.ArrayList(tiles.Kind) = .empty,
    racks: [2]Rack = .{ @splat(0), @splat(0) },
    scores: [2]i32 = .{ 0, 0 },
    turns: std.ArrayList(Turn) = .empty,
    /// How it ended, and what the rack values changed.
    ended: enum { going_out, scoreless } = .scoreless,
    end_points: [2]i32 = .{ 0, 0 },

    pub fn deinit(g: *Game) void {
        g.bag.deinit(g.gpa);
        g.turns.deinit(g.gpa);
    }

    fn draw(g: *Game, r: *Rack) void {
        while (count(r) < tiles.rack_size) r[g.bag.pop() orelse return] += 1;
    }

    /// Plays a game from a shuffle of the bag by `seed`.
    pub fn play(gpa: Allocator, seed: u64) Allocator.Error!Game {
        var g: Game = .{ .gpa = gpa };
        errdefer g.deinit();
        var prng: std.Random.DefaultPrng = .init(seed);
        const r = prng.random();
        for (tiles.distribution, 0..) |n, k| for (0..n) |_| try g.bag.append(gpa, @intCast(k));
        r.shuffle(tiles.Kind, g.bag.items);
        for (&g.racks) |*rk| g.draw(rk);
        var scoreless: usize = 0;
        var p: u1 = 0;
        while (true) : (p +%= 1) {
            const rk = &g.racks[p];
            var turn: Turn = .{ .player = p, .rack = rk.*, .action = .pass, .total = 0 };
            const in_bag = g.bag.items.len;
            var best: movegen.Best = .init(1, if (in_bag == 0) leave.endgame else leave.heuristic);
            try movegen.bestMoves(gpa, &layout.standard, &g.board, rk.*, &best);
            const exch = if (in_bag >= 5) bestKeep(rk, @min(in_bag, tiles.rack_size)) else null;
            // A sixth scoreless turn ends the game: with a play, play.
            const last_chance = scoreless == 5;
            if (best.n > 0 and (exch == null or last_chance or best.items[0].equity >= exch.?.equity)) {
                const m = best.items[0].move;
                turn.action = .play;
                turn.move = m;
                turn.score = m.score;
                mv.apply(&m, &g.board, rk);
                g.draw(rk);
                scoreless = 0;
            } else if (exch) |x| {
                turn.action = .exchange;
                for (rk, x.keep, 0..) |have, kept, k| turn.thrown[k] = have - kept;
                rk.* = x.keep;
                g.draw(rk);
                for (turn.thrown, 0..) |n, k| for (0..n) |_| try g.bag.append(gpa, @intCast(k));
                r.shuffle(tiles.Kind, g.bag.items);
                scoreless += 1;
            } else scoreless += 1;
            g.scores[p] += turn.score;
            turn.total = g.scores[p];
            try g.turns.append(gpa, turn);
            if (count(rk) == 0) {
                // Out: the opponent's tiles, twice.
                g.ended = .going_out;
                g.end_points[p] = 2 * rackValue(&g.racks[1 - @as(usize, p)]);
                break;
            }
            if (scoreless == 6) {
                g.ended = .scoreless;
                for (0..2) |i| g.end_points[i] = -rackValue(&g.racks[i]);
                break;
            }
        }
        for (0..2) |i| g.scores[i] += g.end_points[i];
        return g;
    }

    /// The game: each turn, then the board.
    pub fn write(g: *const Game, w: *std.Io.Writer) std.Io.Writer.Error!void {
        for (g.turns.items, 1..) |t, i| {
            try w.print("{d:>2}. P{d} ", .{ i, @as(u8, t.player) + 1 });
            try writeRack(w, &t.rack, 24);
            switch (t.action) {
                .play => {
                    var buf: [64]u8 = undefined;
                    var mw: std.Io.Writer = .fixed(&buf);
                    try t.move.write(&mw);
                    try w.print("{s:<22} {d:>4}", .{ mw.buffered(), t.score });
                },
                .exchange => {
                    try w.writeAll("exchange ");
                    try writeRack(w, &t.thrown, 13);
                    try w.print(" {d:>4}", .{0});
                },
                .pass => try w.print("{s:<22} {d:>4}", .{ "pass", 0 }),
            }
            try w.print("  {d:>4}\n", .{t.total});
        }
        try w.writeAll("\n");
        switch (g.ended) {
            .going_out => {
                const p: usize = if (g.end_points[0] != 0) 0 else 1;
                try w.print("P{d} went out: +{d} (twice P{d}'s ", .{ p + 1, g.end_points[p], 2 - p });
                try writeRack(w, &g.racks[1 - p], 0);
                try w.writeAll(")\n");
            },
            .scoreless => try w.print("Six scoreless turns: P1 {d}, P2 {d}\n", .{ g.end_points[0], g.end_points[1] }),
        }
        try w.print("Final: P1 {d}, P2 {d}\n\n", .{ g.scores[0], g.scores[1] });
        try writeBoard(w, &g.board);
    }
};

fn count(r: *const Rack) usize {
    var n: usize = 0;
    for (r.*) |c| n += c;
    return n;
}

fn rackValue(r: *const Rack) i32 {
    var v: i32 = 0;
    for (r.*, 0..) |c, k| v += @as(i32, c) * tiles.values[k];
    return v;
}

const Keep = struct { keep: Rack, equity: i32 };

/// The best tiles to keep in an exchange of 1 to `max_thrown` tiles: no
/// more than the bag holds, since the new tiles are drawn first.
fn bestKeep(rack: *const Rack, max_thrown: usize) Keep {
    std.debug.assert(max_thrown >= 1);
    const n = count(rack);
    var best: Keep = .{ .keep = @splat(0), .equity = std.math.minInt(i32) };
    var keep: Rack = @splat(0);
    keepFrom(rack, &keep, 0, 0, n -| max_thrown, n - 1, &best);
    return best;
}

fn keepFrom(rack: *const Rack, keep: *Rack, k: usize, size: usize, min_kept: usize, max_kept: usize, best: *Keep) void {
    if (size > max_kept) return;
    if (k == tiles.num_kinds) {
        if (size < min_kept) return;
        const v = leave.heuristic(keep);
        if (v > best.equity) best.* = .{ .keep = keep.*, .equity = v };
        return;
    }
    for (0..rack[k] + 1) |c| {
        keep[k] = @intCast(c);
        keepFrom(rack, keep, k + 1, size + c, min_kept, max_kept, best);
    }
    keep[k] = 0;
}

pub fn writeRack(w: *std.Io.Writer, r: *const Rack, width: usize) std.Io.Writer.Error!void {
    var buf: [64]u8 = undefined;
    var rw: std.Io.Writer = .fixed(&buf);
    for (r.*, 0..) |c, k| for (0..c) |_| switch (k) {
        tiles.blank_kind => try rw.writeByte('?'),
        tiles.plus_minus => try rw.writeAll("~+"),
        tiles.times_divide => try rw.writeAll("~*"),
        else => try tiles.writeFace(&rw, @intCast(k)),
    };
    try w.print("{s}", .{rw.buffered()});
    if (rw.buffered().len < width) try w.splatByteAll(' ', width - rw.buffered().len);
}

/// The board, a tile a cell; empty premium squares as R Y B O *.
pub fn writeBoard(w: *std.Io.Writer, b: *const mv.Board) std.Io.Writer.Error!void {
    try w.writeAll("    ");
    for (0..layout.dim) |c| try w.print("{c:>4}", .{@as(u8, @intCast('A' + c))});
    try w.writeAll("\n");
    for (0..layout.dim) |r| {
        try w.print("{d:>4}", .{r + 1});
        for (0..layout.dim) |c| {
            const idx = r * layout.dim + c;
            var buf: [8]u8 = undefined;
            var cw: std.Io.Writer = .fixed(&buf);
            if (b[idx] == tiles.empty) {
                try cw.writeAll(if (idx == layout.center) "*" else switch (layout.standard[idx]) {
                    .none => ".",
                    .double_piece => "o",
                    .triple_piece => "b",
                    .double_equation => "y",
                    .triple_equation => "r",
                });
            } else try tiles.writeSquare(&cw, b[idx]);
            try w.print("{s:>4}", .{cw.buffered()});
        }
        try w.writeAll("\n");
    }
}

const testing = std.testing;

test "a game keeps its tiles and adds up" {
    var g: Game = try .play(testing.allocator, 1);
    defer g.deinit();
    // Every tile is on the board, in a rack or in the bag.
    var n: usize = g.bag.items.len + count(&g.racks[0]) + count(&g.racks[1]);
    for (g.board) |q| n += @intFromBool(q != tiles.empty);
    try testing.expectEqual(100, n);
    var sums: [2]i32 = .{ g.end_points[0], g.end_points[1] };
    for (g.turns.items) |t| sums[t.player] += t.score;
    try testing.expectEqual(g.scores, sums);
    try testing.expect(g.turns.items.len > 5);
}

test "an exchange throws back no more than the bag holds" {
    // A rack whose best keep is nothing at all.
    const rack = try tiles.parseRack("[13][17][19][11][14][15][16][18]");
    for (1..tiles.rack_size + 1) |max| {
        const x = bestKeep(&rack, max);
        const kept = count(&x.keep);
        try testing.expect(kept >= tiles.rack_size - max);
        try testing.expect(kept < tiles.rack_size);
    }
    try testing.expectEqual(0, count(&bestKeep(&rack, tiles.rack_size).keep));
}

test "an exchange leaves a full rack" {
    // Seeds 75 and 97 once threw back 8 tiles with fewer in the bag, and
    // drew too few.
    for ([_]u64{ 75, 97 }) |seed| {
        var g: Game = try .play(testing.allocator, seed);
        defer g.deinit();
        const ts = g.turns.items;
        for (ts, 0..) |t, i| {
            if (t.action != .exchange or i + 2 >= ts.len) continue;
            try testing.expectEqual(tiles.rack_size, count(&ts[i + 2].rack));
        }
    }
}

test "a bot that can play doesn't end the game by exchanging" {
    // Seed 8 once ended after six exchanges, nothing played.
    var g: Game = try .play(testing.allocator, 8);
    defer g.deinit();
    try testing.expect(g.turns.items.len > 6);
    for (g.turns.items[0..6]) |t| if (t.action == .play) return;
    return error.TestUnexpectedResult;
}
