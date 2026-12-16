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
    /// Tiles in the bag before the turn.
    in_bag: u8,
    /// Whether there was a play to make.
    could_play: bool = false,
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
            const in_bag = g.bag.items.len;
            var turn: Turn = .{ .player = p, .rack = rk.*, .action = .pass, .total = 0, .in_bag = @intCast(in_bag) };
            var best: movegen.Best = .init(1, if (in_bag == 0) leave.endgame else leave.heuristic);
            try movegen.bestMoves(gpa, &layout.standard, &g.board, rk.*, &best);
            turn.could_play = best.n > 0;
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

/// What many games add up to: who won, how they ended, what the turns were.
pub const Summary = struct {
    games: u64 = 0,
    /// P1's wins, P2's and ties.
    wins: [2]u64 = .{ 0, 0 },
    ties: u64 = 0,
    /// Final scores, and P1's spread with its square (for its spread).
    points: [2]i64 = .{ 0, 0 },
    spread: i64 = 0,
    spread_sq: i64 = 0,
    going_out: u64 = 0,
    /// Games ended on six scoreless turns, and of those, how many with
    /// tiles left in the bag.
    scoreless: u64 = 0,
    scoreless_bag_left: u64 = 0,
    /// Tiles on both racks when a game ended on six scoreless turns.
    tiles_left: u64 = 0,
    turns: u64 = 0,
    plays: u64 = 0,
    play_points: i64 = 0,
    bingos: u64 = 0,
    exchanges: u64 = 0,
    tiles_thrown: u64 = 0,
    /// Exchanges made when a play was there, and with fewer than a rack
    /// in the bag.
    exchanges_could_play: u64 = 0,
    exchanges_short_bag: u64 = 0,
    whole_rack_exchanges: u64 = 0,
    passes: u64 = 0,
    passes_could_play: u64 = 0,
    /// Time spent playing, nanoseconds, summed over the games.
    ns: u64 = 0,

    pub fn add(s: *Summary, g: *const Game) void {
        s.games += 1;
        for (0..2) |i| s.points[i] += g.scores[i];
        const d: i64 = g.scores[0] - g.scores[1];
        s.spread += d;
        s.spread_sq += d * d;
        if (d > 0) s.wins[0] += 1 else if (d < 0) s.wins[1] += 1 else s.ties += 1;
        switch (g.ended) {
            .going_out => s.going_out += 1,
            .scoreless => {
                s.scoreless += 1;
                if (g.bag.items.len > 0) s.scoreless_bag_left += 1;
                s.tiles_left += count(&g.racks[0]) + count(&g.racks[1]);
            },
        }
        for (g.turns.items) |*t| {
            s.turns += 1;
            switch (t.action) {
                .play => {
                    s.plays += 1;
                    s.play_points += t.score;
                    if (t.move.tiles_played == tiles.rack_size) s.bingos += 1;
                },
                .exchange => {
                    s.exchanges += 1;
                    const n = count(&t.thrown);
                    s.tiles_thrown += n;
                    if (t.could_play) s.exchanges_could_play += 1;
                    if (t.in_bag < tiles.rack_size) s.exchanges_short_bag += 1;
                    if (n == count(&t.rack)) s.whole_rack_exchanges += 1;
                },
                .pass => {
                    s.passes += 1;
                    if (t.could_play) s.passes_could_play += 1;
                },
            }
        }
    }

    pub fn merge(s: *Summary, o: *const Summary) void {
        inline for (@typeInfo(Summary).@"struct".field_names) |name| {
            switch (@typeInfo(@FieldType(Summary, name))) {
                .array => for (&@field(s, name), @field(o, name)) |*x, y| {
                    x.* += y;
                },
                else => @field(s, name) += @field(o, name),
            }
        }
    }

    pub fn write(s: *const Summary, w: *std.Io.Writer) std.Io.Writer.Error!void {
        if (s.games == 0) return w.writeAll("No games.\n");
        const n: f64 = @floatFromInt(s.games);
        const p1 = (@as(f64, @floatFromInt(s.wins[0])) + 0.5 * @as(f64, @floatFromInt(s.ties))) / n;
        const mean = @as(f64, @floatFromInt(s.spread)) / n;
        const variance = @max(0, @as(f64, @floatFromInt(s.spread_sq)) / n - mean * mean);
        try w.print("Games: {d} ({d:.1} ms a game)\n", .{ s.games, @as(f64, @floatFromInt(s.ns)) / n / 1e6 });
        try w.print("P1 (first to play) wins {d:.2}% ± {d:.2} (95%): {d} wins, {d} losses, {d} ties\n", .{
            100 * p1, 196 * @sqrt(p1 * (1 - p1) / n), s.wins[0], s.wins[1], s.ties,
        });
        try w.print("Scores: P1 {d:.1}, P2 {d:.1}; P1's spread {d:.1} ± {d:.1} (95%)\n", .{
            @as(f64, @floatFromInt(s.points[0])) / n, @as(f64, @floatFromInt(s.points[1])) / n, mean, 1.96 * @sqrt(variance / n),
        });
        try w.print("Ended: going out {d} ({d:.1}%), six scoreless turns {d} ({d:.1}%, {d} with tiles in the bag, {d:.1} tiles left on the racks)\n", .{
            s.going_out,                      pct(s.going_out, s.games), s.scoreless, pct(s.scoreless, s.games), s.scoreless_bag_left,
            ratio(s.tiles_left, s.scoreless),
        });
        try w.print("Turns: {d:.1} a game; plays {d:.1}, exchanges {d:.1}, passes {d:.1}\n", .{
            ratio(s.turns, s.games), ratio(s.plays, s.games), ratio(s.exchanges, s.games), ratio(s.passes, s.games),
        });
        try w.print("Plays: {d:.1} points each, bingos {d:.2} a game ({d:.1}% of plays)\n", .{
            @as(f64, @floatFromInt(s.play_points)) / @max(1, @as(f64, @floatFromInt(s.plays))), ratio(s.bingos, s.games), pct(s.bingos, s.plays),
        });
        try w.print("Exchanges: {d:.1} tiles each, {d:.1}% the whole rack, {d:.1}% with a play there, {d} with under {d} in the bag\n", .{
            ratio(s.tiles_thrown, s.exchanges), pct(s.whole_rack_exchanges, s.exchanges), pct(s.exchanges_could_play, s.exchanges),
            s.exchanges_short_bag,              tiles.rack_size,
        });
        try w.print("Passes: {d} with a play there\n", .{s.passes_could_play});
    }

    fn pct(a: u64, b: u64) f64 {
        return 100 * ratio(a, b);
    }

    fn ratio(a: u64, b: u64) f64 {
        if (b == 0) return 0;
        return @as(f64, @floatFromInt(a)) / @as(f64, @floatFromInt(b));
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

test "a summary adds up its games" {
    var s: Summary = .{};
    var both: Summary = .{};
    for ([_]u64{ 1, 2 }) |seed| {
        var g: Game = try .play(testing.allocator, seed);
        defer g.deinit();
        var one: Summary = .{};
        one.add(&g);
        try testing.expectEqual(g.turns.items.len, one.turns);
        try testing.expectEqual(one.turns, one.plays + one.exchanges + one.passes);
        try testing.expectEqual(1, one.wins[0] + one.wins[1] + one.ties);
        try testing.expectEqual(1, one.going_out + one.scoreless);
        try testing.expectEqual(@as(i64, g.scores[0] - g.scores[1]), one.spread);
        s.merge(&one);
        both.add(&g);
    }
    try testing.expectEqual(both, s);
    var aw: std.Io.Writer.Allocating = .init(testing.allocator);
    defer aw.deinit();
    try s.write(&aw.writer);
    try testing.expect(std.mem.startsWith(u8, aw.written(), "Games: 2 "));
}

test "a bot that can play doesn't end the game by exchanging" {
    // Seed 8 once ended after six exchanges, nothing played.
    var g: Game = try .play(testing.allocator, 8);
    defer g.deinit();
    try testing.expect(g.turns.items.len > 6);
    for (g.turns.items[0..6]) |t| if (t.action == .play) return;
    return error.TestUnexpectedResult;
}
