//! Self-play: two copies of a bot that makes the best play by equity
//! (score plus the heuristic leave), or exchanges when keeping some tiles
//! is worth more, under the rules of omgnums/RULES.md.

const std = @import("std");
const Allocator = std.mem.Allocator;
const tiles = @import("tiles.zig");
const layout = @import("layout.zig");
const mv = @import("move.zig");
const movegen = @import("movegen.zig");
const leave_mod = @import("leave.zig");
const leave = leave_mod;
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

/// A bot: its leave's weights, and how much better than the best play an
/// exchange must be.
pub const Bot = struct {
    weights: leave.Weights = .{},
    /// The kept tiles' leave must beat the best play's equity by more
    /// than this many points to exchange.
    margin: i32 = 0,
    /// Leaves from a table (a census's), in place of the weights; its
    /// unvalued leaves take the weights'.
    table: ?*const leave.Table = null,
    /// `leaves=<file>` in a spec: the table's file, for the caller to
    /// load into `table`.
    leaves_file: []const u8 = "",

    /// The leave it plays by with the bag holding `in_bag`.
    pub fn leaveFor(b: *const Bot, in_bag: usize) leave_mod.Leave {
        if (in_bag == 0) return .endgame;
        if (b.table) |t| return .{ .table = t };
        return .{ .heuristic = b.weights };
    }

    pub const ParseError = error{BadBot};

    /// `name=value,...`: `margin` and the leave's weights by their names
    /// in `leave.Weights` (`blank=10,balance=-3`). Empty is the default.
    pub fn parse(spec: []const u8) ParseError!Bot {
        var b: Bot = .{};
        var it = std.mem.tokenizeScalar(u8, spec, ',');
        next: while (it.next()) |kv| {
            const eq = std.mem.indexOfScalar(u8, kv, '=') orelse return error.BadBot;
            const name, const text = .{ kv[0..eq], kv[eq + 1 ..] };
            if (std.mem.eql(u8, name, "leaves")) {
                b.leaves_file = text;
                continue;
            }
            const v = std.fmt.parseInt(i32, text, 10) catch return error.BadBot;
            if (std.mem.eql(u8, name, "margin")) {
                b.margin = v;
                continue;
            }
            inline for (@typeInfo(leave.Weights).@"struct".field_names) |f| {
                if (std.mem.eql(u8, name, f)) {
                    @field(b.weights, f) = v;
                    continue :next;
                }
            }
            return error.BadBot;
        }
        return b;
    }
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

    /// Plays a game from a shuffle of the bag by `seed`, the default bot
    /// against itself.
    pub fn play(gpa: Allocator, seed: u64) Allocator.Error!Game {
        return playBots(gpa, seed, .{ .{}, .{} });
    }

    /// Plays a game from a shuffle of the bag by `seed`, `bots[0]` first.
    /// The same seed deals the same racks whoever plays them, until the
    /// first exchange shuffles the bag.
    pub fn playBots(gpa: Allocator, seed: u64, bots: [2]Bot) Allocator.Error!Game {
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
            const bot = &bots[p];
            var best: movegen.Best = .init(1, bot.leaveFor(in_bag));
            try movegen.bestMoves(gpa, &layout.standard, &g.board, rk.*, &best);
            turn.could_play = best.n > 0;
            const exch = if (in_bag >= 5) bestKeep(&bot.leaveFor(in_bag), rk, @min(in_bag, tiles.rack_size)) else null;
            // A sixth scoreless turn ends the game once a play is on the
            // board: with a play, play.
            const opened = !std.mem.eql(tiles.Square, &g.board, &mv.empty_board);
            const last_chance = opened and scoreless == 5;
            if (best.n > 0 and (exch == null or last_chance or best.items[0].equity + bot.margin * leave_mod.scale >= exch.?.equity)) {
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
            if (opened and scoreless == 6) {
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

    /// A game, from P1's side, with both players' turns.
    pub fn add(s: *Summary, g: *const Game) void {
        s.addView(g, 0, true);
    }

    /// A game from `seat`'s side (its wins and spread first), with its
    /// own turns only: for one bot's games against another.
    pub fn addSeat(s: *Summary, g: *const Game, seat: u1) void {
        s.addView(g, seat, false);
    }

    fn addView(s: *Summary, g: *const Game, seat: u1, all_turns: bool) void {
        s.games += 1;
        const me: usize = seat;
        const them: usize = 1 - me;
        s.points[0] += g.scores[me];
        s.points[1] += g.scores[them];
        const d: i64 = g.scores[me] - g.scores[them];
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
            if (!all_turns and t.player != seat) continue;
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

    /// With `who` naming the side the wins and spread are of, and its
    /// opponent: "P1 (first to play)" and "P2" for self-play.
    pub fn write(s: *const Summary, w: *std.Io.Writer) std.Io.Writer.Error!void {
        return s.writeAs(w, "P1 (first to play)", "P2");
    }

    pub fn writeAs(s: *const Summary, w: *std.Io.Writer, who: []const u8, other: []const u8) std.Io.Writer.Error!void {
        if (s.games == 0) return w.writeAll("No games.\n");
        const n: f64 = @floatFromInt(s.games);
        const p1 = (@as(f64, @floatFromInt(s.wins[0])) + 0.5 * @as(f64, @floatFromInt(s.ties))) / n;
        const mean = @as(f64, @floatFromInt(s.spread)) / n;
        const variance = @max(0, @as(f64, @floatFromInt(s.spread_sq)) / n - mean * mean);
        try w.print("Games: {d} ({d:.1} ms a game)\n", .{ s.games, @as(f64, @floatFromInt(s.ns)) / n / 1e6 });
        try w.print("{s} wins {d:.2}% ± {d:.2} (95%): {d} wins, {d} losses, {d} ties\n", .{
            who, 100 * p1, 196 * @sqrt(p1 * (1 - p1) / n), s.wins[0], s.wins[1], s.ties,
        });
        try w.print("Scores: {s} {d:.1}, {s} {d:.1}; spread {d:.1} ± {d:.1} (95%)\n", .{
            who, @as(f64, @floatFromInt(s.points[0])) / n, other, @as(f64, @floatFromInt(s.points[1])) / n, mean, 1.96 * @sqrt(variance / n),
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

/// Bot A against bot B, each seed played twice with the seats swapped:
/// A's results with the pairs' spread for their intervals, and each bot's
/// own turns.
pub const Match = struct {
    pairs: u64 = 0,
    /// A's points of a pair (a win 1, a tie half) over 2, summed, and
    /// squared; A's spread over the pair, summed, and squared.
    score: f64 = 0,
    score_sq: f64 = 0,
    spread: i64 = 0,
    spread_sq: i64 = 0,
    a: Summary = .{},
    b: Summary = .{},

    /// `first` has A first, `second` B first.
    pub fn addPair(m: *Match, first: *const Game, second: *const Game) void {
        m.pairs += 1;
        const sa = result(first, 0) + result(second, 1);
        m.score += sa / 2;
        m.score_sq += (sa / 2) * (sa / 2);
        const d: i64 = (first.scores[0] - first.scores[1]) + (second.scores[1] - second.scores[0]);
        m.spread += d;
        m.spread_sq += d * d;
        m.a.addSeat(first, 0);
        m.a.addSeat(second, 1);
        m.b.addSeat(first, 1);
        m.b.addSeat(second, 0);
    }

    fn result(g: *const Game, seat: u1) f64 {
        const me = g.scores[seat];
        const them = g.scores[1 - @as(usize, seat)];
        return if (me > them) 1 else if (me == them) 0.5 else 0;
    }

    pub fn merge(m: *Match, o: *const Match) void {
        m.pairs += o.pairs;
        m.score += o.score;
        m.score_sq += o.score_sq;
        m.spread += o.spread;
        m.spread_sq += o.spread_sq;
        m.a.merge(&o.a);
        m.b.merge(&o.b);
    }

    /// A's win rate and spread a game, with 95% intervals from the pairs.
    pub fn winRate(m: *const Match) struct { pct: f64, ci: f64, spread: f64, spread_ci: f64 } {
        const n: f64 = @floatFromInt(@max(1, m.pairs));
        const mean = m.score / n;
        const v = @max(0, m.score_sq / n - mean * mean);
        const ds = @as(f64, @floatFromInt(m.spread)) / n;
        const dv = @max(0, @as(f64, @floatFromInt(m.spread_sq)) / n - ds * ds);
        return .{ .pct = 100 * mean, .ci = 196 * @sqrt(v / n), .spread = ds / 2, .spread_ci = 1.96 * @sqrt(dv / n) / 2 };
    }

    pub fn write(m: *const Match, w: *std.Io.Writer) std.Io.Writer.Error!void {
        const r = m.winRate();
        try w.print("A wins {d:.2}% ± {d:.2} (95%, {d} pairs); spread {d:.1} ± {d:.1} a game\n\n", .{ r.pct, r.ci, m.pairs, r.spread, r.spread_ci });
        try w.writeAll("A's games (its own turns):\n");
        try m.a.writeAs(w, "A", "B");
        try w.writeAll("\nB's games (its own turns):\n");
        try m.b.writeAs(w, "B", "A");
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

/// The tiles an exchange keeps, and their leave in thousandths of a point.
pub const Keep = struct { keep: Rack, equity: i32 };

/// The best tiles to keep in an exchange of 1 to `max_thrown` tiles: no
/// more than the bag holds, since the new tiles are drawn first.
pub fn bestKeep(w: *const leave_mod.Leave, rack: *const Rack, max_thrown: usize) Keep {
    std.debug.assert(max_thrown >= 1);
    const n = count(rack);
    var best: Keep = .{ .keep = @splat(0), .equity = std.math.minInt(i32) };
    var keep: Rack = @splat(0);
    keepFrom(w, rack, &keep, 0, 0, n -| max_thrown, n - 1, &best);
    return best;
}

fn keepFrom(w: *const leave_mod.Leave, rack: *const Rack, keep: *Rack, k: usize, size: usize, min_kept: usize, max_kept: usize, best: *Keep) void {
    if (size > max_kept) return;
    if (k == tiles.num_kinds) {
        if (size < min_kept) return;
        const v = w.value(keep);
        if (v > best.equity) best.* = .{ .keep = keep.*, .equity = v };
        return;
    }
    for (0..rack[k] + 1) |c| {
        keep[k] = @intCast(c);
        keepFrom(w, rack, keep, k + 1, size + c, min_kept, max_kept, best);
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
        const x = bestKeep(&.{ .heuristic = .{} }, &rack, max);
        const kept = count(&x.keep);
        try testing.expect(kept >= tiles.rack_size - max);
        try testing.expect(kept < tiles.rack_size);
    }
    try testing.expectEqual(0, count(&bestKeep(&.{ .heuristic = .{} }, &rack, tiles.rack_size).keep));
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

test "a bot reads its weights and margin" {
    const b = try Bot.parse("margin=7,blank=10,balance=-3");
    try testing.expectEqual(7, b.margin);
    try testing.expectEqual(10, b.weights.blank);
    try testing.expectEqual(-3, b.weights.balance);
    try testing.expectEqual(@as(leave.Weights, .{}).eq_one, b.weights.eq_one);
    try testing.expectEqual(Bot{}, try Bot.parse(""));
    try testing.expectError(error.BadBot, Bot.parse("blanks=10"));
    try testing.expectError(error.BadBot, Bot.parse("margin"));
}

test "a bot against itself is even, pair by pair" {
    var m: Match = .{};
    var turns: usize = 0;
    for ([_]u64{ 3, 4 }) |seed| {
        var first: Game = try .playBots(testing.allocator, seed, .{ .{}, .{} });
        defer first.deinit();
        var second: Game = try .playBots(testing.allocator, seed, .{ .{}, .{} });
        defer second.deinit();
        m.addPair(&first, &second);
        turns += first.turns.items.len + second.turns.items.len;
    }
    // The same bots both ways: the same game twice, A winning one of each.
    try testing.expectEqual(1.0, m.score);
    try testing.expectEqual(0, m.spread);
    try testing.expectEqual(turns, m.a.turns + m.b.turns);
    try testing.expectEqual(4, m.a.games);
    try testing.expectEqual(m.a.points[0], m.b.points[1]);
}

test "a margin keeps a bot from exchanging" {
    var g: Game = try .playBots(testing.allocator, 2026, .{ .{ .margin = 1000 }, .{ .margin = 1000 } });
    defer g.deinit();
    for (g.turns.items) |t| if (t.action == .exchange) try testing.expect(!t.could_play);
}

test "six scoreless turns don't end a game nobody has opened" {
    // Seed 8 opens with six exchanges: the game goes on to a play.
    var g: Game = try .play(testing.allocator, 8);
    defer g.deinit();
    try testing.expect(g.turns.items.len > 6);
    for (g.turns.items[0..6]) |t| try testing.expect(t.action != .play);
    for (g.turns.items[6..]) |t| if (t.action == .play) return;
    return error.TestUnexpectedResult;
}

test "a bot that can play doesn't end the game with a sixth scoreless turn" {
    for (1..9) |seed| {
        var g: Game = try .play(testing.allocator, seed);
        defer g.deinit();
        if (g.ended != .scoreless) continue;
        try testing.expect(!g.turns.items[g.turns.items.len - 1].could_play);
    }
}
