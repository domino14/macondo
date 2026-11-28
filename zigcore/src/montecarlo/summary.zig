//! What a sim's rollouts came to beyond each play's statistics: where they
//! played, what was played and how much it scored, by candidate and ply,
//! and what the opponent held. Interfaces read these after a search (SIU's
//! `result` queries) to draw heat maps and explain plays, as Macondo's
//! montecarlo/stats reads its rollout log. Every summary has a fixed size
//! whatever the length of the sim, but for the follow-up tables, which hold
//! at most `followup_cap` moves each and count the rest.

const std = @import("std");
const Allocator = std.mem.Allocator;
const tiles = @import("../data/tiles.zig");
const MachineLetter = tiles.MachineLetter;
const board = @import("../board/board.zig");
const move_mod = @import("../board/move.zig");
const Move = move_mod.Move;

/// Plies whose follow-up moves are tabled: the opponent's reply and our
/// next play, as Macondo's play stats read them.
pub const followup_plies = 2;
/// Moves a follow-up table holds; the rest are counted in `other`.
pub const followup_cap = 2048;
/// Score histogram bins: one per point, the last for that many or more.
pub const score_bins = 256;

/// A move made in a rollout, with the letters it played through.
pub const Played = struct {
    kind: move_mod.Kind = .pass,
    vertical: bool = false,
    row: u8 = 0,
    col: u8 = 0,
    len: u8 = 0,
    /// Tiles the move put on the board.
    placed: u8 = 0,
    /// Bit i: square i along the move already held a tile.
    through: u32 = 0,
    /// Tiles along the move, the board's letters where it plays through;
    /// for an exchange, the tiles thrown in.
    tiles: [board.max_dim]MachineLetter = @splat(0),

    /// `m` as made on `b`, which holds the tiles it plays through.
    pub fn of(m: *const Move, b: *const board.Board) Played {
        var p: Played = .{ .kind = m.kind, .vertical = m.vertical, .row = m.row, .col = m.col, .len = m.len };
        if (m.kind == .pass) return p;
        for (m.tileSlice(), 0..) |ml, i| {
            if (m.kind == .play and ml == 0) {
                p.through |= @as(u32, 1) << @intCast(i);
                p.tiles[i] = b.getLetter(m.row + if (m.vertical) i else 0, m.col + if (m.vertical) 0 else i);
            } else {
                p.tiles[i] = ml;
                p.placed += 1;
            }
        }
        return p;
    }

    /// What follow-ups are told apart by: the move without the letters it
    /// plays through (Macondo's normalized play).
    pub fn key(self: *const Played) Key {
        var k: Key = .{ .kind = self.kind, .vertical = self.vertical, .row = self.row, .col = self.col, .len = self.len };
        for (self.tiles[0..self.len], 0..) |ml, i| {
            k.tiles[i] = if (self.through >> @intCast(i) & 1 == 1) 0 else ml;
        }
        return k;
    }

    /// The move as the engine reads it (0 for a square played through).
    pub fn move(self: *const Played) Move {
        const k = self.key();
        var m: Move = .{ .kind = self.kind, .vertical = self.vertical, .row = self.row, .col = self.col, .len = self.len, .tiles_played = self.placed };
        @memcpy(m.tiles[0..self.len], k.tiles[0..self.len]);
        return m;
    }
};

pub const Key = extern struct {
    kind: move_mod.Kind,
    vertical: bool,
    row: u8,
    col: u8,
    len: u8,
    tiles: [board.max_dim]MachineLetter = @splat(0),
};

/// Keys hashed and compared as bytes (an extern struct of bytes has no
/// padding).
const KeyContext = struct {
    pub fn hash(_: KeyContext, k: Key) u64 {
        return std.hash.Wyhash.hash(0, std.mem.asBytes(&k));
    }
    pub fn eql(_: KeyContext, a: Key, b: Key) bool {
        return std.mem.eql(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
    }
};

/// A follow-up move and how often the rollouts made it.
pub const Followup = struct {
    count: u32 = 0,
    /// Its score and whether it was a bingo, the first time it was made.
    score: i32 = 0,
    bingo: bool = false,
    /// When it was first made, to order equal counts.
    seq: u32 = 0,
    /// The move as first made, with the letters it played through.
    shown: Played,
};

pub const Followups = struct {
    moves: std.HashMapUnmanaged(Key, Followup, KeyContext, std.hash_map.default_max_load_percentage) = .empty,
    /// Rollouts that reached the ply, and those whose move didn't fit in
    /// the table.
    total: u64 = 0,
    other: u64 = 0,
    next_seq: u32 = 0,

    fn add(self: *Followups, gpa: Allocator, p: *const Played, score: i32, bingo: bool, count: u32) Allocator.Error!void {
        self.total += count;
        const k = p.key();
        if (self.moves.getPtr(k)) |f| {
            f.count += count;
            return;
        }
        if (self.moves.count() >= followup_cap) {
            self.other += count;
            return;
        }
        try self.moves.put(gpa, k, .{ .count = count, .score = score, .bingo = bingo, .seq = self.next_seq, .shown = p.* });
        self.next_seq += 1;
    }

    /// The moves, most frequent first (equal counts in the order first
    /// made). The caller frees the slice.
    pub fn sorted(self: *const Followups, gpa: Allocator) Allocator.Error![]Followup {
        const out = try gpa.alloc(Followup, self.moves.count());
        var it = self.moves.valueIterator();
        var i: usize = 0;
        while (it.next()) |f| : (i += 1) out[i] = f.*;
        std.mem.sort(Followup, out, {}, struct {
            fn before(_: void, a: Followup, b: Followup) bool {
                if (a.count != b.count) return a.count > b.count;
                return a.seq < b.seq;
            }
        }.before);
        return out;
    }
};

/// The replies made along one row or column (of two or more tiles).
pub const Lane = struct {
    count: u32 = 0,
    total_score: i64 = 0,
    max_score: i32 = 0,
    /// The first move with the lane's best score.
    best: ?Played = null,
    bingos: u32 = 0,
};

/// How a ply's moves divide: every rollout that reached it, tile plays of
/// two or more tiles (in lanes), one-tile plays, and passes and exchanges.
pub const PlyTotals = struct {
    total: u64 = 0,
    placements: u64 = 0,
    single_tile: u64 = 0,
    scoreless: u64 = 0,
};

/// One rollout as the summaries read it.
pub const Record = struct {
    plies: u8,
    played: []const Played,
    scores: []const i32,
    /// Bit ply: the move was a bingo.
    bingos: u32,
    /// The opponent's rack when they made their reply (ply 0).
    opp_rack: tiles.Rack,
};

pub const Summary = struct {
    gpa: Allocator,
    plays: usize,
    plies: usize,
    dim: usize,
    /// By play, ply and square (row by row).
    heat: []u32,
    /// By play, ply and score.
    scores: []u32,
    /// By play, ply and lane (rows, then columns).
    lanes: []Lane,
    /// By play and ply.
    totals: []PlyTotals,
    /// By play and ply, the first followup_plies plies.
    follow: []Followups,
    /// The opponent's racks at their reply: how many held each tile at
    /// least once, how many of it in all, and how many racks.
    tile_present: [tiles.max_alphabet_size]u64 = @splat(0),
    tile_count: [tiles.max_alphabet_size]u64 = @splat(0),
    racks: u64 = 0,

    pub fn init(gpa: Allocator, plays: usize, plies: usize, dim: usize) Allocator.Error!Summary {
        const heat = try gpa.alloc(u32, plays * plies * dim * dim);
        errdefer gpa.free(heat);
        @memset(heat, 0);
        const scores = try gpa.alloc(u32, plays * plies * score_bins);
        errdefer gpa.free(scores);
        @memset(scores, 0);
        const lanes = try gpa.alloc(Lane, plays * plies * 2 * dim);
        errdefer gpa.free(lanes);
        @memset(lanes, .{});
        const totals = try gpa.alloc(PlyTotals, plays * plies);
        errdefer gpa.free(totals);
        @memset(totals, .{});
        const follow = try gpa.alloc(Followups, plays * @min(plies, followup_plies));
        @memset(follow, .{});
        return .{ .gpa = gpa, .plays = plays, .plies = plies, .dim = dim, .heat = heat, .scores = scores, .lanes = lanes, .totals = totals, .follow = follow };
    }

    pub fn deinit(self: *Summary) void {
        for (self.follow) |*f| f.moves.deinit(self.gpa);
        self.gpa.free(self.follow);
        self.gpa.free(self.totals);
        self.gpa.free(self.lanes);
        self.gpa.free(self.scores);
        self.gpa.free(self.heat);
        self.* = undefined;
    }

    fn at(self: *const Summary, play: usize, ply: usize) usize {
        return play * self.plies + ply;
    }

    /// The heat map of `play`'s rollouts at `ply`: tiles placed on each
    /// square, row by row.
    pub fn heatMap(self: *const Summary, play: usize, ply: usize) []const u32 {
        const n = self.dim * self.dim;
        return self.heat[self.at(play, ply) * n ..][0..n];
    }

    pub fn scoreHistogram(self: *const Summary, play: usize, ply: usize) []const u32 {
        return self.scores[self.at(play, ply) * score_bins ..][0..score_bins];
    }

    /// Rows (index 0 to dim-1), then columns.
    pub fn laneStats(self: *const Summary, play: usize, ply: usize) []const Lane {
        const n = 2 * self.dim;
        return self.lanes[self.at(play, ply) * n ..][0..n];
    }

    pub fn plyTotals(self: *const Summary, play: usize, ply: usize) PlyTotals {
        return self.totals[self.at(play, ply)];
    }

    /// Null past the plies tabled.
    pub fn followups(self: *const Summary, play: usize, ply: usize) ?*const Followups {
        if (ply >= @min(self.plies, followup_plies)) return null;
        return &self.follow[play * @min(self.plies, followup_plies) + ply];
    }

    /// Adds one rollout of play `play`.
    pub fn add(self: *Summary, play: usize, r: *const Record) Allocator.Error!void {
        if (r.plies > 0) {
            self.racks += 1;
            for (r.opp_rack.counts, 0..) |c, ml| {
                if (c == 0) continue;
                self.tile_present[ml] += 1;
                self.tile_count[ml] += c;
            }
        }
        for (0..@min(r.plies, self.plies)) |ply| {
            const p = &r.played[ply];
            const score = r.scores[ply];
            const bingo = r.bingos >> @intCast(ply) & 1 == 1;
            const i = self.at(play, ply);
            self.scores[i * score_bins + @as(usize, @intCast(std.math.clamp(score, 0, score_bins - 1)))] += 1;
            const t = &self.totals[i];
            t.total += 1;
            if (ply < followup_plies) try self.follow[play * @min(self.plies, followup_plies) + ply].add(self.gpa, p, score, bingo, 1);
            if (p.kind != .play) {
                t.scoreless += 1;
                continue;
            }
            const heat = self.heat[i * self.dim * self.dim ..];
            for (0..p.len) |k| {
                if (p.through >> @intCast(k) & 1 == 1) continue;
                const row = p.row + if (p.vertical) k else 0;
                const col = p.col + if (p.vertical) 0 else k;
                heat[row * self.dim + col] += 1;
            }
            if (p.placed < 2) {
                t.single_tile += 1;
                continue;
            }
            t.placements += 1;
            const lane = &self.lanes[i * 2 * self.dim + if (p.vertical) self.dim + p.col else p.row];
            lane.count += 1;
            lane.total_score += score;
            if (lane.best == null or score > lane.max_score) {
                lane.max_score = score;
                lane.best = p.*;
            }
            if (bingo) lane.bingos += 1;
        }
    }

    /// Adds what `o` (of the same plays, plies and board) holds.
    pub fn merge(self: *Summary, o: *const Summary) Allocator.Error!void {
        for (self.heat, o.heat) |*a, b| a.* += b;
        for (self.scores, o.scores) |*a, b| a.* += b;
        for (self.lanes, o.lanes) |*a, *b| {
            if (b.count == 0) continue;
            a.count += b.count;
            a.total_score += b.total_score;
            a.bingos += b.bingos;
            if (a.best == null or b.max_score > a.max_score) {
                a.max_score = b.max_score;
                a.best = b.best;
            }
        }
        for (self.totals, o.totals) |*a, b| {
            a.total += b.total;
            a.placements += b.placements;
            a.single_tile += b.single_tile;
            a.scoreless += b.scoreless;
        }
        for (self.follow, o.follow) |*a, *b| {
            // In the order the other first made them, so that a merge of a
            // single summary into an empty one copies it.
            const sorted = try b.sorted(self.gpa);
            defer self.gpa.free(sorted);
            std.mem.sort(Followup, sorted, {}, struct {
                fn before(_: void, x: Followup, y: Followup) bool {
                    return x.seq < y.seq;
                }
            }.before);
            const total = a.total;
            for (sorted) |*f| try a.add(self.gpa, &f.shown, f.score, f.bingo, f.count);
            a.total = total + b.total;
            a.other += b.other;
        }
        for (&self.tile_present, o.tile_present) |*a, b| a.* += b;
        for (&self.tile_count, o.tile_count) |*a, b| a.* += b;
        self.racks += o.racks;
    }
};

// Tests ----------------------------------------------------------------------

const testing = std.testing;

test "a summary of rollouts, merged" {
    var b: board.Board = .init(&board.crossword_game);
    // A C on 8H.
    b.setLetter(7, 7, 3);
    var s: Summary = try .init(testing.allocator, 1, 2, 15);
    defer s.deinit();

    // 8G.A(C)E, then an exchange; 8G.A(C)E again, then a two-tile bingo
    // (as far as the summary knows) down column B.
    var m1: Move = .{ .kind = .play, .row = 7, .col = 6, .len = 3, .tiles_played = 2, .score = 10 };
    m1.tiles[0..3].* = .{ 1, 0, 5 };
    var ex: Move = .{ .kind = .exchange, .len = 2, .tiles_played = 2 };
    ex.tiles[0..2].* = .{ 17, 22 };
    var m2: Move = .{ .kind = .play, .vertical = true, .row = 0, .col = 1, .len = 2, .tiles_played = 2, .score = 30 };
    m2.tiles[0..2].* = .{ 2, 9 };
    const p1 = Played.of(&m1, &b);
    try testing.expectEqual(0b10, p1.through);
    try testing.expectEqual(3, p1.tiles[1]);
    const rack: tiles.Rack = .fromLetters(&.{ 1, 1, 5 });
    try s.add(0, &.{ .plies = 2, .played = &.{ p1, Played.of(&ex, &b) }, .scores = &.{ 10, 0 }, .bingos = 0, .opp_rack = rack });
    try s.add(0, &.{ .plies = 2, .played = &.{ p1, Played.of(&m2, &b) }, .scores = &.{ 10, 30 }, .bingos = 0b10, .opp_rack = rack });

    const heat = s.heatMap(0, 0);
    try testing.expectEqual(2, heat[7 * 15 + 6]);
    try testing.expectEqual(0, heat[7 * 15 + 7]);
    try testing.expectEqual(2, heat[7 * 15 + 8]);
    try testing.expectEqual(1, s.heatMap(0, 1)[1 * 15 + 1]);
    const t1 = s.plyTotals(0, 1);
    try testing.expectEqual(PlyTotals{ .total = 2, .placements = 1, .single_tile = 0, .scoreless = 1 }, t1);
    const col_b = s.laneStats(0, 1)[15 + 1];
    try testing.expectEqual(1, col_b.count);
    try testing.expectEqual(30, col_b.max_score);
    try testing.expectEqual(1, col_b.bingos);
    try testing.expectEqual(2, s.scoreHistogram(0, 0)[10]);
    try testing.expectEqual(2, s.racks);
    try testing.expectEqual(4, s.tile_count[1]);
    try testing.expectEqual(2, s.tile_present[1]);

    // Merged into an empty summary, then into itself: the same, then twice.
    var m: Summary = try .init(testing.allocator, 1, 2, 15);
    defer m.deinit();
    try m.merge(&s);
    try m.merge(&s);
    try testing.expectEqual(4, m.heatMap(0, 0)[7 * 15 + 6]);
    const f = m.followups(0, 0).?;
    try testing.expectEqual(4, f.total);
    const sorted = try f.sorted(testing.allocator);
    defer testing.allocator.free(sorted);
    try testing.expectEqual(1, sorted.len);
    try testing.expectEqual(4, sorted[0].count);
    try testing.expectEqual(10, sorted[0].score);
    try testing.expectEqual(0b10, sorted[0].shown.through);
    try testing.expectEqual(2, m.laneStats(0, 1)[15 + 1].count);
    try testing.expect(m.followups(0, 2) == null);
}

test "follow-up tables keep their first moves and count the rest" {
    var b: board.Board = .init(&board.crossword_game);
    var s: Summary = try .init(testing.allocator, 1, 1, 15);
    defer s.deinit();
    for (0..followup_cap + 10) |i| {
        var m: Move = .{ .kind = .play, .row = @intCast(i % 15), .col = 0, .len = 3, .tiles_played = 3 };
        m.tiles[0..3].* = .{ @intCast(1 + i / 15 % 26), @intCast(1 + i / 390 % 26), @intCast(1 + i / 10140) };
        try s.add(0, &.{ .plies = 1, .played = &.{Played.of(&m, &b)}, .scores = &.{5}, .bingos = 0, .opp_rack = .{} });
    }
    const f = s.followups(0, 0).?;
    try testing.expectEqual(followup_cap, f.moves.count());
    try testing.expectEqual(10, f.other);
    try testing.expectEqual(followup_cap + 10, f.total);
}
