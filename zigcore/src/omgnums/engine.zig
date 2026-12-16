//! OMGNums in the engine: the variant `omgnums`, its tiles as the machine
//! letters of data/letterdistributions/omgnums, and the conversions
//! between the engine's boards, racks and moves and this module's.
//!
//! A tile kind is its machine letter (the blank 0, faces 1-26, the choice
//! tiles 27 and 28). On the engine's board a blank played as a face is
//! the face with the blank bit, as in every variant, and a choice tile
//! played as + − × ÷ is a letter of its own (29-32), worth the choice
//! tile's point: this module's squares mark both with a bit instead.

const std = @import("std");
const etiles = @import("../data/tiles.zig");
const board_mod = @import("../board/board.zig");
const move_mod = @import("../board/move.zig");
const tiles = @import("tiles.zig");
const mv = @import("move.zig");
const movegen = @import("movegen.zig");
const layout = @import("layout.zig");
const MachineLetter = etiles.MachineLetter;

pub const variant = "omgnums";
/// The name its leaves go by (data/lexica/gaddag/OMGNums.klv2): there is
/// no lexicon.
pub const leaves_name = "OMGNums";
pub const rack_size = tiles.rack_size;
/// The fewest tiles in the bag for an exchange.
pub const exchange_limit = 5;
pub const bingo_bonus = tiles.bingo_bonus;

/// The first of the letters a choice tile is played as: + − × ÷.
pub const first_choice_face: MachineLetter = tiles.num_kinds;
pub const num_letters = first_choice_face + 4;

/// An engine board letter as a square of this module's.
pub fn square(ml: MachineLetter) tiles.Square {
    if (ml == 0) return tiles.empty;
    if (etiles.isBlanked(ml)) return etiles.unblank(ml) | tiles.from_blank;
    if (ml >= first_choice_face) return (tiles.plus + (ml - first_choice_face)) | tiles.from_choice;
    return ml;
}

/// A square of this module's as an engine board letter.
pub fn letter(sq: tiles.Square) MachineLetter {
    if (sq == tiles.empty) return 0;
    const f = tiles.face(sq);
    if (sq & tiles.from_blank != 0) return etiles.blank(f);
    if (sq & tiles.from_choice != 0) return first_choice_face + (f - tiles.plus);
    return f;
}

pub fn toBoard(b: *const board_mod.Board) mv.Board {
    std.debug.assert(b.dim == layout.dim);
    var out: mv.Board = mv.empty_board;
    for (0..layout.num_squares) |i| out[i] = square(b.squares[i]);
    return out;
}

pub fn toRack(r: *const etiles.Rack) tiles.Rack {
    var out: tiles.Rack = @splat(0);
    for (0..tiles.num_kinds) |k| out[k] = r.counts[k];
    return out;
}

pub fn fromRack(r: *const tiles.Rack) etiles.Rack {
    var out: etiles.Rack = .{};
    for (r, 0..) |c, k| for (0..c) |_| out.add(@intCast(k));
    return out;
}

/// A play of this module's as an engine move.
pub fn toMove(m: *const mv.Move) move_mod.Move {
    var out: move_mod.Move = .{
        .kind = .play,
        .vertical = m.dir == .down,
        .row = m.row,
        .col = m.col,
        .len = m.len,
        .tiles_played = m.tiles_played,
        .score = m.score,
    };
    for (m.line(), 0..) |sq, i| out.tiles[i] = letter(sq);
    return out;
}

/// Gives every square of `b` its cross-sets and cross-scores by
/// arithmetic: the faces a cross line accepts (a choice tile's letter as
/// its face), and its board tiles' values.
pub fn setCrosses(b: *board_mod.Board) void {
    const ob = toBoard(b);
    for (0..layout.dim) |r| for (0..layout.dim) |c| {
        const idx = r * layout.dim + c;
        // The engine's cross-set of direction d holds the words along d:
        // what a play the other way meets.
        inline for (.{ board_mod.Direction.horizontal, board_mod.Direction.vertical }) |d| {
            const main: mv.Dir = if (d == .horizontal) .down else .across;
            const x = movegen.crossAt(&ob, main, idx);
            b.setCrossScore(r, c, x.sum, d);
            b.setCrossSet(r, c, if (x.crossed) letterSet(x.allowed) else board_mod.trivial_cross_set, d);
        }
    };
}

/// A set of faces as letters: each face's own, and for + − × ÷ the letter
/// a choice tile is played as.
fn letterSet(faces: movegen.FaceSet) etiles.LetterSet {
    var s: etiles.LetterSet = 0;
    var f: tiles.Face = 1;
    while (f <= tiles.num_faces) : (f += 1) {
        if (faces & (@as(movegen.FaceSet, 1) << @intCast(f)) == 0) continue;
        s |= @as(etiles.LetterSet, 1) << @intCast(f);
        if (tiles.isOperator(f)) s |= @as(etiles.LetterSet, 1) << @intCast(first_choice_face + (f - tiles.plus));
    }
    return s;
}

const Position = @import("../board/position.zig").Position;
const ranked_mod = @import("../game/ranked.zig");
const equity = @import("../equity/equity.zig");
const leave_mod = @import("leave.zig");
const Allocator = std.mem.Allocator;
const Game = @import("../game/game.zig").Game;
const emovegen = @import("../movegen/movegen.zig");
const autoplay = @import("autoplay.zig");

/// The leave the player on turn plays by: the position's KLV2 leaves (the
/// heuristic without), or with the bag empty the endgame's, each kept
/// tile twice against them.
pub fn leaveFor(p: *const Position) leave_mod.Leave {
    if (p.tilesInBag() <= 0) return .endgame;
    if (p.leaves) |k| return .{ .klv = k };
    return .{ .heuristic = .{} };
}

fn points(v: i32) f64 {
    return @as(f64, @floatFromInt(v)) / @as(f64, @floatFromInt(leave_mod.scale));
}

/// rankedMoves for OMGNums: the tile plays by the OMGNums move generator
/// (with `want` from 1 to 32, only the best `want` of them), every
/// exchange the bag allows, and the pass, each with its equity (score
/// plus leave; a pass the static pass penalty), best first. The caller
/// owns the slice.
pub fn rankedMoves(gpa: Allocator, p: *const Position, want: usize) Allocator.Error![]ranked_mod.Ranked {
    const board = toBoard(&p.board);
    const rack = toRack(&p.racks[0]);
    const lv = leaveFor(p);
    var list: std.ArrayList(ranked_mod.Ranked) = .empty;
    errdefer list.deinit(gpa);
    if (want > 0 and want <= movegen.Best.max_k) {
        var best: movegen.Best = .init(want, lv);
        try movegen.bestMoves(gpa, &layout.standard, &board, rack, &best);
        for (best.moves()) |*sc| try list.append(gpa, .{ .m = toMove(&sc.move), .eq = points(sc.equity) });
    } else {
        var plays: std.ArrayList(mv.Move) = .empty;
        defer plays.deinit(gpa);
        try movegen.generate(gpa, &layout.standard, &board, rack, &plays);
        for (plays.items) |*m| {
            var left = rack;
            for (m.line()) |sq| if (sq != tiles.empty) {
                left[tiles.kindOf(sq)] -= 1;
            };
            try list.append(gpa, .{ .m = toMove(m), .eq = @as(f64, @floatFromInt(m.score)) + points(lv.value(&left)) });
        }
    }
    const in_bag = p.tilesInBag();
    if (in_bag >= exchange_limit) {
        var ex: Exchanges = .{ .gpa = gpa, .rack = rack, .lv = &lv, .list = &list, .max = @intCast(@min(in_bag, rack_size)) };
        try ex.walk(0);
    }
    try list.append(gpa, .{ .m = .pass(), .eq = equity.static_pass_penalty });
    std.mem.sort(ranked_mod.Ranked, list.items, {}, struct {
        fn before(_: void, x: ranked_mod.Ranked, y: ranked_mod.Ranked) bool {
            return equity.better(&x.m, x.eq, &y.m, y.eq);
        }
    }.before);
    return list.toOwnedSlice(gpa);
}

/// A sim's static move for the player on turn in `g`: the best tile play
/// by the OMGNums move generator or the best exchange the bag allows,
/// whichever has more equity (a play on a tie), else a pass. Equity is in
/// points.
pub fn bestTurn(gpa: Allocator, g: *const Game) Allocator.Error!emovegen.Generator.Best {
    const board = toBoard(&g.pos.board);
    const rack = toRack(&g.pos.racks[g.on_turn]);
    const in_bag = g.tilesInBag();
    const lv: leave_mod.Leave = if (in_bag <= 0) .endgame else if (g.pos.leaves) |k| .{ .klv = k } else .{ .heuristic = .{} };
    var best: movegen.Best = .init(1, lv);
    try movegen.bestMoves(gpa, &layout.standard, &board, rack, &best);
    var out: emovegen.Generator.Best = .{ .move = .pass(), .equity = equity.static_pass_penalty };
    var found = false;
    if (best.n > 0) {
        out = .{ .move = toMove(&best.items[0].move), .equity = points(best.items[0].equity) };
        found = true;
    }
    if (in_bag >= exchange_limit) {
        const keep = autoplay.bestKeep(&lv, &rack, @intCast(@min(in_bag, rack_size)));
        const eq = points(keep.equity);
        if (!found or eq > out.equity) {
            var m: move_mod.Move = .{ .kind = .exchange };
            for (rack, keep.keep, 0..) |have, kept, kind| for (0..have - kept) |_| {
                m.tiles[m.len] = @intCast(kind);
                m.len += 1;
            };
            m.tiles_played = m.len;
            out = .{ .move = m, .equity = eq };
        }
    }
    return out;
}

/// Every exchange of 1 to `max` tiles, each set of tiles once, valued by
/// what it keeps.
const Exchanges = struct {
    gpa: Allocator,
    rack: tiles.Rack,
    lv: *const leave_mod.Leave,
    list: *std.ArrayList(ranked_mod.Ranked),
    max: u8,
    thrown: tiles.Rack = @splat(0),
    n: u8 = 0,

    fn walk(self: *Exchanges, k: usize) Allocator.Error!void {
        if (k == tiles.num_kinds) {
            if (self.n == 0) return;
            var m: move_mod.Move = .{ .kind = .exchange, .len = self.n, .tiles_played = self.n };
            var i: usize = 0;
            for (self.thrown, 0..) |c, kind| for (0..c) |_| {
                m.tiles[i] = @intCast(kind);
                i += 1;
            };
            var kept = self.rack;
            for (&kept, self.thrown) |*x, t| x.* -= t;
            return self.list.append(self.gpa, .{ .m = m, .eq = points(self.lv.value(&kept)) });
        }
        const top = @min(self.rack[k], self.max - self.n);
        for (0..top + 1) |c| {
            self.thrown[k] = @intCast(c);
            self.n += @intCast(c);
            try self.walk(k + 1);
            self.n -= @intCast(c);
        }
        self.thrown[k] = 0;
    }
};

const testing = std.testing;

test "squares and letters convert both ways" {
    try testing.expectEqual(tiles.empty, square(0));
    const cases = [_]tiles.Square{
        tiles.number(5),
        tiles.number(13) | tiles.from_blank,
        tiles.plus | tiles.from_choice,
        tiles.divide | tiles.from_choice,
        tiles.equals,
        tiles.times | tiles.from_blank,
    };
    for (cases) |sq| try testing.expectEqual(sq, square(letter(sq)));
    try testing.expectEqual(first_choice_face + 3, letter(tiles.divide | tiles.from_choice));
    try testing.expectEqual(etiles.blank(tiles.number(13)), letter(tiles.number(13) | tiles.from_blank));
}

test "the choice tiles' letters come from the choice tiles in the distribution" {
    const gpa = testing.allocator;
    const testdata = @import("../testing/testdata.zig");
    const bytes = try testdata.loadFile("letterdistributions/omgnums");
    defer gpa.free(bytes);
    var ld: etiles.LetterDistribution = try .parse(gpa, "omgnums", bytes);
    defer ld.deinit(gpa);
    try testing.expectEqual(num_letters, ld.size);
    for (0..4) |i| {
        const l: MachineLetter = first_choice_face + @as(MachineLetter, @intCast(i));
        const want = if (i < 2) tiles.plus_minus else tiles.times_divide;
        try testing.expectEqual(want, ld.rackLetter(l));
        try testing.expectEqual(1, ld.score(l));
    }
}

test "a play converts to an engine move that leaves the same rack" {
    const gpa = testing.allocator;
    var b: mv.Board = mv.empty_board;
    try mv.place(&b, .across, 7, 5, "3~+4=7");
    const rack = try tiles.parseRack("1~+2=3?[13]");
    var plays: std.ArrayList(mv.Move) = .empty;
    defer plays.deinit(gpa);
    try movegen.generate(gpa, &layout.standard, &b, rack, &plays);
    try testing.expect(plays.items.len > 0);
    const testdata = @import("../testing/testdata.zig");
    const bytes = try testdata.loadFile("letterdistributions/omgnums");
    defer gpa.free(bytes);
    var ld: etiles.LetterDistribution = try .parse(gpa, "omgnums", bytes);
    defer ld.deinit(gpa);
    const er = fromRack(&rack);
    for (plays.items) |*p| {
        var left = rack;
        var after = b;
        mv.apply(p, &after, &left);
        const em = toMove(p);
        try testing.expectEqual(fromRack(&left), em.leave(&er, &ld));
    }
}

test "an OMGNums position: its best plays, played, and the CGP written back" {
    const testdata = @import("../testing/testdata.zig");
    const cgp_mod = @import("../board/cgp.zig");
    var store = testdata.store();
    defer store.deinit();
    var p = try testdata.position(&store, "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 123+=?×5/4567−=÷0 0/0 0 -var omgnums");
    try testing.expect(p.omgnums);
    try testing.expectEqual(8, p.board.rules.rack_size);
    const ranked = try rankedMoves(testing.allocator, &p, 5);
    defer testing.allocator.free(ranked);
    // An eight-tile bingo on the star's row: 42 points and the 40.
    const best = ranked[0].m;
    try testing.expectEqual(8, best.tiles_played);
    try testing.expectEqual(82, best.score);
    // Its text reads back as the same move, and scores the same played.
    var buf: [64]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try best.formatOn(&p.board, p.dist, &w);
    var parsed = try move_mod.parse(w.buffered(), p.dist, p.board.dim);
    try parsed.resolveOn(&p.board);
    try testing.expect(parsed.move.same(&best));
    try testing.expectEqual(82, p.playMove(&parsed, null).?);
    // The board as CGP rows: a digit and a blank on a bracketed tile in
    // brackets, so that they read back as tiles.
    var rows_buf: [512]u8 = undefined;
    var rw: std.Io.Writer = .fixed(&rows_buf);
    try cgp_mod.writeFields(&p.board, p.dist, p.racks, p.scores, 0, &rw);
    // A row with a 5, a blank as 13, a blank as 5 and 12 empty squares.
    var row: [15]MachineLetter = undefined;
    try testing.expectEqual(15, try cgp_mod.decodeRow("[5]?[13][?5]12", p.dist, &row));
    try testing.expectEqualSlices(MachineLetter, &.{ tiles.number(5), etiles.blank(tiles.number(13)), etiles.blank(tiles.number(5)) }, row[0..3]);
    try rw.writeAll(" -var omgnums");
    const again = try testdata.position(&store, rw.buffered());
    try testing.expectEqualSlices(MachineLetter, &p.board.squares, &again.board.squares);
}

test "a sim's static move: the best play, or an exchange when it's better" {
    const testdata = @import("../testing/testdata.zig");
    var store = testdata.store();
    defer store.deinit();
    const seed: [32]u8 = @splat(7);
    // An empty board: the best play is the bingo rankedMoves finds.
    const p = try testdata.position(&store, "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 123+=?×5/4567−=÷0 0/0 0 -var omgnums");
    var g = try Game.fromPosition(&p, seed);
    const turn = try bestTurn(testing.allocator, &g);
    try testing.expectEqual(.play, turn.move.kind);
    try testing.expectEqual(82, turn.move.score);
    // Big numbers and no symbol but two =: a play such as 5=5 keeps the
    // big numbers, and throwing them back is better.
    const q = try testdata.position(&store, "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 55[10][11][14][16]==/ 0/0 0 -var omgnums");
    g = try Game.fromPosition(&q, seed);
    const ex = try bestTurn(testing.allocator, &g);
    try testing.expectEqual(.exchange, ex.move.kind);
    // An eight-tile game deals eight.
    const started: Game = .start(&q, seed, false);
    try testing.expectEqual(8, started.pos.racks[0].num_tiles);
    try testing.expectEqual(8, started.pos.racks[1].num_tiles);
    try testing.expectEqual(84, started.tilesInBag());
}
