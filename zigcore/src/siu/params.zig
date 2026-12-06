//! What the commands share: their parameters (Params), errors, moves read
//! from text, and the writers of tiles and moves.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const tiles = @import("../data/tiles.zig");
const board_mod = @import("../board/board.zig");
const move_mod = @import("../board/move.zig");
const Position = @import("../board/position.zig").Position;
const movegen = @import("../movegen/movegen.zig");
const Move = @import("../board/move.zig").Move;
const ranked_mod = @import("../game/ranked.zig");
const sim_mod = @import("../montecarlo/sim.zig");
const peg = @import("../preendgame/peg.zig");

/// Writes `info string error <code>[ <detail>]`.
pub fn fail(out: *Writer, code: []const u8, detail: []const u8) Writer.Error!void {
    try out.print("info string error {s}", .{code});
    if (detail.len > 0) try out.print(" {s}", .{detail});
    try out.writeAll("\n");
}

/// fail, for a parser that returns null once it has written the error.
pub fn failNull(comptime T: type, out: *Writer, code: []const u8, detail: []const u8) Writer.Error!?T {
    try fail(out, code, detail);
    return null;
}

/// The parameters of spec section 6, by what follows them.
const Arity = enum { value, flag, moves };

pub fn specParam(key: []const u8) ?Arity {
    const valued = [_][]const u8{ "depth", "iterations", "candidates", "top", "movetime", "stopcondition", "seed", "threads" };
    const flags = [_][]const u8{ "firstwin", "useinference" };
    for (valued) |v| if (std.mem.eql(u8, key, v)) return .value;
    for (flags) |f| if (std.mem.eql(u8, key, f)) return .flag;
    if (std.mem.eql(u8, key, "only") or std.mem.eql(u8, key, "also")) return .moves;
    return null;
}

/// A token that reads as a move: moves have a `.`, or are `pass`.
pub fn isMoveToken(t: []const u8) bool {
    return std.mem.eql(u8, t, "pass") or std.mem.indexOfScalar(u8, t, '.') != null;
}

/// A go's parameters.
pub const Params = struct {
    it: std.mem.TokenIterator(u8, .any),

    pub fn init(args: []const u8) Params {
        return .{ .it = std.mem.tokenizeAny(u8, args, " \t\r") };
    }

    /// The next token as an integer in [min, max], or null.
    pub fn int(self: *Params, comptime T: type, min: T, max: T) Writer.Error!?T {
        const v = self.it.next() orelse return null;
        const n = std.fmt.parseInt(T, v, 10) catch return null;
        if (n < min or n > max) return null;
        return n;
    }

    /// The next token as a number in [min, max], or null.
    pub fn float(self: *Params, min: f64, max: f64) ?f64 {
        const v = self.it.next() orelse return null;
        const x = std.fmt.parseFloat(f64, v) catch return null;
        if (!(x >= min and x <= max)) return null;
        return x;
    }

    /// The moves that follow a move-list parameter.
    pub fn moves(self: *Params, gpa: Allocator, list: *std.ArrayList([]const u8)) Allocator.Error!void {
        while (self.it.peek()) |t| {
            if (!isMoveToken(t)) break;
            try list.append(gpa, self.it.next().?);
        }
    }

    /// A parameter of the spec the mode doesn't use: says so and skips its
    /// value. False for a parameter the engine doesn't know.
    pub fn ignore(self: *Params, key: []const u8, out: *Writer) Writer.Error!bool {
        const arity = specParam(key) orelse return false;
        try out.print("info string ignored {s}\n", .{key});
        switch (arity) {
            .value => _ = self.it.next(),
            .flag => {},
            .moves => while (self.it.peek()) |t| {
                if (!isMoveToken(t)) break;
                _ = self.it.next();
            },
        }
        return true;
    }
};

/// `stopcondition`'s %: 90, 95, 98, 99 or 99.9 (999 to the sim).
pub fn stopCondition(v: []const u8) ?u32 {
    if (std.mem.eql(u8, v, "99.9")) return 999;
    const n = std.fmt.parseInt(u32, v, 10) catch return null;
    if (n > 1000 or sim_mod.stopDelta(n) == null) return null;
    return n;
}

/// Moves written one after another along a line of play, each on the
/// board the moves before it made.
pub const Line = struct {
    board: board_mod.Board,
    ld: *const tiles.LetterDistribution,

    pub fn write(self: *Line, m: *const Move, out: *Writer) Writer.Error!void {
        try m.formatOn(&self.board, self.ld, out);
        m.placeOn(&self.board);
    }
};

/// The move `text` (SIU notation, through tiles marked or not) read on
/// `b`, exchange tiles in order; null if it doesn't read.
pub fn moveOn(b: *const board_mod.Board, ld: *const tiles.LetterDistribution, text: []const u8) ?Move {
    var parsed = move_mod.parse(text, ld, b.dim) catch return null;
    parsed.resolveOn(b) catch return null;
    if (parsed.phony or parsed.tiles_unknown) return null;
    var m = parsed.move;
    if (m.kind == .exchange) std.mem.sort(tiles.MachineLetter, m.tiles[0..m.len], {}, std.sort.asc(tiles.MachineLetter));
    return m;
}

pub fn writeLetters(mls: []const tiles.MachineLetter, ld: *const tiles.LetterDistribution, out: *Writer) Writer.Error!void {
    if (mls.len == 0) return out.writeAll("-");
    for (mls) |ml| try out.writeAll(ld.letter(ml, false));
}

/// A rack's tiles, `-` for none.
pub fn writeRack(r: tiles.Rack, ld: *const tiles.LetterDistribution, out: *Writer) Writer.Error!void {
    var buf: [tiles.max_alphabet_size * 8]tiles.MachineLetter = undefined;
    const n = r.tiles(&buf);
    return writeLetters(buf[0..n], ld, out);
}

pub fn writeDraw(d: peg.Draw, ld: *const tiles.LetterDistribution, out: *Writer) Writer.Error!void {
    return writeLetters(d.slice(), ld, out);
}

/// The turn number a position's seeds use: 1 for one reached by a last
/// move (the CGP's lm, or `position ... moves`), as a game of one move from
/// the position before it counts its turns, otherwise 0.
pub fn positionTurn(p: *const Position) u64 {
    return if (p.last_move != null) 1 else 0;
}

pub const Ranked = ranked_mod.Ranked;
pub const rankedMoves = ranked_mod.rankedMoves;

pub fn isAlso(also: []const Move, m: *const Move) bool {
    for (also) |*a| {
        if (peg.sameMove(a, m)) return true;
    }
    return false;
}

/// The move `text` names, for `only` and `also`: the move actually played,
/// which need not be in the engine's list of moves. One in `ranked` is
/// taken from it; a pass is always legal; any other tile play is taken if
/// it can be placed (placedPlay), a phony included, so that a play that
/// stood can be annotated. Null for anything else.
pub fn findMove(p: *const Position, ranked: []const Ranked, text: []const u8) ?Move {
    var parsed = move_mod.parse(text, p.dist, p.board.dim) catch return null;
    parsed.resolveOn(&p.board) catch return null;
    if (parsed.phony or parsed.tiles_unknown) return null;
    var want = parsed.move;
    // Exchanges are generated with their tiles in order.
    if (want.kind == .exchange) std.mem.sort(tiles.MachineLetter, want.tiles[0..want.len], {}, std.sort.asc(tiles.MachineLetter));
    for (ranked) |*r| {
        if (peg.sameMove(&r.m, &want)) return r.m;
    }
    return switch (want.kind) {
        .pass => Move.pass(),
        .play => placedPlay(p, want),
        .exchange => null,
    };
}

/// `m` (its tiles resolved on the board) with its score if the player on
/// turn can place it: its tiles on the rack, on empty squares, joined to
/// the tiles on the board (through one, or beside one; on an empty board
/// over the centre square). The words it forms are not checked: the
/// engine's own list holds every valid play but those it leaves out by
/// symmetry (a vertical opening) or for size (WordSmog's best), so a move
/// found only here is one of those or a phony.
pub fn placedPlay(p: *const Position, m_in: Move) ?Move {
    var m = m_in;
    const b = &p.board;
    var rack = p.racks[0];
    var joined = false;
    var placed: u32 = 0;
    const centre = b.dim / 2;
    for (m.tileSlice(), 0..) |ml, i| {
        const r = m.row + if (m.vertical) i else 0;
        const c = m.col + if (m.vertical) 0 else i;
        if (ml == 0) {
            joined = true;
            continue;
        }
        if (b.hasLetter(r, c)) return null;
        const from_rack = tiles.intrinsicIndex(ml);
        if (rack.counts[from_rack] == 0) return null;
        rack.take(from_rack);
        if ((r > 0 and b.hasLetter(r - 1, c)) or (r + 1 < b.dim and b.hasLetter(r + 1, c)) or
            (c > 0 and b.hasLetter(r, c - 1)) or (c + 1 < b.dim and b.hasLetter(r, c + 1))) joined = true;
        if (b.tiles_played == 0 and r == centre and c == centre) joined = true;
        placed += 1;
    }
    if (placed == 0 or !joined) return null;
    m.tiles_played = @intCast(placed);
    m.score = m.scoreOn(b, p.dist);
    return m;
}

/// Writes "TooManyTiles" as "too-many-tiles", for error tokens.
pub fn writeKebab(out: *Writer, name: []const u8) Writer.Error!void {
    for (name, 0..) |ch, i| {
        if (std.ascii.isUpper(ch)) {
            if (i > 0) try out.writeByte('-');
            try out.writeByte(std.ascii.toLower(ch));
        } else try out.writeByte(ch);
    }
}

pub fn parseRack(ld: *const tiles.LetterDistribution, text: []const u8) ?tiles.Rack {
    var mls: [movegen.rack_tile_limit]tiles.MachineLetter = undefined;
    const n = ld.toMachineLetters(text, &mls) catch return null;
    return .fromLetters(mls[0..n]);
}
