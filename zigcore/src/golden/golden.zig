//! Macondo's own answers, kept from when its Go engine was the reference:
//! the engine is checked against them through SIU, as Macondo's cross-checks
//! checked it against the Go engine. testdata/README.md has the formats and
//! how each file was made. Tests whose data files (lexica) are missing are
//! skipped.

const std = @import("std");
const testing = std.testing;
const Writer = std.Io.Writer;
const Sha256 = std.crypto.hash.sha2.Sha256;
const siu = @import("../siu.zig");
const testdata = @import("../testing/testdata.zig");

/// An engine in this process, its output kept.
const Harness = struct {
    out: Writer.Allocating,
    engine: siu.Engine,

    fn init(self: *Harness) !void {
        const build_options = @import("build_options");
        self.out = .init(testing.allocator);
        self.engine = try siu.Engine.init(testing.allocator, testing.io, "0.0.0", testdata.file_source, &self.out.writer);
        var buf: [256]u8 = undefined;
        _ = try self.engine.handle(try std.fmt.bufPrint(&buf, "setoption name DataPath value {s}", .{build_options.data_path}));
    }

    fn deinit(self: *Harness) void {
        self.engine.deinit();
        self.out.deinit();
    }

    /// Sends a command and returns what the engine wrote for it, a search
    /// waited for.
    fn run(self: *Harness, line: []const u8) ![]const u8 {
        self.out.clearRetainingCapacity();
        _ = try self.engine.handle(line);
        // A search that runs in the background (an endgame), to its end.
        self.engine.waitSearch();
        return self.out.written();
    }
};

/// The lines of an engine's output that count: no provenance, word map or
/// progress lines.
fn nextLine(it: *std.mem.SplitIterator(u8, .scalar)) ?[]const u8 {
    while (it.next()) |l| {
        if (l.len == 0) continue;
        if (std.mem.startsWith(u8, l, "info time ")) continue;
        if (std.mem.startsWith(u8, l, "info string provenance ")) continue;
        if (std.mem.startsWith(u8, l, "info string wordmap ")) continue;
        return l;
    }
    return null;
}

/// The SHA-256 of the lines joined by newlines, in hex.
fn hashLines(lines: []const []const u8) [64]u8 {
    var h = Sha256.init(.{});
    for (lines, 0..) |l, i| {
        if (i > 0) h.update("\n");
        h.update(l);
    }
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

fn lessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

/// Lines built for hashing, freed together.
const Lines = struct {
    arena: std.heap.ArenaAllocator,
    list: std.ArrayList([]const u8) = .empty,

    fn init() Lines {
        return .{ .arena = .init(testing.allocator) };
    }

    fn deinit(self: *Lines) void {
        self.arena.deinit();
    }

    fn add(self: *Lines, comptime fmt: []const u8, args: anytype) !void {
        const a = self.arena.allocator();
        try self.list.append(a, try std.fmt.allocPrint(a, fmt, args));
    }
};

/// A move in the goldens' notation: SIU's, but each tile played through
/// written as a dot (`8G.S(CAT)TER` is `8G.S...TER`, a bracketed tile one
/// dot), as Macondo's Go engine wrote it. The engine reads both.
fn dotted(buf: []u8, mv: []const u8) ![]const u8 {
    var w: Writer = .fixed(buf);
    var depth: usize = 0;
    var bracket = false;
    for (mv) |c| {
        switch (c) {
            '(' => depth += 1,
            ')' => depth -= 1,
            else => if (depth == 0) {
                try w.writeByte(c);
            } else if (c == '[') {
                bracket = true;
            } else if (c == ']') {
                bracket = false;
                try w.writeByte('.');
            } else if (!bracket and (c & 0xc0) != 0x80) {
                // One dot a letter: a UTF-8 letter's continuation bytes
                // add none.
                try w.writeByte('.');
            },
        }
    }
    return w.buffered();
}

test dotted {
    var buf: [64]u8 = undefined;
    try testing.expectEqualStrings("8G.S...TER", try dotted(&buf, "8G.S(CAT)TER"));
    try testing.expectEqualStrings("H1...A..", try dotted(&buf, "H1.([CH]A)A(Ñ[LL])"));
    try testing.expectEqualStrings("ex.AB", try dotted(&buf, "ex.AB"));
}

fn field(fields: *std.mem.TokenIterator(u8, .scalar)) ![]const u8 {
    return fields.next() orelse error.BadGolden;
}

/// Checks one positions-*.txt file: each position's moves, the generator's
/// raw order, the best move, the board's cross-sets and leave values.
fn checkPositions(file: []const u8) !void {
    var h: Harness = undefined;
    try h.init();
    defer h.deinit();

    var label: []const u8 = "";
    var positions: usize = 0;
    var file_lines = std.mem.splitScalar(u8, file, '\n');
    while (file_lines.next()) |gl| {
        if (gl.len == 0 or gl[0] == '#') continue;
        var f = std.mem.tokenizeScalar(u8, gl, ' ');
        const kind = try field(&f);
        const rest = f.rest();
        if (std.mem.eql(u8, kind, "case")) {
            _ = try field(&f);
            _ = try field(&f);
            _ = try field(&f);
            const peg = std.mem.eql(u8, try field(&f), "true");
            _ = try h.run(if (peg)
                "setoption name PreEndgameTable value quackle_preendgame.json"
            else
                "setoption name PreEndgameTable value <empty>");
        } else if (std.mem.eql(u8, kind, "position")) {
            label = rest;
            var buf: [512]u8 = undefined;
            const out = try h.run(try std.fmt.bufPrint(&buf, "position cgp {s}", .{rest}));
            if (std.mem.indexOf(u8, out, "data-not-found") != null) return error.SkipZigTest;
            if (std.mem.indexOf(u8, out, "info string error") != null) {
                std.debug.print("{s}\n{s}", .{ label, out });
                return error.BadPosition;
            }
            positions += 1;
        } else if (std.mem.eql(u8, kind, "moves")) {
            const want_n = try std.fmt.parseInt(usize, try field(&f), 10);
            const want_hash = try field(&f);
            var got: Lines = .init();
            defer got.deinit();
            var it = std.mem.splitScalar(u8, try h.run("gen"), '\n');
            while (nextLine(&it)) |l| {
                var m = std.mem.tokenizeScalar(u8, l, ' ');
                const first = try field(&m);
                if (std.mem.eql(u8, first, "genok")) break;
                var mv_buf: [128]u8 = undefined;
                const mv = try dotted(&mv_buf, try field(&m));
                _ = try field(&m);
                const score = try field(&m);
                _ = try field(&m);
                const eq = try std.fmt.parseFloat(f64, try field(&m));
                try got.add("{s} {s} {x:0>16}", .{ mv, score, @as(u64, @bitCast(eq)) });
            }
            std.mem.sort([]const u8, got.list.items, {}, lessThan);
            const hash = hashLines(got.list.items);
            if (got.list.items.len != want_n or !std.mem.eql(u8, &hash, want_hash)) {
                std.debug.print("{s}\nmoves: {d} {s}, golden {d} {s}\n", .{ label, got.list.items.len, hash, want_n, want_hash });
                return error.MovesDiffer;
            }
        } else if (std.mem.eql(u8, kind, "raw")) {
            const want_n = try std.fmt.parseInt(usize, try field(&f), 10);
            const want_hash = try field(&f);
            var got: Lines = .init();
            defer got.deinit();
            var it = std.mem.splitScalar(u8, try h.run("gen raw"), '\n');
            while (nextLine(&it)) |l| {
                var m = std.mem.tokenizeScalar(u8, l, ' ');
                if (std.mem.eql(u8, try field(&m), "genok")) break;
                var mv_buf: [128]u8 = undefined;
                const mv = try dotted(&mv_buf, try field(&m));
                _ = try field(&m);
                try got.add("{s} {s}", .{ mv, try field(&m) });
            }
            const hash = hashLines(got.list.items);
            if (got.list.items.len != want_n or !std.mem.eql(u8, &hash, want_hash)) {
                std.debug.print("{s}\nraw: {d} {s}, golden {d} {s}\n", .{ label, got.list.items.len, hash, want_n, want_hash });
                return error.RawOrderDiffers;
            }
        } else if (std.mem.eql(u8, kind, "best")) {
            const want_score = try field(&f);
            const want_eq = try field(&f);
            const tied = try field(&f);
            var it = std.mem.splitScalar(u8, try h.run("go gen"), '\n');
            const info = nextLine(&it) orelse return error.NoBestMove;
            // info gen move <m> score <s> eq <e> leave <l>
            var m = std.mem.tokenizeScalar(u8, info, ' ');
            for (0..3) |_| _ = try field(&m);
            var mv_buf: [128]u8 = undefined;
            const mv = try dotted(&mv_buf, try field(&m));
            _ = try field(&m);
            const score = try field(&m);
            _ = try field(&m);
            const eq = try std.fmt.parseFloat(f64, try field(&m));
            var eq_buf: [16]u8 = undefined;
            const eq_hex = try std.fmt.bufPrint(&eq_buf, "{x:0>16}", .{@as(u64, @bitCast(eq))});
            var in_tied = false;
            var ti = std.mem.splitScalar(u8, tied, ',');
            while (ti.next()) |t| in_tied = in_tied or std.mem.eql(u8, t, mv);
            if (!std.mem.eql(u8, score, want_score) or !std.mem.eql(u8, eq_hex, want_eq) or !in_tied) {
                std.debug.print("{s}\nbest: {s}, golden {s}\n", .{ label, info, gl });
                return error.BestMoveDiffers;
            }
        } else if (std.mem.eql(u8, kind, "board")) {
            const want_hash = try field(&f);
            var got: Lines = .init();
            defer got.deinit();
            var it = std.mem.splitScalar(u8, try h.run("crosssets"), '\n');
            while (nextLine(&it)) |l| {
                if (std.mem.eql(u8, l, "crosssetsok")) break;
                try got.add("{s}", .{l});
            }
            std.mem.sort([]const u8, got.list.items, {}, lessThan);
            const hash = hashLines(got.list.items);
            if (!std.mem.eql(u8, &hash, want_hash)) {
                std.debug.print("{s}\nboard: {s}, golden {s}\n", .{ label, hash, want_hash });
                return error.BoardDiffers;
            }
        } else if (std.mem.eql(u8, kind, "leave")) {
            const tiles = try field(&f);
            const want_bits = try field(&f);
            var buf: [64]u8 = undefined;
            const cmd = try std.fmt.bufPrint(&buf, "leave {s}", .{if (std.mem.eql(u8, tiles, "-")) "" else tiles});
            var it = std.mem.splitScalar(u8, try h.run(cmd), '\n');
            const l = nextLine(&it) orelse return error.NoLeave;
            const v = try std.fmt.parseFloat(f32, std.mem.trimStart(u8, l, "leave "));
            var bits_buf: [8]u8 = undefined;
            const bits = try std.fmt.bufPrint(&bits_buf, "{x:0>8}", .{@as(u32, @bitCast(v))});
            if (!std.mem.eql(u8, bits, want_bits)) {
                std.debug.print("{s}\nleave {s}: {s} ({s}), golden {s}\n", .{ label, tiles, l, bits, want_bits });
                return error.LeaveDiffers;
            }
        } else return error.BadGolden;
    }
    if (positions == 0) return error.BadGolden;
}

test "positions: NWL20" {
    try checkPositions(@embedFile("testdata/positions-nwl20-crosswordgame.txt"));
}
test "positions: NWL23" {
    try checkPositions(@embedFile("testdata/positions-nwl23-crosswordgame.txt"));
}
test "positions: CSW24" {
    try checkPositions(@embedFile("testdata/positions-csw24-crosswordgame.txt"));
}
test "positions: CSW24 on the 21x21 board" {
    try checkPositions(@embedFile("testdata/positions-csw24-supercrosswordgame.txt"));
}
test "positions: OSPS49 (Polish)" {
    try checkPositions(@embedFile("testdata/positions-osps49-crosswordgame.txt"));
}
test "positions: FRA20 (French)" {
    try checkPositions(@embedFile("testdata/positions-fra20-crosswordgame.txt"));
}
test "positions: RD29 (German)" {
    try checkPositions(@embedFile("testdata/positions-rd29-crosswordgame.txt"));
}
test "positions: FILE2017 (Spanish)" {
    try checkPositions(@embedFile("testdata/positions-file2017-crosswordgame.txt"));
}
test "positions: NSWL20 (NWL23's leaves)" {
    try checkPositions(@embedFile("testdata/positions-nswl20-crosswordgame.txt"));
}
test "positions: NWL18 with a pre-endgame table" {
    try checkPositions(@embedFile("testdata/positions-nwl18-crosswordgame-peg.txt"));
}
test "positions: WordSmog, NWL23" {
    try checkPositions(@embedFile("testdata/wordsmog-nwl23.txt"));
}
test "positions: WordSmog, CSW21" {
    try checkPositions(@embedFile("testdata/wordsmog-csw21.txt"));
}

/// The options under which the engine's endgame values at a depth are the
/// Go engine's (its playouts past the depth, no proofs it lacked).
const go_endgame = "noforcedpass nosureout noprecisepure goplayout";

/// Checks endgames.txt: each endgame's value at a depth, and the values of
/// the three best moves and one move given.
fn checkEndgames(file: []const u8) !void {
    var h: Harness = undefined;
    try h.init();
    defer h.deinit();
    var label: []const u8 = "";
    var checked: usize = 0;
    var file_lines = std.mem.splitScalar(u8, file, '\n');
    while (file_lines.next()) |gl| {
        if (gl.len == 0 or gl[0] == '#') continue;
        var f = std.mem.tokenizeScalar(u8, gl, ' ');
        const kind = try field(&f);
        var buf: [768]u8 = undefined;
        if (std.mem.eql(u8, kind, "case")) {
            continue;
        } else if (std.mem.eql(u8, kind, "position")) {
            label = f.rest();
            const out = try h.run(try std.fmt.bufPrint(&buf, "position cgp {s}", .{label}));
            if (std.mem.indexOf(u8, out, "data-not-found") != null) return error.SkipZigTest;
            if (std.mem.indexOf(u8, out, "info string error") != null) {
                std.debug.print("{s}\n{s}", .{ label, out });
                return error.BadPosition;
            }
        } else if (std.mem.eql(u8, kind, "endgame")) {
            const plies = try field(&f);
            const want = try field(&f);
            const out = try h.run(try std.fmt.bufPrint(&buf, "go endgame depth {s} {s}", .{ plies, go_endgame }));
            // The last `info endgame depth <d> ... spread <v> ...` line.
            var value: []const u8 = "";
            var it = std.mem.splitScalar(u8, out, '\n');
            while (nextLine(&it)) |l| {
                if (!std.mem.startsWith(u8, l, "info endgame depth ")) continue;
                var m = std.mem.tokenizeScalar(u8, l, ' ');
                for (0..7) |_| _ = try field(&m);
                value = try field(&m);
            }
            if (!std.mem.eql(u8, value, want)) {
                std.debug.print("{s}\n{s} plies: value {s}, golden {s}\n{s}", .{ label, plies, value, want, out });
                return error.EndgameValueDiffers;
            }
            checked += 1;
        } else if (std.mem.eql(u8, kind, "top")) {
            const plies = try field(&f);
            const also = try field(&f);
            const want = try field(&f);
            const out = try h.run(try std.fmt.bufPrint(&buf, "go endgame depth {s} top 3 also {s} {s}", .{ plies, also, go_endgame }));
            // `info endgame rank <r> depth <d> move <m> spread <v> ...`,
            // one line a move, in order.
            var got: std.ArrayList(u8) = .empty;
            defer got.deinit(testing.allocator);
            var it = std.mem.splitScalar(u8, out, '\n');
            while (nextLine(&it)) |l| {
                if (!std.mem.startsWith(u8, l, "info endgame rank ")) continue;
                var m = std.mem.tokenizeScalar(u8, l, ' ');
                for (0..9) |_| _ = try field(&m);
                if (got.items.len > 0) try got.append(testing.allocator, ',');
                try got.appendSlice(testing.allocator, try field(&m));
            }
            if (!std.mem.eql(u8, got.items, want)) {
                std.debug.print("{s}\ntop 3 also {s} at {s} plies: {s}, golden {s}\n{s}", .{ label, also, plies, got.items, want, out });
                return error.EndgameValuesDiffer;
            }
            checked += 1;
        } else return error.BadGolden;
    }
    if (checked == 0) return error.BadGolden;
}

test "endgames" {
    try checkEndgames(@embedFile("testdata/endgames.txt"));
}

/// Checks filters.txt: each filtering bot's chance of taking each move of
/// a position, through `go gen <options> softmax 1e9 ... trace 1`. A
/// softmax looks at every move and its trace says each one's chance (all
/// but those of chance 0); so high a temperature leaves no move's weight
/// at nothing.
fn checkFilters(file: []const u8) !void {
    var h: Harness = undefined;
    try h.init();
    defer h.deinit();
    var label: []const u8 = "";
    var checked: usize = 0;
    var file_lines = std.mem.splitScalar(u8, file, '\n');
    while (file_lines.next()) |gl| {
        if (gl.len == 0 or gl[0] == '#') continue;
        var f = std.mem.tokenizeScalar(u8, gl, ' ');
        const kind = try field(&f);
        var buf: [768]u8 = undefined;
        if (std.mem.eql(u8, kind, "case")) {
            continue;
        } else if (std.mem.eql(u8, kind, "position")) {
            label = f.rest();
            const out = try h.run(try std.fmt.bufPrint(&buf, "position cgp {s}", .{label}));
            if (std.mem.indexOf(u8, out, "data-not-found") != null) return error.SkipZigTest;
            if (std.mem.indexOf(u8, out, "info string error") != null) {
                std.debug.print("{s}\n{s}", .{ label, out });
                return error.BadPosition;
            }
        } else if (std.mem.eql(u8, kind, "filter")) {
            const code = try field(&f);
            const want_n = try std.fmt.parseInt(usize, try field(&f), 10);
            const want_hash = try field(&f);
            const opts = f.rest();
            const out = try h.run(try std.fmt.bufPrint(&buf, "go gen {s} softmax 1e9 seed 1 trace 1", .{opts}));
            if (std.mem.indexOf(u8, out, "data-not-found") != null) return error.SkipZigTest;
            var got: Lines = .init();
            defer got.deinit();
            var it = std.mem.splitScalar(u8, out, '\n');
            while (nextLine(&it)) |l| {
                // info filter move <m> eq <e> chance <c> roll ...
                if (!std.mem.startsWith(u8, l, "info filter move ")) continue;
                var m = std.mem.tokenizeScalar(u8, l, ' ');
                for (0..3) |_| _ = try field(&m);
                var mv_buf: [128]u8 = undefined;
                const mv = try dotted(&mv_buf, try field(&m));
                for (0..3) |_| _ = try field(&m);
                const c = try std.fmt.parseFloat(f64, try field(&m));
                // To 1e-9, as the golden has them.
                try got.add("{s} {d}", .{ mv, @as(i64, @intFromFloat(@round(c * 1e9))) });
            }
            std.mem.sort([]const u8, got.list.items, {}, lessThan);
            const hash = hashLines(got.list.items);
            if (got.list.items.len != want_n or !std.mem.eql(u8, &hash, want_hash)) {
                std.debug.print("{s}\n{s} ({s}): {d} moves {s}, golden {d} {s}\n", .{ label, code, opts, got.list.items.len, hash, want_n, want_hash });
                return error.FilterChancesDiffer;
            }
            checked += 1;
        } else return error.BadGolden;
    }
    if (checked == 0) return error.BadGolden;
}

test "filtering bots' chances" {
    try checkFilters(@embedFile("testdata/filters.txt"));
}

/// Checks mlvec.txt: the value net's features of sampled candidates, the
/// engine's `mlvec` lines hashed.
fn checkMLVectors(file: []const u8) !void {
    var h: Harness = undefined;
    try h.init();
    defer h.deinit();
    var label: []const u8 = "";
    var checked: usize = 0;
    var file_lines = std.mem.splitScalar(u8, file, '\n');
    while (file_lines.next()) |gl| {
        if (gl.len == 0 or gl[0] == '#') continue;
        var f = std.mem.tokenizeScalar(u8, gl, ' ');
        const kind = try field(&f);
        var buf: [768]u8 = undefined;
        if (std.mem.eql(u8, kind, "case")) {
            continue;
        } else if (std.mem.eql(u8, kind, "position")) {
            label = f.rest();
            const out = try h.run(try std.fmt.bufPrint(&buf, "position cgp {s}", .{label}));
            if (std.mem.indexOf(u8, out, "data-not-found") != null) return error.SkipZigTest;
            if (std.mem.indexOf(u8, out, "info string error") != null) {
                std.debug.print("{s}\n{s}", .{ label, out });
                return error.BadPosition;
            }
        } else if (std.mem.eql(u8, kind, "mlvec")) {
            const opp_bingo = try field(&f);
            const mv = try field(&f);
            const want = try field(&f);
            const out = try h.run(try std.fmt.bufPrint(&buf, "mlvec oppbingo {s} {s}", .{ opp_bingo, mv }));
            var got: Lines = .init();
            defer got.deinit();
            var it = std.mem.splitScalar(u8, out, '\n');
            while (nextLine(&it)) |l| {
                if (std.mem.startsWith(u8, l, "mlvecok")) break;
                try got.add("{s}", .{l});
            }
            const hash = hashLines(got.list.items);
            if (!std.mem.eql(u8, &hash, want)) {
                std.debug.print("{s}\n{s}: features hash {s}, golden {s}\n{s}", .{ label, mv, hash, want, out });
                return error.FeaturesDiffer;
            }
            checked += 1;
        } else return error.BadGolden;
    }
    if (checked == 0) return error.BadGolden;
}

test "value-net features" {
    try checkMLVectors(@embedFile("testdata/mlvec.txt"));
}
