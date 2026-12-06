//! The SIU tests' engine (TestEngine) and the check that `info` lines
//! have SIU's shape.

const std = @import("std");
const Writer = std.Io.Writer;

const Engine = @import("engine.zig").Engine;

// Tests ----------------------------------------------------------------------

const testing = std.testing;

/// Runs `lines` through a fresh engine and returns everything it wrote.
pub fn transcript(lines: []const []const u8) ![]u8 {
    var out: Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    var engine = try Engine.init(testing.allocator, testing.io, "0.0.0", .empty, &out.writer);
    defer engine.deinit();
    for (lines) |line| {
        if (try engine.handle(line) == .quit) break;
    }
    engine.waitSearch();
    try expectInfoShapes(out.written());
    return out.toOwnedSlice();
}

/// Why an `info` line breaks SIU's shape (section 7: a kind, then key/value
/// pairs, then at most one list, `line` or `counts`), or null. `info string`
/// lines are free text; values aren't checked. As the conformance harness's
/// grammar.info_shape_problem.
pub fn infoShapeProblem(line: []const u8) ?[]const u8 {
    var it = std.mem.tokenizeScalar(u8, line, ' ');
    if (!std.mem.eql(u8, it.next() orelse return null, "info")) return null;
    const kind = it.next() orelse return null;
    if (std.mem.eql(u8, kind, "string")) return null;
    if (!isInfoKey(kind)) return "the kind is not a word";
    while (it.next()) |key| {
        if (std.mem.eql(u8, key, "line") or std.mem.eql(u8, key, "counts")) return null;
        if (!isInfoKey(key)) return "a value where a key belongs";
        if (it.next() == null) return "a key without a value";
    }
    return null;
}

fn isInfoKey(t: []const u8) bool {
    if (t.len == 0 or !std.ascii.isLower(t[0])) return false;
    for (t) |c| if (!(std.ascii.isLower(c) or std.ascii.isDigit(c) or c == '_' or c == '-')) return false;
    return true;
}

test "info lines' shape" {
    for ([_][]const u8{
        "info progress time 1000 nodes 5 nps 5 best 8D.ZA",
        "info endgame depth 4 move 1G.VIG spread 11 exact 0 line 1G.VIG | G7.B(OO)",
        "info heatmap move 8D.QI ply 1 total 10 counts 0 1 2",
        "info string anything at all",
        "bestmove 8D.ZA",
    }) |ok| try testing.expectEqual(null, infoShapeProblem(ok));
    for ([_][]const u8{
        "info time 1000 nodes 5",
        "info outcome move 8D.QI bag AB win count 3",
        "info infer leave AEIRS prob 0.12 imputed",
    }) |bad| try testing.expect(infoShapeProblem(bad) != null);
}

/// Fails the test on any `info` line in `text` that breaks SIU's shape.
fn expectInfoShapes(text: []const u8) !void {
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |l| {
        if (infoShapeProblem(l)) |why| {
            std.debug.print("{s}: {s}\n", .{ why, l });
            return error.TestUnexpectedResult;
        }
    }
}

/// An engine reading the repository's data, for the tests that search.
/// Every `info` line it writes must have SIU's shape (infoShapeProblem):
/// checked when the output is cleared (clear) and at the end (finish).
pub const TestEngine = struct {
    out: Writer.Allocating,
    engine: Engine,

    pub fn init(self: *TestEngine) !void {
        const testdata = @import("../testing/testdata.zig");
        const build_options = @import("build_options");
        self.out = .init(testing.allocator);
        self.engine = try Engine.init(testing.allocator, testing.io, "0.0.0", testdata.file_source, &self.out.writer);
        var buf: [256]u8 = undefined;
        _ = try self.engine.handle(try std.fmt.bufPrint(&buf, "setoption name DataPath value {s}", .{build_options.data_path}));
    }

    pub fn deinit(self: *TestEngine) void {
        self.engine.deinit();
        const bad = expectInfoShapes(self.out.written());
        self.out.deinit();
        bad catch @panic("an info line breaks SIU's shape");
    }

    /// Clears the output, its info lines checked first.
    pub fn clear(self: *TestEngine) !void {
        try expectInfoShapes(self.out.written());
        self.out.clearRetainingCapacity();
    }

    pub fn send(self: *TestEngine, line: []const u8) !void {
        _ = try self.engine.handle(line);
    }

    /// Everything written so far, the lines that report provenance left
    /// out.
    pub fn lines(self: *TestEngine) std.mem.SplitIterator(u8, .scalar) {
        return std.mem.splitScalar(u8, self.out.written(), '\n');
    }

    /// The next line but provenance and word map lines (whether a word map
    /// was read depends on what earlier tests loaded) and progress lines.
    pub fn nextLine(it: *std.mem.SplitIterator(u8, .scalar)) []const u8 {
        while (it.next()) |l| {
            // Progress lines come with time, so tests don't count on them.
            if (std.mem.startsWith(u8, l, "info progress ")) continue;
            if (!std.mem.startsWith(u8, l, "info string provenance ") and !std.mem.startsWith(u8, l, "info string wordmap ")) return l;
        }
        return "";
    }
};
