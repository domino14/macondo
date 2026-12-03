//! Finds assignments whose aggregate reads what it has already written.
//! `x = .{ a, b }` is built in x's place, element by element, so in
//! `p.racks = .{ p.racks[1], p.racks[0] }` the second element reads
//! racks[0] after the first replaced it, and the swap loses a rack. Copy
//! what is read first (`const racks = p.racks;`).
//!
//! An element is flagged when it reads the assigned place whole, or the
//! field or index an earlier element wrote. Nested aggregates are checked
//! only at the top level.
//!
//! Usage: aliaslint <file or directory>... (directories: their .zig files,
//! recursively). Exits 1 with a line per finding.

const std = @import("std");
const Ast = std.zig.Ast;
const Io = std.Io;

pub const Finding = struct {
    line: usize,
    column: usize,
    /// The assigned place, as written.
    place: []const u8,
};

/// Appends the findings in `source` to `out`.
pub fn check(gpa: std.mem.Allocator, source: [:0]const u8, out: *std.ArrayList(Finding)) !void {
    var tree = try Ast.parse(gpa, source, .{});
    defer tree.deinit(gpa);
    const tags = tree.tokens.items(.tag);
    for (0..tree.nodes.len) |i| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(i));
        if (tree.nodeTag(node) != .assign) continue;
        const lhs, const rhs = tree.nodeData(node).node_and_node;
        var buf: [2]Ast.Node.Index = undefined;
        var fields = false;
        const elements = if (tree.fullArrayInit(&buf, rhs)) |a|
            a.ast.elements
        else if (tree.fullStructInit(&buf, rhs)) |s| blk: {
            fields = true;
            break :blk s.ast.fields;
        } else continue;

        // The place's tokens; through a pointer (`p.*`), its fields are
        // reached as `p.f` too.
        const first = tree.firstToken(lhs);
        const last = tree.lastToken(lhs);
        const deref = tags[last] == .period_asterisk;

        for (elements, 0..) |el, k| {
            if (k == 0) continue;
            var t = tree.firstToken(el);
            const end = tree.lastToken(el);
            while (t <= end) : (t += 1) {
                // Not a field of something else (`q.racks` for `racks`).
                if (t > 0 and tags[t - 1] == .period) continue;
                var after: Ast.TokenIndex = undefined;
                if (matches(&tree, first, last + 1, t)) {
                    after = t + (last + 1 - first);
                } else if (deref and last > first and matches(&tree, first, last, t) and tags[t + last - first] == .period) {
                    after = t + (last - first);
                } else continue;
                if (readsWritten(&tree, elements[0..k], fields, after)) {
                    const loc = tree.tokenLocation(0, t);
                    try out.append(gpa, .{ .line = loc.line + 1, .column = loc.column + 1, .place = tree.getNodeSource(lhs) });
                    break;
                }
            }
        }
    }
}

/// Whether the tokens at `t` are those from `start` to `end` (exclusive).
fn matches(tree: *const Ast, start: Ast.TokenIndex, end: Ast.TokenIndex, t: Ast.TokenIndex) bool {
    const n = end - start;
    if (t + n > tree.tokens.len) return false;
    for (0..n) |j| {
        const a: Ast.TokenIndex = start + @as(u32, @intCast(j));
        const b: Ast.TokenIndex = t + @as(u32, @intCast(j));
        if (tree.tokens.items(.tag)[a] != tree.tokens.items(.tag)[b]) return false;
        if (!std.mem.eql(u8, tree.tokenSlice(a), tree.tokenSlice(b))) return false;
    }
    return true;
}

/// Whether a read of the place, followed by the token at `after`, reads
/// something `earlier` (the elements before) wrote: a field one of them
/// set, an index below theirs, or the place whole.
fn readsWritten(tree: *const Ast, earlier: []const Ast.Node.Index, fields: bool, after: Ast.TokenIndex) bool {
    const tags = tree.tokens.items(.tag);
    if (after + 1 >= tree.tokens.len) return true;
    if (fields and tags[after] == .period and tags[after + 1] == .identifier) {
        const name = tree.tokenSlice(after + 1);
        // A field init `.name = value`: the name two tokens before.
        for (earlier) |e| {
            if (std.mem.eql(u8, tree.tokenSlice(tree.firstToken(e) - 2), name)) return true;
        }
        return false;
    }
    if (!fields and after + 2 < tree.tokens.len and tags[after] == .l_bracket and
        tags[after + 1] == .number_literal and tags[after + 2] == .r_bracket)
    {
        const index = std.fmt.parseInt(usize, tree.tokenSlice(after + 1), 0) catch return true;
        return index < earlier.len;
    }
    return true;
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    var found: usize = 0;
    var stdout_buf: [4096]u8 = undefined;
    var stdout = Io.File.stdout().writer(io, &stdout_buf);
    const w = &stdout.interface;
    for (args[1..]) |arg| {
        if (std.mem.endsWith(u8, arg, ".zig")) {
            found += try checkFile(gpa, io, Io.Dir.cwd(), arg, arg, w);
            continue;
        }
        var dir = try Io.Dir.cwd().openDir(io, arg, .{ .iterate = true });
        defer dir.close(io);
        var walker = try dir.walk(gpa);
        defer walker.deinit();
        while (try walker.next(io)) |entry| {
            if (entry.kind != .file or !std.mem.endsWith(u8, entry.basename, ".zig")) continue;
            const shown = try std.fs.path.join(arena, &.{ arg, entry.path });
            found += try checkFile(gpa, io, entry.dir, entry.basename, shown, w);
        }
    }
    try w.flush();
    if (found > 0) std.process.exit(1);
}

fn checkFile(gpa: std.mem.Allocator, io: Io, dir: Io.Dir, sub_path: []const u8, shown: []const u8, w: *Io.Writer) !usize {
    const source = try dir.readFileAllocOptions(io, sub_path, gpa, .unlimited, .of(u8), 0);
    defer gpa.free(source);
    var findings: std.ArrayList(Finding) = .empty;
    defer findings.deinit(gpa);
    try check(gpa, source, &findings);
    for (findings.items) |f| {
        try w.print("{s}:{d}:{d}: the aggregate assigned to `{s}` reads what it has already written; copy it first\n", .{ shown, f.line, f.column, f.place });
    }
    return findings.items.len;
}

// Tests ----------------------------------------------------------------------

fn expectFindings(comptime body: []const u8, want: usize) !void {
    const gpa = std.testing.allocator;
    var findings: std.ArrayList(Finding) = .empty;
    defer findings.deinit(gpa);
    try check(gpa, "fn f() void {\n" ++ body ++ "\n}\n", &findings);
    std.testing.expectEqual(want, findings.items.len) catch |err| {
        std.debug.print("{s}\n", .{body});
        return err;
    };
}

test "a swap that reads what it wrote" {
    try expectFindings("p.racks = .{ p.racks[1], p.racks[0] };", 1);
    try expectFindings("p.racks = .{ p.racks[1], if (x) .{} else p.racks[0] };", 1);
    // Over several lines.
    try expectFindings(
        \\p.racks = .{
        \\    p.racks[1],
        \\    p.racks[0],
        \\};
    , 1);
    try expectFindings("s = .{ .a = s.b, .b = s.a };", 1);
    try expectFindings("self.* = .{ .a = 1, .b = self.a };", 1);
    try expectFindings("x = .{ 1, g(x) };", 1);
}

test "aggregates that read nothing they wrote" {
    // Copied first.
    try expectFindings("p.racks = .{ racks[1], racks[0] };", 0);
    // The second element reads a copy.
    try expectFindings("self.racks = .{ self.racks[1], mover };", 0);
    // Fields not written yet, or a field read by its own element.
    try expectFindings("s = .{ .a = s.b, .b = 1 };", 0);
    try expectFindings("p.acc = .{ .rows = p.acc.rows, .trace = null };", 0);
    try expectFindings("x = .{ x[1], x[2] };", 0);
    // Another object's field of the same name.
    try expectFindings("racks = .{ q.racks[1], q.racks[0] };", 0);
    try expectFindings("q.racks = .{ p.racks[1], p.racks[0] };", 0);
    // Not an aggregate.
    try expectFindings("x = f(x);", 0);
}
