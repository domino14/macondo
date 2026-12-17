//! OMGNums leaves as KLV2, the engine's leave format (data/kwg.zig `Klv`):
//! a DAWG of leaves, each a sorted run of machine letters, and an f32
//! value in points for each. A tile kind is its machine letter in the
//! OMGNums letter distribution (data/letterdistributions/omgnums), the
//! blank 0.

const std = @import("std");
const Allocator = std.mem.Allocator;
const tiles = @import("tiles.zig");
const leave = @import("leave.zig");
const kwg_build = @import("../data/kwg_build.zig");
const Rack = tiles.Rack;
const MachineLetter = @import("../data/tiles.zig").MachineLetter;

/// Every leave of 1 to `max_size` tiles the bag can deal, with `t`'s
/// value (its fallback's for one it doesn't hold), as KLV2 bytes; the
/// caller owns them. The leaves go in alphabetical order, a leave before
/// the leaves it begins, which is the order of their indexes in the DAWG.
pub fn klvBytes(gpa: Allocator, t: *const leave.Table, max_size: usize) ![]u8 {
    std.debug.assert(max_size >= 1 and max_size <= leave.max_leave);
    var words: kwg_build.WordList = .{};
    defer words.deinit(gpa);
    var values: std.ArrayList(f32) = .empty;
    defer values.deinit(gpa);
    var w: Walk = .{ .t = t, .max_size = max_size, .words = &words, .values = &values };
    try w.walk(gpa, 0, 0);
    const nodes = try kwg_build.build(gpa, words.words(), .dawg_only);
    defer gpa.free(nodes);
    const out = try gpa.alloc(u8, 4 * (2 + nodes.len + values.items.len));
    var i: usize = 0;
    put(out, &i, @intCast(nodes.len));
    for (nodes) |n| put(out, &i, n);
    put(out, &i, @intCast(values.items.len));
    for (values.items) |v| put(out, &i, @bitCast(v));
    return out;
}

fn put(out: []u8, i: *usize, v: u32) void {
    std.mem.writeInt(u32, out[i.*..][0..4], v, .little);
    i.* += 4;
}

const Walk = struct {
    t: *const leave.Table,
    max_size: usize,
    words: *kwg_build.WordList,
    values: *std.ArrayList(f32),
    rack: Rack = @splat(0),
    word: [leave.max_leave]MachineLetter = undefined,

    fn walk(self: *Walk, gpa: Allocator, len: usize, from: usize) Allocator.Error!void {
        if (len > 0) {
            try self.words.append(gpa, self.word[0..len]);
            const v: f64 = @floatFromInt(self.t.value(&self.rack));
            try self.values.append(gpa, @floatCast(v / @as(f64, @floatFromInt(leave.scale))));
        }
        if (len == self.max_size) return;
        for (from..tiles.num_kinds) |k| {
            if (self.rack[k] >= tiles.distribution[k]) continue;
            self.rack[k] += 1;
            self.word[len] = @intCast(k);
            try self.walk(gpa, len + 1, k);
            self.rack[k] -= 1;
        }
    }
};

const testing = std.testing;
const Klv = @import("../data/kwg.zig").Klv;

test "a KLV2 of the leaves reads back each leave's value" {
    const gpa = testing.allocator;
    var t: leave.Table = try .init(gpa);
    defer t.deinit(gpa);
    const a = try tiles.parseRack("?=");
    const b = try tiles.parseRack("[10][10]");
    t.values[leave.rank(&a).?] = 27_250;
    t.values[leave.rank(&b).?] = -15_125;
    const bytes = try klvBytes(gpa, &t, 3);
    defer gpa.free(bytes);
    const aligned = try gpa.alignedAlloc(u8, .@"4", bytes.len);
    defer gpa.free(aligned);
    @memcpy(aligned, bytes);
    var klv: Klv = try .init(gpa, aligned);
    defer klv.deinit(gpa);
    try testing.expectApproxEqAbs(27.25, klv.leaveValue(&.{ 0, tiles.equals }), 1e-6);
    try testing.expectApproxEqAbs(-15.125, klv.leaveValue(&.{ tiles.number(10), tiles.number(10) }), 1e-6);
    // One the table doesn't hold: the heuristic's.
    const c = try tiles.parseRack("12+");
    const want: f64 = @as(f64, @floatFromInt(leave.heuristic(&c))) / 1000;
    try testing.expectApproxEqAbs(want, klv.leaveValue(&.{ tiles.number(1), tiles.number(2), tiles.plus }), 1e-6);
    // Two 10s are all the bag has: three aren't a leave.
    try testing.expectEqual(0, klv.leaveValue(&.{ tiles.number(10), tiles.number(10), tiles.number(10) }));
}

test "the OMGNums letter distribution lists the tile kinds in order" {
    const gpa = testing.allocator;
    const testdata = @import("../testing/testdata.zig");
    const LetterDistribution = @import("../data/tiles.zig").LetterDistribution;
    const bytes = try testdata.loadFile("letterdistributions/omgnums");
    defer gpa.free(bytes);
    var ld: LetterDistribution = try .parse(gpa, "omgnums", bytes);
    defer ld.deinit(gpa);
    // The rack tiles, then the faces a choice tile is played as.
    try testing.expectEqual(tiles.num_kinds + 4, ld.size);
    for (0..tiles.num_kinds) |k| {
        try testing.expectEqual(tiles.distribution[k], ld.counts[k]);
        try testing.expectEqual(@as(i32, tiles.values[k]), ld.scores[k]);
    }
    try testing.expectEqualStrings("?", ld.letters[tiles.blank_kind]);
    try testing.expectEqualStrings("[13]", ld.letters[tiles.number(13)]);
    try testing.expectEqualStrings("=", ld.letters[tiles.equals]);
    try testing.expectEqualStrings("±", ld.letters[tiles.plus_minus]);
    for (tiles.num_kinds..ld.size) |k| {
        try testing.expectEqual(0, ld.counts[k]);
        try testing.expectEqual(1, ld.scores[k]);
    }
    try testing.expectEqual(100, ld.total_tiles);
}
