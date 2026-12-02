//! The alpha DAWG of WordSmog: a word graph whose entries are the
//! alphagrams of a lexicon (CARE, RACE and ACRE are the one entry ACER), so
//! a multiset of tiles is a WordSmog word when its sorted form is in the
//! graph. On disk a .kad ("Kurnia Alpha Dawg") is a word graph of the KWG
//! format with only a DAWG: node 0's arc is its root, and node 1 is an
//! ordinary node (no GADDAG).
//!
//! Every entry is sorted and sibling lists are in ascending tile order, so
//! each query walks a tally of the tiles (a count per letter) through the
//! graph in letter order: no permutations are searched. From wolges, by way
//! of MAGPIE's kwg_alpha.h and Macondo's alphadawg package.

const std = @import("std");
const tiles = @import("tiles.zig");
const kwg_mod = @import("kwg.zig");
const MachineLetter = tiles.MachineLetter;
const Kwg = kwg_mod.Kwg;

/// Tiles counted by letter: [0] undesignated blanks, [i] machine letter i.
pub const Tally = [tiles.max_alphabet_size]u8;

/// Counts `word`'s tiles, a designated blank as the letter it stands for.
pub fn addWord(t: *Tally, word: []const MachineLetter) void {
    for (word) |ml| t[tiles.unblank(ml)] += 1;
}

/// The child of `node_idx`'s list holding `tile`, or 0. It reads the node
/// it is given, so a walk can start at node 0, the root's pointer.
fn seek(nodes: []const u32, node_idx_in: u32, tile: MachineLetter) u32 {
    var node_idx = nodes[node_idx_in] & kwg_mod.arc_mask;
    if (node_idx == 0) return 0;
    while (true) {
        const node = nodes[node_idx];
        if (@as(MachineLetter, @truncate(node >> kwg_mod.tile_shift)) == tile) return node_idx;
        if (node & kwg_mod.is_end_bit != 0) return 0;
        node_idx += 1;
    }
}

/// Whether going down through `node_idx`, then placing every tile of `t`
/// from letter `next` up, ends on an accepting node.
fn completes(nodes: []const u32, node_idx_in: u32, t: *const Tally, size: usize, next: usize) bool {
    var node_idx = node_idx_in;
    for (next..size) |letter| {
        for (0..t[letter]) |_| {
            node_idx = seek(nodes, node_idx, @intCast(letter));
            if (node_idx == 0) return false;
        }
    }
    return nodes[node_idx] & kwg_mod.accepts_bit != 0;
}

/// Whether the tallied tiles are an alphagram of a word. Blanks ([0]) are
/// left out: the call for designated tiles (the board's, a word formed).
/// `size` is the alphabet's, with the blank.
pub fn accepts(k: *const Kwg, t: *const Tally, size: usize) bool {
    return completes(k.nodes, 0, t, size, 1);
}

/// Whether the tallied tiles are an alphagram of a word for some
/// designation of the undesignated blanks in [0].
pub fn acceptsWithBlanks(k: *const Kwg, t: *const Tally, size: usize) bool {
    if (t[0] == 0) return accepts(k, t, size);
    var d = t.*;
    d[0] -= 1;
    for (1..size) |letter| {
        d[letter] += 1;
        if (acceptsWithBlanks(k, &d, size)) return true;
        d[letter] -= 1;
    }
    return false;
}

/// The letters X for which the tallied tiles and one X are an alphagram of
/// a word, as a bit set (bit i for machine letter i; never bit 0). One walk
/// down: going through the tally in letter order, each sibling sorting
/// before the current letter is a place X could go, and once the tally is
/// used up the rest of the list holds the X that sort after it all.
pub fn crossSet(k: *const Kwg, t: *const Tally, size: usize) tiles.LetterSet {
    const nodes = k.nodes;
    var set: tiles.LetterSet = 0;
    var node_idx = nodes[0] & kwg_mod.arc_mask;
    if (node_idx == 0) return 0;
    for (1..size) |letter| {
        for (0..t[letter]) |_| {
            while (true) {
                const node = nodes[node_idx];
                const tile: usize = node >> kwg_mod.tile_shift;
                // Lists are sorted: nothing further on can match.
                if (tile > letter) return set;
                if (tile < letter) {
                    if (completes(nodes, node_idx, t, size, letter)) set |= @as(tiles.LetterSet, 1) << @intCast(tile);
                    if (node & kwg_mod.is_end_bit != 0) return set;
                    node_idx += 1;
                    continue;
                }
                const next = node & kwg_mod.arc_mask;
                if (next == 0) return set;
                node_idx = next;
                break;
            }
        }
    }
    // The X sorting after every tallied letter.
    while (true) {
        const node = nodes[node_idx];
        if (completes(nodes, node_idx, t, size, size)) set |= @as(tiles.LetterSet, 1) << @intCast(node >> kwg_mod.tile_shift);
        if (node & kwg_mod.is_end_bit != 0) return set;
        node_idx += 1;
    }
}

// Tests ----------------------------------------------------------------------

const testing = std.testing;
const testdata = @import("../testing/testdata.zig");

const Csw21 = struct {
    bytes: []align(4) u8,
    k: Kwg,
    ld: tiles.LetterDistribution,

    fn load() !Csw21 {
        const bytes = testdata.loadFile("lexica/gaddag/CSW21.kad") catch return error.SkipZigTest;
        errdefer testing.allocator.free(bytes);
        const ld_bytes = try testdata.loadFile("letterdistributions/english");
        defer testing.allocator.free(ld_bytes);
        return .{ .bytes = bytes, .k = try Kwg.init(bytes), .ld = try tiles.LetterDistribution.parse(testing.allocator, "english", ld_bytes) };
    }

    fn deinit(self: *Csw21) void {
        testing.allocator.free(self.bytes);
        self.ld.deinit(testing.allocator);
    }

    fn tally(self: *const Csw21, text: []const u8) !Tally {
        var mls: [32]MachineLetter = undefined;
        const n = try self.ld.toMachineLetters(text, &mls);
        var t: Tally = @splat(0);
        addWord(&t, mls[0..n]);
        return t;
    }
};

// The expected values are MAGPIE's (test/kwg_alpha_test.c), as Macondo's
// alphadawg tests have them.
test "accepts any arrangement of a word" {
    var c = try Csw21.load();
    defer c.deinit();
    for ([_]struct { []const u8, bool }{
        .{ "A", false }, // single letters are not in it
        .{ "AB", true },
        .{ "BA", true },
        .{ "ZZZ", true },
        .{ "ANESTRI", true },
        .{ "OXYPHENBUTAZOEN", true }, // OXYPHENBUTAZONE, jumbled
        .{ "ENZXONHPOEUYABE", false },
        .{ "TRONGLE", false },
    }) |case| {
        const t = try c.tally(case[0]);
        try testing.expectEqual(case[1], accepts(&c.k, &t, c.ld.size));
    }
}

test "accepts with blanks" {
    var c = try Csw21.load();
    defer c.deinit();
    for ([_]struct { []const u8, bool }{
        .{ "??", true },
        .{ "Z??", true },
        .{ "EARWIG??", true },
        .{ "TRONGLE?", false },
        .{ "QQ??", false },
    }) |case| {
        const t = try c.tally(case[0]);
        try testing.expectEqual(case[1], acceptsWithBlanks(&c.k, &t, c.ld.size));
    }
}

test "cross-sets" {
    var c = try Csw21.load();
    defer c.deinit();
    for ([_]struct { []const u8, []const u8 }{
        .{ "A", "ABDEFGHIJKLMNPRSTWXYZ" },
        .{ "AA", "BCFGHIKLMNSUVW" },
        .{ "C", "H" },
        .{ "V", "" },
        .{ "ZZ", "IUZ" },
        .{ "ZZZ", "IS" },
        .{ "ZZZZ", "" },
        .{ "ABHIKSU", "Z" },
        .{ "ENZXONHPOEUYAB", "T" },
    }) |case| {
        const t = try c.tally(case[0]);
        var want: tiles.LetterSet = 0;
        var mls: [32]MachineLetter = undefined;
        for (mls[0..try c.ld.toMachineLetters(case[1], &mls)]) |ml| want |= @as(tiles.LetterSet, 1) << @intCast(ml);
        try testing.expectEqual(want, crossSet(&c.k, &t, c.ld.size));
    }
}
