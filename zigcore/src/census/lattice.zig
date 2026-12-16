//! The census's catalog of tile multisets (census.zig): every multiset of 0
//! to `rack_size` tiles over `num_letters` letters (the blank included),
//! each numbered by a formula with no table. The multisets are ordered by
//! size first, then, within a size, by a combinatorial number system over
//! their letter counts. English (27 letters, 7 tiles) has 5,379,616.
//!
//! Port of MAGPIE's CensusLattice (src/impl/census.c), itself a port of
//! Andy Kurnia's leave census in wolges (src/census.rs; the method and its
//! measurements are in lab/leavegen.txt).

const std = @import("std");
const Allocator = std.mem.Allocator;
const tiles = @import("../data/tiles.zig");
const kwg_mod = @import("../data/kwg.zig");
const MachineLetter = tiles.MachineLetter;

pub const max_letters = 64;
/// The rank of a tally the lattice doesn't hold.
pub const unranked = std.math.maxInt(u32);

pub const Error = Allocator.Error || error{InvalidLattice};

pub const Lattice = struct {
    num_letters: usize,
    rack_size: usize,
    /// binomials[n * (max_n + 1) + k] = C(n, k)
    binomials: []u64,
    binomial_stride: usize,
    /// Where the multisets of each size start, for sizes 0 to rack_size + 1
    /// (where the lattice ends).
    size_offsets: [max_letters + 2]u64 = @splat(0),
    /// A multiset's rank is its size's start plus a term a letter, set by
    /// the letter, its count and how many of the multiset's tiles are at
    /// that letter or after: rank_terms[(ml * stride + unplaced) * stride +
    /// count], stride rack_size + 1.
    rank_terms: []u32,

    pub fn init(gpa: Allocator, num_letters: usize, rack_size: usize) Error!Lattice {
        if (num_letters < 1 or num_letters > max_letters) return error.InvalidLattice;
        if (rack_size < 1 or rack_size > max_letters) return error.InvalidLattice;
        const max_n = rack_size + num_letters;
        const bstride = max_n + 1;
        const binomials = try gpa.alloc(u64, bstride * bstride);
        errdefer gpa.free(binomials);
        @memset(binomials, 0);
        for (0..max_n + 1) |n| {
            const row = binomials[n * bstride ..];
            row[0] = 1;
            for (1..n + 1) |k| row[k] = binomials[(n - 1) * bstride + k - 1] + binomials[(n - 1) * bstride + k];
        }
        var l: Lattice = .{
            .num_letters = num_letters,
            .rack_size = rack_size,
            .binomials = binomials,
            .binomial_stride = bstride,
            .rank_terms = &.{},
        };
        for (0..rack_size + 2) |sz| l.size_offsets[sz] = l.choose(sz + num_letters - 1, num_letters);
        if (l.size_offsets[rack_size + 1] >= unranked) return error.InvalidLattice;
        // The copies of letter ml, each counting the multisets of the
        // remaining tiles over the letters after it. The last letter's
        // terms are all 0.
        const stride = rack_size + 1;
        const terms = try gpa.alloc(u32, num_letters * stride * stride);
        @memset(terms, 0);
        for (0..num_letters - 1) |ml| {
            const parts = num_letters - 1 - ml;
            for (0..rack_size + 1) |unplaced| {
                var term: u32 = 0;
                for (1..unplaced + 1) |count| {
                    term += @intCast(l.choose(unplaced - (count - 1) + parts - 1, parts - 1));
                    terms[(ml * stride + unplaced) * stride + count] = term;
                }
            }
        }
        l.rank_terms = terms;
        return l;
    }

    pub fn deinit(self: *Lattice, gpa: Allocator) void {
        gpa.free(self.binomials);
        gpa.free(self.rank_terms);
        self.* = undefined;
    }

    pub inline fn choose(self: *const Lattice, n: usize, k: usize) u64 {
        return self.binomials[n * self.binomial_stride + k];
    }

    /// The number of multisets.
    pub inline fn size(self: *const Lattice) u32 {
        return @intCast(self.size_offsets[self.rack_size + 1]);
    }

    /// The multisets of `n` tiles are the ranks from sizeStart(n) up to
    /// sizeStart(n + 1).
    pub inline fn sizeStart(self: *const Lattice, n: usize) u32 {
        return @intCast(self.size_offsets[n]);
    }

    /// Where the full racks, the last block, start.
    pub inline fn fullRackStart(self: *const Lattice) u32 {
        return self.sizeStart(self.rack_size);
    }

    pub inline fn rankTerm(self: *const Lattice, ml: usize, unplaced: usize, count: usize) u32 {
        const stride = self.rack_size + 1;
        return self.rank_terms[(ml * stride + unplaced) * stride + count];
    }

    /// The rank of the multiset with tally[ml] copies of each ml, or
    /// `unranked` if it holds more than rack_size tiles.
    pub fn rank(self: *const Lattice, tally: []const u8) u32 {
        var n: usize = 0;
        for (tally[0..self.num_letters]) |c| n += c;
        if (n > self.rack_size) return unranked;
        var within: u32 = 0;
        var remaining = n;
        var ml: usize = 0;
        while (ml + 1 < self.num_letters and remaining > 0) : (ml += 1) {
            within += self.rankTerm(ml, remaining, tally[ml]);
            remaining -= tally[ml];
        }
        return @as(u32, @intCast(self.size_offsets[n])) + within;
    }

    /// rank of the multiset with counts[i] copies of letters[i], for
    /// letters in increasing order, every other letter absent.
    pub fn rankSparse(self: *const Lattice, letters: []const MachineLetter, counts: []const u8) u32 {
        var n: usize = 0;
        for (counts) |c| n += c;
        if (n > self.rack_size) return unranked;
        // An absent letter's term is 0, and so is every term of the last
        // letter.
        var within: u32 = 0;
        var remaining = n;
        for (letters, counts) |ml, c| {
            within += self.rankTerm(ml, remaining, c);
            remaining -= c;
        }
        return @as(u32, @intCast(self.size_offsets[n])) + within;
    }

    /// The tally of the multiset of rank `index`.
    pub fn unrank(self: *const Lattice, index: u32, tally: []u8) void {
        var n: usize = 0;
        while (n < self.rack_size and self.size_offsets[n + 1] <= index) n += 1;
        var rest: u64 = index - self.size_offsets[n];
        var remaining = n;
        for (0..self.num_letters - 1) |ml| {
            const parts = self.num_letters - 1 - ml;
            var count: usize = 0;
            while (true) {
                const ways = self.choose(remaining - count + parts - 1, parts - 1);
                if (rest < ways) break;
                rest -= ways;
                count += 1;
            }
            tally[ml] = @intCast(count);
            remaining -= count;
        }
        tally[self.num_letters - 1] = @intCast(remaining);
    }
};

/// add(index, ml) is the rank of multiset(index) with one more ml, for
/// every index below the full racks. The hot loops walk the lattice through
/// this table instead of ranking: for English it is 27 letters of 1.1M
/// rows, about 120 MB. Stored a letter at a time, so a sweep adding one
/// letter to every multiset reads it in order.
pub const AddTable = struct {
    rows: u32,
    add_: []u32,

    pub fn init(gpa: Allocator, l: *const Lattice) Allocator.Error!AddTable {
        const rows = l.fullRackStart();
        const add_ = try gpa.alloc(u32, @as(usize, rows) * l.num_letters);
        var tally: [max_letters]u8 = undefined;
        for (0..rows) |row| {
            l.unrank(@intCast(row), &tally);
            for (0..l.num_letters) |ml| {
                tally[ml] += 1;
                add_[ml * rows + row] = l.rank(&tally);
                tally[ml] -= 1;
            }
        }
        return .{ .rows = rows, .add_ = add_ };
    }

    pub fn deinit(self: *AddTable, gpa: Allocator) void {
        gpa.free(self.add_);
        self.* = undefined;
    }

    pub inline fn add(self: *const AddTable, index: u32, ml: usize) u32 {
        return self.add_[ml * @as(usize, self.rows) + index];
    }
};

/// The max over subsets: dst[S] = the largest src[T] over every T within S.
pub fn maxOverSubsets(l: *const Lattice, at: *const AddTable, src: []const i32, dst: []i32) void {
    @memcpy(dst, src);
    const full = l.fullRackStart();
    for (0..l.num_letters) |ml| {
        for (0..full) |index| {
            const superset = at.add(@intCast(index), ml);
            if (dst[index] > dst[superset]) dst[superset] = dst[index];
        }
    }
}

/// Sets leave[index] to the KLV's value of every multiset (0 for one it
/// doesn't hold), in thousandths of a point rounded as MAGPIE loads KLVs
/// (double_to_equity).
pub fn leavesFromKlv(l: *const Lattice, klv: *const kwg_mod.Klv, leave: []i32) void {
    @memset(leave, 0);
    var tally: [max_letters]u8 = undefined;
    var letters: [max_letters]MachineLetter = undefined;
    for (l.sizeStart(1)..l.size()) |index| {
        l.unrank(@intCast(index), &tally);
        var n: usize = 0;
        for (0..l.num_letters) |ml| {
            for (0..tally[ml]) |_| {
                letters[n] = @intCast(ml);
                n += 1;
            }
        }
        leave[index] = toThousandths(klv.leaveValue(letters[0..n]));
    }
}

/// x points in thousandths, rounded half away from zero (C's round).
pub fn toThousandths(x: f64) i32 {
    return @intFromFloat(@round(x * 1000.0));
}

// Tests ----------------------------------------------------------------------

const testing = std.testing;

fn tallySize(t: []const u8) usize {
    var n: usize = 0;
    for (t) |c| n += c;
    return n;
}

test "ranks round trip, by size first" {
    // MAGPIE's test_lattice_ranks_round_trip.
    for (1..7) |nl| {
        for (1..6) |rs| {
            var l: Lattice = try .init(testing.allocator, nl, rs);
            defer l.deinit(testing.allocator);
            // C(num_letters + rack_size, rack_size) multisets of 0 to
            // rack_size tiles.
            try testing.expectEqual(l.choose(nl + rs, rs), l.size());
            var tally: [max_letters]u8 = undefined;
            var previous: usize = 0;
            for (0..l.size()) |index| {
                l.unrank(@intCast(index), &tally);
                const n = tallySize(tally[0..nl]);
                try testing.expect(n >= previous and n <= rs);
                previous = n;
                try testing.expect(index >= l.sizeStart(n) and index < l.sizeStart(n + 1));
                try testing.expectEqual(@as(u32, @intCast(index)), l.rank(tally[0..nl]));
            }
        }
    }
    // English: 27 letters and 7 tiles.
    var l: Lattice = try .init(testing.allocator, 27, 7);
    defer l.deinit(testing.allocator);
    try testing.expectEqual(5379616, l.size());
    var tally: [max_letters]u8 = undefined;
    var index: u32 = 0;
    while (index < l.size()) : (index += 997) {
        l.unrank(index, &tally);
        try testing.expectEqual(index, l.rank(tally[0..27]));
        // The same multiset as letters and counts, with an absent letter
        // among them.
        var letters: [max_letters]MachineLetter = undefined;
        var counts: [max_letters]u8 = undefined;
        var n: usize = 0;
        for (0..27) |ml| {
            if (tally[ml] > 0 or ml == 13) {
                letters[n] = @intCast(ml);
                counts[n] = tally[ml];
                n += 1;
            }
        }
        try testing.expectEqual(index, l.rankSparse(letters[0..n], counts[0..n]));
    }
    tally = @splat(0);
    tally[3] = 8;
    try testing.expectEqual(unranked, l.rank(tally[0..27]));
    try testing.expectError(error.InvalidLattice, Lattice.init(testing.allocator, 65, 7));
}

test "the add table adds a letter" {
    var l: Lattice = try .init(testing.allocator, 5, 4);
    defer l.deinit(testing.allocator);
    var at: AddTable = try .init(testing.allocator, &l);
    defer at.deinit(testing.allocator);
    var tally: [max_letters]u8 = undefined;
    for (0..l.fullRackStart()) |index| {
        for (0..5) |ml| {
            l.unrank(@intCast(index), &tally);
            tally[ml] += 1;
            try testing.expectEqual(l.rank(tally[0..5]), at.add(@intCast(index), ml));
        }
    }
}

test "max over subsets" {
    var l: Lattice = try .init(testing.allocator, 4, 3);
    defer l.deinit(testing.allocator);
    var at: AddTable = try .init(testing.allocator, &l);
    defer at.deinit(testing.allocator);
    const n = l.size();
    const src = try testing.allocator.alloc(i32, n);
    defer testing.allocator.free(src);
    const dst = try testing.allocator.alloc(i32, n);
    defer testing.allocator.free(dst);
    var prng: std.Random.DefaultPrng = .init(5);
    for (src) |*v| v.* = prng.random().intRangeAtMost(i32, -50, 50);
    maxOverSubsets(&l, &at, src, dst);
    var s: [max_letters]u8 = undefined;
    var t: [max_letters]u8 = undefined;
    for (0..n) |si| {
        l.unrank(@intCast(si), &s);
        var want: i32 = std.math.minInt(i32);
        for (0..n) |ti| {
            l.unrank(@intCast(ti), &t);
            var within = true;
            for (0..4) |ml| within = within and t[ml] <= s[ml];
            if (within) want = @max(want, src[ti]);
        }
        try testing.expectEqual(want, dst[si]);
    }
}
