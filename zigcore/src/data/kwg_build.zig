//! Builds word graphs (KWG, see kwg.zig) from word lists: a lexicon's
//! DAWG and GADDAG in one graph, or a DAWG alone. Port of wolges'
//! build.rs (Andy Kurnia's), its Gaddawg and DawgOnly contents in its
//! Wolges layout (the one `buildlex english-kwg` writes, which Woogles
//! publishes): the same bytes for the same words.
//!
//! The graph is made of states, each an arc of a node list (tile, accepts,
//! the list it leads to, the next arc of its own list), made bottom up and
//! shared: a list made twice is made once (StateMaker). The GADDAG's
//! entries that end at the separator lead into the DAWG instead ("AC@"
//! goes on as DAWG "CA"...). The states are then laid out (defragged) in
//! 16-node blocks, the most used first, a list never split across a
//! block's end unless it's longer than one.
//!
//! readWords turns a word list (one word to a line, as lexicon files and
//! word study programs write them) into the sorted words build takes.

const std = @import("std");
const Allocator = std.mem.Allocator;
const tiles = @import("tiles.zig");
const kwg_mod = @import("kwg.zig");
const MachineLetter = tiles.MachineLetter;
const LetterDistribution = tiles.LetterDistribution;

pub const Content = enum { dawg_only, gaddawg };

pub const BuildError = Allocator.Error || error{TooBig};

/// Words (machine letters) end to end; `ends[i]` is where word i ends.
pub const Words = struct {
    letters: []const MachineLetter,
    ends: []const u32,

    pub fn len(self: Words) usize {
        return self.ends.len;
    }

    pub fn get(self: Words, i: usize) []const MachineLetter {
        const start = if (i == 0) 0 else self.ends[i - 1];
        return self.letters[start..self.ends[i]];
    }
};

/// Words being gathered; `sorted` gives them sorted and unique.
pub const WordList = struct {
    letters: std.ArrayList(MachineLetter) = .empty,
    ends: std.ArrayList(u32) = .empty,

    pub fn deinit(self: *WordList, gpa: Allocator) void {
        self.letters.deinit(gpa);
        self.ends.deinit(gpa);
    }

    pub fn append(self: *WordList, gpa: Allocator, word: []const MachineLetter) Allocator.Error!void {
        try self.letters.appendSlice(gpa, word);
        try self.ends.append(gpa, @intCast(self.letters.items.len));
    }

    pub fn words(self: *const WordList) Words {
        return .{ .letters = self.letters.items, .ends = self.ends.items };
    }

    /// The words sorted (as byte strings, a word before the words it
    /// begins) without repeats, in a new list.
    pub fn sorted(self: *const WordList, gpa: Allocator) Allocator.Error!WordList {
        const w = self.words();
        const order = try gpa.alloc(u32, w.len());
        defer gpa.free(order);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        std.sort.pdq(u32, order, w, lessThanWords);
        var out: WordList = .{};
        errdefer out.deinit(gpa);
        try out.letters.ensureTotalCapacity(gpa, w.letters.len);
        try out.ends.ensureTotalCapacity(gpa, w.len());
        var prev: ?[]const MachineLetter = null;
        for (order) |i| {
            const word = w.get(i);
            if (prev) |p| if (std.mem.eql(MachineLetter, p, word)) continue;
            prev = word;
            out.letters.appendSliceAssumeCapacity(word);
            out.ends.appendAssumeCapacity(@intCast(out.letters.items.len));
        }
        return out;
    }
};

fn lessThanWords(w: Words, a: u32, b: u32) bool {
    return std.mem.order(MachineLetter, w.get(a), w.get(b)) == .lt;
}

// A state: an arc of a node list. arc and next are states; 0 is the sink
// (no list, or the list's end). Every state's arc and next are earlier
// states, so states are in topological order.
const State = struct {
    tile: MachineLetter,
    accepts: bool,
    arc: u32,
    next: u32,
};

// States are found by their packed contents: 8 + 1 + 27 + 27 bits.
const max_states = 1 << 27;

fn key(s: State) u64 {
    return @as(u64, s.tile) << 55 | @as(u64, @intFromBool(s.accepts)) << 54 | @as(u64, s.arc) << 27 | s.next;
}

// An arc not yet made a state: its list is still being added to.
const Transition = struct {
    tile: MachineLetter,
    accepts: bool = false,
    arc: u32 = 0,
};

const StateMaker = struct {
    gpa: Allocator,
    states: std.ArrayList(State) = .empty,
    finder: std.AutoHashMapUnmanaged(u64, u32) = .empty,

    fn deinit(self: *StateMaker) void {
        self.states.deinit(self.gpa);
        self.finder.deinit(self.gpa);
    }

    /// The list of `transitions` as states, the existing ones where they
    /// are already: its first state (0 for an empty list).
    fn makeState(self: *StateMaker, transitions: []const Transition) BuildError!u32 {
        var ret: u32 = 0;
        var i = transitions.len;
        while (i > 0) {
            i -= 1;
            const t = transitions[i];
            const state: State = .{ .tile = t.tile, .accepts = t.accepts, .arc = t.arc, .next = ret };
            const new_ret: u32 = @intCast(self.states.items.len);
            const got = try self.finder.getOrPut(self.gpa, key(state));
            if (got.found_existing) {
                ret = got.value_ptr.*;
            } else {
                if (new_ret >= max_states) return error.TooBig;
                got.value_ptr.* = new_ret;
                try self.states.append(self.gpa, state);
                ret = new_ret;
            }
        }
        return ret;
    }

    /// The graph of `words` (sorted, unique): its root's state. In the
    /// GADDAG phase an entry ending at the separator leads into the DAWG
    /// (from `dawg_start`) at its letters reversed.
    fn makeDawg(self: *StateMaker, words: Words, dawg_start: u32, gaddag_phase: bool) BuildError!u32 {
        var transitions: std.ArrayList(Transition) = .empty;
        defer transitions.deinit(self.gpa);
        var indexes: std.ArrayList(usize) = .empty;
        defer indexes.deinit(self.gpa);
        for (0..words.len()) |wi| {
            const word = words.get(wi);
            var prefix: usize = 0;
            if (wi > 0) {
                const prev = words.get(wi - 1);
                // One less than prev's length in the GADDAG phase, after
                // an entry ending at the separator.
                const prev_len = indexes.items.len;
                const min_len = @min(word.len, prev_len);
                while (prefix < min_len and prev[prefix] == word[prefix]) prefix += 1;
                for (prefix..prev_len) |_| try self.pop(&transitions, &indexes);
            }
            for (word[prefix..]) |t| {
                try transitions.append(self.gpa, .{ .tile = t });
                try indexes.append(self.gpa, transitions.items.len);
            }
            const last = transitions.items.len - 1;
            if (gaddag_phase and word[word.len - 1] == 0) {
                _ = indexes.pop();
                // gaddag["AC@"] leads to dawg["CA"].
                var p = dawg_start;
                var k = word.len - 1;
                while (k > 0) {
                    k -= 1;
                    const sought = word[k];
                    while (true) {
                        const s = self.states.items[p];
                        if (s.tile == sought) {
                            p = s.arc;
                            break;
                        }
                        p = s.next;
                    }
                }
                transitions.items[last].arc = p;
            } else {
                transitions.items[last].accepts = true;
            }
        }
        for (0..indexes.items.len) |_| try self.pop(&transitions, &indexes);
        return self.makeState(transitions.items);
    }

    // The list being added to last is complete: made states, its arc in
    // the list above it set.
    fn pop(self: *StateMaker, transitions: *std.ArrayList(Transition), indexes: *std.ArrayList(usize)) BuildError!void {
        const start = indexes.pop().?;
        const arc = try self.makeState(transitions.items[start..]);
        transitions.items[start - 1].arc = arc;
        transitions.shrinkRetainingCapacity(start);
    }
};

/// The GADDAG's entries of `words` (sorted, unique), sorted: each word
/// reversed, and its reversed prefixes ending at the separator (0), but
/// those of a prefix of the word before it (CARE: ERAC, RAC@, AC@, C@;
/// after CAR, only ERAC, as RAC@ is CAR's). The caller owns the list.
fn drowWords(gpa: Allocator, words: Words) Allocator.Error!WordList {
    var list: WordList = .{};
    errdefer list.deinit(gpa);
    var buf: std.ArrayList(MachineLetter) = .empty;
    defer buf.deinit(gpa);
    for (0..words.len()) |wi| {
        const word = words.get(wi);
        var prefix: usize = 0;
        if (wi > 0) {
            const prev = words.get(wi - 1);
            // - 1 because CAR -> CARE means we still need to emit RAC@.
            const max_prefix = @min(word.len, prev.len - 1);
            while (prefix < max_prefix and prev[prefix] == word[prefix]) prefix += 1;
        }
        buf.clearRetainingCapacity();
        try buf.appendSlice(gpa, word);
        std.mem.reverse(MachineLetter, buf.items);
        try list.append(gpa, buf.items);
        const num_prefixes = word.len - prefix;
        if (num_prefixes >= 2) {
            try buf.append(gpa, 0);
            for (1..num_prefixes) |d| try list.append(gpa, buf.items[d..]);
        }
    }
    const out = try list.sorted(gpa);
    list.deinit(gpa);
    return out;
}

/// Places the states (wolges' StatesDefragger, cache-friendly placement).
const Defragger = struct {
    states: []const State,
    head_indexes: []const u32,
    to_end_lens: []const u32,
    destination: []u32,
    num_written: u32,
    block_len: std.ArrayList(u8) = .empty,
    blocks_with_len: [16]std.ArrayList(u32) = @splat(.empty),
    gpa: Allocator,

    fn deinit(self: *Defragger) void {
        self.block_len.deinit(self.gpa);
        for (&self.blocks_with_len) |*b| b.deinit(self.gpa);
    }

    fn defragCacheFriendly(self: *Defragger, start: u32) Allocator.Error!void {
        var p = self.head_indexes[start];
        if (self.destination[p] != 0) return;
        // Temporarily, to break self-cycles.
        self.destination[p] = ~@as(u32, 0);
        // Reserves the space first.
        const num = self.to_end_lens[p];
        // A cache-friendly place for the list.
        var num_blocks: u32 = @intCast(self.block_len.items.len);
        var initial: u32 = undefined;
        if (num > 16) {
            // Even-aligned, for 128-byte cache lines.
            if (num_blocks & 1 == 1) {
                try self.blocks_with_len[0].append(self.gpa, num_blocks);
                try self.block_len.append(self.gpa, 0);
                num_blocks += 1;
            }
            initial = num_blocks << 4;
            var rest = num;
            while (rest > 16) {
                try self.block_len.append(self.gpa, 16);
                rest -= 16;
            }
            // 1 to 16.
            if (rest < 16) try self.blocks_with_len[rest].append(self.gpa, @intCast(self.block_len.items.len));
            try self.block_len.append(self.gpa, @intCast(rest));
        } else {
            // 1 <= num <= 16.
            var gap = 16 - num;
            while (true) {
                if (self.blocks_with_len[gap].pop()) |place| {
                    initial = (place << 4) | gap;
                    gap += num; // 1 <= gap <= 16
                    if (gap < 16) try self.blocks_with_len[gap].append(self.gpa, place);
                    self.block_len.items[place] = @intCast(gap);
                    break;
                }
                // At 0, a new block.
                if (gap == 0) {
                    initial = num_blocks << 4;
                    if (num < 16) try self.blocks_with_len[num].append(self.gpa, num_blocks);
                    try self.block_len.append(self.gpa, @intCast(num));
                    break;
                }
                gap -= 1;
            }
        }
        var write_p = p;
        while (true) {
            const a = self.states[p].arc;
            if (a != 0) try self.defragCacheFriendly(a);
            p = self.states[p].next;
            if (p == 0) break;
        }
        self.destination[write_p] = 0;
        for (0..num) |ofs| {
            // An earlier place wins, so the DAWG doesn't lead into the
            // GADDAG.
            if (self.destination[write_p] != 0) break;
            self.destination[write_p] = initial + @as(u32, @intCast(ofs));
            write_p = self.states[write_p].next;
        }
    }

    fn buildWolges(self: *Defragger, num_ways: []const u32, content: Content, dawg_start: u32) Allocator.Error!void {
        const n = self.states.len;
        const idxs = try self.gpa.alloc(u32, n - 1);
        defer self.gpa.free(idxs);
        for (idxs, 1..) |*x, i| x.* = @intCast(i);
        const used_in_dawg = try self.gpa.alloc(bool, n);
        defer self.gpa.free(used_in_dawg);
        @memset(used_in_dawg, false);
        switch (content) {
            .dawg_only => {},
            .gaddawg => {
                // The states the DAWG uses first.
                for (1..dawg_start + 1) |i| used_in_dawg[i] = true;
                for (dawg_start + 1..n) |p| {
                    if (used_in_dawg[self.states[p].next]) used_in_dawg[p] = true;
                }
            },
        }
        const Ctx = struct {
            used: []const bool,
            ways: []const u32,
            lens: []const u32,
            fn lessThan(c: @This(), a: u32, b: u32) bool {
                if (c.used[a] != c.used[b]) return c.used[a];
                if (c.ways[a] != c.ways[b]) return c.ways[a] > c.ways[b];
                if (c.lens[a] != c.lens[b]) return c.lens[a] > c.lens[b];
                return a < b;
            }
        };
        std.sort.pdq(u32, idxs, Ctx{ .used = used_in_dawg, .ways = num_ways, .lens = self.to_end_lens }, Ctx.lessThan);

        // num_written is 1 or 2, both < 16.
        try self.block_len.append(self.gpa, @intCast(self.num_written));
        try self.blocks_with_len[self.num_written].append(self.gpa, 0);
        for (idxs) |p| try self.defragCacheFriendly(p);
        self.num_written = (@as(u32, @intCast(self.block_len.items.len - 1)) << 4) + self.block_len.items[self.block_len.items.len - 1];
    }

    fn node(self: *const Defragger, arc: u32, is_end: bool, accepts: bool, tile: MachineLetter) u32 {
        const d = self.destination[arc];
        var out: u32 = d & kwg_mod.arc_mask;
        if (is_end) out |= kwg_mod.is_end_bit;
        if (accepts) out |= kwg_mod.accepts_bit;
        return out | @as(u32, tile) << kwg_mod.tile_shift;
    }

    fn toNodes(self: *const Defragger, gpa: Allocator, content: Content, dawg_start: u32, gaddag_start: u32) Allocator.Error![]u32 {
        const out = try gpa.alloc(u32, self.num_written);
        @memset(out, 0);
        out[0] = self.node(dawg_start, true, false, 0);
        if (content == .gaddawg) out[1] = self.node(gaddag_start, true, false, 0);
        for (1..self.states.len) |start| {
            var p = start;
            var dp: usize = self.destination[p];
            if (dp == 0) continue;
            while (true) {
                const s = self.states[p];
                out[dp] = self.node(s.arc, s.next == 0, s.accepts, s.tile);
                if (s.next == 0) break;
                p = s.next;
                dp += 1;
            }
        }
        return out;
    }
};

// For each state, the first state of the list it is in.
fn headIndexes(gpa: Allocator, states: []const State) Allocator.Error![]u32 {
    const n = states.len;
    const head = try gpa.alloc(u32, n);
    for (head, 0..) |*h, i| h.* = @intCast(i);
    // Each to the one just before it.
    var p = n;
    while (p > 1) {
        p -= 1;
        head[states[p].next] = @intCast(p);
    }
    // head[0] doesn't matter. Then to that one's head.
    p = n;
    while (p > 1) {
        p -= 1;
        head[p] = head[head[p]];
    }
    return head;
}

// For each state, the length of its list from it to the end.
fn toEndLens(gpa: Allocator, states: []const State) Allocator.Error![]u32 {
    const lens = try gpa.alloc(u32, states.len);
    @memset(lens, 1);
    for (1..states.len) |p| {
        const next = states[p].next;
        if (next != 0) lens[p] += lens[next];
    }
    return lens;
}

// For each state, the number of ways to it from the roots (saturating).
fn numWays(gpa: Allocator, states: []const State, content: Content, dawg_start: u32, gaddag_start: u32) Allocator.Error![]u32 {
    const ways = try gpa.alloc(u32, states.len);
    @memset(ways, 0);
    ways[dawg_start] = 1;
    if (content == .gaddawg) ways[gaddag_start] = 1;
    var p = states.len;
    while (p > 1) {
        p -= 1;
        const w = ways[p];
        const s = states[p];
        ways[s.next] +|= w;
        ways[s.arc] +|= w;
    }
    return ways;
}

/// The KWG of `words` (sorted and unique, as WordList.sorted gives them),
/// as nodes; the caller owns them. TooBig if it has more nodes than the
/// format's 22-bit arcs reach.
pub fn build(gpa: Allocator, words: Words, content: Content) BuildError![]u32 {
    var maker: StateMaker = .{ .gpa = gpa };
    defer maker.deinit();
    // The sink state always exists.
    try maker.states.append(gpa, .{ .tile = 0, .accepts = false, .arc = 0, .next = 0 });
    try maker.finder.put(gpa, key(maker.states.items[0]), 0);

    const dawg_start = try maker.makeDawg(words, 0, false);
    const gaddag_start: u32 = switch (content) {
        .dawg_only => 0,
        .gaddawg => blk: {
            var drows = try drowWords(gpa, words);
            defer drows.deinit(gpa);
            break :blk try maker.makeDawg(drows.words(), dawg_start, true);
        },
    };
    maker.finder.clearAndFree(gpa);

    const states = maker.states.items;
    const head = try headIndexes(gpa, states);
    defer gpa.free(head);
    const lens = try toEndLens(gpa, states);
    defer gpa.free(lens);
    const destination = try gpa.alloc(u32, states.len);
    defer gpa.free(destination);
    @memset(destination, 0);
    var defragger: Defragger = .{
        .states = states,
        .head_indexes = head,
        .to_end_lens = lens,
        .destination = destination,
        .num_written = if (content == .gaddawg) 2 else 1,
        .gpa = gpa,
    };
    defer defragger.deinit();
    // Useful for an empty lexicon.
    destination[0] = ~@as(u32, 0);
    const ways = try numWays(gpa, states, content, dawg_start, gaddag_start);
    defer gpa.free(ways);
    try defragger.buildWolges(ways, content, dawg_start);
    destination[0] = 0;
    if (defragger.num_written > kwg_mod.arc_mask + 1) return error.TooBig;
    return defragger.toNodes(gpa, content, dawg_start, gaddag_start);
}

// ---------------------------------------------------------------------
// Word lists.

/// A line of a word list that wasn't a word, and why.
pub const Skipped = struct {
    line: usize,
    text: []const u8,
    why: Why,

    pub const Why = enum {
        /// A letter (shown) the alphabet doesn't have.
        unknown_letter,
        /// One letter: no play makes a word of one.
        one_letter,
        /// Longer than any word graph holds here.
        too_long,
    };
};

/// What a word list held.
pub const ReadReport = struct {
    /// Lines with a word or a try at one (not empty, not comments).
    lines: usize = 0,
    /// Words read, repeats counted once.
    words: usize = 0,
    /// Lines that weren't words; the first few, with why.
    skipped: usize = 0,
    examples: [max_examples]Skipped = undefined,
    num_examples: usize = 0,

    pub const max_examples = 5;

    fn skip(self: *ReadReport, s: Skipped) void {
        self.skipped += 1;
        if (self.num_examples < max_examples) {
            self.examples[self.num_examples] = s;
            self.num_examples += 1;
        }
    }
};

/// The longest word kept.
pub const max_word_len = 64;

/// The words of a word list, sorted and unique, in `ld`'s alphabet, and
/// what it held. A line's word is its first field (up to a space, a tab, a
/// comma or a semicolon: a definition after it goes), less the marks
/// word lists put before and after words (`#`, `$`, `+`, `*`, digits...),
/// in either case. Empty lines and lines starting with `#` or `//` are
/// skipped unsaid. The report's examples' text is `text`'s.
pub fn readWords(gpa: Allocator, text: []const u8, ld: *const LetterDistribution, report: *ReadReport) Allocator.Error!WordList {
    report.* = .{};
    var list: WordList = .{};
    defer list.deinit(gpa);
    var buf: [max_word_len]MachineLetter = undefined;
    var lines = std.mem.splitScalar(u8, text, '\n');
    var line_no: usize = 0;
    while (lines.next()) |raw| {
        line_no += 1;
        const line = std.mem.trim(u8, raw, " \t\r\x0b\x0c");
        if (line.len == 0 or line[0] == '#' or std.mem.startsWith(u8, line, "//")) continue;
        // A UTF-8 byte order mark on the first line.
        const field_end = std.mem.indexOfAny(u8, line, " \t,;") orelse line.len;
        var word = std.mem.trimStart(u8, line[0..field_end], "\xef\xbb\xbf");
        word = trimMarks(word);
        if (word.len == 0) continue;
        report.lines += 1;
        const n = ld.toMachineLetters(word, &buf) catch |err| {
            report.skip(.{ .line = line_no, .text = line, .why = switch (err) {
                error.UnknownLetter => .unknown_letter,
                error.NoSpaceLeft => .too_long,
            } });
            continue;
        };
        var ok = true;
        for (buf[0..n]) |*ml| {
            ml.* &= tiles.unblank_mask;
            // " " or "." inside the word.
            if (ml.* == 0) ok = false;
        }
        if (!ok) {
            report.skip(.{ .line = line_no, .text = line, .why = .unknown_letter });
            continue;
        }
        if (n < 2) {
            report.skip(.{ .line = line_no, .text = line, .why = .one_letter });
            continue;
        }
        try list.append(gpa, buf[0..n]);
    }
    const out = try list.sorted(gpa);
    report.words = out.ends.items.len;
    return out;
}

// A word less the ASCII marks around it (not letters, not ".", which is a
// play-through, not part of a word list's word either).
fn trimMarks(word: []const u8) []const u8 {
    var start: usize = 0;
    var end = word.len;
    while (start < end and isMark(word[start])) start += 1;
    while (end > start and isMark(word[end - 1])) end -= 1;
    return word[start..end];
}

fn isMark(c: u8) bool {
    return c < 0x80 and !std.ascii.isAlphabetic(c);
}

// ---------------------------------------------------------------------

const testing = std.testing;
const testdata = @import("../testing/testdata.zig");

fn wordList(gpa: Allocator, ld: *const LetterDistribution, ws: []const []const u8) !WordList {
    var list: WordList = .{};
    defer list.deinit(gpa);
    var buf: [max_word_len]MachineLetter = undefined;
    for (ws) |w| {
        const n = try ld.toMachineLetters(w, &buf);
        try list.append(gpa, buf[0..n]);
    }
    return list.sorted(gpa);
}

// The arc of `tile` in the list at `list`, if there is one.
fn findArc(k: kwg_mod.Kwg, list: u32, tile: MachineLetter) ?u32 {
    if (list == 0) return null;
    var i = list;
    while (true) : (i += 1) {
        if (k.tile(i) == tile) return i;
        if (k.isEnd(i)) return null;
    }
}

// Every word of the list, and nothing else, in the DAWG; each in the
// GADDAG from every letter.
fn expectGraphHolds(k: kwg_mod.Kwg, words: Words) !void {
    var from_dawg = try @import("wmp_maker.zig").WordList.fromKwg(testing.allocator, k, @import("../board/board.zig").max_dim);
    defer from_dawg.deinit(testing.allocator);
    try testing.expectEqual(words.len(), from_dawg.lengths.items.len);
    var at: usize = 0;
    for (0..words.len()) |i| {
        const w = words.get(i);
        const l = from_dawg.lengths.items[i];
        try testing.expectEqualSlices(MachineLetter, w, from_dawg.letters.items[at..][0..l]);
        at += l;
        // GADDAG: w[pivot-1..0], the separator, w[pivot..] (no separator
        // when pivot is the whole word).
        for (1..w.len + 1) |pivot| {
            var list = k.gaddagRoot();
            var arc: u32 = 0;
            var j = pivot;
            while (j > 0) {
                j -= 1;
                arc = findArc(k, list, w[j]) orelse return error.TestUnexpectedResult;
                list = k.arcIndex(arc);
            }
            if (pivot < w.len) {
                const sep = findArc(k, list, 0) orelse return error.TestUnexpectedResult;
                list = k.arcIndex(sep);
                for (w[pivot..]) |t| {
                    arc = findArc(k, list, t) orelse return error.TestUnexpectedResult;
                    list = k.arcIndex(arc);
                }
            }
            try testing.expect(k.accepts(arc));
        }
    }
}

test "kwg_build: a small lexicon's graph holds its words, in both halves" {
    const dist_bytes = try testdata.loadFile("letterdistributions/english");
    defer testing.allocator.free(dist_bytes);
    var ld = try LetterDistribution.parse(testing.allocator, "english", dist_bytes);
    defer ld.deinit(testing.allocator);
    var list = try wordList(testing.allocator, &ld, &.{ "CARE", "CAR", "CARS", "AA", "AB", "AAH", "ABA", "CARE", "BRACE", "RACE", "ACRE" });
    defer list.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 10), list.ends.items.len); // CARE once
    const nodes = try build(testing.allocator, list.words(), .gaddawg);
    defer testing.allocator.free(nodes);
    try expectGraphHolds(.{ .nodes = nodes }, list.words());

    const dawg = try build(testing.allocator, list.words(), .dawg_only);
    defer testing.allocator.free(dawg);
    try testing.expect(dawg.len < nodes.len);

    // No words: the roots lead nowhere.
    const empty = try build(testing.allocator, .{ .letters = &.{}, .ends = &.{} }, .gaddawg);
    defer testing.allocator.free(empty);
    try testing.expectEqualSlices(u32, &.{ kwg_mod.is_end_bit, kwg_mod.is_end_bit }, empty);
}

// The DAWG's words below `node`, in order.
fn dawgWords(k: kwg_mod.Kwg, node: u32, prefix: []MachineLetter, len: usize, list: *WordList) !void {
    if (node == 0) return;
    var i = node;
    while (true) : (i += 1) {
        prefix[len] = k.tile(i);
        if (k.accepts(i)) try list.append(testing.allocator, prefix[0 .. len + 1]);
        try dawgWords(k, k.arcIndex(i), prefix, len + 1, list);
        if (k.isEnd(i)) break;
    }
}

// The published word graphs, rebuilt from their own words: the same bytes
// as wolges'. Each is skipped if it isn't in the data folder.
fn expectRebuilds(lexicon: []const u8, dist: []const u8) !void {
    var name_buf: [96]u8 = undefined;
    const dist_bytes = try testdata.loadFile(try std.fmt.bufPrint(&name_buf, "letterdistributions/{s}", .{dist}));
    defer testing.allocator.free(dist_bytes);
    var ld = try LetterDistribution.parse(testing.allocator, dist, dist_bytes);
    defer ld.deinit(testing.allocator);
    const bytes = try testdata.loadFile(try std.fmt.bufPrint(&name_buf, "lexica/gaddag/{s}.kwg", .{lexicon}));
    defer testing.allocator.free(bytes);
    const k: kwg_mod.Kwg = try .init(bytes);
    // Every word: CSW24's longest has 58 letters (WordList.fromKwg stops
    // at a board's length).
    var list: WordList = .{};
    defer list.deinit(testing.allocator);
    var prefix: [max_word_len]MachineLetter = undefined;
    try dawgWords(k, k.dawgRoot(), &prefix, 0, &list);
    var sorted = try list.sorted(testing.allocator);
    defer sorted.deinit(testing.allocator);
    const nodes = try build(testing.allocator, sorted.words(), .gaddawg);
    defer testing.allocator.free(nodes);
    try testing.expectEqualSlices(u32, k.nodes, nodes);
}

test "kwg_build: NWL20 rebuilt from its words is wolges' NWL20" {
    try expectRebuilds("NWL20", "english");
}

test "kwg_build: CSW24 rebuilt from its words is wolges' CSW24" {
    try expectRebuilds("CSW24", "english");
}

test "kwg_build: a word list's words, its definitions and marks left out" {
    const dist_bytes = try testdata.loadFile("letterdistributions/english");
    defer testing.allocator.free(dist_bytes);
    var ld = try LetterDistribution.parse(testing.allocator, "english", dist_bytes);
    defer ld.deinit(testing.allocator);
    const text = "\xef\xbb\xbf# a list\r\nAA a rough lava\r\naah\tto exclaim\r\n\r\nZAX# a tool\r\n+QI\r\nCARE,to be concerned\r\nAA\r\nA\r\nNAÏVE\r\nCO-OP\r\n// done\r\n";
    var report: ReadReport = undefined;
    var list = try readWords(testing.allocator, text, &ld, &report);
    defer list.deinit(testing.allocator);
    const w = list.words();
    try testing.expectEqual(@as(usize, 5), w.len()); // AA AAH CARE QI ZAX
    try testing.expectEqual(@as(usize, 5), report.words);
    try testing.expectEqual(@as(usize, 9), report.lines);
    try testing.expectEqual(@as(usize, 3), report.skipped);
    try testing.expectEqual(Skipped.Why.one_letter, report.examples[0].why);
    try testing.expectEqualStrings("A", report.examples[0].text);
    try testing.expectEqual(Skipped.Why.unknown_letter, report.examples[1].why);
    try testing.expectEqual(@as(usize, 10), report.examples[1].line);
    try testing.expectEqual(Skipped.Why.unknown_letter, report.examples[2].why); // CO-OP's hyphen
    var buf: [8]MachineLetter = undefined;
    const n = try ld.toMachineLetters("AAH", &buf);
    try testing.expectEqualSlices(MachineLetter, buf[0..n], w.get(1));
}
