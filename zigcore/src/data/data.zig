//! Loaded game data (letter distributions, word graphs, leave values), and
//! the interface through which the engine asks its adapter for file bytes.
//! The engine never opens files itself.

const std = @import("std");
const WinTable = @import("../montecarlo/sim.zig").WinTable;
const Allocator = std.mem.Allocator;
const tiles = @import("tiles.zig");
const kwg_mod = @import("kwg.zig");
const wmp_mod = @import("wmp.zig");
const wmp_maker = @import("wmp_maker.zig");
const rit_mod = @import("rit.zig");

pub const LoadError = error{ FileNotFound, ReadFailed, OutOfMemory };
pub const SaveError = error{WriteFailed};

/// A file the engine writes as it goes (a sim's rollout log), from
/// Source.createFn. Closed once, after the last write.
pub const Stream = struct {
    ctx: *anyopaque,
    writeFn: *const fn (ctx: *anyopaque, bytes: []const u8) SaveError!void,
    closeFn: *const fn (ctx: *anyopaque) void,

    pub fn write(self: Stream, bytes: []const u8) SaveError!void {
        return self.writeFn(self.ctx, bytes);
    }

    pub fn close(self: Stream) void {
        self.closeFn(self.ctx);
    }
};

/// Whether positions use a rack info table (see rit.zig): `auto` when
/// there is one for the lexicon and leaves, `always` making (and keeping)
/// one if there isn't, `never`.
pub const RackTables = enum { auto, always, never };

/// Supplied by the adapter. `load` returns the bytes of `rel_path` under
/// `data_path`, allocated with `gpa` and 4-byte aligned; the caller owns
/// them.
pub const Source = struct {
    ctx: *anyopaque,
    loadFn: *const fn (ctx: *anyopaque, gpa: Allocator, data_path: []const u8, rel_path: []const u8) LoadError![]align(4) u8,
    /// Optional: a big file mapped read-only (page-aligned), given back
    /// with unmapFn. Without it big files are read like the others.
    mapFn: ?*const fn (ctx: *anyopaque, data_path: []const u8, rel_path: []const u8) LoadError![]align(16) const u8 = null,
    unmapFn: ?*const fn (ctx: *anyopaque, bytes: []align(16) const u8) void = null,
    /// Optional: a file's size without reading it (FileNotFound if there
    /// is none), so that one too big is skipped unread. Without it the
    /// file is read to find out.
    sizeFn: ?*const fn (ctx: *anyopaque, data_path: []const u8, rel_path: []const u8) LoadError!u64 = null,
    /// Optional: writes a file the engine made, so that it is there next
    /// time (rack info tables). Without it they are not kept.
    saveFn: ?*const fn (ctx: *anyopaque, data_path: []const u8, rel_path: []const u8, bytes: []const u8) SaveError!void = null,
    /// Optional: creates the file at `path` (as the user gave it, not
    /// under the data path; emptied if it is there) to write as the
    /// engine goes. Without it, nothing is written that way.
    createFn: ?*const fn (ctx: *anyopaque, path: []const u8) SaveError!Stream = null,
    /// Optional: reads the file at `path` as the user gave it (not under
    /// the data path), allocated with `gpa`: a word list a lexicon is made
    /// from. Without it, no such file is read.
    readFn: ?*const fn (ctx: *anyopaque, gpa: Allocator, path: []const u8) LoadError![]align(4) u8 = null,
    /// Optional: removes a file under the data path, if it is there (a
    /// word map made from a lexicon's earlier word graph). Without it,
    /// such a file stays.
    removeFn: ?*const fn (ctx: *anyopaque, data_path: []const u8, rel_path: []const u8) SaveError!void = null,
    /// Optional: the memory the machine can still give, in bytes (null if
    /// it can't tell), so that a word map is made only where it fits.
    /// Without it, word maps are made whatever the memory.
    memoryFn: ?*const fn (ctx: *anyopaque) ?u64 = null,

    pub fn load(self: Source, gpa: Allocator, data_path: []const u8, rel_path: []const u8) LoadError![]align(4) u8 {
        return self.loadFn(self.ctx, gpa, data_path, rel_path);
    }

    /// A source with no files, for tests and builds without data.
    pub const empty: Source = .{ .ctx = undefined, .loadFn = loadNothing };

    fn loadNothing(_: *anyopaque, _: Allocator, _: []const u8, _: []const u8) LoadError![]align(4) u8 {
        return error.FileNotFound;
    }
};

pub const Error = LoadError || error{ InvalidData, InvalidName };

pub const Lexicon = struct {
    bytes: []align(4) u8,
    kwg: kwg_mod.Kwg,
    sibling_tiles: []u64 = &.{},
};

pub const WordMap = struct {
    bytes: []align(4) u8,
    wmp: wmp_mod.Wmp,
    /// When a position last asked for it (Store.word_map_clock).
    last_used: u64 = 0,
};

/// What a store did about a lexicon's word map, for an interface's log.
pub const WordMapEvent = union(enum) {
    /// About to read `rel` (or, with rel empty, to make one): what follows
    /// says how it went.
    loading: struct { name: []const u8, rel: []const u8 },
    /// Read from `rel`: `file_bytes` read, `bytes` once decompressed.
    read: struct { name: []const u8, rel: []const u8, file_bytes: u64, bytes: u64 },
    /// Made from the word graph; `saved` names the file it was written
    /// to (empty if the source can't save, or saving failed).
    made: struct { name: []const u8, bytes: u64, saved: []const u8 },
    /// Larger than the cap: the lexicon is played on its word graph.
    skipped: struct { name: []const u8, bytes: u64, max: u64 },
    /// No file, and none made (WordMapMode.read).
    none: struct { name: []const u8 },
    /// The position's letter distribution, `dist`, can't have a word map
    /// (a super game's four blanks): its games in the lexicon are played
    /// on the word graph. Said once for each lexicon and distribution.
    incompatible: struct { name: []const u8, dist: []const u8 },
    /// Given back to make room within the budget.
    dropped: struct { name: []const u8, bytes: u64, budget: u64 },
    /// No file, and making one would take more than `limit`, the share
    /// of the machine's free memory it may use: played on the word graph.
    no_room: struct { name: []const u8, limit: u64 },
};

pub const WordMapObserver = struct {
    ctx: *anyopaque,
    report: *const fn (ctx: *anyopaque, event: WordMapEvent) void,
};

/// How a store gets a lexicon's word map.
pub const WordMapMode = enum {
    /// Read lexica/<name>.wmp.zst or .wmp, else make it from the word
    /// graph.
    make,
    /// Only read it: making one takes several times its size in memory.
    read,
};

pub const Leaves = struct {
    bytes: []align(4) u8,
    klv: kwg_mod.Klv,
    /// The file's path under the data path (owned by the store).
    path: []const u8 = "",
};

pub const RackTable = struct {
    bytes: []align(16) const u8,
    mapped: bool,
    rit: rit_mod.Rit,
};

/// Everything loaded so far, by name. Entries live until deinit, so
/// pointers to them stay valid.
/// The share of the machine's free memory that making a word map may use,
/// leaving the rest to everything else.
const word_map_free_share: struct { num: u64, den: u64 } = .{ .num = 7, .den = 8 };

/// An allocator that refuses to hold more than `limit` bytes at once (and
/// says so in `refused`), counting what it was asked for. Single-threaded.
const LimitedAllocator = struct {
    child: Allocator,
    limit: u64,
    used: u64 = 0,
    refused: bool = false,

    fn allocator(self: *LimitedAllocator) Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    /// Whether `more` bytes fit; if not, it is refused.
    fn fits(self: *LimitedAllocator, more: usize) bool {
        if (self.used + more <= self.limit) return true;
        self.refused = true;
        return false;
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *LimitedAllocator = @ptrCast(@alignCast(ctx));
        if (!self.fits(len)) return null;
        const p = self.child.rawAlloc(len, alignment, ra) orelse return null;
        self.used += len;
        return p;
    }

    fn resize(ctx: *anyopaque, mem: []u8, alignment: std.mem.Alignment, new_len: usize, ra: usize) bool {
        const self: *LimitedAllocator = @ptrCast(@alignCast(ctx));
        if (new_len > mem.len and !self.fits(new_len - mem.len)) return false;
        if (!self.child.rawResize(mem, alignment, new_len, ra)) return false;
        self.used = self.used - mem.len + new_len;
        return true;
    }

    fn remap(ctx: *anyopaque, mem: []u8, alignment: std.mem.Alignment, new_len: usize, ra: usize) ?[*]u8 {
        const self: *LimitedAllocator = @ptrCast(@alignCast(ctx));
        if (new_len > mem.len and !self.fits(new_len - mem.len)) return null;
        const p = self.child.rawRemap(mem, alignment, new_len, ra) orelse return null;
        self.used = self.used - mem.len + new_len;
        return p;
    }

    fn free(ctx: *anyopaque, mem: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const self: *LimitedAllocator = @ptrCast(@alignCast(ctx));
        self.child.rawFree(mem, alignment, ra);
        self.used -= mem.len;
    }
};

pub const Store = struct {
    gpa: Allocator,
    source: Source,
    /// The path of the file that failed to load last, for error messages.
    last_path: [256]u8 = undefined,
    last_path_len: usize = 0,
    dists: std.StringHashMapUnmanaged(*tiles.LetterDistribution) = .empty,
    lexica: std.StringHashMapUnmanaged(*Lexicon) = .empty,
    leaves: std.StringHashMapUnmanaged(*Leaves) = .empty,
    peg: std.StringHashMapUnmanaged([]f64) = .empty,
    /// Word maps by lexicon; null for a lexicon that can't have one.
    word_maps: std.StringHashMapUnmanaged(?*WordMap) = .empty,
    /// The lexica and distributions ("<lexicon>/<distribution>") already
    /// said to be unable to have a word map: kept apart from word_maps, so
    /// that a lexicon's super games leave its other games their word map.
    word_maps_incompatible: std.StringHashMapUnmanaged(void) = .empty,
    win_table: ?*WinTable = null,
    rack_tables: std.StringHashMapUnmanaged(*RackTable) = .empty,
    /// The folder under lexica/gaddag/ that holds the word graphs and
    /// leaves, with its slash ("2024/"), or empty: Macondo's kwg path
    /// prefix (setKwgPrefix).
    kwg_prefix_buf: [65]u8 = undefined,
    kwg_prefix_len: usize = 0,
    /// Word maps: how they are got; the largest used, in bytes (0: any;
    /// a lexicon whose map is larger is played on its word graph); and
    /// the most kept at once (0: no limit), the least recently used given
    /// back to make room.
    word_map_mode: WordMapMode = .make,
    word_map_max_bytes: u64 = 0,
    word_map_budget: u64 = 0,
    word_map_clock: u64 = 0,
    /// Told what happens to word maps, if set.
    word_map_observer: ?WordMapObserver = null,
    /// What rack info tables are made with (rackInfoTable): the engine's
    /// Io, and how many tasks (the adapter sets the machine's cores).
    io: ?std.Io = null,
    table_threads: usize = 1,

    pub fn init(gpa: Allocator, source: Source) Store {
        return .{ .gpa = gpa, .source = source };
    }

    pub fn deinit(self: *Store) void {
        var d = self.dists.iterator();
        while (d.next()) |e| {
            self.gpa.free(e.key_ptr.*);
            e.value_ptr.*.deinit(self.gpa);
            self.gpa.destroy(e.value_ptr.*);
        }
        self.dists.deinit(self.gpa);
        var l = self.lexica.iterator();
        while (l.next()) |e| {
            self.gpa.free(e.key_ptr.*);
            self.gpa.free(e.value_ptr.*.bytes);
            self.gpa.free(e.value_ptr.*.sibling_tiles);
            self.gpa.destroy(e.value_ptr.*);
        }
        self.lexica.deinit(self.gpa);
        var v = self.leaves.iterator();
        while (v.next()) |e| {
            self.gpa.free(e.key_ptr.*);
            e.value_ptr.*.klv.deinit(self.gpa);
            self.gpa.free(e.value_ptr.*.bytes);
            self.gpa.destroy(e.value_ptr.*);
        }
        self.leaves.deinit(self.gpa);
        var p = self.peg.iterator();
        while (p.next()) |e| {
            self.gpa.free(e.key_ptr.*);
            self.gpa.free(e.value_ptr.*);
        }
        self.peg.deinit(self.gpa);
        var m = self.word_maps.iterator();
        while (m.next()) |e| {
            self.gpa.free(e.key_ptr.*);
            if (e.value_ptr.*) |wm| {
                wm.wmp.deinit(self.gpa);
                self.gpa.free(wm.bytes);
                self.gpa.destroy(wm);
            }
        }
        self.word_maps.deinit(self.gpa);
        var wi = self.word_maps_incompatible.keyIterator();
        while (wi.next()) |k| self.gpa.free(k.*);
        self.word_maps_incompatible.deinit(self.gpa);
        if (self.win_table) |t| self.gpa.destroy(t);
        var rt = self.rack_tables.iterator();
        while (rt.next()) |e| {
            self.gpa.free(e.key_ptr.*);
            self.freeTableBytes(e.value_ptr.*.bytes, e.value_ptr.*.mapped);
            self.gpa.destroy(e.value_ptr.*);
        }
        self.rack_tables.deinit(self.gpa);
        self.* = undefined;
    }

    /// The win probabilities sims score rollouts with. Go's engine reads
    /// them for NWL20 whatever the lexicon (strategy/NWL20/winpct.csv,
    /// then the NWL23 and default folders).
    pub fn winTable(self: *Store, data_path: []const u8) Error!*const WinTable {
        if (self.win_table) |t| return t;
        var buf: [128]u8 = undefined;
        for (strategyDirs("NWL20")) |dir| {
            const bytes = self.loadFile(data_path, "{s}", .{try strategyPath(&buf, dir, "winpct.csv")}) catch |err| switch (err) {
                error.FileNotFound => continue,
                else => return err,
            };
            defer self.gpa.free(bytes);
            const t = try self.gpa.create(WinTable);
            errdefer self.gpa.destroy(t);
            t.parse(bytes) catch return error.InvalidData;
            self.win_table = t;
            return t;
        }
        return error.FileNotFound;
    }

    /// The rack info table of lexicon `name` with `leaves`, per `mode`:
    /// lexica/<lexicon>.<leaves>.zrit, used only if it was made from these
    /// word graph and leave files; with `always`, made on every core if
    /// there is none (about 20 s and 2.3 GB for English) and saved if the
    /// source can. Null if there is none to use.
    pub fn rackInfoTable(self: *Store, data_path: []const u8, name: []const u8, lex: *const Lexicon, leaves: *const Leaves, word_map: *const wmp_mod.Wmp, ld: *const tiles.LetterDistribution, mode: RackTables) Error!?*const rit_mod.Rit {
        if (mode == .never) return null;
        if (!validName(name)) return error.InvalidName;
        var buf: [128]u8 = undefined;
        const rel = try fmtName(&buf, "lexica/{s}.{s}.zrit", .{ name, leavesStem(leaves.path) });
        if (self.rack_tables.get(rel)) |t| return &t.rit;

        var bytes: []align(16) const u8 = &.{};
        var mapped = false;
        if (self.loadTableBytes(data_path, rel)) |loaded| {
            bytes = loaded.bytes;
            mapped = loaded.mapped;
            const ok = if (rit_mod.Rit.init(bytes)) |r| r.madeFrom(lex.bytes, leaves.bytes) else |_| false;
            if (!ok) {
                self.freeTableBytes(bytes, mapped);
                bytes = &.{};
            }
        } else |err| if (err != error.FileNotFound) return err;
        if (bytes.len == 0) {
            if (mode != .always) return null;
            const made = rit_mod.make(self.gpa, .{
                .ld = ld,
                .kwg_bytes = lex.bytes,
                .klv = &leaves.klv,
                .klv_bytes = leaves.bytes,
                .word_map = word_map,
            }, self.io, self.table_threads) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return null,
            };
            if (self.source.saveFn) |save| save(self.source.ctx, data_path, rel, made) catch {};
            bytes = made;
            mapped = false;
        }
        errdefer self.freeTableBytes(bytes, mapped);
        const t = try self.gpa.create(RackTable);
        errdefer self.gpa.destroy(t);
        t.* = .{ .bytes = bytes, .mapped = mapped, .rit = rit_mod.Rit.init(bytes) catch unreachable };
        const key = try self.gpa.dupe(u8, rel);
        errdefer self.gpa.free(key);
        try self.rack_tables.put(self.gpa, key, t);
        return &t.rit;
    }

    fn loadTableBytes(self: *Store, data_path: []const u8, rel: []const u8) LoadError!struct { bytes: []align(16) const u8, mapped: bool } {
        self.setLastPath(rel);
        if (self.source.mapFn) |map| return .{ .bytes = try map(self.source.ctx, data_path, rel), .mapped = true };
        const raw = try self.source.load(self.gpa, data_path, rel);
        defer self.gpa.free(raw);
        const copy = try self.gpa.alignedAlloc(u8, .@"16", raw.len);
        @memcpy(copy, raw);
        return .{ .bytes = copy, .mapped = false };
    }

    fn freeTableBytes(self: *Store, bytes: []align(16) const u8, mapped: bool) void {
        if (bytes.len == 0) return;
        if (mapped) {
            if (self.source.unmapFn) |unmap| unmap(self.source.ctx, bytes);
        } else {
            self.gpa.free(bytes);
        }
    }

    fn setLastPath(self: *Store, rel: []const u8) void {
        const n = @min(rel.len, self.last_path.len);
        @memcpy(self.last_path[0..n], rel[0..n]);
        self.last_path_len = n;
    }

    pub fn lastPath(self: *const Store) []const u8 {
        return self.last_path[0..self.last_path_len];
    }

    fn loadFile(self: *Store, data_path: []const u8, comptime fmt: []const u8, args: anytype) Error![]align(4) u8 {
        const rel = std.fmt.bufPrint(&self.last_path, fmt, args) catch return error.InvalidName;
        self.last_path_len = rel.len;
        return self.source.load(self.gpa, data_path, rel);
    }

    /// A letter distribution by (case-insensitive) name.
    pub fn distribution(self: *Store, data_path: []const u8, name: []const u8) Error!*tiles.LetterDistribution {
        var lower_buf: [64]u8 = undefined;
        if (name.len > lower_buf.len or !validName(name)) return error.InvalidName;
        const lower = std.ascii.lowerString(&lower_buf, name);
        if (self.dists.get(lower)) |d| return d;

        const bytes = try self.loadFile(data_path, "letterdistributions/{s}", .{lower});
        defer self.gpa.free(bytes);
        const ld = try self.gpa.create(tiles.LetterDistribution);
        errdefer self.gpa.destroy(ld);
        ld.* = tiles.LetterDistribution.parse(self.gpa, lower, bytes) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidData,
        };
        errdefer ld.deinit(self.gpa);
        const key = try self.gpa.dupe(u8, lower);
        errdefer self.gpa.free(key);
        try self.dists.put(self.gpa, key, ld);
        return ld;
    }

    /// Sets the folder under lexica/gaddag/ that holds the word graphs and
    /// leaves (empty: lexica/gaddag/ itself). Set it before loading any.
    pub fn setKwgPrefix(self: *Store, prefix: []const u8) error{InvalidName}!void {
        if (prefix.len == 0) {
            self.kwg_prefix_len = 0;
            return;
        }
        if (!validName(prefix)) return error.InvalidName;
        @memcpy(self.kwg_prefix_buf[0..prefix.len], prefix);
        self.kwg_prefix_buf[prefix.len] = '/';
        self.kwg_prefix_len = prefix.len + 1;
    }

    pub fn kwgPrefix(self: *const Store) []const u8 {
        return self.kwg_prefix_buf[0..self.kwg_prefix_len];
    }

    /// A lexicon's word graph, lexica/gaddag/<prefix><name>.kwg.
    pub fn lexicon(self: *Store, data_path: []const u8, name: []const u8) Error!*Lexicon {
        if (!validName(name)) return error.InvalidName;
        if (self.lexica.get(name)) |l| return l;

        const bytes = try self.loadFile(data_path, "lexica/gaddag/{s}{s}.kwg", .{ self.kwgPrefix(), name });
        errdefer self.gpa.free(bytes);
        const lex = try self.gpa.create(Lexicon);
        errdefer self.gpa.destroy(lex);
        lex.* = .{ .bytes = bytes, .kwg = kwg_mod.Kwg.init(bytes) catch return error.InvalidData };
        lex.sibling_tiles = try lex.kwg.buildSiblingTiles(self.gpa);
        errdefer self.gpa.free(lex.sibling_tiles);
        lex.kwg.sibling_tiles = lex.sibling_tiles;
        const key = try self.gpa.dupe(u8, name);
        errdefer self.gpa.free(key);
        try self.lexica.put(self.gpa, key, lex);
        return lex;
    }

    /// A lexicon of no words, for a game with none (OMGNums, whose plays
    /// are equations): its word graph accepts nothing.
    pub fn emptyLexicon(self: *Store) Error!*Lexicon {
        const name = "<no words>";
        if (self.lexica.get(name)) |l| return l;
        const kwg_build = @import("kwg_build.zig");
        const nodes = kwg_build.build(self.gpa, .{ .letters = &.{}, .ends = &.{} }, .gaddawg) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.TooBig => unreachable,
        };
        const bytes: []align(4) u8 = std.mem.sliceAsBytes(nodes);
        errdefer self.gpa.free(bytes);
        const lex = try self.gpa.create(Lexicon);
        errdefer self.gpa.destroy(lex);
        lex.* = .{ .bytes = bytes, .kwg = kwg_mod.Kwg.init(bytes) catch return error.InvalidData };
        const key = try self.gpa.dupe(u8, name);
        errdefer self.gpa.free(key);
        try self.lexica.put(self.gpa, key, lex);
        return lex;
    }

    /// A lexicon's alpha DAWG for WordSmog, lexica/gaddag/<prefix><name>.kad
    /// (data/alpha.zig): its word graph flagged alpha, kept with the
    /// lexica as "<name>.kad".
    pub fn alphaLexicon(self: *Store, data_path: []const u8, name: []const u8) Error!*Lexicon {
        if (!validName(name)) return error.InvalidName;
        var key_buf: [80]u8 = undefined;
        const key_text = std.fmt.bufPrint(&key_buf, "{s}.kad", .{name}) catch return error.InvalidName;
        if (self.lexica.get(key_text)) |l| return l;

        const bytes = try self.loadFile(data_path, "lexica/gaddag/{s}{s}.kad", .{ self.kwgPrefix(), name });
        errdefer self.gpa.free(bytes);
        const lex = try self.gpa.create(Lexicon);
        errdefer self.gpa.destroy(lex);
        lex.* = .{ .bytes = bytes, .kwg = kwg_mod.Kwg.init(bytes) catch return error.InvalidData };
        lex.kwg.alpha = true;
        const key = try self.gpa.dupe(u8, key_text);
        errdefer self.gpa.free(key);
        try self.lexica.put(self.gpa, key, lex);
        return lex;
    }

    /// A lexicon's word map (MAGPIE's format): lexica/<name>.wmp.zst
    /// (zstd), else lexica/<name>.wmp, else made from the word graph in
    /// memory (WordMapMode.make); null if there is none, it is larger than
    /// word_map_max_bytes, or `ld` can't have one. Made for a 15x15 board,
    /// as Go and MAGPIE make them.
    ///
    /// With a word_map_budget, maps not asked for lately are given back to
    /// make room: call it only when no position holds a word map from this
    /// store but the ones it asks for (the engine sets positions between
    /// searches, having let the last one go).
    pub fn wordMap(self: *Store, data_path: []const u8, name: []const u8, lex: *const Lexicon, ld: *const tiles.LetterDistribution) Error!?*const wmp_mod.Wmp {
        if (!validName(name)) return error.InvalidName;
        // Whether `ld` can have one is the distribution's, not the
        // lexicon's: checked before the lexicon's map is looked up or got.
        wmp_mod.checkCompatible(ld, 15) catch {
            var key_buf: [256]u8 = undefined;
            const both = std.fmt.bufPrint(&key_buf, "{s}/{s}", .{ name, ld.name }) catch return null;
            if (!self.word_maps_incompatible.contains(both)) {
                const key = try self.gpa.dupe(u8, both);
                errdefer self.gpa.free(key);
                try self.word_maps_incompatible.put(self.gpa, key, {});
                self.tell(.{ .incompatible = .{ .name = name, .dist = ld.name } });
            }
            return null;
        };
        self.word_map_clock += 1;
        if (self.word_maps.get(name)) |wm| {
            const w = wm orelse return null;
            w.last_used = self.word_map_clock;
            return &w.wmp;
        }

        const key = try self.gpa.dupe(u8, name);
        errdefer self.gpa.free(key);
        const read = try self.readWordMap(data_path, name);
        const bytes: []align(4) u8 = switch (read) {
            .bytes => |b| b,
            .too_big => |size| {
                self.tell(.{ .skipped = .{ .name = name, .bytes = size, .max = self.word_map_max_bytes } });
                try self.word_maps.put(self.gpa, key, null);
                return null;
            },
            .missing => made: {
                if (self.word_map_mode == .read) {
                    self.tell(.{ .none = .{ .name = name } });
                    try self.word_maps.put(self.gpa, key, null);
                    return null;
                }
                self.tell(.{ .loading = .{ .name = name, .rel = "" } });
                const b = switch (try self.makeWordMap(lex, ld)) {
                    .bytes => |b| b,
                    .no_room => |limit| {
                        self.tell(.{ .no_room = .{ .name = name, .limit = limit } });
                        try self.word_maps.put(self.gpa, key, null);
                        return null;
                    },
                    // This distribution can't have a word map.
                    .incompatible => {
                        self.tell(.{ .none = .{ .name = name } });
                        try self.word_maps.put(self.gpa, key, null);
                        return null;
                    },
                };
                if (self.word_map_max_bytes > 0 and b.len > self.word_map_max_bytes) {
                    self.tell(.{ .skipped = .{ .name = name, .bytes = b.len, .max = self.word_map_max_bytes } });
                    self.gpa.free(b);
                    try self.word_maps.put(self.gpa, key, null);
                    return null;
                }
                // Kept, so that the next session reads it (tens of ms)
                // rather than making it again (a second or more).
                var rel_buf: [128]u8 = undefined;
                const rel = try fmtName(&rel_buf, "lexica/{s}.wmp", .{name});
                const saved = if (self.source.saveFn) |save| if (save(self.source.ctx, data_path, rel, b)) rel else |_| "" else "";
                self.tell(.{ .made = .{ .name = name, .bytes = b.len, .saved = saved } });
                break :made b;
            },
        };
        errdefer self.gpa.free(bytes);
        self.makeRoomForWordMap(bytes.len);
        const wm = try self.gpa.create(WordMap);
        errdefer self.gpa.destroy(wm);
        wm.* = .{ .bytes = bytes, .last_used = self.word_map_clock, .wmp = wmp_mod.Wmp.init(self.gpa, bytes) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidData,
        } };
        errdefer wm.wmp.deinit(self.gpa);
        try self.word_maps.put(self.gpa, key, wm);
        return &wm.wmp;
    }

    const WordMapRead = union(enum) { bytes: []align(4) u8, too_big: u64, missing };

    pub const MadeWordMap = union(enum) {
        /// The word map file's bytes (the store's allocator's).
        bytes: []align(4) u8,
        /// Making it would have taken more than this many bytes.
        no_room: u64,
        /// The distribution can't have one.
        incompatible,
    };

    /// Makes a lexicon's word map (for a 15x15 board) from its word graph,
    /// within word_map_free_share of the memory the source says is free:
    /// making one takes several times its size (NWL23's, 122 MB, takes
    /// 720 MB), more than a small machine has.
    pub fn makeWordMap(self: *Store, lex: *const Lexicon, ld: *const tiles.LetterDistribution) Allocator.Error!MadeWordMap {
        const free = if (self.source.memoryFn) |f| f(self.source.ctx) else null;
        var limited: LimitedAllocator = .{
            .child = self.gpa,
            .limit = if (free) |f| f / word_map_free_share.den * word_map_free_share.num else std.math.maxInt(u64),
        };
        const b = wmp_maker.makeFromKwg(limited.allocator(), lex.kwg, ld, 15) catch |e| switch (e) {
            error.OutOfMemory => return if (limited.refused) .{ .no_room = limited.limit } else error.OutOfMemory,
            else => return .incompatible,
        };
        return .{ .bytes = b };
    }

    fn tell(self: *const Store, event: WordMapEvent) void {
        if (self.word_map_observer) |o| o.report(o.ctx, event);
    }

    /// A word map's file: the compressed one, else the plain one, unless
    /// larger than word_map_max_bytes (checked before reading it where the
    /// source can tell).
    fn readWordMap(self: *Store, data_path: []const u8, name: []const u8) Error!WordMapRead {
        const max = self.word_map_max_bytes;
        var zbuf: [128]u8 = undefined;
        const zrel = try fmtName(&zbuf, "lexica/{s}.wmp.zst", .{name});
        self.tell(.{ .loading = .{ .name = name, .rel = zrel } });
        if (self.loadFile(data_path, "{s}", .{zrel})) |packed_bytes| {
            defer self.gpa.free(packed_bytes);
            const header = zstdHeader(packed_bytes) orelse return error.InvalidData;
            const size = header.content_size orelse return error.InvalidData;
            if (max > 0 and size > max) return .{ .too_big = size };
            // Room made before it is in memory.
            self.makeRoomForWordMap(@intCast(size));
            // The decompressor wants a block's room past the end.
            const roomy = try self.gpa.alignedAlloc(u8, .of(u32), @intCast(size + zstd.block_size_max));
            const n = unzstd(packed_bytes, roomy, header) catch |err| {
                self.gpa.free(roomy);
                return err;
            };
            if (n != size) {
                self.gpa.free(roomy);
                return error.InvalidData;
            }
            self.tell(.{ .read = .{ .name = name, .rel = zrel, .file_bytes = packed_bytes.len, .bytes = n } });
            if (self.gpa.resize(roomy, n)) return .{ .bytes = roomy[0..n] };
            defer self.gpa.free(roomy);
            const out = try self.gpa.alignedAlloc(u8, .of(u32), n);
            @memcpy(out, roomy[0..n]);
            return .{ .bytes = out };
        } else |err| if (err != error.FileNotFound) return err;
        var buf: [128]u8 = undefined;
        const rel = try fmtName(&buf, "lexica/{s}.wmp", .{name});
        if (self.source.sizeFn) |sizeOf| {
            if (max > 0 or self.word_map_budget > 0) {
                const size = sizeOf(self.source.ctx, data_path, rel) catch |err| switch (err) {
                    error.FileNotFound => return .missing,
                    else => |e| return e,
                };
                if (max > 0 and size > max) return .{ .too_big = size };
                self.makeRoomForWordMap(@intCast(size));
            }
        }
        self.tell(.{ .loading = .{ .name = name, .rel = rel } });
        const bytes = self.loadFile(data_path, "{s}", .{rel}) catch |err| switch (err) {
            error.FileNotFound => return .missing,
            else => |e| return e,
        };
        if (max > 0 and bytes.len > max) {
            self.gpa.free(bytes);
            return .{ .too_big = bytes.len };
        }
        self.tell(.{ .read = .{ .name = name, .rel = rel, .file_bytes = bytes.len, .bytes = bytes.len } });
        return .{ .bytes = bytes };
    }

    /// Gives back the word maps asked for least lately until `incoming`
    /// more bytes fit the budget (or none are left).
    fn makeRoomForWordMap(self: *Store, incoming: usize) void {
        const budget = self.word_map_budget;
        if (budget == 0) return;
        while (true) {
            var total: u64 = incoming;
            var oldest: ?[]const u8 = null;
            var oldest_used: u64 = std.math.maxInt(u64);
            var it = self.word_maps.iterator();
            while (it.next()) |e| {
                const w = e.value_ptr.* orelse continue;
                total += w.bytes.len;
                if (w.last_used < oldest_used) {
                    oldest_used = w.last_used;
                    oldest = e.key_ptr.*;
                }
            }
            if (total <= budget) return;
            const name = oldest orelse return;
            const kv = self.word_maps.fetchRemove(name).?;
            const w = kv.value.?;
            self.tell(.{ .dropped = .{ .name = kv.key, .bytes = w.bytes.len, .budget = budget } });
            w.wmp.deinit(self.gpa);
            self.gpa.free(w.bytes);
            self.gpa.destroy(w);
            self.gpa.free(kv.key);
        }
    }

    /// Leave values from the file at `rel` under `data_path`, cached by path.
    fn leaveFile(self: *Store, data_path: []const u8, rel: []const u8) Error!*Leaves {
        if (self.leaves.get(rel)) |l| return l;

        const bytes = try self.loadFile(data_path, "{s}", .{rel});
        errdefer self.gpa.free(bytes);
        const lv = try self.gpa.create(Leaves);
        errdefer self.gpa.destroy(lv);
        lv.* = .{
            .bytes = bytes,
            .klv = kwg_mod.Klv.init(self.gpa, bytes) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.InvalidData,
            },
        };
        errdefer lv.klv.deinit(self.gpa);
        const key = try self.gpa.dupe(u8, rel);
        errdefer self.gpa.free(key);
        try self.leaves.put(self.gpa, key, lv);
        lv.path = key;
        return lv;
    }

    /// The leave values a game in lexicon `name` is played with, or null if
    /// there are none (plays are then valued by score alone). Searched as
    /// Macondo's dataloaders.LeavesFileForLexicon does: the lexicon's own
    /// lexica/gaddag/<name>.klv2, then that of the lexicon it borrows from
    /// (CSW19 uses CSW24's), then the legacy strategy folders. `super`
    /// asks for the SuperCrosswordGame leaves (super-<name>.klv2).
    pub fn leavesFor(self: *Store, data_path: []const u8, name: []const u8, super: bool) Error!?*Leaves {
        if (!validName(name)) return error.InvalidName;
        const prefix = if (super) "super-" else "";
        const def = defaultForLexicon(name);
        var buf: [128]u8 = undefined;
        if (self.leaveFile(data_path, try fmtName(&buf, "lexica/gaddag/{s}{s}{s}.klv2", .{ self.kwgPrefix(), prefix, name }))) |l| {
            return l;
        } else |err| if (err != error.FileNotFound) return err;
        if (def.len > 0 and !std.mem.eql(u8, def, name)) {
            if (self.leaveFile(data_path, try fmtName(&buf, "lexica/gaddag/{s}{s}{s}.klv2", .{ self.kwgPrefix(), prefix, def }))) |l| {
                return l;
            } else |err| if (err != error.FileNotFound) return err;
        }
        const legacy = if (super) "super-leaves.klv2" else "leaves.klv2";
        for (strategyDirs(name)) |dir| {
            if (self.leaveFile(data_path, try strategyPath(&buf, dir, legacy))) |l| {
                return l;
            } else |err| if (err != error.FileNotFound) return err;
        }
        return null;
    }

    /// The leave values a player chose by file name, as Macondo's
    /// LeavesFileForLexicon reads its leavefile: "" or "leaves.klv2" the
    /// lexicon's own (leavesFor), "super-leaves.klv2" its
    /// SuperCrosswordGame leaves, any other name a file in the lexicon's
    /// strategy folders (strategyDirs). Error.FileNotFound if there is none.
    pub fn namedLeaves(self: *Store, data_path: []const u8, name: []const u8, file: []const u8) Error!*Leaves {
        if (file.len == 0 or std.mem.eql(u8, file, "leaves.klv2") or std.mem.eql(u8, file, "super-leaves.klv2")) {
            return try self.leavesFor(data_path, name, file.len > 0 and file[0] == 's') orelse error.FileNotFound;
        }
        if (!validName(name) or !validFileName(file)) return error.InvalidName;
        var buf: [128]u8 = undefined;
        for (strategyDirs(name)) |dir| {
            if (self.leaveFile(data_path, try strategyPath(&buf, dir, file))) |l| {
                return l;
            } else |err| if (err != error.FileNotFound) return err;
        }
        return error.FileNotFound;
    }

    /// A pre-endgame table a player chose by file name, from the
    /// lexicon's strategy folders as Macondo's StratFileForLexicon finds
    /// it, or `none`, no table. Error.FileNotFound if there is none.
    pub fn namedPreEndgame(self: *Store, data_path: []const u8, name: []const u8, file: []const u8) Error![]const f64 {
        if (!validName(name) or !validFileName(file)) return error.InvalidName;
        if (std.mem.eql(u8, file, "none")) return &.{};
        var buf: [128]u8 = undefined;
        for (strategyDirs(name)) |dir| {
            if (self.pegFile(data_path, try strategyPath(&buf, dir, file))) |v| {
                return v;
            } else |err| if (err != error.FileNotFound) return err;
        }
        return error.FileNotFound;
    }

    /// Pre-endgame equity adjustments for lexicon `name`, indexed by tiles
    /// in the bag after the play plus 7 (preendgame.json in the strategy
    /// folders). Empty if there are none.
    pub fn preEndgameValues(self: *Store, data_path: []const u8, name: []const u8) Error![]const f64 {
        if (!validName(name)) return error.InvalidName;
        var buf: [128]u8 = undefined;
        for (strategyDirs(name)) |dir| {
            if (self.pegFile(data_path, try strategyPath(&buf, dir, "preendgame.json"))) |v| {
                return v;
            } else |err| if (err != error.FileNotFound) return err;
        }
        return &.{};
    }

    fn pegFile(self: *Store, data_path: []const u8, rel: []const u8) Error![]const f64 {
        if (self.peg.get(rel)) |v| return v;
        const bytes = try self.loadFile(data_path, "{s}", .{rel});
        defer self.gpa.free(bytes);
        const parsed = std.json.parseFromSlice([]f64, self.gpa, bytes, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidData,
        };
        defer parsed.deinit();
        const values = try self.gpa.dupe(f64, parsed.value);
        errdefer self.gpa.free(values);
        const key = try self.gpa.dupe(u8, rel);
        errdefer self.gpa.free(key);
        try self.peg.put(self.gpa, key, values);
        return values;
    }
};

/// The name a rack info table gives its leaves: the leave file's name
/// without extension, or for the legacy strategy files (leaves.klv2) their
/// folder's. Two leave files can share a name; a table is used only for
/// the files it was made from in any case.
/// A leave file's name for reports: its stem, or the folder of a
/// `<lexicon>/leaves.klv2`.
pub fn leavesStem(path: []const u8) []const u8 {
    const base = std.fs.path.basename(path);
    const stem = base[0 .. std.mem.lastIndexOfScalar(u8, base, '.') orelse base.len];
    if (!std.mem.endsWith(u8, stem, "leaves")) return stem;
    const dir = std.fs.path.dirname(path) orelse return stem;
    return std.fs.path.basename(dir);
}

/// The strategy folders searched for a lexicon's files, in order: its own,
/// the one of the lexicon it borrows from, and "default". Port of
/// dataloaders.StratFileForLexicon, which for a lexicon that borrows from
/// none looks in strategy/ itself second (the empty name here).
fn strategyDirs(name: []const u8) [3][]const u8 {
    return .{ name, defaultForLexicon(name), "default" };
}

fn strategyPath(buf: *[128]u8, dir: []const u8, file: []const u8) error{InvalidName}![]const u8 {
    if (dir.len == 0) return fmtName(buf, "strategy/{s}", .{file});
    return fmtName(buf, "strategy/{s}/{s}", .{ dir, file });
}

fn fmtName(buf: *[128]u8, comptime fmt: []const u8, args: anytype) error{InvalidName}![]const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch error.InvalidName;
}

/// The lexicon whose strategy files and leaves a lexicon without its own
/// uses. Port of dataloaders.defaultForLexicon.
pub fn defaultForLexicon(name: []const u8) []const u8 {
    const table = [_]struct { []const u8, []const u8 }{
        // SOWPODS is Collins' old list; OSPD and OWL are North America's
        // older lists, and WOW a list made from NWL.
        .{ "CSW", "CSW24" },     .{ "SOWPODS", "CSW24" }, .{ "TWL", "NWL23" },
        .{ "NWL", "NWL23" },     .{ "NSWL", "NWL23" },    .{ "OSPD", "NWL23" },
        .{ "OWL", "NWL23" },     .{ "WOW", "NWL23" },     .{ "ECWL", "ECWL" },
        .{ "CEL", "ECWL" },      .{ "RD", "RD29" },       .{ "NSF", "NSF23" },
        .{ "FRA", "FRA24" },     .{ "DISC", "DISC2" },    .{ "OSPS", "OSPS50" },
        .{ "FILE", "FILE2017" },
    };
    for (table) |e| {
        if (std.mem.startsWith(u8, name, e[0])) return e[1];
    }
    return "";
}

/// Names become file names: no path separators or dots allowed.
/// A data file's name: a name (validName) with dots, none first, so it
/// stays in its folder.
fn validFileName(file: []const u8) bool {
    if (file.len == 0 or file.len > 64 or file[0] == '.') return false;
    for (file) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.')) return false;
    }
    return true;
}

pub fn validName(name: []const u8) bool {
    if (name.len == 0 or name.len > 64) return false;
    for (name) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-')) return false;
    }
    return true;
}

const zstd = std.compress.zstd;

/// A zstd frame's header, or null if `bytes` doesn't start one.
fn zstdHeader(bytes: []const u8) ?zstd.Decompress.Frame.Zstandard.Header {
    if (bytes.len < 4 or std.mem.readInt(u32, bytes[0..4], .little) != @backingInt(zstd.Decompress.Frame.Magic.zstandard)) return null;
    var r: std.Io.Reader = .fixed(bytes[4..]);
    return zstd.Decompress.Frame.Zstandard.Header.decode(&r) catch null;
}

/// Decompresses the zstd frame `bytes` into `out` (a block larger than the
/// content), returning the content's length.
fn unzstd(bytes: []const u8, out: []u8, header: zstd.Decompress.Frame.Zstandard.Header) error{InvalidData}!usize {
    var in: std.Io.Reader = .fixed(bytes);
    // The whole output is the window: no buffer of its own.
    const window = @max(zstd.default_window_len, @min(header.windowSize() orelse 0, std.math.maxInt(u32)));
    var d: zstd.Decompress = .init(&in, &.{}, .{ .window_len = @intCast(window) });
    var w: std.Io.Writer = .fixed(out);
    return d.reader.streamRemaining(&w) catch error.InvalidData;
}

// Tests ----------------------------------------------------------------------

const testing = std.testing;

/// A data source serving a fixed set of files from memory.
const MemSource = struct {
    files: []const struct { []const u8, []const u8 },
    /// Every path asked for, in order, joined by spaces.
    asked: std.ArrayList(u8) = .empty,
    /// Whether it tells a file's size without reading it.
    sizes: bool = false,

    fn source(self: *MemSource) Source {
        return .{ .ctx = self, .loadFn = load, .sizeFn = if (self.sizes) size else null };
    }

    fn size(ctx: *anyopaque, _: []const u8, rel: []const u8) LoadError!u64 {
        const self: *MemSource = @ptrCast(@alignCast(ctx));
        for (self.files) |f| {
            if (std.mem.eql(u8, f[0], rel)) return f[1].len;
        }
        return error.FileNotFound;
    }

    fn load(ctx: *anyopaque, gpa: Allocator, _: []const u8, rel: []const u8) LoadError![]align(4) u8 {
        const self: *MemSource = @ptrCast(@alignCast(ctx));
        self.asked.appendSlice(testing.allocator, rel) catch return error.OutOfMemory;
        self.asked.append(testing.allocator, ' ') catch return error.OutOfMemory;
        for (self.files) |f| {
            if (std.mem.eql(u8, f[0], rel)) {
                const out = try gpa.alignedAlloc(u8, .of(u32), f[1].len);
                @memcpy(out, f[1]);
                return out;
            }
        }
        return error.FileNotFound;
    }
};

/// The smallest leave file: a two-node word graph and no leaves.
const empty_klv = std.mem.toBytes([_]u32{ 2, is_end, is_end, 0 });
const is_end: u32 = kwg_mod.is_end_bit;

test "lexicons borrow from" {
    try testing.expectEqualStrings("CSW24", defaultForLexicon("CSW19"));
    try testing.expectEqualStrings("NWL23", defaultForLexicon("TWL06"));
    try testing.expectEqualStrings("NWL23", defaultForLexicon("NSWL20"));
    try testing.expectEqualStrings("NWL23", defaultForLexicon("WOW24"));
    try testing.expectEqualStrings("CSW24", defaultForLexicon("SOWPODS"));
    try testing.expectEqualStrings("NWL23", defaultForLexicon("OSPD4"));
    try testing.expectEqualStrings("NWL23", defaultForLexicon("OWL2"));
    try testing.expectEqualStrings("OSPS50", defaultForLexicon("OSPS49"));
    try testing.expectEqualStrings("ECWL", defaultForLexicon("CEL"));
    try testing.expectEqualStrings("FILE2017", defaultForLexicon("FILE2017"));
    try testing.expectEqualStrings("", defaultForLexicon("America"));
}

test "leave files are searched in Macondo's order" {
    var mem: MemSource = .{ .files = &.{
        .{ "lexica/gaddag/CSW24.klv2", &empty_klv },
        .{ "lexica/gaddag/super-NWL23.klv2", &empty_klv },
        .{ "strategy/default/leaves.klv2", &empty_klv },
    } };
    defer mem.asked.deinit(testing.allocator);
    var store: Store = .init(testing.allocator, mem.source());
    defer store.deinit();

    // Its own.
    const csw = (try store.leavesFor("d", "CSW24", false)).?;
    // Borrowed: CSW19 has none of its own.
    try testing.expectEqual(csw, (try store.leavesFor("d", "CSW19", false)).?);
    // SuperCrosswordGame leaves, borrowed.
    _ = (try store.leavesFor("d", "NSWL20", true)).?;
    // None anywhere but the legacy default folder.
    _ = (try store.leavesFor("d", "America", false)).?;
    // None at all.
    try testing.expectEqual(null, try store.leavesFor("d", "America", true));
    try testing.expectEqualStrings("lexica/gaddag/CSW24.klv2 " ++
        "lexica/gaddag/CSW19.klv2 " ++
        "lexica/gaddag/super-NSWL20.klv2 lexica/gaddag/super-NWL23.klv2 " ++
        "lexica/gaddag/America.klv2 strategy/America/leaves.klv2 strategy/leaves.klv2 strategy/default/leaves.klv2 " ++
        "lexica/gaddag/super-America.klv2 strategy/America/super-leaves.klv2 strategy/super-leaves.klv2 strategy/default/super-leaves.klv2 ", mem.asked.items);
}

test "word graphs and leaves under a kwg path prefix" {
    var mem: MemSource = .{ .files = &.{
        .{ "lexica/gaddag/2024/CSW24.klv2", &empty_klv },
    } };
    defer mem.asked.deinit(testing.allocator);
    var store: Store = .init(testing.allocator, mem.source());
    defer store.deinit();
    try testing.expectError(error.InvalidName, store.setKwgPrefix("../x"));
    try store.setKwgPrefix("2024");
    _ = (try store.leavesFor("d", "CSW24", false)).?;
    try testing.expectError(error.FileNotFound, store.lexicon("d", "CSW24"));
    try testing.expectEqualStrings("lexica/gaddag/2024/CSW24.klv2 lexica/gaddag/2024/CSW24.kwg ", mem.asked.items);
}

/// A zstd frame of one uncompressed block holding `data` (under 128 KB).
fn rawZstd(gpa: Allocator, data: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, &.{ 0x28, 0xB5, 0x2F, 0xFD });
    // Single segment, a four-byte content size.
    try out.append(gpa, 0xA0);
    try out.appendSlice(gpa, &std.mem.toBytes(std.mem.nativeToLittle(u32, @intCast(data.len))));
    // The last block, raw.
    const block: u32 = @intCast((data.len << 3) | 1);
    try out.appendSlice(gpa, std.mem.toBytes(std.mem.nativeToLittle(u32, block))[0..3]);
    try out.appendSlice(gpa, data);
    return out.toOwnedSlice(gpa);
}

fn smallWordMap(words: []const []const u8) ![]align(4) u8 {
    const testdata = @import("../testing/testdata.zig");
    const ld_bytes = try testdata.loadFile("letterdistributions/english");
    defer testing.allocator.free(ld_bytes);
    var ld = try tiles.LetterDistribution.parse(testing.allocator, "english", ld_bytes);
    defer ld.deinit(testing.allocator);
    var list: wmp_maker.WordList = .{};
    defer list.deinit(testing.allocator);
    for (words) |w| {
        var mls: [16]u8 = undefined;
        for (w, 0..) |c, i| mls[i] = c - 'A' + 1;
        try list.append(testing.allocator, mls[0..w.len]);
    }
    return wmp_maker.make(testing.allocator, &list, &ld, 15);
}

fn testDistribution(name: []const u8) !tiles.LetterDistribution {
    const testdata = @import("../testing/testdata.zig");
    var rel_buf: [64]u8 = undefined;
    const ld_bytes = try testdata.loadFile(try std.fmt.bufPrint(&rel_buf, "letterdistributions/{s}", .{name}));
    defer testing.allocator.free(ld_bytes);
    return tiles.LetterDistribution.parse(testing.allocator, name, ld_bytes);
}

test "word maps: a distribution that can't have one leaves the lexicon's to the others" {
    const a = try smallWordMap(&.{ "CAT", "ACT", "CARE", "RACE" });
    defer testing.allocator.free(a);
    var mem: MemSource = .{ .sizes = true, .files = &.{.{ "lexica/AAA.wmp", a }} };
    defer mem.asked.deinit(testing.allocator);
    var store: Store = .init(testing.allocator, mem.source());
    defer store.deinit();
    store.word_map_mode = .read;
    const Seen = struct {
        said: std.ArrayList(u8) = .empty,
        fn report(ctx: *anyopaque, e: WordMapEvent) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const w = switch (e) {
                .incompatible => |i| std.fmt.allocPrint(testing.allocator, "{s} not for {s}; ", .{ i.name, i.dist }),
                .read => |r| std.fmt.allocPrint(testing.allocator, "{s} read; ", .{r.name}),
                else => return,
            } catch return;
            defer testing.allocator.free(w);
            self.said.appendSlice(testing.allocator, w) catch {};
        }
    };
    var seen: Seen = .{};
    defer seen.said.deinit(testing.allocator);
    store.word_map_observer = .{ .ctx = &seen, .report = Seen.report };
    const lex: *const Lexicon = undefined;
    var english = try testDistribution("english");
    defer english.deinit(testing.allocator);
    var super = try testDistribution("english_super");
    defer super.deinit(testing.allocator);

    // A super game first (its four blanks): none, said once, and nothing
    // read; then the lexicon's other games get its map, and the super
    // game still has none.
    try testing.expectEqual(null, try store.wordMap("d", "AAA", lex, &super));
    try testing.expectEqual(null, try store.wordMap("d", "AAA", lex, &super));
    try testing.expectEqualStrings("", mem.asked.items);
    _ = (try store.wordMap("d", "AAA", lex, &english)).?;
    try testing.expectEqual(null, try store.wordMap("d", "AAA", lex, &super));
    try testing.expectEqualStrings("AAA not for english_super; AAA read; ", seen.said.items);
}

test "word maps: compressed or not, too big, made room for" {
    const a = try smallWordMap(&.{ "CAT", "ACT", "CARE", "RACE" });
    defer testing.allocator.free(a);
    const b = try smallWordMap(&.{ "DOG", "GOD", "TAB", "BAT", "PEAR", "REAP" });
    defer testing.allocator.free(b);
    const b_zst = try rawZstd(testing.allocator, b);
    defer testing.allocator.free(b_zst);
    var mem: MemSource = .{ .sizes = true, .files = &.{
        .{ "lexica/AAA.wmp", a },
        .{ "lexica/BBB.wmp.zst", b_zst },
    } };
    defer mem.asked.deinit(testing.allocator);
    var store: Store = .init(testing.allocator, mem.source());
    defer store.deinit();
    store.word_map_mode = .read;
    // Read only: no word graph is looked at. The distribution is, for
    // whether it can have a word map.
    const lex: *const Lexicon = undefined;
    var english = try testDistribution("english");
    defer english.deinit(testing.allocator);
    const ld = &english;

    // The compressed one, decompressed; the plain one; none.
    const wb = (try store.wordMap("d", "BBB", lex, ld)).?;
    try testing.expectEqualSlices(u8, b, store.word_maps.get("BBB").?.?.bytes);
    _ = wb;
    _ = (try store.wordMap("d", "AAA", lex, ld)).?;
    try testing.expectEqual(null, try store.wordMap("d", "CCC", lex, ld));
    try testing.expectEqualStrings("lexica/BBB.wmp.zst lexica/AAA.wmp.zst lexica/AAA.wmp lexica/CCC.wmp.zst lexica/CCC.wmp ", mem.asked.items);

    // Larger than the cap: not read (its size is known), played without.
    var capped: Store = .init(testing.allocator, mem.source());
    defer capped.deinit();
    capped.word_map_mode = .read;
    capped.word_map_max_bytes = @min(a.len, b.len) - 1;
    mem.asked.clearRetainingCapacity();
    try testing.expectEqual(null, try capped.wordMap("d", "AAA", lex, ld));
    try testing.expectEqual(null, try capped.wordMap("d", "BBB", lex, ld));
    // The compressed file's header says how big it is: read, not
    // decompressed; the plain file not read at all.
    try testing.expectEqualStrings("lexica/AAA.wmp.zst lexica/BBB.wmp.zst ", mem.asked.items);

    // Room for one: the other is given back, and read again when asked.
    var tight: Store = .init(testing.allocator, mem.source());
    defer tight.deinit();
    tight.word_map_mode = .read;
    tight.word_map_budget = @max(a.len, b.len);
    _ = (try tight.wordMap("d", "AAA", lex, ld)).?;
    _ = (try tight.wordMap("d", "BBB", lex, ld)).?;
    try testing.expect(tight.word_maps.get("AAA") == null);
    try testing.expect(tight.word_maps.get("BBB").? != null);
    mem.asked.clearRetainingCapacity();
    _ = (try tight.wordMap("d", "AAA", lex, ld)).?;
    try testing.expect(tight.word_maps.get("BBB") == null);
    try testing.expectEqualStrings("lexica/AAA.wmp.zst lexica/AAA.wmp ", mem.asked.items);
}

test "a limited allocator refuses past its limit, and counts what is freed" {
    var limited: LimitedAllocator = .{ .child = testing.allocator, .limit = 1000 };
    const a = limited.allocator();
    const x = try a.alloc(u8, 600);
    try testing.expectError(error.OutOfMemory, a.alloc(u8, 600));
    try testing.expect(limited.refused);
    a.free(x);
    try testing.expectEqual(0, limited.used);
    // Growing counts too.
    limited.refused = false;
    var y = try a.alloc(u8, 400);
    y = try a.realloc(y, 900);
    try testing.expectEqual(900, limited.used);
    try testing.expectError(error.OutOfMemory, a.realloc(y, 1100));
    try testing.expect(limited.refused);
    a.free(y);
    try testing.expectEqual(0, limited.used);
}

test "pre-endgame values" {
    var mem: MemSource = .{ .files = &.{
        .{ "strategy/NWL23/preendgame.json", "[0, -8, 0.5]" },
        .{ "strategy/default/preendgame.json", "[]" },
        .{ "strategy/default/other_preendgame.json", "[0, 4]" },
        .{ "strategy/CSW24/preendgame.json", "[1, oops]" },
    } };
    defer mem.asked.deinit(testing.allocator);
    var store: Store = .init(testing.allocator, mem.source());
    defer store.deinit();

    try testing.expectEqualSlices(f64, &.{ 0, -8, 0.5 }, try store.preEndgameValues("d", "NWL23"));
    // Borrowed from NWL23.
    try testing.expectEqualSlices(f64, &.{ 0, -8, 0.5 }, try store.preEndgameValues("d", "TWL06"));
    // The default folder's.
    try testing.expectEqual(0, (try store.preEndgameValues("d", "FRA20")).len);
    try testing.expectError(error.InvalidData, store.preEndgameValues("d", "CSW21"));
    // By name, or none at all.
    try testing.expectEqualSlices(f64, &.{ 0, 4 }, try store.namedPreEndgame("d", "FRA20", "other_preendgame.json"));
    try testing.expectEqual(0, (try store.namedPreEndgame("d", "NWL23", "none")).len);
    try testing.expectError(error.FileNotFound, store.namedPreEndgame("d", "NWL23", "other.json"));
}
