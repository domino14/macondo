//! The engine: its options and state, `handle` (which takes each SIU
//! command to the code for it), identify, setoption, position, load,
//! word maps, and the plumbing of searches run in the background.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const data = @import("../data/data.zig");
const tiles = @import("../data/tiles.zig");
const kwg_build = @import("../data/kwg_build.zig");
const ml_evaluator = @import("../ml/evaluator.zig");
const cross_set = @import("../board/cross_set.zig");
const move_mod = @import("../board/move.zig");
const Position = @import("../board/position.zig").Position;
const movegen = @import("../movegen/movegen.zig");
const Move = @import("../board/move.zig").Move;
const game_mod = @import("../game/game.zig");
const endgame = @import("../endgame/endgame.zig");
const zobrist_mod = @import("../endgame/zobrist.zig");
const ttable = @import("../endgame/ttable.zig");
const peg = @import("../preendgame/peg.zig");
const practical = @import("../preendgame/practical.zig");

const fail = @import("params.zig").fail;
const specParam = @import("params.zig").specParam;
const Params = @import("params.zig").Params;
const writeRack = @import("params.zig").writeRack;
const writeKebab = @import("params.zig").writeKebab;
const parseRack = @import("params.zig").parseRack;
const goGen = @import("gen.zig").goGen;
const printRawMoves = @import("gen.zig").printRawMoves;
const printMoves = @import("gen.zig").printMoves;
const goSim = @import("sim.zig").goSim;
const goEndgame = @import("endgame.zig").goEndgame;
const goPeg = @import("peg.zig").goPeg;
const goInfer = @import("infer.zig").goInfer;
const miniSim = @import("infer.zig").miniSim;
const InferSearch = @import("infer.zig").InferSearch;
const autoplay = @import("autoplay.zig").autoplay;
const autoplayer = @import("autoplay.zig").autoplayer;
const goTurn = @import("autoplay.zig").goTurn;
const goAuto = @import("autoplay.zig").goAuto;
const AutoPlayer = @import("autoplay.zig").AutoPlayer;
const result = @import("results.zig").result;
const playMove = @import("results.zig").playMove;
const takeBack = @import("results.zig").takeBack;
const printCgp = @import("results.zig").printCgp;
const printCrossSets = @import("results.zig").printCrossSets;
const printWinPct = @import("results.zig").printWinPct;
const printMlVector = @import("results.zig").printMlVector;
const printMlEval = @import("results.zig").printMlEval;
const printLeave = @import("results.zig").printLeave;
const transcript = @import("testing.zig").transcript;
const TestEngine = @import("testing.zig").TestEngine;

pub const engine_name = "MacondoZig";
pub const engine_author = "César del Solar";
pub const protocol_version = "0.3";

pub const threads_max = 512;
const hash_mb_max = 65536;

pub const Options = struct {
    threads: u32 = 1,
    hash_mb: u32 = 256,
    /// Owned by the engine's allocator.
    data_path: []u8,
    /// The lexicon and letter distribution of positions whose CGP names
    /// none (owned; empty: the CGP reader's defaults).
    lexicon: []u8 = &.{},
    distribution: []u8 = &.{},
    /// The leave file and pre-endgame table positions are valued with, by
    /// name from the lexicon's strategy folders (owned; empty: the
    /// lexicon's own).
    leave_file: []u8 = &.{},
    peg_file: []u8 = &.{},
    /// Use word maps in the best-play search (making them if missing).
    word_maps: bool = true,
    /// The opponent's rack is full whatever the CGP knows of it
    /// (Position.full_racks), as in a game.
    full_racks: bool = true,
    /// Use rack info tables (see data.RackTables): auto, true (make one
    /// if missing), false.
    rack_tables: data.RackTables = .auto,
    /// The value net: its name (owned; empty: none) and version, ONNX
    /// Runtime's library (owned; empty: the usual name) and the net's
    /// threads (0: ONNX Runtime's default).
    model: []u8 = &.{},
    model_version: []u8 = &.{},
    onnx_library: []u8 = &.{},
    onnx_threads: u32 = 0,
    /// A Triton server's HTTP address (owned; empty: the net runs on ONNX
    /// Runtime in the engine) and whether requests to it are gzipped.
    triton_url: []u8 = &.{},
    triton_gzip: bool = false,
};

/// What the adapter should do after a command.
pub const Status = enum { @"continue", quit };

pub const Error = Writer.Error || Allocator.Error;

pub const Engine = struct {
    gpa: Allocator,
    /// For running searches in the background and their workers: the
    /// engine does no I/O through it.
    io: std.Io,
    version: []const u8,
    options: Options,
    store: data.Store,
    position: ?Position = null,
    /// `position ... earlier <cgp>`: the position right after the
    /// opponent's play before their last, for two-turn reads (`carry`).
    earlier: ?Position = null,
    /// Where responses go: from the command loop and from a search running
    /// in the background, one at a time.
    out: *Writer,
    out_mutex: std.Io.Mutex = .init,
    /// When the store began loading the word map it reports on next.
    word_map_started: ?std.Io.Clock.Timestamp = null,
    search: ?*Background = null,
    /// The bots `autoplay ... log` plays (set with `autoplayer`).
    autoplayers: [2]AutoPlayer = .{ .{}, .{} },
    /// The last search, once finished: `result` queries read it. Kept
    /// until the next position, go or siunewgame.
    finished: ?*Background = null,
    /// The last `go infer`, made with `keep 1` and finished, kept for `go
    /// sim lastread` until the next `go infer` or siunewgame (whatever
    /// positions and other searches come between), or until a sim deals
    /// from it: at most one read is kept. position_key is a hash of the
    /// current position's command, as the read's own key is of the
    /// position it read.
    last_read: ?*Background = null,
    position_key: u64 = 0,
    /// The cross-set cache `play` and `position ... moves` update the
    /// board with (made on first use; its keys include the word graph, so
    /// positions can share it).
    cross_cache: ?cross_set.Cache = null,
    /// The endgame's position keys (made for the board's size on first
    /// use, or loaded with the ZobristFile option) and table.
    zobrist: ?zobrist_mod.Zobrist = null,
    /// The endgame threads' caches, kept between solves.
    endgame_workspace: ?endgame.Workspace = null,
    tt: ttable.Table = .{},
    /// Whose entries the endgame table holds (quickTable): the quick
    /// searches' of one lexicon, letter distribution and board, or 0
    /// (none yet, or a `go endgame`'s).
    tt_quick: u64 = 0,
    /// The nested pre-endgames' results, kept from one `go peg` to the
    /// next (peg.NestedCache).
    peg_cache: peg.NestedCache = .{},
    /// The same for the practical model.
    practical_cache: practical.Cache = .{},
    /// What runs the value net (set by the adapter; null: none).
    ml_backend: ?ml_evaluator.Backend = null,
    /// The backend for a net on a Triton server (option TritonUrl).
    triton_backend: ?ml_evaluator.Backend = null,

    /// `source` is how the engine reads data files; see data.Source.
    /// Responses are written to `out`, and flushed after each command and
    /// each line a background search writes.
    pub fn init(gpa: Allocator, io: std.Io, version: []const u8, source: data.Source, out: *Writer) Allocator.Error!Engine {
        return .{
            .gpa = gpa,
            .io = io,
            .version = version,
            .options = .{ .data_path = try gpa.dupe(u8, "./data") },
            .store = st: {
                var s: data.Store = .init(gpa, source);
                s.io = io;
                break :st s;
            },
            .out = out,
        };
    }

    pub fn deinit(self: *Engine) void {
        self.stopSearch();
        self.dropFinished();
        self.dropRead();
        if (self.cross_cache) |*c| c.deinit(self.gpa);
        if (self.zobrist) |*z| z.deinit(self.gpa);
        if (self.endgame_workspace) |*w| w.deinit();
        self.tt.deinit(self.gpa);
        self.peg_cache.deinit(self.gpa);
        self.practical_cache.deinit(self.gpa);
        self.store.deinit();
        self.gpa.free(self.options.data_path);
        self.gpa.free(self.options.lexicon);
        self.gpa.free(self.options.distribution);
        self.gpa.free(self.options.leave_file);
        self.gpa.free(self.options.peg_file);
        self.gpa.free(self.options.model);
        self.gpa.free(self.options.model_version);
        self.gpa.free(self.options.onnx_library);
        self.gpa.free(self.options.triton_url);
        self.* = undefined;
    }

    /// Writes a line to the engine's output (the adapter's own errors),
    /// between whatever a background search writes.
    pub fn writeLine(self: *Engine, line: []const u8) Writer.Error!void {
        self.out_mutex.lockUncancelable(self.io);
        defer self.out_mutex.unlock(self.io);
        try self.out.writeAll(line);
        try self.out.writeAll("\n");
        try self.out.flush();
    }

    /// Waits for the search running in the background, if any, to finish
    /// and write its bestmove.
    pub fn waitSearch(self: *Engine) void {
        const s = self.search orelse return;
        if (s.future) |*f| f.await(self.io);
        self.dropFinished();
        if (s.kind == .infer) {
            const rs: *InferSearch = @alignCast(@fieldParentPtr("bg", s));
            self.dropRead();
            if (rs.keep) self.last_read = s;
        }
        self.finished = s;
        self.search = null;
    }

    /// Frees the last search's results (but for the last read's, which
    /// last_read keeps).
    fn dropFinished(self: *Engine) void {
        const s = self.finished orelse return;
        self.finished = null;
        if (s != self.last_read) s.destroy(s);
    }

    /// Frees the last read (unless `result` queries still read it).
    pub fn dropRead(self: *Engine) void {
        const s = self.last_read orelse return;
        self.last_read = null;
        if (s != self.finished) s.destroy(s);
    }

    /// Stops the search running in the background, if any, and waits for
    /// it to write its bestmove.
    pub fn stopSearch(self: *Engine) void {
        const s = self.search orelse return;
        s.requestStop();
        self.waitSearch();
    }

    /// Runs `bg` in the background as the engine's search (without
    /// concurrency, here, the command waiting for it). Called with the
    /// output locked: the search's writes come once the command lets go.
    pub fn startSearch(self: *Engine, bg: *Background, comptime run: fn (*Background) void) void {
        self.search = bg;
        bg.future = self.io.concurrent(run, .{bg}) catch null;
        if (bg.future == null) {
            self.out_mutex.unlock(self.io);
            defer self.out_mutex.lockUncancelable(self.io);
            run(bg);
            self.waitSearch();
        }
    }

    /// Handles one input line (without its trailing newline), writing the
    /// response lines to the engine's output. While a search runs in the
    /// background only stop, isready and quit are taken.
    pub fn handle(self: *Engine, line: []const u8) Error!Status {
        var tokens = std.mem.tokenizeAny(u8, line, " \t\r");
        const cmd = tokens.next() orelse return .@"continue";
        if (std.mem.eql(u8, cmd, "quit")) {
            self.stopSearch();
            return .quit;
        }
        if (std.mem.eql(u8, cmd, "stop")) {
            if (self.search) |s| s.requestStop();
            return .@"continue";
        }
        self.out_mutex.lockUncancelable(self.io);
        defer self.out_mutex.unlock(self.io);
        defer self.out.flush() catch {};
        const out = self.out;
        // Under the output lock: a search marks itself done before it lets
        // go of the lock that wrote its bestmove, so a command sent after
        // the bestmove is never refused as busy.
        if (self.search) |s| {
            if (s.done.load(.acquire)) self.waitSearch();
        }
        if (self.search != null and !std.mem.eql(u8, cmd, "isready")) {
            try fail(out, "busy", cmd);
            return .@"continue";
        }

        if (std.mem.eql(u8, cmd, "siu")) {
            try self.identify(out);
        } else if (std.mem.eql(u8, cmd, "isready")) {
            // Every command but a background search finishes before the
            // next is read, and a search doesn't hold this up.
            try out.writeAll("readyok\n");
        } else if (std.mem.eql(u8, cmd, "setoption")) {
            try self.setOption(tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "position")) {
            try self.setPosition(tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "siunewgame")) {
            // Nothing else is kept from game to game that a position
            // doesn't key.
            self.dropFinished();
            self.dropRead();
        } else if (std.mem.eql(u8, cmd, "go")) {
            self.dropFinished();
            try self.go(tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "result")) {
            try result(self, tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "load")) {
            try self.load(tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "wordmap")) {
            try self.makeWordMaps(tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "lexicon")) {
            try self.makeLexicon(tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "autoplay")) {
            try autoplay(self, tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "autoplayer")) {
            try autoplayer(self, tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "gen")) {
            if (std.mem.eql(u8, tokens.rest(), "raw")) try printRawMoves(self, out) else try printMoves(self, out);
        } else if (std.mem.eql(u8, cmd, "crosssets")) {
            try printCrossSets(self, out);
        } else if (std.mem.eql(u8, cmd, "leave")) {
            try printLeave(self, tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "winpct")) {
            try printWinPct(self, tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "minisim")) {
            try miniSim(self, tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "play")) {
            try playMove(self, tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "takeback")) {
            try takeBack(self, tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "cgp")) {
            try printCgp(self, out);
        } else if (std.mem.eql(u8, cmd, "mlvec")) {
            try printMlVector(self, tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "mleval")) {
            try printMlEval(self, tokens.rest(), out);
        } else {
            try fail(out, "unknown-command", cmd);
        }
        return .@"continue";
    }

    fn identify(self: *Engine, out: *Writer) Writer.Error!void {
        try out.print("id name {s} {s}\n", .{ engine_name, self.version });
        try out.print("id author {s}\n", .{engine_author});
        try out.print("id protocol siu {s}\n", .{protocol_version});
        try out.writeAll("capability gen sim infer endgame peg auto stream stop seed top\n");
        try out.writeAll("results heatmap scores lanes followups tiles outcomes pegtiles leave leaves leavetiles\n");
        try out.print("option name Threads type spin default 1 min 1 max {d}\n", .{threads_max});
        try out.print("option name EndgameHash type spin default 256 min 1 max {d}\n", .{hash_mb_max});
        try out.writeAll("option name DataPath type string default ./data\n");
        try out.writeAll("option name KWGPathPrefix type string default <empty>\n");
        try out.writeAll("option name Lexicon type string default NWL23\n");
        try out.writeAll("option name LetterDistribution type string default english\n");
        try out.writeAll("option name Leaves type string default <empty>\n");
        try out.writeAll("option name PreEndgameTable type string default <empty>\n");
        try out.writeAll("option name WordMaps type combo default true var true var read var false\n");
        try out.writeAll("option name WordMapMaxMB type spin default 0 min 0 max 65536\n");
        try out.writeAll("option name WordMapBudgetMB type spin default 0 min 0 max 1048576\n");
        try out.writeAll("option name RackTables type combo default auto var auto var true var false\n");
        try out.writeAll("option name FullRacks type check default true\n");
        try out.writeAll("option name Model type string default <empty>\n");
        try out.writeAll("option name ModelVersion type string default 1\n");
        try out.writeAll("option name OnnxRuntimeLib type string default <empty>\n");
        try out.writeAll("option name OnnxThreads type spin default 0 min 0 max 512\n");
        try out.writeAll("option name TritonUrl type string default <empty>\n");
        try out.writeAll("option name TritonCompression type combo default none var none var gzip\n");
        try out.writeAll("siuok\n");
    }

    /// `args` is the rest of the line after `setoption`:
    /// `name <Name> value <value...>`. Names are case-insensitive; a value
    /// is the rest of the line.
    fn setOption(self: *Engine, args: []const u8, out: *Writer) Error!void {
        var tokens = std.mem.tokenizeAny(u8, args, " \t\r");
        const name_kw = tokens.next() orelse return fail(out, "bad-option", "");
        if (!std.ascii.eqlIgnoreCase(name_kw, "name")) return fail(out, "bad-option", "");
        // The name's words, up to `value`, run together.
        var name_buf: [64]u8 = undefined;
        var name_len: usize = 0;
        var value: []const u8 = "";
        while (tokens.next()) |t| {
            if (std.ascii.eqlIgnoreCase(t, "value")) {
                value = std.mem.trim(u8, tokens.rest(), " \t\r");
                break;
            }
            if (name_len + t.len > name_buf.len) return fail(out, "bad-option", "");
            for (t, 0..) |ch, i| name_buf[name_len + i] = std.ascii.toLower(ch);
            name_len += t.len;
        }
        const name = name_buf[0..name_len];
        if (name.len == 0) return fail(out, "bad-option", name);
        // A string option that can be empty is cleared by `value <empty>`
        // (UCI's way) or by no value at all; the rest need one.
        const clearable = for ([_][]const u8{ "kwgpathprefix", "lexicon", "letterdistribution", "leaves", "preendgametable", "model", "modelversion", "onnxruntimelib", "tritonurl" }) |n| {
            if (std.mem.eql(u8, name, n)) break true;
        } else false;
        if (std.mem.eql(u8, value, "<empty>")) value = "";
        if (value.len == 0 and !clearable) return fail(out, "bad-option", name);

        if (std.mem.eql(u8, name, "threads")) {
            self.options.threads = parseSpin(value, 1, threads_max) orelse return fail(out, "bad-value", name);
        } else if (std.mem.eql(u8, name, "endgamehash")) {
            const mb = parseSpin(value, 1, hash_mb_max) orelse return fail(out, "bad-value", name);
            // A new size: the table goes, and the next search that uses it
            // makes it anew (a sim's endgame leaves keep the one there is).
            if (mb != self.options.hash_mb) {
                self.tt.deinit(self.gpa);
                self.tt = .{};
            }
            self.options.hash_mb = mb;
        } else if (std.mem.eql(u8, name, "fullracks")) {
            self.options.full_racks = parseCheck(value) orelse return fail(out, "bad-value", name);
        } else if (std.mem.eql(u8, name, "wordmaps")) {
            // true: read the word map, else make it; read: only read it
            // (a bot with no memory to spare for making one); false: none.
            if (std.ascii.eqlIgnoreCase(value, "read")) {
                self.options.word_maps = true;
                self.store.word_map_mode = .read;
            } else {
                self.options.word_maps = parseCheck(value) orelse return fail(out, "bad-value", name);
                self.store.word_map_mode = .make;
            }
        } else if (std.mem.eql(u8, name, "wordmapmaxmb")) {
            // A lexicon whose word map is larger is played on its word
            // graph alone (0: any size).
            const mb = parseSpin(value, 0, 65536) orelse return fail(out, "bad-value", name);
            self.store.word_map_max_bytes = @as(u64, mb) << 20;
        } else if (std.mem.eql(u8, name, "wordmapbudgetmb")) {
            // The most word maps kept at once; the least recently used are
            // given back to make room (0: no limit).
            const mb = parseSpin(value, 0, 1048576) orelse return fail(out, "bad-value", name);
            self.store.word_map_budget = @as(u64, mb) << 20;
        } else if (std.mem.eql(u8, name, "racktables")) {
            if (std.ascii.eqlIgnoreCase(value, "auto")) {
                self.options.rack_tables = .auto;
            } else if (std.ascii.eqlIgnoreCase(value, "true")) {
                self.options.rack_tables = .always;
            } else if (std.ascii.eqlIgnoreCase(value, "false")) {
                self.options.rack_tables = .never;
            } else return fail(out, "bad-value", name);
        } else if (std.mem.eql(u8, name, "zobristfile")) {
            // Debug: the endgame's position keys from a file (the Go
            // engine's Zobrist.Dump), for comparing searches node for node.
            const bytes = self.store.source.load(self.gpa, "", value) catch return fail(out, "data-not-found", value);
            defer self.gpa.free(bytes);
            const z = zobrist_mod.Zobrist.fromJson(self.gpa, bytes) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.BadZobrist => return fail(out, "data-invalid", value),
            };
            if (self.zobrist) |*old| old.deinit(self.gpa);
            self.zobrist = z;
        } else if (std.mem.eql(u8, name, "datapath")) {
            try replace(self.gpa, &self.options.data_path, value);
        } else if (std.mem.eql(u8, name, "kwgpathprefix")) {
            // The folder under lexica/gaddag/ with the word graphs and
            // leaves (Macondo's kwg path prefix).
            self.store.setKwgPrefix(value) catch return fail(out, "bad-value", name);
        } else if (std.mem.eql(u8, name, "lexicon")) {
            try replace(self.gpa, &self.options.lexicon, value);
        } else if (std.mem.eql(u8, name, "letterdistribution")) {
            try replace(self.gpa, &self.options.distribution, value);
        } else if (std.mem.eql(u8, name, "leaves")) {
            try replace(self.gpa, &self.options.leave_file, value);
        } else if (std.mem.eql(u8, name, "preendgametable")) {
            try replace(self.gpa, &self.options.peg_file, value);
        } else if (std.mem.eql(u8, name, "model")) {
            try replace(self.gpa, &self.options.model, value);
        } else if (std.mem.eql(u8, name, "modelversion")) {
            try replace(self.gpa, &self.options.model_version, value);
        } else if (std.mem.eql(u8, name, "onnxruntimelib")) {
            try replace(self.gpa, &self.options.onnx_library, value);
        } else if (std.mem.eql(u8, name, "onnxthreads")) {
            self.options.onnx_threads = parseSpin(value, 0, 512) orelse return fail(out, "bad-value", name);
        } else if (std.mem.eql(u8, name, "tritonurl")) {
            try replace(self.gpa, &self.options.triton_url, value);
        } else if (std.mem.eql(u8, name, "tritoncompression")) {
            if (std.ascii.eqlIgnoreCase(value, "gzip")) {
                self.options.triton_gzip = true;
            } else if (std.ascii.eqlIgnoreCase(value, "none")) {
                self.options.triton_gzip = false;
            } else return fail(out, "bad-value", name);
        } else {
            try fail(out, "unknown-option", name);
        }
    }

    /// Writes the error line for a failed data load.
    pub fn dataError(self: *Engine, err: data.Error, out: *Writer) Error!void {
        switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.FileNotFound => try fail(out, "data-not-found", self.store.lastPath()),
            error.ReadFailed => try fail(out, "data-read-failed", self.store.lastPath()),
            error.InvalidData => try fail(out, "data-invalid", self.store.lastPath()),
            error.InvalidName => try fail(out, "bad-name", ""),
        }
    }

    /// `position cgp <CGP> [moves <move> ... [rack.<tiles>]] [earlier
    /// <CGP>]`. A position that fails leaves none.
    fn setPosition(self: *Engine, args: []const u8, out: *Writer) Error!void {
        self.position = null;
        self.earlier = null;
        self.position_key = 0;
        self.dropFinished();
        const trimmed = std.mem.trim(u8, args, " \t\r");
        if (!std.mem.startsWith(u8, trimmed, "cgp ")) return fail(out, "bad-position", "expected position cgp <cgp>");
        var text = trimmed["cgp ".len..];
        // The earlier position, for two-turn reads: the opponent's play
        // before their last is its last move.
        var earlier: ?Position = null;
        if (std.mem.indexOf(u8, text, " earlier ")) |i| {
            earlier = try self.parseCgp(text[i + " earlier ".len ..], out) orelse return;
            if (earlier.?.last_move == null) return fail(out, "bad-position", "earlier-without-last-move");
            text = text[0..i];
        }
        var moves: []const u8 = "";
        if (std.mem.indexOf(u8, text, " moves ")) |i| {
            moves = text[i + " moves ".len ..];
            text = text[0..i];
        }
        var p = try self.parseCgp(text, out) orelse return;
        var it = std.mem.tokenizeAny(u8, moves, " \t\r");
        while (it.next()) |m| {
            self.applyMove(&p, m, it.peek() == null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.BadMove => return fail(out, "bad-move", m),
            };
        }
        self.position = p;
        self.earlier = earlier;
        self.position_key = std.hash.Wyhash.hash(0, trimmed) | 1;
    }

    /// A CGP as the engine's options read it; null (the error written) if
    /// it is refused.
    fn parseCgp(self: *Engine, text: []const u8, out: *Writer) Error!?Position {
        var p: Position = undefined;
        // Word maps loaded, skipped or given back are said as they happen.
        self.store.word_map_observer = .{ .ctx = self, .report = reportWordMap };
        p.fromCgpWith(text, &self.store, self.options.data_path, .{
            .word_maps = self.options.word_maps,
            .rack_tables = self.options.rack_tables,
            .default_lexicon = if (self.options.lexicon.len > 0) self.options.lexicon else null,
            .default_distribution = if (self.options.distribution.len > 0) self.options.distribution else null,
            .leave_file = if (self.options.leave_file.len > 0) self.options.leave_file else null,
            .peg_file = if (self.options.peg_file.len > 0) self.options.peg_file else null,
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.FileNotFound, error.ReadFailed, error.InvalidData, error.InvalidName => |e| {
                try self.dataError(e, out);
                return null;
            },
            else => |e| {
                try out.writeAll("info string error bad-position ");
                try writeKebab(out, @errorName(e));
                try out.writeAll("\n");
                return null;
            },
        };
        p.full_racks = self.options.full_racks;
        return p;
    }

    /// `info string wordmap <lexicon> ...`: what the store did about a word
    /// map (written while a command holds the output).
    fn reportWordMap(ctx: *anyopaque, event: data.WordMapEvent) void {
        const self: *Engine = @ptrCast(@alignCast(ctx));
        const out = self.out;
        const mb = struct {
            fn of(bytes: u64) u64 {
                return (bytes + (1 << 19)) >> 20;
            }
        }.of;
        switch (event) {
            .loading => {
                self.word_map_started = std.Io.Clock.Timestamp.now(self.io, .awake);
                return;
            },
            .read => |e| out.print("info string wordmap {s} read {s} {d} MB ({d} MB in memory) in {d} ms\n", .{ e.name, e.rel, mb(e.file_bytes), mb(e.bytes), self.wordMapMs() }) catch {},
            .made => |e| if (e.saved.len > 0)
                out.print("info string wordmap {s} made from the word graph, {d} MB, in {d} ms, written to {s}\n", .{ e.name, mb(e.bytes), self.wordMapMs(), e.saved }) catch {}
            else
                out.print("info string wordmap {s} made from the word graph, {d} MB, in {d} ms\n", .{ e.name, mb(e.bytes), self.wordMapMs() }) catch {},
            .skipped => |e| out.print("info string wordmap {s} skipped: {d} MB, over the {d} MB limit; played on the word graph\n", .{ e.name, mb(e.bytes), mb(e.max) }) catch {},
            .none => |e| out.print("info string wordmap {s} none: played on the word graph\n", .{e.name}) catch {},
            .incompatible => |e| out.print("info string wordmap {s} none for {s}: its tiles can't have one; played on the word graph\n", .{ e.name, e.dist }) catch {},
            .dropped => |e| out.print("info string wordmap {s} dropped ({d} MB, least recently used) to stay within {d} MB\n", .{ e.name, mb(e.bytes), mb(e.budget) }) catch {},
            .no_room => |e| out.print("info string wordmap {s} not made: it needs more than the {d} MB of free memory it may use; played on the word graph\n", .{ e.name, mb(e.limit) }) catch {},
        }
    }

    fn wordMapMs(self: *const Engine) i64 {
        const started = self.word_map_started orelse return 0;
        return started.durationTo(std.Io.Clock.Timestamp.now(self.io, .awake)).raw.toMilliseconds();
    }

    /// Plays `text` (a `moves` entry) at `p`: a tile play as `play` does,
    /// a pass, exchange or phony as a turn without a score. A play takes
    /// its tiles off what is known of the mover's rack, a phony adds those
    /// it shows, and an exchange leaves nothing known. `rack.<tiles>`
    /// (`last` only) gives the rack of the player then on turn.
    fn applyMove(self: *Engine, p: *Position, text: []const u8, last: bool) (Allocator.Error || error{BadMove})!void {
        if (std.mem.startsWith(u8, text, "rack.")) {
            if (!last) return error.BadMove;
            const rack = parseRack(p.dist, text["rack.".len..]) orelse return error.BadMove;
            // From the tiles neither the board nor the other rack holds.
            p.racks[0] = .{};
            const free = p.unseenRack(0);
            for (0..p.dist.size) |i| {
                if (@as(u32, rack.counts[i]) + p.racks[1].counts[i] > free.counts[i]) return error.BadMove;
            }
            p.racks[0] = rack;
            return;
        }
        var parsed = move_mod.parse(text, p.dist, p.board.dim) catch return error.BadMove;
        try parsed.resolveOn(&p.board);
        if (parsed.move.kind == .play and !parsed.phony) {
            if (self.cross_cache == null) self.cross_cache = try .init(self.gpa, cross_set.Cache.default_index_bits);
            _ = p.playMove(&parsed, &self.cross_cache.?) orelse return error.BadMove;
            return;
        }
        // A phony's tiles were seen: they are on the mover's rack, each
        // letter at least as many times as the phony shows it.
        if (parsed.phony) {
            var shown = move_mod.parse(text["phony.".len..], p.dist, p.board.dim) catch return error.BadMove;
            try shown.resolveOn(&p.board);
            var counts: [tiles.max_alphabet_size]u8 = @splat(0);
            for (shown.move.tileSlice()) |ml| {
                if (ml != 0) counts[p.dist.rackLetter(ml)] += 1;
            }
            var rack = p.racks[0];
            for (0..p.dist.size) |i| {
                while (rack.counts[i] < counts[i]) rack.add(@intCast(i));
            }
            if (rack.num_tiles > movegen.rack_tile_limit) return error.BadMove;
            // From the tiles neither the board nor the other rack holds.
            p.racks[0] = .{};
            const free = p.unseenRack(0);
            for (0..p.dist.size) |i| {
                if (@as(u32, rack.counts[i]) + p.racks[1].counts[i] > free.counts[i]) return error.BadMove;
            }
            p.racks[0] = rack;
        }
        // The mover keeps their rack after a pass or a phony (its tiles
        // come back); after an exchange it is unknown.
        // (Copies first: the result is built in place, so the second
        // element would read the first.)
        const scores = p.scores;
        const racks = p.racks;
        p.racks = .{ racks[1], if (parsed.move.kind == .exchange) .{} else racks[0] };
        p.scores = .{ scores[1], scores[0] };
        p.scoreless_turns += 1;
        p.last_move = .{ .move = parsed.move, .score = 0, .phony = parsed.phony };
    }

    /// `load lex <name> [dist <name>]`: loads data ahead of time.
    fn load(self: *Engine, args: []const u8, out: *Writer) Error!void {
        var tokens = std.mem.tokenizeAny(u8, args, " \t\r");
        while (tokens.next()) |key| {
            const name = tokens.next() orelse return fail(out, "bad-load", "");
            if (std.mem.eql(u8, key, "lex")) {
                _ = self.store.lexicon(self.options.data_path, name) catch |err| return self.dataError(err, out);
            } else if (std.mem.eql(u8, key, "dist")) {
                _ = self.store.distribution(self.options.data_path, name) catch |err| return self.dataError(err, out);
            } else {
                return fail(out, "bad-load", key);
            }
        }
    }

    /// `wordmap make <lexicon>... [dist <name>]`: makes each lexicon's word
    /// map from its word graph and writes it under the data path, as
    /// `lexica/<lexicon>.wmp` (Macondo's make_wmp, byte for byte). A
    /// lexicon whose alphabet can't have one is said and skipped.
    fn makeWordMaps(self: *Engine, args: []const u8, out: *Writer) Error!void {
        var tokens = std.mem.tokenizeAny(u8, args, " \t\r");
        const sub = tokens.next() orelse return fail(out, "bad-wordmap", "");
        if (!std.mem.eql(u8, sub, "make")) return fail(out, "bad-wordmap", sub);
        var names: std.ArrayList([]const u8) = .empty;
        defer names.deinit(self.gpa);
        var dist_name: []const u8 = if (self.options.distribution.len > 0) self.options.distribution else "english";
        while (tokens.next()) |t| {
            if (std.mem.eql(u8, t, "dist")) {
                dist_name = tokens.next() orelse return fail(out, "bad-wordmap", t);
            } else try names.append(self.gpa, t);
        }
        if (names.items.len == 0) return fail(out, "bad-wordmap", "");
        const save = self.store.source.saveFn orelse return fail(out, "cannot-save", "");
        const ld = self.store.distribution(self.options.data_path, dist_name) catch |err| return self.dataError(err, out);
        var made_count: usize = 0;
        for (names.items) |name| {
            const lex = self.store.lexicon(self.options.data_path, name) catch |err| {
                try self.dataError(err, out);
                continue;
            };
            const started = std.Io.Clock.Timestamp.now(self.io, .awake);
            const bytes = switch (try self.store.makeWordMap(lex, ld)) {
                .bytes => |b| b,
                .no_room => |limit| {
                    try out.print("info string wordmap {s} not made: it needs more than the {d} MB of free memory it may use\n", .{ name, (limit + (1 << 19)) >> 20 });
                    continue;
                },
                .incompatible => {
                    try out.print("info string wordmap {s} none: its alphabet can't have one\n", .{name});
                    continue;
                },
            };
            defer self.gpa.free(bytes);
            var buf: [128]u8 = undefined;
            const rel = std.fmt.bufPrint(&buf, "lexica/{s}.wmp", .{name}) catch return fail(out, "bad-name", name);
            save(self.store.source.ctx, self.options.data_path, rel, bytes) catch {
                try fail(out, "save-failed", rel);
                continue;
            };
            const ms = started.durationTo(std.Io.Clock.Timestamp.now(self.io, .awake)).raw.toMilliseconds();
            try out.print("info string wordmap {s} made from the word graph, {d} MB, in {d} ms, written to {s}\n", .{ name, (bytes.len + (1 << 19)) >> 20, ms, rel });
            made_count += 1;
        }
        try out.print("wordmapok made {d}\n", .{made_count});
    }

    /// `lexicon make <name> [dist <name>] from <path>`: makes a lexicon's
    /// word graph (DAWG and GADDAG, as wolges builds them) from the word
    /// list at `path` (the rest of the line, as the user gave it) and
    /// writes it to `lexica/gaddag/<name>.kwg` under the data path. Says
    /// what the list held, a few lines that weren't words and why, then
    /// `lexiconok <name> words <n>`. A word map made from an earlier graph
    /// of the name is removed. A lexicon the engine has loaded isn't made
    /// again (`lexicon-in-use`).
    fn makeLexicon(self: *Engine, args: []const u8, out: *Writer) Error!void {
        var tokens = std.mem.tokenizeAny(u8, args, " \t\r");
        const sub = tokens.next() orelse return fail(out, "bad-lexicon", "");
        if (!std.mem.eql(u8, sub, "make")) return fail(out, "bad-lexicon", sub);
        const name = tokens.next() orelse return fail(out, "bad-lexicon", "");
        var dist_name: []const u8 = if (self.options.distribution.len > 0) self.options.distribution else "english";
        var path: []const u8 = "";
        while (tokens.next()) |t| {
            if (std.mem.eql(u8, t, "dist")) {
                dist_name = tokens.next() orelse return fail(out, "bad-lexicon", t);
            } else if (std.mem.eql(u8, t, "from")) {
                path = std.mem.trim(u8, tokens.rest(), " \t\r");
                break;
            } else return fail(out, "bad-lexicon", t);
        }
        if (path.len == 0) return fail(out, "bad-lexicon", "from");
        if (!data.validName(name)) return fail(out, "bad-name", name);
        if (self.store.lexica.contains(name)) return fail(out, "lexicon-in-use", name);
        const read = self.store.source.readFn orelse return fail(out, "cannot-read", "");
        const save = self.store.source.saveFn orelse return fail(out, "cannot-save", "");
        const ld = self.store.distribution(self.options.data_path, dist_name) catch |err| return self.dataError(err, out);
        const started = std.Io.Clock.Timestamp.now(self.io, .awake);
        const text = read(self.store.source.ctx, self.gpa, path) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.FileNotFound => return fail(out, "data-not-found", path),
            error.ReadFailed => return fail(out, "data-read-failed", path),
        };
        defer self.gpa.free(text);
        var report: kwg_build.ReadReport = undefined;
        var list = try kwg_build.readWords(self.gpa, text, ld, &report);
        defer list.deinit(self.gpa);
        try out.print("info string lexicon {s} {d} words from {d} lines, {d} skipped\n", .{ name, report.words, report.lines, report.skipped });
        for (report.examples[0..report.num_examples]) |e| {
            try out.print("info string lexicon skipped line {d} {t}: {s}\n", .{ e.line, e.why, e.text });
        }
        if (report.words == 0) return fail(out, "no-words", path);
        const nodes = kwg_build.build(self.gpa, list.words(), .gaddawg) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.TooBig => return fail(out, "lexicon-too-big", name),
        };
        defer self.gpa.free(nodes);
        var buf: [128]u8 = undefined;
        const rel = std.fmt.bufPrint(&buf, "lexica/gaddag/{s}{s}.kwg", .{ self.store.kwgPrefix(), name }) catch return fail(out, "bad-name", name);
        const bytes = std.mem.sliceAsBytes(nodes);
        save(self.store.source.ctx, self.options.data_path, rel, bytes) catch return fail(out, "save-failed", rel);
        // A word map made from an earlier graph of the name would be
        // wrong: gone, it's made again from this one when it's wanted.
        if (self.store.source.removeFn) |remove| {
            var wmp_buf: [128]u8 = undefined;
            const wmp = std.fmt.bufPrint(&wmp_buf, "lexica/{s}.wmp", .{name}) catch return fail(out, "bad-name", name);
            remove(self.store.source.ctx, self.options.data_path, wmp) catch return fail(out, "save-failed", wmp);
        }
        const ms = started.durationTo(std.Io.Clock.Timestamp.now(self.io, .awake)).raw.toMilliseconds();
        try out.print("info string lexicon {s} made, {d} MB, in {d} ms, written to {s}\n", .{ name, (bytes.len + (1 << 19)) >> 20, ms, rel });
        try out.print("lexiconok {s} words {d}\n", .{ name, report.words });
    }

    /// `go [<mode>] [<parameter> ...]`. A refused go writes an error and
    /// no bestmove; one that starts writes its provenance first.
    fn go(self: *Engine, args: []const u8, out: *Writer) Error!void {
        var params: Params = .init(args);
        var mode: []const u8 = "auto";
        if (params.it.peek()) |first| {
            if (specParam(first) == null) mode = params.it.next().?;
        }
        const Mode = enum { gen, sim, infer, endgame, peg, auto, turn };
        const m = std.meta.stringToEnum(Mode, mode) orelse return fail(out, "unsupported-mode", mode);
        // Any `go infer` lets the kept read go (refused or not): the kept
        // read is always the last `go infer`'s.
        if (m == .infer) self.dropRead();
        const p = &(self.position orelse return fail(out, "no-position", ""));
        // OMGNums has no endgame, pre-endgame or inference search yet.
        if (p.omgnums and (m == .infer or m == .endgame or m == .peg)) return fail(out, "unsupported-variant", "omgnums");
        switch (m) {
            .turn => return goTurn(self, p, &params, out),
            .gen => return goGen(self, p, &params, out),
            .sim => return goSim(self, p, &params, out),
            .infer => return goInfer(self, p, &params, out),
            .endgame => return goEndgame(self, p, &params, out),
            .peg => return goPeg(self, p, &params, out),
            .auto => return goAuto(self, p, &params, out),
        }
    }

    /// The line that says what produced a search's results.
    pub fn provenance(self: *Engine, p: *const Position, out: *Writer) Writer.Error!void {
        try out.print("info string provenance engine={s}/{s} leaves={s} winpct=default lexicon={s}", .{
            engine_name,                                          self.version,
            if (p.leaves_name.len > 0) p.leaves_name else "none", p.lexiconName(),
        });
        // A pre-endgame table other than the lexicon's.
        if (p.pegFile().len > 0) try out.print(" preendgame={s}", .{p.pegFile()});
        try out.writeAll("\n");
    }

    /// Readies the endgame table for the quick searches of positions like
    /// `p`: the pre-endgame's and a sim's endgame leaves, which value
    /// positions alike (a fixed depth, the window (-1, 1), no sure bounds).
    /// Their entries are kept from search to search, so that an eventuality
    /// after the pre-endgame of its position finds its endgames there. The
    /// table is made anew when it has none, or entries of another lexicon,
    /// letter distribution or board, or of a `go endgame` (whose searches
    /// value positions otherwise).
    pub fn quickTable(self: *Engine, p: *const Position) Allocator.Error!void {
        try self.ensureZobrist(p.board.dim);
        var h: std.hash.Wyhash = .init(1);
        h.update(std.mem.asBytes(&@intFromPtr(p.lexicon)));
        h.update(std.mem.asBytes(&p.lexicon.bytes.len));
        h.update(std.mem.asBytes(&@intFromPtr(p.dist)));
        h.update(std.mem.asBytes(&p.board.dim));
        const tag = h.final() | 1;
        if (self.tt.slots.len > 0 and self.tt_quick == tag) return;
        try self.tt.reset(self.gpa, @as(u64, self.options.hash_mb) << 20);
        self.tt_quick = tag;
    }

    pub fn ensureZobrist(self: *Engine, dim: usize) Allocator.Error!void {
        if (self.zobrist != null and self.zobrist.?.dim == dim) return;
        if (self.zobrist) |*z| z.deinit(self.gpa);
        self.zobrist = null;
        self.zobrist = try .init(self.gpa, dim, @splat(0x5a));
    }
};

/// What the engine knows of the search running in the background: it
/// stops it, waits for it and frees it through this.
pub const Background = struct {
    stop: std.atomic.Value(bool) = .init(false),
    /// `stop` or `quit` asked for the stop (a search's own stops, such as
    /// its time running out, leave it unset).
    requested: std.atomic.Value(bool) = .init(false),
    /// Set once the bestmove is written, before the output lock is let go.
    done: std.atomic.Value(bool) = .init(false),
    future: ?std.Io.Future(void) = null,
    destroy: *const fn (*Background) void,
    kind: Kind,

    const Kind = enum { sim, endgame, peg, infer, autoplay };

    fn requestStop(bg: *Background) void {
        bg.requested.store(true, .seq_cst);
        bg.stop.store(true, .seq_cst);
    }
};

fn parseSpin(value: []const u8, min: u32, max: u32) ?u32 {
    const v = std.fmt.parseInt(u32, value, 10) catch return null;
    if (v < min or v > max) return null;
    return v;
}

fn parseCheck(value: []const u8) ?bool {
    if (std.ascii.eqlIgnoreCase(value, "true")) return true;
    if (std.ascii.eqlIgnoreCase(value, "false")) return false;
    return null;
}

/// Replaces an owned string option's value.
fn replace(gpa: Allocator, field: *[]u8, value: []const u8) Allocator.Error!void {
    const copy = try gpa.dupe(u8, value);
    gpa.free(field.*);
    field.* = copy;
}

// Tests ----------------------------------------------------------------------

const testing = std.testing;

test "siu handshake" {
    const got = try transcript(&.{"siu"});
    defer testing.allocator.free(got);
    try testing.expectEqualStrings(
        \\id name MacondoZig 0.0.0
        \\id author César del Solar
        \\id protocol siu 0.3
        \\capability gen sim infer endgame peg auto stream stop seed top
        \\results heatmap scores lanes followups tiles outcomes pegtiles leave leaves leavetiles
        \\option name Threads type spin default 1 min 1 max 512
        \\option name EndgameHash type spin default 256 min 1 max 65536
        \\option name DataPath type string default ./data
        \\option name KWGPathPrefix type string default <empty>
        \\option name Lexicon type string default NWL23
        \\option name LetterDistribution type string default english
        \\option name Leaves type string default <empty>
        \\option name PreEndgameTable type string default <empty>
        \\option name WordMaps type combo default true var true var read var false
        \\option name WordMapMaxMB type spin default 0 min 0 max 65536
        \\option name WordMapBudgetMB type spin default 0 min 0 max 1048576
        \\option name RackTables type combo default auto var auto var true var false
        \\option name FullRacks type check default true
        \\option name Model type string default <empty>
        \\option name ModelVersion type string default 1
        \\option name OnnxRuntimeLib type string default <empty>
        \\option name OnnxThreads type spin default 0 min 0 max 512
        \\option name TritonUrl type string default <empty>
        \\option name TritonCompression type combo default none var none var gzip
        \\siuok
        \\
    , got);
}

test "isready, blank lines, unknown commands, stop when idle, quit" {
    const got = try transcript(&.{ "", "  \r", "isready", "frobnicate x y", "stop", "go gen", "quit", "isready" });
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("readyok\ninfo string error unknown-command frobnicate\ninfo string error no-position\n", got);
}

test "setoption" {
    var out: Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    var engine = try Engine.init(testing.allocator, testing.io, "0.0.0", .empty, &out.writer);
    defer engine.deinit();

    _ = try engine.handle("setoption name Threads value 8");
    _ = try engine.handle("setoption name endgamehash value 1024");
    _ = try engine.handle("setoption name DataPath value /opt/my data\r");
    _ = try engine.handle("setoption name Lexicon value CSW21");
    try testing.expectEqualStrings("", out.written());
    try testing.expectEqual(8, engine.options.threads);
    try testing.expectEqual(1024, engine.options.hash_mb);
    try testing.expectEqualStrings("/opt/my data", engine.options.data_path);
    try testing.expectEqualStrings("CSW21", engine.options.lexicon);

    _ = try engine.handle("setoption name Threads value 0");
    _ = try engine.handle("setoption name Threads value 513");
    _ = try engine.handle("setoption name EndgameHash value lots");
    _ = try engine.handle("setoption name Colour value blue");
    _ = try engine.handle("setoption Threads 8");
    _ = try engine.handle("setoption name Threads value");
    try testing.expectEqualStrings(
        \\info string error bad-value threads
        \\info string error bad-value threads
        \\info string error bad-value endgamehash
        \\info string error unknown-option colour
        \\info string error bad-option
        \\info string error bad-option threads
        \\
    , out.written());
    try testing.expectEqual(8, engine.options.threads);

    // Word maps: read only, capped, budgeted.
    out.clearRetainingCapacity();
    _ = try engine.handle("setoption name WordMaps value read");
    _ = try engine.handle("setoption name WordMapMaxMB value 500");
    _ = try engine.handle("setoption name WordMapBudgetMB value 1500");
    try testing.expectEqualStrings("", out.written());
    try testing.expect(engine.options.word_maps);
    try testing.expectEqual(.read, engine.store.word_map_mode);
    try testing.expectEqual(500 << 20, engine.store.word_map_max_bytes);
    try testing.expectEqual(1500 << 20, engine.store.word_map_budget);
    _ = try engine.handle("setoption name WordMaps value false");
    try testing.expect(!engine.options.word_maps);
    _ = try engine.handle("setoption name WordMaps value sometimes");
    _ = try engine.handle("setoption name WordMapMaxMB value -1");
    try testing.expectEqualStrings("info string error bad-value wordmaps\ninfo string error bad-value wordmapmaxmb\n", out.written());
}

test "lexicon make: a word list's lexicon written, a stale word map removed" {
    const testdata = @import("../testing/testdata.zig");
    const build_options = @import("build_options");
    const gpa = testing.allocator;
    // The real data files; the word list read from memory; what the
    // engine writes and removes kept.
    const Sink = struct {
        rel: [64]u8 = undefined,
        rel_len: usize = 0,
        bytes: ?[]u8 = null,
        removed: [64]u8 = undefined,
        removed_len: usize = 0,
        asked: [64]u8 = undefined,
        asked_len: usize = 0,
        fn save(ctx: *anyopaque, _: []const u8, rel: []const u8, bytes: []const u8) data.SaveError!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            @memcpy(self.rel[0..rel.len], rel);
            self.rel_len = rel.len;
            if (self.bytes) |b| gpa.free(b);
            self.bytes = gpa.dupe(u8, bytes) catch return error.WriteFailed;
        }
        fn remove(ctx: *anyopaque, _: []const u8, rel: []const u8) data.SaveError!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            @memcpy(self.removed[0..rel.len], rel);
            self.removed_len = rel.len;
        }
        fn read(ctx: *anyopaque, a: std.mem.Allocator, path: []const u8) data.LoadError![]align(4) u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            @memcpy(self.asked[0..path.len], path);
            self.asked_len = path.len;
            if (!std.mem.eql(u8, path, "/home/me/my words.txt")) return error.FileNotFound;
            const text = "AA a rough lava\nzax#\nCARE\nCO-OP\naah\n";
            const b = try a.alignedAlloc(u8, .of(u32), text.len);
            @memcpy(b, text);
            return b;
        }
    };
    var sink: Sink = .{};
    defer if (sink.bytes) |b| gpa.free(b);
    var source = testdata.file_source;
    source.ctx = &sink;
    source.saveFn = Sink.save;
    source.removeFn = Sink.remove;
    source.readFn = Sink.read;
    var out: Writer.Allocating = .init(gpa);
    defer out.deinit();
    var engine = try Engine.init(gpa, testing.io, "0.0.0", source, &out.writer);
    defer engine.deinit();
    var buf: [256]u8 = undefined;
    _ = try engine.handle(try std.fmt.bufPrint(&buf, "setoption name DataPath value {s}", .{build_options.data_path}));
    const dist_bytes = testdata.loadFile("letterdistributions/english") catch return error.SkipZigTest;
    defer gpa.free(dist_bytes);

    _ = try engine.handle("lexicon make MINE from /home/me/my words.txt");
    try testing.expectEqualStrings("/home/me/my words.txt", sink.asked[0..sink.asked_len]);
    const text = out.written();
    try testing.expect(std.mem.startsWith(u8, text,
        \\info string lexicon MINE 4 words from 5 lines, 1 skipped
        \\info string lexicon skipped line 4 unknown_letter: CO-OP
        \\info string lexicon MINE made, 0 MB, in
    ));
    try testing.expect(std.mem.endsWith(u8, text, " written to lexica/gaddag/MINE.kwg\nlexiconok MINE words 4\n"));
    try testing.expectEqualStrings("lexica/gaddag/MINE.kwg", sink.rel[0..sink.rel_len]);
    try testing.expectEqualStrings("lexica/MINE.wmp", sink.removed[0..sink.removed_len]);
    // The graph of the words read.
    var ld = try tiles.LetterDistribution.parse(gpa, "english", dist_bytes);
    defer ld.deinit(gpa);
    var report: kwg_build.ReadReport = undefined;
    var list = try kwg_build.readWords(gpa, "AA\nAAH\nCARE\nZAX\n", &ld, &report);
    defer list.deinit(gpa);
    const nodes = try kwg_build.build(gpa, list.words(), .gaddawg);
    defer gpa.free(nodes);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(nodes), sink.bytes.?);

    // A missing list, a bad name, a bad request, and a lexicon in use.
    out.clearRetainingCapacity();
    _ = try engine.handle("lexicon make OTHER from /nowhere.txt");
    _ = try engine.handle("lexicon make ../x from /home/me/my words.txt");
    _ = try engine.handle("lexicon make MINE");
    _ = try engine.handle("lexicon remake MINE from x");
    try testing.expectEqualStrings("info string error data-not-found /nowhere.txt\n" ++
        "info string error bad-name ../x\n" ++
        "info string error bad-lexicon from\n" ++
        "info string error bad-lexicon remake\n", out.written());
    _ = try engine.handle("load lex NWL20");
    if (std.mem.indexOf(u8, out.written(), "data-not-found") == null) {
        out.clearRetainingCapacity();
        _ = try engine.handle("lexicon make NWL20 from /home/me/my words.txt");
        try testing.expectEqualStrings("info string error lexicon-in-use NWL20\n", out.written());
    }

    // Without a way to read the user's files, nothing is made.
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("lexicon make MINE from /home/me/my words.txt");
    try testing.expectEqualStrings("info string error cannot-read\n", t.out.written());
}

test "wordmap make: a lexicon's word map written, Go's byte for byte" {
    const testdata = @import("../testing/testdata.zig");
    const build_options = @import("build_options");
    const gpa = testing.allocator;
    // The real data files, and what the engine writes kept in memory.
    const Sink = struct {
        rel: [64]u8 = undefined,
        rel_len: usize = 0,
        bytes: ?[]u8 = null,
        fn save(ctx: *anyopaque, _: []const u8, rel: []const u8, bytes: []const u8) data.SaveError!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            @memcpy(self.rel[0..rel.len], rel);
            self.rel_len = rel.len;
            self.bytes = gpa.dupe(u8, bytes) catch return error.WriteFailed;
        }
    };
    var sink: Sink = .{};
    defer if (sink.bytes) |b| gpa.free(b);
    var source = testdata.file_source;
    source.ctx = &sink;
    source.saveFn = Sink.save;
    var out: Writer.Allocating = .init(gpa);
    defer out.deinit();
    var engine = try Engine.init(gpa, testing.io, "0.0.0", source, &out.writer);
    defer engine.deinit();
    var buf: [256]u8 = undefined;
    _ = try engine.handle(try std.fmt.bufPrint(&buf, "setoption name DataPath value {s}", .{build_options.data_path}));
    const golden = @import("../data/wmp_maker.zig").nwl20_golden;
    const kwg_bytes = testdata.loadFile("lexica/gaddag/NWL20.kwg") catch return error.SkipZigTest;
    defer gpa.free(kwg_bytes);
    try golden.checkKwg(kwg_bytes);

    _ = try engine.handle("wordmap make NWL20");
    const text = out.written();
    try testing.expect(std.mem.startsWith(u8, text, "info string wordmap NWL20 made from the word graph, "));
    try testing.expect(std.mem.endsWith(u8, text, " written to lexica/NWL20.wmp\nwordmapok made 1\n"));
    try testing.expectEqualStrings("lexica/NWL20.wmp", sink.rel[0..sink.rel_len]);
    try testing.expectEqualStrings(golden.wmp_sha256, &golden.sha256Hex(sink.bytes.?));

    // A missing lexicon is said and skipped; a bad request refused.
    out.clearRetainingCapacity();
    _ = try engine.handle("wordmap make NOSUCH");
    try testing.expectEqualStrings("info string error data-not-found lexica/gaddag/NOSUCH.kwg\nwordmapok made 0\n", out.written());
    out.clearRetainingCapacity();
    _ = try engine.handle("wordmap make");
    _ = try engine.handle("wordmap remake NWL20");
    try testing.expectEqualStrings("info string error bad-wordmap\ninfo string error bad-wordmap remake\n", out.written());

    // Without a way to write files, nothing is made.
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("wordmap make NWL20");
    try testing.expectEqualStrings("info string error cannot-save\n", t.out.written());
}

test "word maps: one made for a position is saved for the next session" {
    const testdata = @import("../testing/testdata.zig");
    const build_options = @import("build_options");
    const gpa = testing.allocator;
    const Sink = struct {
        rel: [64]u8 = undefined,
        rel_len: usize = 0,
        saved: usize = 0,
        fail: bool = false,
        fn save(ctx: *anyopaque, _: []const u8, rel: []const u8, bytes: []const u8) data.SaveError!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.fail) return error.WriteFailed;
            @memcpy(self.rel[0..rel.len], rel);
            self.rel_len = rel.len;
            self.saved = bytes.len;
        }
    };
    for ([_]bool{ false, true }) |read_only| {
        var sink: Sink = .{ .fail = read_only };
        var source = testdata.file_source;
        source.ctx = &sink;
        source.saveFn = Sink.save;
        var out: Writer.Allocating = .init(gpa);
        defer out.deinit();
        var engine = try Engine.init(gpa, testing.io, "0.0.0", source, &out.writer);
        defer engine.deinit();
        var buf: [256]u8 = undefined;
        _ = try engine.handle(try std.fmt.bufPrint(&buf, "setoption name DataPath value {s}", .{build_options.data_path}));
        out.clearRetainingCapacity();
        // ECWL has no word map file in the data.
        _ = try engine.handle("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex ECWL;");
        const text = out.written();
        if (std.mem.indexOf(u8, text, "data-not-found") != null) return error.SkipZigTest;
        if (std.mem.indexOf(u8, text, " read lexica/ECWL.wmp") != null) return error.SkipZigTest;
        try testing.expect(std.mem.startsWith(u8, text, "info string wordmap ECWL made from the word graph, "));
        if (read_only) {
            // Not written (a read-only data folder): said as before.
            try testing.expect(std.mem.endsWith(u8, text, " ms\n"));
            try testing.expectEqual(0, sink.saved);
        } else {
            try testing.expect(std.mem.endsWith(u8, text, " ms, written to lexica/ECWL.wmp\n"));
            try testing.expectEqualStrings("lexica/ECWL.wmp", sink.rel[0..sink.rel_len]);
            try testing.expect(sink.saved > 0);
        }
    }
}

test "word maps: a super game leaves its lexicon's other games their word map" {
    const testdata = @import("../testing/testdata.zig");
    const build_options = @import("build_options");
    const gpa = testing.allocator;
    // Nothing written into the data folder.
    const NoSave = struct {
        fn save(_: *anyopaque, _: []const u8, _: []const u8, _: []const u8) data.SaveError!void {
            return error.WriteFailed;
        }
    };
    var source = testdata.file_source;
    source.saveFn = NoSave.save;
    var out: Writer.Allocating = .init(gpa);
    defer out.deinit();
    var engine = try Engine.init(gpa, testing.io, "0.0.0", source, &out.writer);
    defer engine.deinit();
    var buf: [256]u8 = undefined;
    _ = try engine.handle(try std.fmt.bufPrint(&buf, "setoption name DataPath value {s}", .{build_options.data_path}));
    _ = try engine.handle("setoption name WordMaps value true");
    const super = "position cgp 21/21/21/21/21/21/21/21/21/21/21/21/21/21/21/21/21/21/21/21/21 / 0/0 0 lex NWL20; ld english_super; var classic_super; bdn SuperCrosswordGame;";

    // The super game's four blanks can't have one: said once.
    out.clearRetainingCapacity();
    _ = try engine.handle(super);
    if (std.mem.indexOf(u8, out.written(), "data-not-found") != null) return error.SkipZigTest;
    try testing.expect(std.mem.indexOf(u8, out.written(), "info string wordmap NWL20 none for english_super: its tiles can't have one; played on the word graph\n") != null);
    out.clearRetainingCapacity();
    _ = try engine.handle(super);
    try testing.expect(std.mem.indexOf(u8, out.written(), "info string wordmap ") == null);

    // A game on the standard board still gets the lexicon's.
    out.clearRetainingCapacity();
    _ = try engine.handle("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL20;");
    const text = out.written();
    const got = std.mem.indexOf(u8, text, "info string wordmap NWL20 made from the word graph, ") != null or
        std.mem.indexOf(u8, text, "info string wordmap NWL20 read lexica/NWL20.wmp") != null;
    try testing.expect(got);
    try testing.expect(engine.position != null and engine.position.?.word_map != null);

    // And the super game, after it, plays on the word graph, saying
    // nothing more.
    out.clearRetainingCapacity();
    _ = try engine.handle(super);
    try testing.expect(std.mem.indexOf(u8, out.written(), "info string wordmap ") == null);
    try testing.expect(engine.position != null and engine.position.?.word_map == null);
}

test "word maps: none made where the memory is short" {
    const testdata = @import("../testing/testdata.zig");
    const build_options = @import("build_options");
    const gpa = testing.allocator;
    // 64 MB free: making NWL20's (about 720 MB at its peak) won't fit.
    const Short = struct {
        fn free(_: *anyopaque) ?u64 {
            return 64 << 20;
        }
        fn save(_: *anyopaque, _: []const u8, _: []const u8, _: []const u8) data.SaveError!void {
            return error.WriteFailed;
        }
    };
    var source = testdata.file_source;
    source.memoryFn = Short.free;
    source.saveFn = Short.save;
    var out: Writer.Allocating = .init(gpa);
    defer out.deinit();
    var engine = try Engine.init(gpa, testing.io, "0.0.0", source, &out.writer);
    defer engine.deinit();
    var buf: [256]u8 = undefined;
    _ = try engine.handle(try std.fmt.bufPrint(&buf, "setoption name DataPath value {s}", .{build_options.data_path}));
    out.clearRetainingCapacity();
    _ = try engine.handle("wordmap make NWL20");
    try testing.expectEqualStrings("info string wordmap NWL20 not made: it needs more than the 56 MB of free memory it may use\nwordmapok made 0\n", out.written());

    // A position in a lexicon with no file: played on its word graph.
    _ = try engine.handle("setoption name WordMaps value true");
    _ = try engine.handle("setoption name Lexicon value CSW19");
    out.clearRetainingCapacity();
    _ = try engine.handle("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex CSW19;");
    const text = out.written();
    if (std.mem.indexOf(u8, text, "data-not-found") != null) return error.SkipZigTest;
    if (std.mem.indexOf(u8, text, " read lexica/CSW19.wmp") != null) return error.SkipZigTest;
    try testing.expect(std.mem.indexOf(u8, text, "info string wordmap CSW19 not made: it needs more than the 56 MB of free memory it may use; played on the word graph\n") != null);
}

test "the value net's string options are cleared with <empty>" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("setoption name TritonUrl value localhost:8000");
    try t.send("setoption name Model value macondo-tf");
    try t.send("setoption name ModelVersion value 2");
    try t.send("setoption name OnnxRuntimeLib value /opt/ort/libonnxruntime.so");
    try testing.expectEqualStrings("localhost:8000", t.engine.options.triton_url);
    for ([_][]const u8{ "TritonUrl", "Model", "ModelVersion", "OnnxRuntimeLib" }) |name| {
        var buf: [64]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&buf, "setoption name {s} value <empty>", .{name}));
    }
    try testing.expectEqualStrings("", t.out.written());
    try testing.expectEqualStrings("", t.engine.options.triton_url);
    try testing.expectEqualStrings("", t.engine.options.model);
    try testing.expectEqualStrings("", t.engine.options.model_version);
    try testing.expectEqualStrings("", t.engine.options.onnx_library);
}

test "Leaves and PreEndgameTable: the values positions load, cleared with <empty>" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // Two tiles in the bag, the opponent's rack known.
    const pos = "position cgp 1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/EEIOOST 370/341 0 lex CSW19;";
    try t.send(pos);
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    const steps = [_][]const u8{
        "",
        "setoption name PreEndgameTable value quackle_preendgame.json",
        // The lexicon's own leaves by their legacy name: no change.
        "setoption name Leaves value leaves.klv2",
        "setoption name PreEndgameTable value <empty>",
    };
    var lines_seen: [steps.len][2][]u8 = undefined;
    var n: usize = 0;
    defer for (lines_seen[0..n]) |l| {
        testing.allocator.free(l[0]);
        testing.allocator.free(l[1]);
    };
    for (steps) |step| {
        if (step.len > 0) try t.send(step);
        try t.clear();
        try t.send(pos);
        try t.send("go gen top 1");
        var lines = t.lines();
        var prov: []const u8 = "";
        var gen: []const u8 = "";
        while (lines.next()) |l| {
            if (std.mem.startsWith(u8, l, "info string provenance ")) prov = l;
            if (std.mem.startsWith(u8, l, "info gen move ")) gen = l;
        }
        lines_seen[n] = .{ try testing.allocator.dupe(u8, prov), try testing.allocator.dupe(u8, gen) };
        n += 1;
    }
    // Quackle's table moves F(UN)G's equity (two tiles from a bag of two:
    // its entry 7, +2), and the provenance names it.
    try testing.expect(!std.mem.eql(u8, lines_seen[0][1], lines_seen[1][1]));
    try testing.expect(std.mem.endsWith(u8, lines_seen[1][0], " preendgame=quackle_preendgame.json"));
    try testing.expectEqualStrings(lines_seen[1][1], lines_seen[2][1]);
    // Cleared: the lexicon's own again.
    try testing.expectEqualStrings(lines_seen[0][0], lines_seen[3][0]);
    try testing.expectEqualStrings(lines_seen[0][1], lines_seen[3][1]);

    // A file that isn't there: the position is refused.
    try t.clear();
    try t.send("setoption name Leaves value nosuch.klv2");
    try t.send(pos);
    var lines = t.lines();
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info string error data-not-found "));
    try t.send("setoption name Leaves value");
    try t.send("setoption name Threads value");
    try testing.expect(std.mem.endsWith(u8, t.out.written(), "info string error bad-option threads\n"));
}

test "position with moves; through tiles written in parentheses" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // CAT, then SCATTER through it, then an exchange: the position after
    // them, the exchange its last move.
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 -lex NWL23 moves 8H.CAT 8G.S(CAT)TER ex.3 rack.AEINRST");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("cgp");
    // Through tiles unmarked: not SIU's notation.
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 -lex NWL23 moves 8H.CAT 8G.SCATTER");
    try t.send("cgp");
    try t.send("position cgp 15/15/15/15/15/15/15/6SCATTER2/15/15/15/15/15/15/15 AEINRST/ 0/0 0 -lex NWL23");
    try t.send("gen raw");
    var lines = t.lines();
    // Scores: CAT 10 (DWS on 8H... the centre), SCATTER 10 for the other
    // player, then 0.
    const first = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, first, "cgp 15/15/15/15/15/15/15/6SCATTER2/15/15/15/15/15/15/15 AEINRST/ "));
    try testing.expectEqualStrings("info string error bad-move 8G.SCATTER", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error no-position", TestEngine.nextLine(&lines));
    // Some move through the board's tiles is written with parentheses.
    var saw_through = false;
    while (lines.next()) |l| {
        if (std.mem.startsWith(u8, l, "move ") and std.mem.indexOfScalar(u8, l, '(') != null) saw_through = true;
    }
    try testing.expect(saw_through);
}

test "position ... moves: the game's position, and what is known of each rack" {
    // Static games, some of their plays shown first as phonies taken back
    // (a lost turn in the game). After every move the position replayed
    // from the start, `position cgp <start> moves ...`, is the game's:
    // board, scores, turns without a score, last move. What is known of
    // each rack follows from the moves alone: the rack of the player first
    // on turn, less what each play takes, more what a phony shows, nothing
    // after an exchange; and it is always on the rack. `rack.<tiles>` then
    // gives the whole rack on turn, and the tiles unseen are the game's.
    const testdata = @import("../testing/testdata.zig");
    const gpa = testing.allocator;
    var store = testdata.store();
    defer store.deinit();
    const empty = "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15";
    const base = testdata.position(&store, empty ++ " / 0/0 0 lex NWL23;") catch return error.SkipZigTest;
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    var cmd: Writer.Allocating = .init(gpa);
    defer cmd.deinit();
    var moves: usize = 0;
    var phonies: usize = 0;
    var exchanges: usize = 0;
    var blanks: usize = 0;
    for (0..8) |gi| {
        var g = game_mod.Game.start(&base, game_mod.deriveSeed(11, gi), false);
        var gen = movegen.Generator.init(gpa, &g.pos.board, g.pos.lexicon.kwg, g.pos.dist);
        defer gen.deinit();
        var prng: std.Random.DefaultPrng = .init(gi);
        const rand = prng.random();
        const ld = g.pos.dist;

        cmd.clearRetainingCapacity();
        try cmd.writer.print("position cgp {s} ", .{empty});
        try writeRack(g.pos.racks[g.on_turn], ld, &cmd.writer);
        try cmd.writer.writeAll("/ 0/0 0 -lex NWL23 moves");
        var known: [2]tiles.Rack = .{ .{}, .{} };
        known[g.on_turn] = g.pos.racks[g.on_turn];

        while (g.playing) {
            const mover = g.on_turn;
            const ex = g.exchangeRules();
            gen.max_can_exchange = ex.max;
            const ctx = g.equityContext();
            var rack = g.pos.racks[mover];
            var m = (try gen.genBest(&rack, ex.allowed, &ctx)).move;
            // Now and then an exchange of the rack's first few tiles.
            if (ex.allowed and ex.max >= 3 and rand.uintLessThan(u8, 8) == 0) {
                var held: [game_mod.rack_tile_limit]tiles.MachineLetter = undefined;
                _ = g.pos.racks[mover].tiles(&held);
                m = .{ .kind = .exchange, .len = 3 };
                @memcpy(m.tiles[0..3], held[0..3]);
            }
            const phony = m.kind == .play and rand.uintLessThan(u8, 4) == 0;
            try cmd.writer.writeAll(if (phony) " phony." else " ");
            try m.formatOn(&g.pos.board, ld, &cmd.writer);

            // What the moves say of the mover's rack.
            const k = &known[mover];
            if (phony) {
                var shown: tiles.Rack = .{};
                for (m.tileSlice()) |ml| {
                    if (ml != 0) shown.add(ld.rackLetter(ml));
                }
                for (0..ld.size) |i| {
                    while (k.counts[i] < shown.counts[i]) k.add(@intCast(i));
                }
                phonies += 1;
            } else switch (m.kind) {
                .play => for (m.tileSlice()) |ml| {
                    if (ml == 0) continue;
                    const tile: tiles.MachineLetter = ld.rackLetter(ml);
                    if (tile == 0) blanks += 1;
                    if (k.has(tile)) k.take(tile);
                },
                .exchange => {
                    k.* = .{};
                    exchanges += 1;
                },
                .pass => {},
            }
            g.play(if (phony) &Move.pass() else &m);
            if (!g.playing) break;
            moves += 1;
            const on = g.on_turn;

            try t.clear();
            try t.send(cmd.written());
            if (std.mem.indexOf(u8, t.out.written(), "error") != null) {
                std.debug.print("{s}\n{s}", .{ cmd.written(), t.out.written() });
                return error.TestUnexpectedResult;
            }
            const p = &t.engine.position.?;
            for (0..g.pos.board.dim) |r| {
                for (0..g.pos.board.dim) |c| try testing.expectEqual(g.pos.board.getLetter(r, c), p.board.getLetter(r, c));
            }
            try testing.expectEqual([2]i32{ g.pos.scores[on], g.pos.scores[mover] }, p.scores);
            try testing.expectEqual(g.scoreless_turns, p.scoreless_turns);
            const lm = p.last_move.?;
            try testing.expectEqual(phony, lm.phony);
            if (!phony) {
                try testing.expectEqual(m.kind, lm.move.kind);
                try testing.expectEqual(m.score, lm.score);
            }
            for (0..2) |side| {
                const seat: u1 = if (side == 0) on else mover;
                try testing.expectEqual(known[seat], p.racks[side]);
                for (0..ld.size) |i| try testing.expect(known[seat].counts[i] <= g.pos.racks[seat].counts[i]);
            }

            // The whole rack on turn given: the tiles unseen are the bag
            // and the other rack.
            const len = cmd.written().len;
            try cmd.writer.writeAll(" rack.");
            try writeRack(g.pos.racks[on], ld, &cmd.writer);
            try t.clear();
            try t.send(cmd.written());
            try testing.expect(std.mem.indexOf(u8, t.out.written(), "error") == null);
            cmd.shrinkRetainingCapacity(len);
            const q = &t.engine.position.?;
            try testing.expectEqual(g.pos.racks[on], q.racks[0]);
            var unseen = g.pos.racks[mover];
            for (g.bag.tiles[0..g.bag.len]) |ml| unseen.add(ml);
            try testing.expectEqual(unseen, q.unseenRack(0));
        }
    }
    std.debug.print("\n{d} positions replayed: {d} phonies, {d} exchanges, {d} blanks played\n", .{ moves, phonies, exchanges, blanks });
    try testing.expect(phonies > 0 and exchanges > 0 and blanks > 0);
}

test "word maps said as they are read, skipped and given back" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    const empty = "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0";
    // Over the cap: played on the word graph.
    try t.send("setoption name WordMaps value read");
    try t.send("setoption name WordMapMaxMB value 50");
    try t.send("position cgp " ++ empty ++ " -lex NWL20");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    if (std.mem.indexOf(u8, t.out.written(), "none") != null) return error.SkipZigTest;
    try testing.expect(std.mem.startsWith(u8, t.out.written(), "info string wordmap NWL20 skipped: "));
    try testing.expect(std.mem.endsWith(u8, t.out.written(), " MB, over the 50 MB limit; played on the word graph\n"));
    try testing.expect(t.engine.position.?.word_map == null);

    // Room for one word map: reading another gives the first back.
    var store_engine: TestEngine = undefined;
    try store_engine.init();
    defer store_engine.deinit();
    const e = &store_engine;
    try e.send("setoption name WordMaps value read");
    try e.send("setoption name WordMapBudgetMB value 200");
    try e.send("position cgp " ++ empty ++ " -lex NWL20");
    // (nextLine passes word map lines over: read them as they come.)
    var lines = e.lines();
    const first = lines.next().?;
    try testing.expect(std.mem.startsWith(u8, first, "info string wordmap NWL20 read lexica/NWL20.wmp"));
    try testing.expect(std.mem.indexOf(u8, first, " MB in memory) in ") != null);
    e.out.clearRetainingCapacity();
    try e.send("position cgp " ++ empty ++ " -lex CSW24");
    if (std.mem.indexOf(u8, e.out.written(), "none") != null) return error.SkipZigTest;
    lines = e.lines();
    try testing.expect(std.mem.startsWith(u8, lines.next().?, "info string wordmap NWL20 dropped ("));
    try testing.expect(std.mem.startsWith(u8, lines.next().?, "info string wordmap CSW24 read lexica/CSW24.wmp"));
    try testing.expect(e.engine.position.?.word_map != null);
}
