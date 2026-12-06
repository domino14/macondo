//! SIU command handling (the protocol: open-protocols' siu/siu.md; this
//! engine's dialect: zigcore/SIU.md). The engine takes one input line at a
//! time and writes its response lines to the writer it is given; it never
//! reads or writes anything else, so every adapter (stdio, WASM, sockets)
//! drives it the same way.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const data = @import("data/data.zig");
const tiles = @import("data/tiles.zig");
const board_mod = @import("board/board.zig");
const ml_features = @import("ml/features.zig");
const ml_evaluator = @import("ml/evaluator.zig");
const mlbot = @import("game/mlbot.zig");
const cross_set = @import("board/cross_set.zig");
const move_mod = @import("board/move.zig");
const Position = @import("board/position.zig").Position;
const movegen = @import("movegen/movegen.zig");
const Move = @import("board/move.zig").Move;
const equity = @import("equity/equity.zig");
const game_mod = @import("game/game.zig");
const filter_mod = @import("game/filter.zig");
const autoplay_mod = @import("game/autoplay.zig");
const pegfit_mod = @import("game/pegfit.zig");
const ranked_mod = @import("game/ranked.zig");
const elite = @import("game/elite.zig");
const sim_mod = @import("montecarlo/sim.zig");
const classic = @import("montecarlo/classic.zig");
const infer_mod = @import("rangefinder/infer.zig");
const carry_mod = @import("rangefinder/carry.zig");
const endgame = @import("endgame/endgame.zig");
const zobrist_mod = @import("endgame/zobrist.zig");
const ttable = @import("endgame/ttable.zig");
const bai_mod = @import("montecarlo/bai.zig");
const peg = @import("preendgame/peg.zig");
const summary_mod = @import("montecarlo/summary.zig");
const rollout_log = @import("montecarlo/rollout_log.zig");

pub const engine_name = "MacondoZig";
pub const engine_author = "the Macondo authors";
pub const protocol_version = "0.3";

const threads_max = 512;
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

const Error = Writer.Error || Allocator.Error;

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
            .store = .init(gpa, source),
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
    fn dropRead(self: *Engine) void {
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
    fn startSearch(self: *Engine, bg: *Background, comptime run: fn (*Background) void) void {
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
            try self.result(tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "load")) {
            try self.load(tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "wordmap")) {
            try self.makeWordMaps(tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "autoplay")) {
            try self.autoplay(tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "autoplayer")) {
            try self.autoplayer(tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "gen")) {
            if (std.mem.eql(u8, tokens.rest(), "raw")) try self.printRawMoves(out) else try self.printMoves(out);
        } else if (std.mem.eql(u8, cmd, "crosssets")) {
            try self.printCrossSets(out);
        } else if (std.mem.eql(u8, cmd, "leave")) {
            try self.printLeave(tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "winpct")) {
            try self.printWinPct(tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "minisim")) {
            try self.miniSim(tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "play")) {
            try self.playMove(tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "takeback")) {
            try self.takeBack(tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "cgp")) {
            try self.printCgp(out);
        } else if (std.mem.eql(u8, cmd, "mlvec")) {
            try self.printMlVector(tokens.rest(), out);
        } else if (std.mem.eql(u8, cmd, "mleval")) {
            try self.printMlEval(tokens.rest(), out);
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
    fn dataError(self: *Engine, err: data.Error, out: *Writer) Error!void {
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
        if (parsed.move.kind == .play and !parsed.phony) {
            try parsed.resolveOn(&p.board);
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
                if (ml != 0) counts[if (tiles.isBlanked(ml)) 0 else ml] += 1;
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

    /// `autoplay games <n> seed <master> [pairs] [moves]`: plays n games
    /// between static players (HastyBot) on the position's layout and
    /// lexicon, game i seeded with automatic.DeriveSeed(master, i) as the
    /// Go engine's autoplay seeds it (with `pairs`, pair i's two games
    /// share that seed in paired-bag mode). Writes `game <i> score <a> <b>
    /// turns <t>` per game (with `moves`, each move first as `move <i>
    /// <move> score <s> equity <e>`), then `autoplayok games <n>`.
    ///
    /// With `log`, the bots `autoplayer` set play, in the background on
    /// `threads` workers (the Threads option's by default; `stop` ends it
    /// after the games under way), and the lines are Macondo's autoplay
    /// log: `logturn <row>` per turn, `loggame <row>` per game (with
    /// `pairs`, the pair and whether its games diverged), rows as
    /// automatic/game_runner.go writes them; then `autoplayok games <n>`.
    /// With `pairs`, games is the number of games, two per pair. With
    /// `openings <mean> <temperature> <topn> <uniform>`, each game's first
    /// plies are sampled (autoplay.Openings), and each row ends with their
    /// number.
    fn autoplay(self: *Engine, args: []const u8, out: *Writer) Error!void {
        const p = &(self.position orelse return fail(out, "no-position", ""));
        var games: u64 = 1;
        var master: u64 = 1;
        var pairs = false;
        var show_moves = false;
        var log = false;
        var threads: u32 = self.options.threads;
        var game_hash_mb: u64 = default_game_hash_mb;
        var openings: ?autoplay_mod.Openings = null;
        var pegfit: ?pegfit_mod.Settings = null;
        var tokens = std.mem.tokenizeAny(u8, args, " \t\r");
        while (tokens.next()) |key| {
            if (std.mem.eql(u8, key, "openings")) {
                var v: [4]f64 = undefined;
                for (&v) |*x| {
                    const t = tokens.next() orelse return fail(out, "bad-autoplay", key);
                    x.* = std.fmt.parseFloat(f64, t) catch return fail(out, "bad-autoplay", key);
                    if (!(x.* >= 0) or std.math.isInf(x.*)) return fail(out, "bad-autoplay", key);
                }
                if (v[2] != @trunc(v[2]) or v[2] > 100_000 or v[3] > 1) return fail(out, "bad-autoplay", key);
                openings = .{ .mean = v[0], .temperature = v[1], .top_n = @intFromFloat(v[2]), .uniform = v[3] };
            } else if (std.mem.eql(u8, key, "pegfit")) {
                const rollouts = tokens.next() orelse return fail(out, "bad-autoplay", key);
                const values = tokens.next() orelse return fail(out, "bad-autoplay", key);
                const ro = std.fmt.parseInt(u32, rollouts, 10) catch return fail(out, "bad-autoplay", key);
                const va = std.fmt.parseInt(usize, values, 10) catch return fail(out, "bad-autoplay", key);
                if (ro == 0 or ro > 100_000 or va <= movegen.rack_tile_limit or va > pegfit_mod.max_values) return fail(out, "bad-autoplay", key);
                pegfit = .{ .rollouts = ro, .values = va };
            } else if (std.mem.eql(u8, key, "pairs")) {
                pairs = true;
            } else if (std.mem.eql(u8, key, "moves")) {
                show_moves = true;
            } else if (std.mem.eql(u8, key, "log")) {
                log = true;
            } else if (std.mem.eql(u8, key, "gamehash")) {
                const v = tokens.next() orelse return fail(out, "bad-autoplay", key);
                game_hash_mb = std.fmt.parseInt(u64, v, 10) catch return fail(out, "bad-autoplay", key);
                if (game_hash_mb == 0 or game_hash_mb > 1 << 20) return fail(out, "bad-autoplay", key);
            } else if (std.mem.eql(u8, key, "games") or std.mem.eql(u8, key, "seed") or std.mem.eql(u8, key, "threads")) {
                const v = tokens.next() orelse return fail(out, "bad-autoplay", key);
                const n = std.fmt.parseInt(u64, v, 10) catch return fail(out, "bad-autoplay", key);
                switch (key[0]) {
                    'g' => games = n,
                    's' => master = n,
                    else => threads = @intCast(std.math.clamp(n, 1, 1024)),
                }
            } else return fail(out, "bad-autoplay", key);
        }
        if (log) {
            if (pairs and games % 2 != 0) return fail(out, "bad-autoplay", "odd-pairs");
            if (pegfit != null and (pairs or openings != null)) return fail(out, "bad-autoplay", "pegfit");
            return self.startAutoplay(p, games, master, pairs, threads, game_hash_mb, openings, pegfit, out);
        }
        if (openings != null) return fail(out, "bad-autoplay", "openings");
        if (pegfit != null) return fail(out, "bad-autoplay", "pegfit");

        const gen = try self.gpa.create(movegen.Generator);
        defer self.gpa.destroy(gen);
        gen.* = .init(self.gpa, &p.board, p.lexicon.kwg, p.dist);
        defer gen.deinit();
        gen.word_map = p.word_map;
        gen.rit = p.rit;
        var cross_cache: cross_set.Cache = try .init(self.gpa, cross_set.Cache.default_index_bits);
        defer cross_cache.deinit(self.gpa);
        for (0..games) |gi| {
            const seed = game_mod.deriveSeed(master, if (pairs) gi / 2 else gi);
            var g: game_mod.Game = .start(p, seed, pairs);
            g.cross_cache = &cross_cache;
            gen.board = &g.pos.board;
            while (g.playing) {
                const best = try game_mod.playStaticTurn(&g, gen);
                if (show_moves) {
                    try out.print("move {d} ", .{gi});
                    // The board shows the move: its through tiles are there.
                    try best.move.formatOn(&g.pos.board, p.dist, out);
                    try out.print(" score {d} equity {d}\n", .{ best.move.score, best.equity });
                }
            }
            try out.print("game {d} score {d} {d} turns {d}\n", .{ gi, g.pos.scores[0], g.pos.scores[1], g.turn });
        }
        try out.print("autoplayok games {d}\n", .{games});
    }

    /// `autoplayer <1|2> <name> gen [softmax <temperature>] [wordcost <p>]
    /// [longcost <p>] [findslope <p>] [commonwords <lexicon>] [twos 0|1]`:
    /// the bot `autoplay ... log`
    /// plays as player 1 or 2 (the name its log gives), with the options
    /// of `go gen`: HastyBot, or a filtering bot. `autoplayer <1|2> <name>
    /// auto [...]`: a searching bot (autoSearcher). Either takes quick
    /// endgames (PlayerOptions).
    fn autoplayer(self: *Engine, args: []const u8, out: *Writer) Error!void {
        var params: Params = .init(args);
        const which = (try params.int(u2, 1, 2)) orelse return fail(out, "bad-autoplayer", "player");
        const name = params.it.next() orelse return fail(out, "bad-autoplayer", "name");
        if (name.len > AutoPlayer.max_name) return fail(out, "bad-autoplayer", "name");
        const mode = params.it.next() orelse return fail(out, "bad-autoplayer", "mode");
        var ap: AutoPlayer = .{};
        var quick: PlayerOptions = .{};
        if (std.mem.eql(u8, mode, "auto")) {
            ap.player = .{ .search = try autoSearcher(&params, &quick, out) orelse return };
        } else if (std.mem.eql(u8, mode, "gen")) {
            ap.player = try self.autoFilter(&params, &quick, out) orelse return;
        } else if (std.mem.eql(u8, mode, "ml")) {
            ap.player = try autoMl(&params, &quick, &ap, out) orelse return;
        } else return fail(out, "bad-autoplayer", mode);
        if (quick.values.none and (quick.values.leaves.len > 0 or quick.values.peg.len > 0))
            return fail(out, "bad-autoplayer", "noleave");
        ap.quick = quick.get();
        ap.values = quick.values;
        @memcpy(ap.name_buf[0..name.len], name);
        ap.name_len = name.len;
        self.autoplayers[which - 1] = ap;
    }

    /// A searching bot's options (game/elite.zig): `endgame`, `peg` and
    /// `sim` 0 to go without that search (the best move by static equity
    /// instead), `depth <n>` every sim that deep, `minplies <n>` sims before
    /// the late game at least that deep (default 2), and the sim's
    /// `candidates`, `stopcondition`, `cap`, `bestcap`, `cycle 0|1`,
    /// `leaves 0|1`, `leafbag <n>`, `leafplies <n>` and `inferbudget <n>`
    /// (a read first; default none), as `go sim` takes them; and quick
    /// endgames (PlayerOptions) for a bot without the endgame. Null after
    /// writing an error.
    fn autoSearcher(params: *Params, quick: *PlayerOptions, out: *Writer) Error!?elite.Options {
        var o: elite.Options = .{};
        while (params.it.next()) |key| {
            if (try quick.parse(params, key)) |ok| {
                if (!ok) return failNull(elite.Options, out, "bad-autoplayer", key);
            } else if (std.mem.eql(u8, key, "endgame") or std.mem.eql(u8, key, "peg") or std.mem.eql(u8, key, "sim") or
                std.mem.eql(u8, key, "cycle") or std.mem.eql(u8, key, "leaves"))
            {
                const on = (try params.int(u1, 0, 1) orelse return failNull(elite.Options, out, "bad-autoplayer", key)) == 1;
                if (std.mem.eql(u8, key, "endgame")) o.searches.endgame = on;
                if (std.mem.eql(u8, key, "peg")) o.searches.peg = on;
                if (std.mem.eql(u8, key, "sim")) o.searches.sim = on;
                if (std.mem.eql(u8, key, "cycle")) o.cycle = on;
                if (std.mem.eql(u8, key, "leaves")) o.leaves = on;
            } else if (std.mem.eql(u8, key, "depth")) {
                o.searches.fixed_plies = try params.int(u32, 1, sim_mod.max_plies) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
            } else if (std.mem.eql(u8, key, "minplies")) {
                o.searches.min_plies = try params.int(u32, 1, sim_mod.max_plies) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
            } else if (std.mem.eql(u8, key, "candidates")) {
                o.candidates = try params.int(usize, 1, 1000) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
            } else if (std.mem.eql(u8, key, "stopcondition")) {
                const v = params.it.next() orelse return failNull(elite.Options, out, "bad-autoplayer", key);
                o.stop = stopCondition(v) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
            } else if (std.mem.eql(u8, key, "cap")) {
                o.cap = try params.int(u64, 1, std.math.maxInt(u64)) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
            } else if (std.mem.eql(u8, key, "bestcap")) {
                o.best_cap = try params.int(u64, 0, std.math.maxInt(u64)) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
            } else if (std.mem.eql(u8, key, "inferbudget")) {
                o.infer_budget = try params.int(u32, 0, 1_000_000) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
            } else if (std.mem.eql(u8, key, "leafbag")) {
                o.leaf_bag = try params.int(u32, 0, 100) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
            } else if (std.mem.eql(u8, key, "leafplies")) {
                o.leaf_depth = try params.int(u32, 0, endgame.max_variant) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
            } else if (try readOption(params, key, &o.read)) |ok| {
                if (!ok) return failNull(elite.Options, out, "bad-autoplayer", key);
            } else if (std.mem.eql(u8, key, "oracle")) {
                o.oracle = true;
            } else if (std.mem.eql(u8, key, "carry")) {
                o.carry_power = params.float(0, 100) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
            } else if (std.mem.eql(u8, key, "carrybag")) {
                o.carry_min_bag = try params.int(i32, 0, 1000) orelse return failNull(elite.Options, out, "bad-autoplayer", key);
            } else return failNull(elite.Options, out, "bad-autoplayer", key);
        }
        return o;
    }

    /// HastyBot or a filtering bot, from `go gen`'s options, and its
    /// quick endgames (PlayerOptions). Null after writing an error.
    /// The ML bot's options (game/mlbot.zig): `model <name>` (default: the
    /// option Model), `candidates <n>` (50) and `decided <x>` (0.97; 0:
    /// off), and quick endgames (PlayerOptions). Its net is opened when a
    /// run starts. Null after writing an error.
    fn autoMl(params: *Params, quick: *PlayerOptions, ap: *AutoPlayer, out: *Writer) Error!?autoplay_mod.Player {
        var o: mlbot.Options = .{ .net = undefined };
        while (params.it.next()) |key| {
            if (try quick.parse(params, key)) |ok| {
                if (!ok) return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
            } else if (std.mem.eql(u8, key, "model")) {
                const name = params.it.next() orelse return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
                if (name.len > AutoPlayer.max_name) return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
                @memcpy(ap.model_buf[0..name.len], name);
                ap.model_len = name.len;
            } else if (std.mem.eql(u8, key, "candidates")) {
                o.candidates = try params.int(usize, 1, 1000) orelse return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
            } else if (std.mem.eql(u8, key, "decided")) {
                const x = params.float(0, 1) orelse return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
                o.decided = @floatCast(x);
            } else return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
        }
        return .{ .ml = o };
    }

    /// A filtering bot's costs and temperature (game/filter.zig), for `go
    /// gen` and `autoplayer`: `softmax <temperature>`, `wordcost <p>`,
    /// `longcost <p>`, `findslope <p>`. Null if `key` isn't one of them,
    /// false for a bad value.
    fn filterOption(params: *Params, key: []const u8, filt: *filter_mod.Filter) ?bool {
        const Key = enum { softmax, wordcost, longcost, findslope };
        const k = std.meta.stringToEnum(Key, key) orelse return null;
        const x = params.float(0, 1e9) orelse return false;
        switch (k) {
            .softmax => {
                if (!(x > 0)) return false;
                filt.temperature = x;
            },
            .wordcost => filt.costs.word = x,
            .longcost => filt.costs.long = x,
            .findslope => filt.costs.find_slope = x,
        }
        return true;
    }

    fn autoFilter(self: *Engine, params: *Params, quick: *PlayerOptions, out: *Writer) Error!?autoplay_mod.Player {
        var filt: filter_mod.Filter = .{};
        var random: ?autoplay_mod.Random = null;
        while (params.it.next()) |key| {
            if (try quick.parse(params, key)) |ok| {
                if (!ok) return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
            } else if (filterOption(params, key, &filt)) |ok| {
                if (!ok) return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
            } else if (std.mem.eql(u8, key, "commonwords")) {
                const lex_name = params.it.next() orelse return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
                const lex = self.store.lexicon(self.options.data_path, lex_name) catch |err| {
                    try self.dataError(err, out);
                    return null;
                };
                filt.common = lex.kwg;
            } else if (std.mem.eql(u8, key, "twos")) {
                filt.twos = (try params.int(u1, 0, 1) orelse return failNull(autoplay_mod.Player, out, "bad-autoplayer", key)) == 1;
            } else if (std.mem.eql(u8, key, "random")) {
                const temperature = params.float(0, 1e9) orelse return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
                const bag = try params.int(i32, 0, 1000) orelse return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
                random = .{ .temperature = temperature, .bag = bag };
            } else return failNull(autoplay_mod.Player, out, "bad-autoplayer", key);
        }
        if (random) |r| {
            if (filt.active()) return failNull(autoplay_mod.Player, out, "bad-autoplayer", "random");
            return .{ .random = r };
        }
        return if (filt.active()) .{ .filter = filt } else .static;
    }

    fn startAutoplay(self: *Engine, p: *const Position, games: u64, master: u64, pairs: bool, threads: u32, game_hash_mb: u64, openings: ?autoplay_mod.Openings, pegfit: ?pegfit_mod.Settings, out: *Writer) Error!void {
        const run = try self.gpa.create(AutoplayRun);
        run.* = .{
            .engine = self,
            .base = p.*,
            .names = undefined,
            .players = undefined,
            .games = games,
            .master = master,
            .pairs = pairs,
            .threads = threads,
            .openings = openings,
            .pegfit = pegfit,
        };
        var searching = false;
        for (0..2) |i| {
            run.names[i] = self.autoplayers[i].name(@intCast(i));
            var pl = self.autoplayers[i].player;
            switch (pl) {
                .static, .random => {},
                .filter => |*f| {
                    f.game_lexicon = p.lexicon.kwg;
                    f.anagrams = p.lexicon.kwg.alpha;
                },
                .search => |o| {
                    searching = true;
                    if (o.infer_budget > 0) run.log_reads = true;
                    if (o.infer_budget > 0 and o.carry_power > 0) run.log_carry = true;
                },
                .ml => |*o| o.net = try self.valueNet(p, self.autoplayers[i].model(), out) orelse {
                    self.gpa.destroy(run);
                    return;
                },
            }
            run.players[i] = pl;
            run.quick[i] = self.autoplayers[i].quick;
            if (run.quick[i] != null) searching = true;
            run.values[i] = self.playerValues(p, &self.autoplayers[i].values) catch |err| {
                self.gpa.destroy(run);
                return switch (err) {
                    error.OutOfMemory => error.OutOfMemory,
                    else => |e| self.dataError(e, out),
                };
            };
        }
        if (searching) {
            // Each game's endgame table, a setting of the run.
            const win_table = self.store.winTable(self.options.data_path) catch |err| {
                self.gpa.destroy(run);
                return self.dataError(err, out);
            };
            try self.ensureZobrist(p.board.dim);
            run.search = .{ .io = self.io, .win_table = win_table, .zobrist = &self.zobrist.? };
            run.tt_bytes = game_hash_mb << 20;
        }
        self.startSearch(&run.bg, AutoplayRun.runBg);
    }

    /// `go turn <1|2> [seed <s>] [turn <n>]`: autoplayer 1's or 2's move
    /// for the player to move, as its turn in the engine's autoplay plays
    /// it (its quick endgames, its own equity values; a searching bot sees
    /// only its own rack and the last move), for a game another program
    /// referees. Its rolls and searches are seeded by `seed` and the turn
    /// number `turn`. Writes `info turn eq <equity>`, the move's equity as
    /// the bot valued it (the autoplay log's), then `bestmove <move>`,
    /// before taking the next command.
    fn goTurn(self: *Engine, p: *const Position, params: *Params, out: *Writer) Error!void {
        const which = (try params.int(u2, 1, 2)) orelse return fail(out, "bad-go", "player");
        var seed: u64 = 1;
        var turn: u32 = 0;
        var opp_since_bingo: u32 = 0;
        while (params.it.next()) |key| {
            if (std.mem.eql(u8, key, "seed")) {
                seed = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "turn")) {
                turn = try params.int(u32, 0, 10_000) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "oppbingo")) {
                opp_since_bingo = try params.int(u32, 0, 10_000) orelse return fail(out, "bad-go", key);
            } else return fail(out, "bad-go", key);
        }
        if (p.racks[0].num_tiles == 0) return fail(out, "bad-position", "no-rack");
        const ap = &self.autoplayers[which - 1];
        var player = ap.player;
        switch (player) {
            .filter => |*f| {
                f.game_lexicon = p.lexicon.kwg;
                f.anagrams = p.lexicon.kwg.alpha;
            },
            .ml => |*o| o.net = try self.valueNet(p, ap.model(), out) orelse return,
            else => {},
        }
        const values = self.playerValues(p, &ap.values) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => |e| self.dataError(e, out),
        };
        var runner: autoplay_mod.Runner = try .init(self.gpa, p, .{ player, player });
        defer runner.deinit();
        runner.quick[0] = ap.quick;
        runner.values[0] = values;
        if (player == .search or ap.quick != null) {
            const win_table = self.store.winTable(self.options.data_path) catch |err| return self.dataError(err, out);
            try self.ensureZobrist(p.board.dim);
            runner.setSearch(.{ .io = self.io, .win_table = win_table, .zobrist = &self.zobrist.? }, default_game_hash_mb << 20);
        }
        const game_seed = game_mod.deriveSeed(seed, turn);
        var g = game_mod.Game.fromPosition(p, game_seed) catch return fail(out, "bad-position", "tiles");
        // The opponent holds a full rack, its unknown tiles out of the bag,
        // as in the refereed game: with the bag empty, every unseen tile.
        if (p.full_racks) g.fillRack(1);
        g.turn = turn;
        if (!g.playing) return fail(out, "bad-position", "game-over");
        try self.provenance(p, out);
        runner.install(&g, 0);
        var prng: std.Random.DefaultPrng = .init(std.mem.readInt(u64, game_seed[0..8], .little));
        const c = runner.chooseMove(&g, 0, p.last_move, null, prng.random(), autoplay_mod.turnSeed(game_seed, turn), opp_since_bingo) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return fail(out, "turn-failed", @errorName(err)),
        };
        try out.print("info turn eq {d}\nbestmove ", .{c.equity});
        try c.move.formatOn(&p.board, p.dist, out);
        try out.writeAll("\n");
    }

    /// An autoplayer's own equity values (ValueFiles) for a run on `p`, or
    /// null for the position's.
    fn playerValues(self: *Engine, p: *const Position, files: *const ValueFiles) data.Error!?autoplay_mod.Values {
        if (!files.any()) return null;
        if (files.none) return .{ .leaves = null, .peg = &.{}, .rit = null };
        var v: autoplay_mod.Values = .{ .leaves = p.leaves, .peg = p.peg, .rit = p.rit };
        const data_path = self.options.data_path;
        if (files.leaves.get()) |f| {
            const l = try self.store.namedLeaves(data_path, p.lexiconName(), f);
            v.leaves = &l.klv;
            // A rack table holds one leave file's values.
            v.rit = null;
            if (p.word_map) |w| v.rit = try self.store.rackInfoTable(data_path, p.lexiconName(), p.lexicon, l, w, p.dist, self.options.rack_tables);
        }
        if (files.peg.get()) |f| v.peg = try self.store.namedPreEndgame(data_path, p.lexiconName(), f);
        return v;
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
        switch (m) {
            .turn => return self.goTurn(p, &params, out),
            .gen => return self.goGen(p, &params, out),
            .sim => return self.goSim(p, &params, out),
            .infer => return self.goInfer(p, &params, out),
            .endgame => return self.goEndgame(p, &params, out),
            .peg => return self.goPeg(p, &params, out),
            .auto => return self.goAuto(p, &params, out),
        }
    }

    /// `go auto`: the elite bot's turn. With seven tiles or fewer unseen,
    /// the endgame; with eight, the pre-endgame; else a sim with inference
    /// first (SIU.md). `movetime` caps the whole turn (default 180 s).
    fn goAuto(self: *Engine, p: *const Position, params: *Params, out: *Writer) Error!void {
        const gpa = self.gpa;
        var turn_ms: u64 = default_auto_ms;
        var infer_budget: u32 = default_auto_infer_budget;
        var infer_ms: ?u64 = null;
        // Parameters handed on as given, and those the chosen mode alone
        // takes, by mode.
        var common: std.ArrayList(u8) = .empty;
        defer common.deinit(gpa);
        var sim_args: std.ArrayList(u8) = .empty;
        defer sim_args.deinit(gpa);
        var depth: ?u32 = null;
        var firstwin = false;
        while (params.it.next()) |key| {
            if (std.mem.eql(u8, key, "movetime")) {
                turn_ms = try params.int(u64, 1, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "inferbudget")) {
                infer_budget = try params.int(u32, 0, 1_000_000) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "infertime")) {
                infer_ms = try params.int(u64, 1, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "useinference")) {
                // Always, unless `inferbudget 0`.
            } else if (std.mem.eql(u8, key, "depth")) {
                depth = try params.int(u32, 1, endgame.max_variant) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "firstwin")) {
                firstwin = true;
            } else if (std.mem.eql(u8, key, "threads") or std.mem.eql(u8, key, "top")) {
                const v = params.it.next() orelse return fail(out, "bad-go", key);
                try common.print(gpa, " {s} {s}", .{ key, v });
            } else if (std.mem.eql(u8, key, "only") or std.mem.eql(u8, key, "also")) {
                try common.print(gpa, " {s}", .{key});
                while (params.it.peek()) |t| {
                    if (!isMoveToken(t)) break;
                    try common.print(gpa, " {s}", .{params.it.next().?});
                }
            } else if (std.mem.eql(u8, key, "seed") or std.mem.eql(u8, key, "candidates") or std.mem.eql(u8, key, "iterations") or
                std.mem.eql(u8, key, "stopcondition") or std.mem.eql(u8, key, "leaves") or std.mem.eql(u8, key, "cap") or
                std.mem.eql(u8, key, "bestcap") or std.mem.eql(u8, key, "summaries") or std.mem.eql(u8, key, "infertau") or
                std.mem.eql(u8, key, "infertaucap") or std.mem.eql(u8, key, "inferiterations") or std.mem.eql(u8, key, "carry") or
                std.mem.eql(u8, key, "carrybag") or std.mem.eql(u8, key, "leafbag") or std.mem.eql(u8, key, "leafplies"))
            {
                const v = params.it.next() orelse return fail(out, "bad-go", key);
                try sim_args.print(gpa, " {s} {s}", .{ key, v });
            } else return fail(out, "bad-go", key);
        }
        if (p.racks[0].num_tiles == 0) return fail(out, "bad-position", "no-rack");
        var args: std.ArrayList(u8) = .empty;
        defer args.deinit(gpa);
        // The elite bot's choice of search (game/elite.zig), its sims five
        // plies deep before the late game.
        const pl = elite.plan(p, .{ .min_plies = default_auto_sim_plies });
        const search_endgame = pl.phase == .endgame;
        const search_peg = pl.phase == .peg;
        const mode: []const u8 = @tagName(pl.phase);
        if (search_endgame) {
            // A move that goes out and wins is played at once.
            const plies = depth orelse pl.plies;
            try args.print(gpa, "depth {d} winout movetime {d}{s}{s}", .{ plies, turn_ms, if (firstwin) " firstwin" else "", common.items });
        } else if (search_peg) {
            const plies: u32 = depth orelse pl.plies;
            try args.print(gpa, "depth {d} cutoff movetime {d}{s}", .{ plies, turn_ms, common.items });
        } else {
            // The read gets at most a fifth of the turn.
            const plies = if (depth) |d| @min(d, sim_mod.max_plies) else pl.plies;
            try args.print(gpa, "candidates {d} depth {d} stopcondition 99 cap {d} bestcap {d} cycle 1 movetime {d}", .{
                default_auto_candidates, plies, elite_sim_cap, default_sim_best_cap, turn_ms,
            });
            if (infer_budget > 0) try args.print(gpa, " inferbudget {d} infertime {d}", .{ infer_budget, infer_ms orelse @min(default_auto_infer_ms, turn_ms / 5 + 1) });
            // The analyzer's endgame searches (gameanalysis/analyzer.go):
            // from 7 or fewer in the bag the rollouts search, 2 plies deep,
            // the endgames they reach, and get them right about 99 times in
            // 100 against 94 for a greedy playout alone, but a sim takes
            // about 17 times as long, so one with a movetime gets that many
            // times fewer rollouts.
            // For the bot (`go auto`, the Lambda's BestBot), uncomment:
            // try args.appendSlice(gpa, " leafbag 7");
            try args.print(gpa, "{s}{s}", .{ sim_args.items, common.items });
        }
        try out.print("info string mode {s}\n", .{mode});
        var sub: Params = .init(args.items);
        if (search_endgame) return self.goEndgame(p, &sub, out);
        if (search_peg) return self.goPeg(p, &sub, out);
        return self.goSim(p, &sub, out);
    }

    /// The line that says what produced a search's results.
    fn provenance(self: *Engine, p: *const Position, out: *Writer) Writer.Error!void {
        try out.print("info string provenance engine={s}/{s} leaves={s} winpct=default lexicon={s}", .{
            engine_name,                                          self.version,
            if (p.leaves_name.len > 0) p.leaves_name else "none", p.lexiconName(),
        });
        // A pre-endgame table other than the lexicon's.
        if (p.pegFile().len > 0) try out.print(" preendgame={s}", .{p.pegFile()});
        try out.writeAll("\n");
    }

    /// `go gen [top <n>]`: the best moves by static equity (score,
    /// leave value, and the opening, pre-endgame and endgame adjustments).
    /// With a filtering bot's options (filterOption, `commonwords
    /// <lexicon>`, `twos 1`), its move (game/filter.zig), rolled from
    /// `seed`; `trace 1` writes each move it could choose first.
    fn goGen(self: *Engine, p: *const Position, params: *Params, out: *Writer) Error!void {
        var top: usize = 1;
        var also: std.ArrayList([]const u8) = .empty;
        defer also.deinit(self.gpa);
        var filt: filter_mod.Filter = .{};
        var common_name: ?[]const u8 = null;
        var seed: u64 = 1;
        var trace = false;
        while (params.it.next()) |key| {
            if (filterOption(params, key, &filt)) |ok| {
                if (!ok) return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "commonwords")) {
                common_name = params.it.next() orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "twos") or std.mem.eql(u8, key, "trace")) {
                const on = (try params.int(u1, 0, 1) orelse return fail(out, "bad-go", key)) == 1;
                if (key[1] == 'w') filt.twos = on else trace = on;
            } else if (std.mem.eql(u8, key, "seed")) {
                seed = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "also")) {
                try params.moves(self.gpa, &also);
            } else if (std.mem.eql(u8, key, "top")) {
                top = try params.int(usize, 1, 100_000) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "movetime") or std.mem.eql(u8, key, "threads")) {
                // Answered at once, on one thread.
                _ = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
            } else if (!try params.ignore(key, out)) return fail(out, "bad-go", key);
        }
        var rack = p.racks[0];
        if (rack.num_tiles > movegen.rack_tile_limit) return fail(out, "rack-too-big", "");
        if (common_name) |name| {
            const lex = self.store.lexicon(self.options.data_path, name) catch |err| return self.dataError(err, out);
            filt.common = lex.kwg;
        }
        if (filt.active()) {
            filt.game_lexicon = p.lexicon.kwg;
            filt.anagrams = p.lexicon.kwg.alpha;
            try self.provenance(p, out);
            return self.filteredGen(p, &filt, seed, trace, out);
        }
        try self.provenance(p, out);
        if (top == 1 and also.items.len == 0) {
            var gen = movegen.Generator.init(self.gpa, @constCast(&p.board), p.lexicon.kwg, p.dist);
            defer gen.deinit();
            gen.word_map = p.word_map;
            gen.rit = p.rit;
            const ex = movegen.exchangeRules(p.unseenBy(0), p.lexiconName());
            gen.max_can_exchange = ex.max;
            const ctx = p.equityContext();
            const best = try gen.genBest(&rack, ex.allowed, &ctx);
            try writeGenLine(p, &best.move, best.equity, out);
            try out.writeAll("bestmove ");
            try best.move.formatOn(&p.board, p.dist, out);
            return out.writeAll("\n");
        }
        const ranked = try rankedMoves(self.gpa, p, top);
        defer self.gpa.free(ranked);
        var given: std.ArrayList(Move) = .empty;
        defer given.deinit(self.gpa);
        for (also.items) |text| try given.append(self.gpa, findMove(p, ranked, text) orelse return fail(out, "bad-move", text));
        for (ranked, 0..) |*r, i| {
            if (i < top or isAlso(given.items, &r.m)) try writeGenLine(p, &r.m, r.eq, out);
        }
        // Moves given that the list doesn't hold (placedPlay), after it.
        const ctx = p.equityContext();
        for (given.items) |*m| {
            for (ranked) |*r| {
                if (peg.sameMove(&r.m, m)) break;
            } else {
                const lv = m.leave(&p.racks[0]);
                try writeGenLine(p, m, if (m.kind == .pass) equity.static_pass_penalty else ctx.equity(m, &lv), out);
            }
        }
        try out.writeAll("bestmove ");
        if (ranked.len > 0) try ranked[0].m.formatOn(&p.board, p.dist, out) else try out.writeAll("pass");
        try out.writeAll("\n");
    }

    /// A filtering bot's move, from the moves by equity (in WordSmog, Go's
    /// pool for one move); a pass if its list rules out every one.
    fn filteredGen(self: *Engine, p: *const Position, filt: *const filter_mod.Filter, seed: u64, trace: bool, out: *Writer) Error!void {
        const ranked = try rankedMoves(self.gpa, p, 1);
        defer self.gpa.free(ranked);
        var prng: std.Random.DefaultPrng = .init(seed);
        var random = prng.random();
        const rolls: filter_mod.Rolls = .fromRandom(&random);
        const Trace = struct {
            p: *const Position,
            ranked: []const Ranked,
            out: *Writer,
            err: ?Writer.Error = null,

            pub fn look(t: *@This(), l: filter_mod.Look) void {
                t.write(l) catch |e| {
                    t.err = e;
                };
            }

            fn write(t: *@This(), l: filter_mod.Look) Writer.Error!void {
                try t.out.writeAll("info filter move ");
                try t.ranked[l.index].m.formatOn(&t.p.board, t.p.dist, t.out);
                try t.out.print(" eq {d} cost {d} prob {d}\n", .{ t.ranked[l.index].eq, l.cost, l.prob });
            }
        };
        var tr: Trace = .{ .p = p, .ranked = ranked, .out = out };
        var weights: std.ArrayList(f64) = .empty;
        defer weights.deinit(self.gpa);
        const pick = if (trace)
            try filter_mod.choose(filt, &p.board, p.dist, ranked, rolls, &tr, &weights, self.gpa)
        else
            try filter_mod.choose(filt, &p.board, p.dist, ranked, rolls, null, &weights, self.gpa);
        if (tr.err) |e| return e;
        try out.writeAll("bestmove ");
        if (pick) |i| {
            try ranked[i].m.formatOn(&p.board, p.dist, out);
        } else try out.writeAll("pass");
        try out.writeAll("\n");
    }

    fn writeGenLine(p: *const Position, m: *const Move, eq: f64, out: *Writer) Writer.Error!void {
        try out.writeAll("info gen move ");
        try m.formatOn(&p.board, p.dist, out);
        try out.print(" score {d} eq {d} leave ", .{ m.score, eq });
        try writeRack(m.leave(&p.racks[0]), p.dist, out);
        try out.writeAll("\n");
    }

    /// Debug: `gen raw` lists every tile play for the player on turn in
    /// the order the move generator makes them (rows, then columns; anchor
    /// by anchor), with their scores, then `genok count <n>`. Searches that
    /// keep the first of equal moves depend on this order.
    fn printRawMoves(self: *Engine, out: *Writer) Error!void {
        const p = &(self.position orelse return fail(out, "no-position", ""));
        var gen = movegen.Generator.init(self.gpa, &p.board, p.lexicon.kwg, p.dist);
        defer gen.deinit();
        var rack = p.racks[0];
        try gen.genAll(&rack, false);
        var n: usize = 0;
        for (gen.plays.items) |*m| {
            if (m.kind != .play) continue;
            try out.writeAll("move ");
            try m.formatOn(&p.board, p.dist, out);
            try out.print(" score {d}\n", .{m.score});
            n += 1;
        }
        try out.print("genok count {d}\n", .{n});
    }

    /// Debug: every move for the player on turn with its score and static
    /// equity (a pass gets the static pass penalty, as in the Go static
    /// player's move list), best first, then `genok count <n>`.
    fn printMoves(self: *Engine, out: *Writer) Error!void {
        const p = &(self.position orelse return fail(out, "no-position", ""));
        const ranked = try rankedMoves(self.gpa, p, 0);
        defer self.gpa.free(ranked);
        for (ranked) |*r| {
            try out.writeAll("move ");
            try r.m.formatOn(&p.board, p.dist, out);
            try out.print(" score {d} equity {d}\n", .{ r.m.score, r.eq });
        }
        try out.print("genok count {d}\n", .{ranked.len});
    }

    /// `go sim`: a Monte Carlo sim of the best plays by static equity (or
    /// of the moves given), on the `Threads` option's workers, in the
    /// background. Plain, it rolls every play out until stopped (or for
    /// `iterations`); with `stopcondition` it is a best-arm run.
    /// `movetime` stops it after that many milliseconds. With two tiles or
    /// fewer in the bag the rollouts search the endgames they reach
    /// (`leaves 0` plays them out instead; `leafbag <n>`: with n or fewer,
    /// and the endgames their last plies reach too; `leafplies <n>`: the
    /// searches n plies deep, 0 to play them out greedily). Progress lines as it
    /// runs, then a status line, one `info sim` line per play, best first, and
    /// `bestmove`.
    fn goSim(self: *Engine, p: *const Position, params: *Params, out: *Writer) Error!void {
        var plies: u32 = 2;
        var iterations: u64 = 0;
        var num_plays: usize = 15;
        var seed: u64 = 1;
        var stop: ?u32 = null;
        var cap: u64 = default_sim_cap;
        var best_cap: u64 = default_sim_best_cap;
        var time_ms: u64 = 0;
        var cycle = false;
        var infer_budget: u32 = 0;
        var read_opts: infer_mod.Options = .{};
        var infer_ms: u64 = 0;
        var budget_given = false;
        var use_read = false;
        var last_read = false;
        var carry: CarryOptions = .{};
        var leaves = true;
        var leaf_bag: ?u32 = null;
        var leaf_depth: ?u32 = null;
        var summarize = true;
        var log_path: ?[]const u8 = null;
        var top: usize = std.math.maxInt(usize);
        var threads = self.options.threads;
        var only: std.ArrayList([]const u8) = .empty;
        defer only.deinit(self.gpa);
        var also: std.ArrayList([]const u8) = .empty;
        defer also.deinit(self.gpa);
        while (params.it.next()) |key| {
            if (std.mem.eql(u8, key, "depth")) {
                plies = try params.int(u32, 1, sim_mod.max_plies) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "iterations")) {
                iterations = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "candidates")) {
                num_plays = try params.int(usize, 1, 1000) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "seed")) {
                seed = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "stopcondition")) {
                const v = params.it.next() orelse return fail(out, "bad-go", key);
                stop = stopCondition(v) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "movetime")) {
                time_ms = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "threads")) {
                threads = try params.int(u32, 1, threads_max) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "useinference")) {
                use_read = true;
            } else if (std.mem.eql(u8, key, "lastread")) {
                last_read = true;
            } else if (std.mem.eql(u8, key, "only")) {
                try params.moves(self.gpa, &only);
            } else if (std.mem.eql(u8, key, "also")) {
                try params.moves(self.gpa, &also);
            } else if (std.mem.eql(u8, key, "cap")) {
                cap = try params.int(u64, 1, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "bestcap")) {
                best_cap = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "cycle")) {
                cycle = (try params.int(u32, 0, 1) orelse return fail(out, "bad-go", key)) == 1;
            } else if (std.mem.eql(u8, key, "inferbudget")) {
                infer_budget = try params.int(u32, 0, 1_000_000) orelse return fail(out, "bad-go", key);
                budget_given = true;
            } else if (std.mem.eql(u8, key, "infertime")) {
                infer_ms = try params.int(u64, 1, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
            } else if (try readOption(params, key, &read_opts)) |ok| {
                if (!ok) return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "carry") or std.mem.eql(u8, key, "carrybag")) {
                _ = carry.parse(key, params) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "leaves")) {
                leaves = (try params.int(u32, 0, 1) orelse return fail(out, "bad-go", key)) == 1;
            } else if (std.mem.eql(u8, key, "leafbag")) {
                leaf_bag = try params.int(u32, 0, 100) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "leafplies")) {
                leaf_depth = try params.int(u32, 0, endgame.max_variant) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "top")) {
                top = try params.int(usize, 1, std.math.maxInt(usize)) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "summaries")) {
                summarize = (try params.int(u32, 0, 1) orelse return fail(out, "bad-go", key)) == 1;
            } else if (std.mem.eql(u8, key, "log")) {
                log_path = params.it.next() orelse return fail(out, "bad-go", key);
            } else if (!try params.ignore(key, out)) return fail(out, "bad-go", key);
        }
        if (p.racks[0].num_tiles > movegen.rack_tile_limit) return fail(out, "rack-too-big", "");
        const win_table = self.store.winTable(self.options.data_path) catch |err| return self.dataError(err, out);
        if (log_path != null and self.store.source.createFn == null) return fail(out, "cannot-log", "");
        // `lastread`: the last `go infer`'s read, of this position, dealt
        // from instead of reading again.
        const read_from: ?*InferSearch = if (!last_read) null else blk: {
            const prev = self.last_read orelse return fail(out, "no-read", "");
            const rs: *InferSearch = @alignCast(@fieldParentPtr("bg", prev));
            if (rs.key == 0 or rs.key != self.position_key) return fail(out, "no-read", "other-position");
            if (rs.result == null and rs.carried == null) return fail(out, "no-read", "");
            break :blk rs;
        };

        // The candidates: those given, else the best by static equity and
        // any added.
        const ranked = try rankedMoves(self.gpa, p, num_plays);
        defer self.gpa.free(ranked);
        var cands: std.ArrayList(Move) = .empty;
        defer cands.deinit(self.gpa);
        if (only.items.len == 0) {
            for (ranked[0..@min(num_plays, ranked.len)]) |r| try cands.append(self.gpa, r.m);
        }
        for ([_][]const []const u8{ only.items, also.items }) |texts| {
            for (texts) |text| {
                const m = findMove(p, ranked, text) orelse return fail(out, "bad-move", text);
                for (cands.items) |*c| {
                    if (peg.sameMove(c, &m)) break;
                } else try cands.append(self.gpa, m);
            }
        }
        if (p.racks[1].num_tiles > movegen.rack_tile_limit) return fail(out, "bad-position", "opponent-rack");
        try self.provenance(p, out);

        const moves = try cands.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(moves);
        const game_seed = game_mod.deriveSeed(seed, 0);
        const g = try self.gpa.create(game_mod.Game);
        errdefer self.gpa.destroy(g);
        g.* = game_mod.Game.fromPosition(p, game_seed) catch return fail(out, "bad-position", "");
        const turn = positionTurn(p);
        const sim = try sim_mod.Sim.create(self.gpa, g, game_seed, turn, moves, plies, win_table, threads);
        errdefer sim.destroy();
        // The plays given with `also` are kept: never merged with similar
        // ones by a best-arm run, and topped up to the leader's samples
        // when it stops (Macondo's AvoidPruningMoves).
        for (also.items) |text| {
            const m = findMove(p, ranked, text).?;
            for (sim.plays) |*play| {
                if (peg.sameMove(&play.move, &m)) play.also = true;
            }
        }
        if (summarize) try sim.summarizeRollouts();
        // The rollout log, written as the sim goes.
        var log: ?*RolloutLog = null;
        if (log_path) |path| {
            const stream = self.store.source.createFn.?(self.store.source.ctx, path) catch return fail(out, "log-failed", path);
            errdefer stream.close();
            const l = try self.gpa.create(RolloutLog);
            errdefer self.gpa.destroy(l);
            l.* = .{ .stream = stream, .path = undefined, .path_len = @min(path.len, 256), .log = .{ .ctx = undefined, .writeFn = RolloutLog.write, .ld = p.dist } };
            @memcpy(l.path[0..l.path_len], path[0..l.path_len]);
            l.log.ctx = l;
            sim.setLog(&l.log);
            log = l;
        }
        errdefer if (log) |l| l.destroy(self.gpa);
        // The tiles known to be on the opponent's rack are dealt to them
        // every rollout (an inference's read takes their place).
        var known: [movegen.rack_tile_limit]tiles.MachineLetter = undefined;
        sim.setKnownOpp(known[0..p.racks[1].tiles(&known)]);
        if (leaf_bag) |n| {
            sim.leaf_bag = n;
            sim.leaf_last = true;
        }
        if (leaf_depth) |d| sim.leaf_depth = d;
        if (leaves and sim.leavesApply()) {
            // The endgame leaves' searches share the engine's table, kept
            // from sim to sim as Go keeps its.
            try self.ensureZobrist(p.board.dim);
            if (self.tt.slots.len == 0) try self.tt.reset(self.gpa, @as(u64, self.options.hash_mb) << 20);
            sim.setEndgameLeaves(.{ .tt = &self.tt, .zobrist = &self.zobrist.? });
        }
        // The read first: `inferbudget` mini-sims (`infertime` a cap on
        // them); `infertime` alone, as many as fit in that time;
        // `useinference` alone, the default budget.
        const timed_read = !budget_given and infer_ms > 0;
        if (!budget_given and use_read and !timed_read) infer_budget = (infer_mod.Options{}).budget;
        var reading: ?Search.Reading = null;
        if (read_from) |rs| {
            // The read moves to the sim (whose `result` queries then
            // answer from it).
            const copy = try self.gpa.create(Position);
            copy.* = p.*;
            reading = .{ .pos = copy, .seed = game_seed, .turn = turn, .opts = rs.opts, .win_table = win_table, .ready = true };
            reading.?.result = rs.result;
            reading.?.carried = rs.carried;
            reading.?.carry_power = rs.carry.power;
            rs.result = null;
            rs.carried = null;
            self.dropRead();
        } else if (infer_budget > 0 or timed_read) {
            const copy = try self.gpa.create(Position);
            copy.* = p.*;
            reading = .{ .pos = copy, .seed = game_seed, .turn = turn, .opts = read_opts, .win_table = win_table };
            reading.?.opts.budget = if (timed_read) 0 else infer_budget;
            if (timed_read) reading.?.opts.time_ms = infer_ms;
            reading.?.opts.threads = threads;
            // A two-turn read: the earlier position read too (a read given
            // a time shares it with it, but for one held over).
            const earlier: ?*const Position = if (self.earlier) |*e| e else null;
            if (carry.applies(earlier, p)) {
                const ep = try self.gpa.create(Position);
                ep.* = earlier.?.*;
                reading.?.earlier = ep;
                reading.?.carry_power = carry.power;
                if (timed_read and !CarryOptions.holds(p)) reading.?.opts.time_ms = @max(infer_ms / 2, 1);
            }
        }
        errdefer if (reading) |*r| {
            self.gpa.destroy(r.pos);
            if (r.earlier) |ep| self.gpa.destroy(ep);
            if (r.result) |*res| res.deinit(self.gpa);
            if (r.carried) |*c| c.deinit(self.gpa);
        };
        const snaps = try self.gpa.alloc(sim_mod.Sim.Snapshot, moves.len);
        errdefer self.gpa.free(snaps);
        // The moves given with `also`, reported whether or not in the top.
        const also_moves = try self.gpa.alloc(Move, also.items.len);
        errdefer self.gpa.free(also_moves);
        for (also.items, also_moves) |text, *m| m.* = findMove(p, ranked, text).?;
        const search = try self.gpa.create(Search);
        search.* = .{
            .engine = self,
            .dist = p.dist,
            .board = p.board,
            .rack = p.racks[0],
            .top = top,
            .snaps = snaps,
            .also = also_moves,
            .game = g,
            .moves = moves,
            .sim = sim,
            .bai = if (stop) |c| .{ .delta = sim_mod.stopDelta(c).?, .cap_per_play = cap, .best_play_cap = best_cap, .bag_cycle = cycle } else null,
            .iterations = iterations,
            .time_ms = time_ms,
            .started = std.Io.Clock.Timestamp.now(self.io, .awake),
            .playing = g.playing,
            .reading = reading,
            .infer_ms = infer_ms,
            .log = log,
        };
        self.startSearch(&search.bg, Search.runBg);
    }

    fn ensureZobrist(self: *Engine, dim: usize) Allocator.Error!void {
        if (self.zobrist != null and self.zobrist.?.dim == dim) return;
        if (self.zobrist) |*z| z.deinit(self.gpa);
        self.zobrist = null;
        self.zobrist = try .init(self.gpa, dim, @splat(0x5a));
    }

    /// `go endgame [depth <n>] [movetime <ms>] [firstwin] [...]`:
    /// solves the endgame (the bag empty: the opponent holds whatever is
    /// unseen) on the `Threads` option's threads, in the background,
    /// deepening to `depth` plies (default: until the value is exact) or
    /// until `stop` or `movetime`. After each depth, `info endgame depth
    /// <d> move <m> spread <v> exact <0|1> nodes <n> time <ms> line ...`
    /// (v: the change in the spread of the player on turn; exact: the value
    /// is proven), then `bestmove`. The engine's own flags (see SIU.md)
    /// turn its search's refinements off.
    fn goEndgame(self: *Engine, p: *const Position, params: *Params, out: *Writer) Error!void {
        var plies: u32 = endgame.max_variant;
        var time_ms: u64 = 0;
        var top: usize = 1;
        var stable: u32 = 0;
        var only: std.ArrayList([]const u8) = .empty;
        defer only.deinit(self.gpa);
        var also: std.ArrayList([]const u8) = .empty;
        defer also.deinit(self.gpa);
        var opts: endgame.Options = .{ .tt_bytes = @as(u64, self.options.hash_mb) << 20, .threads = self.options.threads };
        while (params.it.next()) |key| {
            if (std.mem.eql(u8, key, "depth")) {
                plies = try params.int(u32, 1, endgame.max_variant) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "top")) {
                top = try params.int(usize, 1, 1000) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "only")) {
                try params.moves(self.gpa, &only);
            } else if (std.mem.eql(u8, key, "also")) {
                try params.moves(self.gpa, &also);
            } else if (std.mem.eql(u8, key, "movetime")) {
                time_ms = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "threads")) {
                opts.threads = try params.int(u32, 1, threads_max) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "firstwin")) {
                opts.first_win = true;
            } else if (std.mem.eql(u8, key, "winout")) {
                opts.win_out = true;
            } else if (std.mem.eql(u8, key, "stable")) {
                stable = try params.int(u32, 2, endgame.max_variant) orelse return fail(out, "bad-go", key);
            } else if (endgameFlag(key, &opts)) {
                // An engine flag.
            } else if (!try params.ignore(key, out)) return fail(out, "bad-go", key);
        }
        const unseen = p.unseenBy(0);
        if (unseen > movegen.rack_tile_limit) return fail(out, "bad-go", "bag-not-empty");
        // Not yet in WordSmog (nor is Go's).
        if (p.lexicon.kwg.alpha) return fail(out, "unsupported-variant", "wordsmog");
        // The moves given, read on the board.
        const given = try self.gpa.alloc(Move, only.items.len + also.items.len);
        var given_owned = true;
        defer if (given_owned) self.gpa.free(given);
        // A tile play is taken if the player can place it (placedPlay), a
        // phony that stood included.
        for (given, 0..) |*m, i| {
            const text = if (i < only.items.len) only.items[i] else also.items[i - only.items.len];
            m.* = moveOn(&p.board, p.dist, text) orelse return fail(out, "bad-move", text);
            if (m.kind == .play) m.* = placedPlay(p, m.*) orelse return fail(out, "bad-move", text);
        }
        try self.ensureZobrist(p.board.dim);
        if (self.endgame_workspace == null) self.endgame_workspace = .init(self.gpa);
        // The solver keeps a pointer to its position: the search owns it.
        const search = try self.gpa.create(EndgameSearch);
        errdefer self.gpa.destroy(search);
        search.* = .{
            .engine = self,
            .dist = p.dist,
            .pos = p.*,
            .solver = undefined,
            .plies = plies,
            .time_ms = time_ms,
            .started = undefined,
            .top = top,
            .given = given,
            .num_only = only.items.len,
            .stable = stable,
        };
        given_owned = false;
        // With the bag empty the opponent holds what the player can't see.
        if (search.pos.racks[1].num_tiles != unseen) search.pos.racks[1] = search.pos.unseenRack(0);
        search.solver = endgame.Solver.initIn(self.gpa, &search.pos, &self.zobrist.?, &self.tt, opts, &self.endgame_workspace.?, 0) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => |e| {
                try out.writeAll("info string error bad-go ");
                try writeKebab(out, @errorName(e));
                return out.writeAll("\n");
            },
        };
        search.solver.io = self.io;
        search.solver.stop = &search.bg.stop;
        try self.provenance(p, out);
        search.started = std.Io.Clock.Timestamp.now(self.io, .awake);
        self.startSearch(&search.bg, EndgameSearch.runBg);
    }

    /// `go peg`: every play of the player on turn valued by the endgames
    /// it leads to for each ordering of the unseen tiles (see
    /// preendgame/peg.zig and SIU.md), in the background. The opponent's
    /// tiles in the CGP are known to be on their rack.
    fn goPeg(self: *Engine, p: *const Position, params: *Params, out: *Writer) Error!void {
        const gpa = self.gpa;
        var opts: peg.Options = .{ .threads = self.options.threads };
        var only: std.ArrayList([]const u8) = .empty;
        defer only.deinit(gpa);
        var also: std.ArrayList([]const u8) = .empty;
        defer also.deinit(gpa);
        var outcomes = false;
        var max_plays: usize = std.math.maxInt(usize);
        var time_ms: u64 = 0;
        while (params.it.next()) |key| {
            if (std.mem.eql(u8, key, "noid")) {
                opts.iterative_deepening = false;
            } else if (std.mem.eql(u8, key, "notiebreak")) {
                opts.tiebreak = false;
            } else if (std.mem.eql(u8, key, "cutoff")) {
                opts.early_cutoff = true;
            } else if (std.mem.eql(u8, key, "skiploss")) {
                opts.skip_loss = true;
            } else if (std.mem.eql(u8, key, "outcomes")) {
                outcomes = true;
            } else if (std.mem.eql(u8, key, "depth")) {
                opts.plies = try params.int(u32, 1, endgame.max_variant) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "maxtilesleft")) {
                opts.max_tiles_left = try params.int(i32, -1, 100) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "nested")) {
                opts.nested_depth_limit = try params.int(i32, -1, 100) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "top")) {
                max_plays = try params.int(usize, 1, std.math.maxInt(usize)) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "movetime")) {
                time_ms = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "threads")) {
                opts.threads = try params.int(u32, 1, threads_max) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "only")) {
                try params.moves(gpa, &only);
            } else if (std.mem.eql(u8, key, "also")) {
                // Solved whatever they leave, never cut, always reported.
                try params.moves(gpa, &also);
            } else if (std.mem.eql(u8, key, "eventuality")) {
                const v = params.it.next() orelse return fail(out, "bad-go", key);
                var ev: peg.Draw = .{};
                ev.len = @intCast(p.dist.toMachineLetters(v, &ev.tiles) catch return fail(out, "bad-go", key));
                opts.eventuality = ev;
            } else if (!try params.ignore(key, out)) return fail(out, "bad-go", key);
        }
        if (p.racks[1].num_tiles > movegen.rack_tile_limit) return fail(out, "bad-position", "opponent-rack");
        if (p.lexicon.kwg.alpha) return fail(out, "unsupported-variant", "wordsmog");
        const only_moves = peg.findMoves(gpa, p, only.items) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return fail(out, "bad-move", "only"),
        };
        // The search owns these once it starts.
        var started = false;
        defer if (!started) gpa.free(only_moves);
        const also_moves = try gpa.alloc(Move, also.items.len);
        defer if (!started) gpa.free(also_moves);
        for (also.items, also_moves) |text, *m| m.* = try givenPegMove(gpa, p, text) orelse return fail(out, "bad-move", text);

        try self.ensureZobrist(p.board.dim);
        try self.tt.reset(gpa, @as(u64, self.options.hash_mb) << 20);
        const search = try gpa.create(PegSearch);
        defer if (!started) gpa.destroy(search);
        search.* = .{
            .engine = self,
            .dist = p.dist,
            .board = p.board,
            .solver = undefined,
            .only = only_moves,
            .also = also_moves,
            .known = undefined,
            .outcomes = outcomes,
            .max_plays = max_plays,
            .time_ms = time_ms,
            .started = undefined,
        };
        const num_known = p.racks[1].tiles(&search.known);
        opts.only = search.only;
        opts.also = search.also;
        opts.known_opp = search.known[0..num_known];
        opts.progress = .{ .ctx = search, .report = PegSearch.report };
        search.solver = peg.Solver.init(gpa, p, &self.zobrist.?, &self.tt, opts) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => |e| {
                try out.writeAll("info string error bad-go ");
                try writeKebab(out, @errorName(e));
                return out.writeAll("\n");
            },
        };
        try self.provenance(p, out);
        search.started = std.Io.Clock.Timestamp.now(self.io, .awake);
        started = true;
        self.startSearch(&search.bg, PegSearch.runBg);
    }

    /// The `info peg eventuality` lines of an explanation, each move
    /// written on the board it is made on.
    fn writeExplanation(e: *const peg.Explanation, root: *const board_mod.Board, ld: *const tiles.LetterDistribution, out: *Writer) Writer.Error!void {
        var line: Line = .{ .board = root.*, .ld = ld };
        try out.writeAll("info peg-eventuality step play move ");
        try line.write(&e.play, out);
        try out.print(" outcome {s} rack ", .{e.outcome.name()});
        try writeRack(e.rack_before, ld, out);
        try out.writeAll(" opprack ");
        try writeRack(e.opp_rack, ld, out);
        try out.writeAll(" bag ");
        try writeDraw(e.bag_before, ld, out);
        try out.writeAll("\ninfo peg-eventuality step drawn rack ");
        try writeRack(e.rack_after, ld, out);
        try out.writeAll(" bag ");
        try writeDraw(e.bag_after, ld, out);
        try out.writeAll("\n");
        if (e.replies == 0) return;
        try out.writeAll("info peg-eventuality step reply move ");
        if (e.decisive) |*d| try line.write(d, out) else try out.writeAll("none");
        try out.print(" tried {d}", .{e.replies});
        if (e.decisive != null) {
            try out.writeAll(" opprack ");
            try writeRack(e.opp_rack_after, ld, out);
            try out.writeAll(" bag ");
            try writeDraw(e.bag_after_reply, ld, out);
        }
        try out.writeAll("\n");
        for (e.levels) |*l| {
            try out.print("info peg-eventuality step nested depth {d} rack ", .{l.depth});
            try writeRack(l.our_rack, ld, out);
            try out.writeAll(" opprack ");
            try writeRack(l.opp_rack, ld, out);
            try out.writeAll(" bag ");
            try writeDraw(l.bag, ld, out);
            try out.writeAll(" unseen ");
            try writeRack(.{ .counts = l.unseen }, ld, out);
            try out.writeAll(" best ");
            try line.write(&l.best, out);
            try out.print(" verdict {s}\n", .{l.verdict.name()});
            for (l.subs) |sv| {
                try out.print("info peg-eventuality step nested depth {d} bag ", .{l.depth});
                try writeDraw(sv.draw, ld, out);
                try out.print(" count {d} outcome {s}{s}\n", .{ sv.count, sv.outcome.name(), if (sv.actual) " actual 1" else "" });
            }
            if (l.reply) |*r| {
                try out.print("info peg-eventuality step nested depth {d} reply ", .{l.depth});
                try line.write(r, out);
                try out.writeAll("\n");
            }
        }
    }

    /// `go infer`: what the opponent kept after the position's last move
    /// (CGP lm, or the last of `position ... moves`), as a probability
    /// over every leave they could have kept, then `bestmove none`.
    fn goInfer(self: *Engine, p: *const Position, params: *Params, out: *Writer) Error!void {
        var opts: infer_mod.Options = .{ .threads = self.options.threads };
        var seed: u64 = 1;
        var trace = false;
        var keep = false;
        var top: usize = default_infer_leaves;
        var time_ms: u64 = 0;
        var budget_given = false;
        var carry: CarryOptions = .{};
        while (params.it.next()) |key| {
            if (std.mem.eql(u8, key, "tau") or std.mem.eql(u8, key, "taucap")) {
                const v = params.it.next() orelse return fail(out, "bad-go", key);
                const x = std.fmt.parseFloat(f64, v) catch return fail(out, "bad-go", key);
                if (!(x >= 0)) return fail(out, "bad-go", key);
                if (key.len == 3) opts.tau = x else opts.tau_cap = x;
            } else if (std.mem.eql(u8, key, "budget")) {
                opts.budget = try params.int(u32, 1, 1_000_000) orelse return fail(out, "bad-go", key);
                budget_given = true;
            } else if (std.mem.eql(u8, key, "seed")) {
                seed = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "iterations")) {
                opts.sim_iters = try params.int(u64, 1, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "plays")) {
                opts.mini_plays = try params.int(u32, 1, classic.max_plays - 1) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "plies")) {
                opts.mini_plies = try params.int(u32, 1, sim_mod.max_plies) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "rounds")) {
                opts.max_rounds = try params.int(u32, 0, 100) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "trace")) {
                trace = (try params.int(u32, 0, 1) orelse return fail(out, "bad-go", key)) == 1;
            } else if (std.mem.eql(u8, key, "keep")) {
                keep = (try params.int(u32, 0, 1) orelse return fail(out, "bad-go", key)) == 1;
            } else if (std.mem.eql(u8, key, "top")) {
                top = try params.int(usize, 1, std.math.maxInt(usize)) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "movetime")) {
                time_ms = try params.int(u64, 0, std.math.maxInt(u64)) orelse return fail(out, "bad-go", key);
            } else if (std.mem.eql(u8, key, "threads")) {
                opts.threads = try params.int(usize, 1, threads_max) orelse return fail(out, "bad-go", key);
            } else if (carry.parse(key, params)) |ok| {
                if (!ok) {
                    if (!try params.ignore(key, out)) return fail(out, "bad-go", key);
                }
            } else return fail(out, "bad-go", key);
        }
        // A time and no budget: as many mini-sims as fit in the time.
        if (!budget_given and time_ms > 0) {
            opts.budget = 0;
            opts.time_ms = time_ms;
        }
        const win_table = self.store.winTable(self.options.data_path) catch |err| return self.dataError(err, out);
        // Nothing to read: refused, before the search starts; but after a
        // pass or a phony taken back, a two-turn read holds the earlier
        // read over.
        const earlier: ?*const Position = if (self.earlier) |*e| e else null;
        infer_mod.check(p) catch |err| if (!(err == error.MoveNotSupported and carry.applies(earlier, p) and CarryOptions.holds(p))) {
            try out.writeAll("info string error cannot-infer ");
            try writeKebab(out, @errorName(err));
            return out.writeAll("\n");
        };
        try self.provenance(p, out);
        const search = try self.gpa.create(InferSearch);
        search.* = .{
            .engine = self,
            .dist = p.dist,
            .pos = p.*,
            .seed = game_mod.deriveSeed(seed, 0),
            .turn = positionTurn(p),
            .win_table = win_table,
            .opts = opts,
            .trace = trace,
            .top = top,
            .time_ms = time_ms,
            .started = std.Io.Clock.Timestamp.now(self.io, .awake),
            .earlier = if (carry.applies(earlier, p)) earlier.?.* else null,
            .carry = carry,
            .key = self.position_key,
            .keep = keep,
        };
        search.opts.stop = &search.bg.stop;
        self.startSearch(&search.bg, InferSearch.runBg);
    }

    fn writeInferSummary(res: *const infer_mod.Result, out: *Writer) Writer.Error!void {
        return writeInferSummaryAs("", res, out);
    }

    /// `info infer [read <which>] leaves ...`: a read's summary (`read
    /// earlier` for a two-turn read's earlier read).
    fn writeInferSummaryAs(which: []const u8, res: *const infer_mod.Result, out: *Writer) Writer.Error!void {
        try out.writeAll("info infer ");
        if (which.len > 0) try out.print("read {s} ", .{which});
        try out.print("leaves {d} kept {d} tau {d} sims {d} measured {d} enumerated {d} known {d}", .{ res.leaves.len, res.rack_length, res.tau, res.sims, res.measured, @intFromBool(res.enumerated), res.known });
        if (res.bits) |b| try out.print(" bits {d}", .{b});
        try out.writeAll("\n");
    }

    /// Debug: the inference's mini-sim on the position: the top plays by
    /// static equity, simmed on one thread under the classic Stop99 rule
    /// (checked every 64 iterations), reported as `go sim` reports.
    fn miniSim(self: *Engine, args: []const u8, out: *Writer) Error!void {
        const p = &(self.position orelse return fail(out, "no-position", ""));
        var plies: u32 = 2;
        var iterations: u64 = 200;
        var num_plays: usize = 10;
        var seed: u64 = 1;
        var tokens = std.mem.tokenizeAny(u8, args, " \t\r");
        while (tokens.next()) |key| {
            const v = tokens.next() orelse return fail(out, "bad-minisim", key);
            const n = std.fmt.parseInt(u64, v, 10) catch return fail(out, "bad-minisim", key);
            if (std.mem.eql(u8, key, "plies") and n >= 1 and n <= sim_mod.max_plies) {
                plies = @intCast(n);
            } else if (std.mem.eql(u8, key, "iterations")) {
                iterations = n;
            } else if (std.mem.eql(u8, key, "plays") and n >= 1 and n <= classic.max_plays) {
                num_plays = @intCast(n);
            } else if (std.mem.eql(u8, key, "seed")) {
                seed = n;
            } else return fail(out, "bad-minisim", key);
        }
        if (p.racks[0].num_tiles > movegen.rack_tile_limit) return fail(out, "rack-too-big", "");
        const win_table = self.store.winTable(self.options.data_path) catch |err| return self.dataError(err, out);
        const ranked = try rankedMoves(self.gpa, p, num_plays);
        defer self.gpa.free(ranked);
        const moves = try self.gpa.alloc(Move, @min(num_plays, ranked.len));
        defer self.gpa.free(moves);
        for (moves, ranked[0..moves.len]) |*m, r| m.* = r.m;
        const game_seed = game_mod.deriveSeed(seed, 0);
        var g = game_mod.Game.fromPosition(p, game_seed) catch return fail(out, "bad-position", "");
        const sim = try sim_mod.Sim.create(self.gpa, &g, game_seed, 0, moves, plies, win_table, 1);
        defer sim.destroy();
        if (g.playing) try classic.run(sim, iterations, .{});
        const order = try self.gpa.alloc(*const sim_mod.Play, sim.plays.len);
        defer self.gpa.free(order);
        sim.ranked(order);
        for (order) |play| try writeSimLine(&.of(play), &p.racks[0], &p.board, p.dist, out);
        try out.writeAll("bestmove ");
        if (order.len > 0) try order[0].move.formatOn(&p.board, p.dist, out) else try out.writeAll("pass");
        try out.writeAll("\n");
    }

    /// `result <kind> [<argument> ...]`: what the last search kept (SIU
    /// section 8), then `resultok`.
    fn result(self: *Engine, args: []const u8, out: *Writer) Error!void {
        defer out.writeAll("resultok\n") catch {};
        var it = std.mem.tokenizeAny(u8, args, " \t\r");
        const kind = it.next() orelse return fail(out, "bad-result", "");
        const Kind = enum { heatmap, followups, lanes, scores, tiles, outcomes, pegtiles, leave, leaves, leavetiles };
        const k = std.meta.stringToEnum(Kind, kind) orelse return fail(out, "unsupported-result", kind);
        const fin = self.finished orelse return fail(out, "no-result", "");
        switch (k) {
            .leave, .leaves, .leavetiles => return self.inferQuery(fin, k == .leave, k == .leavetiles, &it, out),
            .outcomes, .pegtiles => {
                if (fin.kind != .peg) return fail(out, "no-result", "");
                const ps: *PegSearch = @alignCast(@fieldParentPtr("bg", fin));
                const text = it.next() orelse return fail(out, "bad-result", "move");
                return ps.query(k == .pegtiles, text, out);
            },
            else => {},
        }
        if (fin.kind != .sim) return fail(out, "no-result", "");
        const s: *Search = @alignCast(@fieldParentPtr("bg", fin));
        if (s.summary == null) {
            if (s.sim.summary_failed) return fail(out, "no-result", "out-of-memory");
            s.summary = try s.sim.summaryOf(self.gpa) orelse return fail(out, "no-result", "no-summaries");
        }
        const sm = &s.summary.?;
        if (k == .tiles) {
            for (sm.tile_present, sm.tile_count, 0..) |n, c, ml| {
                if (n == 0) continue;
                try out.print("info tiles tile {s} present {d} count {d}\n", .{ s.dist.letter(@intCast(ml), false), n, c });
            }
            return out.print("info tiles racks {d}\n", .{sm.racks});
        }
        const given = it.next() orelse return fail(out, "bad-result", "move");
        const play = s.findPlay(given) orelse return fail(out, "bad-move", given);
        // The candidate as the engine writes it.
        var move_buf: [64]u8 = undefined;
        var mw: Writer = .fixed(&move_buf);
        try s.moves[play].formatOn(&s.board, s.dist, &mw);
        const text = mw.buffered();
        const ply_text = it.next() orelse return fail(out, "bad-result", "ply");
        const ply = std.fmt.parseInt(usize, ply_text, 10) catch return fail(out, "bad-result", ply_text);
        if (ply == 0 or ply > sm.plies) return fail(out, "bad-result", ply_text);
        const totals = sm.plyTotals(play, ply - 1);
        switch (k) {
            .heatmap => {
                try out.print("info heatmap move {s} ply {d} total {d} counts", .{ text, ply, totals.total });
                for (sm.heatMap(play, ply - 1)) |c| try out.print(" {d}", .{c});
                try out.writeAll("\n");
            },
            .scores => {
                try out.print("info scores move {s} ply {d} total {d} counts", .{ text, ply, totals.total });
                for (sm.scoreHistogram(play, ply - 1), 0..) |c, score| {
                    if (c > 0) try out.print(" {d}:{d}", .{ score, c });
                }
                try out.writeAll("\n");
            },
            .lanes => {
                for (sm.laneStats(play, ply - 1), 0..) |*l, i| {
                    if (l.count == 0) continue;
                    try out.print("info lane move {s} ply {d} lane ", .{ text, ply });
                    if (i < sm.dim) try out.print("{d}", .{i + 1}) else try out.print("{c}", .{@as(u8, @intCast('A' + i - sm.dim))});
                    try out.print(" count {d} meanscore {d} maxscore {d} bingos {d} best ", .{ l.count, @as(f64, @floatFromInt(l.total_score)) / @as(f64, @floatFromInt(l.count)), l.max_score, l.bingos });
                    try writePlayed(&l.best.?, s.dist, out);
                    try out.writeAll("\n");
                }
                try out.print("info lanes move {s} ply {d} total {d} placements {d} single {d} scoreless {d}\n", .{ text, ply, totals.total, totals.placements, totals.single_tile, totals.scoreless });
            },
            .followups => {
                const fu = sm.followups(play, ply - 1) orelse return fail(out, "no-result", "ply");
                const sorted = try fu.sorted(self.gpa);
                defer self.gpa.free(sorted);
                for (sorted) |*f| {
                    try out.print("info followup move {s} ply {d} reply ", .{ text, ply });
                    try writePlayed(&f.shown, s.dist, out);
                    try out.print(" count {d} score {d} bingo {d}\n", .{ f.count, f.score, @intFromBool(f.bingo) });
                }
                try out.print("info followups move {s} ply {d} total {d} other {d}\n", .{ text, ply, fu.total, fu.other });
            },
            else => unreachable,
        }
    }

    /// `result leave <tiles> ...`, `result leaves [contains <tiles>] [top
    /// <n>]` and `result leavetiles`, after `go infer` or a sim's read.
    fn inferQuery(self: *Engine, fin: *Background, by_name: bool, by_tile: bool, it: *std.mem.TokenIterator(u8, .any), out: *Writer) Error!void {
        var dist: *const tiles.LetterDistribution = undefined;
        // The read, and its two-turn posterior when it carried.
        var res: ?*const infer_mod.Result = null;
        var carried: ?*const Carried = null;
        switch (fin.kind) {
            .infer => {
                const s: *InferSearch = @alignCast(@fieldParentPtr("bg", fin));
                dist = s.dist;
                if (s.result) |*r| res = r;
                if (s.carried) |*c| carried = c;
            },
            .sim => {
                const s: *Search = @alignCast(@fieldParentPtr("bg", fin));
                dist = s.dist;
                const r = if (s.reading) |*r| r else return fail(out, "no-result", "");
                if (r.result) |*x| res = x;
                if (r.carried) |*c| carried = c;
            },
            else => return fail(out, "no-result", ""),
        }
        if (res == null and carried == null) return fail(out, "no-result", "");
        const alpha = (res orelse &carried.?.earlier).alpha;
        var ranked = try InferRanking.of(self.gpa, res, carried);
        defer ranked.deinit(self.gpa);
        if (by_tile) {
            // Each tile's chance of being kept, and how many are expected.
            var present: [tiles.max_alphabet_size]f64 = @splat(0);
            var expected: [tiles.max_alphabet_size]f64 = @splat(0);
            for (ranked.leaves, 0..) |*l, i| {
                const p = ranked.prob(i);
                var last: ?tiles.MachineLetter = null;
                for (l.slice()) |t| {
                    expected[t] += p;
                    if (last != t) present[t] += p;
                    last = t;
                }
            }
            for (present[0..alpha], expected[0..alpha], 0..) |p, e, t| {
                if (p <= 0) continue;
                try out.print("info infer leavetile {s} prob {d} expected {d}\n", .{ dist.letter(@intCast(t), false), p, e });
            }
            return;
        }
        if (by_name) {
            var any = false;
            while (it.next()) |text| {
                const leave = parseLeave(dist, text) orelse return fail(out, "bad-tiles", text);
                try ranked.writeLookup(leave.slice(), dist, out);
                any = true;
            }
            if (!any) return fail(out, "bad-result", "tiles");
            return;
        }
        var want: ?infer_mod.Leave = null;
        var top: usize = default_infer_leaves;
        while (it.next()) |key| {
            if (std.mem.eql(u8, key, "contains")) {
                const text = it.next() orelse return fail(out, "bad-result", key);
                want = parseLeave(dist, text) orelse return fail(out, "bad-tiles", text);
            } else if (std.mem.eql(u8, key, "top")) {
                const text = it.next() orelse return fail(out, "bad-result", key);
                top = std.fmt.parseInt(usize, text, 10) catch return fail(out, "bad-result", text);
            } else return fail(out, "bad-result", key);
        }
        var matched: usize = 0;
        var mass: f64 = 0;
        for (ranked.order) |i| {
            const l = &ranked.leaves[i];
            if (want) |w| if (!containsTiles(l.slice(), w.slice())) continue;
            if (matched < top) try ranked.writeLeave(i, dist, out);
            matched += 1;
            mass += ranked.prob(i);
        }
        try out.print("info infer matched {d} prob {d}\n", .{ matched, mass });
    }

    /// Debug: `play <move> [rack <tiles>]` plays a tile play for the player
    /// on turn the way games and sims do, the cross-sets brought up to
    /// date incrementally rather than worked out again; with `rack`, the
    /// mover's rack afterwards (what they drew). Writes `playok score <s>`.
    fn playMove(self: *Engine, args: []const u8, out: *Writer) Error!void {
        const p = &(self.position orelse return fail(out, "no-position", ""));
        var tokens = std.mem.tokenizeAny(u8, args, " \t\r");
        const text = tokens.next() orelse return fail(out, "bad-play", "");
        var parsed = move_mod.parse(text, p.dist, p.board.dim) catch return fail(out, "bad-play", text);
        parsed.resolveOn(&p.board) catch return fail(out, "bad-play", text);
        var rack: ?tiles.Rack = null;
        if (tokens.next()) |key| {
            if (!std.mem.eql(u8, key, "rack")) return fail(out, "bad-play", key);
            rack = parseRack(p.dist, tokens.next() orelse "") orelse return fail(out, "bad-play", "rack");
        }
        if (tokens.next() != null) return fail(out, "bad-play", "");
        if (self.cross_cache == null) self.cross_cache = try .init(self.gpa, cross_set.Cache.default_index_bits);
        var next = p.*;
        const score = next.playMove(&parsed, &self.cross_cache.?) orelse return fail(out, "bad-play", text);
        if (rack) |r| next.racks[1] = r;
        p.* = next;
        try out.print("playok score {d}\n", .{score});
    }

    /// Debug: `takeback [rack <tiles>]` takes the last move back (from the
    /// CGP's lm or the last `play`), as inference does; with `rack`, the
    /// rack of the player then on turn, which is otherwise unknown. Writes
    /// `takebackok`.
    fn takeBack(self: *Engine, args: []const u8, out: *Writer) Writer.Error!void {
        const p = &(self.position orelse return fail(out, "no-position", ""));
        var tokens = std.mem.tokenizeAny(u8, args, " \t\r");
        var rack: ?tiles.Rack = null;
        if (tokens.next()) |key| {
            if (!std.mem.eql(u8, key, "rack")) return fail(out, "bad-takeback", key);
            rack = parseRack(p.dist, tokens.next() orelse "") orelse return fail(out, "bad-takeback", "rack");
        }
        if (tokens.next() != null) return fail(out, "bad-takeback", "");
        var before = p.beforeLastMove() orelse return fail(out, "no-last-move", "");
        if (rack) |r| before.racks[0] = r;
        p.* = before;
        try out.writeAll("takebackok\n");
    }

    /// Debug: `cgp` writes the position's first four CGP fields (board,
    /// racks, scores, turns without a score) as `cgp <fields>`.
    fn printCgp(self: *Engine, out: *Writer) Writer.Error!void {
        const p = &(self.position orelse return fail(out, "no-position", ""));
        try out.writeAll("cgp ");
        try @import("board/cgp.zig").writeFields(&p.board, p.dist, p.racks, p.scores, p.scoreless_turns, out);
        try out.writeAll("\n");
    }

    /// Debug: every square's cross-set, cross-score, anchor and extension
    /// sets, in both directions, then `crosssetsok`.
    fn printCrossSets(self: *Engine, out: *Writer) Writer.Error!void {
        const p = &(self.position orelse return fail(out, "no-position", ""));
        const b = &p.board;
        for (0..b.dim) |r| {
            for (0..b.dim) |c| {
                for ([_]board_mod.Direction{ .horizontal, .vertical }) |d| {
                    try out.print("cs {d} {d} {c} set {x} score {d} anchor {d} lext {x} rext {x}\n", .{
                        r,                     c,                      @as(u8, if (d == .horizontal) 'h' else 'v'),
                        b.crossSet(r, c, d),   b.crossScore(r, c, d),  @intFromBool(b.isAnchor(r, c, d)),
                        b.leftExtSet(r, c, d), b.rightExtSet(r, c, d),
                    });
                }
            }
        }
        try out.writeAll("crosssetsok\n");
    }

    /// Debug: `leave <tiles>` prints the value of keeping the tiles, from
    /// the leave values the position's lexicon is played with (0 if none).
    fn printWinPct(self: *Engine, args: []const u8, out: *Writer) Error!void {
        const table = self.store.winTable(self.options.data_path) catch |err| return self.dataError(err, out);
        return printWinPctFor(table, args, out);
    }

    /// Debug: `mlvec [oppbingo <n>] <move>`, the value net's features of
    /// a move in the position (the opponent's turns since their last
    /// bingo given, 0 if not): `mlvec planes` and the indexes of the board
    /// planes' ones, `mlvec scalars` and the scalars' bits (hex f32s),
    /// then `mlvecok`.
    fn printMlVector(self: *Engine, args: []const u8, out: *Writer) Error!void {
        const p = &(self.position orelse return fail(out, "no-position", ""));
        var tokens = std.mem.tokenizeAny(u8, args, " \t\r");
        var hist: ml_features.History = .{};
        var text = tokens.next() orelse return fail(out, "bad-mlvec", "");
        if (std.mem.eql(u8, text, "oppbingo")) {
            const n = tokens.next() orelse return fail(out, "bad-mlvec", text);
            hist.opp_turns_since_bingo = std.fmt.parseInt(u32, n, 10) catch return fail(out, "bad-mlvec", n);
            text = tokens.next() orelse return fail(out, "bad-mlvec", "");
        }
        if (tokens.next() != null) return fail(out, "bad-mlvec", "");
        var parsed = move_mod.parse(text, p.dist, p.board.dim) catch return fail(out, "bad-mlvec", text);
        parsed.resolveOn(&p.board) catch return fail(out, "bad-mlvec", text);
        var m = parsed.move;
        if (m.kind == .play) m.score = m.scoreOn(&p.board, p.dist);
        const leave = m.leave(&p.racks[0]);
        var mls: [tiles.max_alphabet_size]tiles.MachineLetter = undefined;
        const n = leave.tiles(&mls);
        const leave_value: f64 = if (p.leaves) |klv| klv.leaveValue(mls[0..n]) else 0;
        const lay = ml_features.Layout.init(p.dist) catch return fail(out, "bad-mlvec", "distribution");
        const planes = try self.gpa.alloc(u8, lay.plane_len);
        defer self.gpa.free(planes);
        const fplanes = try self.gpa.alloc(f32, lay.plane_len);
        defer self.gpa.free(fplanes);
        const scalars = try self.gpa.alloc(f32, lay.num_scalars);
        defer self.gpa.free(scalars);
        const fscalars = try self.gpa.alloc(f32, lay.num_scalars);
        defer self.gpa.free(fscalars);
        const scratch = try self.gpa.create(board_mod.Board);
        defer self.gpa.destroy(scratch);
        ml_features.build(u8, &lay, p, &m, leave_value, hist, scratch, planes, scalars) catch return fail(out, "bad-mlvec", "board");
        ml_features.build(f32, &lay, p, &m, leave_value, hist, scratch, fplanes, fscalars) catch return fail(out, "bad-mlvec", "board");
        // The byte planes and the float planes are the same features.
        for (planes, fplanes) |b, f| std.debug.assert(@as(f32, @floatFromInt(b)) == f);
        std.debug.assert(std.mem.eql(f32, scalars, fscalars));
        try out.writeAll("mlvec planes");
        for (planes, 0..) |b, i| if (b != 0) try out.print(" {d}", .{i});
        try out.writeAll("\nmlvec scalars");
        for (scalars) |v| try out.print(" {x:0>8}", .{@as(u32, @bitCast(v))});
        try out.writeAll("\nmlvecok\n");
    }

    /// The value net of the option Model, for the position's lexicon;
    /// null (and an error written) if there is none.
    fn valueNet(self: *Engine, p: *const Position, model_in: []const u8, out: *Writer) Error!?*const ml_evaluator.Evaluator {
        const model = if (model_in.len > 0) model_in else self.options.model;
        if (model.len == 0) {
            try fail(out, "no-model", "");
            return null;
        }
        const on_triton = self.options.triton_url.len > 0;
        const backend = (if (on_triton) self.triton_backend else self.ml_backend) orelse {
            try fail(out, "no-model-backend", "");
            return null;
        };
        const ev = backend.open(.{
            .data_path = self.options.data_path,
            .lexicon = p.lexiconName(),
            .name = model,
            .version = if (self.options.model_version.len > 0 or on_triton) self.options.model_version else "1",
            .ort_library = self.options.onnx_library,
            .ort_threads = self.options.onnx_threads,
            .triton_url = self.options.triton_url,
            .triton_gzip = self.options.triton_gzip,
        }) catch |err| {
            try out.print("info string error model-failed {s} {t}: {s}\n", .{ model, err, backend.lastError() });
            return null;
        };
        const lay = ml_features.Layout.init(p.dist) catch {
            try out.print("info string error model-failed {s} distribution\n", .{model});
            return null;
        };
        if (!ev.fits(&lay)) {
            try out.print("info string error model-failed {s} BadModel: it takes {d} planes and {d} scalars; {s} positions have {d} and {d}\n", .{ model, ev.planes, ev.scalars, p.dist.name, lay.num_planes, lay.num_scalars });
            return null;
        }
        return ev;
    }

    /// `mleval [oppbingo <n>] <move> ...`, the value net's answers for
    /// moves in the position, evaluated as one batch: `mleval <move> value
    /// <v> spread <s> [oppbingoprob <b>] [oppscore <o>]` (the outputs' f32
    /// bits in hex; spread 0 if the model has none, the others where it
    /// has them) for each, then `mlevalok`.
    fn printMlEval(self: *Engine, args: []const u8, out: *Writer) Error!void {
        const p = &(self.position orelse return fail(out, "no-position", ""));
        var tokens = std.mem.tokenizeAny(u8, args, " \t\r");
        var hist: ml_features.History = .{};
        var moves: std.ArrayList(move_mod.Move) = .empty;
        defer moves.deinit(self.gpa);
        var texts: std.ArrayList([]const u8) = .empty;
        defer texts.deinit(self.gpa);
        while (tokens.next()) |t| {
            if (std.mem.eql(u8, t, "oppbingo")) {
                const n = tokens.next() orelse return fail(out, "bad-mleval", t);
                hist.opp_turns_since_bingo = std.fmt.parseInt(u32, n, 10) catch return fail(out, "bad-mleval", n);
                continue;
            }
            var parsed = move_mod.parse(t, p.dist, p.board.dim) catch return fail(out, "bad-mleval", t);
            parsed.resolveOn(&p.board) catch return fail(out, "bad-mleval", t);
            var m = parsed.move;
            if (m.kind == .play) m.score = m.scoreOn(&p.board, p.dist);
            try moves.append(self.gpa, m);
            try texts.append(self.gpa, t);
        }
        if (moves.items.len == 0) return fail(out, "bad-mleval", "");
        const lay = ml_features.Layout.init(p.dist) catch return fail(out, "bad-mleval", "distribution");
        const ev = try self.valueNet(p, "", out) orelse return;
        const n = moves.items.len;
        const values = try self.gpa.alloc(f32, 4 * n);
        defer self.gpa.free(values);
        @memset(values, 0);
        const outs: ml_evaluator.Outputs = .{
            .value = values[0..n],
            .spread = values[n .. 2 * n],
            .opp_bingo_prob = values[2 * n .. 3 * n],
            .opp_score = values[3 * n ..],
        };
        var batch = ml_features.Batch.init(self.gpa, &lay, ev.board_bytes, n) catch return error.OutOfMemory;
        defer batch.deinit(self.gpa);
        for (moves.items, 0..) |*m, i| {
            const leave = m.leave(&p.racks[0]);
            var mls: [tiles.max_alphabet_size]tiles.MachineLetter = undefined;
            const k = leave.tiles(&mls);
            const leave_value: f64 = if (p.leaves) |klv| klv.leaveValue(mls[0..k]) else 0;
            batch.set(&lay, p, m, leave_value, hist, i) catch return fail(out, "bad-mleval", "board");
        }
        ev.eval(&batch.view(&lay, n), outs) catch |err| {
            try out.print("info string error model-failed {s} {t}\n", .{ self.options.model, err });
            return;
        };
        for (texts.items, 0..) |t, i| {
            try out.print("mleval {s} value {x:0>8} spread {x:0>8}", .{ t, @as(u32, @bitCast(outs.value[i])), @as(u32, @bitCast(outs.spread[i])) });
            if (ev.has(.opp_bingo_prob)) try out.print(" oppbingoprob {x:0>8}", .{@as(u32, @bitCast(outs.opp_bingo_prob[i]))});
            if (ev.has(.opp_score)) try out.print(" oppscore {x:0>8}", .{@as(u32, @bitCast(outs.opp_score[i]))});
            try out.writeByte('\n');
        }
        try out.writeAll("mlevalok\n");
    }

    fn printLeave(self: *Engine, args: []const u8, out: *Writer) Error!void {
        const p = &(self.position orelse return fail(out, "no-position", ""));
        const text = std.mem.trim(u8, args, " \t\r");
        var mls: [32]tiles.MachineLetter = undefined;
        const n = p.dist.toMachineLetters(text, &mls) catch return fail(out, "bad-tiles", text);
        for (mls[0..n]) |ml| if (tiles.isBlanked(ml)) return fail(out, "bad-tiles", text);
        std.mem.sort(tiles.MachineLetter, mls[0..n], {}, std.sort.asc(tiles.MachineLetter));
        const klv = p.leaves orelse return out.writeAll("leave 0\n");
        // The leave file holds f32s; print the f32 exactly.
        const v: f32 = @floatCast(klv.leaveValue(mls[0..n]));
        try out.print("leave {d}\n", .{v});
    }
};

/// `winpct <spread> <unseen>`: the win table's chance of winning
/// `spread` ahead with `unseen` tiles unseen (the bag and the opponent's
/// rack), the spread clamped to the table's, as `winpct <p>`.
fn printWinPctFor(table: *const sim_mod.WinTable, args: []const u8, out: *Writer) Writer.Error!void {
    var it = std.mem.tokenizeAny(u8, args, " \t\r");
    const spread_text = it.next() orelse return fail(out, "bad-winpct", "");
    const unseen_text = it.next() orelse return fail(out, "bad-winpct", "");
    const spread = std.fmt.parseInt(i32, spread_text, 10) catch return fail(out, "bad-winpct", spread_text);
    const unseen = std.fmt.parseInt(i32, unseen_text, 10) catch return fail(out, "bad-winpct", unseen_text);
    if (unseen < 0 or unseen > sim_mod.max_win_unseen) return fail(out, "bad-winpct", unseen_text);
    const s = std.math.clamp(spread, -sim_mod.max_win_spread, sim_mod.max_win_spread);
    try out.print("winpct {d}\n", .{table.rows[@intCast(sim_mod.max_win_spread - s)][@intCast(unseen)]});
}

/// Writes `info string error <code>[ <detail>]`.
fn fail(out: *Writer, code: []const u8, detail: []const u8) Writer.Error!void {
    try out.print("info string error {s}", .{code});
    if (detail.len > 0) try out.print(" {s}", .{detail});
    try out.writeAll("\n");
}

/// fail, for a parser that returns null once it has written the error.
fn failNull(comptime T: type, out: *Writer, code: []const u8, detail: []const u8) Writer.Error!?T {
    try fail(out, code, detail);
    return null;
}

/// The parameters of spec section 6, by what follows them.
const Arity = enum { value, flag, moves };

fn specParam(key: []const u8) ?Arity {
    const valued = [_][]const u8{ "depth", "iterations", "candidates", "top", "movetime", "stopcondition", "seed", "threads" };
    const flags = [_][]const u8{ "firstwin", "useinference" };
    for (valued) |v| if (std.mem.eql(u8, key, v)) return .value;
    for (flags) |f| if (std.mem.eql(u8, key, f)) return .flag;
    if (std.mem.eql(u8, key, "only") or std.mem.eql(u8, key, "also")) return .moves;
    return null;
}

/// A token that reads as a move: moves have a `.`, or are `pass`.
fn isMoveToken(t: []const u8) bool {
    return std.mem.eql(u8, t, "pass") or std.mem.indexOfScalar(u8, t, '.') != null;
}

/// A go's parameters.
const Params = struct {
    it: std.mem.TokenIterator(u8, .any),

    fn init(args: []const u8) Params {
        return .{ .it = std.mem.tokenizeAny(u8, args, " \t\r") };
    }

    /// The next token as an integer in [min, max], or null.
    fn int(self: *Params, comptime T: type, min: T, max: T) Writer.Error!?T {
        const v = self.it.next() orelse return null;
        const n = std.fmt.parseInt(T, v, 10) catch return null;
        if (n < min or n > max) return null;
        return n;
    }

    /// The next token as a number in [min, max], or null.
    fn float(self: *Params, min: f64, max: f64) ?f64 {
        const v = self.it.next() orelse return null;
        const x = std.fmt.parseFloat(f64, v) catch return null;
        if (!(x >= min and x <= max)) return null;
        return x;
    }

    /// The moves that follow a move-list parameter.
    fn moves(self: *Params, gpa: Allocator, list: *std.ArrayList([]const u8)) Allocator.Error!void {
        while (self.it.peek()) |t| {
            if (!isMoveToken(t)) break;
            try list.append(gpa, self.it.next().?);
        }
    }

    /// A parameter of the spec the mode doesn't use: says so and skips its
    /// value. False for a parameter the engine doesn't know.
    fn ignore(self: *Params, key: []const u8, out: *Writer) Writer.Error!bool {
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
fn stopCondition(v: []const u8) ?u32 {
    if (std.mem.eql(u8, v, "99.9")) return 999;
    const n = std.fmt.parseInt(u32, v, 10) catch return null;
    if (n > 1000 or sim_mod.stopDelta(n) == null) return null;
    return n;
}

/// The endgame's own flags (SIU.md), set on `opts`; false for another word.
fn endgameFlag(key: []const u8, opts: *endgame.Options) bool {
    const Flag = enum { noforcedpass, noprecisepure, nosureout, alldepths, noid, noheur, nolists, magpieorder, goorder, nofirstreply, nosibling, nolazyorder, nocap, abdada, pvsplit, gooutreply, nopruned, noaspiration, nooutreply, nokeepone, noshortcuts, checklists };
    const f = std.meta.stringToEnum(Flag, key) orelse return false;
    switch (f) {
        .noforcedpass => opts.forced_pass = false,
        .noprecisepure => opts.precise_pure = false,
        .nosureout => opts.sure_out = false,
        .alldepths => opts.every_depth = true,
        .noid => opts.iterative_deepening = false,
        .noheur => opts.heuristics = false,
        .nolists => opts.lists = false,
        .magpieorder => opts.magpie_ordering = true,
        .goorder => opts.magpie_ordering = false,
        .nofirstreply => opts.first_reply = false,
        .nosibling => opts.sibling = false,
        .nolazyorder => opts.lazy_order = false,
        .nocap => opts.capped_first_depth = false,
        .abdada => opts.parallel = .abdada,
        .pvsplit => opts.parallel = .pv_split,
        .gooutreply => opts.go_out_reply = true,
        .nopruned => opts.pruned_kwg = false,
        .noaspiration => opts.aspiration = false,
        .nooutreply => opts.out_reply = false,
        .nokeepone => opts.keep_one = false,
        .noshortcuts => opts.child_shortcuts = false,
        .checklists => opts.check_lists = true,
    }
    return true;
}

/// Moves written one after another along a line of play, each on the
/// board the moves before it made.
const Line = struct {
    board: board_mod.Board,
    ld: *const tiles.LetterDistribution,

    fn write(self: *Line, m: *const Move, out: *Writer) Writer.Error!void {
        try m.formatOn(&self.board, self.ld, out);
        m.placeOn(&self.board);
    }
};

/// The move `text` (SIU notation, through tiles marked or not) read on
/// `b`, exchange tiles in order; null if it doesn't read.
fn moveOn(b: *const board_mod.Board, ld: *const tiles.LetterDistribution, text: []const u8) ?Move {
    var parsed = move_mod.parse(text, ld, b.dim) catch return null;
    parsed.resolveOn(b) catch return null;
    if (parsed.phony or parsed.tiles_unknown) return null;
    var m = parsed.move;
    if (m.kind == .exchange) std.mem.sort(tiles.MachineLetter, m.tiles[0..m.len], {}, std.sort.asc(tiles.MachineLetter));
    return m;
}

/// A move a rollout made, in SIU notation, with the letters it played
/// through in parentheses.
fn writePlayed(p: *const summary_mod.Played, ld: *const tiles.LetterDistribution, out: *Writer) Writer.Error!void {
    switch (p.kind) {
        .pass => return out.writeAll("pass"),
        .exchange => {
            try out.writeAll("ex.");
            for (p.tiles[0..p.len]) |ml| try out.writeAll(ld.letter(ml, false));
        },
        .play => {
            const col: u8 = 'A' + p.col;
            if (p.vertical) try out.print("{c}{d}.", .{ col, @as(u32, p.row) + 1 }) else try out.print("{d}{c}.", .{ @as(u32, p.row) + 1, col });
            var open = false;
            for (p.tiles[0..p.len], 0..) |ml, i| {
                const through = p.through >> @intCast(i) & 1 == 1;
                if (through != open) try out.writeByte(if (through) '(' else ')');
                open = through;
                try out.writeAll(ld.letter(ml, true));
            }
            if (open) try out.writeByte(')');
        },
    }
}

fn writeLetters(mls: []const tiles.MachineLetter, ld: *const tiles.LetterDistribution, out: *Writer) Writer.Error!void {
    if (mls.len == 0) return out.writeAll("-");
    for (mls) |ml| try out.writeAll(ld.letter(ml, false));
}

/// A rack's tiles, `-` for none.
fn writeRack(r: tiles.Rack, ld: *const tiles.LetterDistribution, out: *Writer) Writer.Error!void {
    var buf: [tiles.max_alphabet_size * 8]tiles.MachineLetter = undefined;
    const n = r.tiles(&buf);
    return writeLetters(buf[0..n], ld, out);
}

fn writeDraw(d: peg.Draw, ld: *const tiles.LetterDistribution, out: *Writer) Writer.Error!void {
    return writeLetters(d.slice(), ld, out);
}

/// `info sim move <m> score <n> leave <tiles> wp <x> wpse <x> eq <x> eqse
/// <x> iters <n> [endgames <n> endgamewp <pct>] [rollouttime <ms>] [pruned
/// 1] ply<k>score <x> ply<k>sd <x> ply<k>bingo <pct> ply<k>iters <n>
/// [ply<k>searched <n>] ...`,
/// `rack` the rack the move is made from: `endgames` the rollouts an
/// endgame search scored and their win %, `rollouttime` the time its
/// rollouts took (on any thread), `ply<k>iters` the rollouts that reached
/// ply k, `ply<k>searched` those of them that reached it along an endgame
/// search's line.
fn writeSimLine(sn: *const sim_mod.Sim.Snapshot, rack: *const tiles.Rack, b: *const board_mod.Board, ld: *const tiles.LetterDistribution, out: *Writer) Writer.Error!void {
    try out.writeAll("info sim move ");
    try sn.move.formatOn(b, ld, out);
    try out.print(" score {d} leave ", .{sn.move.score});
    try writeRack(sn.move.leave(rack), ld, out);
    try out.print(" wp {d} wpse {d} eq {d} eqse {d} iters {d}", .{ sn.win.mean() * 100, stdErr(&sn.win) * 100, sn.equity.mean(), stdErr(&sn.equity), sn.win.n });
    if (sn.endgame.n > 0) try out.print(" endgames {d} endgamewp {d}", .{ sn.endgame.n, sn.endgame.mean() * 100 });
    if (sn.ns > 0) try out.print(" rollouttime {d}", .{@as(f64, @floatFromInt(sn.ns)) / 1e6});
    if (sn.ignored) try out.writeAll(" pruned 1");
    for (sn.scores[0..sn.plies], sn.bingos[0..sn.plies], sn.searched[0..sn.plies], 1..) |*sc, *bi, *se, k| {
        if (sc.n == 0) break;
        try out.print(" ply{d}score {d} ply{d}sd {d} ply{d}bingo {d} ply{d}iters {d}", .{ k, sc.mean(), k, @sqrt(sc.variance()), k, bi.mean() * 100, k, sc.n });
        if (se.n > 0) try out.print(" ply{d}searched {d}", .{ k, se.n });
    }
    try out.writeAll("\n");
}

fn stdErr(s: *const sim_mod.Stat) f64 {
    return if (s.n == 0) 0 else s.stdErr();
}

/// What the engine knows of the search running in the background: it
/// stops it, waits for it and frees it through this.
const Background = struct {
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

/// A bot for `autoplay ... log`.
const AutoPlayer = struct {
    name_buf: [max_name]u8 = undefined,
    name_len: usize = 0,
    player: autoplay_mod.Player = .static,
    quick: ?elite.QuickEndgame = null,
    values: ValueFiles = .{},
    /// The ML bot's net, if not the option Model.
    model_buf: [max_name]u8 = undefined,
    model_len: usize = 0,

    const max_name = 64;

    fn model(self: *const AutoPlayer) []const u8 {
        return self.model_buf[0..self.model_len];
    }

    /// Its name, or p1/p2 when none was given.
    fn name(self: *const AutoPlayer, i: u1) []const u8 {
        if (self.name_len > 0) return self.name_buf[0..self.name_len];
        return if (i == 0) "p1" else "p2";
    }
};

/// What either kind of autoplayer takes. Quick endgames
/// (elite.QuickEndgame): `quick <plies>` searches close endgames that
/// deep, `quickmargin <points>` those whose spread is at most that either
/// way (default 0, every one). Its own equity values (autoplay.Values): `leavefile <file>` and
/// `pegfile <file>` from the lexicon's strategy folders (Macondo's
/// leaveFile and pegFile), or `noleave`, no leave values or pre-endgame
/// table (Macondo's NO_LEAVE_BOT).
const PlayerOptions = struct {
    plies: u32 = 0,
    margin: u32 = 0,
    values: ValueFiles = .{},

    /// Whether `key` (its value next in `params`) is one of these: null if
    /// not, false if its value is bad.
    fn parse(q: *PlayerOptions, params: *Params, key: []const u8) Error!?bool {
        if (std.mem.eql(u8, key, "leavefile") or std.mem.eql(u8, key, "pegfile")) {
            const file = params.it.next() orelse return false;
            if (file.len > ValueFiles.max_name) return false;
            const f = if (key[0] == 'l') &q.values.leaves else &q.values.peg;
            @memcpy(f.buf[0..file.len], file);
            f.len = file.len;
        } else if (std.mem.eql(u8, key, "noleave")) {
            q.values.none = true;
        } else if (std.mem.eql(u8, key, "quick")) {
            q.plies = try params.int(u32, 1, endgame.max_variant) orelse return false;
        } else if (std.mem.eql(u8, key, "quickmargin")) {
            q.margin = try params.int(u32, 0, 100_000) orelse return false;
        } else return null;
        return true;
    }

    fn get(q: PlayerOptions) ?elite.QuickEndgame {
        if (q.plies == 0) return null;
        return .{ .plies = q.plies, .margin = q.margin };
    }
};

/// A read's settings past its budget (infer.Options), for the searches
/// that read first: `infertau <x>` pins its temperature (0, the default,
/// by the tiles in the bag), `infertaucap <x>` caps it (0 for no cap;
/// 0.1 by default), `inferiterations <n>` a mini-sim's iterations (200).
/// Null if `key` is none of these, false if its value is bad.
fn readOption(params: *Params, key: []const u8, o: *infer_mod.Options) Error!?bool {
    if (std.mem.eql(u8, key, "infertau") or std.mem.eql(u8, key, "infertaucap")) {
        const v = params.it.next() orelse return false;
        const x = std.fmt.parseFloat(f64, v) catch return false;
        if (!(x >= 0) or std.math.isInf(x)) return false;
        if (key.len == "infertau".len) o.tau = x else o.tau_cap = x;
    } else if (std.mem.eql(u8, key, "inferiterations")) {
        o.sim_iters = try params.int(u64, 1, std.math.maxInt(u64)) orelse return false;
    } else return null;
    return true;
}

/// The files an autoplayer's equity values come from (PlayerOptions),
/// read when a run starts, against its position's lexicon.
const ValueFiles = struct {
    leaves: Name = .{},
    peg: Name = .{},
    /// No leave values or pre-endgame table.
    none: bool = false,

    const max_name = 64;
    const Name = struct {
        buf: [max_name]u8 = undefined,
        len: usize = 0,

        fn get(n: *const Name) ?[]const u8 {
            return if (n.len > 0) n.buf[0..n.len] else null;
        }
    };

    fn any(v: *const ValueFiles) bool {
        return v.none or v.leaves.len > 0 or v.peg.len > 0;
    }
};

/// `autoplay ... log` running in the background: workers take the next
/// game (or pair) until all are played or it is stopped, and write each
/// game's log lines at once.
const AutoplayRun = struct {
    bg: Background = .{ .destroy = destroyBg, .kind = .autoplay },
    engine: *Engine,
    base: Position,
    names: [2][]const u8,
    players: [2]autoplay_mod.Player,
    games: u64,
    master: u64,
    pairs: bool,
    threads: u32,
    /// For searching bots: what their searches read, and each game's
    /// endgame table size.
    search: ?elite.Shared = null,
    tt_bytes: u64 = 0,
    quick: [2]?elite.QuickEndgame = .{ null, null },
    values: [2]?autoplay_mod.Values = .{ null, null },
    openings: ?autoplay_mod.Openings = null,
    /// Fits a pre-endgame table (game/pegfit.zig): each game's positions'
    /// `pegfit` lines in place of its turns' rows.
    pegfit: ?pegfit_mod.Settings = null,
    /// A bot reads: each row has Macondo's read columns.
    log_reads: bool = false,
    /// A bot carries its reads: each row also has `carryBits`.
    log_carry: bool = false,
    /// The next game, or pair, to play.
    next: std.atomic.Value(u64) = .init(0),
    played: std.atomic.Value(u64) = .init(0),
    err: ?anyerror = null,
    err_mutex: std.Io.Mutex = .init,

    fn destroyBg(bg: *Background) void {
        const r: *AutoplayRun = @alignCast(@fieldParentPtr("bg", bg));
        r.engine.gpa.destroy(r);
    }

    fn runBg(bg: *Background) void {
        const r: *AutoplayRun = @alignCast(@fieldParentPtr("bg", bg));
        const io = r.engine.io;
        var group: std.Io.Group = .init;
        for (1..r.threads) |_| group.concurrent(io, worker, .{r}) catch break;
        worker(r);
        group.await(io) catch {};
        const e = r.engine;
        e.out_mutex.lockUncancelable(io);
        defer e.out_mutex.unlock(io);
        defer r.bg.done.store(true, .release);
        const out = e.out;
        defer out.flush() catch {};
        if (r.err) |err| out.print("info string error autoplay-failed {t}\n", .{err}) catch {};
        out.print("autoplayok games {d}\n", .{r.played.load(.monotonic)}) catch {};
    }

    fn fail(r: *AutoplayRun, err: anyerror) void {
        const io = r.engine.io;
        r.err_mutex.lockUncancelable(io);
        defer r.err_mutex.unlock(io);
        if (r.err == null) r.err = err;
        r.bg.stop.store(true, .monotonic);
    }

    fn worker(r: *AutoplayRun) void {
        r.work() catch |err| r.fail(err);
    }

    fn work(r: *AutoplayRun) !void {
        const gpa = r.engine.gpa;
        var runner: autoplay_mod.Runner = try .init(gpa, &r.base, r.players);
        defer runner.deinit();
        if (r.search) |sh| runner.setSearch(sh, r.tt_bytes);
        runner.quick = r.quick;
        runner.values = r.values;
        runner.openings = r.openings;
        // A fit's rollouts: bots of their own, set up as the games' are.
        var fit_runner: ?autoplay_mod.Runner = null;
        defer if (fit_runner) |*fr| fr.deinit();
        var fitter: ?pegfit_mod.Fitter = null;
        if (r.pegfit) |settings| {
            fit_runner = try .init(gpa, &r.base, r.players);
            if (r.search) |sh| fit_runner.?.setSearch(sh, r.tt_bytes);
            fit_runner.?.quick = r.quick;
            fit_runner.?.values = r.values;
            fitter = .init(gpa, &fit_runner.?, settings, r.master);
        }
        var buf: std.Io.Writer.Allocating = .init(gpa);
        defer buf.deinit();
        var moves: [2]std.ArrayList(Move) = .{ .empty, .empty };
        defer for (&moves) |*m| m.deinit(gpa);
        const units = if (r.pairs) r.games / 2 else r.games;
        while (!r.bg.stop.load(.monotonic)) {
            const u = r.next.fetchAdd(1, .monotonic);
            if (u >= units) break;
            const seed = game_mod.deriveSeed(r.master, u);
            buf.clearRetainingCapacity();
            var log: TurnLog = .{ .run = r, .seed = &seed, .out = &buf.writer };
            if (r.pairs) {
                var ends: [2]autoplay_mod.End = undefined;
                for (0..2) |half| {
                    moves[half].clearRetainingCapacity();
                    ends[half] = try runner.play(2 * u + half, seed, true, &log, &moves[half]);
                    if (log.err) |err| return err;
                }
                const divergent = autoplay_mod.diverge(moves[0].items, moves[1].items);
                for (ends) |end| {
                    try r.writeGame(&buf.writer, &seed, end);
                    try buf.writer.print(",{d},{}\n", .{ u, divergent });
                }
            } else if (fitter) |*f| {
                var fit_log: FitLog = .{ .fitter = f, .out = &buf.writer };
                const end = try runner.play(u, seed, false, &fit_log, null);
                try r.writeGame(&buf.writer, &seed, end);
                try buf.writer.writeAll("\n");
            } else {
                const end = try runner.play(u, seed, false, &log, null);
                if (log.err) |err| return err;
                try r.writeGame(&buf.writer, &seed, end);
                try buf.writer.writeAll("\n");
            }
            const e = r.engine;
            e.out_mutex.lockUncancelable(e.io);
            defer e.out_mutex.unlock(e.io);
            try e.out.writeAll(buf.written());
            try e.out.flush();
            _ = r.played.fetchAdd(if (r.pairs) 2 else 1, .monotonic);
        }
    }

    /// `loggame <id>,<score>,<score>,<bingos>,<bingos>,<turns>,<turns>,<first>`,
    /// by bot (Macondo's gameSummary), without the line's end.
    fn writeGame(r: *const AutoplayRun, w: *Writer, seed: *const [32]u8, end: autoplay_mod.End) Writer.Error!void {
        try w.writeAll("loggame ");
        try writeGameId(w, seed);
        try w.print(",{d},{d},{d},{d},{d},{d},{s}", .{
            end.scores[0], end.scores[1], end.bingos[0], end.bingos[1], end.turns[0], end.turns[1], r.names[end.first],
        });
    }

    /// A fit's game: each position's `pegfit` line (Fitter.position), no
    /// turn rows.
    const FitLog = struct {
        fitter: *pegfit_mod.Fitter,
        out: *Writer,

        pub fn before(self: *FitLog, g: *const game_mod.Game, gidx: u64) !void {
            try self.fitter.position(g, gidx, self.out);
        }

        pub fn turn(_: *FitLog, _: autoplay_mod.Turn) void {}
    };

    /// Writes each turn's `logturn` row: Macondo's
    /// `playerID,gameID,turn,rack,play,score,totalscore,tilesplayed,leave,equity,tilesremaining,oppscore`.
    const TurnLog = struct {
        run: *const AutoplayRun,
        seed: *const [32]u8,
        out: *Writer,
        err: ?Writer.Error = null,

        pub fn turn(self: *TurnLog, t: autoplay_mod.Turn) void {
            self.write(t) catch |err| {
                self.err = err;
            };
        }

        fn write(self: *TurnLog, t: autoplay_mod.Turn) Writer.Error!void {
            const ld = self.run.base.dist;
            const w = self.out;
            try w.print("logturn p{d},", .{@as(u32, t.bot) + 1});
            try writeGameId(w, self.seed);
            try w.print(",{d},", .{t.turn});
            try writeRackLetters(t.rack, ld, w);
            try w.writeByte(',');
            try writeShortMove(&t.move, ld, w);
            const tiles_played: u32 = switch (t.move.kind) {
                .play => t.move.tiles_played,
                .exchange => t.move.len,
                .pass => 0,
            };
            try w.print(",{d},{d},{d},", .{ t.move.score, t.score, tiles_played });
            try writeRackLetters(t.move.leave(&t.rack), ld, w);
            try w.print(",{d:.3},{d},{d}", .{ t.equity, t.bag, t.opp_score });
            if (self.run.log_reads) try writeReadColumns(t, ld, w);
            if (self.run.log_carry) {
                try w.writeByte(',');
                if (t.read) |r| if (r.carry_bits) |b| try w.print("{d:.4}", .{b});
            }
            if (t.opening_plies) |k| try w.print(",{d}", .{k});
            try w.writeByte('\n');
        }
    };
};

/// Macondo's read columns (automatic.InferenceLogColumns): `inferCount,
/// trueLeave,truePost,truePrior,liftBits,trueRank,inferLeaves,trueMeasured`,
/// the read's leaves and its grade on the leave the opponent kept; empty
/// for a turn without a read, all but the count for one without a grade.
fn writeReadColumns(t: autoplay_mod.Turn, ld: *const tiles.LetterDistribution, w: *Writer) Writer.Error!void {
    const r = t.read orelse return w.writeAll(",,,,,,,,");
    try w.print(",{d}", .{r.leaves});
    const g = r.grade orelse return w.writeAll(",,,,,,,");
    try w.writeByte(',');
    for (r.truthSlice()) |ml| try w.writeAll(ld.letter(ml, false));
    try w.print(",{d},{d},", .{ g.posterior, g.prior });
    if (std.math.isNan(g.lift_bits)) try w.writeAll("NaN") else try w.print("{d:.4}", .{g.lift_bits});
    try w.print(",{d},{d},{s}", .{ g.rank, r.leaves, if (g.measured) "true" else "false" });
}

/// A seeded game's ID, as Macondo's SetUidFromSeed: `seed:` and the seed
/// in unpadded URL-safe base64.
fn writeGameId(w: *Writer, seed: *const [32]u8) Writer.Error!void {
    var b64: [std.base64.url_safe_no_pad.Encoder.calcSize(32)]u8 = undefined;
    try w.writeAll("seed:");
    try w.writeAll(std.base64.url_safe_no_pad.Encoder.encode(&b64, seed));
}

/// A rack's letters, blanks first, nothing for none (word-golib's Rack
/// String).
fn writeRackLetters(r: tiles.Rack, ld: *const tiles.LetterDistribution, w: *Writer) Writer.Error!void {
    var buf: [tiles.max_alphabet_size * 8]tiles.MachineLetter = undefined;
    const n = r.tiles(&buf);
    for (buf[0..n]) |ml| try w.writeAll(ld.letter(ml, false));
}

/// Macondo's Move.ShortDescription: ` 8D FARLE` (the coordinates padded
/// to three), `(exch ABC)`, `(Pass)`.
fn writeShortMove(m: *const Move, ld: *const tiles.LetterDistribution, w: *Writer) Writer.Error!void {
    switch (m.kind) {
        .pass => try w.writeAll("(Pass)"),
        .exchange => {
            try w.writeAll("(exch ");
            for (m.tileSlice()) |ml| try w.writeAll(ld.letter(ml, false));
            try w.writeByte(')');
        },
        .play => {
            var cb: [8]u8 = undefined;
            const col_letter: u8 = 'A' + m.col;
            const coords = if (m.vertical)
                std.fmt.bufPrint(&cb, "{c}{d}", .{ col_letter, @as(u32, m.row) + 1 }) catch unreachable
            else
                std.fmt.bufPrint(&cb, "{d}{c}", .{ @as(u32, m.row) + 1, col_letter }) catch unreachable;
            for (coords.len..3) |_| try w.writeByte(' ');
            try w.writeAll(coords);
            try w.writeByte(' ');
            for (m.tileSlice()) |ml| try w.writeAll(ld.letter(ml, true));
        },
    }
}

/// A sim running in the background: it owns its game, moves and sim.
/// A sim's rollout log (`go sim ... log <path>`): the file, and what the
/// sim writes to it.
const RolloutLog = struct {
    stream: data.Stream,
    path: [256]u8,
    path_len: usize,
    log: rollout_log.Log,
    closed: bool = false,

    fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void {
        const self: *RolloutLog = @ptrCast(@alignCast(ctx));
        return self.stream.write(bytes);
    }

    fn close(self: *RolloutLog) void {
        if (self.closed) return;
        self.stream.close();
        self.closed = true;
    }

    fn destroy(self: *RolloutLog, gpa: Allocator) void {
        self.close();
        gpa.destroy(self);
    }
};

const Search = struct {
    bg: Background = .{ .destroy = destroyBg, .kind = .sim },
    engine: *Engine,
    dist: *const tiles.LetterDistribution,
    /// The position's board, which the moves are written on, and the rack
    /// they are made from.
    board: board_mod.Board,
    rack: tiles.Rack,
    game: *game_mod.Game,
    /// How many candidates the lines report, best first, and where a
    /// progress report copies them.
    top: usize,
    snaps: []sim_mod.Sim.Snapshot,
    /// The moves `also` gave: reported even outside the top.
    also: []Move,
    moves: []Move,
    sim: *sim_mod.Sim,
    bai: ?sim_mod.BaiOptions,
    iterations: u64,
    time_ms: u64,
    started: std.Io.Clock.Timestamp,
    /// False if the game is already over: nothing to sim.
    playing: bool,
    /// The time limit, not `stop`, stopped it.
    timed_out: bool = false,
    /// The sim is done.
    computed: std.Io.Event = .unset,
    bai_result: ?bai_mod.Result = null,
    err: ?anyerror = null,
    /// Inference first, the sim dealing the opponent's racks from what it
    /// reads.
    reading: ?Reading = null,
    /// The read's own time limit, in ms from the start (0: none), the flag
    /// that ends it (on `stop` too), and whether it is under way.
    infer_ms: u64 = 0,
    infer_stop: std.atomic.Value(bool) = .init(false),
    inferring: std.atomic.Value(bool) = .init(false),
    infer_timed_out: bool = false,
    /// The rollouts' summary, merged from the workers' when first asked
    /// for.
    summary: ?summary_mod.Summary = null,
    /// `log <path>`: the rollout log.
    log: ?*RolloutLog = null,

    const Reading = struct {
        pos: *Position,
        seed: [32]u8,
        turn: u64,
        opts: infer_mod.Options,
        win_table: *const sim_mod.WinTable,
        result: ?infer_mod.Result = null,
        /// A two-turn read (`carry`): the earlier position, its power, and
        /// what it carried.
        earlier: ?*Position = null,
        carry_power: f64 = 0,
        carried: ?Carried = null,
        /// The read made already (`lastread`): written and dealt from.
        ready: bool = false,
    };

    /// How often progress lines are written.
    const progress_ms = 1000;

    fn destroyBg(bg: *Background) void {
        destroy(@alignCast(@fieldParentPtr("bg", bg)));
    }

    fn runBg(bg: *Background) void {
        run(@alignCast(@fieldParentPtr("bg", bg)));
    }

    fn destroy(s: *Search) void {
        const gpa = s.engine.gpa;
        gpa.free(s.snaps);
        gpa.free(s.also);
        if (s.summary) |*sm| sm.deinit();
        s.sim.destroy();
        if (s.log) |l| l.destroy(gpa);
        if (s.reading) |*r| {
            if (r.result) |*res| res.deinit(gpa);
            if (r.carried) |*c| c.deinit(gpa);
            if (r.earlier) |ep| gpa.destroy(ep);
            gpa.destroy(r.pos);
        }
        gpa.destroy(s.game);
        gpa.free(s.moves);
        gpa.destroy(s);
    }

    /// The index of the candidate `text` names, or null.
    fn findPlay(s: *const Search, text: []const u8) ?usize {
        const m = moveOn(&s.board, s.dist, text) orelse return null;
        for (s.moves, 0..) |*c, i| {
            if (peg.sameMove(c, &m)) return i;
        }
        return null;
    }

    fn compute(s: *Search) void {
        const io = s.engine.io;
        defer s.computed.set(io);
        if (!s.playing) return;
        if (s.reading) |*r| s.infer(r);
        if (s.bai) |opts_in| {
            var opts = opts_in;
            opts.stop = &s.bg.stop;
            s.bai_result = s.sim.runBai(io, opts) catch |e| {
                s.err = e;
                return;
            };
        } else {
            s.sim.run(io, .{ .iterations = s.iterations, .stop = &s.bg.stop }) catch |e| {
                s.err = e;
            };
        }
    }

    /// Reads the opponent's leave and has the sim deal from it; a position
    /// with nothing to read (no last move, a pass, a bingo, an empty bag)
    /// is simmed with random racks, as the elite bot does.
    fn infer(s: *Search, r: *Reading) void {
        const e = s.engine;
        defer s.inferring.store(false, .release);
        var line: [256]u8 = undefined;
        var opts = r.opts;
        opts.stop = &s.infer_stop;
        // After a pass or a phony taken back, a two-turn read holds the
        // earlier read over.
        const held = r.earlier != null and CarryOptions.holds(r.pos);
        if (r.ready) {
            // The read made already: its lines, as if read now.
            if (r.result) |*res| {
                var w: Writer = .fixed(&line);
                Engine.writeInferSummary(res, &w) catch return;
                e.writeLine(std.mem.trimEnd(u8, w.buffered(), "\n")) catch {};
            }
            if (r.carried) |*c| {
                var w: Writer = .fixed(&line);
                c.write(r.carry_power, &w) catch return;
                e.writeLine(std.mem.trimEnd(u8, w.buffered(), "\n")) catch {};
            }
        } else if (!held) {
            const res = infer_mod.infer(e.gpa, e.io, r.pos, r.seed, r.turn, r.win_table, opts) catch |err| {
                if (err == error.OutOfMemory) {
                    s.err = err;
                    return;
                }
                const text = std.fmt.bufPrint(&line, "info infer skipped {t}", .{err}) catch return;
                e.writeLine(text) catch {};
                return;
            };
            r.result = res;
            var w: Writer = .fixed(&line);
            if (res.stopped) w.print("info infer status {s}\n", .{if (s.infer_timed_out or s.timed_out) "movetime" else "stopped"}) catch return;
            Engine.writeInferSummary(&res, &w) catch return;
            e.writeLine(std.mem.trimEnd(u8, w.buffered(), "\n")) catch {};
        }
        if (r.earlier != null and !r.ready) {
            const ep = r.earlier.?;
            r.carried = carryRead(e.gpa, e.io, ep, r.pos, if (r.result) |*x| x else null, r.seed, r.win_table, opts, r.carry_power) catch |err| {
                s.err = err;
                return;
            };
            if (r.carried) |*c| {
                var w: Writer = .fixed(&line);
                c.write(r.carry_power, &w) catch return;
                e.writeLine(std.mem.trimEnd(u8, w.buffered(), "\n")) catch {};
            } else if (held) e.writeLine("info infer skipped NothingToCarry") catch {};
        }
        const posterior = if (r.carried) |c| c.leaves else if (r.result) |x| x.leaves else return;
        s.sim.setPosterior(posterior) catch |err| {
            s.err = err;
        };
    }

    fn run(s: *Search) void {
        const io = s.engine.io;
        if (s.reading != null and s.playing) s.inferring.store(true, .release);
        var computing = io.concurrent(compute, .{s}) catch null;
        if (computing == null) compute(s);
        const order = s.engine.gpa.alloc(*const sim_mod.Play, s.moves.len) catch null;
        defer if (order) |o| s.engine.gpa.free(o);
        var next_progress: i64 = progress_ms;
        while (!s.computed.isSet()) {
            const now = s.elapsedMs();
            var wait_ms: i64 = @max(next_progress - now, 1);
            if (s.time_ms > 0) {
                const left = @as(i64, @intCast(s.time_ms)) - now;
                if (left <= 0) {
                    if (!s.bg.stop.load(.monotonic)) s.timed_out = true;
                    s.bg.stop.store(true, .monotonic);
                } else wait_ms = @min(wait_ms, left);
            }
            const inferring = s.inferring.load(.acquire);
            if (inferring) {
                // The read ends on `stop`, at the time limit, or at its own.
                if (s.bg.stop.load(.monotonic)) s.infer_stop.store(true, .monotonic);
                if (s.infer_ms > 0 and !s.infer_stop.load(.monotonic)) {
                    const left = @as(i64, @intCast(s.infer_ms)) - now;
                    if (left <= 0) {
                        s.infer_timed_out = true;
                        s.infer_stop.store(true, .monotonic);
                    } else wait_ms = @min(wait_ms, left);
                }
                // Soon enough for a `stop` to reach the read.
                wait_ms = @min(wait_ms, 50);
            }
            s.computed.waitTimeout(io, .{ .duration = .{ .raw = .fromMilliseconds(wait_ms), .clock = .awake } }) catch {};
            if (s.computed.isSet()) break;
            if (s.elapsedMs() < next_progress) continue;
            next_progress += progress_ms;
            // No sim to report while the read is under way.
            if (!inferring) if (order) |o| s.writeProgress(o);
        }
        if (computing) |*f| f.await(io);
        // The log's last record is in: the file is closed before the
        // result says the sim is done.
        if (s.log) |l| l.close();
        s.writeResult(order);
    }

    fn elapsedMs(s: *const Search) i64 {
        return s.started.durationTo(std.Io.Clock.Timestamp.now(s.engine.io, .awake)).raw.toMilliseconds();
    }

    /// `info time <ms> nodes <n> nps <n> iters <rollouts> wp <x> eq <e>
    /// best <move>`, then the best `top` candidates' `info sim move` lines.
    fn writeProgress(s: *Search, order: []*const sim_mod.Play) void {
        const e = s.engine;
        // The candidates copied out under the sim's lock, written after it.
        const pr = s.sim.progress(e.io, order, s.snaps);
        const ms = @max(s.elapsedMs(), 1);
        const nodes = s.sim.nodes();
        e.out_mutex.lockUncancelable(e.io);
        defer e.out_mutex.unlock(e.io);
        const out = e.out;
        out.print("info progress time {d} nodes {d} nps {d} iters {d}", .{ ms, nodes, @divTrunc(@as(i64, @intCast(nodes)) * 1000, ms), pr.rollouts }) catch return;
        if (pr.best) |m| {
            out.print(" wp {d} eq {d} best ", .{ pr.win * 100, pr.equity }) catch return;
            m.formatOn(&s.board, s.dist, out) catch return;
        }
        out.writeAll("\n") catch return;
        // The best `top` candidates as they stand, and any given with
        // `also` outside them.
        for (s.snaps[0..@min(s.snaps.len, order.len)], 0..) |*sn, i| {
            if (i < s.top or isAlso(s.also, &sn.move)) writeSimLine(sn, &s.rack, &s.board, s.dist, out) catch return;
        }
        out.flush() catch {};
    }

    /// Why the sim stopped.
    fn status(s: *const Search) []const u8 {
        if (!s.playing) return "decided";
        if (s.timed_out) return "movetime";
        if (s.bai_result) |res| return switch (res.status) {
            .timeout => "movetime",
            .canceled => "stop",
            else => res.status.name(),
        };
        if (s.bg.stop.load(.monotonic)) return "stop";
        return "iterations";
    }

    /// The status line, the per-play lines, best first, and bestmove.
    fn writeResult(s: *Search, order_buf: ?[]*const sim_mod.Play) void {
        const e = s.engine;
        e.out_mutex.lockUncancelable(e.io);
        defer e.out_mutex.unlock(e.io);
        // Done once the bestmove is flushed, before the lock is let go.
        defer s.bg.done.store(true, .release);
        const out = e.out;
        defer out.flush() catch {};
        if (s.err) |err| out.print("info string error sim-failed {t}\n", .{err}) catch {};
        if (s.log) |l| if (l.log.failed) out.print("info string error log-failed {s}\n", .{l.path[0..l.path_len]}) catch {};
        const order = order_buf orelse {
            out.writeAll("bestmove pass\n") catch {};
            return;
        };
        s.sim.ranked(order);
        var rollouts: u64 = 0;
        for (order) |play| rollouts += play.stats.win.n;
        const iters = if (s.bai_result) |res| res.samples else rollouts;
        out.print("info sim status {s} iters {d} rollouts {d} time {d} threads {d}\n", .{ s.status(), iters, rollouts, s.elapsedMs(), s.sim.workers.len }) catch return;
        for (order, 0..) |play, i| {
            if (i < s.top or isAlso(s.also, &play.move)) writeSimLine(&.of(play), &s.rack, &s.board, s.dist, out) catch return;
        }
        out.writeAll("bestmove ") catch return;
        if (order.len > 0) order[0].move.formatOn(&s.board, s.dist, out) catch return else out.writeAll("pass") catch return;
        out.writeAll("\n") catch {};
    }
};

/// `go infer` running in the background, stopped by `stop` or after
/// `time_ms` (between batches of mini-sims).
const InferSearch = struct {
    bg: Background = .{ .destroy = destroyBg, .kind = .infer },
    engine: *Engine,
    dist: *const tiles.LetterDistribution,
    /// The position read (the inference reads it as it goes).
    pos: Position,
    seed: [32]u8,
    turn: u64,
    win_table: *const sim_mod.WinTable,
    opts: infer_mod.Options,
    trace: bool,
    top: usize,
    time_ms: u64,
    started: std.Io.Clock.Timestamp,
    timed_out: bool = false,
    computed: std.Io.Event = .unset,
    result: ?infer_mod.Result = null,
    err: ?anyerror = null,
    /// A two-turn read (`carry`): the earlier position, when the read
    /// carries from it, and what it carried.
    earlier: ?Position = null,
    carry: CarryOptions = .{},
    carried: ?Carried = null,
    /// The position read (Engine.position_key), and whether the read is
    /// kept once done (`keep 1`, for `go sim lastread`).
    key: u64 = 0,
    keep: bool = false,

    fn destroyBg(bg: *Background) void {
        const s: *InferSearch = @alignCast(@fieldParentPtr("bg", bg));
        const gpa = s.engine.gpa;
        if (s.result) |*r| r.deinit(gpa);
        if (s.carried) |*c| c.deinit(gpa);
        gpa.destroy(s);
    }

    fn runBg(bg: *Background) void {
        const s: *InferSearch = @alignCast(@fieldParentPtr("bg", bg));
        const io = s.engine.io;
        var computing = io.concurrent(compute, .{s}) catch null;
        if (computing == null) compute(s);
        while (!s.computed.isSet()) {
            var timeout: std.Io.Timeout = .none;
            if (s.time_ms > 0) {
                const left = @as(i64, @intCast(s.time_ms)) - s.started.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.toMilliseconds();
                if (left <= 0) {
                    if (!s.bg.stop.load(.monotonic)) s.timed_out = true;
                    s.bg.stop.store(true, .monotonic);
                } else timeout = .{ .duration = .{ .raw = .fromMilliseconds(left), .clock = .awake } };
            }
            if (s.bg.stop.load(.monotonic)) break;
            s.computed.waitTimeout(io, timeout) catch {};
        }
        if (computing) |*f| f.await(io);
        s.writeResult();
    }

    fn compute(s: *InferSearch) void {
        defer s.computed.set(s.engine.io);
        const gpa = s.engine.gpa;
        // After a pass or a phony taken back, only the earlier read.
        const held = s.earlier != null and CarryOptions.holds(&s.pos);
        var opts = s.opts;
        // A read given a time shares it with the earlier read.
        if (s.earlier != null and !held and opts.budget == 0 and opts.time_ms > 0) opts.time_ms = @max(opts.time_ms / 2, 1);
        if (!held) s.result = infer_mod.infer(gpa, s.engine.io, &s.pos, s.seed, s.turn, s.win_table, opts) catch |err| {
            s.err = err;
            return;
        };
        if (s.earlier) |*e| {
            s.carried = carryRead(gpa, s.engine.io, e, &s.pos, if (s.result) |*r| r else null, s.seed, s.win_table, opts, s.carry.power) catch |err| {
                s.err = err;
                return;
            };
            if (held and s.carried == null) s.err = error.NothingToCarry;
        }
    }

    fn writeResult(s: *InferSearch) void {
        const e = s.engine;
        e.out_mutex.lockUncancelable(e.io);
        defer e.out_mutex.unlock(e.io);
        defer s.bg.done.store(true, .release);
        const out = e.out;
        defer out.flush() catch {};
        s.write(out) catch {};
    }

    fn write(s: *InferSearch, out: *Writer) Writer.Error!void {
        const carried: ?*const Carried = if (s.carried) |*c| c else null;
        const res: ?*const infer_mod.Result = if (s.result) |*r| r else if (carried == null) {
            if (s.err.? == error.Stopped) {
                try out.print("info infer status {s}\n", .{if (s.timed_out) "movetime" else "stopped"});
            } else {
                try out.writeAll("info string error infer-failed ");
                try writeKebab(out, @errorName(s.err.?));
                try out.writeAll("\n");
            }
            return out.writeAll("bestmove none\n");
        } else null;
        if (res) |r| {
            if (s.trace) {
                for (r.draws) |*d| {
                    try out.print("info infer draw round {d} leave ", .{d.round});
                    try writeLetters(d.leave.slice(), s.dist, out);
                    try out.print(" likelihood {d}\n", .{d.likelihood});
                }
            }
            // Stopped short: the read from what was measured.
            if (r.stopped) try out.print("info infer status {s}\n", .{if (s.timed_out) "movetime" else "stopped"});
            try Engine.writeInferSummary(r, out);
        } else if (carried.?.earlier.stopped) try out.print("info infer status {s}\n", .{if (s.timed_out) "movetime" else "stopped"});
        if (carried) |c| try c.write(s.carry.power, out);
        // The most likely first (equal weights in Macondo's order), as many
        // as `top` asks for: the two-turn read's when it carried.
        var ranked = InferRanking.of(s.engine.gpa, res, carried) catch return out.writeAll("info string error out-of-memory\nbestmove none\n");
        defer ranked.deinit(s.engine.gpa);
        for (ranked.order[0..@min(s.top, ranked.order.len)]) |i| try ranked.writeLeave(i, s.dist, out);
        try out.writeAll("bestmove none\n");
    }
};

/// `carry <power>` and `carrybag <n>`: two-turn reads, from the position
/// `position ... earlier` gave (Macondo's MACONDO_CARRY_POWER and
/// MACONDO_CARRY_MINBAG; autoplay's `carry`).
const CarryOptions = struct {
    power: f64 = 0,
    min_bag: i32 = 0,

    /// Reads `carry` or `carrybag`'s value; false for any other key.
    fn parse(co: *CarryOptions, key: []const u8, params: *Params) ?bool {
        if (std.mem.eql(u8, key, "carry")) {
            co.power = params.float(0, 100) orelse return null;
        } else if (std.mem.eql(u8, key, "carrybag")) {
            const v = params.it.next() orelse return null;
            co.min_bag = std.fmt.parseInt(i32, v, 10) catch return null;
        } else return false;
        return true;
    }

    /// Whether a read at `p` carries from `earlier`: a power, an earlier
    /// position, and at least `carrybag` tiles in the bag.
    fn applies(co: CarryOptions, earlier: ?*const Position, p: *const Position) bool {
        return co.power > 0 and earlier != null and p.tilesInBag() >= co.min_bag;
    }

    /// Whether the opponent's last move at `p` left the rack they held
    /// after the earlier play (a pass, or a phony taken back): the earlier
    /// read is held over.
    fn holds(p: *const Position) bool {
        const lm = p.last_move orelse return false;
        return lm.move.kind == .pass or lm.phony;
    }
};

/// A two-turn read: the posterior dealt from and listed, and the earlier
/// read it came from.
const Carried = struct {
    /// This turn's read reweighted by the earlier one (its leaves, in its
    /// order), or with `held` the earlier read held over (its leaves, with
    /// the tiles known since).
    leaves: []infer_mod.Leave,
    held: bool,
    earlier: infer_mod.Result,

    fn deinit(c: *Carried, gpa: Allocator) void {
        gpa.free(c.leaves);
        c.earlier.deinit(gpa);
    }

    /// `info infer earlier ...` (the earlier read's summary) and `info
    /// infer carry power <p> held <0|1> leaves <n>`.
    fn write(c: *const Carried, power: f64, out: *Writer) Writer.Error!void {
        try Engine.writeInferSummaryAs("earlier", &c.earlier, out);
        try out.print("info infer-carry power {d} held {d} leaves {d}\n", .{ power, @intFromBool(c.held), c.leaves.len });
    }
};

/// Reads `earlier` (the opponent's play before their last) with `opts`,
/// and reweights `cur`, this turn's read, by it (rangefinder/carry.zig);
/// with no read this turn because the opponent passed or a phony of
/// theirs was taken back, holds the earlier read over to the rack they
/// hold now. Null when there is nothing to carry: the earlier read or
/// this turn's failed, or no leave of the earlier read fits.
fn carryRead(gpa: Allocator, io: ?std.Io, earlier: *const Position, p: *const Position, cur: ?*const infer_mod.Result, seed: [32]u8, win_table: *const sim_mod.WinTable, opts: infer_mod.Options, power: f64) Allocator.Error!?Carried {
    if (cur == null and !CarryOptions.holds(p)) return null;
    var prev = infer_mod.infer(gpa, io, earlier, seed, positionTurn(earlier), win_table, opts) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    errdefer prev.deinit(gpa);
    const leaves = if (cur) |c| try carry_mod.carry(gpa, c, &prev, power) else blk: {
        const unseen = p.unseenRack(0);
        var known: [movegen.rack_tile_limit]tiles.MachineLetter = undefined;
        const n_known = p.racks[1].tiles(&known);
        break :blk try carry_mod.held(gpa, &prev, unseen.counts[0..p.dist.size], @min(movegen.rack_tile_limit, unseen.num_tiles), known[0..n_known], power);
    };
    const l = leaves orelse {
        prev.deinit(gpa);
        return null;
    };
    return .{ .leaves = l, .held = cur == null, .earlier = prev };
}

/// An inference's leaves, most likely first (equal weights in Macondo's
/// order), for its leave lines: a read's, or a two-turn read's posterior
/// (`leaves`), with `res` the read whose leaves they are, reweighted, or
/// null for an earlier read held over (its lines say `held`).
const InferRanking = struct {
    leaves: []const infer_mod.Leave,
    res: ?*const infer_mod.Result,
    /// Indices into leaves, most likely first.
    order: []u32,
    /// Each leave's rank, from 1, by index.
    rank: []u32,
    total: f64,

    fn init(gpa: Allocator, leaves: []const infer_mod.Leave, res: ?*const infer_mod.Result) Allocator.Error!InferRanking {
        const order = try gpa.alloc(u32, leaves.len);
        errdefer gpa.free(order);
        const rank = try gpa.alloc(u32, leaves.len);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        std.mem.sort(u32, order, leaves, struct {
            fn before(ls: []const infer_mod.Leave, a: u32, b: u32) bool {
                return ls[a].weight > ls[b].weight;
            }
        }.before);
        for (order, 0..) |i, r| rank[i] = @intCast(r + 1);
        var total: f64 = 0;
        for (leaves) |*l| total += l.weight;
        return .{ .leaves = leaves, .res = res, .order = order, .rank = rank, .total = total };
    }

    /// The ranking of a read, or of its carried posterior when it has one.
    fn of(gpa: Allocator, res: ?*const infer_mod.Result, carried: ?*const Carried) Allocator.Error!InferRanking {
        if (carried) |c| return init(gpa, c.leaves, if (c.held) null else res);
        return init(gpa, res.?.leaves, res);
    }

    fn deinit(self: *InferRanking, gpa: Allocator) void {
        gpa.free(self.order);
        gpa.free(self.rank);
    }

    fn prob(self: *const InferRanking, i: usize) f64 {
        return if (self.total > 0) self.leaves[i].weight / self.total else 0;
    }

    /// `info infer leave <tiles> prob <p> weight <w> rank <r> prior <x>
    /// likelihood <y>` and where the weight came from: `measured <n>`
    /// (mini-sims of it), `imputed 1`, `valued 1` (an exchange's) or `known
    /// 1`. An earlier read held over has only `held 1` after the rank.
    fn writeLeave(self: *const InferRanking, i: usize, dist: *const tiles.LetterDistribution, out: *Writer) Writer.Error!void {
        const l = &self.leaves[i];
        try out.writeAll("info infer leave ");
        try writeLetters(l.slice(), dist, out);
        try out.print(" prob {d} weight {d} rank {d}", .{ self.prob(i), l.weight, self.rank[i] });
        const res = self.res orelse return out.writeAll(" held 1\n");
        const in = res.info[i];
        try out.print(" prior {d} likelihood {d} {t}", .{ in.prior, in.likelihood, in.source });
        if (in.source == .measured) try out.print(" {d}", .{in.count}) else try out.writeAll(" 1");
        try out.writeAll("\n");
    }

    /// The line for any leave: as listed, or why it isn't (`excluded
    /// ruled-out` or `negligible`, with what was measured, or `excluded
    /// impossible`).
    fn writeLookup(self: *const InferRanking, leave: []const tiles.MachineLetter, dist: *const tiles.LetterDistribution, out: *Writer) Writer.Error!void {
        const res = self.res orelse {
            // Held over: listed or not.
            for (self.leaves, 0..) |*l, i| {
                if (std.mem.eql(tiles.MachineLetter, l.slice(), leave)) return self.writeLeave(i, dist, out);
            }
            try out.writeAll("info infer leave ");
            try writeLetters(leave, dist, out);
            return out.writeAll(" excluded unlisted held 1\n");
        };
        switch (res.lookup(leave)) {
            .listed => |i| return self.writeLeave(i, dist, out),
            .dropped => |m| {
                try out.writeAll("info infer leave ");
                try writeLetters(leave, dist, out);
                try out.print(" excluded {s} prior {d} likelihood {d} measured {d}\n", .{ if (m.likelihood > 0) "negligible" else "ruled-out", res.prior(leave) orelse 0, m.likelihood, m.count });
            },
            .negligible => |p| {
                try out.writeAll("info infer leave ");
                try writeLetters(leave, dist, out);
                try out.print(" excluded negligible prior {d} imputed 1\n", .{p});
            },
            .impossible => {
                try out.writeAll("info infer leave ");
                try writeLetters(leave, dist, out);
                try out.writeAll(" excluded impossible\n");
            },
        }
    }
};

/// `go endgame` running in the background, stopped by `stop` or after
/// `time_ms`; a line after each depth.
const EndgameSearch = struct {
    bg: Background = .{ .destroy = destroyBg, .kind = .endgame },
    engine: *Engine,
    dist: *const tiles.LetterDistribution,
    /// The position solved (the opponent's rack filled in); the solver
    /// points into it.
    pos: Position,
    solver: *endgame.Solver,
    plies: u32,
    time_ms: u64,
    started: std.Io.Clock.Timestamp,
    /// When the next progress line is due, in ms from `started`.
    next_progress_ms: i64 = progress_ms,
    /// The first move of the last depth reported (null before the first),
    /// that depth and its value (under the output lock).
    best: ?Move = null,
    best_depth: u32 = 0,
    best_value: i16 = 0,
    best_nodes: u64 = 0,
    /// Positions searched so far, by every solve and thread.
    progress: std.atomic.Value(u64) = .init(0),
    err: ?anyerror = null,
    /// How many of the best moves to solve, each in a solve of its own
    /// that leaves the ones found out; then the value of each move of
    /// `given` past `num_only` (`also`) not found already. The first
    /// `num_only` (`only`) are the only moves searched.
    top: usize,
    given: []Move,
    num_only: usize,
    /// Stop once the best move has been the same for this many depths in
    /// a row (0: never); `same` counts them.
    stable: u32,
    same: u32 = 0,
    /// The lines found, best first, then the moves given.
    variations: std.ArrayList(Variation) = .empty,

    const Variation = struct {
        moves: [endgame.max_variant]Move,
        len: usize,
        searched: usize,
        depth: u32,
        value: i16,
        exact: bool,
        nodes: u64,
    };

    fn destroyBg(bg: *Background) void {
        const s: *EndgameSearch = @alignCast(@fieldParentPtr("bg", bg));
        const gpa = s.engine.gpa;
        s.variations.deinit(gpa);
        gpa.free(s.given);
        s.solver.deinit();
        gpa.destroy(s);
    }

    /// Whether more than the best line is asked for.
    fn several(s: *const EndgameSearch) bool {
        return s.top > 1 or s.given.len > s.num_only;
    }

    fn runBg(bg: *Background) void {
        const s: *EndgameSearch = @alignCast(@fieldParentPtr("bg", bg));
        s.solver.progress = &s.progress;
        s.solveAll() catch |err| {
            if (err != error.Stopped) s.err = err;
        };
        s.writeResult();
    }

    /// `info time <ms> nodes <n> nps <n>`, and the last depth's best move
    /// (`depth <d> spread <v> best <m>`) once there is one: once a second.
    fn writeProgress(s: *EndgameSearch) void {
        const e = s.engine;
        e.out_mutex.lockUncancelable(e.io);
        defer e.out_mutex.unlock(e.io);
        const out = e.out;
        const ms = @max(s.elapsedMs(), 1);
        // (Each thread publishes its count every so many nodes: the last
        // depth's count is the floor.)
        const nodes = @max(s.progress.load(.monotonic), s.best_nodes);
        out.print("info progress time {d} nodes {d} nps {d}", .{ ms, nodes, @divTrunc(@as(i64, @intCast(nodes)) * 1000, ms) }) catch return;
        if (s.best) |*m| {
            out.print(" depth {d} spread {d} best ", .{ s.best_depth, s.best_value }) catch return;
            m.formatOn(&s.pos.board, s.dist, out) catch return;
        }
        out.writeAll("\n") catch return;
        out.flush() catch {};
    }

    /// How often progress lines are written.
    const progress_ms = 1000;

    fn elapsedMs(s: *const EndgameSearch) i64 {
        return s.started.durationTo(std.Io.Clock.Timestamp.now(s.engine.io, .awake)).raw.toMilliseconds();
    }

    /// The best line, the next best leaving it out, and so on (each line
    /// reported as it deepens only for the best), within `time_ms` in all;
    /// then each move of `also` not found, alone, as deep as the best line
    /// was, with `time_ms` of its own (Go's -also-solve-var), whatever
    /// stopped the solves before it but `stop`. A solve stopped before its
    /// first depth gives no line.
    fn solveAll(s: *EndgameSearch) !void {
        const gpa = s.engine.gpa;
        var found: std.ArrayList(Move) = .empty;
        defer found.deinit(gpa);
        s.solver.root_only = s.given[0..s.num_only];
        const deadline = s.deadlineFromNow();
        var also_plies = s.plies;
        for (0..s.top) |k| {
            s.solver.root_skip = found.items;
            const res = s.timedSolve(s.plies, k == 0, deadline) catch |err| switch (err) {
                error.NoRootMoves => if (k == 0) return err else break,
                else => return err,
            };
            if (res.depth == 0) break;
            if (k == 0) also_plies = @min(res.depth, s.plies);
            const v = try s.keep(&res);
            try found.append(gpa, if (v.len > 0) v.moves[0] else Move.pass());
            // The table holds good for the next solve.
            s.solver.opts.clear_tt = false;
        }
        s.solver.root_skip = &.{};
        for (s.given[s.num_only..]) |*m| {
            if (inList(found.items, m)) continue;
            // The time, or `stable`, stopped the solves before; a `stop`
            // (now or while the flag is let down) stops the search.
            if (s.bg.requested.load(.seq_cst)) return error.Stopped;
            s.bg.stop.store(false, .seq_cst);
            if (s.bg.requested.load(.seq_cst)) return error.Stopped;
            s.solver.root_only = m[0..1];
            const res = s.timedSolve(also_plies, false, s.deadlineFromNow()) catch |err| switch (err) {
                // Not a move the player can make.
                error.NoRootMoves => continue,
                else => return err,
            };
            if (res.depth == 0) continue;
            _ = try s.keep(&res);
            s.solver.opts.clear_tt = false;
        }
    }

    /// `time_ms` from now, in ms from `started` (null: no limit).
    fn deadlineFromNow(s: *const EndgameSearch) ?i64 {
        return if (s.time_ms > 0) s.elapsedMs() + @as(i64, @intCast(s.time_ms)) else null;
    }

    /// A solve to `plies` (reported as it deepens if `reporting`) on a task
    /// of its own, while this one writes a progress line each second and,
    /// at `deadline` (ms from `started`), stops it: the deepest depth it
    /// finished is its result. Without concurrency the solve runs here,
    /// with no time limit.
    fn timedSolve(s: *EndgameSearch, plies: u32, reporting: bool, deadline: ?i64) endgame.Error!endgame.Result {
        const io = s.engine.io;
        var job: Job = .{ .s = s, .plies = plies, .reporting = reporting };
        var future = io.concurrent(Job.run, .{&job}) catch {
            Job.run(&job);
            return job.result;
        };
        while (!job.done.isSet()) {
            const now = s.elapsedMs();
            var wait_ms: i64 = @max(s.next_progress_ms - now, 1);
            if (deadline) |d| {
                if (now >= d) s.bg.stop.store(true, .seq_cst) else wait_ms = @min(wait_ms, d - now);
            }
            job.done.waitTimeout(io, .{ .duration = .{ .raw = .fromMilliseconds(wait_ms), .clock = .awake } }) catch {};
            if (job.done.isSet()) break;
            if (s.elapsedMs() >= s.next_progress_ms) {
                s.next_progress_ms += progress_ms;
                s.writeProgress();
            }
        }
        future.await(io);
        return job.result;
    }

    /// One solve, run by timedSolve.
    const Job = struct {
        s: *EndgameSearch,
        plies: u32,
        reporting: bool,
        result: endgame.Error!endgame.Result = error.Stopped,
        done: std.Io.Event = .unset,

        fn run(j: *Job) void {
            defer j.done.set(j.s.engine.io);
            j.result = j.s.solver.solve(j.plies, if (j.reporting) report else null, j.s);
        }
    };

    fn inList(list: []const Move, m: *const Move) bool {
        for (list) |*x| {
            if (peg.sameMove(x, m)) return true;
        }
        return false;
    }

    fn keep(s: *EndgameSearch, res: *const endgame.Result) !*const Variation {
        var v: Variation = .{ .moves = undefined, .len = 0, .searched = res.line.searched, .depth = res.depth, .value = res.value, .exact = res.exact, .nodes = res.nodes };
        v.len = try s.solver.lineMoves(&res.line, &v.moves);
        try s.variations.append(s.engine.gpa, v);
        return &s.variations.items[s.variations.items.len - 1];
    }

    /// `info endgame depth <d> move <m> spread <v> exact <0|1> nodes <n>
    /// time <ms> line <moves>`, a `|` where the search's moves end.
    fn report(ctx: ?*anyopaque, r: *const endgame.Result) void {
        const s: *EndgameSearch = @ptrCast(@alignCast(ctx.?));
        const e = s.engine;
        e.out_mutex.lockUncancelable(e.io);
        defer e.out_mutex.unlock(e.io);
        s.write(r, e.out) catch |err| {
            s.err = err;
        };
        e.out.flush() catch {};
    }

    fn write(s: *EndgameSearch, r: *const endgame.Result, out: *Writer) !void {
        var moves: [endgame.max_variant]Move = undefined;
        const n = try s.solver.lineMoves(&r.line, &moves);
        const best = if (n > 0) moves[0] else Move.pass();
        s.same = if (s.best != null and peg.sameMove(&s.best.?, &best)) s.same + 1 else 1;
        s.best = best;
        s.best_depth = r.depth;
        s.best_value = r.value;
        s.best_nodes = r.nodes;
        // The same best move depth after depth: settle for it.
        if (s.stable > 0 and s.same >= s.stable) s.bg.stop.store(true, .monotonic);
        try out.print("info endgame depth {d} move ", .{r.depth});
        var first: Line = .{ .board = s.pos.board, .ld = s.dist };
        try first.write(&s.best.?, out);
        try out.print(" spread {d} exact {d} nodes {d} time {d} line", .{ r.value, @intFromBool(r.exact), r.nodes, s.elapsedMs() });
        var line: Line = .{ .board = s.pos.board, .ld = s.dist };
        for (moves[0..n], 0..) |*m, i| {
            try out.writeAll(if (i == r.line.searched) " | " else " ");
            try line.write(m, out);
        }
        try out.writeAll("\n");
    }

    fn writeResult(s: *EndgameSearch) void {
        const e = s.engine;
        e.out_mutex.lockUncancelable(e.io);
        defer e.out_mutex.unlock(e.io);
        defer s.bg.done.store(true, .release);
        const out = e.out;
        defer out.flush() catch {};
        if (s.err) |err| out.print("info string error endgame-failed {t}\n", .{err}) catch {};
        if (s.several()) {
            for (s.variations.items, 1..) |*v, k| s.writeVariation(k, v, out) catch return;
        }
        out.writeAll("bestmove ") catch return;
        if (s.best) |*m| m.formatOn(&s.pos.board, s.dist, out) catch return else out.writeAll("pass") catch return;
        out.writeAll("\n") catch {};
    }

    /// `info endgame rank <k> depth <d> move <m> spread <v> exact <0|1>
    /// nodes <n> time <ms> line <moves>`.
    fn writeVariation(s: *EndgameSearch, k: usize, v: *const Variation, out: *Writer) Writer.Error!void {
        const first = if (v.len > 0) v.moves[0] else Move.pass();
        try out.print("info endgame rank {d} depth {d} move ", .{ k, v.depth });
        try first.formatOn(&s.pos.board, s.dist, out);
        try out.print(" spread {d} exact {d} nodes {d} time {d} line", .{ v.value, @intFromBool(v.exact), v.nodes, s.elapsedMs() });
        var line: Line = .{ .board = s.pos.board, .ld = s.dist };
        for (v.moves[0..v.len], 0..) |*m, i| {
            try out.writeAll(if (i == v.searched) " | " else " ");
            try line.write(m, out);
        }
        try out.writeAll("\n");
    }
};

/// `go peg` running in the background: the solve (and, for an
/// eventuality, its explanation) on its own task, stopped by `stop` or
/// after `time_ms`; a progress line after each endgame depth but the last.
const PegSearch = struct {
    bg: Background = .{ .destroy = destroyBg, .kind = .peg },
    engine: *Engine,
    dist: *const tiles.LetterDistribution,
    board: board_mod.Board,
    solver: peg.Solver,
    /// The solver's options point into these.
    only: []Move,
    also: []Move,
    known: [movegen.rack_tile_limit]tiles.MachineLetter,
    outcomes: bool,
    max_plays: usize,
    time_ms: u64,
    started: std.Io.Clock.Timestamp,
    /// The time limit, not `stop`, stopped it.
    timed_out: bool = false,
    /// The solve is done.
    computed: std.Io.Event = .unset,
    result: ?peg.Result = null,
    solve_ms: i64 = 0,
    explanation: ?peg.Explanation = null,
    err: ?anyerror = null,
    /// The best play of the last depth reported, its depth and points
    /// (under the output lock).
    best: ?Move = null,
    best_depth: u32 = 0,
    best_points: f64 = 0,

    fn destroyBg(bg: *Background) void {
        const s: *PegSearch = @alignCast(@fieldParentPtr("bg", bg));
        const gpa = s.engine.gpa;
        if (s.explanation) |*e| e.deinit(gpa);
        if (s.result) |*r| r.deinit(gpa);
        s.solver.deinit();
        gpa.free(s.only);
        gpa.free(s.also);
        gpa.destroy(s);
    }

    fn runBg(bg: *Background) void {
        const s: *PegSearch = @alignCast(@fieldParentPtr("bg", bg));
        const io = s.engine.io;
        var computing = io.concurrent(compute, .{s}) catch null;
        if (computing == null) compute(s);
        var next_progress: i64 = progress_ms;
        while (!s.computed.isSet()) {
            const now = s.elapsedMs();
            var wait_ms: i64 = @max(next_progress - now, 1);
            if (s.time_ms > 0) {
                const left = @as(i64, @intCast(s.time_ms)) - now;
                if (left <= 0) {
                    if (!s.bg.stop.load(.monotonic)) s.timed_out = true;
                    s.bg.stop.store(true, .monotonic);
                } else wait_ms = @min(wait_ms, left);
            }
            if (s.bg.stop.load(.monotonic)) break;
            s.computed.waitTimeout(io, .{ .duration = .{ .raw = .fromMilliseconds(wait_ms), .clock = .awake } }) catch {};
            if (s.computed.isSet()) break;
            if (s.elapsedMs() >= next_progress) {
                next_progress += progress_ms;
                s.writeProgress();
            }
        }
        if (computing) |*f| f.await(io);
        s.writeResult();
    }

    /// `info time <ms> nodes <n> nps <n> endgames <n>` (the endgames'
    /// positions, and the endgames solved), and the last depth's best play
    /// (`depth <d> points <p> best <m>`) once there is one: once a second.
    fn writeProgress(s: *PegSearch) void {
        const e = s.engine;
        e.out_mutex.lockUncancelable(e.io);
        defer e.out_mutex.unlock(e.io);
        const out = e.out;
        const ms = @max(s.elapsedMs(), 1);
        const pr = s.solver.progressSoFar();
        out.print("info progress time {d} nodes {d} nps {d} endgames {d}", .{ ms, pr.nodes, @divTrunc(@as(i64, @intCast(pr.nodes)) * 1000, ms), pr.endgames }) catch return;
        if (s.best) |*m| {
            out.print(" depth {d} points {d} best ", .{ s.best_depth, s.best_points }) catch return;
            m.formatOn(&s.board, s.dist, out) catch return;
        }
        out.writeAll("\n") catch return;
        out.flush() catch {};
    }

    /// How often progress lines are written.
    const progress_ms = 1000;

    fn elapsedMs(s: *const PegSearch) i64 {
        return s.started.durationTo(std.Io.Clock.Timestamp.now(s.engine.io, .awake)).raw.toMilliseconds();
    }

    fn compute(s: *PegSearch) void {
        const e = s.engine;
        defer s.computed.set(e.io);
        s.result = s.solver.solve(e.io, &s.bg.stop) catch |err| {
            s.err = err;
            return;
        };
        s.solve_ms = s.elapsedMs();
        const res = &s.result.?;
        if (s.solver.opts.eventuality == null or res.plays.len == 0 or res.stopped) return;
        s.explanation = s.solver.explain(&res.plays[0], &s.bg.stop) catch |err| {
            // Stopped while explaining: the results stand without it.
            if (err != error.Stopped) s.err = err;
            return;
        };
    }

    /// For a depth before the last: each play's results at that depth,
    /// `info pegplay depth <d> move <m> ...` (as `info peg move` has
    /// them, `top` and `also` as for those), then `info peg depth <d>
    /// endgames <n> time <ms> best <move> points <p>`.
    fn report(ctx: ?*anyopaque, r: *const peg.Result) void {
        const s: *PegSearch = @ptrCast(@alignCast(ctx.?));
        if (r.plies >= s.solver.opts.plies or r.plays.len == 0) return;
        const e = s.engine;
        e.out_mutex.lockUncancelable(e.io);
        defer e.out_mutex.unlock(e.io);
        const out = e.out;
        for (r.plays, 0..) |*p, i| {
            if (i >= s.max_plays and !isAlso(s.also, &p.move)) continue;
            out.print("info pegplay depth {d} move ", .{r.plies}) catch return;
            p.move.formatOn(&s.board, s.dist, out) catch return;
            writePlay(p, out) catch return;
        }
        s.best = r.plays[0].move;
        s.best_depth = r.plies;
        s.best_points = @as(f64, @floatFromInt(r.plays[0].points2)) / 2;
        out.print("info peg depth {d} endgames {d} time {d} best ", .{ r.plies, r.endgames, s.elapsedMs() }) catch return;
        r.plays[0].move.formatOn(&s.board, s.dist, out) catch return;
        out.print(" points {d}\n", .{s.best_points}) catch return;
        out.flush() catch {};
    }

    /// `result outcomes <m>`: each ordering's result for the play; with
    /// `by_tile` (`result pegtiles <m>`), the orderings by each tile the
    /// player on turn draws after the play (an ordering counts for every
    /// tile drawn).
    fn query(s: *PegSearch, by_tile: bool, text: []const u8, out: *Writer) Writer.Error!void {
        const res = if (s.result) |*r| r else return fail(out, "no-result", "");
        const m = moveOn(&s.board, s.dist, text) orelse return fail(out, "bad-move", text);
        const r = for (res.plays) |*r| {
            if (peg.sameMove(&r.move, &m)) break r;
        } else return fail(out, "bad-move", text);
        if (r.cut) return fail(out, "no-result", "cut");
        if (!by_tile) {
            for (r.outcomes) |o| {
                try out.print("info outcome move {s} bag ", .{text});
                try writeDraw(o.draw, s.dist, out);
                try out.print(" outcome {s} count {d}\n", .{ o.outcome.name(), o.count });
            }
            return;
        }
        var counts: [tiles.max_alphabet_size][3]u64 = @splat(@splat(0));
        for (r.outcomes) |o| {
            const k: usize = switch (o.outcome) {
                .win => 0,
                .draw => 1,
                .loss => 2,
                .none => continue,
            };
            const drawn = o.draw.slice()[0..@min(r.move.tiles_played, o.draw.len)];
            var seen: [tiles.max_alphabet_size]bool = @splat(false);
            for (drawn) |ml| {
                if (seen[ml]) continue;
                seen[ml] = true;
                counts[ml][k] += o.count;
            }
        }
        for (counts, 0..) |c, ml| {
            if (c[0] + c[1] + c[2] == 0) continue;
            try out.print("info pegtile move {s} tile {s} win {d} draw {d} loss {d}\n", .{ text, s.dist.letter(@intCast(ml), false), c[0], c[1], c[2] });
        }
    }

    /// A play's results after its move on an `info peg move` or `info
    /// pegplay` line: ` points <p> win <n> draw <n> loss <n> [spread
    /// <n>]`, or ` cut 1`; and the line's end.
    fn writePlay(r: *const peg.PlayResult, out: *Writer) Writer.Error!void {
        if (r.cut) return out.writeAll(" cut 1\n");
        var counts: [3]u64 = @splat(0);
        for (r.outcomes) |o| switch (o.outcome) {
            .win => counts[0] += o.count,
            .draw => counts[1] += o.count,
            .loss => counts[2] += o.count,
            .none => {},
        };
        try out.print(" points {d} win {d} draw {d} loss {d}", .{ @as(f64, @floatFromInt(r.points2)) / 2, counts[0], counts[1], counts[2] });
        if (r.spread) |sp| try out.print(" spread {d}", .{sp});
        try out.writeAll("\n");
    }

    fn writeResult(s: *PegSearch) void {
        const e = s.engine;
        e.out_mutex.lockUncancelable(e.io);
        defer e.out_mutex.unlock(e.io);
        // Done once the bestmove is flushed, before the lock is let go.
        defer s.bg.done.store(true, .release);
        const out = e.out;
        defer out.flush() catch {};
        s.write(out) catch {};
    }

    fn write(s: *PegSearch, out: *Writer) Writer.Error!void {
        const res = if (s.result) |*r| r else {
            try out.print("info string error peg-failed {t}\n", .{s.err.?});
            return out.writeAll("bestmove pass\n");
        };
        if (s.err) |err| try out.print("info string error peg-failed {t}\n", .{err});
        var total: u64 = 0;
        for (s.solver.perms.items) |perm| total += perm.count;
        const status = if (!res.stopped) "done" else if (s.timed_out) "movetime" else "stopped";
        try out.print("info peg status {s} depth {d} endgames {d} time {d} orderings {d}\n", .{ status, res.plies, res.endgames, s.solve_ms, total });
        for (res.plays, 0..) |*r, i| {
            if (i >= s.max_plays and !isAlso(s.also, &r.move)) continue;
            try out.writeAll("info peg move ");
            try r.move.formatOn(&s.board, s.dist, out);
            try writePlay(r, out);
            if (r.cut or !s.outcomes) continue;
            for (r.outcomes) |o| {
                try out.writeAll("info outcome move ");
                try r.move.formatOn(&s.board, s.dist, out);
                try out.writeAll(" bag ");
                try writeDraw(o.draw, s.dist, out);
                try out.print(" outcome {s} count {d}\n", .{ o.outcome.name(), o.count });
            }
        }
        if (s.explanation) |*x| try Engine.writeExplanation(x, &s.board, s.dist, out);
        try out.writeAll("bestmove ");
        if (res.plays.len == 0) return out.writeAll("pass\n");
        try res.plays[0].move.formatOn(&s.board, s.dist, out);
        try out.writeAll("\n");
    }
};

/// Each autoplay game's endgame table, in MB (`autoplay ... gamehash`).
const default_game_hash_mb = 256;

/// How many of the leaves an inference read `go infer` lists by default.
const default_infer_leaves = 100;

/// `go auto`'s turn limit in ms (the bot Lambda's), its sims' candidates
/// and depth before the late game, and its reads' budget and time limit.
const default_auto_ms = 180_000;
const default_auto_candidates = 100;
const default_auto_sim_plies = 5;
const default_auto_infer_budget = 1000;
const default_auto_infer_ms = 20_000;

/// A best-arm sim's budget in rollouts per play: no practical limit for
/// `go sim` (each caller names its cap), the elite bot's for `go auto`;
/// and the rollouts after which it settles for the leading play.
const default_sim_cap = 10_000_000;
const elite_sim_cap = 1000;
const default_sim_best_cap = 10000;

/// The turn number a position's seeds use: 1 for one reached by a last
/// move (the CGP's lm, or `position ... moves`), as a game of one move from
/// the position before it counts its turns, otherwise 0.
fn positionTurn(p: *const Position) u64 {
    return if (p.last_move != null) 1 else 0;
}

pub const Ranked = ranked_mod.Ranked;
pub const rankedMoves = ranked_mod.rankedMoves;

fn isAlso(also: []const Move, m: *const Move) bool {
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
fn findMove(p: *const Position, ranked: []const Ranked, text: []const u8) ?Move {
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

/// A pre-endgame's `also` move: as the move generator has it, or, a tile
/// play it doesn't find, as placedPlay takes it (a phony that stood).
fn givenPegMove(gpa: std.mem.Allocator, p: *const Position, text: []const u8) error{OutOfMemory}!?Move {
    const found = peg.findMoves(gpa, p, &.{text}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.MoveNotFound => {
            const m = moveOn(&p.board, p.dist, text) orelse return null;
            return if (m.kind == .play) placedPlay(p, m) else null;
        },
        else => return null,
    };
    defer gpa.free(found);
    return found[0];
}

/// `m` (its tiles resolved on the board) with its score if the player on
/// turn can place it: its tiles on the rack, on empty squares, joined to
/// the tiles on the board (through one, or beside one; on an empty board
/// over the centre square). The words it forms are not checked: the
/// engine's own list holds every valid play but those it leaves out by
/// symmetry (a vertical opening) or for size (WordSmog's best), so a move
/// found only here is one of those or a phony.
fn placedPlay(p: *const Position, m_in: Move) ?Move {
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
fn writeKebab(out: *Writer, name: []const u8) Writer.Error!void {
    for (name, 0..) |ch, i| {
        if (std.ascii.isUpper(ch)) {
            if (i > 0) try out.writeByte('-');
            try out.writeByte(std.ascii.toLower(ch));
        } else try out.writeByte(ch);
    }
}

/// A leave as written (`?` for a blank), sorted; null for letters not in
/// the distribution, a blank's letter, or more than a rack's tiles.
fn parseLeave(ld: *const tiles.LetterDistribution, text: []const u8) ?infer_mod.Leave {
    var l: infer_mod.Leave = .{};
    const n = ld.toMachineLetters(text, &l.tiles) catch return null;
    if (n == 0) return null;
    for (l.tiles[0..n]) |t| if (tiles.isBlanked(t)) return null;
    l.len = @intCast(n);
    std.mem.sort(tiles.MachineLetter, l.tiles[0..n], {}, std.sort.asc(tiles.MachineLetter));
    return l;
}

/// Whether sorted `leave` holds every tile of sorted `want`.
fn containsTiles(leave: []const tiles.MachineLetter, want: []const tiles.MachineLetter) bool {
    var i: usize = 0;
    for (want) |t| {
        while (i < leave.len and leave[i] < t) i += 1;
        if (i == leave.len or leave[i] != t) return false;
        i += 1;
    }
    return true;
}

fn parseRack(ld: *const tiles.LetterDistribution, text: []const u8) ?tiles.Rack {
    var mls: [movegen.rack_tile_limit]tiles.MachineLetter = undefined;
    const n = ld.toMachineLetters(text, &mls) catch return null;
    return .fromLetters(mls[0..n]);
}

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

/// Runs `lines` through a fresh engine and returns everything it wrote.
fn transcript(lines: []const []const u8) ![]u8 {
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
const TestEngine = struct {
    out: Writer.Allocating,
    engine: Engine,

    fn init(self: *TestEngine) !void {
        const testdata = @import("testing/testdata.zig");
        const build_options = @import("build_options");
        self.out = .init(testing.allocator);
        self.engine = try Engine.init(testing.allocator, testing.io, "0.0.0", testdata.file_source, &self.out.writer);
        var buf: [256]u8 = undefined;
        _ = try self.engine.handle(try std.fmt.bufPrint(&buf, "setoption name DataPath value {s}", .{build_options.data_path}));
    }

    fn deinit(self: *TestEngine) void {
        self.engine.deinit();
        const bad = expectInfoShapes(self.out.written());
        self.out.deinit();
        bad catch @panic("an info line breaks SIU's shape");
    }

    /// Clears the output, its info lines checked first.
    fn clear(self: *TestEngine) !void {
        try expectInfoShapes(self.out.written());
        self.out.clearRetainingCapacity();
    }

    fn send(self: *TestEngine, line: []const u8) !void {
        _ = try self.engine.handle(line);
    }

    /// Everything written so far, the lines that report provenance left
    /// out.
    fn lines(self: *TestEngine) std.mem.SplitIterator(u8, .scalar) {
        return std.mem.splitScalar(u8, self.out.written(), '\n');
    }

    /// The next line but provenance and word map lines (whether a word map
    /// was read depends on what earlier tests loaded) and progress lines.
    fn nextLine(it: *std.mem.SplitIterator(u8, .scalar)) []const u8 {
        while (it.next()) |l| {
            // Progress lines come with time, so tests don't count on them.
            if (std.mem.startsWith(u8, l, "info progress ")) continue;
            if (!std.mem.startsWith(u8, l, "info string provenance ") and !std.mem.startsWith(u8, l, "info string wordmap ")) return l;
        }
        return "";
    }
};

test "siu handshake" {
    const got = try transcript(&.{"siu"});
    defer testing.allocator.free(got);
    try testing.expectEqualStrings(
        \\id name MacondoZig 0.0.0
        \\id author the Macondo authors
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

test "go gen, top and gen with equities" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("go gen");
    try t.send("go mystery");
    // The opening: FERAL and FARLE score 24, but FERAL puts a vowel next
    // to a double-letter square. The lexicon from the option.
    try t.send("setoption name Lexicon value NWL23");
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEFLR/ 0/0 0");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("go gen");
    try t.send("go gen top 3 movetime 10 bogus 1");
    try t.send("go gen top 3 depth 4");
    try t.send("go gen also 8D.FERAL");
    try t.send("gen");
    var lines = t.lines();
    try testing.expectEqualStrings("info string error no-position", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error unsupported-mode mystery", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info gen move 8D.FARLE score 24 eq 24 leave -", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("bestmove 8D.FARLE", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-go bogus", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string ignored depth", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info gen move 8D.FARLE score 24 eq 24 leave -", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info gen move 8D.FLARE score 24 eq 24 leave -", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info gen move 8D.FERAL score 24 eq 23.3 leave -", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("bestmove 8D.FARLE", TestEngine.nextLine(&lines));
    // The best, and the move given, though third.
    try testing.expectEqualStrings("info gen move 8D.FARLE score 24 eq 24 leave -", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info gen move 8D.FERAL score 24 eq 23.3 leave -", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("bestmove 8D.FARLE", TestEngine.nextLine(&lines));
    // gen: best first, FARLE before FLARE on the tiebreak (same score,
    // same square, F-A before F-L).
    try testing.expectEqualStrings("move 8D.FARLE score 24 equity 24", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("move 8D.FLARE score 24 equity 24", TestEngine.nextLine(&lines));
}

test "go gen as a filtering bot: common words, costs and a roll, a trace" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/7CAT5/15/15/15/15/15/15/15 BDEORST/ 0/0 0 lex NWL23;");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    // Common words only: DEBTORS down column K, making CATS, is the best
    // move (STROBED there makes CATE, not a common word).
    try t.send("go gen commonwords ECWL twos 1");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    // Level 1: a seeded roll picks a small play.
    try t.send("go gen softmax 4.9159 wordcost 9.326052133700504 longcost 46.170007928467186 findslope 17.36197562 seed 3");
    try t.send("go gen softmax 4.9159 wordcost 9.326052133700504 longcost 46.170007928467186 findslope 17.36197562 seed 3 trace 1");
    try t.send("go gen softmax 0");
    try t.send("go gen commonwords NOWORDS");
    var lines = t.lines();
    try testing.expectEqualStrings("bestmove K2.DEBTORS", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("bestmove I7.B(A)", TestEngine.nextLine(&lines));
    // The same roll, every move it could choose said first, with its cost
    // and probability: all of them, with no word list.
    var looked: usize = 0;
    var l = TestEngine.nextLine(&lines);
    while (std.mem.startsWith(u8, l, "info filter move ")) : (l = TestEngine.nextLine(&lines)) looked += 1;
    try testing.expectEqual(@as(usize, 1096), looked);
    try testing.expectEqualStrings("bestmove I7.B(A)", l);
    try testing.expectEqualStrings("info string error bad-go softmax", TestEngine.nextLine(&lines));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info string error data-not-found"));
}

test "go gen as a filtering bot: a long word is seven letters, in Spanish too" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // Spanish exchanges down to one tile in the bag; its four-letter plays
    // are no long words for all that: the long-word cost never applies.
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 CASA/ 0/0 0 lex FILE2017; ld spanish;");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("go gen longcost 100 seed 1 trace 1");
    var lines = t.lines();
    var l = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, l, "info filter move "));
    // The best move by equity, taken.
    try testing.expect(std.mem.endsWith(u8, l, " cost 0 prob 1"));
    var looked: usize = 0;
    while (std.mem.startsWith(u8, l, "info filter move ")) : (l = TestEngine.nextLine(&lines)) {
        try testing.expect(std.mem.indexOf(u8, l, " cost 0 ") != null);
        looked += 1;
    }
    try testing.expect(looked > 1);
    try testing.expect(std.mem.startsWith(u8, l, "bestmove "));
}

test "autoplay log: bots set with autoplayer, games and pairs, Macondo's rows" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("setoption name Threads value 2");
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL23;");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("autoplayer 3 X gen");
    try t.send("autoplayer 1 HastyBot sim");
    try t.send("autoplayer 1 HastyBot gen softmax 0");
    try t.send("autoplay games 3 pairs log");
    try t.send("autoplayer 1 HastyBot gen");
    try t.send("autoplayer 2 Level1Probabilistic gen softmax 4.9159 wordcost 9.326052133700504 longcost 46.170007928467186 findslope 17.36197562");
    try t.send("autoplay games 4 seed 7 pairs log");
    try testing.expect(t.engine.search != null);
    t.engine.waitSearch();
    var lines = t.lines();
    try testing.expectEqualStrings("info string error bad-autoplayer player", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplayer sim", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplayer softmax", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplay odd-pairs", TestEngine.nextLine(&lines));
    var turns: usize = 0;
    var games: usize = 0;
    var first_names: [2]usize = .{ 0, 0 };
    var last: []const u8 = "";
    while (lines.next()) |l| {
        if (l.len == 0) continue;
        last = l;
        if (std.mem.startsWith(u8, l, "logturn ")) {
            // p1 or p2, the game, the turn, the rack, the move, and seven
            // more columns.
            try testing.expect(std.mem.startsWith(u8, l, "logturn p1,seed:") or std.mem.startsWith(u8, l, "logturn p2,seed:"));
            try testing.expectEqual(@as(usize, 11), std.mem.count(u8, l, ","));
            turns += 1;
        } else if (std.mem.startsWith(u8, l, "loggame seed:")) {
            // Scores, bingos and turns by bot, who went first, the pair,
            // and whether its games diverged.
            try testing.expectEqual(@as(usize, 9), std.mem.count(u8, l, ","));
            if (std.mem.indexOf(u8, l, ",HastyBot,") != null) first_names[0] += 1;
            if (std.mem.indexOf(u8, l, ",Level1Probabilistic,") != null) first_names[1] += 1;
            games += 1;
        }
    }
    try testing.expectEqual(@as(usize, 4), games);
    // Each bot goes first in one game of each pair.
    try testing.expectEqual([2]usize{ 2, 2 }, first_names);
    try testing.expect(turns > 4 * 10);
    try testing.expectEqualStrings("autoplayok games 4", last);
}

test "autoplay log: a searching bot's games are the same on any number of workers" {
    // A one-ply sim bot against HastyBot, a pair, on one worker and then on
    // two (the endgame's turns are game/elite.zig's tests): each game's searches are its own and seeded
    // by the game and the turn, so the rows are the same, in any order.
    var rows: [2]std.ArrayList([]const u8) = .{ .empty, .empty };
    defer for (&rows) |*r| {
        for (r.items) |l| testing.allocator.free(l);
        r.deinit(testing.allocator);
    };
    for ([_][]const u8{ "1", "2" }, &rows) |threads, *out| {
        var t: TestEngine = undefined;
        try t.init();
        defer t.deinit();
        try t.send("setoption name EndgameHash value 16");
        try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL23;");
        if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
        try t.send("autoplayer 1 HastyBot gen");
        try t.send("autoplayer 2 SimBot auto depth 1 candidates 3 cap 8 bestcap 16 endgame 0 peg 0 leaves 0 bogus");
        try t.send("autoplayer 2 SimBot auto depth 1 leafbag 101");
        try t.send("autoplayer 2 SimBot auto depth 1 leafbag 7 leafplies 1");
        try t.send("autoplayer 2 SimBot auto depth 1 candidates 3 cap 8 bestcap 16 endgame 0 peg 0 leaves 0");
        var buf: [64]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&buf, "autoplay games 2 seed 3 pairs log threads {s}", .{threads}));
        t.engine.waitSearch();
        var lines = t.lines();
        try testing.expectEqualStrings("info string error bad-autoplayer bogus", TestEngine.nextLine(&lines));
        try testing.expectEqualStrings("info string error bad-autoplayer leafbag", TestEngine.nextLine(&lines));
        var games: usize = 0;
        while (lines.next()) |l| {
            if (std.mem.startsWith(u8, l, "loggame ")) games += 1;
            if (std.mem.startsWith(u8, l, "logturn ") or std.mem.startsWith(u8, l, "loggame ")) try out.append(testing.allocator, try testing.allocator.dupe(u8, l));
            if (std.mem.startsWith(u8, l, "autoplayok")) try testing.expectEqualStrings("autoplayok games 2", l);
        }
        try testing.expectEqual(@as(usize, 2), games);
        std.mem.sort([]const u8, out.items, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);
    }
    try testing.expectEqual(rows[0].items.len, rows[1].items.len);
    for (rows[0].items, rows[1].items) |a, b| try testing.expectEqualStrings(a, b);
}

/// The sorted rows of `autoplay games <games> seed 5 log threads <threads>`
/// between the autoplayers `players` set, and its games' count.
fn autoplayRows(players: []const []const u8, games: u32, threads: u32, rows: *std.ArrayList([]const u8)) !usize {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL23;");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    for (players) |p| try t.send(p);
    var buf: [80]u8 = undefined;
    try t.send(try std.fmt.bufPrint(&buf, "autoplay games {d} seed 5 log threads {d}", .{ games, threads }));
    t.engine.waitSearch();
    var lines = t.lines();
    var n: usize = 0;
    while (lines.next()) |l| {
        if (std.mem.startsWith(u8, l, "info string error")) return error.TestUnexpectedResult;
        if (std.mem.startsWith(u8, l, "loggame ")) n += 1;
        if (std.mem.startsWith(u8, l, "logturn ") or std.mem.startsWith(u8, l, "loggame ")) try rows.append(testing.allocator, try testing.allocator.dupe(u8, l));
    }
    std.mem.sort([]const u8, rows.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);
    return n;
}

test "autoplay log: quick endgames, the same on any number of workers" {
    var rows: [3]std.ArrayList([]const u8) = .{ .empty, .empty, .empty };
    defer for (&rows) |*r| {
        for (r.items) |l| testing.allocator.free(l);
        r.deinit(testing.allocator);
    };
    const quick = [_][]const u8{ "autoplayer 1 A gen quick 2", "autoplayer 2 B gen quick 2 quickmargin 500" };
    try testing.expectEqual(@as(usize, 12), try autoplayRows(&quick, 12, 1, &rows[0]));
    try testing.expectEqual(@as(usize, 12), try autoplayRows(&quick, 12, 3, &rows[1]));
    try testing.expectEqual(rows[0].items.len, rows[1].items.len);
    for (rows[0].items, rows[1].items) |a, b| try testing.expectEqualStrings(a, b);
    // HastyBot's own endgames differ.
    const hasty = [_][]const u8{ "autoplayer 1 A gen", "autoplayer 2 B gen" };
    _ = try autoplayRows(&hasty, 12, 1, &rows[2]);
    var same = rows[0].items.len == rows[2].items.len;
    if (same) for (rows[0].items, rows[2].items) |a, b| {
        if (!std.mem.eql(u8, a, b)) same = false;
    };
    try testing.expect(!same);

    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("autoplayer 1 A gen quick 0");
    try t.send("autoplayer 1 A auto quickprune 2");
    var lines = t.lines();
    try testing.expectEqualStrings("info string error bad-autoplayer quick", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplayer quickprune", TestEngine.nextLine(&lines));
}

/// The `pegfit` lines of an `autoplay ... pegfit` run, sorted.
fn pegfitRows(games: u32, threads: u32, rows: *std.ArrayList([]const u8)) !void {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL23;");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("autoplayer 1 A gen quick 2 quickmargin 60 pegfile quackle_preendgame.json");
    try t.send("autoplayer 2 B gen quick 2 quickmargin 60 pegfile quackle_preendgame.json");
    var buf: [96]u8 = undefined;
    try t.send(try std.fmt.bufPrint(&buf, "autoplay games {d} seed 5 log threads {d} pegfit 3 13", .{ games, threads }));
    t.engine.waitSearch();
    var lines = t.lines();
    while (lines.next()) |l| {
        if (std.mem.startsWith(u8, l, "info string error")) return error.TestUnexpectedResult;
        if (std.mem.startsWith(u8, l, "pegfit ")) try rows.append(testing.allocator, try testing.allocator.dupe(u8, l));
    }
    std.mem.sort([]const u8, rows.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);
}

test "autoplay pegfit: each position's classes rolled out, the same on any number of workers" {
    var rows: [2]std.ArrayList([]const u8) = .{ .empty, .empty };
    defer for (&rows) |*r| {
        for (r.items) |l| testing.allocator.free(l);
        r.deinit(testing.allocator);
    };
    try pegfitRows(6, 1, &rows[0]);
    try pegfitRows(6, 3, &rows[1]);
    try testing.expect(rows[0].items.len > 0);
    try testing.expectEqual(rows[0].items.len, rows[1].items.len);
    for (rows[0].items, rows[1].items) |a, b| try testing.expectEqualStrings(a, b);
    // `pegfit <game> <turn> <bag> <spread> <rollouts>`, then two classes or
    // more, in order, each one a placement's index from the bag (the bag
    // less 7 to 1 tiles, plus 7) or the base class, 13.
    for (rows[0].items) |l| {
        var f = std.mem.tokenizeScalar(u8, l, ' ');
        _ = f.next();
        _ = f.next();
        _ = f.next();
        const bag = try std.fmt.parseInt(i32, f.next().?, 10);
        _ = f.next();
        try testing.expectEqualStrings("3", f.next().?);
        try testing.expect(bag >= 1 and bag <= 12);
        var classes: usize = 0;
        var last: i32 = -1;
        while (f.next()) |c| {
            var parts = std.mem.splitScalar(u8, c, ':');
            const k = try std.fmt.parseInt(i32, parts.next().?, 10);
            try testing.expect(k > last);
            try testing.expect(k == 13 or (k >= bag and k <= bag + 6));
            _ = try std.fmt.parseFloat(f64, parts.next().?);
            _ = try std.fmt.parseInt(i32, parts.next().?, 10);
            const wins = try std.fmt.parseFloat(f64, parts.next().?);
            try testing.expect(wins >= 0 and wins <= 3);
            last = k;
            classes += 1;
        }
        try testing.expect(classes >= 2);
    }
    // Not for pairs, nor sampled openings, nor without a log.
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL23;");
    for ([_][]const u8{
        "autoplay games 2 seed 1 log pairs pegfit 3 13",
        "autoplay games 2 seed 1 pegfit 3 13",
        "autoplay games 2 seed 1 log pegfit 0 13",
        "autoplay games 2 seed 1 log pegfit 3 7",
    }) |cmd| {
        try t.clear();
        try t.send(cmd);
        try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error bad-autoplay") != null);
    }
}

test "autoplay log: a player's own leave values and pre-endgame table" {
    var rows: [4]std.ArrayList([]const u8) = .{ .empty, .empty, .empty, .empty };
    defer for (&rows) |*r| {
        for (r.items) |l| testing.allocator.free(l);
        r.deinit(testing.allocator);
    };
    const runs = [_][2][]const u8{
        .{ "autoplayer 1 A gen", "autoplayer 2 B gen" },
        // The lexicon's own leaves, by their legacy name: the same games.
        .{ "autoplayer 1 A gen leavefile leaves.klv2", "autoplayer 2 B gen" },
        .{ "autoplayer 1 A gen pegfile quackle_preendgame.json", "autoplayer 2 B gen" },
        .{ "autoplayer 1 A gen noleave", "autoplayer 2 B gen" },
    };
    for (runs, &rows) |players, *r| try testing.expectEqual(@as(usize, 16), try autoplayRows(&players, 16, 2, r));
    const same = struct {
        fn f(a: []const []const u8, b: []const []const u8) bool {
            if (a.len != b.len) return false;
            for (a, b) |x, y| if (!std.mem.eql(u8, x, y)) return false;
            return true;
        }
    }.f;
    try testing.expect(same(rows[0].items, rows[1].items));
    try testing.expect(!same(rows[0].items, rows[2].items));
    try testing.expect(!same(rows[0].items, rows[3].items));

    // Refused: no file named, a name that leaves its folder, a file that
    // isn't there, and no leaves with a leave file.
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL23;");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.clear();
    try t.send("autoplayer 1 A gen pegfile");
    try t.send("autoplayer 1 A gen noleave pegfile quackle_preendgame.json");
    try t.send("autoplayer 1 A gen pegfile ../default/preendgame.json");
    try t.send("autoplay games 2 seed 1 log");
    try t.send("autoplayer 1 A auto sim 0 leavefile nosuch.klv2");
    try t.send("autoplay games 2 seed 1 log");
    var lines = t.lines();
    try testing.expectEqualStrings("info string error bad-autoplayer pegfile", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplayer noleave", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-name", TestEngine.nextLine(&lines));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info string error data-not-found "));
}

test "autoplay log: the random bot, seeded, its softmax while the bag is full" {
    var rows: [4]std.ArrayList([]const u8) = .{ .empty, .empty, .empty, .empty };
    defer for (&rows) |*r| {
        for (r.items) |l| testing.allocator.free(l);
        r.deinit(testing.allocator);
    };
    const random = [_][]const u8{ "autoplayer 1 A gen random 1 60", "autoplayer 2 B gen" };
    try testing.expectEqual(@as(usize, 12), try autoplayRows(&random, 12, 1, &rows[0]));
    try testing.expectEqual(@as(usize, 12), try autoplayRows(&random, 12, 3, &rows[1]));
    // Temperature 0 is HastyBot.
    const cold = [_][]const u8{ "autoplayer 1 A gen random 0 60", "autoplayer 2 B gen" };
    const hasty = [_][]const u8{ "autoplayer 1 A gen", "autoplayer 2 B gen" };
    _ = try autoplayRows(&cold, 12, 1, &rows[2]);
    _ = try autoplayRows(&hasty, 12, 1, &rows[3]);
    const same = struct {
        fn f(a: []const []const u8, b: []const []const u8) bool {
            if (a.len != b.len) return false;
            for (a, b) |x, y| if (!std.mem.eql(u8, x, y)) return false;
            return true;
        }
    }.f;
    try testing.expect(same(rows[0].items, rows[1].items));
    try testing.expect(same(rows[2].items, rows[3].items));
    try testing.expect(!same(rows[0].items, rows[3].items));

    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("autoplayer 1 A gen random 1");
    try t.send("autoplayer 1 A gen random 1 60 softmax 5");
    var lines = t.lines();
    try testing.expectEqualStrings("info string error bad-autoplayer random", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplayer random", TestEngine.nextLine(&lines));
}

test "autoplay log: a bot's reads graded on the leave kept, and an oracle" {
    var rows: [2]std.ArrayList([]const u8) = .{ .empty, .empty };
    defer for (&rows) |*r| {
        for (r.items) |l| testing.allocator.free(l);
        r.deinit(testing.allocator);
    };
    const reader = "autoplayer 1 A auto sim 1 endgame 0 peg 0 depth 1 candidates 3 cap 8 bestcap 16 leaves 0 inferbudget 8 inferiterations 20";
    const reads = [_][]const u8{ reader, "autoplayer 2 B gen" };
    try testing.expectEqual(@as(usize, 2), try autoplayRows(&reads, 2, 1, &rows[0]));
    var graded: usize = 0;
    for (rows[0].items) |l| {
        if (!std.mem.startsWith(u8, l, "logturn ")) continue;
        var fields: [32][]const u8 = undefined;
        var n: usize = 0;
        var it = std.mem.splitScalar(u8, l["logturn ".len..], ',');
        while (it.next()) |f| : (n += 1) fields[n] = f;
        // Macondo's 12 columns and the 8 read columns, on every row.
        try testing.expectEqual(@as(usize, 20), n);
        if (std.mem.eql(u8, fields[0], "p2")) {
            for (fields[12..20]) |f| try testing.expectEqualStrings("", f);
        } else if (fields[13].len > 0) {
            // The leave kept, its share of the read, its prior, the rank,
            // the read's leaves.
            graded += 1;
            const count = try std.fmt.parseInt(usize, fields[12], 10);
            try testing.expect(count > 0);
            try testing.expectEqualStrings(fields[12], fields[18]);
            const post = try std.fmt.parseFloat(f64, fields[14]);
            const prior = try std.fmt.parseFloat(f64, fields[15]);
            try testing.expect(post >= 0 and post <= 1 and prior > 0 and prior <= 1);
            const rank = try std.fmt.parseInt(usize, fields[17], 10);
            try testing.expect((post > 0) == (rank > 0));
            try testing.expect(std.mem.eql(u8, fields[19], "true") or std.mem.eql(u8, fields[19], "false"));
        }
    }
    try testing.expect(graded > 0);

    // The oracle deals what the opponent kept: other games.
    const oracle = [_][]const u8{ reader ++ " oracle", "autoplayer 2 B gen" };
    _ = try autoplayRows(&oracle, 2, 1, &rows[1]);
    var same = rows[0].items.len == rows[1].items.len;
    if (same) for (rows[0].items, rows[1].items) |a, b| {
        if (!std.mem.eql(u8, a, b)) same = false;
    };
    try testing.expect(!same);

    // Carrying: a 21st column, how far the carry moved the leave kept,
    // on a carried turn of the reader's; empty on the other's rows.
    var carried: std.ArrayList([]const u8) = .empty;
    defer {
        for (carried.items) |l| testing.allocator.free(l);
        carried.deinit(testing.allocator);
    }
    const carrying = [_][]const u8{ reader ++ " carry 1", "autoplayer 2 B gen" };
    _ = try autoplayRows(&carrying, 2, 1, &carried);
    var moved: usize = 0;
    for (carried.items) |l| {
        if (!std.mem.startsWith(u8, l, "logturn ")) continue;
        var fields: [32][]const u8 = undefined;
        var n: usize = 0;
        var it = std.mem.splitScalar(u8, l["logturn ".len..], ',');
        while (it.next()) |f| : (n += 1) fields[n] = f;
        try testing.expectEqual(@as(usize, 21), n);
        if (fields[20].len == 0) continue;
        try testing.expectEqualStrings("p1", fields[0]);
        _ = try std.fmt.parseFloat(f64, fields[20]);
        moved += 1;
    }
    try testing.expect(moved > 0);
}

test "go sim also: a kept play topped up to the leader's samples" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("setoption name Threads value 1");
    try t.send("position cgp 15/15/15/15/15/15/15/3TRAINS6/15/15/15/15/15/15/15 DGLMOSU/ 0/14 0 lex NWL20;");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    // Without it, the tenth play gets few samples; kept, as many as the
    // most sampled play.
    var iters: [2]u64 = undefined;
    for ([_][]const u8{ "", " also C3.MOULDS" }, 0..) |also, k| {
        try t.clear();
        var cmd: [256]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&cmd, "go sim seed 3 depth 2 candidates 10 stopcondition 99 cap 300 bestcap 0{s}", .{also}));
        t.engine.waitSearch();
        const out = t.out.written();
        const final = std.mem.indexOf(u8, out, "info sim status ") orelse return error.TestUnexpectedResult;
        var most: u64 = 0;
        var kept: u64 = 0;
        var lines = std.mem.splitScalar(u8, out[final..], '\n');
        while (lines.next()) |l| {
            if (!std.mem.startsWith(u8, l, "info sim move ")) continue;
            const at = std.mem.indexOf(u8, l, " iters ").?;
            const n = try std.fmt.parseInt(u64, std.mem.sliceTo(l[at + 7 ..], ' '), 10);
            most = @max(most, n);
            if (std.mem.startsWith(u8, l, "info sim move C3.MOULDS ")) kept = n;
        }
        try testing.expect(kept > 0);
        if (k == 1) try testing.expectEqual(most, kept);
        iters[k] = kept;
    }
    try testing.expect(iters[0] < iters[1]);
}

test "go sim log: the rollout log written as the sim goes" {
    const testdata = @import("testing/testdata.zig");
    const build_options = @import("build_options");
    const gpa = testing.allocator;
    // What the engine streams, kept in memory.
    const Sink = struct {
        bytes: std.ArrayList(u8) = .empty,
        path: [64]u8 = undefined,
        path_len: usize = 0,
        closed: bool = false,
        fn create(ctx: *anyopaque, path: []const u8) data.SaveError!data.Stream {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            @memcpy(self.path[0..path.len], path);
            self.path_len = path.len;
            return .{ .ctx = self, .writeFn = write, .closeFn = close };
        }
        fn write(ctx: *anyopaque, b: []const u8) data.SaveError!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.bytes.appendSlice(gpa, b) catch return error.WriteFailed;
        }
        fn close(ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.closed = true;
        }
    };
    var sink: Sink = .{};
    defer sink.bytes.deinit(gpa);
    var source = testdata.file_source;
    source.ctx = &sink;
    source.createFn = Sink.create;
    var out: Writer.Allocating = .init(gpa);
    defer out.deinit();
    var engine = try Engine.init(gpa, testing.io, "0.0.0", source, &out.writer);
    defer engine.deinit();
    var buf: [256]u8 = undefined;
    _ = try engine.handle(try std.fmt.bufPrint(&buf, "setoption name DataPath value {s}", .{build_options.data_path}));
    _ = try engine.handle("setoption name Threads value 1");
    _ = try engine.handle("position cgp 15/15/15/15/15/15/15/6SCATTER2/15/15/15/15/15/15/15 AEINRST/ 0/20 0 lex NWL20;");
    if (std.mem.indexOf(u8, out.written(), "data-not-found") != null) return error.SkipZigTest;
    _ = try engine.handle("go sim depth 2 candidates 3 iterations 2 log sim.yaml");
    engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, out.written(), "bestmove ") != null);
    try testing.expectEqualStrings("sim.yaml", sink.path[0..sink.path_len]);
    // Two records of three plays each, then the file closed with the
    // search.
    const log = sink.bytes.items;
    try testing.expect(std.mem.startsWith(u8, log, "- iteration: 0\n  plays:\n    - play: ' H8 (C)"));
    try testing.expect(std.mem.indexOf(u8, log, "- iteration: 1\n") != null);
    try testing.expectEqual(@as(usize, 6), std.mem.count(u8, log, "    - play: "));
    try testing.expectEqual(@as(usize, 2), std.mem.count(u8, log, "  thread: 0\n"));
    try testing.expect(sink.closed);

    // Without a way to write files, the sim doesn't start.
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/6SCATTER2/15/15/15/15/15/15/15 AEINRST/ 0/20 0 lex NWL20;");
    try t.clear();
    try t.send("go sim depth 2 iterations 2 log sim.yaml");
    try testing.expectEqualStrings("info string error cannot-log\n", t.out.written());
}

test "winpct: the win table's chance, the spread clamped" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("winpct 0 93");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("winpct 10000 7");
    try t.send("winpct -10000 7");
    try t.send("winpct 5 94");
    try t.send("winpct x 7");
    var lines = t.lines();
    const even = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, even, "winpct 0.5") or std.mem.startsWith(u8, even, "winpct 0.4"));
    try testing.expectEqualStrings("winpct 1", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("winpct 0", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-winpct 94", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-winpct x", TestEngine.nextLine(&lines));
}

test "wordmap make: a lexicon's word map written, Go's byte for byte" {
    const testdata = @import("testing/testdata.zig");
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
    const golden = @import("data/wmp_maker.zig").nwl20_golden;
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
    const testdata = @import("testing/testdata.zig");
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

test "word maps: none made where the memory is short" {
    const testdata = @import("testing/testdata.zig");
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

test "autoplay: each game's endgame table, a setting of the run" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex NWL23;");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.clear();
    try t.send("autoplay games 2 seed 1 log gamehash 0");
    try t.send("autoplay games 2 seed 1 log gamehash many");
    var lines = t.lines();
    try testing.expectEqualStrings("info string error bad-autoplay gamehash", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplay gamehash", TestEngine.nextLine(&lines));
    // A searching bot's games with a table of its own size.
    try t.clear();
    try t.send("autoplayer 1 A auto sim 0");
    try t.send("autoplay games 2 seed 1 log gamehash 512");
    t.engine.waitSearch();
    try testing.expect(std.mem.endsWith(u8, t.out.written(), "autoplayok games 2\n"));
}

test "go turn: an autoplayer's move in a game another program referees" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/4AGHA7/15/15/15/15/15/15/15 ADEEISV/ABELOWX 0/16 0 lex NWL23; lm 8E.AGHA 16;");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.clear();
    // HastyBot: the best move by static equity, ties to the lower row.
    try t.send("autoplayer 1 H gen");
    try t.send("go turn 1 seed 5 turn 1");
    // A filtering bot and the random bot roll from the seed and the turn:
    // the same move twice.
    try t.send("autoplayer 2 R gen random 30 0");
    try t.send("go turn 2 seed 5 turn 1");
    try t.send("go turn 2 seed 5 turn 1");
    try t.send("go turn 3");
    try t.send("go turn 1 seed x");
    var lines = t.lines();
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info turn eq "));
    try testing.expectEqualStrings("bestmove 7G.ADVISEE", TestEngine.nextLine(&lines));
    const eq = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, eq, "info turn eq "));
    const a = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, a, "bestmove "));
    try testing.expectEqualStrings(eq, TestEngine.nextLine(&lines));
    try testing.expectEqualStrings(a, TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-go player", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-go seed", TestEngine.nextLine(&lines));
}

test "go turn: the opponent's hidden tiles are on their rack, not in the bag" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // Seven unseen tiles and the opponent's rack hidden: the bag is empty,
    // so HastyBot values moves by score alone (no leaves).
    const pos = "position cgp 15/15/9SUDD2/11RE2/8VOGUE2/9HOBS2/11B3/6WAP1AIVER/5FOLAcIN2U/1JUNTA5G2N/4ARREAR2M1D/CLOT3Y2WHEEL/I1FIXATIOn2Z1E/NA3YEN4E1T/QI1ICE1G1DAKS1S EEILORT/ 248/474 0 lex NWL23;";
    try t.send("setoption name FullRacks value true");
    try t.send(pos);
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.clear();
    try t.send("autoplayer 1 H gen");
    try t.send("go turn 1");
    // Without full racks the hidden tiles count as the bag's (as Macondo
    // reads a CGP), and the leaves count (and a pre-endgame table would:
    // none here, whatever the default's values).
    try t.send("setoption name FullRacks value false");
    try t.send("setoption name PreEndgameTable value none");
    try t.send(pos);
    try t.send("go turn 1");
    var lines = t.lines();
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info turn eq "));
    try testing.expectEqualStrings("bestmove 2E.ETOILE", TestEngine.nextLine(&lines));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info turn eq "));
    try testing.expectEqualStrings("bestmove 12G.O(Y)", TestEngine.nextLine(&lines));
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

/// The number after `key` in a result line's `key value` pairs.
fn simToken(line: []const u8, key: []const u8) !f64 {
    var it = std.mem.tokenizeScalar(u8, line, ' ');
    while (it.next()) |tok| {
        if (!std.mem.eql(u8, tok, key)) continue;
        return std.fmt.parseFloat(f64, it.next() orelse return error.TestUnexpectedResult);
    }
    return error.TestUnexpectedResult;
}

test "go sim leafbag, leafplies: rollouts from a bigger bag judge the endgames they reach" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // Five in the bag: the rollouts empty it, and their endgames are
    // played out statically, searched, or played out greedily.
    try t.send("position cgp UP2PERTAINS3/SOuTANE2FEWER1/3O7O3/3EH6T3/4O10/4OW9/4KA1QI5J/3VERBING3FE/3AD8AT/3L9R1/3V9C1/3E9I1/2ADDAX4CUE1/5HUE1ZOONs1/SIGLOI1MEANY3 EGILNRY/ 422/464 0 lex NWL23;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;
    // The final win percentages of the three plays, for each way.
    var wps: [4][]const u8 = undefined;
    var bufs: [4][256]u8 = undefined;
    for ([_][]const u8{ "", " leafbag 7", " leafbag 7 leafplies 1", " leafbag 7 leafplies 0" }, 0..) |extra, k| {
        try t.clear();
        var cmd: [128]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&cmd, "go sim seed 3 depth 4 candidates 3 iterations 40 top 3{s}", .{extra}));
        t.engine.waitSearch();
        var w: std.Io.Writer = .fixed(&bufs[k]);
        var after_status = false;
        var rollouts: f64 = 0;
        var lines = t.lines();
        while (lines.next()) |l| {
            if (std.mem.startsWith(u8, l, "info sim status ")) after_status = true;
            if (!after_status or !std.mem.startsWith(u8, l, "info sim move ")) continue;
            const at = std.mem.indexOf(u8, l, " wp ") orelse return error.TestUnexpectedResult;
            const end = std.mem.indexOfScalarPos(u8, l, at + 4, ' ').?;
            try w.print("{s} ", .{l[at + 4 .. end]});
            // The rollouts that reached each ply: fewer or as many each ply
            // after the last (a rollout whose bag the play empties may go
            // straight to its endgame search, reaching none).
            const iters = try simToken(l, "iters");
            var last = iters;
            for (1..5) |ply| {
                var key: [16]u8 = undefined;
                const n = simToken(l, try std.fmt.bufPrint(&key, "ply{d}iters", .{ply})) catch break;
                try testing.expect(n <= last);
                last = n;
            }
            try testing.expect(try simToken(l, "rollouttime") > 0);
            // The rollouts an endgame search scored: none when the
            // endgames are played out statically.
            const endgames = simToken(l, "endgames") catch 0;
            try testing.expect(endgames <= iters);
            if (k == 0) try testing.expectEqual(0, endgames);
            if (k == 1) try testing.expect(endgames > 0);
            if (endgames > 0) {
                const ewp = try simToken(l, "endgamewp");
                try testing.expect(ewp >= 0 and ewp <= 100);
            }
            rollouts += iters;
        }
        wps[k] = w.buffered();
        try testing.expect(wps[k].len > 0);
        // The status line's rollouts are the plays'.
        const st = std.mem.indexOf(u8, t.out.written(), "info sim status ") orelse return error.TestUnexpectedResult;
        const st_end = std.mem.indexOfScalarPos(u8, t.out.written(), st, '\n').?;
        try testing.expectEqual(rollouts, try simToken(t.out.written()[st..st_end], "rollouts"));
    }
    // Each way of judging the endgames changes what the rollouts count.
    for (0..4) |i| {
        for (i + 1..4) |k| try testing.expect(!std.mem.eql(u8, wps[i], wps[k]));
    }
    try t.clear();
    try t.send("go sim depth 2 iterations 2 leafplies 26");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error bad-go leafplies") != null);
}

test "go sim runs in the background" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("setoption name Threads value 2");
    try t.send("position cgp 15/15/15/15/15/15/15/5TURnERY3/15/15/15/15/15/15/15 BEIMOQS/ 0/76 0 lex NWL20;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;

    // No limit: runs until stopped. Commands other than stop, isready and
    // quit are refused meanwhile.
    try t.send("go sim depth 2 candidates 5");
    try testing.expect(t.engine.search != null);
    try t.send("isready");
    try t.send("gen");
    try t.send("stop");
    t.engine.waitSearch();
    var lines = t.lines();
    var saw_ready = false;
    var saw_busy = false;
    var saw_status = false;
    var plays: usize = 0;
    var last: []const u8 = "";
    while (lines.next()) |l| {
        if (l.len == 0) continue;
        if (std.mem.eql(u8, l, "readyok")) saw_ready = true;
        if (std.mem.eql(u8, l, "info string error busy gen")) saw_busy = true;
        if (std.mem.startsWith(u8, l, "info sim status stop iters ")) saw_status = true;
        // The final set: after the status line.
        if (saw_status and std.mem.startsWith(u8, l, "info sim move ")) plays += 1;
        last = l;
    }
    try testing.expect(saw_ready and saw_busy and saw_status);
    try testing.expectEqual(5, plays);
    try testing.expect(std.mem.startsWith(u8, last, "bestmove "));

    // `top`: the best two of five, each with its score and leave, live
    // (a progress report after a second) and at the end.
    try t.clear();
    try t.send("go sim depth 2 candidates 5 top 2 movetime 1500");
    t.engine.waitSearch();
    {
        var it = t.lines();
        var live: usize = 0;
        var final: usize = 0;
        var after_status = false;
        while (it.next()) |l| {
            if (std.mem.startsWith(u8, l, "info sim status ")) after_status = true;
            if (!std.mem.startsWith(u8, l, "info sim move ")) continue;
            try testing.expect(std.mem.indexOf(u8, l, " score ") != null and std.mem.indexOf(u8, l, " leave ") != null);
            if (after_status) final += 1 else live += 1;
        }
        try testing.expectEqual(2, final);
        try testing.expect(live >= 2 and live % 2 == 0);
    }
    // A move given with `also` is reported though outside the top.
    try t.clear();
    try t.send("go sim depth 1 candidates 5 top 1 iterations 20 also ex.BEIMOQS");
    t.engine.waitSearch();
    {
        var it = t.lines();
        var final: usize = 0;
        var saw_also = false;
        var after_status = false;
        while (it.next()) |l| {
            if (std.mem.startsWith(u8, l, "info sim status ")) after_status = true;
            if (!after_status or !std.mem.startsWith(u8, l, "info sim move ")) continue;
            final += 1;
            if (std.mem.startsWith(u8, l, "info sim move ex.BEIMOQS ")) saw_also = true;
        }
        try testing.expectEqual(2, final);
        try testing.expect(saw_also);
    }

    // An iteration cap, then a time limit, end it by themselves; a move
    // given is simmed with the best.
    try t.clear();
    try t.send("go sim depth 2 candidates 4 iterations 30 also ex.BEIMOQS");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info sim status iterations iters 150 rollouts 150 time ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " threads 2\n") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "iters 30 ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " ply1score ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " ply2bingo ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info sim move ex.BEIMOQS ") != null);
    try t.clear();
    try t.send("go sim depth 2 candidates 4 movetime 300");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info sim status movetime ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "bestmove ") != null);
    // After a search the engine takes commands again.
    try t.clear();
    try t.send("isready");
    try testing.expectEqualStrings("readyok\n", t.out.written());
}

test "go endgame runs in the background: depth, movetime and stop" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // The CGP spec's endgame example, re-lexiconed; the opponent's rack is
    // left out: it is what is unseen.
    try t.send("position cgp 5BERGS5/4PA3U5/2QAID3R5/3BEE3F2S2/1P1ET2VIATIC2/MA1TAW3c2H2/ES3IS2E2A2/AT1FOLIA4V2/LI1L1EX1E6/1N1O1D2N2Y3/1GNU2C1JETE3/2ER2OHO2N3/2O3GOY6/1INDOW1U7/4DORR7 IKLMTZ/ 0/0 0 -lex NWL20");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;
    try t.send("go endgame depth 2");
    t.engine.waitSearch();
    var lines = t.lines();
    const d1 = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, d1, "info endgame depth 1 move "));
    try testing.expect(std.mem.indexOf(u8, d1, " exact ") != null and std.mem.indexOf(u8, d1, " line ") != null);
    var l = TestEngine.nextLine(&lines);
    while (std.mem.startsWith(u8, l, "info endgame")) l = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, l, "bestmove "));

    // The three best moves and a pass: numbered lines, values falling.
    try t.clear();
    try t.send("go endgame depth 2 top 3 also pass");
    t.engine.waitSearch();
    var values: [4]i32 = undefined;
    var n: usize = 0;
    lines = t.lines();
    while (lines.next()) |x| {
        if (!std.mem.startsWith(u8, x, "info endgame rank ")) continue;
        var f = std.mem.tokenizeScalar(u8, x, ' ');
        var k: usize = 0;
        while (f.next()) |tok| : (k += 1) {
            if (k == 3) try testing.expectEqual(n + 1, try std.fmt.parseInt(usize, tok, 10));
            if (k == 9) values[n] = try std.fmt.parseInt(i32, tok, 10);
            if (k == 7 and n == 3) try testing.expectEqualStrings("pass", tok);
        }
        n += 1;
    }
    try testing.expectEqual(4, n);
    try testing.expect(values[0] >= values[1] and values[1] >= values[2]);

    // The time running out on the best line, a move of `also` is solved
    // after it, as deep, with a time of its own (never a line of depth 0).
    try t.clear();
    try t.send("go endgame depth 25 movetime 100 also pass");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info endgame rank 2 depth ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " move pass spread ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " depth 0 ") == null);
    // A `stop` stops it all: no move of `also` after it, and no line of
    // depth 0 for a solve stopped before its first depth.
    try t.clear();
    try t.send("go endgame noheur also pass");
    try t.send("stop");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "bestmove ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " move pass spread ") == null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " depth 0 ") == null);

    // A time limit, and stop, end a search to the longest line.
    try t.clear();
    try t.send("go endgame movetime 200 noheur");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "bestmove ") != null);
    try t.clear();
    try t.send("go endgame noheur");
    try t.send("isready");
    try t.send("stop");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "readyok\n") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "bestmove ") != null);
}

test "go endgame also: a one-tile play written either way" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // A Woogles game whose analysis failed: the move generator writes a
    // one-tile play once (an O on G9 is 9G.O(OF), not G8.(S)O; one on D9
    // is 9C.(N)O, not D8.(T)O(O)), and a move given the other way was
    // matched with none of the moves the endgame searched.
    try t.send("position cgp 15/8AVERTS1/2e9R2/2XU7HIT1/2U7C1V2/2LI5JA1I2/2T4LOUP1ADO/GLITZ1SOFTEN1EE/2N4OF4C1/2GOOP1N5O1/4RiDEABLE1R1/BEMEAN1Y3AUA1/IWI10T1/D1GREW1ADMAN1E1/I6HEIRESS1 OQ/ 448/384 0 lex CSW24;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;
    // The best move, given down: solved once, as the best.
    try t.clear();
    try t.send("go endgame depth 3 also G8.(S)O");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info endgame rank 1 depth 3 move 9G.O(OF) ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info endgame rank 2 ") == null);
    // Another, given down: solved, and written as generated.
    try t.clear();
    try t.send("go endgame depth 3 also D8.(T)O(O)");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info endgame rank 1 depth 3 move 9G.O(OF) ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info endgame rank 2 depth 3 move 9C.(N)O ") != null);
    // A phony that stood (NQ, TQO) is solved as given, as Go's
    // -also-solve-var did; a move the player can't make is refused.
    try t.clear();
    try t.send("go endgame depth 3 also 9C.(N)Q");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info endgame rank 2 depth 3 move 9C.(N)Q ") != null);
    try t.clear();
    try t.send("go endgame depth 3 also 9C.(N)Z");
    try testing.expectEqualStrings("info string error bad-move 9C.(N)Z\n", t.out.written());
}

test "go peg also: a phony that stood is solved" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/3Q7U3/3U2TAURINE2/1CHANSONS2W3/2AI6JO3/DIRL1PO3IN3/E1D2EF3V4/F1I2p1TRAIK3/O1L2T4E4/ABy1PIT2BRIG2/ME1MOZELLE5/1GRADE1O1NOH3/WE3R1V7/AT5E7/G6D7 ENOSTXY/AACEISU 356/378 0 lex NWL20;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;
    // QX isn't a word: the move generator doesn't make it.
    try t.send("go peg depth 1 noid also 2D.(Q)X");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info peg move 2D.(Q)X ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "bestmove ") != null);
    // `also` is the one way to keep a play; `avoid` is gone.
    try t.clear();
    try t.send("go peg depth 1 noid avoid 2D.(Q)X");
    try testing.expectEqualStrings("info string error bad-go avoid\n", t.out.written());
}

test "go peg with a known opponent rack" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // The opponent holds AACEISU, written on their rack, so the Y is in
    // the bag: STEY, STYE and XYST win, STEY by the most (Macondo's
    // TestKnownTilesPEG).
    try t.send("position cgp 15/3Q7U3/3U2TAURINE2/1CHANSONS2W3/2AI6JO3/DIRL1PO3IN3/E1D2EF3V4/F1I2p1TRAIK3/O1L2T4E4/ABy1PIT2BRIG2/ME1MOZELLE5/1GRADE1O1NOH3/WE3R1V7/AT5E7/G6D7 ENOSTXY/AACEISU 356/378 0 lex NWL20;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;
    try t.send("go peg depth 2 noid top 1 outcomes");
    t.engine.waitSearch();
    try t.send("go peg maxtiles 9");
    var lines = t.lines();
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info peg status done depth 2 endgames "));
    try testing.expectEqualStrings("info peg move N3.STEY points 1 win 1 draw 0 loss 0 spread 10", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info outcome move N3.STEY bag Y outcome win count 1", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("bestmove N3.STEY", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-go maxtiles", TestEngine.nextLine(&lines));
}

test "go peg also: a play solved whatever it leaves, and reported" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // Two in the bag: with maxtilesleft 0 only plays that empty it are
    // solved; A(T) plays one tile and leaves one.
    try t.send("position cgp 1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/ 370/341 0 lex CSW19;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;
    try t.send("go peg depth 1 noid top 1 maxtilesleft 0");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info peg move 1A.A(T) ") == null);
    try t.clear();
    try t.send("go peg depth 1 noid top 1 maxtilesleft 0 also 1A.A(T)");
    t.engine.waitSearch();
    var lines = t.lines();
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info peg status done "));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info peg move "));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info peg move 1A.A(T) points "));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "bestmove "));
}

test "go peg explains an eventuality" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/ 370/341 0 lex CSW19;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;
    // We draw the I, the opponent the last E (one of two unseen: the
    // ordering counts twice), and bingoes.
    try t.send("go peg only 6F.(A)X(E) eventuality IE depth 1 noid");
    t.engine.waitSearch();
    var lines = t.lines();
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info peg status done depth 1 endgames "));
    try testing.expectEqualStrings("info peg move 6F.(A)X(E) points 0 win 0 draw 0 loss 2", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info peg-eventuality step play move 6F.(A)X(E) outcome loss rack AEFGSTX opprack EOORRST bag IE", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info peg-eventuality step drawn rack AEFGIST bag E", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info peg-eventuality step reply move L2.TOREROS tried 1 opprack E bag -", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("bestmove 6F.(A)X(E)", TestEngine.nextLine(&lines));
}

test "go peg runs in the background: progress, stop and movetime" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/3Q7U3/3U2TAURINE2/1CHANSONS2W3/2AI6JO3/DIRL1PO3IN3/E1D2EF3V4/F1I2p1TRAIK3/O1L2T4E4/ABy1PIT2BRIG2/ME1MOZELLE5/1GRADE1O1NOH3/WE3R1V7/AT5E7/G6D7 ENOSTXY/AACEISU 356/378 0 lex NWL20;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") != null) return error.SkipZigTest;

    // Deepening to 2 plies: depth 1's plays (the best, as `top 1` says)
    // and its line, then the result.
    try t.send("go peg depth 2 top 1");
    t.engine.waitSearch();
    var lines = t.lines();
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info pegplay depth 1 move "));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info peg depth 1 endgames "));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info peg status done depth 2 endgames "));
    try testing.expectEqualStrings("info peg move N3.STEY points 1 win 1 draw 0 loss 0 spread 10", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("bestmove N3.STEY", TestEngine.nextLine(&lines));

    // Every ordering at 6 plies (the opponent's rack unknown) takes far
    // longer than the test: stop ends it with what it has, and only stop,
    // isready and quit are taken meanwhile.
    try t.send("position cgp 15/3Q7U3/3U2TAURINE2/1CHANSONS2W3/2AI6JO3/DIRL1PO3IN3/E1D2EF3V4/F1I2p1TRAIK3/O1L2T4E4/ABy1PIT2BRIG2/ME1MOZELLE5/1GRADE1O1NOH3/WE3R1V7/AT5E7/G6D7 ENOSTXY/ 356/378 0 lex NWL20;");
    try t.clear();
    try t.send("go peg depth 6");
    try testing.expect(t.engine.search != null);
    try t.send("isready");
    try t.send("gen");
    try t.send("stop");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "readyok\n") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error busy gen\n") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info peg status stopped ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "\nbestmove ") != null);

    // A time limit stops it by itself.
    try t.clear();
    try t.send("go peg depth 6 movetime 200");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info peg status movetime ") != null);
    try testing.expect(std.mem.endsWith(u8, t.out.written(), "\n") and std.mem.indexOf(u8, t.out.written(), "bestmove ") != null);
    // After a search the engine takes commands again.
    try t.clear();
    try t.send("isready");
    try testing.expectEqualStrings("readyok\n", t.out.written());
}

test "result queries after a sim and a pre-endgame" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("result tiles");
    try t.send("position cgp 15/15/15/15/15/15/15/5TURnERY3/15/15/15/15/15/15/15 BEIMOQS/ 0/76 0 -lex NWL20");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("go sim depth 2 candidates 3 iterations 40");
    t.engine.waitSearch();
    try t.clear();
    try t.send("result heatmap G6.SQ(U)IB 1");
    try t.send("result lanes G6.SQ(U)IB 2");
    try t.send("result followups G6.SQ(U)IB 1");
    try t.send("result scores G6.SQ(U)IB 1");
    try t.send("result tiles");
    try t.send("result heatmap G6.SQ(U)IB 3");
    try t.send("result heatmap 8D.BOMB 1");
    try t.send("result outcomes G6.SQ(U)IB");
    var lines = t.lines();
    const heat = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, heat, "info heatmap move G6.SQ(U)IB ply 1 total 40 counts "));
    var sum: u64 = 0;
    var it = std.mem.tokenizeScalar(u8, heat[std.mem.indexOf(u8, heat, "counts ").? + "counts ".len ..], ' ');
    var squares: usize = 0;
    while (it.next()) |c| : (squares += 1) sum += try std.fmt.parseInt(u64, c, 10);
    try testing.expectEqual(225, squares);
    try testing.expect(sum >= 40);
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));
    var l = TestEngine.nextLine(&lines);
    while (std.mem.startsWith(u8, l, "info lane ")) l = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, l, "info lanes move G6.SQ(U)IB ply 2 total 40 placements "));
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));
    l = TestEngine.nextLine(&lines);
    while (std.mem.startsWith(u8, l, "info followup ")) l = TestEngine.nextLine(&lines);
    try testing.expectEqualStrings("info followups move G6.SQ(U)IB ply 1 total 40 other 0", l);
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info scores move G6.SQ(U)IB ply 1 total 40 counts "));
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));
    l = TestEngine.nextLine(&lines);
    while (std.mem.startsWith(u8, l, "info tiles tile ")) l = TestEngine.nextLine(&lines);
    try testing.expectEqualStrings("info tiles racks 120", l);
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-result 3", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-move 8D.BOMB", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error no-result", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));

    // A pre-endgame: one tile in the bag, the opponent known to hold five
    // of the eight unseen (ACEIS; the bag holds one of AUY): each play's
    // orderings, and the orderings by the tile drawn.
    try t.send("position cgp 15/3Q7U3/3U2TAURINE2/1CHANSONS2W3/2AI6JO3/DIRL1PO3IN3/E1D2EF3V4/F1I2p1TRAIK3/O1L2T4E4/ABy1PIT2BRIG2/ME1MOZELLE5/1GRADE1O1NOH3/WE3R1V7/AT5E7/G6D7 ENOSTXY/ACEIS 356/378 0 lex NWL20;");
    try t.send("go peg depth 1 noid");
    t.engine.waitSearch();
    try t.clear();
    try t.send("result outcomes N3.STEY");
    try t.send("result pegtiles N3.STEY");
    try t.send("result heatmap N3.STEY 1");
    lines = t.lines();
    var orderings: u64 = 0;
    l = TestEngine.nextLine(&lines);
    while (std.mem.startsWith(u8, l, "info outcome move N3.STEY bag ")) : (l = TestEngine.nextLine(&lines)) {
        orderings += try std.fmt.parseInt(u64, l[std.mem.lastIndexOfScalar(u8, l, ' ').? + 1 ..], 10);
    }
    // The A, the U or the Y in the bag.
    try testing.expectEqual(3, orderings);
    try testing.expectEqualStrings("resultok", l);
    // STEY draws the bag's one tile: each ordering counts once.
    var by_tile: u64 = 0;
    l = TestEngine.nextLine(&lines);
    while (std.mem.startsWith(u8, l, "info pegtile move N3.STEY tile ")) : (l = TestEngine.nextLine(&lines)) {
        var f = std.mem.tokenizeScalar(u8, l, ' ');
        var k: usize = 0;
        while (f.next()) |tok| : (k += 1) {
            if (k == 7 or k == 9 or k == 11) by_tile += try std.fmt.parseInt(u64, tok, 10);
        }
    }
    try testing.expectEqual(3, by_tile);
    try testing.expectEqualStrings("resultok", l);
    try testing.expectEqualStrings("info string error no-result", TestEngine.nextLine(&lines));
}

test "go auto: the elite bot's search for the position" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // Early in the game: a read of the opponent's leave, then a sim.
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 -lex NWL20 moves 8H.ZA rack.AEINRST");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("go auto candidates 3 cap 20 bestcap 40 inferbudget 5 seed 3");
    t.engine.waitSearch();
    var lines = t.lines();
    try testing.expectEqualStrings("info string mode sim", TestEngine.nextLine(&lines));
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "\ninfo infer leaves ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "\nbestmove ") != null);

    // The bag empty, a play that goes out and wins: played at once.
    try t.clear();
    try t.send("position cgp 6QAT6/7RECANteR/2P11E/2FA2HOLING2C/2UN6AI1PO/2IT4DEBT1OM/3I2ADOS3OM/3R1FLAX2NIDI/3EWE1HYENA2T/1E1DAW3SOYUZ1/1E2G8O1/1JIVER5SNUB/1I3E6UKE/1T3E7S1/5L9 AIL/ 391/381 0 -lex NWL20");
    try t.send("go auto");
    t.engine.waitSearch();
    lines = t.lines();
    try testing.expectEqualStrings("info string mode endgame", TestEngine.nextLine(&lines));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info endgame depth 1 move A13.AIL spread 33 exact 0 nodes 0 "));
    try testing.expectEqualStrings("bestmove A13.AIL", TestEngine.nextLine(&lines));

    // The sim's endgame searches, from a bag of 7: taken on.
    try t.clear();
    try t.send("position cgp UP2PERTAINS3/SOuTANE2FEWER1/3O7O3/3EH6T3/4O10/4OW9/4KA1QI5J/3VERBING3FE/3AD8AT/3L9R1/3V9C1/3E9I1/2ADDAX4CUE1/5HUE1ZOONs1/SIGLOI1MEANY3 EGILNRY/ 422/464 0 lex NWL23;");
    if (std.mem.indexOf(u8, t.out.written(), "info string error ") == null) {
        try t.send("go auto candidates 3 cap 20 bestcap 40 inferbudget 0 seed 3 leafbag 7 leafplies 1");
        t.engine.waitSearch();
        try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error") == null);
        try testing.expect(std.mem.indexOf(u8, t.out.written(), "\nbestmove ") != null);
    }

    // Refused: a parameter go auto doesn't take, or one without its value.
    for ([_][]const u8{ "go auto winout", "go auto cap", "go auto leafbag" }) |cmd| {
        try t.clear();
        try t.send(cmd);
        try testing.expect(t.engine.search == null);
        try testing.expect(std.mem.startsWith(u8, t.out.written(), "info string error bad-go "));
        try testing.expect(std.mem.indexOf(u8, t.out.written(), "bestmove") == null);
    }

    // A rack the tiles left can't make.
    try t.clear();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 -lex NWL20 moves 8H.ZA rack.ZEINRST");
    try testing.expectEqualStrings("info string error bad-move rack.ZEINRST\n", t.out.written());
}

test "go infer: the bag is the tiles unseen less the opponent's rack, known or not" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // The temperature follows the bag (13 tiles here), and one tile known
    // on the opponent's rack doesn't put the other six in it.
    const board = "15/14R/2P11E/2FA2HOLING2C/2UN6AI1PO/2IT4DEBT1OM/3I2ADOS3OM/3R1FLAX2NIDI/3EWE1HYENA2T/3DAW3SOYUZ1/4G8O1/1JIVE6SNUB/12UKE/13S1/15";
    var taus: [2][]const u8 = undefined;
    var bufs: [2][64]u8 = undefined;
    for ([_][]const u8{ "", "E" }, 0..) |opp, i| {
        try t.clear();
        var cmd: [400]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s} AEILNRT/{s} 285/316 0 -lex NWL20 -lm 12B.JIVE 36", .{ board, opp }));
        if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
        try t.send("go infer budget 1 taucap 0");
        t.engine.waitSearch();
        const out = t.out.written();
        const at = std.mem.indexOf(u8, out, " tau ") orelse return error.TestUnexpectedResult;
        const tau = std.mem.sliceTo(out[at + 5 ..], ' ');
        @memcpy(bufs[i][0..tau.len], tau);
        taus[i] = bufs[i][0..tau.len];
    }
    try testing.expectEqualStrings(taus[0], taus[1]);
    // The known tile is in the read's every leave.
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " known 1 bits ") != null);

    // Nothing to read: the opponent's whole rack known, or more of it
    // known than they kept.
    for ([_][2][]const u8{ .{ "ACEEGOQ", "rack-known" }, .{ "EERR", "known-not-kept" } }) |c| {
        try t.clear();
        var cmd: [400]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s} AEILNRT/{s} 285/316 0 -lex NWL20 -lm 12B.JIVE 36", .{ board, c[0] }));
        try t.send("go infer");
        var want: [64]u8 = undefined;
        try testing.expectEqualStrings(try std.fmt.bufPrint(&want, "info string error cannot-infer {s}\n", .{c[1]}), t.out.written());
    }
}

test "setoption EndgameHash: a new size drops the table" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    t.engine.tt.deinit(t.engine.gpa);
    t.engine.tt = .{};
    try t.engine.tt.reset(t.engine.gpa, 1 << 20);
    try t.send("setoption name EndgameHash value 256");
    try testing.expect(t.engine.tt.slots.len > 0);
    try t.send("setoption name EndgameHash value 8");
    try testing.expectEqual(0, t.engine.tt.slots.len);
    try testing.expectEqual(8, t.engine.options.hash_mb);
}

test "go infer, go sim: two-turn reads from position ... earlier" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // The opponent played 12B.JIVE; we 13E.RATLINE; then they played
    // H12.C(L)OG, or passed.
    const x = "15/14R/2P11E/2FA2HOLING2C/2UN6AI1PO/2IT4DEBT1OM/3I2ADOS3OM/3R1FLAX2NIDI/3EWE1HYENA2T/3DAW3SOYUZ1/4G8O1/1JIVE6SNUB/12UKE/13S1/15 AEILNRT/ 285/316 0 -lex NWL20 -lm 12B.JIVE 36";
    var cmd: [1200]u8 = undefined;
    try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s}", .{x}));
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    const read = "go infer budget 40 iterations 10 top 1";
    // The earlier read on its own.
    try t.clear();
    try t.send(read);
    t.engine.waitSearch();
    // The summary after `info infer `.
    const at = std.mem.indexOf(u8, t.out.written(), "info infer leaves ") orelse return error.TestUnexpectedResult;
    var alone_buf: [256]u8 = undefined;
    const alone_line = std.mem.sliceTo(t.out.written()[at + "info infer ".len ..], '\n');
    const alone = alone_buf[0..alone_line.len];
    @memcpy(alone, alone_line);

    // After their play: the read reweighted by the earlier one, which is
    // the read above.
    try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s} moves 13E.RATLINE H12.C(L)OG rack.EELRTTV earlier {s}", .{ x, x }));
    try t.clear();
    try t.send(read);
    t.engine.waitSearch();
    var plain_buf: [256]u8 = undefined;
    const plain_at = std.mem.indexOf(u8, t.out.written(), "info infer leave ") orelse return error.TestUnexpectedResult;
    const plain_line = std.mem.sliceTo(t.out.written()[plain_at..], '\n');
    const plain = plain_buf[0..plain_line.len];
    @memcpy(plain, plain_line);
    try t.clear();
    try t.send(read ++ " carry 1");
    t.engine.waitSearch();
    var out = t.out.written();
    try testing.expect(std.mem.indexOf(u8, out, "info infer leaves ") != null);
    var want: [300]u8 = undefined;
    try testing.expect(std.mem.indexOf(u8, out, try std.fmt.bufPrint(&want, "info infer read earlier {s}\n", .{alone})) != null);
    try testing.expect(std.mem.indexOf(u8, out, "info infer-carry power 1 held 0 leaves ") != null);
    const carried_at = std.mem.indexOf(u8, out, "info infer leave ") orelse return error.TestUnexpectedResult;
    try testing.expect(!std.mem.eql(u8, std.mem.sliceTo(out[carried_at..], '\n'), plain));
    // The queries answer from it.
    try t.clear();
    try t.send("result leavetiles");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info infer leavetile ") != null);
    // Too few tiles in the bag for `carrybag`: the read alone.
    try t.clear();
    try t.send(read ++ " carry 1 carrybag 50");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info infer-carry ") == null);

    // After a pass: nothing to read, but the earlier read held over.
    try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s} moves 13E.RATLINE pass rack.EELRTTV earlier {s}", .{ x, x }));
    try t.clear();
    try t.send(read);
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "cannot-infer move-not-supported") != null);
    try t.clear();
    try t.send(read ++ " carry 1");
    t.engine.waitSearch();
    out = t.out.written();
    try testing.expect(std.mem.indexOf(u8, out, "info infer-carry power 1 held 1 leaves ") != null);
    try testing.expect(std.mem.indexOf(u8, out, " held 1\n") != null);
    try t.clear();
    try t.send("result leaves contains A top 1");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info infer matched ") != null);
    // A sim deals from it.
    try t.clear();
    try t.send("go sim depth 1 candidates 2 iterations 4 inferbudget 40 inferiterations 10 carry 1");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info infer-carry power 1 held 1 ") != null);

    // The earlier position must say the play it read.
    try t.clear();
    try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s} earlier {s}", .{ x, x[0..std.mem.indexOf(u8, x, " -lm").?] }));
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "earlier-without-last-move") != null);
}

test "go infer and go sim: a read given a time and no budget" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    const board = "15/14R/2P11E/2FA2HOLING2C/2UN6AI1PO/2IT4DEBT1OM/3I2ADOS3OM/3R1FLAX2NIDI/3EWE1HYENA2T/3DAW3SOYUZ1/4G8O1/1JIVE6SNUB/12UKE/13S1/15";
    var cmd: [400]u8 = undefined;
    try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s} AEILNRT/ 285/316 0 -lex NWL20 -lm 12B.JIVE 36", .{board}));
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    // A budget decides however long the time.
    try t.clear();
    try t.send("go infer budget 7 iterations 10 movetime 600000");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " sims 7 ") != null);
    // A time alone: as many as fit in it (here, not the default 200), and
    // it ends about then.
    try t.clear();
    const start = std.Io.Clock.Timestamp.now(testing.io, .awake);
    try t.send("go infer iterations 10 movetime 1500");
    t.engine.waitSearch();
    const ms = start.durationTo(std.Io.Clock.Timestamp.now(testing.io, .awake)).raw.toMilliseconds();
    const out = t.out.written();
    const at = std.mem.indexOf(u8, out, " sims ") orelse return error.TestUnexpectedResult;
    const sims = try std.fmt.parseInt(u32, std.mem.sliceTo(out[at + 6 ..], ' '), 10);
    try testing.expect(sims > 0 and sims != 200);
    try testing.expect(ms < 1500 + 1000);
    // In a sim, `infertime` alone reads first.
    try t.clear();
    try t.send("go sim depth 1 candidates 2 iterations 2 infertime 1000 inferiterations 10");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info infer leaves ") != null);
    // `inferbudget 0`: no read, whatever else asks for one.
    for ([_][]const u8{ "inferbudget 0", "useinference inferbudget 0", "inferbudget 0 infertime 1000" }) |args| {
        try t.clear();
        var buf: [128]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&buf, "go sim depth 1 candidates 2 iterations 2 {s}", .{args}));
        t.engine.waitSearch();
        const w = t.out.written();
        try testing.expect(std.mem.indexOf(u8, w, "bestmove ") != null);
        try testing.expect(std.mem.indexOf(u8, w, "info infer") == null);
    }
}

test "go sim lastread: a sim deals from the read already made" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    const board = "15/14R/2P11E/2FA2HOLING2C/2UN6AI1PO/2IT4DEBT1OM/3I2ADOS3OM/3R1FLAX2NIDI/3EWE1HYENA2T/3DAW3SOYUZ1/4G8O1/1JIVE6SNUB/12UKE/13S1/15";
    var cmd: [400]u8 = undefined;
    const position = try std.fmt.bufPrint(&cmd, "position cgp {s} AEILNRT/ 285/316 0 -lex NWL20 -lm 12B.JIVE 36", .{board});
    try t.send(position);
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    // Nothing read yet.
    try t.clear();
    try t.send("go sim depth 1 candidates 2 iterations 2 lastread");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error no-read") != null);

    // A read not kept isn't dealt from.
    try t.send("go infer budget 20 iterations 10");
    t.engine.waitSearch();
    try t.send("go gen top 1");
    t.engine.waitSearch();
    try testing.expect(t.engine.last_read == null);
    try t.clear();
    try t.send("go sim depth 1 candidates 2 iterations 2 lastread");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error no-read") != null);

    try t.clear();
    try t.send("go infer budget 20 iterations 10 keep 1");
    t.engine.waitSearch();
    const out = t.out.written();
    const at = std.mem.indexOf(u8, out, "info infer leaves ") orelse return error.TestUnexpectedResult;
    var summary_buf: [256]u8 = undefined;
    const summary = summary_buf[0 .. std.mem.indexOfScalarPos(u8, out, at, '\n').? - at];
    @memcpy(summary, out[at..][0..summary.len]);
    // Another search, and the position again (as an app sends it before
    // each search), keep it.
    try t.send("go gen top 3");
    t.engine.waitSearch();
    try t.send(position);
    try t.clear();
    try t.send("go sim depth 1 candidates 2 iterations 2 lastread");
    t.engine.waitSearch();
    // The read's own summary line, not a new read's.
    const sim_out = t.out.written();
    try testing.expect(std.mem.indexOf(u8, sim_out, summary) != null);
    try testing.expectEqual(1, std.mem.count(u8, sim_out, "info infer leaves "));
    try testing.expect(std.mem.indexOf(u8, sim_out, "bestmove ") != null);
    // The sim answers for the read now.
    try t.clear();
    try t.send("result leaves top 1");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info infer leave ") != null);
    // A read is dealt from once.
    try t.clear();
    try t.send("go sim depth 1 candidates 2 iterations 2 lastread");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error no-read") != null);

    // At most one read kept: a new `go infer` lets the last one go, kept
    // or not.
    try t.send("go infer budget 20 iterations 10 keep 1");
    t.engine.waitSearch();
    try t.send("go infer budget 20 iterations 10 keep 1");
    t.engine.waitSearch();
    const kept = t.engine.last_read;
    try testing.expect(kept != null and kept == t.engine.finished);
    try t.send("go infer budget 20 iterations 10");
    t.engine.waitSearch();
    try testing.expect(t.engine.last_read == null);
    // A refused one too.
    try t.send("go infer budget 20 iterations 10 keep 1");
    t.engine.waitSearch();
    try t.send("go infer budget 0 keep 1");
    try testing.expect(t.engine.last_read == null);

    // A read of another position isn't dealt from.
    try t.send("go infer budget 20 iterations 10 keep 1");
    t.engine.waitSearch();
    try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s} AEILNRT/ 285/317 0 -lex NWL20 -lm 12B.JIVE 36", .{board}));
    try t.clear();
    try t.send("go sim depth 1 candidates 2 iterations 2 lastread");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error no-read other-position") != null);
    // And a new game drops it.
    try t.send(position);
    try t.send("go infer budget 20 iterations 10 keep 1");
    t.engine.waitSearch();
    try t.send("go gen top 1");
    t.engine.waitSearch();
    try testing.expect(t.engine.last_read != null);
    try t.send("siunewgame");
    try testing.expect(t.engine.last_read == null);
    try t.send(position);
    try t.clear();
    try t.send("go sim depth 1 candidates 2 iterations 2 lastread");
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info string error no-read") != null);
}

test "go infer: a phony's tiles stay known until played" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // They phony BAILI (taken back: five of their tiles now known, from
    // the phony alone), we pass, they play BI: they still hold A, I and L,
    // and every leave the read weighs holds them, the read only over its
    // two other tiles.
    const empty = "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15";
    var cmd: [400]u8 = undefined;
    try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s} / 0/0 0 -lex NWL23 moves phony.8D.BAILI pass 8G.BI", .{empty}));
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("go infer budget 30 iterations 20");
    t.engine.waitSearch();
    std.debug.print("\nafter phony.8D.BAILI pass 8G.BI:\n{s}", .{summaryLine(t.out.written())});
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " kept 5 ") != null);
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " known 3 ") != null);
    try expectLeaveTiles(&t, &.{ .{ 'A', 1 }, .{ 'I', 1 }, .{ 'L', 1 } });

    // We pass again, they play LI over the B (LIB): only the A is still
    // known, and every leave holds it.
    try t.clear();
    try t.send(try std.fmt.bufPrint(&cmd, "position cgp {s} / 0/0 0 -lex NWL23 moves phony.8D.BAILI pass 8G.BI pass G6.LI(B)", .{empty}));
    try t.send("go infer budget 30 iterations 20");
    t.engine.waitSearch();
    std.debug.print("after phony.8D.BAILI pass 8G.BI pass G6.LI(B):\n{s}", .{summaryLine(t.out.written())});
    try testing.expect(std.mem.indexOf(u8, t.out.written(), " known 1 ") != null);
    try expectLeaveTiles(&t, &.{.{ 'A', 1 }});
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
    const testdata = @import("testing/testdata.zig");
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
                    if (ml != 0) shown.add(if (tiles.isBlanked(ml)) 0 else ml);
                }
                for (0..ld.size) |i| {
                    while (k.counts[i] < shown.counts[i]) k.add(@intCast(i));
                }
                phonies += 1;
            } else switch (m.kind) {
                .play => for (m.tileSlice()) |ml| {
                    if (ml == 0) continue;
                    const tile: tiles.MachineLetter = if (tiles.isBlanked(ml)) 0 else ml;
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

/// The read's summary line in `out`, with its newline.
fn summaryLine(out: []const u8) []const u8 {
    const at = std.mem.indexOf(u8, out, "info infer leaves ") orelse return "";
    const end = std.mem.indexOfScalarPos(u8, out, at, '\n') orelse out.len;
    return out[at..@min(out.len, end + 1)];
}

/// Prints `result leavetiles` and checks that each tile `want` names is
/// kept at least as often as it says.
fn expectLeaveTiles(t: *TestEngine, want: []const struct { u8, f64 }) !void {
    try t.clear();
    try t.send("result leavetiles");
    const out = t.out.written();
    std.debug.print("{s}", .{out});
    for (want) |w| {
        var key: [32]u8 = undefined;
        const k = try std.fmt.bufPrint(&key, "leavetile {c} prob ", .{w[0]});
        const at = std.mem.indexOf(u8, out, k) orelse return error.TestUnexpectedResult;
        const prob = try std.fmt.parseFloat(f64, std.mem.sliceTo(out[at + k.len ..], ' '));
        try testing.expect(prob >= w[1] - 1e-9);
    }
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

test "the move actually played: a vertical opening, a pass, a phony" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // The engine lists openings across only, by symmetry; a pass only when
    // there is nothing else; and no phony. Each is still the move played.
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEFOOTX/ 0/0 0 -lex CSW24");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("go gen also H8.AFOOT pass 8H.FOXTOEA");
    // AFOOT down from the centre scores as AFOOT across from it would.
    for ([_][]const u8{ "info gen move H8.AFOOT score 18 ", "info gen move pass score 0 ", "info gen move 8H.FOXTOEA score 86 " }) |want|
        try testing.expect(std.mem.indexOf(u8, t.out.written(), want) != null);
    // Simmed with the engine's own.
    try t.clear();
    try t.send("go sim candidates 2 iterations 4 depth 1 seed 1 also H8.AFOOT pass 8H.FOXTOEA");
    t.engine.waitSearch();
    for ([_][]const u8{ "info sim move H8.AFOOT ", "info sim move pass ", "info sim move 8H.FOXTOEA " }) |want|
        try testing.expect(std.mem.indexOf(u8, t.out.written(), want) != null);
    // Not placeable: off the centre, tiles not on the rack.
    try t.clear();
    try t.send("go gen also 9H.AFOOT");
    try t.send("go gen also H8.ZOOT");
    for ([_][]const u8{ "info string error bad-move 9H.AFOOT\n", "info string error bad-move H8.ZOOT\n" }) |want|
        try testing.expect(std.mem.indexOf(u8, t.out.written(), want) != null);
}

test "WordSmog: best plays, a given play checked, sims only" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/6CAT6/15/15/15/15/15/15/15 AEIRST?/ 0/0 0 -lex NWL23 -var wordsmog");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try testing.expectEqualStrings("", t.out.written());
    // The best: AEIRST with the blank as B, through CAT.
    try t.send("go gen top 2");
    var lines = t.lines();
    try testing.expectEqualStrings("info gen move 8A.AEIRST(CAT)b score 86 eq 86 leave -", TestEngine.nextLine(&lines));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info gen move 8A."));
    try testing.expectEqualStrings("bestmove 8A.AEIRST(CAT)b", TestEngine.nextLine(&lines));

    // A play outside the best hundred, taken on its own (CITS's tiles);
    // one whose tiles aren't on the rack, refused.
    try t.clear();
    try t.send("go sim candidates 1 iterations 4 depth 1 seed 1 also G8.(C)ITS");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info sim move G8.(C)ITS score 7 ") != null);
    try t.clear();
    try t.send("go sim candidates 1 iterations 4 also G8.(C)ZZ");
    try testing.expectEqualStrings("info string error bad-move G8.(C)ZZ\n", t.out.written());

    // No endgame or pre-endgame search: go auto sims.
    try t.clear();
    try t.send("go peg");
    try testing.expectEqualStrings("info string error unsupported-variant wordsmog\n", t.out.written());
    try t.clear();
    try t.send("position cgp 6QAT6/7RECANteR/2P11E/2FA2HOLING2C/2UN6AI1PO/2IT4DEBT1OM/3I2ADOS3OM/3R1FLAX2NIDI/3EWE1HYENA2T/1E1DAW3SOYUZ1/1E2G8O1/1JIVER5SNUB/1I3E6UKE/1T3E7S1/5L9 AIL/ 391/381 0 -lex NWL23 -var wordsmog");
    try t.send("go endgame");
    try testing.expectEqualStrings("info string error unsupported-variant wordsmog\n", t.out.written());
    try t.clear();
    try t.send("go auto movetime 2000");
    t.engine.waitSearch();
    lines = t.lines();
    try testing.expectEqualStrings("info string mode sim", TestEngine.nextLine(&lines));
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "\nbestmove ") != null);
}

test "go infer runs in the background: a read, stop and movetime" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // The opponent opened with ZA: what did they keep?
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 -lex NWL20 moves 8H.ZA");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.send("go infer budget 20 top 3");
    t.engine.waitSearch();
    var lines = t.lines();
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info infer leaves "));
    for (0..3) |_| try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info infer leave "));
    try testing.expectEqualStrings("bestmove none", TestEngine.nextLine(&lines));

    // The whole budget takes seconds: stop, and a time limit, end it.
    try t.clear();
    try t.send("go infer");
    try testing.expect(t.engine.search != null);
    try t.send("isready");
    try t.send("stop");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "readyok\n") != null);
    // Stopped short, the read is from what was measured.
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info infer status stopped\ninfo infer leaves ") != null);
    try testing.expect(std.mem.endsWith(u8, t.out.written(), "bestmove none\n"));
    try t.clear();
    try t.send("go infer movetime 100");
    t.engine.waitSearch();
    try testing.expect(std.mem.indexOf(u8, t.out.written(), "info infer status movetime\ninfo infer leaves ") != null);
    try testing.expect(std.mem.endsWith(u8, t.out.written(), "bestmove none\n"));

    // Nothing to read: refused.
    try t.clear();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 -lex NWL20");
    try t.send("go infer");
    try testing.expectEqualStrings("info string error cannot-infer no-last-move\n", t.out.written());
}

test "a sim's read: its temperature pinned or capped, a mini-sim's iterations" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 /AEINRST 0/0 0 -lex NWL20 moves 8H.ZA");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    const cases = [_]struct { args: []const u8, tau: []const u8 }{
        // By the bag (93 tiles), its schedule's 0.021...
        .{ .args = "", .tau = " tau 0.021" },
        .{ .args = " infertau 0.3 infertaucap 0", .tau = " tau 0.3 " },
        .{ .args = " infertau 0.3", .tau = " tau 0.1 " },
        .{ .args = " infertaucap 0.01 inferiterations 20", .tau = " tau 0.01 " },
    };
    for (cases) |c| {
        try t.clear();
        var buf: [160]u8 = undefined;
        try t.send(try std.fmt.bufPrint(&buf, "go sim inferbudget 8{s} candidates 2 iterations 4 depth 1 seed 1", .{c.args}));
        t.engine.waitSearch();
        const w = t.out.written();
        const at = std.mem.indexOf(u8, w, "info infer leaves ") orelse return error.TestUnexpectedResult;
        const line = w[at .. std.mem.indexOfScalarPos(u8, w, at, '\n') orelse w.len];
        if (std.mem.indexOf(u8, line, c.tau) == null) {
            std.debug.print("{s}: {s}\n", .{ c.args, line });
            return error.TestUnexpectedResult;
        }
    }
    try t.clear();
    try t.send("go sim inferbudget 8 infertau -1");
    try t.send("autoplayer 1 A auto inferbudget 8 inferiterations 0");
    try t.send("autoplayer 1 A auto inferbudget 8 infertau 0.05 infertaucap 0.2 inferiterations 50");
    // Two-turn reads: a power and the least bag.
    try t.send("autoplayer 1 A auto inferbudget 8 carry 0.5 carrybag 20");
    try t.send("autoplayer 1 A auto carry -1");
    try t.send("autoplayer 1 A auto carrybag x");
    var lines = t.lines();
    try testing.expectEqualStrings("info string error bad-go infertau", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplayer inferiterations", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplayer carry", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info string error bad-autoplayer carrybag", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("", TestEngine.nextLine(&lines));
}

test "result leave, leaves and leavetiles: a read's leaves after it" {
    var t: TestEngine = undefined;
    try t.init();
    defer t.deinit();
    // Nothing read yet.
    try t.send("result leavetiles");
    try testing.expectEqualStrings("info string error no-result\nresultok\n", t.out.written());
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 -lex NWL20 moves 8H.ZA");
    if (std.mem.indexOf(u8, t.out.written(), "data-not-found") != null) return error.SkipZigTest;
    try t.clear();
    try t.send("go infer budget 20 top 2");
    t.engine.waitSearch();
    var lines = t.lines();
    const summary = TestEngine.nextLine(&lines);
    try testing.expect(std.mem.startsWith(u8, summary, "info infer leaves "));
    try testing.expect(std.mem.indexOf(u8, summary, " bits ") != null);
    // Each leave with its rank, prior and likelihood, and where its
    // weight came from.
    const first = try testing.allocator.dupe(u8, TestEngine.nextLine(&lines));
    defer testing.allocator.free(first);
    try testing.expect(std.mem.indexOf(u8, first, " weight 1 rank 1 prior ") != null);
    try testing.expect(std.mem.endsWith(u8, first, " imputed 1") or std.mem.indexOf(u8, first, " measured ") != null);
    try testing.expect(std.mem.indexOf(u8, TestEngine.nextLine(&lines), " rank 2 ") != null);
    try testing.expectEqualStrings("bestmove none", TestEngine.nextLine(&lines));
    var fields = std.mem.tokenizeScalar(u8, first, ' ');
    for (0..3) |_| _ = fields.next();
    const top_leave = fields.next().?;

    // Any leave, after the read: the top one as listed, ones they can't
    // have kept.
    try t.clear();
    var cmd: [64]u8 = undefined;
    try t.send(try std.fmt.bufPrint(&cmd, "result leave {s} ZZZZZ QQ", .{top_leave}));
    lines = t.lines();
    try testing.expectEqualStrings(first, TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info infer leave ZZZZZ excluded impossible", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("info infer leave QQ excluded impossible", TestEngine.nextLine(&lines));
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));

    // The likeliest leaves holding some tiles, and their chance.
    try t.clear();
    try t.send(try std.fmt.bufPrint(&cmd, "result leaves contains {s} top 1", .{top_leave[0..1]}));
    lines = t.lines();
    try testing.expectEqualStrings(first, TestEngine.nextLine(&lines));
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info infer matched "));
    try testing.expectEqualStrings("resultok", TestEngine.nextLine(&lines));
    try t.clear();
    try t.send("result leaves contains Z");
    try testing.expectEqualStrings("info infer matched 0 prob 0\nresultok\n", t.out.written());

    // Each tile's chance of being kept: five tiles expected in all.
    try t.clear();
    try t.send("result leavetiles");
    lines = t.lines();
    var expected: f64 = 0;
    while (lines.next()) |l| {
        if (std.mem.eql(u8, l, "resultok")) break;
        var f = std.mem.tokenizeScalar(u8, l, ' ');
        try testing.expectEqualStrings("info", f.next().?);
        try testing.expectEqualStrings("infer", f.next().?);
        try testing.expectEqualStrings("leavetile", f.next().?);
        _ = f.next();
        try testing.expectEqualStrings("prob", f.next().?);
        const prob = try std.fmt.parseFloat(f64, f.next().?);
        try testing.expect(prob > 0 and prob <= 1 + 1e-9);
        try testing.expectEqualStrings("expected", f.next().?);
        expected += try std.fmt.parseFloat(f64, f.next().?);
    }
    try testing.expectApproxEqAbs(5, expected, 1e-9);

    // Bad tiles, and a sim's results asked of a read.
    try t.clear();
    try t.send("result leave A1");
    try t.send("result heatmap 8H.ZA 1");
    try testing.expectEqualStrings("info string error bad-tiles A1\nresultok\ninfo string error no-result\nresultok\n", t.out.written());

    // A sim's own read answers the same queries; a sim without one doesn't.
    try t.clear();
    try t.send("position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 /AEINRST 0/0 0 -lex NWL20 moves 8H.ZA");
    try t.send("go sim inferbudget 10 candidates 2 iterations 4 depth 1 seed 1");
    t.engine.waitSearch();
    try t.clear();
    try t.send("result leaves top 1");
    lines = t.lines();
    try testing.expect(std.mem.indexOf(u8, TestEngine.nextLine(&lines), " rank 1 prior ") != null);
    try testing.expect(std.mem.startsWith(u8, TestEngine.nextLine(&lines), "info infer matched "));
    try t.clear();
    try t.send("go sim candidates 2 iterations 4 depth 1 seed 1");
    t.engine.waitSearch();
    try t.clear();
    try t.send("result leavetiles");
    try testing.expectEqualStrings("info string error no-result\nresultok\n", t.out.written());
}
