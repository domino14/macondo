//! OMGNums self-play (omgnums/RULES.md): many games between two copies of
//! the bot, on every core, and what they add up to; or one game's record.
//!
//!     zig build omgnums -Doptimize=ReleaseFast -- games <n> [options]
//!     zig build omgnums -Doptimize=ReleaseFast -- show <seed>
//!
//! `games` plays the games of seeds `first` to `first + n - 1`, so a run is
//! repeatable and two runs with the same seeds deal the same first racks.
//! Options: `-seed <first>` (default 1), `-threads <t>` (default: every
//! core), `-games <file>` (a row per game, tab-separated, in seed order),
//! and the bots, `-a <bot>` and `-b <bot>`: `name=value,...` of the
//! exchange `margin` and the leave's weights (`autoplay.Bot.parse`). With
//! `-a` alone A plays itself; with `-b` each seed is played twice, A first
//! then B first, and A's win rate comes with an interval from the pairs.
//! `show` prints a game's turns and board, which omgnums/tools/board_svg.py
//! draws; `-a` and `-b` there name P1 and P2.
//!
//!     zig build omgnums -Doptimize=ReleaseFast -- census <seed> [-fill <tiles>] [-blanks <b>] [-tiles <t>] [-seconds <s>]
//!
//! times a census's play scores (omgnums/HANDOFF.md) on the board of game
//! `seed` once it has `fill` tiles (default 20), from a pool of the bag's
//! tiles with at most `b` blanks (default 0): every play, line by line,
//! until `s` seconds have passed (default 60) after the line in progress.
//!
//!     zig build omgnums -Doptimize=ReleaseFast -- leaves <recipe> -o <file> [options]
//!
//! makes leaves by census, sampling racks (omgnums/DESIGN.md): the recipe
//! gives each generation's boards, `KxN` for K generations of N (`4x256`,
//! `2x256,1024`). Each generation goes to `<file>_gen_<n>`, the last to
//! `<file>` too. Options: `-racks <n>` a board (default 2000), `-seed`,
//! `-threads`, `-from <file>` (leaves to start from; default the
//! heuristic), `-fill <tiles>` (boards stop at 0 to this many tiles on
//! them, default 60), `-min <n>` (a leave dealt fewer times keeps its
//! previous value, default 20). A bot plays by a file's leaves with
//! `leaves=<file>`; `leave <file> <tiles>...` looks leaves up (`-` for
//! the heuristic's).
//!
//!     zig build omgnums -Doptimize=ReleaseFast -- fit <file> -o <out> [-ridge <r>] [-hold <n>]
//!
//! fits a model to a leaves file's valued leaves (`omgnums.fit`), checks
//! it on every n-th leave held out (default 10, 0 for none), then fits
//! it to all of them and writes the file with every unvalued leave given
//! the model's value to `<out>`, and the model's weights to
//! `<out>.model` (tab-separated, in points).
//!
//!     zig build omgnums -Doptimize=ReleaseFast -- klv <file> -o <out.klv2>
//!
//! writes a leaves file's leaves as KLV2, the engine's leave format
//! (`omgnums.klv`): every leave of 1 to 7 tiles the bag can deal.
//!
//!     zig build omgnums -Doptimize=ReleaseFast -- check <games> [-leaves <file>] [-seed <first>] [-threads <t>] [-blanks <b>]
//!
//! checks the best-first search on the positions of self-play games (the
//! bot plays by `-leaves`, a leaves file, or the heuristic): at each turn
//! the best play's equity must be the best of every play's, by the same
//! leave. With `-blanks`, each position is also checked with the rack's
//! first tiles made blanks, up to `b` of them (at most 4). It prints the
//! positions checked and mismatches by blanks on the rack, and the time
//! each search took.

const std = @import("std");
const Io = std.Io;
const macondo = @import("macondo");
const autoplay = macondo.omgnums.autoplay;

const usage =
    \\usage: macondo-zig-omgnums games <n> [-seed <first>] [-threads <t>] [-games <file>] [-a <bot>] [-b <bot>]
    \\       macondo-zig-omgnums show <seed> [-a <bot>] [-b <bot>]
    \\       macondo-zig-omgnums census <seed> [-fill <tiles>] [-blanks <b>] [-tiles <t>] [-seconds <s>]
    \\       macondo-zig-omgnums leaves <recipe> -o <file> [-racks <n>] [-seed <s>] [-threads <t>] [-from <file>] [-fill <tiles>] [-min <n>]
    \\       macondo-zig-omgnums leave <file>|- <tiles>...
    \\       macondo-zig-omgnums fit <file> -o <out> [-ridge <r>] [-hold <n>]
    \\       macondo-zig-omgnums klv <file> -o <out.klv2>
    \\       macondo-zig-omgnums check <games> [-leaves <file>] [-seed <first>] [-threads <t>] [-blanks <b>]
    \\  a bot spec's leaves=<file> plays by a leaves file
    \\  <bot>: name=value,... of margin and leave.Weights' fields, e.g. margin=10,blank=10
    \\
;

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var out_buf: [4096]u8 = undefined;
    var out: Io.File.Writer = .init(.stdout(), io, &out_buf);
    const w = &out.interface;
    defer w.flush() catch {};
    if (args.len < 3) return fail(io, usage);
    if (std.mem.eql(u8, args[1], "census")) return census(io, gpa, args, w);
    if (std.mem.eql(u8, args[1], "leaves")) return leaves(io, gpa, args, w);
    if (std.mem.eql(u8, args[1], "leave")) return lookUp(io, gpa, args, w);
    if (std.mem.eql(u8, args[1], "fit")) return fitLeaves(io, gpa, args, w);
    if (std.mem.eql(u8, args[1], "klv")) return writeKlv(io, gpa, args, w);
    if (std.mem.eql(u8, args[1], "check")) return checkBest(io, gpa, args, w);
    const show = std.mem.eql(u8, args[1], "show");
    if (!show and !std.mem.eql(u8, args[1], "games")) return fail(io, usage);
    var run: Run = .{
        .io = io,
        .gpa = gpa,
        .games = std.fmt.parseInt(u64, args[2], 10) catch return fail(io, usage),
        .threads = std.Thread.getCpuCount() catch 1,
    };
    var rows_path: ?[]const u8 = null;
    var b_spec: ?[]const u8 = null;
    var i: usize = 3;
    while (i < args.len) : (i += 2) {
        if (i + 1 == args.len) return fail(io, usage);
        const opt, const val = .{ args[i], args[i + 1] };
        if (std.mem.eql(u8, opt, "-seed")) {
            run.first = std.fmt.parseInt(u64, val, 10) catch return fail(io, usage);
        } else if (std.mem.eql(u8, opt, "-threads")) {
            run.threads = @max(1, std.fmt.parseInt(usize, val, 10) catch return fail(io, usage));
        } else if (std.mem.eql(u8, opt, "-games")) {
            rows_path = val;
        } else if (std.mem.eql(u8, opt, "-a")) {
            run.bots[0] = autoplay.Bot.parse(val) catch return fail(io, usage);
        } else if (std.mem.eql(u8, opt, "-b")) {
            run.bots[1] = autoplay.Bot.parse(val) catch return fail(io, usage);
            b_spec = val;
        } else return fail(io, usage);
    }
    if (!show) {
        if (b_spec == null) run.bots[1] = run.bots[0] else run.match = true;
    }
    var tables: [2]?macondo.omgnums.leave.Table = .{ null, null };
    defer for (&tables) |*t| if (t.*) |*tab| tab.deinit(gpa);
    for (&run.bots, &tables) |*bot, *t| {
        if (bot.leaves_file.len == 0) continue;
        t.* = try readLeaves(io, gpa, bot.leaves_file, bot.weights);
        bot.table = &t.*.?;
    }
    if (show) {
        var g: autoplay.Game = try .playBots(gpa, run.games, run.bots);
        defer g.deinit();
        try w.print("Seed {d}\n\n", .{run.games});
        return g.write(w);
    }
    run.rows = try gpa.alloc(Row, if (run.match) 2 * run.games else run.games);
    defer gpa.free(run.rows);

    const start = Io.Timestamp.now(io, .awake);
    var group: Io.Group = .init;
    for (1..@min(run.threads, run.games)) |_| group.concurrent(io, Run.worker, .{&run}) catch break;
    Run.worker(&run);
    group.await(io) catch {};
    if (run.err) |err| return err;
    const wall_ns = start.durationTo(Io.Timestamp.now(io, .awake)).nanoseconds;

    try w.print("Seeds {d} to {d}, {d} threads, {d:.1} s\n", .{
        run.first, run.first + run.games -| 1, run.threads, @as(f64, @floatFromInt(wall_ns)) / 1e9,
    });
    try writeBot(w, "A", &run.bots[0]);
    if (run.match) {
        try writeBot(w, "B", &run.bots[1]);
        try w.writeAll("\n");
        try run.result.write(w);
    } else try run.summary.write(w);
    if (rows_path) |path| try writeRows(io, path, run.rows);
}

fn census(io: Io, gpa: std.mem.Allocator, args: []const [:0]const u8, w: *Io.Writer) !void {
    const cen = macondo.omgnums.census;
    const seed = std.fmt.parseInt(u64, args[2], 10) catch return fail(io, usage);
    var fill: usize = 20;
    var blanks: u8 = 0;
    var seconds: f64 = 60;
    var max_placed: u8 = macondo.omgnums.tiles.rack_size;
    var i: usize = 3;
    while (i + 1 < args.len) : (i += 2) {
        const opt, const val = .{ args[i], args[i + 1] };
        if (std.mem.eql(u8, opt, "-fill")) {
            fill = std.fmt.parseInt(usize, val, 10) catch return fail(io, usage);
        } else if (std.mem.eql(u8, opt, "-blanks")) {
            blanks = std.fmt.parseInt(u8, val, 10) catch return fail(io, usage);
        } else if (std.mem.eql(u8, opt, "-tiles")) {
            max_placed = std.fmt.parseInt(u8, val, 10) catch return fail(io, usage);
        } else if (std.mem.eql(u8, opt, "-seconds")) {
            seconds = std.fmt.parseFloat(f64, val) catch return fail(io, usage);
        } else return fail(io, usage);
    }
    if (i != args.len) return fail(io, usage);
    var g: autoplay.Game = try .play(gpa, seed);
    defer g.deinit();
    const board = cen.boardAt(&g, fill);
    var s: cen.PlayScores = .{ .gpa = gpa, .pool = cen.pool(blanks), .max_placed = max_placed };
    defer s.deinit();
    try w.print("Seed {d}, {d} tiles on the board, at most {d} blanks, plays of at most {d} tiles\n", .{ seed, cen.tilesOn(&board), blanks, max_placed });
    try w.writeAll("line\tplays\ttile sets\tseconds\n");
    try w.flush();
    const start = Io.Timestamp.now(io, .awake);
    var lines: usize = 0;
    var elapsed: f64 = 0;
    done: for ([_]macondo.omgnums.move.Dir{ .across, .down }) |d| {
        for (0..macondo.omgnums.layout.dim) |ln| {
            const t0 = Io.Timestamp.now(io, .awake);
            try s.addLine(&board, d, ln);
            const now = Io.Timestamp.now(io, .awake);
            lines += 1;
            elapsed = @as(f64, @floatFromInt(start.durationTo(now).nanoseconds)) / 1e9;
            try w.print("{s}{d}\t{d}\t{d}\t{d:.2}\n", .{
                if (d == .across) "row " else "col ",                          ln + 1, s.plays, s.best.count(),
                @as(f64, @floatFromInt(t0.durationTo(now).nanoseconds)) / 1e9,
            });
            try w.flush();
            if (elapsed > seconds) break :done;
        }
    }
    try w.print("{d} of 30 lines in {d:.1} s: {d} plays, {d} tile sets\n", .{ lines, elapsed, s.plays, s.best.count() });
}

/// A leaves file: "OMGLEAV2", the number of values (u32), then each
/// leave's value by rank (i32, thousandths of a point), little-endian.
/// "OMGLEAV1" files hold whole points.
const leaves_magic = "OMGLEAV2";
const leaves_magic_points = "OMGLEAV1";

fn writeLeaves(io: Io, path: []const u8, t: *const macondo.omgnums.leave.Table) !void {
    const file = try Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var buf: [1 << 16]u8 = undefined;
    var fw = file.writer(io, &buf);
    const fwi = &fw.interface;
    try fwi.writeAll(leaves_magic);
    try fwi.writeInt(u32, @intCast(t.values.len), .little);
    for (t.values) |v| try fwi.writeInt(i32, v, .little);
    try fwi.flush();
}

fn readLeaves(io: Io, gpa: std.mem.Allocator, path: []const u8, fallback: macondo.omgnums.leave.Weights) !macondo.omgnums.leave.Table {
    const lv = macondo.omgnums.leave;
    const bytes = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
    defer gpa.free(bytes);
    const head = leaves_magic.len + 4;
    if (bytes.len < head) return error.NotALeavesFile;
    const magic = bytes[0..leaves_magic.len];
    const in_points = std.mem.eql(u8, magic, leaves_magic_points);
    if (!in_points and !std.mem.eql(u8, magic, leaves_magic)) return error.NotALeavesFile;
    const n = std.mem.readInt(u32, bytes[leaves_magic.len..][0..4], .little);
    if (n != lv.lattice_size or bytes.len != head + 4 * @as(usize, n)) return error.NotALeavesFile;
    var t: lv.Table = try .init(gpa);
    t.fallback = fallback;
    for (t.values, 0..) |*v, i| {
        v.* = std.mem.readInt(i32, bytes[head + 4 * i ..][0..4], .little);
        if (in_points and v.* != lv.Table.unvalued) v.* *= lv.scale;
    }
    return t;
}

const LeavesProgress = struct {
    io: Io,
    gen: usize,
    step: u64,

    fn f(ctx: *anyopaque, done: u64, total: u64) void {
        const p: *LeavesProgress = @ptrCast(@alignCast(ctx));
        if (done % p.step != 0 and done != total) return;
        var buf: [128]u8 = undefined;
        var ew: Io.File.Writer = .init(.stderr(), p.io, &buf);
        ew.interface.print("generation {d}: {d} of {d} boards\n", .{ p.gen, done, total }) catch return;
        ew.interface.flush() catch {};
    }
};

/// Thousandths of a point as points.
fn points(v: i32) f64 {
    return @as(f64, @floatFromInt(v)) / @as(f64, @floatFromInt(macondo.omgnums.leave.scale));
}

fn lookUp(io: Io, gpa: std.mem.Allocator, args: []const [:0]const u8, w: *Io.Writer) !void {
    const lv = macondo.omgnums.leave;
    if (std.mem.endsWith(u8, args[2], ".klv2")) return lookUpKlv(io, gpa, args, w);
    var t: lv.Table = if (std.mem.eql(u8, args[2], "-")) try .init(gpa) else try readLeaves(io, gpa, args[2], .{});
    defer t.deinit(gpa);
    for (args[3..]) |text| {
        const r = macondo.omgnums.tiles.parseRack(text) catch return fail(io, usage);
        const valued = if (lv.rank(&r)) |i| t.values[i] != lv.Table.unvalued else false;
        try w.print("{s}\t{d:.3}{s}\n", .{ text, points(t.value(&r)), if (valued) "" else "\t(heuristic)" });
    }
}

fn fitLeaves(io: Io, gpa: std.mem.Allocator, args: []const [:0]const u8, w: *Io.Writer) !void {
    const lv = macondo.omgnums.leave;
    const fit = macondo.omgnums.fit;
    const tiles = macondo.omgnums.tiles;
    var opts: fit.Options = .{ .hold_out = 10 };
    var out: ?[]const u8 = null;
    var i: usize = 3;
    while (i + 1 < args.len) : (i += 2) {
        const opt, const val = .{ args[i], args[i + 1] };
        if (std.mem.eql(u8, opt, "-o")) {
            out = val;
        } else if (std.mem.eql(u8, opt, "-ridge")) {
            opts.ridge = std.fmt.parseFloat(f64, val) catch return fail(io, usage);
        } else if (std.mem.eql(u8, opt, "-hold")) {
            opts.hold_out = std.fmt.parseInt(u32, val, 10) catch return fail(io, usage);
        } else return fail(io, usage);
    }
    if (i != args.len) return fail(io, usage);
    const path = out orelse return fail(io, usage);
    var t = try readLeaves(io, gpa, args[2], .{});
    defer t.deinit(gpa);
    try w.print("{d} leaves valued of {d}\n", .{ t.valued(), t.values.len });
    if (opts.hold_out > 0) {
        var c: fit.Check = .{};
        _ = try fit.fit(gpa, &t, opts, &c);
        try w.print("held out (every {d}th), root-mean-square error in points:\nsize\tleaves\tmodel\theuristic\n", .{opts.hold_out});
        for (1..lv.max_leave + 1) |s| try w.print("{d}\t{d}\t{d:.2}\t{d:.2}\n", .{ s, c.n[s], c.model[s], c.heuristic[s] });
        try w.flush();
    }
    const m = try fit.fit(gpa, &t, .{ .ridge = opts.ridge }, null);
    const filled = fit.fill(&t, &m);
    try writeLeaves(io, path, &t);
    var name_buf: [std.fs.max_path_bytes]u8 = undefined;
    const model_path = try std.fmt.bufPrint(&name_buf, "{s}.model", .{path});
    const file = try Io.Dir.cwd().createFile(io, model_path, .{});
    defer file.close(io);
    var buf: [1 << 16]u8 = undefined;
    var fw = file.writer(io, &buf);
    const mw = &fw.interface;
    for (1..lv.max_leave + 1) |s| try mw.print("size\t{d}\t{d:.3}\n", .{ s, m.size(s) });
    for (0..tiles.num_kinds) |k| for (1..lv.max_leave + 1) |c| {
        if (c > tiles.distribution[k]) break;
        try mw.writeAll("copies\t");
        try writeKind(mw, k);
        try mw.print("\t{d}\t{d:.3}\n", .{ c, m.copies(k, c) });
    };
    for (0..tiles.num_kinds) |a| for (a + 1..tiles.num_kinds) |b| {
        try mw.writeAll("pair\t");
        try writeKind(mw, a);
        try mw.writeAll("\t");
        try writeKind(mw, b);
        try mw.print("\t{d:.3}\n", .{m.pair(a, b)});
    };
    try mw.flush();
    try w.print("filled {d} leaves: {s}, {s}\n", .{ filled, path, model_path });
}

fn writeKlv(io: Io, gpa: std.mem.Allocator, args: []const [:0]const u8, w: *Io.Writer) !void {
    const lv = macondo.omgnums.leave;
    if (args.len != 5 or !std.mem.eql(u8, args[3], "-o")) return fail(io, usage);
    var t = try readLeaves(io, gpa, args[2], .{});
    defer t.deinit(gpa);
    const bytes = try macondo.omgnums.klv.klvBytes(gpa, &t, lv.max_leave);
    defer gpa.free(bytes);
    const file = try Io.Dir.cwd().createFile(io, args[4], .{});
    defer file.close(io);
    var buf: [1 << 16]u8 = undefined;
    var fw = file.writer(io, &buf);
    try fw.interface.writeAll(bytes);
    try fw.interface.flush();
    const nodes = std.mem.readInt(u32, bytes[0..4], .little);
    const leaves_n = std.mem.readInt(u32, bytes[4 + 4 * @as(usize, nodes) ..][0..4], .little);
    try w.print("{d} leaves, {d} nodes, {d} bytes: {s}\n", .{ leaves_n, nodes, bytes.len, args[4] });
}

/// A rack tile as `leave` reads it.
fn writeKind(w: *Io.Writer, k: usize) !void {
    const tiles = macondo.omgnums.tiles;
    switch (k) {
        tiles.blank_kind => try w.writeAll("?"),
        tiles.plus_minus => try w.writeAll("~+"),
        tiles.times_divide => try w.writeAll("~x"),
        else => try tiles.writeFace(w, @intCast(k)),
    }
}

fn lookUpKlv(io: Io, gpa: std.mem.Allocator, args: []const [:0]const u8, w: *Io.Writer) !void {
    const tiles = macondo.omgnums.tiles;
    const bytes = try Io.Dir.cwd().readFileAllocOptions(io, args[2], gpa, .unlimited, .@"4", null);
    defer gpa.free(bytes);
    var klv: macondo.kwg.Klv = try .init(gpa, bytes);
    defer klv.deinit(gpa);
    for (args[3..]) |text| {
        const r = tiles.parseRack(text) catch return fail(io, usage);
        var word: [tiles.rack_size]macondo.tiles.MachineLetter = undefined;
        var n: usize = 0;
        for (r, 0..) |c, k| for (0..c) |_| {
            if (n == word.len) return fail(io, usage);
            word[n] = @intCast(k);
            n += 1;
        };
        try w.print("{s}\t{d:.3}\n", .{ text, klv.leaveValue(word[0..n]) });
    }
}

fn leaves(io: Io, gpa: std.mem.Allocator, args: []const [:0]const u8, w: *Io.Writer) !void {
    const lv = macondo.omgnums.leave;
    const cen = macondo.omgnums.census;
    var recipe: std.ArrayList(u64) = .empty;
    defer recipe.deinit(gpa);
    var parts = std.mem.tokenizeScalar(u8, args[2], ',');
    while (parts.next()) |part| {
        var gens: u64 = 1;
        var boards_text = part;
        if (std.mem.indexOfScalar(u8, part, 'x')) |x| {
            gens = std.fmt.parseInt(u64, part[0..x], 10) catch return fail(io, usage);
            boards_text = part[x + 1 ..];
        }
        const boards = std.fmt.parseInt(u64, boards_text, 10) catch return fail(io, usage);
        if (gens == 0 or boards == 0) return fail(io, usage);
        for (0..gens) |_| try recipe.append(gpa, boards);
    }
    if (recipe.items.len == 0) return fail(io, usage);
    var opts: cen.Options = .{ .boards = 0, .threads = std.Thread.getCpuCount() catch 1 };
    var out: ?[]const u8 = null;
    var from: ?[]const u8 = null;
    var i: usize = 3;
    while (i + 1 < args.len) : (i += 2) {
        const opt, const val = .{ args[i], args[i + 1] };
        if (std.mem.eql(u8, opt, "-o")) {
            out = val;
        } else if (std.mem.eql(u8, opt, "-from")) {
            from = val;
        } else if (std.mem.eql(u8, opt, "-racks")) {
            opts.racks = std.fmt.parseInt(u32, val, 10) catch return fail(io, usage);
        } else if (std.mem.eql(u8, opt, "-seed")) {
            opts.seed = std.fmt.parseInt(u64, val, 10) catch return fail(io, usage);
        } else if (std.mem.eql(u8, opt, "-threads")) {
            opts.threads = @max(1, std.fmt.parseInt(usize, val, 10) catch return fail(io, usage));
        } else if (std.mem.eql(u8, opt, "-fill")) {
            opts.max_fill = std.fmt.parseInt(u32, val, 10) catch return fail(io, usage);
        } else if (std.mem.eql(u8, opt, "-min")) {
            opts.min_samples = std.fmt.parseInt(u32, val, 10) catch return fail(io, usage);
        } else return fail(io, usage);
    }
    if (i != args.len) return fail(io, usage);
    const path = out orelse return fail(io, usage);
    var prev: lv.Table = if (from) |f| try readLeaves(io, gpa, f, .{}) else try .init(gpa);
    defer prev.deinit(gpa);
    const seed = opts.seed;
    for (recipe.items, 1..) |boards, gen| {
        opts.boards = boards;
        // Each generation its own boards.
        opts.seed = seed +% gen *% 0x9e3779b97f4a7c15;
        var prog: LeavesProgress = .{ .io = io, .gen = gen, .step = @max(1, boards / 8) };
        var st: cen.Stats = .{};
        const t0 = Io.Timestamp.now(io, .awake);
        var next = try cen.generation(gpa, io, opts, &prev, .{ .ctx = &prog, .f = LeavesProgress.f }, null, &st);
        errdefer next.deinit(gpa);
        const secs = @as(f64, @floatFromInt(t0.durationTo(Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
        var name_buf: [std.fs.max_path_bytes]u8 = undefined;
        const name = try std.fmt.bufPrint(&name_buf, "{s}_gen_{d}", .{ path, gen });
        try writeLeaves(io, name, &next);
        try w.print("generation {d}: {d} boards, {d} racks, baseline {d:.2}, {d} leaves valued ({d} in all), {d:.1} s: {s}\n", .{
            gen, boards, st.racks, st.baseline / 1000, st.valued, next.valued(), secs, name,
        });
        try w.flush();
        prev.deinit(gpa);
        prev = next;
    }
    try writeLeaves(io, path, &prev);
    try w.print("wrote {s}\n", .{path});
}

fn fail(io: Io, msg: []const u8) !void {
    var buf: [256]u8 = undefined;
    var ew: Io.File.Writer = .init(.stderr(), io, &buf);
    try ew.interface.writeAll(msg);
    try ew.interface.flush();
    std.process.exit(2);
}

/// A bot's settings that differ from the default's.
fn writeBot(w: *Io.Writer, name: []const u8, b: *const autoplay.Bot) !void {
    try w.print("{s}:", .{name});
    const d: autoplay.Bot = .{};
    var any = false;
    if (b.leaves_file.len > 0) {
        try w.print(" leaves={s}", .{b.leaves_file});
        any = true;
    }
    if (b.margin != d.margin) {
        try w.print(" margin={d}", .{b.margin});
        any = true;
    }
    inline for (@typeInfo(@TypeOf(b.weights)).@"struct".field_names) |f| {
        if (@field(b.weights, f) != @field(d.weights, f)) {
            try w.print(" {s}={d}", .{ f, @field(b.weights, f) });
            any = true;
        }
    }
    try w.writeAll(if (any) "\n" else " the default\n");
}

/// One game, for the `-games` file.
const Row = struct {
    seed: u64,
    /// Which bot played first, in a match.
    first: u8 = 'A',
    scores: [2]i32,
    ended: @FieldType(autoplay.Game, "ended"),
    turns: u64,
    plays: u64,
    exchanges: u64,
    passes: u64,
    bingos: u64,
    ns: u64,
};

const Run = struct {
    io: Io,
    gpa: std.mem.Allocator,
    first: u64 = 1,
    games: u64,
    threads: usize,
    rows: []Row = &.{},
    bots: [2]autoplay.Bot = .{ .{}, .{} },
    /// A against B, each seed both ways.
    match: bool = false,
    result: autoplay.Match = .{},
    next: std.atomic.Value(u64) = .init(0),
    played: std.atomic.Value(u64) = .init(0),
    mutex: Io.Mutex = .init,
    summary: autoplay.Summary = .{},
    err: ?anyerror = null,

    fn worker(r: *Run) void {
        r.work() catch |err| {
            r.mutex.lockUncancelable(r.io);
            defer r.mutex.unlock(r.io);
            if (r.err == null) r.err = err;
            r.next.store(r.games, .monotonic);
        };
    }

    fn work(r: *Run) !void {
        var mine: autoplay.Summary = .{};
        var match: autoplay.Match = .{};
        defer {
            r.mutex.lockUncancelable(r.io);
            defer r.mutex.unlock(r.io);
            r.summary.merge(&mine);
            r.result.merge(&match);
        }
        while (true) {
            const i = r.next.fetchAdd(1, .monotonic);
            if (i >= r.games) return;
            const seed = r.first + i;
            if (!r.match) {
                var g = try r.game(seed, r.bots, &r.rows[i]);
                defer g.deinit();
                mine.add(&g);
                mine.ns += r.rows[i].ns;
            } else {
                var first = try r.game(seed, r.bots, &r.rows[2 * i]);
                defer first.deinit();
                var second = try r.game(seed, .{ r.bots[1], r.bots[0] }, &r.rows[2 * i + 1]);
                defer second.deinit();
                r.rows[2 * i + 1].first = 'B';
                match.addPair(&first, &second);
                // Each bot's time is the time of the games it was in.
                const ns = r.rows[2 * i].ns + r.rows[2 * i + 1].ns;
                match.a.ns += ns;
                match.b.ns += ns;
            }
            r.progress(r.played.fetchAdd(1, .monotonic) + 1);
        }
    }

    /// Plays a game and fills in its row.
    fn game(r: *Run, seed: u64, bots: [2]autoplay.Bot, row: *Row) !autoplay.Game {
        const t0 = Io.Timestamp.now(r.io, .awake);
        const g: autoplay.Game = try .playBots(r.gpa, seed, bots);
        const ns: u64 = @intCast(t0.durationTo(Io.Timestamp.now(r.io, .awake)).nanoseconds);
        var one: autoplay.Summary = .{};
        one.add(&g);
        row.* = .{
            .seed = seed,
            .scores = g.scores,
            .ended = g.ended,
            .turns = one.turns,
            .plays = one.plays,
            .exchanges = one.exchanges,
            .passes = one.passes,
            .bingos = one.bingos,
            .ns = ns,
        };
        return g;
    }

    /// A line on stderr at each tenth of the games, for long runs.
    fn progress(r: *Run, done: u64) void {
        if (r.games < 1000 or done % (r.games / 10) != 0) return;
        r.mutex.lockUncancelable(r.io);
        defer r.mutex.unlock(r.io);
        var buf: [128]u8 = undefined;
        var ew: Io.File.Writer = .init(.stderr(), r.io, &buf);
        ew.interface.print("{d} of {d} games\n", .{ done, r.games }) catch return;
        ew.interface.flush() catch {};
    }
};

fn writeRows(io: Io, path: []const u8, rows: []const Row) !void {
    const file = try Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var fw = file.writer(io, &buf);
    const w = &fw.interface;
    try w.writeAll("seed\tfirst\tp1\tp2\tended\tturns\tplays\texchanges\tpasses\tbingos\tms\n");
    for (rows) |r| try w.print("{d}\t{c}\t{d}\t{d}\t{t}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.2}\n", .{
        r.seed, r.first, r.scores[0], r.scores[1], r.ended, r.turns, r.plays, r.exchanges, r.passes, r.bingos, @as(f64, @floatFromInt(r.ns)) / 1e6,
    });
    try w.flush();
}

/// The best-first search against every play, on self-play positions.
const Check = struct {
    io: Io,
    gpa: std.mem.Allocator,
    first: u64 = 1,
    games: u64,
    threads: usize,
    bot: autoplay.Bot = .{},
    blanks: u8 = 0,
    next: std.atomic.Value(u64) = .init(0),
    mutex: Io.Mutex = .init,
    err: ?anyerror = null,
    tally: Tally = .{},

    const tiles = macondo.omgnums.tiles;
    const movegen = macondo.omgnums.movegen;
    const mv = macondo.omgnums.move;
    const leave_mod = macondo.omgnums.leave;

    const Tally = struct {
        /// By blanks on the rack.
        positions: [5]u64 = @splat(0),
        wrong: [5]u64 = @splat(0),
        best_ns: [5]u64 = @splat(0),
        all_ns: [5]u64 = @splat(0),
        plays: [5]u64 = @splat(0),

        fn merge(t: *Tally, o: *const Tally) void {
            inline for (@typeInfo(Tally).@"struct".field_names) |name| {
                for (&@field(t, name), @field(o, name)) |*a, b| a.* += b;
            }
        }
    };

    fn worker(c: *Check) void {
        c.work() catch |err| {
            c.mutex.lockUncancelable(c.io);
            defer c.mutex.unlock(c.io);
            if (c.err == null) c.err = err;
            c.next.store(c.games, .monotonic);
        };
    }

    fn work(c: *Check) !void {
        var mine: Tally = .{};
        defer {
            c.mutex.lockUncancelable(c.io);
            defer c.mutex.unlock(c.io);
            c.tally.merge(&mine);
        }
        var all: std.ArrayList(mv.Move) = .empty;
        defer all.deinit(c.gpa);
        while (true) {
            const i = c.next.fetchAdd(1, .monotonic);
            if (i >= c.games) return;
            var g: autoplay.Game = try .playBots(c.gpa, c.first + i, .{ c.bot, c.bot });
            defer g.deinit();
            var board = mv.empty_board;
            for (g.turns.items) |t| {
                const lv = c.bot.leaveFor(t.in_bag);
                var rack = t.rack;
                try c.position(&board, rack, &lv, &all, &mine);
                // The rack's first tiles as blanks.
                var k: usize = 1;
                while (rack[tiles.blank_kind] < c.blanks) {
                    while (k < tiles.num_kinds and rack[k] == 0) k += 1;
                    if (k == tiles.num_kinds) break;
                    rack[k] -= 1;
                    rack[tiles.blank_kind] += 1;
                    try c.position(&board, rack, &lv, &all, &mine);
                }
                if (t.action == .play) {
                    var rk = t.rack;
                    mv.apply(&t.move, &board, &rk);
                }
            }
        }
    }

    fn position(c: *Check, board: *const mv.Board, rack: tiles.Rack, lv: *const leave_mod.Leave, all: *std.ArrayList(mv.Move), t: *Tally) !void {
        const nb = rack[tiles.blank_kind];
        const t0 = Io.Timestamp.now(c.io, .awake);
        var best: movegen.Best = .init(1, lv.*);
        try movegen.bestMoves(c.gpa, &macondo.omgnums.layout.standard, board, rack, &best);
        const t1 = Io.Timestamp.now(c.io, .awake);
        all.clearRetainingCapacity();
        try movegen.generate(c.gpa, &macondo.omgnums.layout.standard, board, rack, all);
        var top: ?i32 = null;
        for (all.items) |*m| {
            var left = rack;
            for (m.line()) |q| if (q != tiles.empty) {
                left[tiles.kindOf(q)] -= 1;
            };
            const e = m.score * leave_mod.scale + lv.value(&left);
            if (top == null or e > top.?) top = e;
        }
        const t2 = Io.Timestamp.now(c.io, .awake);
        t.positions[nb] += 1;
        t.plays[nb] += all.items.len;
        t.best_ns[nb] += @intCast(t0.durationTo(t1).nanoseconds);
        t.all_ns[nb] += @intCast(t1.durationTo(t2).nanoseconds);
        const got: ?i32 = if (best.n > 0) best.items[0].equity else null;
        if (!std.meta.eql(got, top)) {
            t.wrong[nb] += 1;
            c.mutex.lockUncancelable(c.io);
            defer c.mutex.unlock(c.io);
            var buf: [256]u8 = undefined;
            var ew: Io.File.Writer = .init(.stderr(), c.io, &buf);
            const e = &ew.interface;
            e.print("mismatch: best {?d}, all {?d}, rack ", .{ got, top }) catch {};
            autoplay.writeRack(e, &rack, 0) catch {};
            e.writeAll("\n") catch {};
            autoplay.writeBoard(e, board) catch {};
            e.flush() catch {};
        }
    }
};

fn checkBest(io: Io, gpa: std.mem.Allocator, args: []const [:0]const u8, w: *Io.Writer) !void {
    var c: Check = .{
        .io = io,
        .gpa = gpa,
        .games = std.fmt.parseInt(u64, args[2], 10) catch return fail(io, usage),
        .threads = std.Thread.getCpuCount() catch 1,
    };
    var leaves_path: ?[]const u8 = null;
    var i: usize = 3;
    while (i < args.len) : (i += 2) {
        if (i + 1 == args.len) return fail(io, usage);
        const opt, const val = .{ args[i], args[i + 1] };
        if (std.mem.eql(u8, opt, "-seed")) {
            c.first = std.fmt.parseInt(u64, val, 10) catch return fail(io, usage);
        } else if (std.mem.eql(u8, opt, "-threads")) {
            c.threads = @max(1, std.fmt.parseInt(usize, val, 10) catch return fail(io, usage));
        } else if (std.mem.eql(u8, opt, "-leaves")) {
            leaves_path = val;
        } else if (std.mem.eql(u8, opt, "-blanks")) {
            c.blanks = @min(4, std.fmt.parseInt(u8, val, 10) catch return fail(io, usage));
        } else return fail(io, usage);
    }
    var table: ?macondo.omgnums.leave.Table = null;
    defer if (table) |*t| t.deinit(gpa);
    if (leaves_path) |p| {
        table = try readLeaves(io, gpa, p, .{});
        c.bot.table = &table.?;
    }
    var group: Io.Group = .init;
    for (1..@min(c.threads, c.games)) |_| group.concurrent(io, Check.worker, .{&c}) catch break;
    Check.worker(&c);
    group.await(io) catch {};
    if (c.err) |err| return err;
    try w.writeAll("blanks\tpositions\twrong\tplays\tbest us\tall us\n");
    for (0..5) |b| {
        const n = c.tally.positions[b];
        if (n == 0) continue;
        const f: f64 = @floatFromInt(n);
        try w.print("{d}\t{d}\t{d}\t{d:.0}\t{d:.0}\t{d:.0}\n", .{
            b,                                                     n,                                                    c.tally.wrong[b], @as(f64, @floatFromInt(c.tally.plays[b])) / f,
            @as(f64, @floatFromInt(c.tally.best_ns[b])) / f / 1e3, @as(f64, @floatFromInt(c.tally.all_ns[b])) / f / 1e3,
        });
    }
}
