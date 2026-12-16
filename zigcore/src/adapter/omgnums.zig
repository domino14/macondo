//! OMGNums self-play (omgnums/RULES.md): many games between two copies of
//! the bot, on every core, and what they add up to; or one game's record.
//!
//!     zig build omgnums -Doptimize=ReleaseFast -- games <n> [options]
//!     zig build omgnums -Doptimize=ReleaseFast -- show <seed>
//!
//! `games` plays the games of seeds `first` to `first + n - 1`, so a run is
//! repeatable and two runs with the same seeds deal the same first racks.
//! Options: `-seed <first>` (default 1), `-threads <t>` (default: every
//! core), `-games <file>` (a row per game, tab-separated, in seed order).
//! `show` prints a game's turns and board, which omgnums/tools/board_svg.py
//! draws.

const std = @import("std");
const Io = std.Io;
const macondo = @import("macondo");
const autoplay = macondo.omgnums.autoplay;

const usage =
    \\usage: macondo-zig-omgnums games <n> [-seed <first>] [-threads <t>] [-games <file>]
    \\       macondo-zig-omgnums show <seed>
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
    if (std.mem.eql(u8, args[1], "show")) {
        const seed = std.fmt.parseInt(u64, args[2], 10) catch return fail(io, usage);
        var g: autoplay.Game = try .play(gpa, seed);
        defer g.deinit();
        try w.print("Seed {d}\n\n", .{seed});
        return g.write(w);
    }
    if (!std.mem.eql(u8, args[1], "games")) return fail(io, usage);
    var run: Run = .{
        .io = io,
        .gpa = gpa,
        .games = std.fmt.parseInt(u64, args[2], 10) catch return fail(io, usage),
        .threads = std.Thread.getCpuCount() catch 1,
    };
    var rows_path: ?[]const u8 = null;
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
        } else return fail(io, usage);
    }
    run.rows = try gpa.alloc(Row, run.games);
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
    try run.summary.write(w);
    if (rows_path) |path| try writeRows(io, path, run.rows);
}

fn fail(io: Io, msg: []const u8) !void {
    var buf: [256]u8 = undefined;
    var ew: Io.File.Writer = .init(.stderr(), io, &buf);
    try ew.interface.writeAll(msg);
    try ew.interface.flush();
    std.process.exit(2);
}

/// One game, for the `-games` file.
const Row = struct {
    seed: u64,
    scores: [2]i32,
    ended: @FieldType(autoplay.Game, "ended"),
    turns: u64,
    plays: u64,
    exchanges: u64,
    passes: u64,
    bingos: u64,
    ms: f64,
};

const Run = struct {
    io: Io,
    gpa: std.mem.Allocator,
    first: u64 = 1,
    games: u64,
    threads: usize,
    rows: []Row = &.{},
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
        defer {
            r.mutex.lockUncancelable(r.io);
            defer r.mutex.unlock(r.io);
            r.summary.merge(&mine);
        }
        while (true) {
            const i = r.next.fetchAdd(1, .monotonic);
            if (i >= r.games) return;
            const seed = r.first + i;
            const t0 = Io.Timestamp.now(r.io, .awake);
            var g: autoplay.Game = try .play(r.gpa, seed);
            defer g.deinit();
            const ns: u64 = @intCast(t0.durationTo(Io.Timestamp.now(r.io, .awake)).nanoseconds);
            var one: autoplay.Summary = .{ .ns = ns };
            one.add(&g);
            mine.merge(&one);
            r.rows[i] = .{
                .seed = seed,
                .scores = g.scores,
                .ended = g.ended,
                .turns = one.turns,
                .plays = one.plays,
                .exchanges = one.exchanges,
                .passes = one.passes,
                .bingos = one.bingos,
                .ms = @as(f64, @floatFromInt(ns)) / 1e6,
            };
            r.progress(r.played.fetchAdd(1, .monotonic) + 1);
        }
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
    try w.writeAll("seed\tp1\tp2\tended\tturns\tplays\texchanges\tpasses\tbingos\tms\n");
    for (rows) |r| try w.print("{d}\t{d}\t{d}\t{t}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.2}\n", .{
        r.seed, r.scores[0], r.scores[1], r.ended, r.turns, r.plays, r.exchanges, r.passes, r.bingos, r.ms,
    });
    try w.flush();
}
