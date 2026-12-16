//! Leave values by census (src/census/gen.zig, MAGPIE's `census`):
//!
//!     zig build census -Doptimize=ReleaseFast -- <lexicon> <recipe> [<output>] [null|leaves] [options]
//!
//! values every leave exactly on each of many boards against the leaves of
//! the generation before. The recipe gives each generation's board count,
//! KxN being K generations of N boards: 3x256,2048 is the best wolges
//! measured, and 4x256 much faster and almost as good. Each generation is
//! written as <output>_gen_<n>.klv2 and the result as <output>.klv2, with
//! its leaves as <output>.csv (default output: <lexicon>_census, in the
//! current folder). With null (the default) the boards are played greedily
//! by score and the first generation starts from leaves of zero; with
//! leaves they are played by the lexicon's leaves, which the first
//! generation starts from. Options: -seed <n> (default 0), -threads <n>
//! (default: every core), -ld <distribution> (default: the lexicon's),
//! -data <path> (default ../data).
//!
//!     zig build census -Doptimize=ReleaseFast -- blend <first.klv2> <second.klv2> <weight> <output.klv2>
//!
//! mixes two leave tables leave by leave, <weight> of the second and the
//! rest of the first (MAGPIE's `leaveblend`): a census and a self-play
//! table mixed at 0.5 measured stronger than either.

const std = @import("std");
const Io = std.Io;
const macondo = @import("macondo");
const Files = @import("files.zig").Files;
const gen_mod = macondo.census_gen;

const usage =
    \\usage: macondo-zig-census <lexicon> <recipe> [<output>] [null|leaves] [-seed <n>] [-threads <n>] [-ld <distribution>] [-data <path>]
    \\       macondo-zig-census blend <first.klv2> <second.klv2> <weight> <output.klv2>
    \\
;

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len < 3) return fail(io, usage);
    if (std.mem.eql(u8, args[1], "blend")) return blendCommand(io, gpa, args);

    const lexicon = args[1];
    const boards = gen_mod.parseRecipe(gpa, args[2]) catch return fail(io, "malformed recipe: expected board counts like 4x256 or 3x256,2048\n");
    defer gpa.free(boards);
    var output: []const u8 = try std.fmt.allocPrint(arena, "{s}_census", .{lexicon});
    var settings: gen_mod.Settings = .{ .boards = boards, .threads = std.Thread.getCpuCount() catch 1 };
    var ld_name: ?[]const u8 = null;
    var data_path: []const u8 = "../data";
    var i: usize = 3;
    var positional: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (a.len > 0 and a[0] == '-') {
            if (i + 1 == args.len) return fail(io, usage);
            const v = args[i + 1];
            i += 1;
            if (std.mem.eql(u8, a, "-seed")) {
                settings.seed = std.fmt.parseInt(u64, v, 10) catch return fail(io, usage);
            } else if (std.mem.eql(u8, a, "-threads")) {
                settings.threads = @max(1, std.fmt.parseInt(usize, v, 10) catch return fail(io, usage));
            } else if (std.mem.eql(u8, a, "-ld")) {
                ld_name = v;
            } else if (std.mem.eql(u8, a, "-data")) {
                data_path = v;
            } else return fail(io, usage);
        } else if (std.mem.eql(u8, a, "null") or std.mem.eql(u8, a, "leaves")) {
            settings.null_start = std.mem.eql(u8, a, "null");
        } else if (positional == 0) {
            output = a;
            positional += 1;
        } else return fail(io, usage);
    }

    var files: Files = .{ .io = io };
    var store: macondo.data.Store = .init(gpa, files.source());
    defer store.deinit();
    const cgp = if (ld_name) |ld|
        try std.fmt.allocPrint(arena, "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex {s}; ld {s};", .{ lexicon, ld })
    else
        try std.fmt.allocPrint(arena, "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 / 0/0 0 lex {s};", .{lexicon});
    var pos: macondo.position.Position = undefined;
    pos.fromCgpWith(cgp, &store, data_path, .{ .word_maps = !settings.null_start }) catch |err| {
        std.log.err("{t} loading {s} ({s})", .{ err, lexicon, store.lastPath() });
        return err;
    };
    if (!settings.null_start and pos.leaves == null) return fail(io, "leaves: the lexicon has no leave values to start from\n");

    var out: Out = .{ .io = io, .gpa = gpa, .arena = arena, .output = output, .ld = pos.dist, .start = .now(io, .awake) };
    std.log.info("census of {s}: {d} generations, {d} threads, seed {d}", .{ lexicon, boards.len, settings.threads, settings.seed });
    gen_mod.run(gpa, io, &pos, &settings, .{ .ctx = &out, .generation = Out.generation, .board = Out.board }) catch |err| {
        std.log.err("census failed: {t}", .{err});
        return err;
    };
    if (out.err) |err| return err;
    std.log.info("wrote {s}.klv2 and {s}.csv ({d:.1}s)", .{ output, output, out.elapsed() });
}

/// Writes each generation's leaves as the census finds them.
const Out = struct {
    io: Io,
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    output: []const u8,
    ld: *const macondo.tiles.LetterDistribution,
    start: Io.Timestamp,
    err: ?anyerror = null,
    last_report: u64 = 0,

    fn elapsed(self: *const Out) f64 {
        return @as(f64, @floatFromInt(self.start.durationTo(Io.Timestamp.now(self.io, .awake)).nanoseconds)) / 1e9;
    }

    fn generation(ctx: *anyopaque, gen: usize, of: usize, boards: u64, r: *const gen_mod.Result) void {
        const self: *Out = @ptrCast(@alignCast(ctx));
        self.write(gen, of, boards, r) catch |err| {
            if (self.err == null) self.err = err;
        };
    }

    fn write(self: *Out, gen: usize, of: usize, boards: u64, r: *const gen_mod.Result) !void {
        const bytes = try gen_mod.klvBytes(self.gpa, self.ld, r);
        defer self.gpa.free(bytes);
        const name = try std.fmt.allocPrint(self.arena, "{s}_gen_{d}.klv2", .{ self.output, gen + 1 });
        try Io.Dir.cwd().writeFile(self.io, .{ .sub_path = name, .data = bytes });
        std.log.info("generation {d} of {d}: {d} boards, {d} multisets valued, baseline {d:.3}, wrote {s} ({d:.1}s)", .{ gen + 1, of, boards, r.valued, r.baseline / 1000.0, name, self.elapsed() });
        if (gen + 1 < of) return;
        const final = try std.fmt.allocPrint(self.arena, "{s}.klv2", .{self.output});
        try Io.Dir.cwd().writeFile(self.io, .{ .sub_path = final, .data = bytes });
        const aligned = try self.gpa.alignedAlloc(u8, .of(u32), bytes.len);
        defer self.gpa.free(aligned);
        @memcpy(aligned, bytes);
        var klv: macondo.kwg.Klv = try .init(self.gpa, aligned);
        defer klv.deinit(self.gpa);
        const csv_name = try std.fmt.allocPrint(self.arena, "{s}.csv", .{self.output});
        const file = try Io.Dir.cwd().createFile(self.io, csv_name, .{});
        defer file.close(self.io);
        var buf: [4096]u8 = undefined;
        var fw = file.writer(self.io, &buf);
        try gen_mod.csv(self.gpa, self.ld, &klv, &fw.interface);
        try fw.interface.flush();
    }

    fn board(ctx: *anyopaque, gen: usize, done: u64, of: u64) void {
        const self: *Out = @ptrCast(@alignCast(ctx));
        // A line about every 30 seconds.
        const now: u64 = @intFromFloat(self.elapsed());
        if (now < self.last_report + 30 and done != of) return;
        self.last_report = now;
        std.log.info("generation {d}: {d} of {d} boards ({d}s)", .{ gen + 1, done, of, now });
    }
};

fn blendCommand(io: Io, gpa: std.mem.Allocator, args: []const [:0]const u8) !void {
    if (args.len != 6) return fail(io, usage);
    const weight = std.fmt.parseFloat(f64, args[4]) catch return fail(io, usage);
    var tables: [2]macondo.kwg.Klv = undefined;
    var bytes: [2][]align(4) u8 = undefined;
    for (0..2) |k| {
        bytes[k] = try Io.Dir.cwd().readFileAllocOptions(io, args[2 + k], gpa, .unlimited, .of(u32), null);
        tables[k] = try .init(gpa, bytes[k]);
    }
    defer for (0..2) |k| {
        tables[k].deinit(gpa);
        gpa.free(bytes[k]);
    };
    const mixed = gen_mod.blend(gpa, &tables[0], &tables[1], weight) catch |err| switch (err) {
        error.InvalidWeight => return fail(io, "the blend weight must be from 0 to 1\n"),
        else => return err,
    };
    defer gpa.free(mixed);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = args[5], .data = mixed });
}

fn fail(io: Io, msg: []const u8) !void {
    var buf: [512]u8 = undefined;
    var ew: Io.File.Writer = .init(.stderr(), io, &buf);
    try ew.interface.writeAll(msg);
    try ew.interface.flush();
    std.process.exit(2);
}
