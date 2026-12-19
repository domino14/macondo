//! The core tests' runner: Zig's own (lib/compiler/test_runner.zig), less
//! fuzzing, that can run one share of the tests. With --shard=i/n it lists
//! only every nth test from the ith, so n processes of one test binary run
//! them all once. Neighbors, often tests of one search and slow alike, go
//! to different processes.

const builtin = @import("builtin");
const std = @import("std");
const testing = std.testing;
const Io = std.Io;

pub const std_options: std.Options = .{ .logFn = log };

/// Errors logged by the test running: it fails if there are any.
var log_errors: std.atomic.Value(u32) = .init(0);

/// This process's share of the tests: `first`, and every `step`th after.
const Shard = struct {
    first: usize = 0,
    step: usize = 1,

    fn parse(text: []const u8) !Shard {
        const i, const n = std.mem.cutScalar(u8, text, '/') orelse return error.BadShard;
        const s: Shard = .{ .first = try std.fmt.parseInt(usize, i, 10), .step = try std.fmt.parseInt(usize, n, 10) };
        return if (s.first < s.step) s else error.BadShard;
    }

    fn len(s: Shard) usize {
        const all = builtin.test_functions.len;
        return if (all <= s.first) 0 else (all - s.first - 1) / s.step + 1;
    }

    fn get(s: Shard, i: usize) std.builtin.TestFn {
        return builtin.test_functions[s.first + i * s.step];
    }
};

pub fn main(init: std.process.Init.Minimal) !void {
    var args_buffer: [8192]u8 = undefined;
    var fba: std.heap.FixedBufferAllocator = .init(&args_buffer);
    var shard: Shard = .{};
    var listen = false;
    for ((try init.args.toSlice(fba.allocator()))[1..]) |arg| {
        if (std.mem.eql(u8, arg, "--listen=-")) {
            listen = true;
        } else if (std.mem.cutPrefix(u8, arg, "--seed=")) |seed| {
            testing.random_seed = try std.fmt.parseUnsigned(u32, seed, 0);
        } else if (std.mem.cutPrefix(u8, arg, "--shard=")) |text| {
            shard = try .parse(text);
        } else if (!std.mem.startsWith(u8, arg, "--cache-dir=")) {
            std.process.fatal("unrecognized argument: {s}", .{arg});
        }
    }
    if (listen) return serve(init, shard);

    // By hand: a line a test.
    var failed: usize = 0;
    for (0..shard.len()) |i| {
        std.debug.print("{d}/{d} {s}...", .{ i + 1, shard.len(), shard.get(i).name });
        const r = run(init, shard.get(i));
        const ok = r.status != .fail and r.log_err_count == 0 and r.leak_count == 0;
        if (!ok) failed += 1;
        std.debug.print("{s}\n", .{if (!ok) "FAIL" else if (r.status == .skip) "SKIP" else "OK"});
    }
    std.debug.print("{d} tests, {d} failed\n", .{ shard.len(), failed });
    if (failed > 0) std.process.exit(1);
}

const Flags = std.zig.Server.Message.TestResults.Flags;

fn run(init: std.process.Init.Minimal, t: std.builtin.TestFn) Flags {
    testing.environ = init.environ;
    testing.log_level = .warn;
    testing.allocator_instance = .init(std.heap.page_allocator, .{
        .canary = 0xc3a701ba,
        .check_write_after_free = true,
    });
    testing.io_instance = .init(testing.allocator, .{
        .argv0 = .init(init.args),
        .environ = init.environ,
    });
    log_errors.store(0, .monotonic);
    var status: std.zig.Server.Message.TestResults.Status = .pass;
    t.func() catch |err| {
        status = if (err == error.SkipZigTest) .skip else .fail;
        if (status == .fail) {
            std.debug.print("{s}: {t}\n", .{ t.name, err });
            if (@errorReturnTrace()) |trace| std.debug.dumpErrorReturnTrace(trace);
        }
    };
    testing.io_instance.deinit();
    const leaks = testing.allocator_instance.deinit();
    return .{
        .status = status,
        .fuzz = false,
        .log_err_count = std.math.lossyCast(@FieldType(Flags, "log_err_count"), log_errors.load(.monotonic)),
        .leak_count = std.math.lossyCast(@FieldType(Flags, "leak_count"), leaks),
    };
}

/// Runs the tests `zig build` asks for, by their place in the shard.
fn serve(init: std.process.Init.Minimal, shard: Shard) !void {
    const io = Io.Threaded.global_single_threaded.io();
    var in_buffer: [4096]u8 = undefined;
    var out_buffer: [4096]u8 = undefined;
    var in = Io.File.stdin().readerStreaming(io, &in_buffer);
    var out = Io.File.stdout().writerStreaming(io, &out_buffer);
    var server: std.zig.Server = .{ .in = &in.interface, .out = &out.interface };
    try server.serveStringMessage(.zig_version, builtin.zig_version_string);
    while (true) {
        const hdr = try server.receiveMessage();
        switch (hdr.tag) {
            .exit => std.process.exit(0),
            .query_test_metadata => {
                const gpa = std.heap.page_allocator;
                var strings: std.ArrayList(u8) = .empty;
                defer strings.deinit(gpa);
                try strings.append(gpa, 0); // 0 is null.
                const names = try gpa.alloc(u32, shard.len());
                defer gpa.free(names);
                const panics = try gpa.alloc(u32, shard.len());
                defer gpa.free(panics);
                @memset(panics, 0);
                for (names, 0..) |*n, i| {
                    n.* = @intCast(strings.items.len);
                    try strings.appendSlice(gpa, shard.get(i).name);
                    try strings.append(gpa, 0);
                }
                try server.serveTestMetadata(.{ .names = names, .expected_panic_msgs = panics, .string_bytes = strings.items });
            },
            .run_test => {
                const i = try server.receiveBody_u32();
                try server.serveStringMessage(.test_started, &.{});
                try server.serveTestResults(.{ .index = i, .flags = run(init, shard.get(i)) });
            },
            else => std.process.fatal("unsupported message: {x}", .{@backingInt(hdr.tag)}),
        }
    }
}

fn log(
    comptime level: std.log.Level,
    comptime scope: @EnumLiteral(),
    comptime format: []const u8,
    args: anytype,
) void {
    if (level == .err) _ = log_errors.fetchAdd(1, .monotonic);
    if (@backingInt(level) <= @backingInt(testing.log_level)) {
        std.debug.print("[" ++ @tagName(scope) ++ "] (" ++ @tagName(level) ++ "): " ++ format ++ "\n", args);
    }
}
