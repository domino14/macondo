//! WASM adapter: the engine in a browser (wasm32-wasi with threads). The
//! host (zigcore/web/engine.js) runs this module in a Web Worker on a
//! shared memory, and gives it:
//!
//! - `siu_write(ptr, len)`: the engine's output, whole lines;
//! - `data_size(path, len)` and `data_read(path, len, dst, dst_len)`: the
//!   data files, read synchronously (the host fetches them over HTTP);
//! - `thread-spawn` (wasi-threads): a thread, run by a worker of the
//!   host's pool on the same memory;
//! - the few WASI calls the standard library makes (clocks, random).
//!
//! The host calls `siu_start` once, then `siu_command` with each input
//! line written at `siu_buffer`. Searches run in the background on the
//! pool's threads, so `siu_command` returns at once and a later `stop` is
//! heard.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const macondo = @import("macondo");

extern "env" fn siu_write(ptr: [*]const u8, len: usize) void;
extern "env" fn data_size(path: [*]const u8, len: usize) i64;
extern "env" fn data_read(path: [*]const u8, len: usize, dst: [*]u8, dst_len: usize) i32;
/// Keeps a file the engine made (a lexicon's word graph); 0 if kept.
extern "env" fn data_save(path: [*]const u8, len: usize, bytes: [*]const u8, bytes_len: usize) i32;
/// Removes a file kept (a word map made from an earlier graph).
extern "env" fn data_remove(path: [*]const u8, len: usize) i32;

/// Longest accepted input line.
const max_line = 64 * 1024;

var input: [max_line]u8 = undefined;
var out_buf: [16 * 1024]u8 = undefined;

const OutWriter = struct {
    fn drain(w: *Io.Writer, data: []const []const u8, splat: usize) Io.Writer.Error!usize {
        const buffered = w.buffered();
        if (buffered.len > 0) siu_write(buffered.ptr, buffered.len);
        w.end = 0;
        var n: usize = 0;
        for (data[0 .. data.len - 1]) |d| {
            if (d.len > 0) siu_write(d.ptr, d.len);
            n += d.len;
        }
        const last = data[data.len - 1];
        for (0..splat) |_| {
            if (last.len > 0) siu_write(last.ptr, last.len);
        }
        n += last.len * splat;
        return n;
    }
};

var out: Io.Writer = .{
    .vtable = &.{ .drain = OutWriter.drain },
    .buffer = &out_buf,
};

const Threaded = @import("wasm_threaded.zig");
var threaded: Threaded = undefined;
var engine: macondo.siu.Engine = undefined;
var started = false;
/// The memory the engine may use, in bytes: the host's choice for the
/// device (a phone gets less).
var memory_budget: u64 = 0;

const wasm_alloc = @import("wasm_alloc.zig");
const gpa = wasm_alloc.allocator;

const Source = struct {
    fn path(buf: []u8, data_path: []const u8, rel_path: []const u8) ?[]const u8 {
        return std.fmt.bufPrint(buf, "{s}/{s}", .{ data_path, rel_path }) catch null;
    }

    fn load(_: *anyopaque, alloc: std.mem.Allocator, data_path: []const u8, rel_path: []const u8) macondo.data.LoadError![]align(4) u8 {
        var buf: [1024]u8 = undefined;
        const p = path(&buf, data_path, rel_path) orelse return error.FileNotFound;
        const n = data_size(p.ptr, p.len);
        if (n < 0) return error.FileNotFound;
        const bytes = alloc.alignedAlloc(u8, .@"4", @intCast(n)) catch return error.OutOfMemory;
        if (data_read(p.ptr, p.len, bytes.ptr, bytes.len) != 0) {
            alloc.free(bytes);
            return error.ReadFailed;
        }
        return bytes;
    }

    /// A file the user gave (a word list), by its path: the host hands
    /// it to the worker first.
    fn readUser(_: *anyopaque, alloc: std.mem.Allocator, user_path: []const u8) macondo.data.LoadError![]align(4) u8 {
        const n = data_size(user_path.ptr, user_path.len);
        if (n < 0) return error.FileNotFound;
        const bytes = alloc.alignedAlloc(u8, .@"4", @intCast(n)) catch return error.OutOfMemory;
        if (data_read(user_path.ptr, user_path.len, bytes.ptr, bytes.len) != 0) {
            alloc.free(bytes);
            return error.ReadFailed;
        }
        return bytes;
    }

    fn save(_: *anyopaque, data_path: []const u8, rel_path: []const u8, bytes: []const u8) macondo.data.SaveError!void {
        var buf: [1024]u8 = undefined;
        const p = path(&buf, data_path, rel_path) orelse return error.WriteFailed;
        if (data_save(p.ptr, p.len, bytes.ptr, bytes.len) != 0) return error.WriteFailed;
    }

    fn remove(_: *anyopaque, data_path: []const u8, rel_path: []const u8) macondo.data.SaveError!void {
        var buf: [1024]u8 = undefined;
        const p = path(&buf, data_path, rel_path) orelse return error.WriteFailed;
        if (data_remove(p.ptr, p.len) != 0) return error.WriteFailed;
    }

    fn size(_: *anyopaque, data_path: []const u8, rel_path: []const u8) macondo.data.LoadError!u64 {
        var buf: [1024]u8 = undefined;
        const p = path(&buf, data_path, rel_path) orelse return error.FileNotFound;
        const s = data_size(p.ptr, p.len);
        if (s < 0) return error.FileNotFound;
        return @intCast(s);
    }

    /// What is left of the budget: word maps are made only where they fit.
    fn memory(_: *anyopaque) ?u64 {
        return memory_budget -| wasm_alloc.used();
    }

    fn source() macondo.data.Source {
        return .{ .ctx = undefined, .loadFn = load, .sizeFn = size, .saveFn = save, .removeFn = remove, .readFn = readUser, .memoryFn = memory };
    }
};

/// Starts the engine: `threads` is the most threads its searches may use
/// (the host's pool has a worker for each, and one for the background
/// search), `budget_mb` the memory it may use.
export fn siu_start(threads: u32, budget_mb: u32) i32 {
    if (started) return 0;
    memory_budget = @as(u64, budget_mb) << 20;
    // All of it now, before any thread starts (wasm_alloc.zig says why).
    // The host's memory may be smaller than the budget: up to its maximum.
    _ = wasm_alloc.reserve(@intCast(@min(memory_budget, std.math.maxInt(u32) - std.wasm.page_size + 1)));
    threaded = .init(gpa, .{
        // The pool's workers: one per search thread and one for the
        // search running in the background.
        .async_limit = .limited(0),
        .concurrent_limit = .limited(threads + 1),
        // Threads' stacks come out of the heap here: keep them small.
        .stack_size = 2 << 20,
    });
    engine = macondo.siu.Engine.init(gpa, threaded.io(), macondo.version, Source.source(), &out) catch |err| {
        out.print("info string error engine-start {s}\n", .{@errorName(err)}) catch {};
        out.flush() catch {};
        return -1;
    };
    engine.store.table_threads = threads;
    started = true;
    return 0;
}

/// Where the host writes an input line for siu_command.
export fn siu_buffer() [*]u8 {
    return &input;
}

export fn siu_buffer_len() usize {
    return input.len;
}

/// Handles the line of `len` bytes at siu_buffer: 1 on quit, -1 on an
/// error, else 0.
export fn siu_command(len: usize) i32 {
    if (!started or len > input.len) return -1;
    const status = engine.handle(input[0..len]) catch {
        engine.writeLine("info string error engine-failed") catch {};
        return -1;
    };
    return if (status == .quit) 1 else 0;
}

/// The memory in use, in bytes (for the host's display).
export fn siu_memory() u64 {
    return wasm_alloc.used();
}

/// A panic says what it was on the engine's output, then traps: the host
/// sees the trap and restarts the engine. (The default handler wants a page
/// allocator for its stack trace, which wasm32 with threads lacks.)
pub const panic = std.debug.FullPanic(panicFn);

fn panicFn(msg: []const u8, _: ?usize) noreturn {
    const prefix = "info string error panic ";
    siu_write(prefix.ptr, prefix.len);
    siu_write(msg.ptr, msg.len);
    siu_write("\n", 1);
    @trap();
}

comptime {
    if (builtin.single_threaded) @compileError("the WASM engine is built with threads (-mcpu with atomics)");
}
