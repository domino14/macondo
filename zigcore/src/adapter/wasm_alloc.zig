//! The WASM engine's allocator (the standard library has none for wasm32
//! with threads), every call under one lock:
//!
//! - small blocks (up to 32 KB) in size classes of powers of two, each
//!   class's freed blocks on a free list (as Zig's BrkAllocator, MIT);
//! - big blocks as runs of whole 64 KB pages, exactly as many as asked:
//!   freed runs go on a list kept in address order, merged with their
//!   neighbours, and the first that fits is reused before memory grows.
//!   (Rounding them to powers of two, as BrkAllocator does, would make a
//!   256 MB endgame table cost 512 MB.)
//!
//! WebAssembly memory never shrinks, so freed memory is only ever reused.
//!
//! The pages come out of memory taken all at once at the start
//! (`reserve`), not by growing it as blocks are asked for: V8 traps
//! threads that touch memory another thread has just grown (searches of
//! six threads or more trapped, or hung waiting for a trapped thread).
//! Taking it all costs nothing until it is written to.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;
const math = std.math;

comptime {
    if (!builtin.cpu.arch.isWasm()) @compileError("for WebAssembly only");
}

const page_size = std.wasm.page_size;

/// Small blocks: classes of 2^min_class .. 2^(min_class + small_classes - 1)
/// bytes, each with room for the free list's link at its end.
const min_class = math.log2(math.ceilPowerOfTwoAssert(usize, 1 + @sizeOf(usize)));
const small_classes = math.log2(page_size / 2) - min_class + 1;

var next_addrs: [small_classes]usize = @splat(0);
var frees: [small_classes]usize = @splat(0);

/// Free runs of pages, by address.
const Run = struct { addr: usize, pages: usize };
const max_runs = 1024;
var runs: [max_runs]Run = undefined;
var run_count: usize = 0;

/// The pages taken by `reserve` and not yet handed out:
/// [heap_next, heap_end).
var heap_next: usize = 0;
var heap_end: usize = 0;
var reserved = false;

/// Held by the thread inside an allocator call: one at a time.
var lock: std.atomic.Value(u32) = .init(0);

fn acquire() void {
    while (lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
}

fn release() void {
    lock.store(0, .release);
}

pub const allocator: Allocator = .{ .ptr = undefined, .vtable = &vtable };

const vtable: Allocator.VTable = .{
    .alloc = alloc,
    .resize = resize,
    .remap = remap,
    .free = free,
};

/// The small class of a block, or null for a big one.
fn smallClass(len: usize, alignment: Alignment) ?usize {
    const actual = @max(len +| @sizeOf(usize), alignment.toByteUnits());
    if (actual > page_size / 2) return null;
    return math.log2(math.ceilPowerOfTwoAssert(usize, actual)) - min_class;
}

fn pagesFor(len: usize) usize {
    return @max(1, (len + page_size - 1) / page_size);
}

fn alloc(_: *anyopaque, len: usize, alignment: Alignment, _: usize) ?[*]u8 {
    acquire();
    defer release();
    if (smallClass(len, alignment)) |class| {
        const slot: usize = @as(usize, 1) << @intCast(class + min_class);
        const top = frees[class];
        if (top != 0) {
            const node: *usize = @ptrFromInt(top + slot - @sizeOf(usize));
            frees[class] = node.*;
            return @ptrFromInt(top);
        }
        const next = next_addrs[class];
        if (next % page_size == 0) {
            const addr = allocPages(1);
            if (addr == 0) return null;
            next_addrs[class] = addr + slot;
            return @ptrFromInt(addr);
        }
        next_addrs[class] = next + slot;
        return @ptrFromInt(next);
    }
    // Pages are 64 KB aligned, more than any alignment asked.
    const addr = allocPages(pagesFor(len));
    return if (addr == 0) null else @ptrFromInt(addr);
}

fn resize(_: *anyopaque, buf: []u8, alignment: Alignment, new_len: usize, _: usize) bool {
    const old_class = smallClass(buf.len, alignment);
    const new_class = smallClass(new_len, alignment);
    if (old_class != null or new_class != null) return old_class == new_class;
    const old_pages = pagesFor(buf.len);
    const new_pages = pagesFor(new_len);
    if (new_pages == old_pages) return true;
    if (new_pages > old_pages) return false;
    // Shrinking: the pages at the end are given back.
    acquire();
    defer release();
    freePages(@intFromPtr(buf.ptr) + new_pages * page_size, old_pages - new_pages);
    return true;
}

fn remap(ctx: *anyopaque, buf: []u8, alignment: Alignment, new_len: usize, ra: usize) ?[*]u8 {
    return if (resize(ctx, buf, alignment, new_len, ra)) buf.ptr else null;
}

fn free(_: *anyopaque, buf: []u8, alignment: Alignment, _: usize) void {
    acquire();
    defer release();
    const addr = @intFromPtr(buf.ptr);
    if (smallClass(buf.len, alignment)) |class| {
        const slot: usize = @as(usize, 1) << @intCast(class + min_class);
        const node: *usize = @ptrFromInt(addr + slot - @sizeOf(usize));
        node.* = frees[class];
        frees[class] = addr;
        return;
    }
    freePages(addr, pagesFor(buf.len));
}

/// n pages: the first free run that has them, else new memory. 0 if none.
fn allocPages(n: usize) usize {
    for (runs[0..run_count], 0..) |*r, i| {
        if (r.pages < n) continue;
        const addr = r.addr;
        if (r.pages == n) {
            std.mem.copyForwards(Run, runs[i .. run_count - 1], runs[i + 1 .. run_count]);
            run_count -= 1;
        } else {
            r.addr += n * page_size;
            r.pages -= n;
        }
        return addr;
    }
    if (reserved) {
        if ((heap_end - heap_next) / page_size < n) return 0;
        const addr = heap_next;
        heap_next += n * page_size;
        return addr;
    }
    const index = @wasmMemoryGrow(0, n);
    if (index == -1) return 0;
    return @as(usize, @intCast(index)) * page_size;
}

/// Takes the memory up to `limit` bytes now, for every block from here on.
/// Call it before starting a thread. False if the memory can't grow (the
/// allocator then grows it as it goes, as before).
pub fn reserve(limit: usize) bool {
    acquire();
    defer release();
    const have: usize = @wasmMemorySize(0);
    const want = limit / page_size;
    if (want <= have) return false;
    if (@wasmMemoryGrow(0, want - have) == -1) return false;
    heap_next = have * page_size;
    heap_end = want * page_size;
    reserved = true;
    return true;
}

/// The bytes in use: the memory, less what `reserve` took and hasn't
/// handed out. (Freed blocks count: they're kept for reuse.)
pub fn used() usize {
    acquire();
    defer release();
    const size = @as(usize, @wasmMemorySize(0)) * page_size;
    return size - (heap_end - heap_next);
}

fn freePages(addr: usize, n: usize) void {
    // Where it goes in address order.
    var i: usize = 0;
    while (i < run_count and runs[i].addr < addr) i += 1;
    const end = addr + n * page_size;
    const joins_prev = i > 0 and runs[i - 1].addr + runs[i - 1].pages * page_size == addr;
    const joins_next = i < run_count and runs[i].addr == end;
    if (joins_prev and joins_next) {
        runs[i - 1].pages += n + runs[i].pages;
        std.mem.copyForwards(Run, runs[i .. run_count - 1], runs[i + 1 .. run_count]);
        run_count -= 1;
    } else if (joins_prev) {
        runs[i - 1].pages += n;
    } else if (joins_next) {
        runs[i].addr = addr;
        runs[i].pages += n;
    } else {
        // A full list loses the run: memory not reused, nothing worse.
        if (run_count == max_runs) return;
        std.mem.copyBackwards(Run, runs[i + 1 .. run_count + 1], runs[i..run_count]);
        runs[i] = .{ .addr = addr, .pages = n };
        run_count += 1;
    }
}
