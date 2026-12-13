//! 64-bit atomics everywhere. On wasm32 Zig takes atomics of 32 bits at
//! most, though WebAssembly's threads have 64-bit ones: there `Value` of a
//! 64-bit type, `load` and `store` use them through inline assembly.
//! Elsewhere they are std.atomic's.

const std = @import("std");
const builtin = @import("builtin");
const AtomicOrder = std.builtin.AtomicOrder;

const wasm32 = builtin.cpu.arch == .wasm32;

/// std.atomic.Value, with 64-bit types on wasm32 too.
pub fn Value(comptime T: type) type {
    if (!wasm32 or @sizeOf(T) != 8) return std.atomic.Value(T);
    return extern struct {
        raw: T,

        const Self = @This();

        pub fn init(value: T) Self {
            return .{ .raw = value };
        }

        pub inline fn load(self: *const Self, comptime _: AtomicOrder) T {
            return @bitCast(load64(@ptrCast(&self.raw)));
        }

        pub inline fn store(self: *Self, value: T, comptime _: AtomicOrder) void {
            store64(@ptrCast(&self.raw), @bitCast(value));
        }

        pub inline fn swap(self: *Self, operand: T, comptime _: AtomicOrder) T {
            return @bitCast(xchg64(@ptrCast(&self.raw), @bitCast(operand)));
        }

        pub inline fn cmpxchgWeak(self: *Self, expected: T, new: T, comptime _: AtomicOrder, comptime _: AtomicOrder) ?T {
            return self.cmpxchg(expected, new);
        }

        pub inline fn cmpxchgStrong(self: *Self, expected: T, new: T, comptime _: AtomicOrder, comptime _: AtomicOrder) ?T {
            return self.cmpxchg(expected, new);
        }

        fn cmpxchg(self: *Self, expected: T, new: T) ?T {
            const old: T = @bitCast(cmpxchg64(@ptrCast(&self.raw), @bitCast(expected), @bitCast(new)));
            return if (old == expected) null else old;
        }

        pub inline fn fetchAdd(self: *Self, operand: T, comptime _: AtomicOrder) T {
            return @bitCast(add64(@ptrCast(&self.raw), @bitCast(operand)));
        }

        pub inline fn fetchSub(self: *Self, operand: T, comptime _: AtomicOrder) T {
            return @bitCast(sub64(@ptrCast(&self.raw), @bitCast(operand)));
        }

        pub fn fetchMin(self: *Self, operand: T, comptime _: AtomicOrder) T {
            var cur = self.load(.monotonic);
            while (operand < cur) {
                cur = self.cmpxchg(cur, operand) orelse return cur;
            }
            return cur;
        }

        pub fn fetchMax(self: *Self, operand: T, comptime _: AtomicOrder) T {
            var cur = self.load(.monotonic);
            while (operand > cur) {
                cur = self.cmpxchg(cur, operand) orelse return cur;
            }
            return cur;
        }
    };
}

/// @atomicLoad(u64, ptr, .monotonic), on wasm32 too.
pub inline fn load(ptr: *const u64) u64 {
    if (!wasm32) return @atomicLoad(u64, ptr, .monotonic);
    return load64(ptr);
}

/// @atomicStore(u64, ptr, value, .monotonic), on wasm32 too.
pub inline fn store(ptr: *u64, value: u64) void {
    if (!wasm32) return @atomicStore(u64, ptr, value, .monotonic);
    store64(ptr, value);
}

// WebAssembly's 64-bit atomics (sequentially consistent, as all of its
// atomics are).

fn load64(ptr: *const u64) u64 {
    return asm volatile (
        \\local.get %[ptr]
        \\i64.atomic.load 0
        \\local.set %[ret]
        : [ret] "=r" (-> u64),
        : [ptr] "r" (ptr),
        : .{ .memory = true });
}

fn store64(ptr: *u64, value: u64) void {
    asm volatile (
        \\local.get %[ptr]
        \\local.get %[val]
        \\i64.atomic.store 0
        :
        : [ptr] "r" (ptr),
          [val] "r" (value),
        : .{ .memory = true });
}

fn xchg64(ptr: *u64, value: u64) u64 {
    return asm volatile (
        \\local.get %[ptr]
        \\local.get %[val]
        \\i64.atomic.rmw.xchg 0
        \\local.set %[ret]
        : [ret] "=r" (-> u64),
        : [ptr] "r" (ptr),
          [val] "r" (value),
        : .{ .memory = true });
}

fn add64(ptr: *u64, value: u64) u64 {
    return asm volatile (
        \\local.get %[ptr]
        \\local.get %[val]
        \\i64.atomic.rmw.add 0
        \\local.set %[ret]
        : [ret] "=r" (-> u64),
        : [ptr] "r" (ptr),
          [val] "r" (value),
        : .{ .memory = true });
}

fn sub64(ptr: *u64, value: u64) u64 {
    return asm volatile (
        \\local.get %[ptr]
        \\local.get %[val]
        \\i64.atomic.rmw.sub 0
        \\local.set %[ret]
        : [ret] "=r" (-> u64),
        : [ptr] "r" (ptr),
          [val] "r" (value),
        : .{ .memory = true });
}

fn cmpxchg64(ptr: *u64, expected: u64, new: u64) u64 {
    return asm volatile (
        \\local.get %[ptr]
        \\local.get %[exp]
        \\local.get %[new]
        \\i64.atomic.rmw.cmpxchg 0
        \\local.set %[ret]
        : [ret] "=r" (-> u64),
        : [ptr] "r" (ptr),
          [exp] "r" (expected),
          [new] "r" (new),
        : .{ .memory = true });
}

test "Value(u64) and Value(i64)" {
    var a: Value(u64) = .init(5);
    try std.testing.expectEqual(5, a.fetchAdd(3, .monotonic));
    try std.testing.expectEqual(8, a.load(.monotonic));
    _ = a.fetchMin(2, .monotonic);
    try std.testing.expectEqual(2, a.load(.monotonic));
    var b: Value(i64) = .init(-1);
    _ = b.fetchMax(4, .monotonic);
    try std.testing.expectEqual(4, b.swap(7, .monotonic));
}
