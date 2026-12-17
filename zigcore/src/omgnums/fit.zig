//! A fitted leave: a linear model of a census's leaves, by least squares,
//! for the leaves the census didn't value (omgnums/DESIGN.md, "Leaves by
//! census"). A leave's features are its size, each kind's number of
//! copies, and each pair of kinds it holds; its value is the sum of their
//! weights.

const std = @import("std");
const Allocator = std.mem.Allocator;
const tiles = @import("tiles.zig");
const leave = @import("leave.zig");
const Rack = tiles.Rack;

const nk = tiles.num_kinds;
const max_leave = leave.max_leave;

const size_base = 0;
const copies_base = size_base + max_leave;
const pair_base = copies_base + nk * max_leave;
/// Size 1 to 7; a kind held 1 to 7 times; a pair of kinds held.
pub const num_features = pair_base + nk * (nk - 1) / 2;
/// The most features a leave has: its size, its kinds, their pairs.
const max_active = 1 + max_leave + max_leave * (max_leave - 1) / 2;

fn pairIndex(i: usize, j: usize) usize {
    std.debug.assert(i < j);
    return pair_base + i * (2 * nk - i - 1) / 2 + (j - i - 1);
}

/// A leave's features (each worth 1), or none for the empty leave.
fn features(r: *const Rack, out: *[max_active]u16) usize {
    var kinds: [max_leave]usize = undefined;
    var nkinds: usize = 0;
    var size: usize = 0;
    var n: usize = 0;
    for (r.*, 0..) |c, k| if (c > 0) {
        kinds[nkinds] = k;
        nkinds += 1;
        size += c;
        out[1 + n] = @intCast(copies_base + k * max_leave + (c - 1));
        n += 1;
    };
    if (size == 0) return 0;
    out[0] = @intCast(size_base + size - 1);
    n += 1;
    for (0..nkinds) |a| for (a + 1..nkinds) |b| {
        out[n] = @intCast(pairIndex(kinds[a], kinds[b]));
        n += 1;
    };
    return n;
}

/// The model's weights, in points.
pub const Model = struct {
    w: [num_features]f64,

    /// In thousandths of a point, as leaves are.
    pub fn value(m: *const Model, r: *const Rack) i32 {
        var f: [max_active]u16 = undefined;
        var v: f64 = 0;
        for (f[0..features(r, &f)]) |i| v += m.w[i];
        return @intFromFloat(@round(v * @as(f64, @floatFromInt(leave.scale))));
    }

    /// What a size, a kind's copies, a pair adds.
    pub fn size(m: *const Model, n: usize) f64 {
        return m.w[size_base + n - 1];
    }
    pub fn copies(m: *const Model, k: usize, c: usize) f64 {
        return m.w[copies_base + k * max_leave + (c - 1)];
    }
    pub fn pair(m: *const Model, i: usize, j: usize) f64 {
        return m.w[if (i < j) pairIndex(i, j) else pairIndex(j, i)];
    }
};

/// Root-mean-square errors, in points, of leaves held out of the fit,
/// by size, the model's and the heuristic's.
pub const Check = struct {
    n: [max_leave + 1]u64 = @splat(0),
    model: [max_leave + 1]f64 = @splat(0),
    heuristic: [max_leave + 1]f64 = @splat(0),
};

pub const Options = struct {
    /// Added to the diagonal: keeps weights the leaves say little about
    /// near 0.
    ridge: f64 = 1,
    /// Hold out every n-th valued leave by rank and check the fit on
    /// them (0: none).
    hold_out: u32 = 0,
};

/// Every set of 0 to 7 tiles, to `visit(ctx, rack)`.
fn eachLeave(ctx: anytype, comptime visit: fn (@TypeOf(ctx), *const Rack) void) void {
    var r: Rack = @splat(0);
    walk(ctx, visit, &r, 0, max_leave);
}

fn walk(ctx: anytype, comptime visit: fn (@TypeOf(ctx), *const Rack) void, r: *Rack, k: usize, left: usize) void {
    if (k == nk) return visit(ctx, r);
    for (0..left + 1) |c| {
        r[k] = @intCast(c);
        walk(ctx, visit, r, k + 1, left - c);
    }
    r[k] = 0;
}

fn isHeldOut(rank: u32, opts: Options) bool {
    return opts.hold_out > 0 and rank % opts.hold_out == 0;
}

/// Fits the model to `t`'s valued leaves (the empty one, 0 by
/// definition, aside), and checks it on those held out.
pub fn fit(gpa: Allocator, t: *const leave.Table, opts: Options, check: ?*Check) !Model {
    const n = num_features;
    const a = try gpa.alloc(f64, n * n);
    defer gpa.free(a);
    @memset(a, 0);
    var b: [n]f64 = @splat(0);
    const Acc = struct {
        t: *const leave.Table,
        opts: Options,
        a: []f64,
        b: *[n]f64,
        fn visit(s: *const @This(), r: *const Rack) void {
            const i = leave.rank(r).?;
            const v = s.t.values[i];
            if (v == leave.Table.unvalued or isHeldOut(i, s.opts)) return;
            var f: [max_active]u16 = undefined;
            const fs = f[0..features(r, &f)];
            const y = points(v);
            for (fs) |p| {
                s.b[p] += y;
                for (fs) |q| s.a[@as(usize, p) * n + q] += 1;
            }
        }
    };
    const acc: Acc = .{ .t = t, .opts = opts, .a = a, .b = &b };
    eachLeave(&acc, Acc.visit);
    for (0..n) |i| a[i * n + i] += opts.ridge;
    try choleskySolve(a, n, &b);
    const m: Model = .{ .w = b };

    if (check) |c| {
        c.* = .{};
        const Chk = struct {
            t: *const leave.Table,
            opts: Options,
            m: *const Model,
            c: *Check,
            fn visit(s: *const @This(), r: *const Rack) void {
                const i = leave.rank(r).?;
                const v = s.t.values[i];
                if (v == leave.Table.unvalued or !isHeldOut(i, s.opts)) return;
                var size: usize = 0;
                for (r.*) |x| size += x;
                if (size == 0) return;
                const dm = points(s.m.value(r)) - points(v);
                const dh = points(leave.weighted(&s.t.fallback, r)) - points(v);
                s.c.n[size] += 1;
                s.c.model[size] += dm * dm;
                s.c.heuristic[size] += dh * dh;
            }
        };
        const chk: Chk = .{ .t = t, .opts = opts, .m = &m, .c = c };
        eachLeave(&chk, Chk.visit);
        for (0..max_leave + 1) |s| if (c.n[s] > 0) {
            const k: f64 = @floatFromInt(c.n[s]);
            c.model[s] = @sqrt(c.model[s] / k);
            c.heuristic[s] = @sqrt(c.heuristic[s] / k);
        };
    }
    return m;
}

/// Gives every unvalued leave of `t` the model's value; returns how many.
pub fn fill(t: *leave.Table, m: *const Model) usize {
    const Fill = struct {
        t: *leave.Table,
        m: *const Model,
        n: usize = 0,
        fn visit(s: *@This(), r: *const Rack) void {
            const i = leave.rank(r).?;
            if (s.t.values[i] != leave.Table.unvalued) return;
            s.t.values[i] = s.m.value(r);
            s.n += 1;
        }
    };
    var f: Fill = .{ .t = t, .m = m };
    eachLeave(&f, Fill.visit);
    return f.n;
}

fn points(v: i32) f64 {
    return @as(f64, @floatFromInt(v)) / @as(f64, @floatFromInt(leave.scale));
}

/// Solves a x = b for symmetric positive definite `a` (row-major n×n,
/// overwritten), x into `b`.
fn choleskySolve(a: []f64, n: usize, b: []f64) error{NotPositiveDefinite}!void {
    for (0..n) |j| {
        var d = a[j * n + j];
        for (0..j) |k| d -= a[j * n + k] * a[j * n + k];
        if (d <= 0) return error.NotPositiveDefinite;
        const l = @sqrt(d);
        a[j * n + j] = l;
        for (j + 1..n) |i| {
            var s = a[i * n + j];
            for (0..j) |k| s -= a[i * n + k] * a[j * n + k];
            a[i * n + j] = s / l;
        }
    }
    for (0..n) |i| {
        var s = b[i];
        for (0..i) |k| s -= a[i * n + k] * b[k];
        b[i] = s / a[i * n + i];
    }
    var i = n;
    while (i > 0) {
        i -= 1;
        var s = b[i];
        for (i + 1..n) |k| s -= a[k * n + i] * b[k];
        b[i] = s / a[i * n + i];
    }
}

const testing = std.testing;

test "features: a leave's size, kinds' copies and pairs" {
    var f: [max_active]u16 = undefined;
    try testing.expectEqual(0, features(&@as(Rack, @splat(0)), &f));
    const r = try tiles.parseRack("==1+");
    const fs = f[0..features(&r, &f)];
    // Size 4; `1` once, `+` once, `=` twice; three pairs.
    try testing.expectEqual(1 + 3 + 3, fs.len);
    try testing.expectEqual(size_base + 3, fs[0]);
    var seen: [num_features]bool = @splat(false);
    for (fs) |i| {
        try testing.expect(i < num_features);
        try testing.expect(!seen[i]);
        seen[i] = true;
    }
    const seven = try tiles.parseRack("?123456");
    try testing.expectEqual(max_active, features(&seven, &f));
}

test "a model of the values it's fitted to finds the held-out ones" {
    const gpa = testing.allocator;
    var t: leave.Table = try .init(gpa);
    defer t.deinit(gpa);
    // Each kind is worth its number in points, each pair one point less,
    // a second copy two less, for every leave of up to 4 tiles.
    const Set = struct {
        t: *leave.Table,
        fn truth(r: *const Rack) f64 {
            var v: f64 = 0;
            var kinds: f64 = 0;
            for (r.*, 0..) |c, k| if (c > 0) {
                v += @floatFromInt(k);
                if (c > 1) v -= 2;
                kinds += 1;
            };
            return v - kinds * (kinds - 1) / 2;
        }
        fn visit(s: *const @This(), r: *const Rack) void {
            var size: usize = 0;
            for (r.*) |c| size += c;
            if (size == 0 or size > 4) return;
            s.t.values[leave.rank(r).?] = @intFromFloat(@round(truth(r) * 1000));
        }
    };
    t.values[0] = 0;
    eachLeave(&Set{ .t = &t }, Set.visit);
    const four = try tiles.parseRack("12=?");
    t.values[leave.rank(&four).?] = leave.Table.unvalued;
    var c: Check = .{};
    const m = try fit(gpa, &t, .{ .ridge = 1e-6, .hold_out = 7 }, &c);
    for (1..5) |s| {
        try testing.expect(c.n[s] > 0);
        try testing.expect(c.model[s] < 0.01);
    }
    const before = t.valued();
    try testing.expectEqual(t.values.len - before, fill(&t, &m));
    try testing.expectEqual(t.values.len, t.valued());
    // A leave of a size it was fitted to, left out, takes its value.
    try testing.expectApproxEqAbs(Set.truth(&four), points(t.value(&four)), 0.01);
}

test "a symmetric positive definite system solves" {
    var a = [_]f64{ 4, 2, 2, 3 };
    var b = [_]f64{ 10, 8 };
    try choleskySolve(&a, 2, &b);
    try testing.expectApproxEqAbs(1.75, b[0], 1e-12);
    try testing.expectApproxEqAbs(1.5, b[1], 1e-12);
}
