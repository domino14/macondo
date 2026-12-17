//! The pre-endgame's practical model (peg.Options.model): both sides solve
//! it, each from what they can see.
//!
//! - A player on turn with tiles in the bag values every play over every
//!   ordering of the tiles they can't see, all equally likely, the other
//!   side answering the same way at its own turns, down to the empty bag and
//!   its endgame. They make the play with the most points (a win 1, a draw
//!   half).
//! - Plays tied for best are each made as often as the others, so what an
//!   ordering comes to is the average over them: a chance to win, not a win
//!   or a loss.
//!
//! What a player decides depends only on their information state: the
//! board, their rack, the tiles they can't see, the spread and the
//! scoreless turns. Each state is solved once and kept (Cache) with its
//! value for every ordering, so a play of the root costs one solve for each
//! rack the opponent can hold, not for each ordering of the bag.
//!
//! The tiles are all a player goes by: what the other side's plays say
//! about its rack isn't used (all orderings stay equally likely). The
//! pessimistic model, the positions and the endgames are peg.zig's.

const std = @import("std");
const atomic64 = @import("../atomic.zig");
const Allocator = std.mem.Allocator;
const tiles = @import("../data/tiles.zig");
const Move = @import("../board/move.zig").Move;
const peg = @import("peg.zig");
const MachineLetter = tiles.MachineLetter;
const Node = peg.Node;
const Thread = peg.Thread;
const Perm = peg.Perm;
const Play = peg.Play;
const Chance = peg.Chance;
const Error = peg.Error;
const max_alpha = tiles.max_alphabet_size;

/// Points closer than this are tied: sums of averages aren't exact.
pub const eps = 1e-3;
/// The plays tied for best that a state keeps, for an explanation (its
/// values are over all of them).
pub const max_listed = 8;
/// Past this many bytes, the states solved aren't kept.
const max_cache_bytes = 2 << 30;

/// What the player on turn found at an information state.
pub const Entry = struct {
    /// The chances of the player on turn for each ordering of the tiles
    /// they can't see, in the order peg.permutations makes them.
    values: []Chance,
    /// The best play's points, out of `total` orderings.
    points: f64,
    total: f64,
    /// How many plays tie for best. A play that wins every ordering ends
    /// the search for others: then at least this many.
    tied: u32,
    /// The first of them.
    plays: []Move,

    fn destroy(e: *Entry, gpa: Allocator) void {
        gpa.free(e.values);
        gpa.free(e.plays);
        gpa.destroy(e);
    }

    fn size(e: *const Entry) u64 {
        return @sizeOf(Entry) + 64 + e.values.len * @sizeOf(Chance) + e.plays.len * @sizeOf(Move);
    }
};

const Shard = struct {
    mutex: std.Io.Mutex = .init,
    map: std.AutoHashMapUnmanaged(u128, *Entry) = .empty,
};

/// The information states solved. A caller can keep it from one solve to
/// the next (peg.Options.practical_cache): an eventuality after its play's
/// solve finds everything. The solver clears it when a depth starts with
/// other endgames, other passes or another root (as peg.NestedCache).
pub const Cache = struct {
    shards: [64]Shard = @splat(.{}),
    bytes: atomic64.Value(u64) = .init(0),
    plies: u32 = 0,
    skip_deep_pass: bool = false,
    root: u64 = 0,

    pub fn deinit(self: *Cache, gpa: Allocator) void {
        self.clear(gpa);
        for (&self.shards) |*s| s.map.deinit(gpa);
        self.* = undefined;
    }

    pub fn clear(self: *Cache, gpa: Allocator) void {
        for (&self.shards) |*s| {
            var it = s.map.valueIterator();
            while (it.next()) |e| e.*.destroy(gpa);
            s.map.clearRetainingCapacity();
        }
        self.bytes.store(0, .monotonic);
    }

    /// The states held.
    pub fn count(self: *const Cache) usize {
        var n: usize = 0;
        for (&self.shards) |*s| n += s.map.count();
        return n;
    }

    pub fn ready(self: *Cache, gpa: Allocator, plies: u32, skip: bool, root: u64) void {
        if (self.plies == plies and self.skip_deep_pass == skip and self.root == root) return;
        self.clear(gpa);
        self.plies = plies;
        self.skip_deep_pass = skip;
        self.root = root;
    }
};

/// A state's entry, and whether the cache keeps it or whoever asked does.
const Held = struct {
    e: *Entry,
    owned: bool,

    fn release(h: Held, gpa: Allocator) void {
        if (h.owned) h.e.destroy(gpa);
    }
};

fn lock(p: *peg.Solver, m: *std.Io.Mutex) void {
    if (p.io) |io| m.lockUncancelable(io);
}

fn unlock(p: *peg.Solver, m: *std.Io.Mutex) void {
    if (p.io) |io| m.unlock(io);
}

/// What the player on turn at `n` can't see, by letter.
fn unseenOf(n: *const Node) [max_alpha]u8 {
    var c = n.pos.racks[1].counts;
    for (n.bag.slice()) |ml| c[ml] += 1;
    return c;
}

fn keyOf(p: *const peg.Solver, n: *const Node, unseen: *const [max_alpha]u8) u128 {
    const dim = n.pos.board.dim;
    const b = p.zobrist.boardHash(n.pos.board.squares[0 .. dim * dim]);
    const spread: i32 = n.pos.scores[0] - n.pos.scores[1];
    var out: [2]u64 = undefined;
    for (&out, 1..) |*o, seed| {
        var h: std.hash.Wyhash = .init(seed);
        h.update(std.mem.asBytes(&b));
        h.update(&n.pos.racks[0].counts);
        h.update(unseen);
        h.update(std.mem.asBytes(&spread));
        h.update(&.{n.scoreless});
        o.* = h.final();
    }
    return @bitCast(out);
}

/// The orderings of what a player can't see, in groups: those with the
/// same tiles in the bag, so the same rack for the other side. A play
/// leads all of a group to the same position (it empties the bag) or to
/// the same information state of the other side.
const Groups = struct {
    perms: []Perm,
    /// The first ordering of each group, and the next one in an ordering's
    /// group (maxInt: none).
    reps: []u32,
    next: []u32,
    total: f64,

    fn init(gpa: Allocator, unseen: *const [max_alpha]u8, bag: usize) Allocator.Error!Groups {
        var perms: std.ArrayList(Perm) = .empty;
        errdefer perms.deinit(gpa);
        try peg.permutations(gpa, unseen, bag, &perms);
        const own = try perms.toOwnedSlice(gpa);
        errdefer gpa.free(own);
        return of(gpa, own, unseen);
    }

    /// The groups of `perms` (every ordering drawn from `unseen`); they are
    /// the groups' after.
    fn of(gpa: Allocator, perms: []Perm, unseen: *const [max_alpha]u8) Allocator.Error!Groups {
        const next = try gpa.alloc(u32, perms.len);
        errdefer gpa.free(next);
        const last = try gpa.alloc(u32, perms.len);
        defer gpa.free(last);
        var reps: std.ArrayList(u32) = .empty;
        errdefer reps.deinit(gpa);
        var total: f64 = 0;
        for (perms, 0..) |*q, i| {
            total += @floatFromInt(q.count);
            next[i] = none;
            // A group's first ordering has its tiles in order.
            var d = q.draw;
            std.sort.insertion(MachineLetter, d.tiles[0..d.len], {}, std.sort.asc(MachineLetter));
            const r = rank(unseen, d.slice());
            if (r == i) {
                try reps.append(gpa, @intCast(i));
            } else next[last[r]] = @intCast(i);
            last[r] = @intCast(i);
        }
        return .{ .perms = perms, .reps = try reps.toOwnedSlice(gpa), .next = next, .total = total };
    }

    fn deinit(self: *Groups, gpa: Allocator) void {
        gpa.free(self.perms);
        gpa.free(self.reps);
        gpa.free(self.next);
    }

    const none = std.math.maxInt(u32);
};

const Cand = struct { move: Move, est: f64, empties: bool };

/// An information state being solved, by the thread that came to it and any
/// that have run out of work, each taking its next play (Run.loop).
const Info = struct {
    node: Node,
    unseen: [max_alpha]u8,
    groups: Groups,
    cands: []Cand,
    next: std.atomic.Value(usize) = .init(0),
    /// The fewest points a play loses so far (an f64's bits).
    min_lost: atomic64.Value(u64) = .init(@bitCast(std.math.inf(f64))),
    mutex: std.Io.Mutex = .init,
    /// Over the plays tied for best: the sum of their chances by ordering.
    win: []f64,
    loss: []f64,
    tied: u32 = 0,
    /// The first of them, by their place in `cands`, whatever order the
    /// threads solve them in.
    listed: [max_listed]usize = undefined,
    /// For the threads that help (under Run.mutex): the play of the root
    /// it is below, and the level of its node.
    play: ?*Play = null,
    level: usize = 0,
    helpers: usize = 0,
    failed: bool = false,
    link: ?*Info = null,

    fn init(gpa: Allocator, p: *peg.Solver, t: *Thread, level: usize) Error!Info {
        const n = &t.nodes[level];
        const unseen = unseenOf(n);
        var groups = try Groups.init(gpa, &unseen, n.bag.len);
        errdefer groups.deinit(gpa);
        // The plays: those that empty the bag first (one endgame for each
        // rack, and they set the bar), best by score plus leave; the pass,
        // whose value is the whole state again for the other side, last.
        const all = try t.genAll(n, level);
        var cands: std.ArrayList(Cand) = .empty;
        errdefer cands.deinit(gpa);
        try cands.ensureTotalCapacityPrecise(gpa, all.len);
        for (all) |*m| {
            if (m.kind == .pass and p.opts.skip_deep_pass and n.scoreless == 0 and all.len > 1) continue;
            cands.appendAssumeCapacity(.{ .move = m.*, .est = peg.estimate(n, m), .empties = m.kind == .play and m.tiles_played >= n.bag.len });
        }
        std.sort.block(Cand, cands.items, {}, struct {
            fn lt(_: void, a: Cand, b: Cand) bool {
                if (a.empties != b.empties) return a.empties;
                const pa = a.move.kind == .pass;
                if (pa != (b.move.kind == .pass)) return !pa;
                return a.est > b.est;
            }
        }.lt);
        const win = try gpa.alloc(f64, groups.perms.len);
        errdefer gpa.free(win);
        const loss = try gpa.alloc(f64, groups.perms.len);
        errdefer gpa.free(loss);
        return .{ .node = n.*, .unseen = unseen, .groups = groups, .cands = try cands.toOwnedSlice(gpa), .win = win, .loss = loss };
    }

    fn deinit(self: *Info, gpa: Allocator) void {
        self.groups.deinit(gpa);
        gpa.free(self.cands);
        gpa.free(self.win);
        gpa.free(self.loss);
    }

    fn minLost(self: *const Info) f64 {
        return @bitCast(self.min_lost.load(.monotonic));
    }

    fn entry(self: *const Info, gpa: Allocator) Allocator.Error!*Entry {
        const values = try gpa.alloc(Chance, self.win.len);
        errdefer gpa.free(values);
        const n: f64 = @floatFromInt(self.tied);
        for (values, self.win, self.loss) |*v, w, l| v.* = .{ .win = @floatCast(w / n), .loss = @floatCast(l / n) };
        const plays = try gpa.alloc(Move, @min(self.tied, max_listed));
        errdefer gpa.free(plays);
        for (plays, self.listed[0..plays.len]) |*m, i| m.* = self.cands[i].move;
        const e = try gpa.create(Entry);
        e.* = .{ .values = values, .points = self.groups.total - self.minLost(), .total = self.groups.total, .tied = self.tied, .plays = plays };
        return e;
    }
};

/// What the player on turn at the node of `level` finds, from the cache or
/// solved, with the help of threads that have nothing else to do. The node
/// is left as it was.
fn stateOf(p: *peg.Solver, t: *Thread, level: usize) Error!Held {
    const gpa = p.gpa;
    const n = &t.nodes[level];
    const cache = p.practicalCache();
    const key = keyOf(p, n, &unseenOf(n));
    const shard = &cache.shards[@intCast(key % cache.shards.len)];
    {
        lock(p, &shard.mutex);
        defer unlock(p, &shard.mutex);
        if (shard.map.get(key)) |e| return .{ .e = e, .owned = false };
    }
    const e = blk: {
        var info = try Info.init(gpa, p, t, level);
        defer info.deinit(gpa);
        const shared = if (p.io != null) t.run else null;
        if (shared) |r| r.open(&info, t, level);
        const res = work(p, t, level, &info);
        if (shared) |r| r.close(&info);
        try res;
        if (info.failed) return error.Stopped;
        if (p.stop) |st| if (st.load(.monotonic)) return error.Stopped;
        if (t.cancel.load(.monotonic)) return error.Stopped;
        break :blk try info.entry(gpa);
    };
    errdefer e.destroy(gpa);
    if (cache.bytes.load(.monotonic) > max_cache_bytes) return .{ .e = e, .owned = true };
    lock(p, &shard.mutex);
    defer unlock(p, &shard.mutex);
    const gop = try shard.map.getOrPut(gpa, key);
    // Another thread may have solved it meanwhile, to the same values.
    if (gop.found_existing) e.destroy(gpa) else {
        gop.value_ptr.* = e;
        _ = cache.bytes.fetchAdd(e.size(), .monotonic);
    }
    return .{ .e = gop.value_ptr.*, .owned = false };
}

/// Solves plays of `info` (the state at the node of `level`) until none is
/// left.
fn work(p: *peg.Solver, t: *Thread, level: usize, info: *Info) Error!void {
    const gpa = p.gpa;
    const np = info.groups.perms.len;
    const cur = try gpa.alloc(Chance, np);
    defer gpa.free(cur);
    // The groups in the order they are tried: those that have cost this
    // thread's plays the most first, so a play that can't be best is given
    // up early.
    const order = try gpa.dupe(u32, info.groups.reps);
    defer gpa.free(order);
    const cost = try gpa.alloc(f64, np);
    defer gpa.free(cost);
    @memset(cost, 0);
    while (true) {
        const i = info.next.fetchAdd(1, .monotonic);
        if (i >= info.cands.len) return;
        const m = &info.cands[i].move;
        const lost = try playValues(p, t, level, info, m, order, cur, cost);
        std.sort.insertion(u32, order, cost, struct {
            fn lt(c: []const f64, a: u32, b: u32) bool {
                return c[a] > c[b];
            }
        }.lt);
        lock(p, &info.mutex);
        defer unlock(p, &info.mutex);
        const min = info.minLost();
        if (lost > min + eps) continue;
        if (lost < min - eps) {
            info.min_lost.store(@bitCast(lost), .monotonic);
            info.tied = 0;
            @memset(info.win, 0);
            @memset(info.loss, 0);
        }
        for (cur, info.win, info.loss) |c, *w, *l| {
            w.* += c.win;
            l.* += c.loss;
        }
        var at: usize = @min(info.tied, max_listed);
        while (at > 0 and info.listed[at - 1] > i) : (at -= 1) {
            if (at < max_listed) info.listed[at] = info.listed[at - 1];
        }
        if (at < max_listed) info.listed[at] = i;
        info.tied += 1;
        // It wins them all: any other that does has the same values.
        if (lost < eps) info.next.store(info.cands.len, .monotonic);
    }
}

/// Play `m`'s chances for each ordering of the state at the node of `level`
/// into `out`, and the points it loses in all: given up, `out` partial, once
/// they pass the best play's. `cost` adds up each group's.
fn playValues(p: *peg.Solver, t: *Thread, level: usize, info: *const Info, m: *const Move, order: []const u32, out: []Chance, cost: []f64) Error!f64 {
    const n = &t.nodes[level];
    const child = &t.nodes[level + 1];
    const perms = info.groups.perms;
    const saved_bag = n.bag;
    const saved_opp = n.pos.racks[1];
    defer {
        n.bag = saved_bag;
        n.pos.racks[1] = saved_opp;
    }
    const k: usize = if (m.kind == .play) @min(m.tiles_played, saved_bag.len) else 0;
    var lost: f64 = 0;
    for (order, 0..) |g, gi| {
        if (p.stop) |st| if (st.load(.monotonic)) return error.Stopped;
        if (t.cancel.load(.monotonic)) return error.Stopped;
        const perm = &perms[g];
        var opp: tiles.Rack = .{ .counts = info.unseen };
        for (perm.draw.slice()) |ml| opp.counts[ml] -= 1;
        for (opp.counts) |c| opp.num_tiles += c;
        if (gi == 0 or m.kind == .pass) {
            n.bag = perm.draw;
            n.pos.racks[1] = opp;
            peg.play(n, child, m);
        } else {
            // The board is as it was: only the racks and the bag change.
            child.pos.racks[0] = opp;
            child.pos.racks[1] = m.leave(&n.pos.racks[0], n.pos.dist);
            for (perm.draw.slice()[0..k]) |ml| child.pos.racks[1].add(ml);
            child.bag.len = @intCast(perm.draw.len - k);
            @memcpy(child.bag.tiles[0..child.bag.len], perm.draw.slice()[k..]);
        }
        const before = lost;
        try below(p, t, level + 1, perms, info.groups.next, g, k, out);
        var j = g;
        while (j != Groups.none) : (j = info.groups.next[j]) {
            lost += (1 - out[j].points()) * @as(f64, @floatFromInt(perms[j].count));
        }
        cost[g] += lost - before;
        if (lost > info.minLost() + eps) return lost;
    }
    return lost;
}

/// The chances of whoever moved to the node of `level`, for each ordering of
/// group `g` (the node's is its first), into `out`: the endgame's result if
/// the bag is empty (or the game over), else what the player on turn there
/// does. The move drew `k` tiles.
fn below(p: *peg.Solver, t: *Thread, level: usize, perms: []const Perm, next: []const u32, g: u32, k: usize, out: []Chance) Error!void {
    const child = &t.nodes[level];
    var j = g;
    if (child.over or child.bag.len == 0) {
        const us = try p.evaluate(t, child, false);
        // `us` is the solving player's; the mover is the one not on turn.
        const c: Chance = .of(if (child.us) -us else us);
        while (j != Groups.none) : (j = next[j]) out[j] = c;
        return;
    }
    const held = try stateOf(p, t, level);
    defer held.release(p.gpa);
    const unseen = unseenOf(child);
    while (j != Groups.none) : (j = next[j]) {
        out[j] = held.e.values[rank(&unseen, perms[j].draw.slice()[k..])].flip();
    }
}

/// The plays of the root being solved: each play's groups are the jobs,
/// play by play; a thread with none left helps with the states others are
/// solving.
pub const Run = struct {
    p: *peg.Solver,
    plays: []Play,
    /// The plays to solve, in the order they are.
    queue: []usize,
    groups: Groups,
    /// The points each group has cost the plays so far, and in how many.
    cost: []f64,
    tries: []f64,
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    /// The play whose groups are being handed out (its place in `queue`),
    /// its groups in the order they are, and the next.
    at: usize = 0,
    order: []u32,
    next: usize = 0,
    active: usize = 0,
    /// Threads waiting for something to do, or for those helping them.
    waiting: usize = 0,
    infos: ?*Info = null,
    /// The play each thread is on, to stop it if the play is cut.
    on: []?*Play,
    /// The fewest points a play can still end up losing.
    bound: f64 = std.math.inf(f64),
    err: ?Error = null,

    const Job = struct { play: *Play, group: u32 };

    /// The next job, null if there are none left. Under the mutex.
    fn take(r: *Run) ?Job {
        while (r.err == null and r.at < r.queue.len) {
            const p = &r.plays[r.queue[r.at]];
            if (r.next == 0) {
                for (r.order, r.groups.reps) |*o, g| o.* = g;
                std.sort.block(u32, r.order, r, struct {
                    fn mean(x: *const Run, g: u32) f64 {
                        return if (x.tries[g] > 0) x.cost[g] / x.tries[g] else 0;
                    }
                    fn lt(x: *const Run, a: u32, b: u32) bool {
                        return mean(x, a) > mean(x, b);
                    }
                }.lt);
                r.cutIfBeaten(p);
            }
            if (r.next == r.order.len or p.cut.load(.monotonic)) {
                // A cut play's groups are done with.
                _ = r.p.jobs_done.fetchAdd(r.order.len - r.next, .monotonic);
                r.at += 1;
                r.next = 0;
                continue;
            }
            const g = r.order[r.next];
            r.next += 1;
            return .{ .play = p, .group = g };
        }
        return null;
    }

    /// Cuts play `p`, and stops the threads on it, if a cutoff says so.
    /// Under the mutex.
    fn cutIfBeaten(r: *Run, p: *Play) void {
        const o = &r.p.opts;
        if (p.cut.load(.monotonic) or r.p.isAlso(&p.move)) return;
        if (!(o.early_cutoff and p.lost > r.bound + eps) and !(o.skip_loss and p.lost_one)) return;
        p.cut.store(true, .monotonic);
        for (r.on, r.p.threads) |on, t| {
            if (on == p) t.cancel.store(true, .monotonic);
        }
    }

    /// Thread `t` is on play `p` (null: on none). Under the mutex.
    fn setOn(r: *Run, t: *Thread, p: ?*Play) void {
        r.on[t.index] = p;
        t.cancel.store(false, .monotonic);
    }

    fn fail(r: *Run, err: Error) void {
        if (r.err == null) r.err = err;
    }

    fn loop(r: *Run, t: *Thread) void {
        const p = r.p;
        t.run = r;
        defer t.run = null;
        lock(p, &r.mutex);
        defer unlock(p, &r.mutex);
        while (true) {
            if (r.take()) |job| {
                r.active += 1;
                r.setOn(t, job.play);
                unlock(p, &r.mutex);
                const res = r.solve(t, job);
                lock(p, &r.mutex);
                r.active -= 1;
                const cancelled = t.cancel.load(.monotonic) or job.play.cut.load(.monotonic);
                r.setOn(t, null);
                _ = p.jobs_done.fetchAdd(1, .monotonic);
                if (res) |_| r.settle(job) else |err| {
                    if (err != error.Stopped or !cancelled or r.stopped()) r.fail(err);
                }
                if (p.io) |io| r.cond.broadcast(io);
                continue;
            }
            if (r.active == 0 or r.err != null) return;
            // Help with a state another thread is solving: the one nearest
            // the root, whose plays are the most work.
            var it = r.infos;
            var most: ?*Info = null;
            while (it) |x| : (it = x.link) {
                if (x.next.load(.monotonic) >= x.cands.len or x.play.?.cut.load(.monotonic)) continue;
                if (most == null or x.level < most.?.level) most = x;
            }
            const info = most orelse {
                r.waiting += 1;
                r.cond.waitUncancelable(p.io.?, &r.mutex);
                r.waiting -= 1;
                continue;
            };
            info.helpers += 1;
            r.setOn(t, info.play);
            unlock(p, &r.mutex);
            t.nodes[info.level] = info.node;
            const res = work(p, t, info.level, info);
            lock(p, &r.mutex);
            const cancelled = t.cancel.load(.monotonic);
            r.setOn(t, null);
            info.helpers -= 1;
            res catch |err| {
                info.failed = true;
                if (err != error.Stopped or !cancelled or r.stopped()) r.fail(err);
            };
            r.cond.broadcast(p.io.?);
        }
    }

    fn stopped(r: *const Run) bool {
        return if (r.p.stop) |st| st.load(.monotonic) else false;
    }

    /// Thread `t` starts to solve `info`, the state at its node of `level`:
    /// others can help.
    fn open(r: *Run, info: *Info, t: *Thread, level: usize) void {
        lock(r.p, &r.mutex);
        defer unlock(r.p, &r.mutex);
        info.play = r.on[t.index];
        info.level = level;
        info.link = r.infos;
        r.infos = info;
        if (r.waiting > 0) r.cond.broadcast(r.p.io.?);
    }

    /// Its solver is through with `info`: waits for those helping.
    fn close(r: *Run, info: *Info) void {
        lock(r.p, &r.mutex);
        defer unlock(r.p, &r.mutex);
        var at = &r.infos;
        while (at.*) |x| : (at = &x.link) {
            if (x != info) continue;
            at.* = x.link;
            break;
        }
        r.waiting += 1;
        defer r.waiting -= 1;
        while (info.helpers > 0) r.cond.waitUncancelable(r.p.io.?, &r.mutex);
    }

    fn solve(r: *Run, t: *Thread, job: Job) Error!void {
        const p = r.p;
        p.rootNode(&r.groups.perms[job.group], &t.nodes[0]);
        peg.play(&t.nodes[0], &t.nodes[1], &job.play.move);
        try below(p, t, 1, r.groups.perms, r.groups.next, job.group, p.drawn(&job.play.move), job.play.chances);
    }

    /// `job` is done: its orderings count. Under the mutex.
    fn settle(r: *Run, job: Job) void {
        const pl = job.play;
        var lost: f64 = 0;
        var weight: f64 = 0;
        var j = job.group;
        while (j != Groups.none) : (j = r.groups.next[j]) {
            const c = pl.chances[j];
            const ct = r.groups.perms[j].count;
            pl.acc.rows[j] = .{ .outcome = c.outcome(), .count = ct, .finalized = true };
            if (c.outcome() == .loss) pl.lost_one = true;
            lost += (1 - c.points()) * @as(f64, @floatFromInt(ct));
            weight += @floatFromInt(ct);
        }
        pl.lost += lost;
        pl.settled += weight;
        r.cost[job.group] += lost;
        r.tries[job.group] += 1;
        r.bound = @min(r.bound, pl.lost + r.groups.total - pl.settled);
        r.cutIfBeaten(pl);
        for (r.on) |on| if (on) |q| r.cutIfBeaten(q);
    }
};

/// Solves `plays`, the candidates of the root (but those peg.Solver.skipped
/// leaves out), over the solver's orderings: each play's chances for each,
/// its points and whether it was cut.
pub fn solvePlays(p: *peg.Solver, plays: []Play) Error!void {
    const gpa = p.gpa;
    var queue: std.ArrayList(usize) = .empty;
    defer queue.deinit(gpa);
    // The plays that empty the bag first, at a first depth: they cost
    // little and set the bar. A later depth starts from the best.
    const ranked = p.plies > 1 and p.opts.iterative_deepening;
    for ([_]bool{ true, false }) |empties| {
        for (plays, 0..) |*pl, i| {
            if (p.skipped(pl)) continue;
            if (if (ranked) !empties else p.emptiesBag(&pl.move) != empties) continue;
            try queue.append(gpa, i);
        }
    }
    const counts = p.maybe_in_bag;
    const perms = try gpa.dupe(Perm, p.perms.items);
    var groups = blk: {
        errdefer gpa.free(perms);
        break :blk if (p.opts.eventuality != null) Groups{
            .perms = perms,
            .reps = try gpa.dupe(u32, &.{0}),
            .next = try gpa.dupe(u32, &.{Groups.none}),
            .total = @floatFromInt(perms[0].count),
        } else try Groups.of(gpa, perms, &counts);
    };
    defer groups.deinit(gpa);
    const np = perms.len;
    const nums = try gpa.alloc(f64, 2 * np);
    defer gpa.free(nums);
    @memset(nums, 0);
    const order = try gpa.alloc(u32, groups.reps.len);
    defer gpa.free(order);
    const on = try gpa.alloc(?*Play, p.threads.len);
    defer gpa.free(on);
    @memset(on, null);
    var r: Run = .{
        .p = p,
        .plays = plays,
        .queue = queue.items,
        .groups = groups,
        .cost = nums[0..np],
        .tries = nums[np..],
        .order = order,
        .on = on,
    };
    p.jobs_done.store(0, .monotonic);
    p.jobs_unit.store(@backingInt(peg.JobUnit.racks), .monotonic);
    p.jobs_tiebreak.store(false, .monotonic);
    p.jobs_total.store(queue.items.len * order.len, .monotonic);
    if (p.io) |io| {
        var group: std.Io.Group = .init;
        for (p.threads[1..]) |t| group.concurrent(io, Run.loop, .{ &r, t }) catch break;
        r.loop(p.threads[0]);
        group.await(io) catch {};
    } else r.loop(p.threads[0]);
    if (r.err) |e| return e;
}

/// A turn with tiles in the bag on the way from a play and an ordering of
/// the bag (Explanation.turns): what the player on turn sees and finds.
pub const Turn = struct {
    /// The choice that led here (its place in Explanation.choices); null
    /// right after the play explained.
    from: ?u32,
    /// Whether the turn is the solving player's.
    us: bool,
    rack: tiles.Rack,
    opp_rack: tiles.Rack,
    bag: peg.Draw,
    /// What they can't see: the bag and the other rack.
    unseen: [max_alpha]u8,
    /// Their best play's points over those orderings, out of `total`.
    points: f64,
    total: f64,
    /// The plays tied for best (Entry.tied), the first of them choices.
    tied: u32,
};

/// One of the plays tied for best at a turn.
pub const Choice = struct {
    turn: u32,
    move: Move,
    /// The solving player's chances after it, for the ordering explained.
    chance: Chance,
};

/// The most turns an explanation has (plays tied for best at several turns
/// multiply).
const max_turns = 400;

/// The turns after the play that led to nodes[1] of `t`, for the ordering
/// its bag holds.
pub fn explain(p: *peg.Solver, t: *Thread, turns: *std.ArrayList(Turn), choices: *std.ArrayList(Choice)) Error!void {
    return explainFrom(p, t, 1, null, turns, choices);
}

fn explainFrom(p: *peg.Solver, t: *Thread, level: usize, from: ?u32, turns: *std.ArrayList(Turn), choices: *std.ArrayList(Choice)) Error!void {
    const gpa = p.gpa;
    const n = &t.nodes[level];
    if (n.over or n.bag.len == 0 or turns.items.len >= max_turns) return;
    const held = try stateOf(p, t, level);
    defer held.release(gpa);
    const turn: u32 = @intCast(turns.items.len);
    try turns.append(gpa, .{
        .from = from,
        .us = n.us,
        .rack = n.pos.racks[0],
        .opp_rack = n.pos.racks[1],
        .bag = n.bag,
        .unseen = unseenOf(n),
        .points = held.e.points,
        .total = held.e.total,
        .tied = held.e.tied,
    });
    for (held.e.plays) |*m| {
        const child = &t.nodes[level + 1];
        peg.play(n, child, m);
        const chance: Chance = if (child.over or child.bag.len == 0) .of(try p.evaluate(t, child, false)) else blk: {
            const h = try stateOf(p, t, level + 1);
            defer h.release(gpa);
            const v = h.e.values[rank(&unseenOf(child), child.bag.slice())];
            break :blk if (child.us) v else v.flip();
        };
        const c: u32 = @intCast(choices.items.len);
        try choices.append(gpa, .{ .turn = turn, .move = m.*, .chance = chance });
        try explainFrom(p, t, level + 1, c, turns, choices);
    }
}

/// How many orderings of `k` tiles drawn from `left` there are by letter.
fn distinct(left: *[max_alpha]u8, k: usize) usize {
    if (k == 0) return 1;
    var n: usize = 0;
    for (left) |*c| {
        if (c.* == 0) continue;
        if (k == 1) {
            n += 1;
            continue;
        }
        c.* -= 1;
        n += distinct(left, k - 1);
        c.* += 1;
    }
    return n;
}

/// The place of `draw` among the orderings peg.permutations makes of
/// `counts`.
fn rank(counts: *const [max_alpha]u8, draw: []const MachineLetter) usize {
    var left = counts.*;
    var r: usize = 0;
    for (draw, 0..) |ml, i| {
        for (0..ml) |x| {
            if (left[x] == 0) continue;
            left[x] -= 1;
            r += distinct(&left, draw.len - i - 1);
            left[x] += 1;
        }
        left[ml] -= 1;
    }
    return r;
}

// Tests ----------------------------------------------------------------------

const testing = std.testing;

test "rank is the place among the orderings" {
    const gpa = testing.allocator;
    var counts: [max_alpha]u8 = @splat(0);
    counts[0] = 1;
    counts[1] = 2;
    counts[5] = 1;
    counts[9] = 3;
    for (1..4) |k| {
        var perms: std.ArrayList(Perm) = .empty;
        defer perms.deinit(gpa);
        try peg.permutations(gpa, &counts, k, &perms);
        for (perms.items, 0..) |*p, i| try testing.expectEqual(i, rank(&counts, p.draw.slice()));
    }
}

test "orderings with the same tiles in the bag are a group" {
    const gpa = testing.allocator;
    var counts: [max_alpha]u8 = @splat(0);
    counts[1] = 2;
    counts[2] = 1;
    // AA AB BA.
    var g = try Groups.init(gpa, &counts, 2);
    defer g.deinit(gpa);
    try testing.expectEqualSlices(u32, &.{ 0, 1 }, g.reps);
    try testing.expectEqualSlices(u32, &.{ Groups.none, 2, Groups.none }, g.next);
    try testing.expectEqual(6, g.total);
}

/// The model written out as plainly as it is said: no states kept, no
/// groups, nothing given up early. The chances of the player on turn at the
/// node of `level`, for the ordering its bag holds.
fn plainly(p: *peg.Solver, t: *Thread, level: usize) Error!Chance {
    const gpa = testing.allocator;
    const n = &t.nodes[level];
    const saved = n.*;
    defer n.* = saved;
    const unseen = unseenOf(n);
    var perms: std.ArrayList(Perm) = .empty;
    defer perms.deinit(gpa);
    try peg.permutations(gpa, &unseen, saved.bag.len, &perms);
    const plays = try gpa.dupe(Move, try t.genAll(n, level));
    defer gpa.free(plays);
    var best: f64 = -1;
    var win: f64 = 0;
    var loss: f64 = 0;
    var tied: f64 = 0;
    for (plays) |*m| {
        if (m.kind == .pass and p.opts.skip_deep_pass and saved.scoreless == 0) continue;
        var points: f64 = 0;
        var here: Chance = undefined;
        for (perms.items) |*q| {
            n.* = saved;
            n.bag = q.draw;
            n.pos.racks[1] = .{ .counts = unseen };
            for (q.draw.slice()) |ml| n.pos.racks[1].counts[ml] -= 1;
            for (n.pos.racks[1].counts) |c| n.pos.racks[1].num_tiles += c;
            const child = &t.nodes[level + 1];
            peg.play(n, child, m);
            const c: Chance = if (child.over or child.bag.len == 0) blk: {
                const us = try p.evaluate(t, child, false);
                break :blk .of(if (child.us) -us else us);
            } else (try plainly(p, t, level + 1)).flip();
            points += c.points() * @as(f64, @floatFromInt(q.count));
            if (std.mem.eql(MachineLetter, q.draw.slice(), saved.bag.slice())) here = c;
        }
        if (points > best + eps) {
            best = points;
            win = 0;
            loss = 0;
            tied = 0;
        }
        if (points < best - eps) continue;
        win += here.win;
        loss += here.loss;
        tied += 1;
    }
    return .{ .win = @floatCast(win / tied), .loss = @floatCast(loss / tied) };
}

const Fixture = struct {
    store: @import("../data/data.zig").Store,
    pos: @import("../board/position.zig").Position,
    z: @import("../endgame/zobrist.zig").Zobrist,
    tt: @import("../endgame/ttable.zig").Table = .{},

    const two_in_the_bag = "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/ 370/341 0 lex CSW19;";

    fn init(self: *Fixture, cgp: []const u8) !void {
        const testdata = @import("../testing/testdata.zig");
        self.* = .{ .store = testdata.store(), .pos = undefined, .z = undefined };
        self.pos = try testdata.position(&self.store, cgp);
        self.z = try .init(testing.allocator, self.pos.board.dim, @splat(1));
        try self.tt.reset(testing.allocator, 0);
    }

    fn deinit(self: *Fixture) void {
        self.z.deinit(testing.allocator);
        self.tt.deinit(testing.allocator);
        self.store.deinit();
    }

    fn solver(self: *Fixture, opts: peg.Options) !peg.Solver {
        var o = opts;
        o.model = .practical;
        return .init(testing.allocator, &self.pos, &self.z, &self.tt, o);
    }
};

test "the states solved are what the model says, written out plainly" {
    const gpa = testing.allocator;
    var f: Fixture = undefined;
    try f.init(Fixture.two_in_the_bag);
    defer f.deinit();
    // S(I) draws one of the two tiles: the opponent solves a pre-endgame
    // with the other still in the bag. The orderings that hang on their
    // choice among two or three equally good plays, one that doesn't, and
    // one with the passes of later turns.
    const only = try peg.findMoves(gpa, &f.pos, &.{"14C.S(I)"});
    defer gpa.free(only);
    const Case = struct { bag: []const u8, win: ?f32, skip: bool = true };
    for ([_]Case{
        .{ .bag = "IO", .win = 0.5 },
        .{ .bag = "OS", .win = 1.0 / 3.0 },
        .{ .bag = "OT", .win = 2.0 / 3.0 },
        .{ .bag = "EE", .win = null },
        .{ .bag = "IR", .win = null, .skip = false },
    }) |c| {
        var ev: peg.Draw = .{};
        ev.len = @intCast(try f.pos.dist.toMachineLetters(c.bag, &ev.tiles));
        var s = try f.solver(.{ .plies = 1, .only = only, .tiebreak = false, .skip_deep_pass = c.skip, .eventuality = ev });
        defer s.deinit();
        var res = try s.solve(null, null);
        defer res.deinit(gpa);
        const got = res.plays[0].outcomes[0].chance;
        if (c.win) |w| try testing.expectApproxEqAbs(w, got.win, 1e-4);
        const t = s.threads[0];
        s.rootNode(&s.perms.items[0], &t.nodes[0]);
        peg.play(&t.nodes[0], &t.nodes[1], &only[0]);
        const want = (try plainly(&s, t, 1)).flip();
        try testing.expectApproxEqAbs(want.win, got.win, 1e-5);
        try testing.expectApproxEqAbs(want.loss, got.loss, 1e-5);
    }
}

test "the same results on any number of threads, and for the plays a cutoff leaves" {
    const gpa = testing.allocator;
    var f: Fixture = undefined;
    try f.init(Fixture.two_in_the_bag);
    defer f.deinit();
    const only = try peg.findMoves(gpa, &f.pos, &.{ "14B.FA(I)X", "9B.FA", "14C.S(I)", "12B.GA(G)" });
    defer gpa.free(only);
    const Got = struct {
        fn of(fx: *Fixture, opts: peg.Options, io: ?std.Io) !peg.Result {
            var o = opts;
            o.skip_deep_pass = true;
            var s = try fx.solver(o);
            defer s.deinit();
            return s.solve(io, null);
        }
    };
    var one = try Got.of(&f, .{ .plies = 1, .only = only, .tiebreak = false }, null);
    defer one.deinit(gpa);
    for ([_]peg.Options{
        .{ .plies = 1, .only = only, .tiebreak = false, .threads = 4 },
        .{ .plies = 1, .only = only, .tiebreak = false, .early_cutoff = true },
        .{ .plies = 1, .only = only, .tiebreak = false, .early_cutoff = true, .threads = 4 },
    }) |o| {
        var r = try Got.of(&f, o, testing.io);
        defer r.deinit(gpa);
        try testing.expectEqual(one.plays[0].points, r.plays[0].points);
        try testing.expect(!r.plays[0].cut);
        var cut: usize = 0;
        for (r.plays) |*p| {
            if (p.cut) {
                cut += 1;
                continue;
            }
            const same = for (one.plays) |*q| {
                if (peg.sameMove(&q.move, &p.move)) break q;
            } else unreachable;
            try testing.expectEqual(same.points, p.points);
            for (same.outcomes, p.outcomes) |a, b| {
                try testing.expectApproxEqAbs(a.chance.win, b.chance.win, 1e-6);
                try testing.expectApproxEqAbs(a.chance.loss, b.chance.loss, 1e-6);
            }
        }
        try testing.expectEqual(o.early_cutoff, cut > 0);
    }
}

test "an eventuality's turns add up to its result, and the eventualities to the play's" {
    const gpa = testing.allocator;
    var f: Fixture = undefined;
    try f.init(Fixture.two_in_the_bag);
    defer f.deinit();
    const only = try peg.findMoves(gpa, &f.pos, &.{"14C.S(I)"});
    defer gpa.free(only);
    var cache: Cache = .{};
    defer cache.deinit(gpa);
    var whole = blk: {
        var s = try f.solver(.{ .plies = 1, .only = only, .tiebreak = false, .skip_deep_pass = true, .practical_cache = &cache, .threads = 4 });
        defer s.deinit();
        break :blk try s.solve(testing.io, null);
    };
    defer whole.deinit(gpa);
    const states = cache.count();
    try testing.expect(states > 0);
    var points: f64 = 0;
    for (whole.plays[0].outcomes) |*o| {
        var s = try f.solver(.{ .plies = 1, .only = only, .tiebreak = false, .skip_deep_pass = true, .practical_cache = &cache, .eventuality = o.draw });
        defer s.deinit();
        var r = try s.solve(null, null);
        defer r.deinit(gpa);
        var x = try s.explain(&r.plays[0], null);
        defer x.deinit(gpa);
        points += x.chance.points() * @as(f64, @floatFromInt(o.count));
        try testing.expectApproxEqAbs(o.chance.win, x.chance.win, 1e-6);
        // Our play leaves a tile: the opponent's turn comes first.
        try testing.expect(!x.turns[0].us and x.turns[0].from == null);
        for (x.turns, 0..) |*t, i| {
            if (t.tied > max_listed) continue;
            var win: f64 = 0;
            for (x.choices) |*c| {
                if (c.turn == i) win += c.chance.win;
            }
            const led: Chance = if (t.from) |c| x.choices[c].chance else x.chance;
            try testing.expectApproxEqAbs(led.win, win / @as(f64, @floatFromInt(t.tied)), 1e-5);
        }
    }
    try testing.expectApproxEqAbs(whole.plays[0].points, points, 1e-3);
    // Nothing had to be solved again.
    try testing.expectEqual(states, cache.count());
}
