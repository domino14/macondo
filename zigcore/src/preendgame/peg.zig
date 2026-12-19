//! The pre-endgame: with one to six tiles in the bag, each play of the
//! player on turn is valued by the endgames it leads to, for every ordering
//! of the tiles they can't see. Two models of what follows a play
//! (Options.model): the practical one, where both sides solve the
//! pre-endgame at their turns, is practical.zig's; and, a port of Macondo's
//! preendgame package, the pessimistic one:
//!
//! - The opponent knows what is in the bag: for each ordering, every reply
//!   is searched, and one that beats us makes the ordering a loss (a draw a
//!   draw, if none beats us).
//! - We don't: when it is our turn again with tiles in the bag, we choose a
//!   play across every ordering we can't tell apart (a nested pre-endgame,
//!   up to `nested_depth_limit` levels; past it, our best play by score
//!   plus leave), and the verdict for the actual ordering is the worst
//!   result among the plays tied for best.
//! - A play's points are its wins plus half its draws, each ordering
//!   weighted by how many orderings of the unseen tiles it stands for.
//!
//! The endgames are Macondo's quick result-only searches to a fixed depth;
//! the plays tied for first that empty the bag are told apart by their
//! spread over full-window searches.
//!
//! No I/O: the position comes in set up, and results go out as values.

const std = @import("std");
const atomic64 = @import("../atomic.zig");
const Allocator = std.mem.Allocator;
const tiles = @import("../data/tiles.zig");
const position = @import("../board/position.zig");
const move_mod = @import("../board/move.zig");
const board_mod = @import("../board/board.zig");
const movegen = @import("../movegen/movegen.zig");
const equity = @import("../equity/equity.zig");
const endgame = @import("../endgame/endgame.zig");
const ttable = @import("../endgame/ttable.zig");
const zobrist_mod = @import("../endgame/zobrist.zig");
const wordprune = @import("../endgame/wordprune.zig");
const practical = @import("practical.zig");
const Kwg = @import("../data/kwg.zig").Kwg;
const MachineLetter = tiles.MachineLetter;
const Rack = tiles.Rack;
const Move = move_mod.Move;
const Position = position.Position;

/// The most tiles in the bag a pre-endgame is solved with.
pub const max_bag = 6;
const rack_tile_limit = 7;
const max_alpha = tiles.max_alphabet_size;
/// The plays tied for first that the spread tiebreak solves (by score).
pub const tiebreak_plays = 20;
/// Moves played in one line of the search, nested pre-endgames included:
/// every two plies draw a tile or end the game (two passes in a row), so a
/// line is short.
pub const max_levels = 48;

pub const Outcome = enum(u8) {
    none,
    win,
    draw,
    loss,
    /// Any of them, by the play the players choose among those tied for
    /// best (the practical model): a chance of each (Chance).
    mixed,

    pub fn name(o: Outcome) []const u8 {
        return switch (o) {
            .none => "none",
            .win => "win",
            .draw => "draw",
            .loss => "loss",
            .mixed => "mixed",
        };
    }
};

/// A player's chances to win and to lose; what is left is a draw's. The
/// pessimistic model's are all or nothing.
pub const Chance = struct {
    win: f32 = 0,
    loss: f32 = 0,

    /// The chances when the game ends `spread` ahead.
    pub fn of(spread: i32) Chance {
        return .{ .win = if (spread > 0) 1 else 0, .loss = if (spread < 0) 1 else 0 };
    }

    pub fn ofOutcome(o: Outcome) Chance {
        return .{ .win = if (o == .win) 1 else 0, .loss = if (o == .loss) 1 else 0 };
    }

    pub fn draw(c: Chance) f64 {
        return 1 - @as(f64, c.win) - c.loss;
    }

    /// A win 1, a draw half.
    pub fn points(c: Chance) f64 {
        return (1 + @as(f64, c.win) - c.loss) / 2;
    }

    /// The other player's.
    pub fn flip(c: Chance) Chance {
        return .{ .win = c.loss, .loss = c.win };
    }

    /// The outcome, if it is sure.
    pub fn outcome(c: Chance) Outcome {
        const sure = 1 - 1e-5;
        if (c.win > sure) return .win;
        if (c.loss > sure) return .loss;
        return if (c.draw() > sure) .draw else .mixed;
    }
};

/// Tiles in the bag, in the order they are drawn.
pub const Draw = struct {
    len: u8 = 0,
    tiles: [max_bag]MachineLetter = undefined,

    pub fn slice(self: *const Draw) []const MachineLetter {
        return self.tiles[0..self.len];
    }

    fn eql(a: *const Draw, b: *const Draw) bool {
        return std.mem.eql(MachineLetter, a.slice(), b.slice());
    }
};

/// An ordering of the bag's tiles, and how many orderings of the unseen
/// tiles (told apart by tile, not letter) it stands for.
pub const Perm = struct {
    draw: Draw,
    count: u32,
};

/// Every ordering of `k` tiles drawn from `counts` (by letter), in order of
/// the first tile drawn, then the second, and so on, each with its count:
/// the product of how many of each letter were left when it was drawn.
/// Port of generatePermutations.
pub fn permutations(gpa: Allocator, counts: *const [max_alpha]u8, k: usize, out: *std.ArrayList(Perm)) Allocator.Error!void {
    var left = counts.*;
    var cur: Draw = .{};
    try permute(gpa, &left, k, &cur, 1, out);
}

fn permute(gpa: Allocator, left: *[max_alpha]u8, k: usize, cur: *Draw, count: u32, out: *std.ArrayList(Perm)) Allocator.Error!void {
    if (cur.len == k) return out.append(gpa, .{ .draw = cur.*, .count = count });
    for (left, 0..) |*n, ml| {
        if (n.* == 0) continue;
        const c = count * n.*;
        n.* -= 1;
        cur.tiles[cur.len] = @intCast(ml);
        cur.len += 1;
        try permute(gpa, left, k, cur, c, out);
        cur.len -= 1;
        n.* += 1;
    }
}

/// How the turns after a play of the root, with tiles still in the bag,
/// are played.
pub const Model = enum {
    /// The opponent knows the bag and our rack, and makes whichever reply
    /// is worst for us; we choose across the orderings we can't tell apart,
    /// and get the worst of our plays tied for best.
    pessimistic,
    /// Each side solves the pre-endgame from what it can see, and makes any
    /// of its plays tied for best, all as often (practical.zig).
    practical,
};

pub const Options = struct {
    model: Model = .pessimistic,
    /// Endgame depth, in plies.
    plies: u32 = 3,
    /// Solve at 1, 2, ... `plies` plies, each depth trying the plays in the
    /// order the last one ranked them (only the last depth's results
    /// count); else at `plies` alone. An eventuality's one play and
    /// ordering have no order to learn, so for one it only costs time.
    iterative_deepening: bool = false,
    /// Search each endgame at 1, 2, ... `plies` plies; else at `plies`
    /// alone, as Macondo's Go solver did. The results are the same either
    /// way: solving plays it measured as fast or slower, explaining an
    /// eventuality (deep endgames) faster.
    endgame_deepening: bool = false,
    /// Only plays leaving at most this many tiles in the bag are solved
    /// (-1: all), unless `only` names the plays.
    max_tiles_left: i32 = 1,
    /// Nested pre-endgames: how many levels of our turns with tiles still
    /// in the bag are solved (-1: all). Past it our play is the best by
    /// score plus leave. The practical model solves every later turn.
    nested_depth_limit: i32 = 1,
    /// At our later turns with tiles still in the bag (a nested
    /// pre-endgame's plays, and the play past the nested limit), our pass
    /// is tried only right after the opponent's, or when it is our only
    /// move (Macondo's skip-deep-pass). Faster where plays leave tiles in
    /// the bag; it can miss a pass that wins. The root's plays and the
    /// opponent's replies always include the pass, but for the practical
    /// model, where this is so at either side's later turns.
    skip_deep_pass: bool = false,
    /// Tell the plays tied for first that empty the bag apart by spread.
    tiebreak: bool = true,
    /// Stop solving a play once it has more losses than another play can
    /// still end with (its results are then partial).
    early_cutoff: bool = false,
    /// Stop solving a play at its first loss.
    skip_loss: bool = false,
    /// Solve only these plays (whatever they leave in the bag).
    only: []const Move = &.{},
    /// Plays always solved and reported (an interface's `also`: the move
    /// made in a game being annotated): whatever they leave in the bag,
    /// even if the move generator doesn't make them (a phony that stood),
    /// never stopped by the cutoffs, and solved by the tiebreak if tied for
    /// first and emptying the bag.
    also: []const Move = &.{},
    /// Tiles known to be on the opponent's rack (some or all of it).
    known_opp: []const MachineLetter = &.{},
    /// The nested pre-endgames' results, kept by the caller from solve to
    /// solve (null: the solver's own, gone with it). See NestedCache.
    cache: ?*NestedCache = null,
    /// The same for the practical model.
    practical_cache: ?*practical.Cache = null,
    /// Solve for this one ordering of the bag only (its tiles in the order
    /// they are drawn, as many as the bag holds): see Solver.explain.
    eventuality: ?Draw = null,
    /// Threads to solve on (with an io): the plays, or when there are
    /// fewer plays than threads the orderings of each play, are shared out,
    /// and when there are fewer (play, ordering) pairs than threads (an
    /// eventuality, say), the opponent's replies to each. The results are
    /// the same on any number, but for which plays the early cutoff stops.
    threads: usize = 1,
    /// Called with the results of each endgame depth finished (iterative
    /// deepening), on the thread that called solve, before the next depth
    /// starts.
    progress: ?Progress = null,
};

/// What a solve's jobs are (progressSoFar): whole plays, a play's
/// orderings of the bag, or the opponent's replies after a play and an
/// ordering (with fewer of those than threads); for the practical
/// model, the racks the opponent can hold after each play.
pub const JobUnit = enum(u8) { plays, orderings, replies, racks };

pub const Progress = struct {
    ctx: ?*anyopaque,
    report: *const fn (ctx: ?*anyopaque, r: *const Result) void,
};

pub const PlayOutcome = struct {
    draw: Draw,
    outcome: Outcome,
    count: u32,
    chance: Chance,
};

pub const PlayResult = struct {
    move: Move,
    /// Wins plus half the draws over the orderings. The practical model's
    /// aren't whole: its orderings are chances.
    points: f64,
    /// The same, doubled (the practical model's, rounded).
    points2: u64,
    /// Losses plus half the draws, doubled.
    losses2: u64,
    /// The total spread over the orderings, if the tiebreak worked it out.
    spread: ?i64,
    /// Stopped by a cutoff: the results are partial.
    cut: bool,
    /// One for each ordering of the bag the play was solved for.
    outcomes: []PlayOutcome,
    /// With an eventuality, for a play that leaves tiles in the bag: the
    /// opponent's replies tried until one decided the result (all of them
    /// if none did), and that reply (the first that beats us, else the
    /// first that ties), as the solve found them (Solver.explain).
    replies: u32 = 0,
    decisive: ?Move = null,

    /// The orderings won, drawn and lost, in that order: sums of chances.
    pub fn record(r: *const PlayResult) [3]f64 {
        var out: [3]f64 = @splat(0);
        for (r.outcomes) |o| {
            const ct: f64 = @floatFromInt(o.count);
            out[0] += ct * o.chance.win;
            out[1] += ct * o.chance.draw();
            out[2] += ct * o.chance.loss;
        }
        return out;
    }
};

pub const Result = struct {
    /// Best first.
    plays: []PlayResult,
    /// Endgames searched.
    endgames: u64,
    /// The endgame depth of the results: the last depth finished.
    plies: u32,
    /// The solve was stopped: the results are the last depth finished, or
    /// partial if none was.
    stopped: bool = false,

    pub fn deinit(self: *Result, gpa: Allocator) void {
        for (self.plays) |p| gpa.free(p.outcomes);
        gpa.free(self.plays);
        self.* = undefined;
    }
};

/// A nested pre-endgame's verdict for one ordering of the bag.
pub const SubVerdict = struct {
    draw: Draw,
    count: u32,
    outcome: Outcome,
    /// The ordering the bag actually holds on the line explained.
    actual: bool,
};

/// One of our turns with tiles in the bag on the line explained: the
/// nested pre-endgame that chose our play.
pub const Level = struct {
    /// 1 for our first such turn, and so on.
    depth: u32,
    our_rack: Rack,
    opp_rack: Rack,
    bag: Draw,
    /// What we can't see: the bag and the opponent's rack.
    unseen: [max_alpha]u8,
    /// Our best play across the orderings (the first of those tied).
    best: Move,
    subs: []SubVerdict,
    /// The verdict for the actual ordering.
    verdict: Outcome,
    /// The opponent's reply to our best play that decides it (as
    /// Explanation.decisive), if the line goes on with tiles in the bag.
    reply: ?Move = null,
};

/// Why a play has the result it has for the eventuality's ordering
/// (Solver.explain; Go's EventualityExplanation).
pub const Explanation = struct {
    play: Move,
    outcome: Outcome,
    rack_before: Rack,
    opp_rack: Rack,
    bag_before: Draw,
    /// Our rack after the play and the draw, and what is left in the bag.
    rack_after: Rack,
    bag_after: Draw,
    /// The opponent's replies tried until the decisive one (all of them
    /// if none decides it).
    replies: u32 = 0,
    /// The first reply that beats us, else the first that ties.
    decisive: ?Move = null,
    opp_rack_after: Rack = .{},
    bag_after_reply: Draw = .{},
    levels: []Level = &.{},
    /// The practical model's: the play's chances for the ordering, and, in
    /// place of a decisive reply and the levels after it, each turn with
    /// tiles in the bag that the plays tied for best lead to.
    chance: Chance = .{},
    turns: []practical.Turn = &.{},
    choices: []practical.Choice = &.{},

    pub fn deinit(self: *Explanation, gpa: Allocator) void {
        gpa.free(self.turns);
        gpa.free(self.choices);
        for (self.levels) |l| gpa.free(l.subs);
        gpa.free(self.levels);
        self.* = undefined;
    }
};

pub const Error = Allocator.Error || error{
    /// The player on turn must hold a full rack.
    RackNotFull,
    /// The bag must hold 1 to `max_bag` tiles.
    BagSize,
    /// A known opponent tile isn't among the unseen tiles.
    BadKnownRack,
    /// The eventuality's tiles aren't an ordering of what the bag can hold.
    BadEventuality,
} || endgame.Error;

/// A play's results as they are gathered (Go's PreEndgamePlay).
const Row = struct {
    outcome: Outcome = .none,
    count: u32 = 0,
    finalized: bool = false,
};

/// The opponent's replies to a play of the root as the solve tries them,
/// for an eventuality's explanation: the first that turned the ordering
/// into a loss, and the first that turned it into a draw.
const Trace = struct {
    loss: ?Move = null,
    tried: u32 = 0,
    draw: ?Move = null,
    replies: u32 = 0,

    /// Reply `i` of `n` (`r`) took the ordering from `before` to `after`.
    fn note(self: *Trace, r: *const Move, i: usize, n: usize, before: Outcome, after: Outcome) void {
        self.replies = @intCast(n);
        if (after == .loss and before != .loss and self.loss == null) {
            self.loss = r.*;
            self.tried = @intCast(i + 1);
        } else if (after == .draw and before != .draw and before != .loss and self.draw == null) {
            self.draw = r.*;
        }
    }
};

/// The totals are atomic: when there are fewer plays than threads, a
/// play's orderings are solved on several threads at once (each its own
/// row).
const Acc = struct {
    rows: []Row,
    /// A play of the root solved for an eventuality: where its replies
    /// are traced.
    trace: ?*Trace = null,
    points2: atomic64.Value(u64) = .init(0),
    losses2: atomic64.Value(u64) = .init(0),
    spread: atomic64.Value(i64) = .init(0),
    spread_set: std.atomic.Value(bool) = .init(false),

    fn credit(self: *Acc, o: Outcome, ct: u32) void {
        switch (o) {
            .win => _ = self.points2.fetchAdd(2 * @as(u64, ct), .monotonic),
            .draw => {
                _ = self.points2.fetchAdd(ct, .monotonic);
                _ = self.losses2.fetchAdd(ct, .monotonic);
            },
            .loss => _ = self.losses2.fetchAdd(2 * @as(u64, ct), .monotonic),
            .none, .mixed => {},
        }
    }

    fn points(self: *const Acc) u64 {
        return self.points2.load(.monotonic);
    }

    fn losses(self: *const Acc) u64 {
        return self.losses2.load(.monotonic);
    }

    fn addSpread(self: *Acc, v: i64) void {
        _ = self.spread.fetchAdd(v, .monotonic);
        self.spread_set.store(true, .monotonic);
    }

    /// A final outcome for ordering `idx` (addWinPctStat).
    fn add(self: *Acc, o: Outcome, idx: usize, ct: u32) void {
        const r = &self.rows[idx];
        r.outcome = o;
        r.count += ct;
        self.credit(o, ct);
        r.finalized = true;
    }

    /// One line's outcome for ordering `idx`: the ordering is a loss if
    /// any line loses, a draw if any draws, a win only if all win
    /// (setUnfinalizedWinPctStat).
    fn setUnfinalized(self: *Acc, o: Outcome, idx: usize, ct: u32) void {
        const r = &self.rows[idx];
        if (r.outcome == .none) r.count = ct;
        switch (o) {
            .win => if (r.outcome != .draw and r.outcome != .loss) {
                r.outcome = .win;
            },
            .draw => if (r.outcome != .loss) {
                r.outcome = .draw;
            },
            .loss => r.outcome = .loss,
            .none, .mixed => {},
        }
    }

    fn finalize(self: *Acc) void {
        for (self.rows) |*r| {
            if (r.finalized) continue;
            self.credit(r.outcome, r.count);
            r.finalized = true;
        }
    }

    fn hasLoss(self: *const Acc, idx: usize) bool {
        return self.rows[idx].outcome == .loss;
    }

    fn record(self: *Acc, o: Outcome, idx: usize, ct: u32, final: bool) void {
        if (final) self.add(o, idx, ct) else self.setUnfinalized(o, idx, ct);
    }
};

/// A position in the search: the board and racks with the player on turn
/// first (as Position keeps them), the bag in draw order, and whose turn it
/// is. Two passes in a row end the game (Macondo's endgame mode).
pub const Node = struct {
    pos: Position,
    bag: Draw,
    /// The solving player is on turn.
    us: bool,
    scoreless: u8,
    over: bool = false,

    fn spreadForUs(self: *const Node) i32 {
        const s = self.pos.scores[0] - self.pos.scores[1];
        return if (self.us) s else -s;
    }
};

/// Nested pre-endgames are solved once for each information state: the
/// board, our rack, the unseen tiles, the scoreless turns and the spread
/// (Go's nestedCacheKey). The verdict for each ordering of the bag is kept.
const CacheKey = struct {
    board: u64,
    ours: [max_alpha]u8,
    unseen: [max_alpha]u8,
    scoreless: u8,
    spread: i32,
};

const Verdict = struct { draw: Draw, outcome: Outcome };

/// A nested pre-endgame's result: the verdict for each ordering (in the
/// order `permutations` makes them) and our best play (the first of
/// those tied), which an explanation reads.
const CacheEntry = struct { verdicts: []Verdict, best: Move };

/// The nested pre-endgames a solve has solved, by position (CacheKey):
/// each one's verdict for every ordering and our best play. A caller can
/// keep it from one solve to the next (Options.cache), so that a later
/// solve of the same position, an eventuality's say, finds what an earlier
/// one solved. A result holds for the endgame depth and the nested depth
/// limit it was solved with (and Options.skip_deep_pass); the solver clears
/// the cache when a depth starts with other ones, or another root position
/// (which keeps it from growing over a game's positions).
pub const NestedCache = struct {
    map: std.AutoHashMapUnmanaged(CacheKey, CacheEntry) = .empty,
    plies: u32 = 0,
    nested: i32 = 0,
    skip_deep_pass: bool = false,
    root: u64 = 0,

    pub fn deinit(self: *NestedCache, gpa: Allocator) void {
        self.clear(gpa);
        self.map.deinit(gpa);
        self.* = undefined;
    }

    pub fn clear(self: *NestedCache, gpa: Allocator) void {
        var it = self.map.valueIterator();
        while (it.next()) |v| gpa.free(v.verdicts);
        self.map.clearRetainingCapacity();
    }

    /// The nested pre-endgames held.
    pub fn count(self: *const NestedCache) usize {
        return self.map.count();
    }

    /// Readies the cache for a depth of `plies` with nested depth limit
    /// `nested` and Options.skip_deep_pass `skip`, below root `root`:
    /// cleared unless its results are theirs.
    fn ready(self: *NestedCache, gpa: Allocator, plies: u32, nested: i32, skip: bool, root: u64) void {
        if (self.plies == plies and self.nested == nested and self.skip_deep_pass == skip and self.root == root) return;
        self.clear(gpa);
        self.plies = plies;
        self.nested = nested;
        self.skip_deep_pass = skip;
        self.root = root;
    }
};

/// One thread's search state.
pub const Thread = struct {
    gpa: Allocator,
    index: usize,
    gen: movegen.Generator,
    ws: endgame.Workspace,
    nodes: []Node,
    lists: []std.ArrayList(Move),
    endgames: u64 = 0,
    /// Endgames and their positions searched so far, published after each
    /// endgame for progress reports (Solver.progressSoFar).
    published_endgames: atomic64.Value(u64) = .init(0),
    published_nodes: atomic64.Value(u64) = .init(0),
    nodes_done: u64 = 0,
    /// The endgame solver, made once and reset for each endgame, and the
    /// position it searches.
    eg: ?*endgame.Solver = null,
    eg_pos: Position = undefined,
    /// The reply job the thread is on (solveByReplies), the reply loops it
    /// is in (Shared, the innermost first), and whether it is to give up
    /// what it is doing: one of those needs no more of it (Solver.unneeded).
    /// Under Solver.share_mutex, so that a cancel reaches only the work it
    /// is meant for.
    unit: ?*Unit = null,
    reply: usize = 0,
    in: ?*InShared = null,
    cancel: std.atomic.Value(bool) = .init(false),
    /// A play's orderings in the order they are solved (Solver.hardestFirst).
    ordered: std.ArrayList(Ordered) = .empty,
    /// The practical model's jobs the thread is on.
    run: ?*practical.Run = null,

    fn init(gpa: Allocator, index: usize, root: *const Position, kwg: Kwg) Allocator.Error!*Thread {
        const t = try gpa.create(Thread);
        errdefer gpa.destroy(t);
        const nodes = try gpa.alloc(Node, max_levels);
        errdefer gpa.free(nodes);
        const lists = try gpa.alloc(std.ArrayList(Move), max_levels);
        for (lists) |*l| l.* = .empty;
        t.* = .{
            .gpa = gpa,
            .index = index,
            .gen = undefined,
            // The endgames share the pre-endgame's word graph.
            .ws = blk: {
                var ws: endgame.Workspace = .init(gpa);
                ws.same_inputs = true;
                break :blk ws;
            },
            .nodes = nodes,
            .lists = lists,
        };
        nodes[0].pos = root.*;
        t.gen = .init(gpa, &nodes[0].pos.board, kwg, root.dist);
        t.gen.gen_pass = true;
        return t;
    }

    fn deinit(self: *Thread) void {
        const gpa = self.gpa;
        if (self.eg) |eg| eg.deinit();
        self.ordered.deinit(gpa);
        for (self.lists) |*l| l.deinit(gpa);
        gpa.free(self.lists);
        gpa.free(self.nodes);
        self.gen.deinit();
        self.ws.deinit();
        gpa.destroy(self);
    }

    /// Every move of the player on turn at `n` (tile plays and a pass)
    /// into the list of `level`.
    pub fn genAll(self: *Thread, n: *Node, level: usize) Allocator.Error![]Move {
        self.gen.board = &n.pos.board;
        var rack = n.pos.racks[0];
        try self.gen.genAll(&rack, false);
        const l = &self.lists[level];
        l.clearRetainingCapacity();
        try l.appendSlice(self.gpa, self.gen.plays.items);
        return l.items;
    }

    /// Our plays at a later turn with tiles in the bag (the node of
    /// `level`): every play, but with `skip_pass` (Options.skip_deep_pass)
    /// the pass only right after the opponent passed, or when it is the
    /// only move.
    fn ourLaterPlays(self: *Thread, n: *Node, level: usize, skip_pass: bool) Allocator.Error![]Move {
        const all = try self.genAll(n, level);
        if (!skip_pass or n.scoreless > 0) return all;
        var k: usize = 0;
        for (all) |m| {
            if (m.kind == .pass) continue;
            all[k] = m;
            k += 1;
        }
        if (k == 0) return all;
        self.lists[level].shrinkRetainingCapacity(k);
        return self.lists[level].items;
    }
};

/// `parent` after the player on turn makes `m` and draws.
pub fn play(parent: *const Node, child: *Node, m: *const Move) void {
    child.* = parent.*;
    child.pos.last_move = null;
    if (m.kind == .pass) {
        child.scoreless += 1;
        const sc = child.pos.scores;
        const rk = child.pos.racks;
        child.pos.racks = .{ rk[1], rk[0] };
        child.pos.scores = .{ sc[1], sc[0] };
        if (child.scoreless >= 2) {
            // Each player loses the value of their rack.
            child.over = true;
            child.pos.scores[0] -= child.pos.racks[0].scoreOn(child.pos.dist);
            child.pos.scores[1] -= child.pos.racks[1].scoreOn(child.pos.dist);
        }
    } else {
        const parsed: move_mod.Parsed = .{ .move = m.* };
        _ = child.pos.playMove(&parsed, null) orelse unreachable;
        const n = @min(m.tiles_played, child.bag.len);
        for (child.bag.tiles[0..n]) |ml| child.pos.racks[1].add(ml);
        std.mem.copyForwards(MachineLetter, child.bag.tiles[0 .. child.bag.len - n], child.bag.tiles[n..child.bag.len]);
        child.bag.len -= n;
        child.scoreless = 0;
        // The bag held tiles, so the mover drew some: no one is out.
        std.debug.assert(child.pos.racks[1].num_tiles > 0);
    }
    child.pos.last_move = null;
    child.us = !parent.us;
}

/// Whether `a` and `b` are the same move (Move.same: placement and
/// tiles, a one-tile play however written; scores aside).
pub fn sameMove(a: *const Move, b: *const Move) bool {
    return a.same(b);
}

/// A candidate play being solved.
pub const Play = struct {
    move: Move,
    equity: f64,
    acc: Acc,
    cut: std.atomic.Value(bool) = .init(false),
    trace: Trace = .{},
    /// When each ordering is a job (fewer plays than threads) and a cutoff
    /// is on: the orderings, hardest first.
    order: []u32 = &.{},
    /// The orderings the play lost at the depth before (tried first at
    /// this one); empty at the first depth.
    prev_loss: []bool = &.{},
    /// The practical model's: the chances for each ordering, the points
    /// lost and the orderings settled so far, and whether one was a sure
    /// loss.
    chances: []Chance = &.{},
    lost: f64 = 0,
    settled: f64 = 0,
    lost_one: bool = false,

    /// Points so far; the practical model's to a thousandth (sums of
    /// averages aren't exact, and plays level on points are tied).
    fn points(p: *const Play) f64 {
        if (p.chances.len > 0) return @round((p.settled - p.lost) * 1000) / 1000;
        return @as(f64, @floatFromInt(p.acc.points())) / 2;
    }
};

/// An ordering of the bag and how big a reply the opponent has to the play
/// being solved with it.
const Ordered = struct { idx: u32, opp: f64, prev: bool = false };

/// A play and an ordering whose opponent replies are shared out among the
/// threads, one job each, when there are fewer (play, ordering) pairs than
/// threads (as MAGPIE lends idle threads to the work in progress).
const Unit = struct {
    play: *Play,
    idx: usize,
    /// Best score first, as the replies are tried; empty when the play
    /// empties the bag or ends the game (one job, solved whole).
    replies: []Move = &.{},
    /// Each reply's outcome (none: not solved).
    outcomes: []Outcome = &.{},
    /// The first reply found to beat us: the replies after it aren't
    /// needed.
    first_loss: std.atomic.Value(usize) = .init(std.math.maxInt(usize)),
    /// The unit's first job.
    first_job: usize = 0,

    fn jobs(u: *const Unit) usize {
        return @max(1, u.replies.len);
    }
};

/// The opponent's replies to a play in one ordering, being solved by the
/// thread that came to them and any that have run out of jobs (Solver.work):
/// without their help, the last play of a solve, often a pass with every
/// reply to try, would be left to one thread.
const Shared = struct {
    /// The position replied to: the node of `level` of the thread that
    /// shares them, as it stays while they are solved.
    node: *const Node,
    level: usize,
    /// In the order they are tried.
    replies: []const Move,
    count: u32,
    nested: u32,
    /// An explanation wants the first reply that beats us, not any.
    first: bool,
    next: std.atomic.Value(usize) = .init(0),
    /// The first replies found to beat us and to tie (maxInt: none).
    loss: std.atomic.Value(usize) = .init(none),
    draw: std.atomic.Value(usize) = .init(none),
    /// Under Solver.share_mutex: given up by the thread that shared them,
    /// or failed (`err`) in another; the threads helping.
    abandoned: bool = false,
    err: ?Error = null,
    helpers: usize = 0,
    link: ?*Shared = null,

    const none = std.math.maxInt(usize);

    /// Reply `i`'s result isn't needed: another reply beats us.
    fn decided(self: *const Shared, i: usize) bool {
        const l = self.loss.load(.monotonic);
        return l != none and (i > l or !self.first);
    }
};

/// A thread's place in a reply loop: the reply it is on.
const InShared = struct {
    shared: *Shared,
    reply: usize = 0,
    outer: ?*InShared = null,
};

/// Work shared out among the threads: the plays (each solved whole), or
/// each play's orderings, or the tiebreak's (play, ordering) pairs, or the
/// units' replies.
const Jobs = struct {
    plays: []Play,
    per_perm: bool,
    /// The plays the tiebreak solves (by index), each ordering a job.
    tiebreak: ?[]const usize = null,
    units: ?[]Unit = null,
    total: usize,
    next: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),
    /// The first error, set by the thread that set `failed`.
    err: Error = undefined,
};

pub const Solver = struct {
    gpa: Allocator,
    root: Position,
    opts: Options,
    zobrist: *const zobrist_mod.Zobrist,
    tt: *ttable.Table,
    /// The tiles we can't see (the bag and the opponent's rack), less the
    /// known opponent tiles: what the bag can hold.
    maybe_in_bag: [max_alpha]u8 = @splat(0),
    num_in_bag: u8 = 0,
    perms: std.ArrayList(Perm) = .empty,
    /// For a play that draws k tiles (k >= 2), reps[k][i] is the first
    /// ordering that differs from ordering i only in the order of those k
    /// tiles: it leads to the same position, so it is solved once and its
    /// outcome copied (MAGPIE's multiset draws). Empty for k < 2.
    reps: [max_bag + 1][]u32 = @splat(&.{}),
    /// next_member[k][i]: the next ordering after i with the same
    /// representative for a play drawing k tiles (maxInt: none). From a
    /// representative, the orderings it stands for.
    next_member: [max_bag + 1][]u32 = @splat(&.{}),
    /// For a play that empties the bag: the orderings each representative
    /// stands for (the tiebreak weighs its spread by them).
    group_counts: []u64 = &.{},
    num_combos: u64 = 0,
    plies: u32 = 0,
    /// For progress reports, safe to read while the search runs
    /// (progressSoFar): the depth being solved, and how far through it the
    /// solve or the tiebreak after it is. Of the jobs that solve something
    /// (not those an ordering's representative stands for, nor plays left
    /// unsolved), how many are done and how many there are, and what they
    /// are.
    searching: std.atomic.Value(u32) = .init(0),
    jobs_done: atomic64.Value(u64) = .init(0),
    jobs_total: atomic64.Value(u64) = .init(0),
    jobs_unit: std.atomic.Value(u8) = .init(0),
    jobs_tiebreak: std.atomic.Value(bool) = .init(false),
    /// Losses (doubled) that the best play can still have, from the
    /// orderings each play has settled (the early cutoff's bound).
    min_potential2: atomic64.Value(u64) = .init(std.math.maxInt(u64)),
    /// The nested pre-endgames' results, when the caller keeps none
    /// (Options.cache).
    own_cache: NestedCache = .{},
    own_practical_cache: practical.Cache = .{},
    cache_mutex: std.Io.Mutex = .init,
    /// The reply loops being solved that threads without a job can help
    /// with (Shared), and the threads that have one.
    share_mutex: std.Io.Mutex = .init,
    share_cond: std.Io.Condition = .init,
    shared: ?*Shared = null,
    working: usize = 0,
    /// How many times a thread without a job helped with a reply loop.
    helped: u64 = 0,
    /// During a solve: the threads' io (null on one thread) and the stop
    /// flag.
    io: ?std.Io = null,
    stop: ?*const std.atomic.Value(bool) = null,
    /// The words the tiles in play can make on the board (Go builds the
    /// same graph): moves and endgames are generated over it.
    pruned: ?wordprune.Pruned = null,
    kwg: Kwg,
    threads: []*Thread,

    /// `p` has the player to solve for on turn, with a full rack. The
    /// opponent's rack in `p` counts as unseen (`known_opp` gives what is
    /// known of it). `zobrist` and `tt` are the endgames', which the caller
    /// sizes; the solver doesn't clear the table.
    pub fn init(gpa: Allocator, p: *const Position, zobrist: *const zobrist_mod.Zobrist, tt: *ttable.Table, opts: Options) Error!Solver {
        if (p.racks[0].num_tiles != rack_tile_limit) return error.RackNotFull;
        var s: Solver = .{
            .gpa = gpa,
            .root = p.*,
            .opts = opts,
            .zobrist = zobrist,
            .tt = tt,
            .kwg = p.lexicon.kwg,
            .threads = &.{},
        };
        s.root.last_move = null;
        // Unseen: every tile less the board's and our rack's.
        const ld = p.dist;
        for (0..ld.size) |ml| s.maybe_in_bag[ml] = @intCast(ld.counts[ml]);
        for (p.board.squares[0 .. p.board.dim * p.board.dim]) |ml| {
            if (ml != 0) s.maybe_in_bag[tiles.intrinsicIndex(ml)] -= 1;
        }
        for (0..ld.size) |ml| s.maybe_in_bag[ml] -= p.racks[0].counts[ml];
        var unseen: u32 = 0;
        for (s.maybe_in_bag) |c| unseen += c;
        if (unseen <= rack_tile_limit or unseen > rack_tile_limit + max_bag) return error.BagSize;
        s.num_in_bag = @intCast(unseen - rack_tile_limit);
        for (opts.known_opp) |ml| {
            if (s.maybe_in_bag[ml] == 0) return error.BadKnownRack;
            s.maybe_in_bag[ml] -= 1;
        }
        // Go counts the orderings of the bag drawn from the bag and a full
        // rack, known tiles or not.
        s.num_combos = 1;
        for (0..s.num_in_bag) |i| s.num_combos *= rack_tile_limit + s.num_in_bag - i;
        try permutations(gpa, &s.maybe_in_bag, s.num_in_bag, &s.perms);
        errdefer s.perms.deinit(gpa);
        if (opts.eventuality) |*ev| {
            const keep = for (s.perms.items) |perm| {
                if (perm.draw.eql(ev)) break perm;
            } else return error.BadEventuality;
            s.perms.items[0] = keep;
            s.perms.shrinkRetainingCapacity(1);
        }
        try s.makeReps();
        errdefer s.freeReps();
        const pool: Rack = .{ .counts = s.unseenCounts(), .num_tiles = @intCast(unseen) };
        s.pruned = try wordprune.generate(gpa, &p.board, &p.racks[0], &pool, ld.size, p.lexicon.kwg);
        errdefer if (s.pruned) |*pr| pr.deinit(gpa);
        if (s.pruned) |*pr| s.kwg = pr.kwg();
        s.threads = try gpa.alloc(*Thread, @max(1, opts.threads));
        var made: usize = 0;
        errdefer {
            for (s.threads[0..made]) |t| t.deinit();
            gpa.free(s.threads);
        }
        for (s.threads, 0..) |*t, i| {
            t.* = try Thread.init(gpa, i, &s.root, s.kwg);
            made += 1;
        }
        return s;
    }

    pub fn deinit(self: *Solver) void {
        self.freeReps();
        self.own_cache.deinit(self.gpa);
        self.own_practical_cache.deinit(self.gpa);
        self.perms.deinit(self.gpa);
        for (self.threads) |t| t.deinit();
        self.gpa.free(self.threads);
        if (self.pruned) |*pr| pr.deinit(self.gpa);
        self.* = undefined;
    }

    fn makeReps(self: *Solver) Allocator.Error!void {
        const gpa = self.gpa;
        const perms = self.perms.items;
        var map: std.AutoHashMapUnmanaged([max_bag]MachineLetter, u32) = .empty;
        defer map.deinit(gpa);
        var k: usize = 2;
        while (k <= self.num_in_bag) : (k += 1) {
            const reps = try gpa.alloc(u32, perms.len);
            self.reps[k] = reps;
            map.clearRetainingCapacity();
            for (perms, reps, 0..) |*perm, *r, i| {
                var key: [max_bag]MachineLetter = @splat(0);
                @memcpy(key[0..perm.draw.len], perm.draw.slice());
                std.sort.pdq(MachineLetter, key[0..k], {}, std.sort.asc(MachineLetter));
                const gop = try map.getOrPut(gpa, key);
                if (!gop.found_existing) gop.value_ptr.* = @intCast(i);
                r.* = gop.value_ptr.*;
            }
            const next = try gpa.alloc(u32, perms.len);
            self.next_member[k] = next;
            // Built from the end, each ordering points at the one after it
            // in its group.
            const last = try gpa.alloc(u32, perms.len);
            defer gpa.free(last);
            @memset(last, std.math.maxInt(u32));
            var i = perms.len;
            while (i > 0) {
                i -= 1;
                next[i] = last[reps[i]];
                last[reps[i]] = @intCast(i);
            }
        }
        self.group_counts = try gpa.alloc(u64, perms.len);
        @memset(self.group_counts, 0);
        for (perms, 0..) |perm, i| self.group_counts[self.rep(self.num_in_bag, i)] += perm.count;
    }

    fn freeReps(self: *Solver) void {
        for (&self.reps, &self.next_member) |*r, *n| {
            self.gpa.free(r.*);
            r.* = &.{};
            self.gpa.free(n.*);
            n.* = &.{};
        }
        self.gpa.free(self.group_counts);
        self.group_counts = &.{};
    }

    /// The ordering solved for ordering `i` by a play that draws `k` tiles.
    pub fn rep(self: *const Solver, k: usize, i: usize) usize {
        return if (k < 2) i else self.reps[k][i];
    }

    /// The tiles play `m` draws.
    pub fn drawn(self: *const Solver, m: *const Move) usize {
        return if (m.kind == .play) @min(m.tiles_played, self.num_in_bag) else 0;
    }

    /// Ordering `idx` gets the outcome of `r`, which leads to the same
    /// position.
    fn copyRow(self: *Solver, acc: *Acc, r: usize, idx: usize, empties: bool) void {
        const src = acc.rows[r];
        const ct = self.perms.items[idx].count;
        acc.rows[idx] = .{ .outcome = src.outcome, .count = if (src.outcome == .none) 0 else ct, .finalized = src.finalized };
        if (src.finalized) {
            acc.credit(src.outcome, ct);
            if (empties) _ = self.min_potential2.fetchMin(2 * self.num_combos -| acc.points(), .monotonic);
        }
    }

    /// The nested pre-endgames' results: the caller's, or the solver's own.
    fn nestedCache(self: *Solver) *NestedCache {
        return self.opts.cache orelse &self.own_cache;
    }

    /// The same of the practical model.
    pub fn practicalCache(self: *Solver) *practical.Cache {
        return self.opts.practical_cache orelse &self.own_practical_cache;
    }

    /// The root position, as the nested cache tells positions apart: the
    /// board, our rack, the scores and the scoreless turns.
    fn rootKey(self: *const Solver) u64 {
        const r = &self.root;
        var h: std.hash.Wyhash = .init(0);
        h.update(std.mem.sliceAsBytes(r.board.squares[0 .. r.board.dim * r.board.dim]));
        h.update(&r.racks[0].counts);
        h.update(std.mem.asBytes(&r.scores));
        h.update(std.mem.asBytes(&r.scoreless_turns));
        return h.final();
    }

    /// Whether `m` is one of the plays given with `also`.
    pub fn isAlso(self: *const Solver, m: *const Move) bool {
        for (self.opts.also) |*a| {
            if (sameMove(a, m)) return true;
        }
        return false;
    }

    /// The root position with the bag holding `perm` and the opponent the
    /// rest of the unseen tiles.
    pub fn rootNode(self: *const Solver, perm: *const Perm, n: *Node) void {
        n.pos = self.root;
        var opp = self.unseenCounts();
        for (perm.draw.slice()) |ml| opp[ml] -= 1;
        n.pos.racks[1] = .{};
        for (opp, 0..) |c, ml| {
            for (0..c) |_| n.pos.racks[1].add(@intCast(ml));
        }
        n.bag = perm.draw;
        n.us = true;
        n.scoreless = if (self.root.scoreless_turns + 1 >= self.root.max_scoreless_turns) 1 else 0;
        n.over = false;
    }

    /// The unseen tiles with the known opponent tiles back in.
    pub fn unseenCounts(self: *const Solver) [max_alpha]u8 {
        var c = self.maybe_in_bag;
        for (self.opts.known_opp) |ml| c[ml] += 1;
        return c;
    }

    /// Solves the pre-endgame on the solver's threads, as a group on `io`
    /// if there are several. With `stop`, the solve ends when it is set,
    /// with the last endgame depth finished (Result.stopped).
    pub fn solve(self: *Solver, io: ?std.Io, stop: ?*const std.atomic.Value(bool)) Error!Result {
        const gpa = self.gpa;
        const t = self.threads[0];
        self.io = if (self.threads.len > 1) io else null;
        self.stop = stop;
        defer {
            self.io = null;
            self.stop = null;
        }
        var plays: std.ArrayList(Play) = .empty;
        defer {
            for (plays.items) |*p| {
                gpa.free(p.acc.rows);
                gpa.free(p.chances);
            }
            plays.deinit(gpa);
        }
        // The candidates, best static equity first.
        const ctx = self.root.equityContext();
        var moves: std.ArrayList(Move) = .empty;
        defer moves.deinit(gpa);
        if (self.opts.only.len > 0) {
            try moves.appendSlice(gpa, self.opts.only);
        } else {
            t.nodes[0].pos = self.root;
            try moves.appendSlice(gpa, try t.genAll(&t.nodes[0], 0));
            // A play given with `also` that the generator doesn't make (a
            // phony that stood) is solved as given.
            for (self.opts.also) |*a| {
                if (a.kind != .play) continue;
                for (moves.items) |*m| {
                    if (sameMove(m, a)) break;
                } else try moves.append(gpa, a.*);
            }
        }
        const eqs = try gpa.alloc(f64, moves.items.len);
        defer gpa.free(eqs);
        for (moves.items, eqs) |*m, *e| {
            const leave = m.leave(&self.root.racks[0], self.root.dist);
            e.* = ctx.equity(m, &leave);
        }
        {
            const order = try gpa.alloc(usize, moves.items.len);
            defer gpa.free(order);
            for (order, 0..) |*o, i| o.* = i;
            std.sort.pdq(usize, order, SortCtx{ .moves = moves.items, .eqs = eqs }, SortCtx.lessThan);
            for (order) |i| {
                const rows = try gpa.alloc(Row, self.perms.items.len);
                @memset(rows, .{});
                const chances: []Chance = if (self.opts.model == .practical) try gpa.alloc(Chance, rows.len) else &.{};
                try plays.append(gpa, .{ .move = moves.items[i], .equity = eqs[i], .acc = .{ .rows = rows }, .chances = chances });
            }
        }

        var last: ?Result = null;
        errdefer if (last) |*l| l.deinit(gpa);
        self.plies = if (self.opts.iterative_deepening) 1 else self.opts.plies;
        defer for (plays.items) |*p| {
            gpa.free(p.prev_loss);
            p.prev_loss = &.{};
        };
        const first_depth = self.plies;
        while (self.plies <= self.opts.plies) : (self.plies += 1) {
            if (self.plies > first_depth and (self.opts.early_cutoff or self.opts.skip_loss)) {
                for (plays.items) |*p| {
                    if (p.prev_loss.len == 0) p.prev_loss = try gpa.alloc(bool, self.perms.items.len);
                    for (p.acc.rows, p.prev_loss) |row, *l| l.* = row.outcome == .loss;
                }
            }
            for (plays.items) |*p| {
                @memset(p.acc.rows, .{});
                p.acc = .{ .rows = p.acc.rows, .trace = if (self.opts.eventuality != null) &p.trace else null };
                p.cut.store(false, .monotonic);
                p.trace = .{};
                p.lost = 0;
                p.settled = 0;
                p.lost_one = false;
            }
            self.min_potential2.store(std.math.maxInt(u64), .monotonic);
            self.searching.store(self.plies, .monotonic);
            switch (self.opts.model) {
                .pessimistic => self.nestedCache().ready(gpa, self.plies, self.opts.nested_depth_limit, self.opts.skip_deep_pass, self.rootKey()),
                .practical => self.practicalCache().ready(gpa, self.plies, self.opts.skip_deep_pass, self.rootKey()),
            }
            const stopped = blk: {
                (switch (self.opts.model) {
                    .pessimistic => self.solvePlays(plays.items),
                    .practical => practical.solvePlays(self, plays.items),
                }) catch |err| switch (err) {
                    error.Stopped => break :blk true,
                    else => |e| return e,
                };
                std.sort.insertion(Play, plays.items, {}, byPoints);
                if (self.opts.tiebreak) self.tiebreak(plays.items) catch |err| switch (err) {
                    error.Stopped => break :blk true,
                    else => |e| return e,
                };
                break :blk false;
            };
            if (stopped) {
                if (last) |*l| {
                    l.stopped = true;
                    self.plies = l.plies;
                    return l.*;
                }
                std.sort.insertion(Play, plays.items, {}, byPoints);
                var r = try self.result(plays.items);
                r.stopped = true;
                return r;
            }
            if (last) |*l| l.deinit(gpa);
            last = null;
            last = try self.result(plays.items);
            if (self.opts.progress) |pr| pr.report(pr.ctx, &last.?);
        }
        // The depth of the results, which an explanation searches at.
        self.plies = last.?.plies;
        return last.?;
    }

    /// The results of `plays` as they stand.
    fn result(self: *Solver, plays: []Play) Allocator.Error!Result {
        const gpa = self.gpa;
        const out = try gpa.alloc(PlayResult, plays.len);
        var done: usize = 0;
        errdefer {
            for (out[0..done]) |r| gpa.free(r.outcomes);
            gpa.free(out);
        }
        for (plays, out) |*p, *r| {
            var n: usize = 0;
            for (p.acc.rows) |row| {
                if (row.outcome != .none) n += 1;
            }
            const outcomes = try gpa.alloc(PlayOutcome, n);
            n = 0;
            for (p.acc.rows, self.perms.items, 0..) |row, perm, i| {
                if (row.outcome == .none) continue;
                outcomes[n] = .{
                    .draw = perm.draw,
                    .outcome = row.outcome,
                    .count = row.count,
                    .chance = if (p.chances.len > 0) p.chances[i] else .ofOutcome(row.outcome),
                };
                n += 1;
            }
            r.* = .{
                .move = p.move,
                .points = p.points(),
                .points2 = if (p.chances.len > 0) @round(2 * p.points()) else p.acc.points(),
                .losses2 = if (p.chances.len > 0) @round(2 * p.lost) else p.acc.losses(),
                .spread = if (p.acc.spread_set.load(.monotonic)) p.acc.spread.load(.monotonic) else null,
                .cut = p.cut.load(.monotonic),
                .outcomes = outcomes,
                .replies = if (p.trace.loss != null) p.trace.tried else p.trace.replies,
                .decisive = p.trace.loss orelse p.trace.draw,
            };
            done += 1;
        }
        var endgames: u64 = 0;
        for (self.threads) |th| endgames += th.endgames;
        return .{ .plays = out, .endgames = endgames, .plies = self.plies };
    }

    pub const SoFar = struct {
        endgames: u64,
        nodes: u64,
        /// The depth being solved (0: none yet), and the jobs of its solve,
        /// or of the tiebreak after it, done and in all (total 0: none
        /// shared out yet).
        searching: u32,
        done: u64,
        total: u64,
        unit: JobUnit,
        tiebreak: bool,
    };

    /// Endgames solved so far, and their positions, by every thread, and
    /// how far through its depth the solve is: safe to read while the
    /// search runs, on another thread.
    pub fn progressSoFar(self: *const Solver) SoFar {
        var e: u64 = 0;
        var n: u64 = 0;
        for (self.threads) |th| {
            e += th.published_endgames.load(.monotonic);
            n += th.published_nodes.load(.monotonic);
        }
        return .{
            .endgames = e,
            .nodes = n,
            .searching = self.searching.load(.monotonic),
            .done = self.jobs_done.load(.monotonic),
            .total = self.jobs_total.load(.monotonic),
            .unit = @fromBackingInt(@intCast(self.jobs_unit.load(.monotonic))),
            .tiebreak = self.jobs_tiebreak.load(.monotonic),
        };
    }

    /// Solves every play: each a job, or each ordering of each play when
    /// there are fewer plays than threads (Go's per-permutation jobs).
    fn solvePlays(self: *Solver, plays: []Play) Error!void {
        const per_perm = plays.len < self.threads.len;
        if (per_perm and self.threads.len > 1) {
            var units: usize = 0;
            for (plays) |*p| {
                if (self.skipped(p)) continue;
                const k = self.drawn(&p.move);
                for (0..self.perms.items.len) |i| {
                    if (self.rep(k, i) == i) units += 1;
                }
            }
            if (units < self.threads.len) return self.solveByReplies(plays, units);
        }
        defer for (plays) |*p| {
            self.gpa.free(p.order);
            p.order = &.{};
        };
        if (per_perm and (self.opts.early_cutoff or self.opts.skip_loss)) {
            // Each play's orderings hardest first, as the jobs take them
            // (Go's computeSortedOptions).
            const t = self.threads[0];
            for (plays) |*p| {
                if (self.skipped(p)) continue;
                try self.hardestFirst(t, p, self.drawn(&p.move), false);
                p.order = try self.gpa.alloc(u32, t.ordered.items.len);
                for (p.order, t.ordered.items) |*o, x| o.* = x.idx;
            }
        }
        var jobs: Jobs = .{
            .plays = plays,
            .per_perm = per_perm,
            .total = if (per_perm) plays.len * self.perms.items.len else plays.len,
        };
        try self.runJobs(&jobs);
        if (per_perm) {
            for (plays) |*p| {
                const k = self.drawn(&p.move);
                for (0..self.perms.items.len) |i| {
                    const r = self.rep(k, i);
                    if (r != i) self.copyRow(&p.acc, r, i, self.emptiesBag(&p.move));
                }
                p.acc.finalize();
            }
        }
    }

    /// solvePlays with each (play, ordering) a unit whose replies are the
    /// jobs. A unit's outcome is the worst of its replies' (each solved as
    /// the reply loop of recurse would), and the replies after the first
    /// that beats us aren't solved.
    fn solveByReplies(self: *Solver, plays: []Play, num_units: usize) Error!void {
        const gpa = self.gpa;
        const t = self.threads[0];
        const units = try gpa.alloc(Unit, num_units);
        var made: usize = 0;
        defer {
            for (units[0..made]) |*u| {
                gpa.free(u.replies);
                gpa.free(u.outcomes);
            }
            gpa.free(units);
        }
        var total: usize = 0;
        for (plays) |*p| {
            if (self.skipped(p)) continue;
            const k = self.drawn(&p.move);
            for (self.perms.items, 0..) |*perm, i| {
                if (self.rep(k, i) != i) continue;
                const u = &units[made];
                u.* = .{ .play = p, .idx = i, .first_job = total };
                made += 1;
                if (!self.emptiesBag(&p.move)) {
                    self.rootNode(perm, &t.nodes[0]);
                    play(&t.nodes[0], &t.nodes[1], &p.move);
                    if (!t.nodes[1].over and t.nodes[1].bag.len > 0) {
                        u.replies = try gpa.dupe(Move, try t.genAll(&t.nodes[1], 1));
                        sortReplies(u.replies, p.move.kind == .pass);
                        u.outcomes = try gpa.alloc(Outcome, u.replies.len);
                        @memset(u.outcomes, .none);
                    }
                }
                total += u.jobs();
            }
        }
        var jobs: Jobs = .{ .plays = plays, .per_perm = true, .units = units, .total = total };
        try self.runJobs(&jobs);
        for (units) |*u| {
            const p = u.play;
            if (u.replies.len == 0 or p.cut.load(.monotonic)) continue;
            var o: Outcome = .win;
            var tr: Trace = .{ .replies = @intCast(u.replies.len) };
            for (u.outcomes, u.replies, 0..) |ro, *r, i| {
                if (ro == .loss) {
                    o = .loss;
                    tr.loss = r.*;
                    tr.tried = @intCast(i + 1);
                    break;
                }
                if (ro == .draw and o != .draw) {
                    o = .draw;
                    tr.draw = r.*;
                }
            }
            p.acc.record(o, u.idx, self.perms.items[u.idx].count, false);
            if (p.acc.trace) |pt| pt.* = tr;
        }
        for (plays) |*p| {
            const k = self.drawn(&p.move);
            for (0..self.perms.items.len) |i| {
                const r = self.rep(k, i);
                if (r != i) self.copyRow(&p.acc, r, i, self.emptiesBag(&p.move));
            }
            p.acc.finalize();
        }
    }

    /// Job `j` of the units: one reply of one, or a unit solved whole.
    fn unitJob(self: *Solver, t: *Thread, units: []Unit, j: usize) Error!void {
        var ui: usize = 0;
        while (ui + 1 < units.len and units[ui + 1].first_job <= j) ui += 1;
        const u = &units[ui];
        const p = u.play;
        if (p.cut.load(.monotonic)) return;
        if (self.cutNow(p)) {
            p.cut.store(true, .monotonic);
            return;
        }
        const perm = &self.perms.items[u.idx];
        self.rootNode(perm, &t.nodes[0]);
        if (u.replies.len == 0) return self.recurse(t, &p.acc, 0, &p.move, u.idx, perm.count, self.emptiesBag(&p.move), false, 0, true);
        const ri = j - u.first_job;
        self.setJob(t, u, ri);
        defer self.setJob(t, null, 0);
        if (ri > u.first_loss.load(.monotonic)) return;
        play(&t.nodes[0], &t.nodes[1], &p.move);
        var row: [1]Row = .{.{}};
        var acc: Acc = .{ .rows = &row };
        self.recurse(t, &acc, 1, &u.replies[ri], 0, perm.count, false, false, 0, false) catch |err| {
            // Cancelled: an earlier reply beats us, so this one isn't
            // needed.
            if (err == error.Stopped and t.cancel.load(.monotonic)) {
                if (self.stop) |st| if (st.load(.monotonic)) return err;
                return;
            }
            return err;
        };
        u.outcomes[ri] = row[0].outcome;
        if (row[0].outcome != .loss) return;
        self.lockShared();
        defer self.unlockShared();
        _ = u.first_loss.fetchMin(ri, .monotonic);
        self.cancelUnneeded();
    }

    fn lockShared(self: *Solver) void {
        if (self.io) |io| self.share_mutex.lockUncancelable(io);
    }

    fn unlockShared(self: *Solver) void {
        if (self.io) |io| self.share_mutex.unlock(io);
    }

    /// Whether thread `t`'s work at a reply loop, `in` or one it is inside
    /// of, or at its reply job, is no longer needed. Under share_mutex.
    fn unneeded(t: *const Thread, in: ?*const InShared) bool {
        var it = in;
        while (it) |x| : (it = x.outer) {
            if (x.shared.abandoned or x.shared.decided(x.reply)) return true;
        }
        return if (t.unit) |u| t.reply > u.first_loss.load(.monotonic) else false;
    }

    /// Stops the threads whose work is no longer needed. Under share_mutex.
    fn cancelUnneeded(self: *Solver) void {
        for (self.threads) |t| {
            if (unneeded(t, t.in)) t.cancel.store(true, .monotonic);
        }
    }

    /// The replies to the node of `level` for ordering `idx` (count `ct`)
    /// into `acc`, with the help of threads that have no job left: the
    /// reply loop of recurse, to the same outcome.
    fn shareReplies(self: *Solver, t: *Thread, acc: *Acc, level: usize, replies: []const Move, idx: usize, ct: u32, nested: u32, trace: ?*Trace) Error!void {
        var sh: Shared = .{
            .node = &t.nodes[level],
            .level = level,
            .replies = replies,
            .count = ct,
            .nested = nested,
            .first = trace != null,
        };
        var in: InShared = .{ .shared = &sh, .outer = t.in };
        self.lockShared();
        t.in = &in;
        sh.link = self.shared;
        self.shared = &sh;
        self.share_cond.broadcast(self.io.?);
        self.unlockShared();
        const res = self.takeReplies(t, &in);
        self.lockShared();
        var at = &self.shared;
        while (at.*) |x| : (at = &x.link) {
            if (x != &sh) continue;
            at.* = x.link;
            break;
        }
        if (res) |_| {} else |_| {
            sh.abandoned = true;
            self.cancelUnneeded();
        }
        while (sh.helpers > 0) self.share_cond.waitUncancelable(self.io.?, &self.share_mutex);
        t.in = in.outer;
        t.cancel.store(unneeded(t, t.in), .monotonic);
        self.unlockShared();
        try res;
        if (sh.err) |err| return err;
        const loss = sh.loss.load(.monotonic);
        const draw = sh.draw.load(.monotonic);
        const before = acc.rows[idx].outcome;
        acc.record(if (loss != Shared.none) .loss else if (draw != Shared.none) .draw else .win, idx, ct, false);
        const tr = trace orelse return;
        if (draw != Shared.none and (loss == Shared.none or draw < loss)) tr.note(&replies[draw], draw, replies.len, before, .draw);
        if (loss != Shared.none) tr.note(&replies[loss], loss, replies.len, before, .loss);
        tr.replies = @intCast(replies.len);
    }

    /// Solves replies of the loop `in` until none is left or needed.
    fn takeReplies(self: *Solver, t: *Thread, in: *InShared) Error!void {
        const sh = in.shared;
        while (true) {
            const i = sh.next.fetchAdd(1, .monotonic);
            if (i >= sh.replies.len) return;
            {
                self.lockShared();
                defer self.unlockShared();
                in.reply = i;
                if (sh.abandoned or sh.decided(i)) return;
            }
            var row: [1]Row = .{.{}};
            var acc: Acc = .{ .rows = &row };
            self.recurse(t, &acc, sh.level, &sh.replies[i], 0, sh.count, false, false, sh.nested, false) catch |err| {
                if (err != error.Stopped) return err;
                if (self.stop) |st| if (st.load(.monotonic)) return err;
                self.lockShared();
                defer self.unlockShared();
                // Cancelled: from outside this loop, or only here.
                if (unneeded(t, in.outer)) return err;
                t.cancel.store(false, .monotonic);
                return;
            };
            switch (row[0].outcome) {
                .loss => {
                    self.lockShared();
                    defer self.unlockShared();
                    _ = sh.loss.fetchMin(i, .monotonic);
                    self.cancelUnneeded();
                },
                .draw => _ = sh.draw.fetchMin(i, .monotonic),
                else => {},
            }
        }
    }

    /// A thread with no job left helps with the reply loops of those still
    /// on theirs, the ones nearest the root first, until none is.
    fn help(self: *Solver, t: *Thread) void {
        const io = self.io orelse return;
        self.lockShared();
        defer self.unlockShared();
        self.working -= 1;
        // The last one: no more loops to come.
        if (self.working == 0) self.share_cond.broadcast(io);
        while (self.working > 0) {
            var most: ?*Shared = null;
            var it = self.shared;
            while (it) |x| : (it = x.link) {
                if (x.abandoned or x.next.load(.monotonic) >= x.replies.len or x.decided(Shared.none)) continue;
                if (most == null or x.level < most.?.level) most = x;
            }
            const sh = most orelse {
                self.share_cond.waitUncancelable(io, &self.share_mutex);
                continue;
            };
            sh.helpers += 1;
            var in: InShared = .{ .shared = sh };
            t.in = &in;
            t.cancel.store(false, .monotonic);
            self.unlockShared();
            t.nodes[sh.level] = sh.node.*;
            const res = self.takeReplies(t, &in);
            self.lockShared();
            self.helped += 1;
            t.in = null;
            t.cancel.store(false, .monotonic);
            res catch |err| {
                // (Stopped because the loop was given up is no failure.)
                if (!sh.abandoned) {
                    sh.err = err;
                    sh.abandoned = true;
                    self.cancelUnneeded();
                }
            };
            sh.helpers -= 1;
            if (sh.helpers == 0) self.share_cond.broadcast(io);
        }
    }

    /// Thread `t` takes up reply job `ri` of `u` (null: none), uncancelled.
    fn setJob(self: *Solver, t: *Thread, u: ?*Unit, ri: usize) void {
        self.lockShared();
        defer self.unlockShared();
        t.unit = u;
        t.reply = ri;
        t.cancel.store(false, .monotonic);
    }

    fn runJobs(self: *Solver, jobs: *Jobs) Error!void {
        var total: u64 = 0;
        for (0..jobs.total) |j| {
            if (self.isWork(jobs, j)) total += 1;
        }
        const unit: JobUnit = if (jobs.units != null) .replies else if (jobs.per_perm) .orderings else .plays;
        self.jobs_done.store(0, .monotonic);
        self.jobs_unit.store(@backingInt(unit), .monotonic);
        self.jobs_tiebreak.store(jobs.tiebreak != null, .monotonic);
        self.jobs_total.store(total, .monotonic);
        if (self.io) |io| {
            var group: std.Io.Group = .init;
            self.working = 1;
            for (self.threads[1..]) |t| {
                self.lockShared();
                self.working += 1;
                self.unlockShared();
                group.concurrent(io, work, .{ self, t, jobs }) catch {
                    self.lockShared();
                    self.working -= 1;
                    self.unlockShared();
                    break;
                };
            }
            self.work(self.threads[0], jobs);
            group.await(io) catch {};
        } else self.work(self.threads[0], jobs);
        if (jobs.failed.load(.monotonic)) return jobs.err;
    }

    fn work(self: *Solver, t: *Thread, jobs: *Jobs) void {
        defer self.help(t);
        while (!jobs.failed.load(.monotonic)) {
            const j = jobs.next.fetchAdd(1, .monotonic);
            if (j >= jobs.total) return;
            self.job(t, jobs, j) catch |err| {
                if (!jobs.failed.swap(true, .monotonic)) jobs.err = err;
                return;
            };
            if (self.isWork(jobs, j)) _ = self.jobs_done.fetchAdd(1, .monotonic);
        }
    }

    /// Job `j` solves something (progress counts it): not an ordering that
    /// another stands for, nor a play left unsolved. A job a cutoff ends
    /// early still counts: its work is done.
    fn isWork(self: *const Solver, jobs: *const Jobs, j: usize) bool {
        if (jobs.units != null) return true;
        const nperms = self.perms.items.len;
        if (jobs.tiebreak != null) {
            const idx = j % nperms;
            return self.rep(self.num_in_bag, idx) == idx;
        }
        if (!jobs.per_perm) return !self.skipped(&jobs.plays[j]);
        const p = &jobs.plays[j / nperms];
        const idx: usize = if (p.order.len > 0) p.order[j % nperms] else j % nperms;
        return !self.skipped(p) and self.rep(self.drawn(&p.move), idx) == idx;
    }

    fn job(self: *Solver, t: *Thread, jobs: *Jobs, j: usize) Error!void {
        const nperms = self.perms.items.len;
        if (jobs.units) |units| return self.unitJob(t, units, j);
        if (jobs.tiebreak) |idxs| {
            const p = &jobs.plays[idxs[j / nperms]];
            const idx = j % nperms;
            // The play empties the bag: one endgame for each set of tiles
            // we draw, weighed by the orderings it stands for.
            if (self.rep(self.num_in_bag, idx) != idx) return;
            self.rootNode(&self.perms.items[idx], &t.nodes[0]);
            return self.recurse(t, &p.acc, 0, &p.move, idx, @intCast(self.group_counts[idx]), true, true, 0, true);
        }
        if (!jobs.per_perm) return self.solvePlay(t, &jobs.plays[j]);
        const p = &jobs.plays[j / nperms];
        const idx: usize = if (p.order.len > 0) p.order[j % nperms] else j % nperms;
        if (p.cut.load(.monotonic)) return;
        if (self.cutNow(p)) {
            p.cut.store(true, .monotonic);
            return;
        }
        if (self.skipped(p)) return;
        if (self.rep(self.drawn(&p.move), idx) != idx) return;
        self.rootNode(&self.perms.items[idx], &t.nodes[0]);
        try self.recurse(t, &p.acc, 0, &p.move, idx, self.perms.items[idx].count, self.emptiesBag(&p.move), false, 0, true);
    }

    /// Plays leaving more than max_tiles_left tiles in the bag aren't
    /// solved (unless the plays to solve were named, or the play is one
    /// of `also`).
    pub fn skipped(self: *const Solver, p: *const Play) bool {
        const tp = if (p.move.kind == .play) p.move.tiles_played else 0;
        const left = @as(i32, self.num_in_bag) - @as(i32, tp);
        if (self.opts.max_tiles_left < 0 or left <= self.opts.max_tiles_left or self.opts.only.len > 0) return false;
        return !self.isAlso(&p.move);
    }

    const SortCtx = struct {
        moves: []const Move,
        eqs: []const f64,
        fn lessThan(c: SortCtx, a: usize, b: usize) bool {
            return equity.better(&c.moves[a], c.eqs[a], &c.moves[b], c.eqs[b]);
        }
    };

    fn byPoints(_: void, a: Play, b: Play) bool {
        return a.points() > b.points();
    }

    /// Whether the cutoffs stop play `p` now.
    fn cutNow(self: *const Solver, p: *const Play) bool {
        if (self.isAlso(&p.move)) return false;
        if (self.opts.skip_loss and p.acc.losses() > 0) return true;
        return self.opts.early_cutoff and p.acc.losses() > self.min_potential2.load(.monotonic);
    }

    /// Solves play `p` for every ordering on thread `t` (Go's per-play job).
    /// With a cutoff on, the orderings are solved hardest first and each
    /// counts as soon as it is solved, as Go's do: a play that can't be
    /// best shows its losses early and is stopped.
    fn solvePlay(self: *Solver, t: *Thread, p: *Play) Error!void {
        if (self.cutNow(p)) {
            p.cut.store(true, .monotonic);
            return;
        }
        if (self.skipped(p)) return;
        const empties = self.emptiesBag(&p.move);
        const k = self.drawn(&p.move);
        try self.hardestFirst(t, p, k, true);
        for (t.ordered.items) |o| {
            const idx = o.idx;
            if (self.cutNow(p)) {
                p.cut.store(true, .monotonic);
                return;
            }
            self.rootNode(&self.perms.items[idx], &t.nodes[0]);
            try self.recurse(t, &p.acc, 0, &p.move, idx, self.perms.items[idx].count, empties, false, 0, true);
            self.settle(&p.acc, k, idx, empties);
        }
        p.acc.finalize();
    }

    /// Ordering `idx` of a play drawing `k` tiles is solved: its outcome
    /// counts, and it goes to the orderings it stands for.
    fn settle(self: *Solver, acc: *Acc, k: usize, idx: usize, empties: bool) void {
        const row = &acc.rows[idx];
        if (!row.finalized) {
            acc.credit(row.outcome, row.count);
            row.finalized = true;
        }
        // Whatever the play leaves in the bag, the orderings it has settled
        // bound the losses it can end with.
        _ = self.min_potential2.fetchMin(2 * self.num_combos -| acc.points(), .monotonic);
        if (k < 2) return;
        var i = self.next_member[k][idx];
        while (i != std.math.maxInt(u32)) : (i = self.next_member[k][i]) self.copyRow(acc, idx, i, empties);
    }

    /// The orderings of play `p` (drawing `k` tiles) in the order to solve
    /// them, into `t.ordered`: with a cutoff on, those the play lost at the
    /// depth before first, then those where the opponent's best reply by
    /// score plus leave is biggest (Go's oppEstimate), else as they are. `reps_only`: only the orderings solved (one for
    /// each set of tiles the play draws).
    fn hardestFirst(self: *Solver, t: *Thread, p: *const Play, k: usize, reps_only: bool) Allocator.Error!void {
        const gpa = self.gpa;
        t.ordered.clearRetainingCapacity();
        const sort = self.opts.early_cutoff or self.opts.skip_loss;
        for (self.perms.items, 0..) |*perm, i| {
            if (reps_only and self.rep(k, i) != i) continue;
            var opp: f64 = -std.math.inf(f64);
            if (sort and self.rep(k, i) == i) {
                self.rootNode(perm, &t.nodes[0]);
                play(&t.nodes[0], &t.nodes[1], &p.move);
                if (!t.nodes[1].over) {
                    for (try t.genAll(&t.nodes[1], 1)) |*r| opp = @max(opp, estimate(&t.nodes[1], r));
                }
            }
            const prev = p.prev_loss.len > 0 and p.prev_loss[i];
            try t.ordered.append(gpa, .{ .idx = @intCast(i), .opp = opp, .prev = prev });
        }
        if (!sort) return;
        std.sort.block(Ordered, t.ordered.items, {}, struct {
            fn gt(_: void, a: Ordered, b: Ordered) bool {
                if (a.prev != b.prev) return a.prev;
                return a.opp > b.opp;
            }
        }.gt);
    }

    /// Plays `m` at the node of `level` and values what follows for
    /// ordering `idx` (count `ct`) into `acc` (recursiveSolve). `empties`:
    /// the play being solved empties the bag (its outcomes are final at
    /// once); `full`: the tiebreak's full-window search, which adds up
    /// spread; `top`: a play of the root (whose emptying endgames feed the
    /// early cutoff).
    fn recurse(self: *Solver, t: *Thread, acc: *Acc, level: usize, m: *const Move, idx: usize, ct: u32, empties: bool, full: bool, nested: u32, top: bool) Error!void {
        if (self.stop) |st| if (st.load(.monotonic)) return error.Stopped;
        if (t.cancel.load(.monotonic)) return error.Stopped;
        if (!full and acc.hasLoss(idx)) return;
        const child = &t.nodes[level + 1];
        play(&t.nodes[level], child, m);
        if (child.over or child.bag.len == 0) {
            const final = try self.evaluate(t, child, full);
            if (full and top) {
                acc.addSpread(@as(i64, final) * ct);
                return;
            }
            const o: Outcome = if (final > 0) .win else if (final < 0) .loss else .draw;
            acc.record(o, idx, ct, empties);
            if (empties and top) {
                const bound = 2 * self.num_combos -| acc.points();
                _ = self.min_potential2.fetchMin(bound, .monotonic);
            }
            return;
        }
        if (child.us) {
            try self.ourTurn(t, acc, level + 1, idx, ct, empties, nested);
        } else {
            const replies = try t.genAll(child, level + 1);
            // Best score first (a pass first after a pass), as Go tries
            // them: a reply that beats us ends the ordering, and is often
            // a big play. Only the time changes.
            sortReplies(replies, m.kind == .pass);
            const trace = if (level == 0 and top and !full) acc.trace else null;
            if (self.io != null and !full) return self.shareReplies(t, acc, level + 1, replies, idx, ct, nested, trace);
            for (replies, 0..) |*r, i| {
                const before = acc.rows[idx].outcome;
                try self.recurse(t, acc, level + 1, r, idx, ct, empties, full, nested, top);
                if (trace) |tr| tr.note(r, i, replies.len, before, acc.rows[idx].outcome);
                if (!full and acc.hasLoss(idx)) break;
            }
        }
    }

    /// The final spread for us at `n`, whose bag is empty or whose game is
    /// over: the endgame's search for the player on turn.
    pub fn evaluate(self: *Solver, t: *Thread, n: *const Node, full: bool) Error!i32 {
        if (n.over) return n.spreadForUs();
        const pos = &t.eg_pos;
        pos.* = n.pos;
        pos.scoreless_turns = n.scoreless;
        pos.max_scoreless_turns = 2;
        pos.last_move = null;
        // Macondo's quick search: a fixed depth (deepened to it or not:
        // Options.endgame_deepening), the window (-1, 1) unless the spread
        // is wanted, and no sure bounds. A forced pass takes no ply, and the
        // playouts count what going out earns, as in MAGPIE's searches (not
        // Go's).
        const opts: endgame.Options = .{
            .iterative_deepening = self.opts.endgame_deepening,
            .first_win = !full,
            .sure_out = false,
            .precise_pure = false,
            .clear_tt = false,
            .pruned_kwg = false,
            .kwg = self.kwg,
            .complete_line = false,
        };
        const solver = if (t.eg) |eg| blk: {
            eg.reset(pos, opts);
            break :blk eg;
        } else blk: {
            t.eg = try endgame.Solver.initIn(self.gpa, pos, self.zobrist, self.tt, opts, &t.ws, 0);
            break :blk t.eg.?;
        };
        solver.stop = self.stop;
        solver.halt = &t.cancel;
        const res = try solver.solve(self.plies, null, null);
        // Halted, the search returns the last depth it finished (none: a
        // value of 0), which is no value for the endgame: stopped, lest it
        // make a nested pre-endgame's stored result.
        if (self.stop) |st| if (st.load(.monotonic)) return error.Stopped;
        if (t.cancel.load(.monotonic)) return error.Stopped;
        t.endgames += 1;
        t.nodes_done += res.nodes;
        t.published_endgames.store(t.endgames, .monotonic);
        t.published_nodes.store(t.nodes_done, .monotonic);
        const final = @as(i32, res.value) + pos.scores[0] - pos.scores[1];
        return if (n.us) final else -final;
    }

    /// Our turn at the node of `level`, with tiles in the bag
    /// (iterateOurReplies).
    fn ourTurn(self: *Solver, t: *Thread, acc: *Acc, level: usize, idx: usize, ct: u32, empties: bool, nested: u32) Error!void {
        const limit = self.opts.nested_depth_limit;
        if (limit >= 0 and nested + 1 > limit) {
            const plays = try t.ourLaterPlays(&t.nodes[level], level, self.opts.skip_deep_pass);
            const best = self.bestPlay(&t.nodes[level], plays);
            return self.recurse(t, acc, level, &best, idx, ct, empties, false, nested, false);
        }
        const o = try self.nestedSolve(t, level, nested + 1);
        acc.record(o, idx, ct, empties);
    }

    /// Our best play at `n` by score plus leave value, ties going by
    /// equity.tiebreaksBetter (bestNestedPlay).
    fn bestPlay(self: *const Solver, n: *const Node, plays: []const Move) Move {
        _ = self;
        var best: usize = 0;
        var best_est: f64 = 0;
        for (plays, 0..) |*m, i| {
            const est = estimate(n, m);
            if (i == 0 or est > best_est or (est == best_est and equity.tiebreaksBetter(m, &plays[best]))) {
                best = i;
                best_est = est;
            }
        }
        return plays[best];
    }

    /// The nested pre-endgame at the node of `level`: our turn with tiles
    /// in the bag, solved across every ordering of what we can't see
    /// (nestedOurTurnSolve). Returns the verdict for the node's own bag.
    fn nestedSolve(self: *Solver, t: *Thread, level: usize, depth: u32) Error!Outcome {
        return self.nestedSolveDetail(t, level, depth, null);
    }

    /// What a nested pre-endgame found, for an explanation.
    const Detail = struct {
        /// The first of the plays tied for best (in the order tried).
        best: Move = undefined,
        /// The verdict for each ordering, and how many orderings of the
        /// unseen tiles it stands for.
        subs: []SubVerdict = &.{},
        unseen: [max_alpha]u8 = undefined,
    };

    /// nestedSolve; with `detail`, described too (from the cache if the
    /// solve stored it; `detail.subs` is the caller's after).
    fn nestedSolveDetail(self: *Solver, t: *Thread, level: usize, depth: u32, detail: ?*Detail) Error!Outcome {
        const gpa = self.gpa;
        const n = &t.nodes[level];
        const dim = n.pos.board.dim;
        var key: CacheKey = .{
            .board = self.zobrist.boardHash(n.pos.board.squares[0 .. dim * dim]),
            .ours = n.pos.racks[0].counts,
            .unseen = n.pos.racks[1].counts,
            .scoreless = n.scoreless,
            .spread = n.pos.scores[0] - n.pos.scores[1],
        };
        for (n.bag.slice()) |ml| key.unseen[ml] += 1;
        var sub: std.ArrayList(Perm) = .empty;
        defer sub.deinit(gpa);
        if (self.cacheGet(key)) |entry| {
            if (detail) |d| {
                try permutations(gpa, &key.unseen, n.bag.len, &sub);
                try describe(gpa, d, &key, entry.best, sub.items, entry.verdicts, &n.bag);
            }
            for (entry.verdicts) |v| {
                if (v.draw.eql(&n.bag)) return v.outcome;
            }
            return .none;
        }
        try permutations(gpa, &key.unseen, n.bag.len, &sub);

        const ours = try gpa.dupe(Move, try t.ourLaterPlays(n, level, self.opts.skip_deep_pass));
        defer gpa.free(ours);
        // Strongest first, so the leader's losses cut the others short.
        std.sort.pdq(Move, ours, n, struct {
            fn lt(node: *const Node, a: Move, b: Move) bool {
                return estimateTrunc(node, &a) > estimateTrunc(node, &b);
            }
        }.lt);

        const accs = try gpa.alloc(Acc, ours.len);
        var made: usize = 0;
        defer {
            for (accs[0..made]) |a| gpa.free(a.rows);
            gpa.free(accs);
        }
        var min_losses: u64 = std.math.maxInt(u64);
        const saved = n.*;
        defer n.* = saved;
        var early_win = false;
        for (ours, 0..) |*m, mi| {
            const rows = try gpa.alloc(Row, sub.items.len);
            @memset(rows, .{});
            accs[mi] = .{ .rows = rows };
            made += 1;
            const a = &accs[mi];
            const sub_empties = m.kind == .play and m.tiles_played >= saved.bag.len;
            for (sub.items, 0..) |*sp, pi| {
                n.* = saved;
                n.pos.racks[1] = .{};
                var opp = key.unseen;
                for (sp.draw.slice()) |ml| opp[ml] -= 1;
                for (opp, 0..) |c, ml| {
                    for (0..c) |_| n.pos.racks[1].add(@intCast(ml));
                }
                n.bag = sp.draw;
                try self.recurse(t, a, level, m, pi, sp.count, sub_empties, false, depth, false);
                if (a.losses() > min_losses) break;
            }
            a.finalize();
            if (a.losses() < min_losses) {
                min_losses = a.losses();
                if (min_losses == 0) {
                    early_win = true;
                    break;
                }
            }
        }

        const vs = try gpa.alloc(Verdict, sub.items.len);
        errdefer gpa.free(vs);
        for (sub.items, vs, 0..) |*sp, *v, pi| {
            var worst: Outcome = .none;
            if (early_win) {
                worst = .win;
            } else for (accs[0..made]) |*a| {
                if (a.losses() > min_losses) continue;
                worst = @fromBackingInt(@intCast(@max(@backingInt(worst), @backingInt(a.rows[pi].outcome))));
            }
            v.* = .{ .draw = sp.draw, .outcome = worst };
        }
        var verdict: Outcome = .none;
        for (vs) |v| {
            if (v.draw.eql(&saved.bag)) verdict = v.outcome;
        }
        const best = for (accs[0..made], 0..) |*a, mi| {
            if (a.losses() <= min_losses) break ours[mi];
        } else unreachable;
        if (detail) |d| try describe(gpa, d, &key, best, sub.items, vs, &saved.bag);
        // Another thread may have stored the same verdicts meanwhile: the
        // first stored stays (a reader may hold it).
        if (self.io) |io| self.cache_mutex.lockUncancelable(io);
        defer if (self.io) |io| self.cache_mutex.unlock(io);
        const gop = self.nestedCache().map.getOrPut(gpa, key) catch |err| {
            if (detail) |d| gpa.free(d.subs);
            return err;
        };
        if (gop.found_existing) gpa.free(vs) else gop.value_ptr.* = .{ .verdicts = vs, .best = best };
        return verdict;
    }

    /// Fills `d` from a nested pre-endgame's result.
    fn describe(gpa: Allocator, d: *Detail, key: *const CacheKey, best: Move, sub: []const Perm, vs: []const Verdict, actual: *const Draw) Allocator.Error!void {
        d.unseen = key.unseen;
        d.best = best;
        d.subs = try gpa.alloc(SubVerdict, sub.len);
        for (sub, vs, d.subs) |sp, v, *out| out.* = .{
            .draw = sp.draw,
            .count = sp.count,
            .outcome = v.outcome,
            .actual = sp.draw.eql(actual),
        };
    }

    /// The result stored for `key`; it stays until the cache is cleared
    /// (NestedCache.ready).
    fn cacheGet(self: *Solver, key: CacheKey) ?CacheEntry {
        if (self.io) |io| self.cache_mutex.lockUncancelable(io);
        defer if (self.io) |io| self.cache_mutex.unlock(io);
        return self.nestedCache().map.get(key);
    }

    /// Explains the result of play `r` (from the result of a solve made
    /// with Options.eventuality, so that the endgames are its depth and its
    /// cache holds the nested pre-endgames it solved) for the eventuality's
    /// ordering: our play and draw; the opponent's reply that decides it
    /// (the first that beats us, or ties), as the solve found it; then at
    /// each of our turns with tiles in the bag, within the nested depth
    /// limit, the nested pre-endgame that chose our play, and the
    /// opponent's deciding reply to that play.
    pub fn explain(self: *Solver, r: *const PlayResult, stop: ?*const std.atomic.Value(bool)) Error!Explanation {
        if (self.opts.eventuality == null or r.outcomes.len != 1) return error.BadEventuality;
        // solve's stop is cleared when it returns: this search has its own.
        self.stop = stop;
        defer self.stop = null;
        const gpa = self.gpa;
        const t = self.threads[0];
        const perm = &self.perms.items[0];
        const m = &r.move;
        self.rootNode(perm, &t.nodes[0]);
        var e: Explanation = .{
            .play = m.*,
            .outcome = r.outcomes[0].outcome,
            .rack_before = t.nodes[0].pos.racks[0],
            .opp_rack = t.nodes[0].pos.racks[1],
            .bag_before = t.nodes[0].bag,
            .rack_after = undefined,
            .bag_after = undefined,
        };
        play(&t.nodes[0], &t.nodes[1], m);
        e.rack_after = t.nodes[1].pos.racks[1];
        e.bag_after = t.nodes[1].bag;
        if (self.opts.model == .practical) {
            e.chance = r.outcomes[0].chance;
            var turns: std.ArrayList(practical.Turn) = .empty;
            errdefer turns.deinit(gpa);
            var choices: std.ArrayList(practical.Choice) = .empty;
            errdefer choices.deinit(gpa);
            try practical.explain(self, t, &turns, &choices);
            e.turns = try turns.toOwnedSlice(gpa);
            errdefer gpa.free(e.turns);
            e.choices = try choices.toOwnedSlice(gpa);
            return e;
        }
        var levels: std.ArrayList(Level) = .empty;
        errdefer {
            for (levels.items) |l| gpa.free(l.subs);
            levels.deinit(gpa);
        }
        var level: usize = 1;
        var depth: u32 = 0;
        while (level + 2 < max_levels) {
            const n = &t.nodes[level];
            if (n.over or n.bag.len == 0) break;
            // The opponent to move: their deciding reply (after our play
            // of the root, the one the solve found).
            var decisive: ?Move = null;
            if (levels.items.len == 0) {
                decisive = r.decisive;
                e.replies = r.replies;
                e.decisive = decisive;
            } else {
                const replies = try gpa.dupe(Move, try t.genAll(n, level));
                defer gpa.free(replies);
                sortReplies(replies, t.nodes[level].scoreless > 0);
                var tie: ?Move = null;
                for (replies) |*reply| {
                    var rrow: [1]Row = .{.{}};
                    var racc: Acc = .{ .rows = &rrow };
                    try self.recurse(t, &racc, level, reply, 0, 1, false, false, depth, false);
                    if (rrow[0].outcome == .loss) {
                        decisive = reply.*;
                        break;
                    }
                    if (rrow[0].outcome == .draw and tie == null) tie = reply.*;
                }
                if (decisive == null) decisive = tie;
                levels.items[levels.items.len - 1].reply = decisive;
            }
            const reply = decisive orelse break;
            play(n, &t.nodes[level + 1], &reply);
            const ours = &t.nodes[level + 1];
            if (levels.items.len == 0) {
                e.opp_rack_after = ours.pos.racks[1];
                e.bag_after_reply = ours.bag;
            }
            if (ours.over or ours.bag.len == 0) break;
            const limit = self.opts.nested_depth_limit;
            if (limit >= 0 and depth + 1 > limit) break;
            var d: Detail = .{};
            const verdict = try self.nestedSolveDetail(t, level + 1, depth + 1, &d);
            errdefer gpa.free(d.subs);
            try levels.append(gpa, .{
                .depth = depth + 1,
                .our_rack = ours.pos.racks[0],
                .opp_rack = ours.pos.racks[1],
                .bag = ours.bag,
                .unseen = d.unseen,
                .best = d.best,
                .subs = d.subs,
                .verdict = verdict,
            });
            play(ours, &t.nodes[level + 2], &d.best);
            level += 2;
            depth += 1;
        }
        e.levels = try levels.toOwnedSlice(gpa);
        return e;
    }

    /// Breaks the tie among the plays level with the first on points that
    /// empty the bag by their spread (maybeTiebreak).
    fn tiebreak(self: *Solver, plays: []Play) Error!void {
        var i: usize = 0;
        while (i + 1 < plays.len and plays[i].points() == plays[i + 1].points()) i += 1;
        if (i == 0) return;
        const num_winners = i + 1;
        var top: std.ArrayList(usize) = .empty;
        defer top.deinit(self.gpa);
        for (0..num_winners) |k| {
            if (self.emptiesBag(&plays[k].move)) try top.append(self.gpa, k);
        }
        if (top.items.len == 1) {
            std.mem.swap(Play, &plays[top.items[0]], &plays[0]);
            return;
        }
        if (top.items.len == 0) return;
        // The best by score first.
        std.sort.pdq(usize, top.items, plays, struct {
            fn lt(ps: []Play, a: usize, b: usize) bool {
                return equity.tiebreaksBetter(&ps[a].move, &ps[b].move);
            }
        }.lt);
        top.shrinkRetainingCapacity(@min(top.items.len, tiebreak_plays));
        for (0..num_winners) |k| {
            if (self.isAlso(&plays[k].move) and self.emptiesBag(&plays[k].move) and
                std.mem.indexOfScalar(usize, top.items, k) == null) try top.append(self.gpa, k);
        }
        var jobs: Jobs = .{
            .plays = plays,
            .per_perm = true,
            .tiebreak = top.items,
            .total = top.items.len * self.perms.items.len,
        };
        try self.runJobs(&jobs);
        // By points, then those with a spread by spread (sortPlaysAfterTiebreak).
        std.sort.insertion(Play, plays, {}, struct {
            fn lt(_: void, a: Play, b: Play) bool {
                if (a.points() != b.points()) return a.points() > b.points();
                const sa = a.acc.spread_set.load(.monotonic);
                const sb = b.acc.spread_set.load(.monotonic);
                if (sa != sb) return sa;
                return sa and a.acc.spread.load(.monotonic) > b.acc.spread.load(.monotonic);
            }
        }.lt);
    }

    pub fn emptiesBag(self: *const Solver, m: *const Move) bool {
        return m.kind == .play and m.tiles_played >= self.num_in_bag;
    }
};

/// Sorts replies best score first; after a pass, a pass first
/// (Go's allocSortedReplies with its early-pass bonus).
fn sortReplies(replies: []Move, after_pass: bool) void {
    std.sort.pdq(Move, replies, after_pass, struct {
        fn key(m: *const Move, ap: bool) i32 {
            return if (ap and m.kind == .pass) std.math.maxInt(i32) else m.score;
        }
        fn lt(ap: bool, a: Move, b: Move) bool {
            return key(&a, ap) > key(&b, ap);
        }
    }.lt);
}

/// Score plus the value of the leave of the player on turn at `n`.
pub fn estimate(n: *const Node, m: *const Move) f64 {
    const leave = m.leave(&n.pos.racks[0], n.pos.dist);
    var buf: [rack_tile_limit]MachineLetter = undefined;
    const k = leave.tiles(&buf);
    const lv = if (n.pos.leaves) |klv| klv.leaveValue(buf[0..k]) else 0;
    return @as(f64, @floatFromInt(m.score)) + lv;
}

/// The estimate as Go orders nested plays by it (truncated to an integer).
fn estimateTrunc(n: *const Node, m: *const Move) i32 {
    return @intFromFloat(estimate(n, m));
}

/// The moves `texts` (SIU notation, through tiles marked or not) as the player on turn at `p` can make
/// them, with their scores (error.MoveNotFound for one they can't).
pub fn findMoves(gpa: Allocator, p: *const Position, texts: []const []const u8) (Allocator.Error || move_mod.ParseError || error{MoveNotFound})![]Move {
    var pos = p.*;
    var gen: movegen.Generator = .init(gpa, &pos.board, p.lexicon.kwg, p.dist);
    defer gen.deinit();
    gen.gen_pass = true;
    var rack = pos.racks[0];
    try gen.genAll(&rack, false);
    const out = try gpa.alloc(Move, texts.len);
    errdefer gpa.free(out);
    for (texts, out) |text, *m| {
        var parsed = try move_mod.parse(text, p.dist, p.board.dim);
        try parsed.resolveOn(&p.board);
        for (gen.plays.items) |*g| {
            if (sameMove(g, &parsed.move)) {
                m.* = g.*;
                break;
            }
        } else return error.MoveNotFound;
    }
    return out;
}

// Tests ----------------------------------------------------------------------

const testing = std.testing;

test "the orderings of two tiles from AAB" {
    var counts: [max_alpha]u8 = @splat(0);
    counts[1] = 2;
    counts[2] = 1;
    var out: std.ArrayList(Perm) = .empty;
    defer out.deinit(testing.allocator);
    try permutations(testing.allocator, &counts, 2, &out);
    // AA (2x1), AB (2x1), BA (1x2).
    try testing.expectEqual(3, out.items.len);
    try testing.expectEqualSlices(MachineLetter, &.{ 1, 1 }, out.items[0].draw.slice());
    try testing.expectEqual(2, out.items[0].count);
    try testing.expectEqualSlices(MachineLetter, &.{ 1, 2 }, out.items[1].draw.slice());
    try testing.expectEqual(2, out.items[1].count);
    try testing.expectEqualSlices(MachineLetter, &.{ 2, 1 }, out.items[2].draw.slice());
    try testing.expectEqual(2, out.items[2].count);
}

const GoldenPlay = struct {
    move: Move,
    cut: bool = false,
    points2: u64 = 0,
    spread: ?i64 = null,
    outcomes: std.ArrayList(PlayOutcome) = .empty,
};

/// Solves a golden file's pre-endgame (see testdata/README.md) and checks
/// each play's results against the file's. With `sample` (and without
/// `-Dpeg-full`), only every sample-th of the file's plays is solved: a
/// play's points and outcomes don't depend on the others solved, but which
/// plays the tiebreak takes does, so spreads and the best play are then
/// left out. With `-Dpeg-write` (and `-Dpeg-full`), rewrites the file from
/// the engine's results instead, on one thread.
fn checkGolden(comptime file_name: []const u8, sample_in: ?usize) !void {
    return checkGoldenOn(file_name, sample_in, 1);
}

/// checkGolden on `threads` threads.
fn checkGoldenOn(comptime file_name: []const u8, sample_in: ?usize, threads: usize) !void {
    const text = @embedFile("testdata/" ++ file_name);
    const build_options = @import("build_options");
    if (build_options.peg_write and (!build_options.peg_full or threads != 1)) return error.SkipZigTest;
    const sample = if (build_options.peg_full) null else sample_in;
    const gpa = testing.allocator;
    const testdata = @import("../testing/testdata.zig");
    var store = testdata.store();
    defer store.deinit();

    var lines = std.mem.splitScalar(u8, text, '\n');
    var p: Position = undefined;
    var opts: Options = .{};
    var only_texts: std.ArrayList([]const u8) = .empty;
    defer only_texts.deinit(gpa);
    var known: [rack_tile_limit]MachineLetter = undefined;
    var golden: std.ArrayList(GoldenPlay) = .empty;
    defer {
        for (golden.items) |*g| g.outcomes.deinit(gpa);
        golden.deinit(gpa);
    }
    var best_text: []const u8 = "";
    while (lines.next()) |line| {
        if (line.len == 0 or line[0] == '#') continue;
        var f = std.mem.tokenizeScalar(u8, line, ' ');
        const kw = f.next().?;
        if (std.mem.eql(u8, kw, "cgp")) {
            p = try testdata.position(&store, line[4..]);
        } else if (std.mem.eql(u8, kw, "options")) {
            while (f.next()) |k| {
                const v = try std.fmt.parseInt(i32, f.next().?, 10);
                if (std.mem.eql(u8, k, "plies")) opts.plies = @intCast(v) else if (std.mem.eql(u8, k, "id")) opts.iterative_deepening = v == 1 else if (std.mem.eql(u8, k, "maxtilesleft")) opts.max_tiles_left = v else if (std.mem.eql(u8, k, "nested")) opts.nested_depth_limit = v else if (std.mem.eql(u8, k, "tiebreak")) opts.tiebreak = v == 1 else if (std.mem.eql(u8, k, "cutoff")) opts.early_cutoff = v == 1 else return error.BadGolden;
            }
        } else if (std.mem.eql(u8, kw, "only")) {
            while (f.next()) |m| try only_texts.append(gpa, m);
        } else if (std.mem.eql(u8, kw, "opprack")) {
            const n = try p.dist.toMachineLetters(f.next().?, &known);
            opts.known_opp = known[0..n];
        } else if (std.mem.eql(u8, kw, "eventuality")) {
            var ev: Draw = .{};
            ev.len = @intCast(try p.dist.toMachineLetters(f.next().?, &ev.tiles));
            opts.eventuality = ev;
        } else if (std.mem.eql(u8, kw, "play")) {
            const parsed = try move_mod.parse(f.next().?, p.dist, p.board.dim);
            var g: GoldenPlay = .{ .move = parsed.move };
            while (f.next()) |k| {
                if (std.mem.eql(u8, k, "cut")) {
                    g.cut = true;
                } else if (std.mem.eql(u8, k, "points")) {
                    const pts = try std.fmt.parseFloat(f64, f.next().?);
                    g.points2 = @intFromFloat(pts * 2);
                } else if (std.mem.eql(u8, k, "spread")) {
                    g.spread = try std.fmt.parseInt(i64, f.next().?, 10);
                } else return error.BadGolden;
            }
            try golden.append(gpa, g);
        } else if (std.mem.eql(u8, kw, "outcome")) {
            var d: Draw = .{};
            d.len = @intCast(try p.dist.toMachineLetters(f.next().?, &d.tiles));
            const o_text = f.next().?;
            const o: Outcome = if (std.mem.eql(u8, o_text, "win")) .win else if (std.mem.eql(u8, o_text, "draw")) .draw else if (std.mem.eql(u8, o_text, "loss")) .loss else return error.BadGolden;
            const ct = try std.fmt.parseInt(u32, f.next().?, 10);
            try golden.items[golden.items.len - 1].outcomes.append(gpa, .{ .draw = d, .outcome = o, .count = ct, .chance = .ofOutcome(o) });
        } else if (std.mem.eql(u8, kw, "best")) {
            best_text = f.next().?;
        } else return error.BadGolden;
    }
    if (sample) |k| {
        std.debug.assert(only_texts.items.len == 0);
        var i: usize = 0;
        while (i < golden.items.len) : (i += k) {
            var w: std.Io.Writer = .fixed(try gpa.alloc(u8, 64));
            try golden.items[i].move.formatOn(&p.board, p.dist, &w);
            try only_texts.append(gpa, w.buffered());
        }
    }
    defer if (sample != null) for (only_texts.items) |t| gpa.free(t.ptr[0..64]);
    const only = try findMoves(gpa, &p, only_texts.items);
    defer gpa.free(only);
    opts.only = only;
    opts.threads = threads;

    var z = try zobrist_mod.Zobrist.init(gpa, p.board.dim, @splat(1));
    defer z.deinit(gpa);
    var tt: ttable.Table = .{};
    defer tt.deinit(gpa);
    try tt.reset(gpa, 0);
    var s = try Solver.init(gpa, &p, &z, &tt, opts);
    defer s.deinit();
    var res = try s.solve(testing.io, null);
    defer res.deinit(gpa);
    if (build_options.peg_write) return writeGolden(file_name, text, &p, &res);

    try testing.expectEqual(if (sample != null) only.len else golden.items.len, res.plays.len);
    var buf: [64]u8 = undefined;
    for (res.plays) |*r| {
        const g = for (golden.items) |*g| {
            if (sameMove(&g.move, &r.move)) break g;
        } else {
            std.debug.print("solved a play the file lacks: {any}\n", .{r.move});
            return error.TestUnexpectedResult;
        };
        if (g.cut or r.cut) continue;
        var w: std.Io.Writer = .fixed(&buf);
        try r.move.formatOn(&p.board, p.dist, &w);
        const name = w.buffered();
        if (g.points2 != r.points2) {
            std.debug.print("{s}: points {d} in the file, {d} now\n", .{ name, @as(f64, @floatFromInt(g.points2)) / 2, @as(f64, @floatFromInt(r.points2)) / 2 });
            return error.TestUnexpectedResult;
        }
        if (g.outcomes.items.len != r.outcomes.len) {
            std.debug.print("{s}: {d} outcomes in the file, {d} now\n", .{ name, g.outcomes.items.len, r.outcomes.len });
            return error.TestUnexpectedResult;
        }
        for (g.outcomes.items) |go| {
            for (r.outcomes) |zo| {
                if (!zo.draw.eql(&go.draw)) continue;
                if (zo.outcome != go.outcome or zo.count != go.count) {
                    std.debug.print("{s}, bag {any}: {s} x{d} in the file, {s} x{d} now\n", .{ name, go.draw.slice(), go.outcome.name(), go.count, zo.outcome.name(), zo.count });
                    return error.TestUnexpectedResult;
                }
                break;
            } else {
                std.debug.print("{s}: no outcome now for bag {any}\n", .{ name, go.draw.slice() });
                return error.TestUnexpectedResult;
            }
        }
        if (sample == null and g.spread != r.spread) {
            std.debug.print("{s}: spread {?d} in the file, {?d} now\n", .{ name, g.spread, r.spread });
            return error.TestUnexpectedResult;
        }
    }
    // The best play, unless Go's first two are level.
    const g0 = &golden.items[0];
    const level = golden.items.len > 1 and golden.items[1].points2 == g0.points2 and
        (golden.items[1].spread orelse std.math.minInt(i64)) == (g0.spread orelse std.math.minInt(i64));
    if (sample == null and !level and !g0.cut and !res.plays[0].cut) {
        const want = try move_mod.parse(best_text, p.dist, p.board.dim);
        try testing.expect(sameMove(&want.move, &res.plays[0].move));
    }
}

/// Rewrites testdata/<name> (-Dpeg-write): its comment, the case's lines
/// (the position, options and any plays, rack or ordering given) as they
/// are, then each play's results and the best play.
fn writeGolden(comptime name: []const u8, text: []const u8, p: *const Position, res: *const Result) !void {
    const io = testing.io;
    const file = try std.Io.Dir.cwd().createFile(io, "src/preendgame/testdata/" ++ name, .{});
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var fw = file.writer(io, &buf);
    const w = &fw.interface;
    const case = name[0 .. name.len - ".txt".len];
    try w.print("# {s}: the engine's result, written by `zig build test -Dpeg-full=true -Dpeg-write=true`.\n", .{case});
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (line.len == 0 or line[0] == '#') continue;
        const kw = line[0 .. std.mem.indexOfScalar(u8, line, ' ') orelse line.len];
        for ([_][]const u8{ "cgp", "options", "only", "opprack", "eventuality" }) |k| {
            if (std.mem.eql(u8, kw, k)) try w.print("{s}\n", .{line});
        }
    }
    for (res.plays) |*r| {
        try w.writeAll("play ");
        try r.move.formatOn(&p.board, p.dist, w);
        if (r.cut) {
            try w.writeAll(" cut\n");
        } else {
            try w.print(" points {d}{s}", .{ r.points2 / 2, if (r.points2 % 2 == 1) ".5" else "" });
            if (r.spread) |sp| try w.print(" spread {d}", .{sp});
            try w.writeAll("\n");
        }
        for (r.outcomes) |o| {
            try w.writeAll("outcome ");
            for (o.draw.slice()) |ml| try w.writeAll(p.dist.letter(ml, false));
            try w.print(" {s} {d}\n", .{ o.outcome.name(), o.count });
        }
    }
    if (res.plays.len > 0) {
        try w.writeAll("best ");
        try res.plays[0].move.formatOn(&p.board, p.dist, w);
        try w.writeAll("\n");
    }
    try w.flush();
}

test "golden: two in the bag, one play" {
    try checkGolden("two-in-bag-x.txt", null);
}

test "golden: two in the bag, past the nested limit" {
    try checkGolden("two-in-bag-capped.txt", null);
}

test "golden: a known opponent rack" {
    try checkGolden("known-opp-rack.txt", null);
}

test "golden: the early cutoff" {
    try checkGolden("polish-cutoff.txt", null);
}

test "golden: a pass wins" {
    try checkGolden("pass-fra20.txt", 4);
}

test "golden: one in the bag" {
    try checkGolden("straightforward.txt", 20);
}

test "golden: one in the bag, iterative deepening to 3 plies" {
    try checkGolden("straightforward-id3.txt", 20);
}

test "golden: on four threads, the plays shared out" {
    try checkGoldenOn("known-opp-rack.txt", null, 4);
}

test "golden: on four threads, one play's orderings shared out" {
    try checkGoldenOn("two-in-bag-x.txt", null, 4);
}

test "golden: on four threads, the early cutoff" {
    try checkGoldenOn("polish-cutoff.txt", null, 4);
}

test "the early cutoff stops plays that can't be best, whatever they leave in the bag" {
    // FA(I)X empties the bag and wins 68 of 72 orderings; every other play
    // here has more than 4 losses. Solved hardest ordering first, each
    // counting as soon as it is solved (as Go did), they are stopped after
    // a few orderings, the one-tile plays (which leave a tile in the bag)
    // too. Without that, the one-tile plays were solved whole: 42,503
    // endgames, as many as with no cutoff.
    const gpa = testing.allocator;
    const testdata = @import("../testing/testdata.zig");
    var store = testdata.store();
    defer store.deinit();
    const p = try testdata.position(&store, "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/ 370/341 0 lex CSW19;");
    const only = try findMoves(gpa, &p, &.{ "14B.FA(I)X", "13D.(R)E", "5N.(O)E", "14C.S(I)", "6A.F(Y)", "14C.X(I)", "A7.E(N)S", "7L.S(NO)T", "12B.GA(G)", "9A.EF" });
    defer gpa.free(only);
    var z = try zobrist_mod.Zobrist.init(gpa, p.board.dim, @splat(1));
    defer z.deinit(gpa);
    var tt: ttable.Table = .{};
    defer tt.deinit(gpa);
    try tt.reset(gpa, 0);
    var s = try Solver.init(gpa, &p, &z, &tt, .{ .plies = 1, .iterative_deepening = false, .tiebreak = false, .early_cutoff = true, .only = only });
    defer s.deinit();
    var res = try s.solve(null, null);
    defer res.deinit(gpa);
    try expectMove(p.dist, &p.board, "14B.FA(I)X", res.plays[0].move);
    try testing.expect(!res.plays[0].cut);
    try testing.expectEqual(136, res.plays[0].points2);
    for (res.plays[1..]) |r| try testing.expect(r.cut);
    try testing.expectEqual(1395, res.endgames);
}

test "the early cutoff's bound comes from plays that leave a tile in the bag too" {
    // X(I) draws one of the two tiles and wins 70 of 72 orderings; FA,
    // (O)AF and TA(G) empty the bag and win 68, and score less, so they are
    // solved after X(I) and stopped once it is settled. With the bound from
    // plays emptying the bag only, none of them could stop another (4
    // losses each).
    const gpa = testing.allocator;
    const testdata = @import("../testing/testdata.zig");
    var store = testdata.store();
    defer store.deinit();
    const p = try testdata.position(&store, "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/ 370/341 0 lex CSW19;");
    const only = try findMoves(gpa, &p, &.{ "10I.X(I)", "9B.FA", "B8.(O)AF", "12B.TA(G)" });
    defer gpa.free(only);
    var z = try zobrist_mod.Zobrist.init(gpa, p.board.dim, @splat(1));
    defer z.deinit(gpa);
    var tt: ttable.Table = .{};
    defer tt.deinit(gpa);
    try tt.reset(gpa, 0);
    var s = try Solver.init(gpa, &p, &z, &tt, .{ .plies = 1, .iterative_deepening = false, .tiebreak = false, .early_cutoff = true, .only = only });
    defer s.deinit();
    var res = try s.solve(null, null);
    defer res.deinit(gpa);
    try expectMove(p.dist, &p.board, "10I.X(I)", res.plays[0].move);
    try testing.expect(!res.plays[0].cut);
    try testing.expectEqual(140, res.plays[0].points2);
    for (res.plays[1..]) |r| try testing.expect(r.cut);
}

test "an eventuality explained: two in the bag" {
    const gpa = testing.allocator;
    const testdata = @import("../testing/testdata.zig");
    var store = testdata.store();
    defer store.deinit();
    const p = try testdata.position(&store, "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/EEIOOST 370/341 0 lex CSW19;");
    const only = try findMoves(gpa, &p, &.{"6F.(A)X(E)"});
    defer gpa.free(only);
    var z = try zobrist_mod.Zobrist.init(gpa, p.board.dim, @splat(1));
    defer z.deinit(gpa);
    var tt: ttable.Table = .{};
    defer tt.deinit(gpa);
    try tt.reset(gpa, 0);
    // 6F ..X. loses when we draw the I and the opponent the E (Macondo's
    // TestTwoInBagSingleMove), and wins when the E comes first.
    for ([_][]const u8{ "IE", "EI" }) |order| {
        var ev: Draw = .{};
        ev.len = @intCast(try p.dist.toMachineLetters(order, &ev.tiles));
        var s = try Solver.init(gpa, &p, &z, &tt, .{ .plies = 1, .iterative_deepening = false, .tiebreak = false, .only = only, .eventuality = ev });
        defer s.deinit();
        var res = try s.solve(null, null);
        defer res.deinit(gpa);
        try testing.expectEqual(1, res.plays[0].outcomes.len);
        var e = try s.explain(&res.plays[0], null);
        defer e.deinit(gpa);
        try testing.expectEqual(res.plays[0].outcomes[0].outcome, e.outcome);
        // We drew the first tile; the opponent's rack is the rest.
        try testing.expectEqual(1, e.bag_after.len);
        try testing.expect(e.rack_after.has(ev.tiles[0]));
        if (order[0] == 'I') {
            try testing.expectEqual(.loss, e.outcome);
            try testing.expect(e.decisive != null);
        } else {
            try testing.expectEqual(.win, e.outcome);
            try testing.expect(e.decisive == null);
        }
        try testing.expect(e.replies > 0);
    }
}

test "deepening is the caller's: an eventuality deepens when asked, and the endgames when asked, with the same results" {
    const gpa = testing.allocator;
    const testdata = @import("../testing/testdata.zig");
    var store = testdata.store();
    defer store.deinit();
    const p = try testdata.position(&store, "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/EEIOOST 370/341 0 lex CSW19;");
    const only = try findMoves(gpa, &p, &.{"6F.(A)X(E)"});
    defer gpa.free(only);
    var z = try zobrist_mod.Zobrist.init(gpa, p.board.dim, @splat(1));
    defer z.deinit(gpa);
    var tt: ttable.Table = .{};
    defer tt.deinit(gpa);
    var ev: Draw = .{};
    ev.len = @intCast(try p.dist.toMachineLetters("IE", &ev.tiles));
    const Count = struct {
        n: usize = 0,
        fn report(ctx: ?*anyopaque, _: *const Result) void {
            const c: *@This() = @ptrCast(@alignCast(ctx.?));
            c.n += 1;
        }
    };
    // Off unless asked for.
    {
        const o: Options = .{};
        try testing.expect(!o.iterative_deepening);
        try testing.expect(!o.endgame_deepening);
    }
    // The eventuality: one depth reported without deepening, one a depth
    // with it; the endgames inside deepening or not. Its outcome is the
    // same every way.
    for ([_]bool{ false, true }) |id| for ([_]bool{ false, true }) |eg_id| {
        try tt.reset(gpa, 0);
        var count: Count = .{};
        var s = try Solver.init(gpa, &p, &z, &tt, .{ .plies = 2, .iterative_deepening = id, .endgame_deepening = eg_id, .tiebreak = false, .only = only, .eventuality = ev, .progress = .{ .ctx = &count, .report = Count.report } });
        defer s.deinit();
        var res = try s.solve(null, null);
        defer res.deinit(gpa);
        try testing.expectEqual(2, res.plies);
        try testing.expectEqual(@as(usize, if (id) 2 else 1), count.n);
        try testing.expectEqual(.loss, res.plays[0].outcomes[0].outcome);
    };
    // Every ordering of the play, the endgames deepening or not.
    var outcomes: [2][]Outcome = undefined;
    var n: usize = 0;
    defer for (outcomes[0..n]) |o| gpa.free(o);
    for ([_]bool{ false, true }, &outcomes) |eg_id, *out| {
        try tt.reset(gpa, 0);
        var s = try Solver.init(gpa, &p, &z, &tt, .{ .plies = 2, .tiebreak = false, .only = only, .endgame_deepening = eg_id });
        defer s.deinit();
        var res = try s.solve(null, null);
        defer res.deinit(gpa);
        var all: std.ArrayList(Outcome) = .empty;
        defer all.deinit(gpa);
        for (res.plays) |pl| {
            for (pl.outcomes) |o| try all.append(gpa, o.outcome);
        }
        out.* = try all.toOwnedSlice(gpa);
        n += 1;
    }
    try testing.expect(outcomes[0].len > 1);
    try testing.expectEqualSlices(Outcome, outcomes[0], outcomes[1]);
}

test "progress: the depth being solved, and its jobs done and in all" {
    // Once a depth is solved, every job that solves something is done: the
    // plays, one play's orderings, its replies, or the tiebreak's orderings.
    const gpa = testing.allocator;
    const testdata = @import("../testing/testdata.zig");
    var store = testdata.store();
    defer store.deinit();
    // One in the bag: every play is solved in a second.
    const one = "15/3Q7U3/3U2TAURINE2/1CHANSONS2W3/2AI6JO3/DIRL1PO3IN3/E1D2EF3V4/F1I2p1TRAIK3/O1L2T4E4/ABy1PIT2BRIG2/ME1MOZELLE5/1GRADE1O1NOH3/WE3R1V7/AT5E7/G6D7 ENOSTXY/ACEISUY 356/378 0 lex NWL20;";
    const two = "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/EEIOOST 370/341 0 lex CSW19;";
    const Case = struct {
        cgp: []const u8,
        threads: usize,
        only: []const []const u8 = &.{},
        eventuality: []const u8 = "",
        tiebreak: bool = false,
        unit: JobUnit,
    };
    for ([_]Case{
        .{ .cgp = one, .threads = 1, .unit = .plays },
        .{ .cgp = one, .threads = 4, .unit = .plays },
        .{ .cgp = two, .threads = 4, .only = &.{"6F.(A)X(E)"}, .unit = .orderings },
        .{ .cgp = two, .threads = 4, .only = &.{"14C.S(I)"}, .eventuality = "IO", .unit = .replies },
        // Plays that empty the bag and tie on points: the tiebreak after
        // their solve has jobs of its own.
        .{ .cgp = one, .threads = 4, .only = &.{ "N3.SEXY", "13J.EX", "13J.SNOT", "M5.EN" }, .tiebreak = true, .unit = .orderings },
    }) |c| {
        const p = try testdata.position(&store, c.cgp);
        const only: []const Move = if (c.only.len > 0) try findMoves(gpa, &p, c.only) else &.{};
        defer gpa.free(only);
        var ev: ?Draw = null;
        if (c.eventuality.len > 0) {
            ev = .{};
            ev.?.len = @intCast(try p.dist.toMachineLetters(c.eventuality, &ev.?.tiles));
        }
        var z = try zobrist_mod.Zobrist.init(gpa, p.board.dim, @splat(1));
        defer z.deinit(gpa);
        var tt: ttable.Table = .{};
        defer tt.deinit(gpa);
        try tt.reset(gpa, 0);
        var s = try Solver.init(gpa, &p, &z, &tt, .{ .plies = 1, .tiebreak = c.tiebreak, .only = only, .threads = c.threads, .eventuality = ev });
        defer s.deinit();
        const before = s.progressSoFar();
        try testing.expectEqual(0, before.searching);
        try testing.expectEqual(0, before.total);
        var res = try s.solve(testing.io, null);
        defer res.deinit(gpa);
        const after = s.progressSoFar();
        try testing.expectEqual(1, after.searching);
        try testing.expect(after.total > 0);
        try testing.expectEqual(after.total, after.done);
        try testing.expectEqual(c.unit, after.unit);
        try testing.expectEqual(c.tiebreak, after.tiebreak);
        if (c.only.len == 0) try testing.expectEqual(res.plays.len, after.total);
    }
}

test "the last play's replies are shared out among the threads without a job" {
    // Each play is one job. X(I) leaves a tile in the bag, with every reply
    // to try for each ordering, and goes on long after the other three,
    // which empty it: the threads that solved those help. The results are
    // one thread's.
    const gpa = testing.allocator;
    const testdata = @import("../testing/testdata.zig");
    var store = testdata.store();
    defer store.deinit();
    const p = try testdata.position(&store, "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/ 370/341 0 lex CSW19;");
    const only = try findMoves(gpa, &p, &.{ "14B.FA(I)X", "9B.FA", "12B.GA(G)", "10I.X(I)" });
    defer gpa.free(only);
    var z = try zobrist_mod.Zobrist.init(gpa, p.board.dim, @splat(1));
    defer z.deinit(gpa);
    const Got = struct {
        res: Result,
        helped: u64,
        fn of(pos: *const Position, zz: *const zobrist_mod.Zobrist, o: Options) !@This() {
            var tt: ttable.Table = .{};
            defer tt.deinit(testing.allocator);
            try tt.reset(testing.allocator, 0);
            var s = try Solver.init(testing.allocator, pos, zz, &tt, o);
            defer s.deinit();
            const r = try s.solve(testing.io, null);
            return .{ .res = r, .helped = s.helped };
        }
    };
    var one = try Got.of(&p, &z, .{ .plies = 1, .tiebreak = false, .only = only });
    defer one.res.deinit(gpa);
    try testing.expectEqual(0, one.helped);
    for (0..@import("build_options").test_repeats) |_| {
        for ([_]bool{ false, true }) |cutoff| {
            var got = try Got.of(&p, &z, .{ .plies = 1, .tiebreak = false, .only = only, .threads = 4, .early_cutoff = cutoff });
            defer got.res.deinit(gpa);
            try testing.expect(got.helped > 0);
            try testing.expectEqual(one.res.plays[0].points2, got.res.plays[0].points2);
            for (got.res.plays) |g| {
                if (g.cut) continue;
                const w = for (one.res.plays) |w| {
                    if (sameMove(&w.move, &g.move)) break w;
                } else unreachable;
                try testing.expectEqual(w.points2, g.points2);
                for (w.outcomes, g.outcomes) |x, y| try testing.expectEqual(x.outcome, y.outcome);
            }
        }
    }
}

test "an eventuality on four threads: the replies shared out" {
    // One play and one ordering: the threads take the opponent's replies.
    // The results and the deciding reply are the one thread's; with the I
    // drawn the first reply beats us, and the threads on the replies after
    // it are cancelled.
    const gpa = testing.allocator;
    const testdata = @import("../testing/testdata.zig");
    var store = testdata.store();
    defer store.deinit();
    const p = try testdata.position(&store, "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/EEIOOST 370/341 0 lex CSW19;");
    const only = try findMoves(gpa, &p, &.{"6F.(A)X(E)"});
    defer gpa.free(only);
    var z = try zobrist_mod.Zobrist.init(gpa, p.board.dim, @splat(1));
    defer z.deinit(gpa);
    var tt: ttable.Table = .{};
    defer tt.deinit(gpa);
    for ([_][]const u8{ "IE", "EI" }) |order| {
        var ev: Draw = .{};
        ev.len = @intCast(try p.dist.toMachineLetters(order, &ev.tiles));
        var got: [2]struct { outcome: Outcome, replies: u32, decisive: ?Move } = undefined;
        for ([_]usize{ 1, 4 }, &got) |threads, *g| {
            try tt.reset(gpa, 0);
            var s = try Solver.init(gpa, &p, &z, &tt, .{ .plies = 2, .iterative_deepening = false, .tiebreak = false, .only = only, .eventuality = ev, .threads = threads });
            defer s.deinit();
            var res = try s.solve(testing.io, null);
            defer res.deinit(gpa);
            var e = try s.explain(&res.plays[0], null);
            defer e.deinit(gpa);
            try testing.expectEqual(res.plays[0].outcomes[0].outcome, e.outcome);
            g.* = .{ .outcome = e.outcome, .replies = e.replies, .decisive = e.decisive };
        }
        try testing.expectEqual(got[0].outcome, got[1].outcome);
        try testing.expectEqual(got[0].replies, got[1].replies);
        try testing.expectEqual(got[0].decisive == null, got[1].decisive == null);
        if (got[0].decisive) |d| try testing.expect(sameMove(&d, &got[1].decisive.?));
        if (order[0] == 'I') {
            try testing.expectEqual(.loss, got[0].outcome);
            try testing.expectEqual(1, got[0].replies);
        } else {
            try testing.expectEqual(.win, got[0].outcome);
            try testing.expect(got[0].replies > 1);
        }
    }
}

test "a kept nested cache: an eventuality after its play's solve" {
    // The play's solve leaves its nested pre-endgames in the cache; the
    // eventuality then finds them, with the result it gets on its own.
    const gpa = testing.allocator;
    const testdata = @import("../testing/testdata.zig");
    var store = testdata.store();
    defer store.deinit();
    const p = try testdata.position(&store, "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/EEIOOST 370/341 0 lex CSW19;");
    const only = try findMoves(gpa, &p, &.{"6F.(A)X(E)"});
    defer gpa.free(only);
    var z = try zobrist_mod.Zobrist.init(gpa, p.board.dim, @splat(1));
    defer z.deinit(gpa);
    var tt: ttable.Table = .{};
    defer tt.deinit(gpa);
    var ev: Draw = .{};
    ev.len = @intCast(try p.dist.toMachineLetters("EI", &ev.tiles));

    const Got = struct { outcome: Outcome, endgames: u64 };
    const solveEv = struct {
        fn f(pos: *const Position, zz: *const zobrist_mod.Zobrist, table: *ttable.Table, o: []const Move, e: Draw, plies: u32, cache: ?*NestedCache) !Got {
            try table.reset(testing.allocator, 0);
            var s = try Solver.init(testing.allocator, pos, zz, table, .{ .plies = plies, .iterative_deepening = false, .tiebreak = false, .only = o, .eventuality = e, .cache = cache });
            defer s.deinit();
            var res = try s.solve(null, null);
            defer res.deinit(testing.allocator);
            return .{ .outcome = res.plays[0].outcomes[0].outcome, .endgames = res.endgames };
        }
    }.f;

    const cold = try solveEv(&p, &z, &tt, only, ev, 2, null);

    var cache: NestedCache = .{};
    defer cache.deinit(gpa);
    {
        try tt.reset(gpa, 0);
        var s = try Solver.init(gpa, &p, &z, &tt, .{ .plies = 2, .iterative_deepening = false, .tiebreak = false, .only = only, .cache = &cache });
        defer s.deinit();
        var res = try s.solve(null, null);
        defer res.deinit(gpa);
    }
    const held = cache.count();
    try testing.expect(held > 0);
    // The table is cleared: the endgames saved are the nested cache's.
    const warm = try solveEv(&p, &z, &tt, only, ev, 2, &cache);
    try testing.expectEqual(cold.outcome, warm.outcome);
    try testing.expect(warm.endgames < cold.endgames);
    try testing.expect(cache.count() >= held);

    // Another depth's results aren't kept.
    _ = try solveEv(&p, &z, &tt, only, ev, 1, &cache);
    try testing.expectEqual(1, cache.plies);
    try testing.expect(cache.count() < held);
}

test "skip_deep_pass: our later turn passes only after the opponent's" {
    const gpa = testing.allocator;
    const testdata = @import("../testing/testdata.zig");
    var store = testdata.store();
    defer store.deinit();
    const p = try testdata.position(&store, "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/EEIOOST 370/341 0 lex CSW19;");
    var z = try zobrist_mod.Zobrist.init(gpa, p.board.dim, @splat(1));
    defer z.deinit(gpa);
    var tt: ttable.Table = .{};
    defer tt.deinit(gpa);
    try tt.reset(gpa, 0);
    var s = try Solver.init(gpa, &p, &z, &tt, .{ .plies = 1 });
    defer s.deinit();
    const t = s.threads[0];
    const n = &t.nodes[0];
    s.rootNode(&s.perms.items[0], n);
    const hasPass = struct {
        fn f(plays: []const Move) bool {
            for (plays) |m| if (m.kind == .pass) return true;
            return false;
        }
    }.f;
    n.scoreless = 0;
    const all = (try t.ourLaterPlays(n, 0, false)).len;
    try testing.expect(hasPass(try t.ourLaterPlays(n, 0, false)));
    const skipped = try t.ourLaterPlays(n, 0, true);
    try testing.expect(!hasPass(skipped));
    try testing.expectEqual(all - 1, skipped.len);
    // Right after the opponent passed, ours ends the game: it stays.
    n.scoreless = 1;
    try testing.expect(hasPass(try t.ourLaterPlays(n, 0, true)));

    // The kept nested results are another option's: cleared.
    var cache: NestedCache = .{};
    defer cache.deinit(gpa);
    cache.ready(gpa, 1, 1, false, 7);
    try cache.map.put(gpa, std.mem.zeroes(CacheKey), .{ .verdicts = try gpa.alloc(Verdict, 1), .best = std.mem.zeroes(Move) });
    cache.ready(gpa, 1, 1, false, 7);
    try testing.expectEqual(1, cache.count());
    cache.ready(gpa, 1, 1, true, 7);
    try testing.expectEqual(0, cache.count());
}

/// The larger golden files: only with -Dpeg-full.
fn needFull() !void {
    if (!@import("build_options").peg_full) return error.SkipZigTest;
}

test "golden: the manual, Noah's one in the bag after P(O)ND" {
    // A(U)GUSTER wins two orderings, and (TEMP)URA is the only play to win
    // with the A in the bag.
    try checkGolden("manual-noah.txt", null);
}

test "golden: the manual, P(O)ND drawing III" {
    try needFull();
    try checkGolden("manual-pond-iiia.txt", null);
}

test "golden: the manual, FET drawing III" {
    try needFull();
    try checkGolden("manual-fet-iiia.txt", null);
}

test "golden: the manual, P(A)NT drawing AII" {
    try needFull();
    try checkGolden("manual-pant-aiii.txt", null);
}

test "golden: the manual, P(AH) with GRL in the bag" {
    try needFull();
    try checkGolden("manual-pah-grl.txt", null);
}

/// Solves `play` of `cgp` for the eventuality `order` at `plies` and
/// explains it.
fn manualExplain(store: *@import("../data/data.zig").Store, cgp: []const u8, play_text: []const u8, order: []const u8, plies: u32) !struct { e: Explanation, ld: *const tiles.LetterDistribution, board: board_mod.Board } {
    const gpa = testing.allocator;
    const testdata = @import("../testing/testdata.zig");
    const p = try testdata.position(store, cgp);
    const only = try findMoves(gpa, &p, &.{play_text});
    defer gpa.free(only);
    var z = try zobrist_mod.Zobrist.init(gpa, p.board.dim, @splat(1));
    defer z.deinit(gpa);
    var tt: ttable.Table = .{};
    defer tt.deinit(gpa);
    try tt.reset(gpa, 0);
    var ev: Draw = .{};
    ev.len = @intCast(try p.dist.toMachineLetters(order, &ev.tiles));
    var s = try Solver.init(gpa, &p, &z, &tt, .{ .plies = plies, .iterative_deepening = false, .tiebreak = false, .only = only, .eventuality = ev });
    defer s.deinit();
    var res = try s.solve(null, null);
    defer res.deinit(gpa);
    return .{ .e = try s.explain(&res.plays[0], null), .ld = p.dist, .board = p.board };
}

/// Expects the move `got`, written on board `b` (the position's: its
/// moves play through no tile an earlier move of the line placed).
fn expectMove(ld: *const tiles.LetterDistribution, b: *const board_mod.Board, want: []const u8, got: ?Move) !void {
    var buf: [64]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    if (got) |m| try m.formatOn(b, ld, &w) else try w.writeAll("none");
    try testing.expectEqualStrings(want, w.buffered());
}

test "the manual's eventualities explained" {
    try needFull();
    const testdata = @import("../testing/testdata.zig");
    var store = testdata.store();
    defer store.deinit();
    const pond = "12D2/1U10O2/1p10L2/1R1C3KANJIS2/1I1O3A2U4/1G1T3I2I4/1H1E3Z2C1LOO/1TED3E1BYWORD/2Q4N3AXE1/1RuBIGOS3I3/F1A5WEAVE2/O1T8E3/V1E5LOURY2/ENSNARL2HM4/A6TEMP4 DEFNNPT/ 394/365 0 lex NWL20;";
    {
        // 2L P(O)ND, Josh drawing III: Noah's (TEMP)URA beats him.
        var r = try manualExplain(&store, pond, "2L.P(O)ND", "IIIA", 4);
        defer r.e.deinit(testing.allocator);
        try testing.expectEqual(.loss, r.e.outcome);
        try expectMove(r.ld, &r.board, "15H.....URA", r.e.decisive);
        try testing.expectEqual(0, r.e.levels.len);
    }
    {
        // 13M P(AH) with G, R, L in the bag: Jim's (Z)A(s) leaves Matthew a
        // one in the bag where ANONYm wins every ordering but the actual
        // one, the L.
        var r = try manualExplain(&store, "BEDEL10/R1R9U2/O1IT1Q5OM2/W1BIDI4YUM2/N2XI5AT3/E3G4T1R3/S1VOILE2OKA3/T3T1DISPACED1/9AWE1O1/9Z1s1FA/14R/13GO/13AH/3JUVIE4UTA/INRO3FLENCHES ?ANNOPY/AEGILNS 344/368 0 lex CSW21;", "13M.P(AH)", "GRL", 4);
        defer r.e.deinit(testing.allocator);
        try testing.expectEqual(.loss, r.e.outcome);
        try expectMove(r.ld, &r.board, "10J..A.", r.e.decisive);
        try testing.expectEqual(1, r.e.levels.len);
        const l = &r.e.levels[0];
        try expectMove(r.ld, &r.board, "1H.ANONYm", l.best);
        try testing.expectEqual(.loss, l.verdict);
        for (l.subs) |sv| {
            const letter = r.ld.letter(sv.draw.tiles[0], false);
            const want: Outcome = if (std.mem.eql(u8, letter, "L")) .loss else .win;
            try testing.expectEqual(want, sv.outcome);
            try testing.expectEqual(std.mem.eql(u8, letter, "L"), sv.actual);
            if (std.mem.eql(u8, letter, "E")) try testing.expectEqual(3, sv.count);
        }
    }
}
