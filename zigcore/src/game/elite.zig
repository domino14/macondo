//! A searching bot's turn, as Macondo's elite bot plays it
//! (ai/bot/elite.go): with seven tiles or fewer unseen the endgame, with
//! eight the pre-endgame, otherwise a sim of the best moves by static
//! equity (an inference read first, if asked for). A bot without one of
//! these searches plays the best move by static equity in its place.
//! Everything runs on the calling thread with the caller's table, so that
//! games played at once share nothing and a seeded turn always plays the
//! same move; budgets bound the searches, never the clock.

const std = @import("std");
const tiles = @import("../data/tiles.zig");
const position = @import("../board/position.zig");
const move_mod = @import("../board/move.zig");
const movegen = @import("../movegen/movegen.zig");
const equity = @import("../equity/equity.zig");
const game_mod = @import("game.zig");
const ranked_mod = @import("ranked.zig");
const sim_mod = @import("../montecarlo/sim.zig");
const infer_mod = @import("../rangefinder/infer.zig");
const carry_mod = @import("../rangefinder/carry.zig");
const endgame = @import("../endgame/endgame.zig");
const zobrist_mod = @import("../endgame/zobrist.zig");
const ttable = @import("../endgame/ttable.zig");
const peg = @import("../preendgame/peg.zig");
const Allocator = std.mem.Allocator;
const Move = move_mod.Move;
const Position = position.Position;
const rack_tile_limit = movegen.rack_tile_limit;

pub const Phase = enum { endgame, peg, sim, static };

/// Which searches a bot has, and how deep its sims go.
pub const Searches = struct {
    endgame: bool = true,
    peg: bool = true,
    sim: bool = true,
    /// Every sim this deep (an "N-ply" bot); 0 for the depth by phase.
    fixed_plies: u32 = 0,
    /// Before the late game, sims at least this deep (Go's minSimPlies;
    /// `go auto` sims five).
    min_plies: u32 = 2,
};

pub const Plan = struct { phase: Phase, plies: u32 };

/// The search a turn takes and its depth (elite.go's eliteBestPlay,
/// simPliesFor, endgamePliesFor and preendgameBest's depth by spread).
/// Player 0 is on turn; `unseen` counts the bag and the opponent's rack.
/// WordSmog and OMGNums have no endgame or pre-endgame search yet: they
/// sim.
pub fn plan(p: *const Position, s: Searches) Plan {
    const unseen: u32 = @intCast(@max(p.unseenBy(0), 0));
    const sims_only = p.lexicon.kwg.alpha or p.omgnums;
    if (!sims_only and unseen <= rack_tile_limit) {
        if (!s.endgame) return .{ .phase = .static, .plies = 0 };
        // Twice the tiles on both racks, so that lines with passes and
        // one-tile plays are searched to the end too. The search deepens
        // (`go auto` and solveEndgame), stopping at the first depth whose
        // value is exact, or at its movetime with the deepest it finished.
        const on_rack: u32 = p.racks[0].num_tiles;
        return .{ .phase = .endgame, .plies = @min(@max(2, 2 * (unseen + on_rack)), endgame.max_variant) };
    }
    if (!sims_only and unseen == rack_tile_limit + 1 and (s.peg or s.fixed_plies == 0)) {
        if (!s.peg) return .{ .phase = .static, .plies = 0 };
        // Shallower endgames the further apart the scores, as a game that
        // far apart is decided by a bingo or not.
        const spread = @abs(p.scores[0] - p.scores[1]);
        const plies: u32 = if (spread >= 100) 2 else if (spread >= 75) 3 else if (spread >= 50) 4 else 5;
        return .{ .phase = .peg, .plies = plies };
    }
    if (!s.sim) return .{ .phase = .static, .plies = 0 };
    // As deep as the tiles left to play in the late game.
    const plies = if (s.fixed_plies > 0)
        s.fixed_plies
    else if (unseen <= 2 * rack_tile_limit)
        unseen
    else
        @max(2, s.min_plies);
    return .{ .phase = .sim, .plies = @min(plies, sim_mod.max_plies) };
}

/// A searching bot.
pub const Options = struct {
    searches: Searches = .{},
    /// Candidates a sim takes, the best by static equity.
    candidates: usize = 100,
    /// The best-arm sim: its stopping condition (99 for 99%), budget in
    /// rollouts per play, the rollouts after which it settles for the
    /// leading play (0: never), and bag cycling (the elite bot's).
    stop: u32 = 99,
    cap: u64 = 1000,
    best_cap: u64 = 10000,
    cycle: bool = true,
    /// The inference read's budget in mini-sims; 0 for none.
    infer_budget: u32 = 0,
    /// The read's other settings (its temperature, the cap on it, a
    /// mini-sim's iterations); its budget and threads are set apart.
    read: infer_mod.Options = .{},
    /// Sims search the endgames their rollouts reach: with `leaf_bag`
    /// tiles or fewer in the bag (null: the sim's own, two), those its
    /// rollouts' last plies reach too; `leaf_depth` plies deep (null: the
    /// sim's own; 0 plays them out greedily), as `go sim`'s `leafbag` and
    /// `leafplies`.
    leaves: bool = true,
    leaf_bag: ?u32 = null,
    leaf_depth: ?u32 = null,
    /// The sim deals the opponent the leave they really kept (the turn's
    /// `truth`) rather than reading it: the most a read could give
    /// (Macondo's OracleInference).
    oracle: bool = false,
    /// Two-turn reads (rangefinder/carry.zig): with a positive power, the
    /// read is reweighted by the bot's read of the opponent's play before,
    /// its likelihood raised to this power, when at least `carry_min_bag`
    /// tiles are in the bag; and after a pass or a phony taken back, that
    /// read is carried over. 0: off (Macondo's MACONDO_CARRY_POWER and
    /// MACONDO_CARRY_MINBAG).
    carry_power: f64 = 0,
    carry_min_bag: i32 = 0,
};

/// What a turn knows besides the position: the leave the opponent kept on
/// their last move (sorted; a read's grade, an oracle's deal), the bot's
/// read of the opponent's play before it (its turn before), and whether
/// the opponent's rack is as it was after that play (their last move a
/// pass, or a phony taken back).
pub const TurnContext = struct {
    truth: ?[]const tiles.MachineLetter = null,
    prev_read: ?*const infer_mod.Result = null,
    held: bool = false,
};

/// The read a turn's sim made: how many leaves it weighed, and its grade
/// on the leave the opponent really kept, when that was given.
pub const Read = struct {
    leaves: usize,
    grade: ?infer_mod.Grade = null,
    /// The leave graded, sorted.
    truth: [rack_tile_limit]tiles.MachineLetter = undefined,
    truth_len: u8 = 0,
    /// Carried (two-turn read): how far the carry moved the leave graded's
    /// share of the posterior, in bits (log2 after / before); null if not
    /// carried or not graded.
    carry_bits: ?f64 = null,

    pub fn truthSlice(r: *const Read) []const tiles.MachineLetter {
        return r.truth[0..r.truth_len];
    }
};

/// What a game's turns share: its own endgame table (both bots' searches,
/// as Macondo gives each game one) and the endgame caches.
pub const State = struct {
    gpa: Allocator,
    tt: ttable.Table = .{},
    tt_bytes: u64,
    workspace: endgame.Workspace,
    /// The quick endgames' table, small and cleared for each.
    quick_tt: ttable.Table = .{},

    /// `tt_bytes`: the table's size once a search needs it (at least 2^24
    /// entries).
    pub fn init(gpa: Allocator, tt_bytes: u64) State {
        return .{ .gpa = gpa, .tt_bytes = tt_bytes, .workspace = .init(gpa) };
    }

    pub fn deinit(self: *State) void {
        self.tt.deinit(self.gpa);
        self.quick_tt.deinit(self.gpa);
        self.workspace.deinit();
        self.* = undefined;
    }

    fn sizedTable(self: *State) Allocator.Error!*ttable.Table {
        if (self.tt.slots.len == 0) try self.tt.reset(self.gpa, self.tt_bytes);
        return &self.tt;
    }
};

/// What every game's turns read: the win table and the board's Zobrist
/// keys; `io` only for the searches' locks (they run on one thread).
pub const Shared = struct {
    io: std.Io,
    win_table: *const sim_mod.WinTable,
    zobrist: *const zobrist_mod.Zobrist,
};

pub const Choice = struct {
    move: Move,
    /// Its static equity (the log's).
    equity: f64,
    phase: Phase,
    /// The sim's read, if it made one.
    read: ?Read = null,
    /// That read itself, for the bot's next turn's carry (when the bot
    /// carries); the caller owns it.
    kept: ?infer_mod.Result = null,
};

/// The bot's move for player 0 of `p`, whose rack (player 1's) it doesn't
/// know beyond the tiles given on it. `seed` and `turn` seed the sim and
/// the read. `ctx`: the truth a read is graded on, and a carry's earlier
/// read.
pub fn turn(gpa: Allocator, shared: Shared, state: *State, p: *const Position, seed: [32]u8, turn_no: u64, o: Options, ctx: TurnContext) !Choice {
    const pl = plan(p, o.searches);
    var read: ?Read = null;
    var kept: ?infer_mod.Result = null;
    errdefer if (kept) |*k| k.deinit(gpa);
    const m: ?Move = switch (pl.phase) {
        .static => null,
        .endgame => try solveEndgame(gpa, shared, state, p, pl.plies),
        .peg => try solvePeg(gpa, shared, state, p, pl.plies),
        .sim => try simulate(gpa, shared, state, p, seed, turn_no, pl.plies, o, ctx, &read, &kept),
    };
    const chosen = m orelse try staticBest(gpa, p);
    return .{ .move = chosen, .equity = staticEquity(p, &chosen), .phase = if (m == null) .static else pl.phase, .read = read, .kept = kept };
}

/// The share of the posterior `leaves` puts on `leave` (sorted).
fn shareOf(leaves: []const infer_mod.Leave, leave: []const tiles.MachineLetter) f64 {
    var total: f64 = 0;
    var hit: f64 = 0;
    for (leaves) |*l| {
        total += l.weight;
        if (std.mem.eql(tiles.MachineLetter, l.slice(), leave)) hit += l.weight;
    }
    return if (total > 0) hit / total else 0;
}

fn staticBest(gpa: Allocator, p: *const Position) Allocator.Error!Move {
    const ranked = try ranked_mod.rankedMoves(gpa, p, 1);
    defer gpa.free(ranked);
    return if (ranked.len > 0) ranked[0].m else .pass();
}

/// A move's static equity for player 0 of `p`.
pub fn staticEquity(p: *const Position, m: *const Move) f64 {
    if (m.kind == .pass) return equity.static_pass_penalty;
    const ctx = p.equityContext();
    const lv = m.leave(&p.racks[0], p.dist);
    return ctx.equity(m, &lv);
}

/// Macondo's quick endgame (ai/bot's QuickEndgameSearch), for a bot that
/// doesn't solve endgames: with the bag empty and the game close, one
/// search `plies` deep (no iterative deepening), its leaves valued by
/// greedy playouts, looking only for the result (the (-1, 1) window).
pub const QuickEndgame = struct {
    plies: u32,
    /// Only when the spread is at most this either way; 0 always.
    margin: u32 = 0,

    /// Whether player 0 of `p` searches its turn.
    pub fn applies(q: QuickEndgame, p: *const Position) bool {
        if (p.unseenBy(0) > rack_tile_limit) return false;
        return q.margin == 0 or @abs(p.scores[0] - p.scores[1]) <= q.margin;
    }
};

/// The quick endgame's table: 2^18 entries (4 MB), cleared for each
/// solve so that a game's moves don't depend on the games before it.
const quick_tt_power = 18;

/// The quick endgame's first move for player 0 of `p` (QuickEndgame), the
/// opponent holding every unseen tile; null if the solver can't search it.
pub fn quickEndgame(gpa: Allocator, shared: Shared, state: *State, p: *const Position, q: QuickEndgame) !?Move {
    var pos = p.*;
    const unseen = pos.unseenBy(0);
    if (pos.racks[1].num_tiles != unseen) pos.racks[1] = pos.unseenRack(0);
    try state.quick_tt.resetPower(gpa, quick_tt_power);
    const solver = endgame.Solver.initIn(gpa, &pos, shared.zobrist, &state.quick_tt, .{
        .threads = 1,
        .clear_tt = false,
        .iterative_deepening = false,
        .first_win = true,
        // A word graph pruned to the endgame's tiles costs more to make
        // than a search this shallow saves with it.
        .pruned_kwg = false,
    }, &state.workspace, 0) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer solver.deinit();
    solver.io = shared.io;
    const res = solver.solve(@min(q.plies, endgame.max_variant), null, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    var line: [endgame.max_variant]Move = undefined;
    const n = try solver.lineMoves(&res.line, &line);
    return if (n > 0) line[0] else null;
}

/// The best-arm sim of the best `o.candidates` moves (goSim's), the
/// opponent's racks dealt from an inference read when there is one.
fn simulate(gpa: Allocator, shared: Shared, state: *State, p: *const Position, seed: [32]u8, turn_no: u64, plies: u32, o: Options, ctx: TurnContext, read_out: *?Read, kept: *?infer_mod.Result) !?Move {
    const truth = ctx.truth;
    const ranked = try ranked_mod.rankedMoves(gpa, p, o.candidates);
    defer gpa.free(ranked);
    const n = @min(o.candidates, ranked.len);
    if (n <= 1) return if (n == 1) ranked[0].m else null;
    const moves = try gpa.alloc(Move, n);
    defer gpa.free(moves);
    for (moves, ranked[0..n]) |*m, r| m.* = r.m;

    const g = try gpa.create(game_mod.Game);
    defer gpa.destroy(g);
    g.* = game_mod.Game.fromPosition(p, seed) catch return null;
    if (!g.playing) return null;
    const sim = try sim_mod.Sim.create(gpa, g, seed, turn_no, moves, plies, shared.win_table, 1);
    defer sim.destroy();
    var known: [rack_tile_limit]tiles.MachineLetter = undefined;
    const oracle = if (o.oracle) truth else null;
    sim.setKnownOpp(oracle orelse known[0..p.racks[1].tiles(&known)]);
    try setLeaves(sim, o, shared, state);
    // A position with nothing to read (no last move, a pass, a bingo, an
    // empty bag) is simmed with random racks, as the elite bot does.
    var read: ?infer_mod.Result = null;
    defer if (read) |*r| r.deinit(gpa);
    // A two-turn read's posterior, which the sim deals from.
    var carried: ?[]infer_mod.Leave = null;
    defer if (carried) |c| gpa.free(c);
    const carrying = o.carry_power > 0 and p.tilesInBag() >= o.carry_min_bag;
    if (o.infer_budget > 0) {
        var ro = o.read;
        ro.budget = o.infer_budget;
        ro.threads = 1;
        read = infer_mod.infer(gpa, shared.io, p, seed, turn_no, shared.win_table, ro) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => null,
        };
        if (read) |*r| {
            read_out.* = .{ .leaves = r.leaves.len };
            if (truth) |t| if (t.len == r.rack_length) {
                const rd = &read_out.*.?;
                rd.grade = r.grade(t);
                @memcpy(rd.truth[0..t.len], t);
                rd.truth_len = @intCast(t.len);
            };
            if (carrying) if (ctx.prev_read) |prev| {
                carried = try carry_mod.carry(gpa, r, prev, o.carry_power);
            };
            if (carried) |c| if (read_out.*.?.grade != null) {
                const t = read_out.*.?.truthSlice();
                const before = shareOf(r.leaves, t);
                const after = shareOf(c, t);
                if (before > 0 and after > 0) read_out.*.?.carry_bits = @log2(after / before);
            };
            // An oracle knows the leave: the read is only graded.
            if (oracle == null) try sim.setPosterior(carried orelse r.leaves);
        } else if (carrying and ctx.held) if (ctx.prev_read) |prev| {
            // Nothing new to read: the opponent holds the rack they had
            // after the play the earlier read read.
            const unseen = p.unseenRack(0);
            var known_tiles: [rack_tile_limit]tiles.MachineLetter = undefined;
            const n_known = p.racks[1].tiles(&known_tiles);
            carried = try carry_mod.held(gpa, prev, unseen.counts[0..p.dist.size], @min(rack_tile_limit, unseen.num_tiles), known_tiles[0..n_known], o.carry_power);
            if (oracle == null) if (carried) |c| try sim.setPosterior(c);
        };
        // The read itself, raw, for the next turn's carry.
        if (o.carry_power > 0) if (read) |r| {
            kept.* = r;
            read = null;
        };
    }
    _ = try sim.runBai(shared.io, .{
        .delta = sim_mod.stopDelta(o.stop) orelse return error.BadStopCondition,
        .cap_per_play = o.cap,
        .best_play_cap = o.best_cap,
        .bag_cycle = o.cycle,
    });
    const order = try gpa.alloc(*const sim_mod.Play, n);
    defer gpa.free(order);
    sim.ranked(order);
    return order[0].move;
}

/// Has a sim's rollouts search the endgames they reach, as `o` says
/// (goSim's `leaves`, `leafbag` and `leafplies`), if the bag is low enough.
fn setLeaves(sim: *sim_mod.Sim, o: Options, shared: Shared, state: *State) !void {
    if (o.leaf_bag) |n| {
        sim.leaf_bag = n;
        sim.leaf_last = true;
    }
    if (o.leaf_depth) |d| sim.leaf_depth = d;
    if (o.leaves and sim.leavesApply()) {
        sim.setEndgameLeaves(.{ .tt = try state.sizedTable(), .zobrist = shared.zobrist });
    }
}

/// The endgame (goEndgame's, as `go auto` asks for it): the opponent
/// holds every unseen tile; a move that goes out and wins is played at
/// once.
fn solveEndgame(gpa: Allocator, shared: Shared, state: *State, p: *const Position, plies: u32) !?Move {
    var pos = p.*;
    const unseen = pos.unseenBy(0);
    if (pos.racks[1].num_tiles != unseen) pos.racks[1] = pos.unseenRack(0);
    const tt = try state.sizedTable();
    const solver = endgame.Solver.initIn(gpa, &pos, shared.zobrist, tt, .{ .tt_bytes = state.tt_bytes, .threads = 1, .win_out = true }, &state.workspace, 0) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer solver.deinit();
    solver.io = shared.io;
    const res = solver.solve(plies, null, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    var line: [endgame.max_variant]Move = undefined;
    const n = try solver.lineMoves(&res.line, &line);
    return if (n > 0) line[0] else null;
}

/// The pre-endgame (goPeg's, as `go auto` asks for it: iterative
/// deepening, early cutoffs), the opponent's known tiles on their rack.
fn solvePeg(gpa: Allocator, shared: Shared, state: *State, p: *const Position, plies: u32) !?Move {
    var known: [rack_tile_limit]tiles.MachineLetter = undefined;
    const num_known = p.racks[1].tiles(&known);
    const tt = try state.sizedTable();
    try tt.reset(gpa, state.tt_bytes);
    var solver = peg.Solver.init(gpa, p, shared.zobrist, tt, .{
        .threads = 1,
        .plies = plies,
        .iterative_deepening = true,
        .endgame_deepening = true,
        .early_cutoff = true,
        .known_opp = known[0..num_known],
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer solver.deinit();
    var res = solver.solve(shared.io, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer res.deinit(gpa);
    return if (res.plays.len > 0) res.plays[0].move else null;
}

// Tests ----------------------------------------------------------------------

const testing = std.testing;
const testdata = @import("../testing/testdata.zig");

test "a turn's search by tiles unseen, as the elite bot chooses it" {
    var store = testdata.store();
    defer store.deinit();
    // Nine unseen (two in the bag): a sim, as deep as the tiles left.
    const two_in_bag = try testdata.position(&store, "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/EEIOOST 370/341 0 lex CSW19;");
    try testing.expectEqual(Plan{ .phase = .sim, .plies = 9 }, plan(&two_in_bag, .{}));
    try testing.expectEqual(Plan{ .phase = .sim, .plies = 3 }, plan(&two_in_bag, .{ .fixed_plies = 3 }));
    try testing.expectEqual(Plan{ .phase = .static, .plies = 0 }, plan(&two_in_bag, .{ .sim = false }));
    // The bag empty: the endgame, twice the tiles on both racks deep (four
    // unseen, five on the rack), or the static best without one.
    const empty_bag = try testdata.position(&store, "10ADDER/1BROWN3PROEM1/3VIOL1MI2L2/3ANTIQUES1UN1/4T6AXe1/4L1G2J1NET1/3BEGET1E1T1S1/VICE2COLE1H1UP/6K4O1RE/5WOmANED1FA/HAFIZES4I2G/Y3I6A3/D3T10/R3I10/O14 AAISU/NORY 310/420 0 lex NWL23;");
    try testing.expectEqual(Plan{ .phase = .endgame, .plies = 18 }, plan(&empty_bag, .{}));
    try testing.expectEqual(Plan{ .phase = .static, .plies = 0 }, plan(&empty_bag, .{ .endgame = false }));
}

test "an endgame turn plays the solver's first move" {
    const gpa = testing.allocator;
    var store = testdata.store();
    defer store.deinit();
    var p = try testdata.position(&store, "10ADDER/1BROWN3PROEM1/3VIOL1MI2L2/3ANTIQUES1UN1/4T6AXe1/4L1G2J1NET1/3BEGET1E1T1S1/VICE2COLE1H1UP/6K4O1RE/5WOmANED1FA/HAFIZES4I2G/Y3I6A3/D3T10/R3I10/O14 AAISU/NORY 310/420 0 lex NWL23;");
    // As a searching bot sees it: the opponent's rack unknown.
    p.racks[1] = .{};
    p.full_racks = true;
    var z = try zobrist_mod.Zobrist.init(gpa, p.board.dim, @splat(0x5a));
    defer z.deinit(gpa);
    const win_table = try store.winTable(@import("build_options").data_path);
    const shared: Shared = .{ .io = testing.io, .win_table = win_table, .zobrist = &z };
    var state: State = .init(gpa, 0);
    defer state.deinit();
    const c = try turn(gpa, shared, &state, &p, @splat(1), 0, .{}, .{});
    try testing.expectEqual(Phase.endgame, c.phase);

    // The solver itself, on the opponent's rack it deduces.
    var full = p;
    full.racks[1] = full.unseenRack(0);
    var tt: ttable.Table = .{};
    defer tt.deinit(gpa);
    const s = try endgame.Solver.init(gpa, &full, &z, &tt, .{ .tt_bytes = 0, .win_out = true });
    defer s.deinit();
    const res = try s.solve(8, null, null);
    var line: [endgame.max_variant]Move = undefined;
    const n = try s.lineMoves(&res.line, &line);
    try testing.expect(n > 0);
    try testing.expect(peg.sameMove(&line[0], &c.move));
}

test "a quick endgame: when it applies, and its move" {
    const gpa = testing.allocator;
    var store = testdata.store();
    defer store.deinit();
    var p = try testdata.position(&store, "10ADDER/1BROWN3PROEM1/3VIOL1MI2L2/3ANTIQUES1UN1/4T6AXe1/4L1G2J1NET1/3BEGET1E1T1S1/VICE2COLE1H1UP/6K4O1RE/5WOmANED1FA/HAFIZES4I2G/Y3I6A3/D3T10/R3I10/O14 AAISU/NORY 310/420 0 lex NWL23;");
    p.racks[1] = .{};
    p.full_racks = true;
    // 110 behind.
    try testing.expect((QuickEndgame{ .plies = 2 }).applies(&p));
    try testing.expect((QuickEndgame{ .plies = 2, .margin = 110 }).applies(&p));
    try testing.expect(!(QuickEndgame{ .plies = 2, .margin = 109 }).applies(&p));
    const two_in_bag = try testdata.position(&store, "1T13/1W3Q9/VERB1U9/1E1OPIUM5C1/1LAWIN1I5O1/1Y3A1E5R1/7V4NO1/NOTArIZE1C2UN1/6ODAH2LA1/3TAHA2I2LED/2JUT4R2A1O/3G5P4D/3R3BrIEFING/3I5L4E/3K2DESYNES1M AEFGSTX/EEIOOST 370/341 0 lex CSW19;");
    try testing.expect(!(QuickEndgame{ .plies = 2 }).applies(&two_in_bag));

    var z = try zobrist_mod.Zobrist.init(gpa, p.board.dim, @splat(0x5a));
    defer z.deinit(gpa);
    const win_table = try store.winTable(@import("build_options").data_path);
    const shared: Shared = .{ .io = testing.io, .win_table = win_table, .zobrist = &z };
    var state: State = .init(gpa, 0);
    defer state.deinit();
    const m = (try quickEndgame(gpa, shared, &state, &p, .{ .plies = 2 })).?;
    try testing.expect(m.kind == .play);
    // The same move again: the table starts empty each time.
    const again = (try quickEndgame(gpa, shared, &state, &p, .{ .plies = 2 })).?;
    try testing.expect(peg.sameMove(&m, &again));
}

test "a sim's endgame searches, from the bag the options say" {
    const gpa = testing.allocator;
    var store = testdata.store();
    defer store.deinit();
    // Five in the bag: more than a sim's own two.
    var p = try testdata.position(&store, "UP2PERTAINS3/SOuTANE2FEWER1/3O7O3/3EH6T3/4O10/4OW9/4KA1QI5J/3VERBING3FE/3AD8AT/3L9R1/3V9C1/3E9I1/2ADDAX4CUE1/5HUE1ZOONs1/SIGLOI1MEANY3 EGILNRY/ 422/464 0 lex NWL23;");
    p.full_racks = true;
    var z = try zobrist_mod.Zobrist.init(gpa, p.board.dim, @splat(0x5a));
    defer z.deinit(gpa);
    const win_table = try store.winTable(@import("build_options").data_path);
    const shared: Shared = .{ .io = testing.io, .win_table = win_table, .zobrist = &z };
    var state: State = .init(gpa, 0);
    defer state.deinit();
    const best = try staticBest(gpa, &p);
    const g = try gpa.create(game_mod.Game);
    defer gpa.destroy(g);
    g.* = try game_mod.Game.fromPosition(&p, @splat(1));
    for ([_]struct { o: Options, searched: bool, bag: u32, depth: u32 }{
        .{ .o = .{}, .searched = false, .bag = sim_mod.leaf_max_bag, .depth = sim_mod.leaf_plies },
        .{ .o = .{ .leaf_bag = 7 }, .searched = true, .bag = 7, .depth = sim_mod.leaf_plies },
        .{ .o = .{ .leaf_bag = 7, .leaf_depth = 0 }, .searched = true, .bag = 7, .depth = 0 },
        .{ .o = .{ .leaf_bag = 4 }, .searched = false, .bag = 4, .depth = sim_mod.leaf_plies },
        .{ .o = .{ .leaf_bag = 7, .leaves = false }, .searched = false, .bag = 7, .depth = sim_mod.leaf_plies },
    }) |c| {
        const sim = try sim_mod.Sim.create(gpa, g, @splat(1), 0, &.{best}, 2, win_table, 1);
        defer sim.destroy();
        try setLeaves(sim, c.o, shared, &state);
        try testing.expectEqual(c.searched, sim.leaves != null);
        try testing.expectEqual(c.bag, sim.leaf_bag);
        try testing.expectEqual(c.depth, sim.leaf_depth);
    }
}
