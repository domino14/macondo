//! Pre-endgame table fitting, as MAGPIE's pegfit (jvc56/MAGPIE#930) fits
//! one, with the engine's own bots. In each position of a self-play game
//! with 1 to `values - 1` tiles in the bag, the tile placements fall into
//! classes by the table index they reach (equity.Context.pegAdjustment:
//! the tiles in the bag less the tiles played, plus 7); the placements
//! that leave the bag fuller, and the exchanges, make the base class. The
//! best play of each class by static equity is played out to the game's
//! end `rollouts` times by the same bots that play the games (their
//! equity values and their quick endgames), each rollout dealing the
//! opponent's rack and the bag's order afresh, the same for every class.
//!
//! A position's line gives each class's static equity without the table
//! the bots play with, and the sums of its rollouts' spread changes and
//! wins, for a fit outside the engine (zigcore/bench/pegfit.py): each
//! class's value is its mean outcome less its static equity, fitted as a
//! position term plus a class term.

const std = @import("std");
const tiles = @import("../data/tiles.zig");
const move_mod = @import("../board/move.zig");
const game_mod = @import("game.zig");
const autoplay = @import("autoplay.zig");
const Allocator = std.mem.Allocator;
const Move = move_mod.Move;
const Game = game_mod.Game;
const Writer = std.Io.Writer;

/// The longest table a fit can make (MAGPIE's PEG_ADJUST_MAX_VALUES_LENGTH).
pub const max_values = 56;

pub const Settings = struct {
    /// Rollouts of each class's play in a position.
    rollouts: u32 = 16,
    /// The table's length: positions with 1 to values - 1 tiles in the bag
    /// are fitted, and the placements reaching an index of values or more
    /// join the base class.
    values: usize = 13,
};

/// Rolls a game's positions out (position), on one thread: its own bots,
/// set up as the games' are.
pub const Fitter = struct {
    gpa: Allocator,
    runner: *autoplay.Runner,
    settings: Settings,
    master: u64,
    /// The position's game, copied so that the bots' equity values can be
    /// installed in it.
    here: Game = undefined,

    /// The rollouts' bots: `runner`, a runner of its own (not the games',
    /// whose generator is on the game's board), set up as the games' is.
    pub fn init(gpa: Allocator, runner: *autoplay.Runner, settings: Settings, master: u64) Fitter {
        return .{ .gpa = gpa, .runner = runner, .settings = settings, .master = master };
    }

    /// The class of `m` in a position with `bag` tiles in the bag: the
    /// table index a placement reaches, else the base class, `values`.
    pub fn class(m: *const Move, bag: i32, values: usize) usize {
        if (m.kind != .play) return values;
        const index = bag - @as(i32, m.tiles_played) + game_mod.rack_tile_limit;
        return if (index >= 0 and index < values) @intCast(index) else values;
    }

    /// Writes the line of `g`'s position (game `gidx`, whose first bot
    /// moves first when gidx is even), if it has 1 to values - 1 tiles in
    /// the bag and two classes or more: `pegfit <game> <turn> <bag>
    /// <spread> <rollouts>` then ` <class>:<equity>:<spread change
    /// sum>:<win sum>` for each class, the spread the mover's before the
    /// play, a win 1 and a tie 1/2.
    pub fn position(self: *Fitter, g: *const Game, gidx: u64, out: *Writer) !void {
        const values = self.settings.values;
        const bag = g.tilesInBag();
        if (bag < 1 or bag >= values) return;
        const first: u1 = @intCast(gidx % 2);
        const mover = g.on_turn;
        const r = self.runner;
        self.here = g.*;
        const here = &self.here;
        here.cross_cache = &r.cross_cache;
        r.install(here, first ^ mover);
        r.gen.board = &here.pos.board;
        try autoplay.rankedForTurn(self.gpa, here, r.gen, &r.ranked);
        const ctx = here.equityContext();
        var best: [max_values + 1]?Move = @splat(null);
        var eq: [max_values + 1]f64 = undefined;
        var classes: usize = 0;
        // Best first: a class's first move is its best.
        for (r.ranked.items) |rm| {
            if (rm.m.kind == .pass) continue;
            const c = class(&rm.m, bag, values);
            if (best[c] != null) continue;
            best[c] = rm.m;
            // Without the table the bots play with, which may reach plays
            // the fit puts in the base class.
            eq[c] = rm.eq - (if (rm.m.kind == .play) ctx.pegAdjustment(rm.m.tiles_played) else 0);
            classes += 1;
        }
        if (classes < 2) return;
        const before = here.pos.scores[mover] - here.pos.scores[1 - mover];
        try out.print("pegfit {d} {d} {d} {d} {d}", .{ gidx, g.turn, bag, before, self.settings.rollouts });
        for (best[0 .. values + 1], 0..) |m, c| {
            const move = m orelse continue;
            var change: i64 = 0;
            var wins: f64 = 0;
            for (0..self.settings.rollouts) |i| {
                const final = try self.rollout(&move, first, gidx, g.turn, i);
                change += final - before;
                wins += if (final > 0) 1 else if (final == 0) 0.5 else 0;
            }
            try out.print(" {d}:{d:.3}:{d}:{d}", .{ c, eq[c], change, wins });
        }
        try out.writeByte('\n');
    }

    /// The mover's final spread after `m` in `self.here` and play to the
    /// game's end, rollout `i` of the position dealing the opponent's rack
    /// and the bag's order (the same deal for every class).
    fn rollout(self: *Fitter, m: *const Move, first: u1, gidx: u64, turn: u32, i: usize) !i32 {
        const r = self.runner;
        var g = self.here;
        const mover = g.on_turn;
        const opp = 1 - mover;
        // The opponent's rack back in the bag, the bag in a canonical order
        // and then shuffled by the deal's seed.
        var held: [game_mod.rack_tile_limit * 4]tiles.MachineLetter = undefined;
        const n = g.pos.racks[opp].tiles(&held);
        g.bag.putBack(held[0..n]);
        g.pos.racks[opp] = .{};
        std.mem.sort(tiles.MachineLetter, g.bag.tiles[0..g.bag.len], {}, std.sort.asc(tiles.MachineLetter));
        g.paired = false;
        g.bag.fixed_order = false;
        g.rng = .init(game_mod.deriveSeed(self.master ^ (gidx *% 0x9E3779B97F4A7C15) ^ (@as(u64, turn) *% 0xBF58476D1CE4E5B9), i));
        g.bag.shuffle(&g.rng);
        g.fillRack(opp);
        g.cross_cache = &r.cross_cache;
        g.play(m);
        var prng: std.Random.DefaultPrng = .init(0);
        while (g.playing) {
            const bot = first ^ g.on_turn;
            r.install(&g, bot);
            r.gen.board = &g.pos.board;
            const c = try r.chooseMove(&g, bot, null, null, prng.random(), game_mod.deriveSeed(0, g.turn), 0);
            g.play(&c.move);
        }
        return g.pos.scores[mover] - g.pos.scores[opp];
    }
};

// Tests ----------------------------------------------------------------------

const testing = std.testing;

test "a play's class: the table index it reaches, else the base class" {
    // Seven tiles from a bag of one: the bag empties and one tile is left
    // on the rack, index 1.
    var m: Move = .{ .kind = .play, .len = 7, .tiles_played = 7 };
    try testing.expectEqual(1, Fitter.class(&m, 1, 13));
    // One tile from a bag of twelve leaves eleven: index 18, past a
    // table of 13, the base class.
    m.tiles_played = 1;
    try testing.expectEqual(13, Fitter.class(&m, 12, 13));
    // Leaving five in the bag: index 12.
    try testing.expectEqual(12, Fitter.class(&m, 6, 13));
    // An exchange leaves the bag as it is.
    const ex: Move = .{ .kind = .exchange, .len = 3, .tiles_played = 3 };
    try testing.expectEqual(13, Fitter.class(&ex, 9, 13));
}
