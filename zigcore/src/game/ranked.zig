//! The moves for the player on turn with their static equity, best first:
//! the static player's move list, which sims take their candidates from.

const std = @import("std");
const position = @import("../board/position.zig");
const move_mod = @import("../board/move.zig");
const movegen = @import("../movegen/movegen.zig");
const equity = @import("../equity/equity.zig");
const Allocator = std.mem.Allocator;
const Move = move_mod.Move;
const Position = position.Position;

/// WordSmog's move pools, as Go's (GenerateWordSmogTopPlays): at least 20,
/// at most 100.
pub const wordsmog_pool_min = 20;
pub const wordsmog_pool_max = 100;

pub const Ranked = struct { m: Move, eq: f64 };

/// Every move for the player on turn (player 0) with its static equity (a
/// pass gets the static pass penalty), best first by equity.better; in
/// WordSmog (where every arrangement of a word's tiles is a play) Go's
/// pool of the best: `want` (the most the caller will use; 0 for all)
/// between 20 and 100. The caller owns the slice.
pub fn rankedMoves(gpa: Allocator, p: *const Position, want: usize) Allocator.Error![]Ranked {
    if (p.omgnums) return @import("../omgnums/engine.zig").rankedMoves(gpa, p, want);
    var gen = movegen.Generator.init(gpa, @constCast(&p.board), p.lexicon.kwg, p.dist);
    defer gen.deinit();
    const ex = movegen.exchangeRules(p.unseenBy(0), p.lexiconName());
    gen.max_can_exchange = ex.max;
    var rack = p.racks[0];
    const ctx = p.equityContext();
    if (p.lexicon.kwg.alpha) {
        const pool = std.math.clamp(if (want == 0) wordsmog_pool_max else want, wordsmog_pool_min, wordsmog_pool_max);
        for (try gen.genTop(&rack, ex.allowed, &ctx, pool)) |t| try gen.plays.append(gpa, t.move);
    } else {
        try gen.genAll(&rack, ex.allowed);
    }

    const ranked = try gpa.alloc(Ranked, gen.plays.items.len);
    for (gen.plays.items, ranked) |*m, *r| {
        const lv = m.leave(&rack, p.dist);
        r.* = .{ .m = m.*, .eq = if (m.kind == .pass) equity.static_pass_penalty else ctx.equity(m, &lv) };
    }
    std.mem.sort(Ranked, ranked, {}, struct {
        fn before(_: void, a: Ranked, b: Ranked) bool {
            return equity.better(&a.m, a.eq, &b.m, b.eq);
        }
    }.before);
    return ranked;
}
