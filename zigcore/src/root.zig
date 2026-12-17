//! Macondo's engine core. Everything under this module is free of I/O:
//! data comes in as byte slices, allocators are passed in, and output goes
//! to a caller-supplied writer. The adapters (src/main.zig for stdio, later
//! WASM exports) are the only code that touches files or the process.

pub const version = @import("build_options").version;
pub const siu = @import("siu.zig");
pub const tiles = @import("data/tiles.zig");
pub const kwg = @import("data/kwg.zig");
pub const alpha = @import("data/alpha.zig");
pub const board = @import("board/board.zig");
pub const cross_set = @import("board/cross_set.zig");
pub const cgp = @import("board/cgp.zig");
pub const data = @import("data/data.zig");
pub const position = @import("board/position.zig");
pub const move = @import("board/move.zig");
pub const movegen = @import("movegen/movegen.zig");
pub const equity = @import("equity/equity.zig");
pub const leavemap = @import("movegen/leavemap.zig");
pub const shadow = @import("movegen/shadow.zig");
pub const wmp = @import("data/wmp.zig");
pub const game = @import("game/game.zig");
pub const filter = @import("game/filter.zig");
pub const autoplay = @import("game/autoplay.zig");
pub const pegfit = @import("game/pegfit.zig");
pub const elite = @import("game/elite.zig");
pub const ranked = @import("game/ranked.zig");
pub const wmp_maker = @import("data/wmp_maker.zig");
pub const kwg_build = @import("data/kwg_build.zig");
pub const wmp_movegen = @import("movegen/wmp_movegen.zig");
pub const wordmap_gen = @import("movegen/wordmap_gen.zig");
pub const sim = @import("montecarlo/sim.zig");
pub const splits = @import("montecarlo/splits.zig");
pub const summary = @import("montecarlo/summary.zig");
pub const rollout_log = @import("montecarlo/rollout_log.zig");
pub const carry = @import("movegen/carry.zig");
pub const ml_features = @import("ml/features.zig");
pub const ml_evaluator = @import("ml/evaluator.zig");
pub const mlbot = @import("game/mlbot.zig");
pub const bai = @import("montecarlo/bai.zig");
pub const rit = @import("data/rit.zig");
pub const classic = @import("montecarlo/classic.zig");
pub const infer = @import("rangefinder/infer.zig");
pub const read_carry = @import("rangefinder/carry.zig");
pub const zobrist = @import("endgame/zobrist.zig");
pub const ttable = @import("endgame/ttable.zig");
pub const abdada = @import("endgame/abdada.zig");
pub const endgame = @import("endgame/endgame.zig");
pub const wordprune = @import("endgame/wordprune.zig");
pub const pathlists = @import("endgame/pathlists.zig");
pub const bestsmall = @import("movegen/bestsmall.zig");
pub const preendgame = @import("preendgame/peg.zig");
pub const practical = @import("preendgame/practical.zig");
pub const omgnums = @import("omgnums/omgnums.zig");
pub const census_lattice = @import("census/lattice.zig");
pub const census = @import("census/census.zig");
pub const census_gen = @import("census/gen.zig");

test {
    @import("std").testing.refAllDecls(@This());
    // The SIU commands' files (siu.zig re-exports what others use).
    _ = @import("atomic.zig");
    _ = @import("siu/engine.zig");
    _ = @import("siu/params.zig");
    _ = @import("siu/gen.zig");
    _ = @import("siu/sim.zig");
    _ = @import("siu/endgame.zig");
    _ = @import("siu/peg.zig");
    _ = @import("siu/infer.zig");
    _ = @import("siu/autoplay.zig");
    _ = @import("siu/results.zig");
    _ = @import("siu/testing.zig");
    _ = @import("decisions.zig");
    // Macondo's own answers, from when its Go engine was the reference.
    _ = @import("golden/golden.zig");
}
