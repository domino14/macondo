//! SIU command handling (the protocol: open-protocols' siu/siu.md; this
//! engine's dialect: zigcore/SIU.md). The engine takes one input line at a
//! time and writes its response lines to the writer it is given; it never
//! reads or writes anything else, so every adapter (stdio, WASM, sockets)
//! drives it the same way.
//!
//! The code is in siu/, a file per command family: engine.zig (the Engine,
//! its options and the commands it handles itself), params.zig (what the
//! commands share), gen.zig, sim.zig, endgame.zig, peg.zig, infer.zig,
//! autoplay.zig, results.zig, and testing.zig (the tests' engine).

const engine = @import("siu/engine.zig");
const params = @import("siu/params.zig");

pub const engine_name = engine.engine_name;
pub const engine_author = engine.engine_author;
pub const protocol_version = engine.protocol_version;
pub const Options = engine.Options;
pub const Status = engine.Status;
pub const Engine = engine.Engine;
pub const Ranked = params.Ranked;
pub const rankedMoves = params.rankedMoves;
pub const infoShapeProblem = @import("siu/testing.zig").infoShapeProblem;
