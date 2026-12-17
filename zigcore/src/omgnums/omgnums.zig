//! OMGNums: equations on a Scrabble-shaped board (omgnums/RULES.md,
//! omgnums/DESIGN.md). Self-contained until the variant joins the engine.

pub const tiles = @import("tiles.zig");
pub const layout = @import("layout.zig");
pub const equation = @import("equation.zig");
pub const refgen = @import("refgen.zig");
pub const move = @import("move.zig");
pub const parse = @import("parse.zig");
pub const movegen = @import("movegen.zig");
pub const leave = @import("leave.zig");
pub const autoplay = @import("autoplay.zig");
pub const census = @import("census.zig");
pub const fit = @import("fit.zig");
pub const klv = @import("klv.zig");
pub const engine = @import("engine.zig");

test {
    @import("std").testing.refAllDecls(@This());
}
