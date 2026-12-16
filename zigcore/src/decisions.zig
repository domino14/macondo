//! DECISIONS.md states some of the engine's constants in its Numbers
//! tables; these tests fail when one changes without its row there.

const std = @import("std");
const sim = @import("montecarlo/sim.zig");
const autoplay = @import("siu/autoplay.zig");
const census = @import("census/census.zig");

const doc = @embedFile("DECISIONS.md");

/// That DECISIONS.md has the row "| `name` | value |".
fn expectRow(comptime name: []const u8, value: anytype) !void {
    var buf: [128]u8 = undefined;
    const row = try std.fmt.bufPrint(&buf, "| `{s}` | {d} |", .{ name, value });
    if (std.mem.indexOf(u8, doc, row) == null) {
        std.debug.print("DECISIONS.md has no row \"{s}\": update it with the constant\n", .{row});
        return error.TestExpectedEqual;
    }
}

test "DECISIONS.md states the sims' and bots' constants as they are" {
    try expectRow("leaf_max_bag", sim.leaf_max_bag);
    try expectRow("default_bai_spread_weight", sim.default_bai_spread_weight);
    try expectRow("bai_spread_scale", sim.bai_spread_scale);
    try expectRow("leaf_plies", sim.leaf_plies);
    try expectRow("leaf_default_margin", sim.leaf_default_margin);
    try expectRow("leaf_node_limit", sim.leaf_node_limit);
    try expectRow("leaf_enum_plies", sim.leaf_enum_plies);
    try expectRow("leaf_enum_default_close", sim.leaf_enum_default_close);
    try expectRow("enum_contention_z", sim.enum_contention_z);
    try expectRow("enum_first_round", sim.enum_first_round);
    try expectRow("enum_min_ranked", sim.enum_min_ranked);
    try expectRow("default_auto_ms", autoplay.default_auto_ms);
    try expectRow("superset_sum_pool_min", census.superset_sum_pool_min);
}
