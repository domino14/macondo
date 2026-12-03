//! The value net's input: Macondo's feature vectors (game/mlhelper.go,
//! mllayout.go, mlbytes.go), value for value. A candidate is seen in the
//! position right after it, from its mover's side: its tiles on the board
//! and off the rack, its score added, nothing drawn, and the opponent's
//! rack among the unseen tiles.
//!
//! With L letters (not counting the blank) a row is 3L+7 board planes of
//! 15 x 15:
//!
//!     0 .. L-1        a letter on the square, one plane per letter
//!     L               the tile there is a blank
//!     L+1 .. 2L       horizontal cross-sets, one plane per letter
//!     2L+1 .. 3L      vertical cross-sets
//!     3L+1 .. 3L+4    empty 2L, 3L, 2W, 3W squares
//!     3L+5, 3L+6      the candidate's squares, the opponent's last play's
//!
//! then 2L+20 scalars:
//!
//!     0 .. L          the mover's rack, tiles of each kind (blank first) / 7
//!     L+1 .. 2L+1     unseen tiles of each kind / unseen tiles
//!     2L+2 ..         the opponent's last move (score, tiles played,
//!                     exchanged), six power tiles unseen, the vowel and
//!                     consonant shares of the unseen tiles and of the
//!                     rack, turns since the opponent's last bingo, the
//!                     candidate's score and leave value, tiles unseen,
//!                     the mover's spread
//!
//! English (26 letters) is 85 planes and 72 scalars. Every plane holds 0
//! or 1, so the planes can be bytes (the served models' uint8 input) or
//! floats, the same features either way.

const std = @import("std");
const tiles = @import("../data/tiles.zig");
const board_mod = @import("../board/board.zig");
const move_mod = @import("../board/move.zig");
const position_mod = @import("../board/position.zig");
const cross_set = @import("../board/cross_set.zig");
const gomath = @import("../gocompat/gomath.zig");
const evaluator = @import("evaluator.zig");

const MachineLetter = tiles.MachineLetter;
const Position = position_mod.Position;
const Move = move_mod.Move;

/// The net's board: 15 x 15.
pub const dim = 15;
pub const plane_size = dim * dim;
const num_bonus_planes = 4;
const num_power_tiles = 6;

/// The tanh scale of the net's spread input and spread output.
pub const spread_scale: f32 = 130.0;

pub const Error = error{ UnsupportedBoard, UnsupportedDistribution };

/// Where each feature goes, for a letter distribution.
pub const Layout = struct {
    letters: usize,
    num_planes: usize,
    num_scalars: usize,
    /// num_planes * plane_size values.
    plane_len: usize,
    blank_plane: usize,
    hor_planes: usize,
    ver_planes: usize,
    bonus_planes: usize,
    history_planes: usize,
    history_scal: usize,
    power_scal: usize,
    vc_bag_scal: usize,
    vc_rack_scal: usize,
    addl_scal: usize,
    vowels: tiles.LetterSet,
    /// The blank, then five letters, each counted unseen over how many the
    /// bag starts with.
    power: [num_power_tiles]MachineLetter,
    power_count: [num_power_tiles]f32,

    /// English's power tiles; other alphabets take their five
    /// highest-scoring letters.
    const english_power = [_][]const u8{ "J", "Q", "S", "X", "Z" };

    pub fn init(ld: *const tiles.LetterDistribution) Error!Layout {
        const l: usize = ld.size - 1;
        if (l < num_power_tiles - 1 or l > tiles.max_alphabet_size) return error.UnsupportedDistribution;
        var lay: Layout = .{
            .letters = l,
            .num_planes = 3 * l + 7,
            .num_scalars = 2 * l + 20,
            .plane_len = (3 * l + 7) * plane_size,
            .blank_plane = l * plane_size,
            .hor_planes = (l + 1) * plane_size,
            .ver_planes = (2 * l + 1) * plane_size,
            .bonus_planes = (3 * l + 1) * plane_size,
            .history_planes = (3 * l + 5) * plane_size,
            .history_scal = 2 * (l + 1),
            .power_scal = 2 * (l + 1) + 3,
            .vc_bag_scal = 2 * (l + 1) + 3 + num_power_tiles,
            .vc_rack_scal = 2 * (l + 1) + 3 + num_power_tiles + 2,
            .addl_scal = 2 * (l + 1) + 3 + num_power_tiles + 4,
            .vowels = ld.vowels,
            .power = @splat(0),
            .power_count = @splat(0),
        };
        var power: [num_power_tiles - 1]MachineLetter = undefined;
        if (std.ascii.eqlIgnoreCase(ld.name, "english")) {
            for (english_power, 0..) |s, i| {
                var out: [1]MachineLetter = undefined;
                const n = ld.toMachineLetters(s, &out) catch return error.UnsupportedDistribution;
                if (n != 1) return error.UnsupportedDistribution;
                power[i] = out[0];
            }
        } else {
            // Highest score first, then alphabet order; keep five, in
            // alphabet order.
            var all: [tiles.max_alphabet_size]MachineLetter = undefined;
            for (0..l) |i| all[i] = @intCast(i + 1);
            std.sort.insertion(MachineLetter, all[0..l], ld, struct {
                fn higher(d: *const tiles.LetterDistribution, a: MachineLetter, b: MachineLetter) bool {
                    return d.scores[a] > d.scores[b];
                }
            }.higher);
            @memcpy(&power, all[0 .. num_power_tiles - 1]);
            std.mem.sort(MachineLetter, &power, {}, std.sort.asc(MachineLetter));
        }
        lay.power[0] = 0;
        @memcpy(lay.power[1..], &power);
        for (lay.power, 0..) |ml, i| {
            if (ld.counts[ml] == 0) return error.UnsupportedDistribution;
            lay.power_count[i] = @floatFromInt(ld.counts[ml]);
        }
        return lay;
    }

    pub fn rowLen(self: *const Layout) usize {
        return self.plane_len + self.num_scalars;
    }
};

/// What the features need of the game before the position: the
/// opponent's last move is the position's own (`last_move`).
pub const History = struct {
    /// The opponent's turns since their last bingo (all of them if none).
    opp_turns_since_bingo: u32 = 0,
};

/// scaled(x, center, scale) = tanh((x - center) / scale), in Go's float32
/// and float64 steps.
fn scaled(x: f32, center: f32, scale: f32) f32 {
    return @floatCast(gomath.tanh(@as(f64, (x - center) / scale)));
}

/// Writes the features of candidate `m` in `pos` (player 0 to move) into
/// `planes` (lay.plane_len values, u8 or f32) and `scalars`
/// (lay.num_scalars). `leave_value` is the candidate's leave's value.
/// `scratch` holds the board after the play.
pub fn build(
    comptime T: type,
    lay: *const Layout,
    pos: *const Position,
    m: *const Move,
    leave_value: f64,
    hist: History,
    scratch: *board_mod.Board,
    planes: []T,
    scalars: []f32,
) Error!void {
    if (pos.board.dim != dim) return error.UnsupportedBoard;
    std.debug.assert(planes.len == lay.plane_len and scalars.len == lay.num_scalars);
    @memset(planes, 0);
    @memset(scalars, 0);

    // The board after the play, its cross-sets brought up to date.
    scratch.* = pos.board;
    scratch.journal = null;
    if (m.kind == .play) {
        const was_empty = scratch.tiles_played == 0;
        const dr: usize = @intFromBool(m.vertical);
        const dc: usize = 1 - dr;
        for (m.tileSlice(), 0..) |ml, i| {
            if (ml != 0) scratch.setLetter(m.row + dr * i, m.col + dc * i, ml);
        }
        scratch.tiles_played += m.tiles_played;
        cross_set.updateForPlay(scratch, m, pos.lexicon.kwg, pos.dist, was_empty, null);
    }
    const b = scratch;
    const one: T = 1;
    for (0..dim) |r| {
        for (0..dim) |c| {
            const idx = r * dim + c;
            const tile = b.getLetter(r, c);
            if (tile != 0) {
                if (tiles.isBlanked(tile)) planes[lay.blank_plane + idx] = one;
                const ll: usize = tiles.unblank(tile) - 1;
                if (ll >= lay.letters) return error.UnsupportedDistribution;
                planes[ll * plane_size + idx] = one;
            } else {
                const bonus = b.bonuses[r * b.dim + c];
                const k: ?usize = switch (bonus) {
                    '\'' => 0,
                    '"' => 1,
                    '-' => 2,
                    '=' => 3,
                    else => null,
                };
                if (k) |kk| planes[lay.bonus_planes + kk * plane_size + idx] = one;
            }
            const hc = b.crossSet(r, c, .horizontal);
            const vc = b.crossSet(r, c, .vertical);
            for (0..lay.letters) |t| {
                const bit = @as(board_mod.CrossSet, 1) << @intCast(t + 1);
                if (hc & bit != 0) planes[lay.hor_planes + t * plane_size + idx] = one;
                if (vc & bit != 0) planes[lay.ver_planes + t * plane_size + idx] = one;
            }
        }
    }
    markMove(T, planes[lay.history_planes..][0..plane_size], m);
    if (pos.last_move) |lm| markMove(T, planes[lay.history_planes + plane_size ..][0..plane_size], &lm.move);

    // Scalars. The rack is the leave; the unseen tiles are the bag with
    // the opponent's rack, less nothing the mover threw in (an exchange's
    // tiles are seen as drawn from, not yet in, the bag).
    const rack = m.leave(&pos.racks[0]);
    const unseen = pos.unseenRack(0);
    const tr: i32 = unseen.num_tiles;
    for (0..lay.letters + 1) |i| {
        scalars[i] = @as(f32, @floatFromInt(rack.counts[i])) / 7;
        if (tr > 0) scalars[lay.letters + 1 + i] = @as(f32, @floatFromInt(unseen.counts[i])) / @as(f32, @floatFromInt(tr));
    }
    for (lay.power, 0..) |ml, k| {
        scalars[lay.power_scal + k] = @as(f32, @floatFromInt(unseen.counts[ml])) / lay.power_count[k];
    }
    if (pos.last_move) |lm| {
        scalars[lay.history_scal] = scaled(@floatFromInt(lm.score), 45.0, 40.0);
        const n: f32 = @floatFromInt(lm.move.tiles_played);
        switch (lm.move.kind) {
            .play => scalars[lay.history_scal + 1] = n / 7.0,
            .exchange => scalars[lay.history_scal + 2] = n / 7.0,
            .pass => {},
        }
    }
    var vowels_bag: u8 = 0;
    var vowels_rack: i32 = 0;
    for (1..lay.letters + 1) |ml| {
        if (lay.vowels & (@as(tiles.LetterSet, 1) << @intCast(ml)) != 0) {
            vowels_bag +%= unseen.counts[ml];
            vowels_rack += rack.counts[ml];
        }
    }
    if (tr > 0) {
        scalars[lay.vc_bag_scal] = @as(f32, @floatFromInt(vowels_bag)) / @as(f32, @floatFromInt(tr));
        scalars[lay.vc_bag_scal + 1] = @as(f32, @floatFromInt(tr - vowels_bag)) / @as(f32, @floatFromInt(tr));
    }
    if (rack.num_tiles > 0) {
        const nt: i32 = rack.num_tiles;
        scalars[lay.vc_rack_scal] = @as(f32, @floatFromInt(vowels_rack)) / @as(f32, @floatFromInt(nt));
        scalars[lay.vc_rack_scal + 1] = @as(f32, @floatFromInt(nt - vowels_rack)) / @as(f32, @floatFromInt(nt));
    }
    const score: i32 = if (m.kind == .play) m.score else 0;
    const a = scalars[lay.addl_scal..];
    a[0] = @as(f32, @floatFromInt(hist.opp_turns_since_bingo)) / 25.0;
    a[1] = scaled(@floatFromInt(score), 45.0, 40.0);
    a[2] = scaled(@floatCast(leave_value), 10, 20);
    a[3] = @as(f32, @floatFromInt(tr)) / 100.0;
    a[4] = scaled(@floatFromInt(pos.scores[0] + score - pos.scores[1]), 0, spread_scale);
}

/// Room for a batch of candidates' features, as the model takes the board
/// planes (bytes or floats), and the board each is built on.
pub const Batch = struct {
    bytes: bool,
    planes_u8: []u8 = &.{},
    planes_f32: []f32 = &.{},
    scalars: []f32,
    scratch: *board_mod.Board,

    pub fn init(gpa: std.mem.Allocator, lay: *const Layout, bytes: bool, n: usize) std.mem.Allocator.Error!Batch {
        const scalars = try gpa.alloc(f32, n * lay.num_scalars);
        errdefer gpa.free(scalars);
        const scratch = try gpa.create(board_mod.Board);
        errdefer gpa.destroy(scratch);
        var b: Batch = .{ .bytes = bytes, .scalars = scalars, .scratch = scratch };
        if (bytes) b.planes_u8 = try gpa.alloc(u8, n * lay.plane_len) else b.planes_f32 = try gpa.alloc(f32, n * lay.plane_len);
        return b;
    }

    pub fn deinit(self: *Batch, gpa: std.mem.Allocator) void {
        gpa.free(self.planes_u8);
        gpa.free(self.planes_f32);
        gpa.free(self.scalars);
        gpa.destroy(self.scratch);
    }

    /// Builds candidate i's features.
    pub fn set(self: *Batch, lay: *const Layout, pos: *const Position, m: *const Move, leave_value: f64, hist: History, i: usize) Error!void {
        const sc = self.scalars[i * lay.num_scalars ..][0..lay.num_scalars];
        if (self.bytes) {
            try build(u8, lay, pos, m, leave_value, hist, self.scratch, self.planes_u8[i * lay.plane_len ..][0..lay.plane_len], sc);
        } else {
            try build(f32, lay, pos, m, leave_value, hist, self.scratch, self.planes_f32[i * lay.plane_len ..][0..lay.plane_len], sc);
        }
    }

    /// The first n candidates, as the evaluator takes them.
    pub fn view(self: *const Batch, lay: *const Layout, n: usize) evaluator.Batch {
        return .{
            .n = n,
            .planes_u8 = if (self.bytes) self.planes_u8[0 .. n * lay.plane_len] else &.{},
            .planes_f32 = if (self.bytes) &.{} else self.planes_f32[0 .. n * lay.plane_len],
            .scalars = self.scalars[0 .. n * lay.num_scalars],
        };
    }
};

/// Sets the squares where play m put tiles in `plane`.
fn markMove(comptime T: type, plane: []T, m: *const Move) void {
    if (m.kind != .play) return;
    const dr: usize = @intFromBool(m.vertical);
    const dc: usize = 1 - dr;
    for (m.tileSlice(), 0..) |ml, i| {
        const r = m.row + dr * i;
        const c = m.col + dc * i;
        if (ml != 0 and r < dim and c < dim) plane[r * dim + c] = 1;
    }
}

const testing = std.testing;

test "English's layout is the shipped models'" {
    const testdata = @import("../testing/testdata.zig");
    var store = testdata.store();
    defer store.deinit();
    const ld = store.distribution(testdata.data_path, "english") catch return error.SkipZigTest;
    const lay = try Layout.init(ld);
    try testing.expectEqual(26, lay.letters);
    try testing.expectEqual(85, lay.num_planes);
    try testing.expectEqual(72, lay.num_scalars);
    try testing.expectEqual(85 * 225 + 72, lay.rowLen());
    // The blank, J, Q, S, X, Z.
    try testing.expectEqualSlices(MachineLetter, &.{ 0, 10, 17, 19, 24, 26 }, &lay.power);
    try testing.expectEqualSlices(f32, &.{ 2, 1, 1, 4, 1, 1 }, &lay.power_count);
}
