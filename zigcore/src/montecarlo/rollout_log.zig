//! A sim's rollout log: Macondo's YAML records (montecarlo.LogIteration),
//! written as Go's yaml.v3 writes them, so that the tools reading Go's log
//! (montecarlo/stats, the notebooks) read this one. A plain sim writes a
//! record per iteration with every play rolled out in it; a best-arm sim a
//! record per sample, with its one play.
//!
//!     - iteration: 3
//!       plays:
//!         - play: ' 8D ZA'
//!           leave: "NO"
//!           rack: ANOZ
//!           pts: 22
//!           win: 0.5
//!           plies: [{play: ' H8 (A)Y', leave: "", rack: "Y", pts: 5, left: -3.25}]
//!       thread: 0
//!       inferred_rack: AEI
//!
//! Fields that are 0, false or empty are left out (`omitempty`), but for
//! `pts`, `iteration` and `thread`. Where the log goes is the caller's:
//! the engine core writes the records through `Log.writeFn`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const tiles = @import("../data/tiles.zig");
const MachineLetter = tiles.MachineLetter;
const summary_mod = @import("summary.zig");
const Played = summary_mod.Played;

/// Where a sim's records go. Records are written whole, one at a time
/// (`mutex`); a failed write stops the log.
pub const Log = struct {
    ctx: *anyopaque,
    writeFn: *const fn (ctx: *anyopaque, bytes: []const u8) anyerror!void,
    ld: *const tiles.LetterDistribution,
    mutex: std.Io.Mutex = .init,
    failed: bool = false,

    pub fn write(self: *Log, io: ?std.Io, bytes: []const u8) void {
        if (io) |x| self.mutex.lockUncancelable(x);
        defer if (io) |x| self.mutex.unlock(x);
        if (self.failed) return;
        self.writeFn(self.ctx, bytes) catch {
            self.failed = true;
        };
    }

    /// Stops the log: a record could not be made.
    pub fn fail(self: *Log, io: ?std.Io) void {
        if (io) |x| self.mutex.lockUncancelable(x);
        defer if (io) |x| self.mutex.unlock(x);
        self.failed = true;
    }
};

/// A move of a rollout as the log has it: LogPlay.
pub const Ply = struct {
    played: Played,
    score: i32,
    /// The rack it was made from, and what it kept.
    rack: tiles.Rack,
    leave: tiles.Rack,
    /// The value of what it kept, on the rollout's last two plies (else 0).
    leftover: f64 = 0,
    bingo: bool = false,
};

/// `- iteration: <n>` and `plays:`, then the plays (writePlay), then
/// `writeEnd`. With no plays, `plays: []`.
pub fn writeStart(w: *std.Io.Writer, iteration: u64, any_plays: bool) std.Io.Writer.Error!void {
    try w.print("- iteration: {d}\n", .{iteration});
    try w.writeAll(if (any_plays) "  plays:\n" else "  plays: []\n");
}

/// The rest of a record: its thread, and the opponent's rack dealt from
/// what was known or inferred of it (none when nothing was).
pub fn writeEnd(w: *std.Io.Writer, ld: *const tiles.LetterDistribution, thread: usize, inferred: []const MachineLetter) std.Io.Writer.Error!void {
    try w.print("  thread: {d}\n", .{thread});
    if (inferred.len > 0) {
        var buf: [64]u8 = undefined;
        var b: std.Io.Writer = .fixed(&buf);
        for (inferred) |ml| try b.writeAll(ld.letter(ml, false));
        try w.writeAll("  inferred_rack: ");
        try writeString(w, b.buffered(), false);
        try w.writeByte('\n');
    }
}

/// A play of the record: the play rolled out, the rollout's plies after
/// it, and the rollout's win.
pub fn writePlay(w: *std.Io.Writer, ld: *const tiles.LetterDistribution, play: *const Ply, plies: []const Ply, win: f64) std.Io.Writer.Error!void {
    try w.writeAll("    - play: ");
    try writeField(w, ld, play, .description, false);
    try w.writeAll("\n      leave: ");
    try writeField(w, ld, play, .leave, false);
    try w.writeAll("\n      rack: ");
    try writeField(w, ld, play, .rack, false);
    try w.print("\n      pts: {d}\n", .{play.score});
    if (play.leftover != 0) {
        try w.writeAll("      left: ");
        try writeFloat(w, play.leftover);
        try w.writeByte('\n');
    }
    if (win != 0) {
        try w.writeAll("      win: ");
        try writeFloat(w, win);
        try w.writeByte('\n');
    }
    if (plies.len > 0) {
        try w.writeAll("      plies: [");
        for (plies, 0..) |*p, i| {
            if (i > 0) try w.writeAll(", ");
            try w.writeAll("{play: ");
            try writeField(w, ld, p, .description, true);
            try w.writeAll(", leave: ");
            try writeField(w, ld, p, .leave, true);
            try w.writeAll(", rack: ");
            try writeField(w, ld, p, .rack, true);
            try w.print(", pts: {d}", .{p.score});
            if (p.leftover != 0) {
                try w.writeAll(", left: ");
                try writeFloat(w, p.leftover);
            }
            if (p.bingo) try w.writeAll(", bingo: true");
            try w.writeByte('}');
        }
        try w.writeAll("]\n");
    }
    if (play.bingo) try w.writeAll("      bingo: true\n");
}

const Field = enum { description, leave, rack };

fn writeField(w: *std.Io.Writer, ld: *const tiles.LetterDistribution, p: *const Ply, field: Field, flow: bool) std.Io.Writer.Error!void {
    var buf: [256]u8 = undefined;
    var b: std.Io.Writer = .fixed(&buf);
    switch (field) {
        .description => try writeDescription(&b, ld, &p.played),
        .leave => try writeRack(&b, ld, &p.leave),
        .rack => try writeRack(&b, ld, &p.rack),
    }
    try writeString(w, b.buffered(), flow);
}

/// A rack's tiles in letter order, the blank first (`?`).
fn writeRack(w: *std.Io.Writer, ld: *const tiles.LetterDistribution, r: *const tiles.Rack) std.Io.Writer.Error!void {
    for (0..ld.size) |i| {
        for (0..r.counts[i]) |_| try w.writeAll(ld.letter(@intCast(i), false));
    }
}

/// Go's MoveDescriptionWithPlaythrough: the coordinates right-aligned in
/// three columns (`%3v`), then the tiles, those played through in
/// parentheses; `(Pass)`, `(exch <tiles>)`.
pub fn writeDescription(w: *std.Io.Writer, ld: *const tiles.LetterDistribution, p: *const Played) std.Io.Writer.Error!void {
    switch (p.kind) {
        .pass => return w.writeAll("(Pass)"),
        .exchange => {
            try w.writeAll("(exch ");
            for (p.tiles[0..p.len]) |ml| try w.writeAll(ld.letter(ml, false));
            return w.writeByte(')');
        },
        .play => {},
    }
    var coords: [8]u8 = undefined;
    const c = if (p.vertical)
        std.fmt.bufPrint(&coords, "{c}{d}", .{ 'A' + p.col, @as(u32, p.row) + 1 }) catch unreachable
    else
        std.fmt.bufPrint(&coords, "{d}{c}", .{ @as(u32, p.row) + 1, 'A' + p.col }) catch unreachable;
    for (c.len..3) |_| try w.writeByte(' ');
    try w.writeAll(c);
    try w.writeByte(' ');
    var through = false;
    for (p.tiles[0..p.len], 0..) |ml, i| {
        const t = (p.through >> @intCast(i)) & 1 == 1;
        if (t and !through) try w.writeByte('(');
        if (!t and through) try w.writeByte(')');
        through = t;
        try w.writeAll(ld.letter(ml, true));
    }
    if (through) try w.writeByte(')');
}

/// A string as yaml.v3 writes it: plain where libyaml's emitter allows
/// (in a flow collection, `flow`), else single-quoted; double-quoted where
/// plain it would read as something other than a string (a boolean, null,
/// a number), as yaml.v3 decides.
pub fn writeString(w: *std.Io.Writer, s: []const u8, flow: bool) std.Io.Writer.Error!void {
    if (readsAsOther(s)) return writeDoubleQuoted(w, s);
    const a = analyze(s);
    const plain = if (flow) a.flow_plain else a.block_plain;
    if (plain) return w.writeAll(s);
    if (!a.single_quoted) return writeDoubleQuoted(w, s);
    try w.writeByte('\'');
    for (s) |ch| {
        if (ch == '\'') try w.writeByte('\'');
        try w.writeByte(ch);
    }
    try w.writeByte('\'');
}

fn writeDoubleQuoted(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    try w.writeByte('"');
    for (s) |ch| {
        switch (ch) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\t' => try w.writeAll("\\t"),
            else => if (ch < 0x20 or ch == 0x7f) try w.print("\\x{X:0>2}", .{ch}) else try w.writeByte(ch),
        }
    }
    try w.writeByte('"');
}

const Analysis = struct { flow_plain: bool, block_plain: bool, single_quoted: bool };

fn isBlank(ch: u8) bool {
    return ch == ' ' or ch == '\t';
}

/// libyaml's yaml_emitter_analyze_scalar, for one-line strings: which
/// styles a string may be written in.
fn analyze(s: []const u8) Analysis {
    if (s.len == 0) return .{ .flow_plain = false, .block_plain = true, .single_quoted = true };
    var flow_indicators = false;
    var block_indicators = false;
    var special = false;
    if (std.mem.startsWith(u8, s, "---") or std.mem.startsWith(u8, s, "...")) {
        flow_indicators = true;
        block_indicators = true;
    }
    var preceded_by_whitespace = true;
    for (s, 0..) |ch, i| {
        const followed_by_whitespace = i + 1 >= s.len or isBlank(s[i + 1]);
        if (i == 0) {
            switch (ch) {
                '#', ',', '[', ']', '{', '}', '&', '*', '!', '|', '>', '\'', '"', '%', '@', '`' => {
                    flow_indicators = true;
                    block_indicators = true;
                },
                '?', ':' => {
                    flow_indicators = true;
                    if (followed_by_whitespace) block_indicators = true;
                },
                '-' => if (followed_by_whitespace) {
                    flow_indicators = true;
                    block_indicators = true;
                },
                else => {},
            }
        } else {
            switch (ch) {
                ',', '?', '[', ']', '{', '}' => flow_indicators = true,
                ':' => {
                    flow_indicators = true;
                    if (followed_by_whitespace) block_indicators = true;
                },
                '#' => if (preceded_by_whitespace) {
                    flow_indicators = true;
                    block_indicators = true;
                },
                else => {},
            }
        }
        // Printable: tab, ASCII from space, and (as yaml.v3 emits
        // Unicode) anything past ASCII but DEL.
        if (!(ch == '\t' or (ch >= 0x20 and ch != 0x7f))) special = true;
        preceded_by_whitespace = isBlank(ch);
    }
    const leading_space = isBlank(s[0]);
    const trailing_space = isBlank(s[s.len - 1]);
    var a: Analysis = .{ .flow_plain = true, .block_plain = true, .single_quoted = true };
    if (leading_space or trailing_space) {
        a.flow_plain = false;
        a.block_plain = false;
    }
    if (special) a = .{ .flow_plain = false, .block_plain = false, .single_quoted = false };
    if (flow_indicators) a.flow_plain = false;
    if (block_indicators) a.block_plain = false;
    return a;
}

/// Whether yaml.v3 would read `s`, plain, as other than a string, and so
/// writes it double-quoted: null, a boolean (YAML 1.1's too: `y`, `NO`,
/// `on`...), an integer or float (sexagesimal ones too).
pub fn readsAsOther(s: []const u8) bool {
    const words = [_][]const u8{
        "",      "~",     "null",  "Null", "NULL", "true", "True", "TRUE", "false", "False", "FALSE",
        "y",     "Y",     "yes",   "Yes",  "YES",  "n",    "N",    "no",   "No",    "NO",    "on",
        "On",    "ON",    "off",   "Off",  "OFF",  ".inf", ".Inf", ".INF", "+.inf", "+.Inf", "+.INF",
        "-.inf", "-.Inf", "-.INF", ".nan", ".NaN", ".NAN",
    };
    for (words) |word| {
        if (std.mem.eql(u8, s, word)) return true;
    }
    if (s.len == 0) return true;
    switch (s[0]) {
        '+', '-', '.', '0'...'9' => {},
        else => return false,
    }
    return isInt(s) or isFloat(s) or isSexagesimal(s);
}

/// An integer as yaml.v3 resolves one: an optional sign, then digits and
/// underscores, or 0b, 0o or 0x and the digits of that base.
fn isInt(s_in: []const u8) bool {
    var s = s_in;
    if (s.len > 0 and (s[0] == '+' or s[0] == '-')) s = s[1..];
    if (s.len == 0) return false;
    var base: u8 = 10;
    if (s.len > 2 and s[0] == '0' and (s[1] == 'b' or s[1] == 'o' or s[1] == 'x')) {
        base = switch (s[1]) {
            'b' => 2,
            'o' => 8,
            else => 16,
        };
        s = s[2..];
    }
    var digits: usize = 0;
    for (s) |ch| {
        if (ch == '_') continue;
        const d = std.fmt.charToDigit(ch, base) catch return false;
        _ = d;
        digits += 1;
    }
    return digits > 0;
}

/// `[-+]?(\.[0-9]+|[0-9]+(\.[0-9]*)?)([eE][-+]?[0-9]+)?`, underscores
/// among the digits allowed.
fn isFloat(s_in: []const u8) bool {
    var s = s_in;
    if (s.len > 0 and (s[0] == '+' or s[0] == '-')) s = s[1..];
    var i: usize = 0;
    var int_digits: usize = 0;
    while (i < s.len and (std.ascii.isDigit(s[i]) or s[i] == '_')) : (i += 1) int_digits += 1;
    var frac_digits: usize = 0;
    if (i < s.len and s[i] == '.') {
        i += 1;
        while (i < s.len and (std.ascii.isDigit(s[i]) or s[i] == '_')) : (i += 1) frac_digits += 1;
    }
    if (int_digits == 0 and frac_digits == 0) return false;
    if (i < s.len and (s[i] == 'e' or s[i] == 'E')) {
        i += 1;
        if (i < s.len and (s[i] == '+' or s[i] == '-')) i += 1;
        var exp_digits: usize = 0;
        while (i < s.len and std.ascii.isDigit(s[i])) : (i += 1) exp_digits += 1;
        if (exp_digits == 0) return false;
    }
    return i == s.len;
}

/// `[-+]?[0-9][0-9_]*(:[0-5]?[0-9])+(\.[0-9_]*)?` (YAML 1.1's base 60).
fn isSexagesimal(s_in: []const u8) bool {
    var s = s_in;
    if (s.len > 0 and (s[0] == '+' or s[0] == '-')) s = s[1..];
    if (s.len == 0 or !std.ascii.isDigit(s[0])) return false;
    var i: usize = 1;
    while (i < s.len and (std.ascii.isDigit(s[i]) or s[i] == '_')) : (i += 1) {}
    var groups: usize = 0;
    while (i < s.len and s[i] == ':') {
        i += 1;
        const start = i;
        while (i < s.len and std.ascii.isDigit(s[i]) and i - start < 2) : (i += 1) {}
        const n = i - start;
        if (n == 0 or (n == 2 and s[start] > '5')) return false;
        groups += 1;
    }
    if (groups == 0) return false;
    if (i < s.len and s[i] == '.') {
        i += 1;
        while (i < s.len and (std.ascii.isDigit(s[i]) or s[i] == '_')) : (i += 1) {}
    }
    return i == s.len;
}

/// A float as yaml.v3 writes one: Go's strconv.FormatFloat(f, 'g', -1, 64),
/// the shortest digits that read back, with an exponent (`1e+06`, at least
/// two digits) from 10^6 up or below 10^-4.
pub fn writeFloat(w: *std.Io.Writer, f: f64) std.Io.Writer.Error!void {
    if (std.math.isNan(f)) return w.writeAll(".nan");
    if (std.math.isInf(f)) return w.writeAll(if (f > 0) ".inf" else "-.inf");
    var buf: [64]u8 = undefined;
    const sci = std.fmt.bufPrint(&buf, "{e}", .{f}) catch unreachable;
    var rest = sci;
    const negative = rest[0] == '-';
    if (negative) rest = rest[1..];
    const e_at = std.mem.indexOfScalar(u8, rest, 'e').?;
    var digits_buf: [32]u8 = undefined;
    var nd: usize = 0;
    for (rest[0..e_at]) |ch| {
        if (ch == '.') continue;
        digits_buf[nd] = ch;
        nd += 1;
    }
    // Trailing zeros aren't among the shortest digits (but a lone 0).
    while (nd > 1 and digits_buf[nd - 1] == '0') nd -= 1;
    const digits = digits_buf[0..nd];
    const exp = std.fmt.parseInt(i32, rest[e_at + 1 ..], 10) catch unreachable;
    if (negative) try w.writeByte('-');
    if (digits.len == 1 and digits[0] == '0') return w.writeByte('0');
    if (exp < -4 or exp >= 6) {
        try w.writeByte(digits[0]);
        if (digits.len > 1) {
            try w.writeByte('.');
            try w.writeAll(digits[1..]);
        }
        const mag: u32 = @abs(exp);
        return w.print("e{c}{d:0>2}", .{ @as(u8, if (exp < 0) '-' else '+'), mag });
    }
    // Digits before the point: exp + 1.
    const dp = exp + 1;
    if (dp <= 0) {
        try w.writeAll("0.");
        for (0..@intCast(-dp)) |_| try w.writeByte('0');
        return w.writeAll(digits);
    }
    const p: usize = @intCast(dp);
    if (p >= digits.len) {
        try w.writeAll(digits);
        for (digits.len..p) |_| try w.writeByte('0');
        return;
    }
    try w.writeAll(digits[0..p]);
    try w.writeByte('.');
    try w.writeAll(digits[p..]);
}

// Tests ----------------------------------------------------------------------

const testing = std.testing;

fn expectString(want: []const u8, s: []const u8, flow: bool) !void {
    var buf: [128]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try writeString(&w, s, flow);
    testing.expectEqualStrings(want, w.buffered()) catch |err| {
        std.debug.print("string {s} (flow {})\n", .{ s, flow });
        return err;
    };
}

test "strings as yaml.v3 writes them" {
    // Go's output for each (see the rollout log cross-check for the rest).
    const block = [_][2][]const u8{
        .{ "NO", "\"NO\"" },     .{ "", "\"\"" },         .{ "ANOZ", "ANOZ" },     .{ " 8D ZA", "' 8D ZA'" },
        .{ "(Pass)", "(Pass)" }, .{ "TRUE", "\"TRUE\"" }, .{ "~", "\"~\"" },       .{ "yes", "\"yes\"" },
        .{ "Yes", "\"Yes\"" },   .{ "n", "\"n\"" },       .{ "NULL", "\"NULL\"" }, .{ "-", "'-'" },
        .{ "?", "'?'" },         .{ "?A", "?A" },         .{ ".5", "\".5\"" },     .{ "1e3", "\"1e3\"" },
        .{ "0x1", "\"0x1\"" },   .{ "a: b", "'a: b'" },   .{ "@A", "'@A'" },       .{ "%", "'%'" },
        .{ "*", "'*'" },         .{ "&", "'&'" },         .{ "!", "'!'" },         .{ "|", "'|'" },
        .{ ">", "'>'" },         .{ "'", "''''" },        .{ "\"", "'\"'" },       .{ "[A", "'[A'" },
        .{ "{A", "'{A'" },       .{ "#", "'#'" },         .{ "A#", "A#" },         .{ "A #", "'A #'" },
        .{ ": ", "': '" },       .{ ",A", "',A'" },       .{ "`", "'`'" },         .{ "=", "=" },
        .{ "<<", "<<" },         .{ "inf", "inf" },       .{ ".inf", "\".inf\"" }, .{ "NaN", "NaN" },
        .{ ".nan", "\".nan\"" }, .{ "0o7", "\"0o7\"" },   .{ "1_0", "\"1_0\"" },   .{ "+1", "\"+1\"" },
        .{ "10J ON", "10J ON" }, .{ "1:20", "\"1:20\"" },
    };
    for (block) |c| try expectString(c[1], c[0], false);
    const flow = [_][2][]const u8{
        .{ "H8 (A)Y", "H8 (A)Y" },       .{ "", "\"\"" },       .{ "Y", "\"Y\"" },     .{ "(Pass)", "(Pass)" },
        .{ "(exch ?E)", "'(exch ?E)'" }, .{ "?EON", "'?EON'" }, .{ "ONOFF", "ONOFF" }, .{ "#", "'#'" },
        .{ "1A A", "1A A" },
    };
    for (flow) |c| try expectString(c[1], c[0], true);
}

test "floats as Go's %g writes them" {
    // (At run time: Zig adds float literals exactly.)
    var tenth: f64 = 0.1;
    _ = &tenth;
    const cases = [_]struct { f64, []const u8 }{
        .{ 0.5, "0.5" },                         .{ 1, "1" },                             .{ 0, "0" },                          .{ 1e-07, "1e-07" },
        .{ 1e21, "1e+21" },                      .{ 123456789.125, "1.23456789125e+08" }, .{ 1.0 / 3.0, "0.3333333333333333" }, .{ 2.5e-5, "2.5e-05" },
        .{ 100, "100" },                         .{ 1e20, "1e+20" },                      .{ 1e6, "1e+06" },                    .{ -3.25, "-3.25" },
        .{ tenth + 0.2, "0.30000000000000004" }, .{ 123456, "123456" },                   .{ 0.0001, "0.0001" },                .{ 12.5, "12.5" },
        .{ -0.75, "-0.75" },
    };
    for (cases) |c| {
        var buf: [64]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        try writeFloat(&w, c[0]);
        testing.expectEqualStrings(c[1], w.buffered()) catch |err| {
            std.debug.print("float {e}\n", .{c[0]});
            return err;
        };
    }
}
