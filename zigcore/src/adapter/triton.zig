//! The value net on a Triton server, over its HTTP protocol (KServe v2)
//! with the tensors as binary data: the board planes as Triton's model
//! takes them (bytes or floats), the scalars as floats, the answers back
//! as floats. Requests can be gzipped, for a server across a slow link.
//! Plain HTTP only: a remote server is reached through a tunnel.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const http = std.http;
const flate = std.compress.flate;
const macondo = @import("macondo");
const evaluator = macondo.ml_evaluator;

/// The longest answer read: the outputs' header and their floats.
const max_response = 1 << 24;

const Model = struct {
    triton: *Triton,
    /// The model's infer URL.
    infer_url: []u8,
    gzip: bool,
    /// The outputs asked for: the model's heads, as a JSON list.
    outputs_json: [256]u8 = undefined,
    outputs_len: usize = 0,
    ev: evaluator.Evaluator,
};

/// The Triton backend: an HTTP client, and the models opened, by server,
/// name, version and compression.
pub const Triton = struct {
    gpa: std.mem.Allocator,
    io: Io,
    mutex: Io.Mutex = .init,
    client: http.Client,
    models: std.StringHashMapUnmanaged(*Model) = .empty,
    /// Why the last open (or evaluation) failed, for the engine's message.
    last_error: [256]u8 = undefined,
    last_error_len: usize = 0,

    pub fn init(gpa: std.mem.Allocator, io: Io) Triton {
        return .{ .gpa = gpa, .io = io, .client = .{ .allocator = gpa, .io = io } };
    }

    pub fn deinit(self: *Triton) void {
        var it = self.models.iterator();
        while (it.next()) |e| {
            self.gpa.free(e.value_ptr.*.infer_url);
            self.gpa.destroy(e.value_ptr.*);
            self.gpa.free(e.key_ptr.*);
        }
        self.models.deinit(self.gpa);
        self.client.deinit();
    }

    pub fn backend(self: *Triton) evaluator.Backend {
        return .{ .ctx = self, .name = "triton", .openFn = open, .lastErrorFn = lastErrorOf };
    }

    /// Why the last open failed.
    pub fn lastError(self: *const Triton) []const u8 {
        return self.last_error[0..self.last_error_len];
    }

    fn lastErrorOf(ctx: *anyopaque) []const u8 {
        const self: *Triton = @ptrCast(@alignCast(ctx));
        return self.lastError();
    }

    fn setError(self: *Triton, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.last_error, fmt, args) catch self.last_error[0..];
        self.last_error_len = s.len;
    }

    fn open(ctx: *anyopaque, ref: evaluator.ModelRef) evaluator.Error!*const evaluator.Evaluator {
        const self: *Triton = @ptrCast(@alignCast(ctx));
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (builtin.cpu.arch.endian() != .little) {
            self.setError("Triton's binary tensors are little-endian", .{});
            return error.Unavailable;
        }
        const base = serverBase(self.gpa, ref.triton_url) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.NotHttp => {
                self.setError("{s}: not an http:// address", .{ref.triton_url});
                return error.Unavailable;
            },
        };
        defer self.gpa.free(base);
        const key = std.fmt.allocPrint(self.gpa, "{s}\x00{s}\x00{s}\x00{}", .{ base, ref.name, ref.version, ref.triton_gzip }) catch return error.OutOfMemory;
        if (self.models.get(key)) |m| {
            self.gpa.free(key);
            return &m.ev;
        }
        errdefer self.gpa.free(key);
        const model_url = (if (ref.version.len > 0)
            std.fmt.allocPrint(self.gpa, "{s}/v2/models/{s}/versions/{s}", .{ base, ref.name, ref.version })
        else
            std.fmt.allocPrint(self.gpa, "{s}/v2/models/{s}", .{ base, ref.name })) catch return error.OutOfMemory;
        defer self.gpa.free(model_url);
        const m = try self.gpa.create(Model);
        errdefer self.gpa.destroy(m);
        m.* = .{ .triton = self, .infer_url = undefined, .gzip = ref.triton_gzip, .ev = undefined };
        try self.readMetadata(m, model_url);
        m.infer_url = std.fmt.allocPrint(self.gpa, "{s}/infer", .{model_url}) catch return error.OutOfMemory;
        errdefer self.gpa.free(m.infer_url);
        try self.models.put(self.gpa, key, m);
        return &m.ev;
    }

    const TensorMeta = struct {
        name: []const u8,
        datatype: []const u8,
        shape: []const i64,
    };

    const Metadata = struct {
        inputs: []const TensorMeta,
        outputs: []const TensorMeta,
    };

    /// The model's inputs and outputs, from the server: whether the board
    /// goes as bytes, the layout's sizes, and whether there's a spread.
    fn readMetadata(self: *Triton, m: *Model, model_url: []const u8) evaluator.Error!void {
        var body: Io.Writer.Allocating = .init(self.gpa);
        defer body.deinit();
        const status = self.call(.GET, model_url, &.{}, &.{}, &body, null) catch |err| {
            self.setError("{s}: {t}", .{ model_url, err });
            return error.Unavailable;
        };
        if (status != .ok) {
            self.setError("{s}: {d} {s}", .{ model_url, @backingInt(status), serverMessage(body.written()) });
            return error.ModelNotFound;
        }
        const parsed = std.json.parseFromSlice(Metadata, self.gpa, body.written(), .{ .ignore_unknown_fields = true }) catch {
            self.setError("{s}: unreadable metadata", .{model_url});
            return error.BadModel;
        };
        defer parsed.deinit();
        var board: ?TensorMeta = null;
        var scalars: ?TensorMeta = null;
        for (parsed.value.inputs) |t| {
            if (std.mem.eql(u8, t.name, "board")) board = t;
            if (std.mem.eql(u8, t.name, "scalars")) scalars = t;
        }
        const b = board orelse return self.bad("no board input", .{});
        const s = scalars orelse return self.bad("no scalars input", .{});
        const bytes = if (std.mem.eql(u8, b.datatype, "UINT8"))
            true
        else if (std.mem.eql(u8, b.datatype, "FP32"))
            false
        else
            return self.bad("its board is {s}", .{b.datatype});
        if (!std.mem.eql(u8, s.datatype, "FP32")) return self.bad("its scalars are {s}", .{s.datatype});
        if (b.shape.len != 4 or s.shape.len != 2) return self.bad("its inputs' shapes", .{});
        var heads: std.EnumSet(evaluator.Head) = .empty;
        for (parsed.value.outputs) |t| {
            if (std.meta.stringToEnum(evaluator.Head, t.name)) |h| heads.insert(h);
        }
        if (!heads.contains(.value)) return self.bad("no value output", .{});
        var w: Io.Writer = .fixed(&m.outputs_json);
        var it = heads.iterator();
        var first = true;
        while (it.next()) |h| {
            w.print("{s}{{\"name\":\"{t}\",\"parameters\":{{\"binary_data\":true}}}}", .{ if (first) "" else ",", h }) catch unreachable;
            first = false;
        }
        m.outputs_len = w.end;
        m.ev = .{
            .ctx = m,
            .board_bytes = bytes,
            .planes = @intCast(@max(b.shape[1], 0)),
            .scalars = @intCast(@max(s.shape[1], 0)),
            .heads = heads,
            .evalFn = eval,
        };
    }

    fn bad(self: *Triton, comptime fmt: []const u8, args: anytype) evaluator.Error {
        self.setError(fmt, args);
        return error.BadModel;
    }

    /// Sends a request whose body is `parts` end to end (none: no body),
    /// gzipped if `gzip`, and reads the answer into `out`; the answer's
    /// Inference-Header-Content-Length into `header_len`, if asked.
    fn call(self: *Triton, method: http.Method, url: []const u8, parts: []const []const u8, extra: []const http.Header, out: *Io.Writer.Allocating, header_len: ?*?usize) !http.Status {
        const uri = try std.Uri.parse(url);
        var req = try self.client.request(method, uri, .{
            .redirect_behavior = .unhandled,
            .headers = .{ .accept_encoding = .omit },
            .extra_headers = extra,
        });
        defer req.deinit();
        if (parts.len > 0) {
            var len: usize = 0;
            for (parts) |p| len += p.len;
            req.transfer_encoding = .{ .content_length = len };
            var bw = try req.sendBodyUnflushed(&.{});
            for (parts) |p| try bw.writer.writeAll(p);
            try bw.end();
            try req.connection.?.flush();
        } else {
            try req.sendBodiless();
        }
        var response = try req.receiveHead(&.{});
        if (header_len) |hl| {
            hl.* = null;
            var it = response.head.iterateHeaders();
            while (it.next()) |h| {
                if (std.ascii.eqlIgnoreCase(h.name, "inference-header-content-length"))
                    hl.* = std.fmt.parseInt(usize, h.value, 10) catch null;
            }
        }
        const status = response.head.status;
        var transfer: [4096]u8 = undefined;
        const reader = response.reader(&transfer);
        _ = reader.streamRemaining(&out.writer) catch |err| switch (err) {
            error.ReadFailed => return response.bodyErr().?,
            else => |e| return e,
        };
        if (out.written().len > max_response) return error.StreamTooLong;
        return status;
    }

    fn eval(ctx: *anyopaque, batch: *const evaluator.Batch, out: evaluator.Outputs) evaluator.Error!void {
        const m: *Model = @ptrCast(@alignCast(ctx));
        const self = m.triton;
        if (batch.n == 0) return;
        const board: []const u8 = if (m.ev.board_bytes) batch.planes_u8 else std.mem.sliceAsBytes(batch.planes_f32);
        const scalars = std.mem.sliceAsBytes(batch.scalars);
        const planes = board.len / (if (m.ev.board_bytes) @as(usize, 1) else 4) / batch.n / 225;
        const board_type = if (m.ev.board_bytes) "UINT8" else "FP32";
        var header_buf: [768]u8 = undefined;
        const header = std.fmt.bufPrint(&header_buf,
            \\{{"inputs":[{{"name":"board","datatype":"{s}","shape":[{d},{d},15,15],"parameters":{{"binary_data_size":{d}}}}},
            \\{{"name":"scalars","datatype":"FP32","shape":[{d},{d}],"parameters":{{"binary_data_size":{d}}}}}],
            \\"outputs":[{s}]}}
        , .{
            board_type,
            batch.n,
            planes,
            board.len,
            batch.n,
            batch.scalars.len / batch.n,
            scalars.len,
            m.outputs_json[0..m.outputs_len],
        }) catch unreachable;
        var len_buf: [20]u8 = undefined;
        const header_len = std.fmt.bufPrint(&len_buf, "{d}", .{header.len}) catch unreachable;
        var headers: [2]http.Header = .{
            .{ .name = "Inference-Header-Content-Length", .value = header_len },
            .{ .name = "Content-Encoding", .value = "gzip" },
        };
        var zipped: Io.Writer.Allocating = .init(self.gpa);
        defer zipped.deinit();
        const plain = [_][]const u8{ header, board, scalars };
        var parts: []const []const u8 = &plain;
        if (m.gzip) {
            gzipInto(self.gpa, &zipped, &plain) catch return error.OutOfMemory;
            parts = &.{zipped.written()};
        }
        var answer: Io.Writer.Allocating = .init(self.gpa);
        defer answer.deinit();
        var answer_header: ?usize = null;
        const status = self.call(.POST, m.infer_url, parts, headers[0 .. @as(usize, 1) + @intFromBool(m.gzip)], &answer, &answer_header) catch |err| {
            self.evalError("{s}: {t}", .{ m.infer_url, err });
            return error.EvalFailed;
        };
        if (status != .ok) {
            self.evalError("{s}: {d} {s}", .{ m.infer_url, @backingInt(status), serverMessage(answer.written()) });
            return error.EvalFailed;
        }
        readOutputs(self.gpa, answer.written(), answer_header orelse answer.written().len, batch.n, out) catch |err| {
            self.evalError("{s}: {t}", .{ m.infer_url, err });
            return error.EvalFailed;
        };
    }

    fn evalError(self: *Triton, comptime fmt: []const u8, args: anytype) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.setError(fmt, args);
    }
};

/// The server's base URL ("http://host:port", no trailing slash) from the
/// option: a bare "host:port" is taken as http.
fn serverBase(gpa: std.mem.Allocator, url: []const u8) error{ OutOfMemory, NotHttp }![]u8 {
    const trimmed = std.mem.trimEnd(u8, std.mem.trim(u8, url, " "), "/");
    if (std.mem.startsWith(u8, trimmed, "http://")) return gpa.dupe(u8, trimmed);
    if (trimmed.len == 0 or std.mem.find(u8, trimmed, "://") != null) return error.NotHttp;
    return std.fmt.allocPrint(gpa, "http://{s}", .{trimmed});
}

/// An error answer's body (Triton's {"error":"..."}), cut short.
fn serverMessage(body: []const u8) []const u8 {
    return std.mem.trim(u8, body[0..@min(body.len, 200)], " \r\n");
}

/// Compresses `parts`, end to end, as one gzip stream.
fn gzipInto(gpa: std.mem.Allocator, out: *Io.Writer.Allocating, parts: []const []const u8) !void {
    var total: usize = 0;
    for (parts) |p| total += p.len;
    try out.ensureTotalCapacity(total / 4 + 64);
    const window = try gpa.alloc(u8, flate.max_window_len);
    defer gpa.free(window);
    const c = try gpa.create(flate.Compress);
    defer gpa.destroy(c);
    c.* = try flate.Compress.init(&out.writer, window, .gzip, .fastest);
    for (parts) |p| try c.writer.writeAll(p);
    try c.finish();
}

const OutputMeta = struct {
    name: []const u8,
    parameters: ?struct { binary_data_size: ?usize = null } = null,
};

/// The answer's floats: its JSON header (the outputs, in the order their
/// binary data follows) then the data.
fn readOutputs(gpa: std.mem.Allocator, answer: []const u8, header_len: usize, n: usize, out: evaluator.Outputs) !void {
    if (header_len > answer.len) return error.ShortAnswer;
    const R = struct { outputs: []const OutputMeta };
    const parsed = try std.json.parseFromSlice(R, gpa, answer[0..header_len], .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    var at = header_len;
    var got_value = false;
    for (parsed.value.outputs) |o| {
        const size = (o.parameters orelse return error.NotBinary).binary_data_size orelse return error.NotBinary;
        if (at + size > answer.len) return error.ShortAnswer;
        const data = answer[at..][0..size];
        at += size;
        const h = std.meta.stringToEnum(evaluator.Head, o.name) orelse continue;
        if (size != 4 * n) return error.WrongSize;
        const dst = out.of(h);
        if (dst.len > 0) @memcpy(std.mem.sliceAsBytes(dst[0..n]), data);
        got_value = got_value or h == .value;
    }
    if (!got_value) return error.NoValue;
}

// Tests: a fake Triton on the loopback, which answers the metadata and the
// infer calls the way Triton does and checks what it is sent.

const testing = std.testing;

const Fake = struct {
    server: Io.net.Server,
    port: u16,
    /// The board's datatype the fake model takes.
    uint8: bool,
    /// Requests seen, and those that came gzipped.
    requests: usize = 0,
    gzipped: usize = 0,
    failure: ?anyerror = null,

    fn start(io: Io, uint8: bool) !Fake {
        var addr = try Io.net.IpAddress.parse("127.0.0.1", 0);
        const server = try addr.listen(io, .{ .reuse_address = true });
        return .{ .server = server, .port = server.socket.address.getPort(), .uint8 = uint8 };
    }

    /// Serves one connection until the client closes it.
    fn serve(self: *Fake, io: Io) void {
        self.serveConn(io) catch |err| {
            self.failure = err;
        };
    }

    fn serveConn(self: *Fake, io: Io) !void {
        const stream = try self.server.accept(io);
        defer stream.close(io);
        var in_buf: [1 << 16]u8 = undefined;
        var out_buf: [1 << 12]u8 = undefined;
        var sr = stream.reader(io, &in_buf);
        var sw = stream.writer(io, &out_buf);
        var hs = http.Server.init(&sr.interface, &sw.interface);
        while (true) {
            var req = hs.receiveHead() catch |err| switch (err) {
                error.HttpConnectionClosing => return,
                else => |e| return e,
            };
            try self.answer(&req);
        }
    }

    fn answer(self: *Fake, req: *http.Server.Request) !void {
        self.requests += 1;
        const gpa = testing.allocator;
        if (req.head.method == .GET) {
            if (!std.mem.endsWith(u8, req.head.target, "/v2/models/net/versions/1"))
                return req.respond("{\"error\":\"Request for unknown model: 'gone' is not found\"}", .{ .status = .bad_request });
            const meta = if (self.uint8)
                \\{"name":"net","versions":["1"],"platform":"onnxruntime_onnx","inputs":[{"name":"board","datatype":"UINT8","shape":[-1,85,15,15]},{"name":"scalars","datatype":"FP32","shape":[-1,72]}],"outputs":[{"name":"value","datatype":"FP32","shape":[-1,1]},{"name":"spread","datatype":"FP32","shape":[-1,1]},{"name":"opp_score","datatype":"FP32","shape":[-1,1]}]}
            else
                \\{"name":"net","versions":["1"],"inputs":[{"name":"board","datatype":"FP32","shape":[-1,85,15,15]},{"name":"scalars","datatype":"FP32","shape":[-1,72]}],"outputs":[{"name":"value","datatype":"FP32","shape":[-1]}]}
            ;
            return req.respond(meta, .{});
        }
        var hl: usize = 0;
        var zipped = false;
        var it = req.iterateHeaders();
        while (it.next()) |h| {
            if (std.ascii.eqlIgnoreCase(h.name, "inference-header-content-length")) hl = try std.fmt.parseInt(usize, h.value, 10);
            if (std.ascii.eqlIgnoreCase(h.name, "content-encoding")) zipped = std.mem.eql(u8, h.value, "gzip");
        }
        var body_buf: [4096]u8 = undefined;
        const r = req.readerExpectNone(&body_buf);
        var raw = try r.allocRemaining(gpa, .unlimited);
        defer gpa.free(raw);
        if (zipped) {
            self.gzipped += 1;
            var fr: Io.Reader = .fixed(raw);
            var window: [flate.max_window_len]u8 = undefined;
            var d: flate.Decompress = .init(&fr, .gzip, &window);
            const plain = try d.reader.allocRemaining(gpa, .unlimited);
            gpa.free(raw);
            raw = plain;
        }
        // The board is 85 planes of 225, then 72 scalars, each candidate:
        // answer value = the candidate's first plane's sum / 100 and
        // spread = its first scalar, so the test sees its own data back.
        const Hdr = struct { inputs: []const struct { name: []const u8, datatype: []const u8, shape: []const usize } };
        const parsed = try std.json.parseFromSlice(Hdr, gpa, raw[0..hl], .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const n = parsed.value.inputs[0].shape[0];
        const elem: usize = if (self.uint8) 1 else 4;
        const board = raw[hl..][0 .. n * 85 * 225 * elem];
        const scalars = raw[hl + board.len ..][0 .. n * 72 * 4];
        if (hl + board.len + scalars.len != raw.len) return error.BadBody;
        var values: [64]f32 = undefined;
        var spreads: [64]f32 = undefined;
        for (0..n) |i| {
            var sum: f32 = 0;
            for (0..225) |sq| {
                const at = (i * 85 * 225 + sq) * elem;
                sum += if (self.uint8) @floatFromInt(board[at]) else std.mem.bytesToValue(f32, board[at..][0..4]);
            }
            values[i] = sum / 100;
            spreads[i] = std.mem.bytesToValue(f32, scalars[i * 72 * 4 ..][0..4]);
        }
        var head_buf: [256]u8 = undefined;
        const head = if (self.uint8)
            try std.fmt.bufPrint(&head_buf, "{{\"model_name\":\"net\",\"outputs\":[{{\"name\":\"spread\",\"datatype\":\"FP32\",\"shape\":[{d},1],\"parameters\":{{\"binary_data_size\":{d}}}}},{{\"name\":\"value\",\"datatype\":\"FP32\",\"shape\":[{d},1],\"parameters\":{{\"binary_data_size\":{d}}}}}]}}", .{ n, 4 * n, n, 4 * n })
        else
            try std.fmt.bufPrint(&head_buf, "{{\"model_name\":\"net\",\"outputs\":[{{\"name\":\"value\",\"datatype\":\"FP32\",\"shape\":[{d}],\"parameters\":{{\"binary_data_size\":{d}}}}}]}}", .{ n, 4 * n });
        var body: std.ArrayList(u8) = .empty;
        defer body.deinit(gpa);
        try body.appendSlice(gpa, head);
        if (self.uint8) try body.appendSlice(gpa, std.mem.sliceAsBytes(spreads[0..n]));
        try body.appendSlice(gpa, std.mem.sliceAsBytes(values[0..n]));
        var len_buf: [20]u8 = undefined;
        try req.respond(body.items, .{ .extra_headers = &.{.{ .name = "Inference-Header-Content-Length", .value = try std.fmt.bufPrint(&len_buf, "{d}", .{head.len}) }} });
    }
};

fn fakeBatch(comptime uint8: bool, n: usize, planes_u8: []u8, planes_f32: []f32, scalars: []f32) evaluator.Batch {
    for (0..n) |i| {
        for (0..85 * 225) |k| {
            const on = k < 225 and k % (i + 2) == 0;
            if (uint8) planes_u8[i * 85 * 225 + k] = @intFromBool(on) else planes_f32[i * 85 * 225 + k] = if (on) 1 else 0;
        }
        for (0..72) |k| scalars[i * 72 + k] = @as(f32, @floatFromInt(i)) * 0.25 + @as(f32, @floatFromInt(k));
    }
    return if (uint8)
        .{ .n = n, .planes_u8 = planes_u8[0 .. n * 85 * 225], .scalars = scalars[0 .. n * 72] }
    else
        .{ .n = n, .planes_f32 = planes_f32[0 .. n * 85 * 225], .scalars = scalars[0 .. n * 72] };
}

fn testServer(comptime uint8: bool, gzip: bool) !void {
    const io = testing.io;
    var fake: Fake = try .start(io, uint8);
    defer fake.server.deinit(io);
    const thread = try std.Thread.spawn(.{}, Fake.serve, .{ &fake, io });
    var triton: Triton = .init(testing.allocator, io);
    var url_buf: [64]u8 = undefined;
    const url = try std.fmt.bufPrint(&url_buf, "http://127.0.0.1:{d}/", .{fake.port});
    {
        defer triton.deinit();
        const be = triton.backend();
        const ref: evaluator.ModelRef = .{ .data_path = "", .lexicon = "NWL23", .name = "net", .version = "1", .triton_url = url, .triton_gzip = gzip };
        const ev = try be.open(ref);
        try testing.expectEqual(uint8, ev.board_bytes);
        try testing.expectEqual(85, ev.planes);
        try testing.expectEqual(72, ev.scalars);
        try testing.expectEqual(uint8, ev.has(.spread));
        try testing.expectEqual(uint8, ev.has(.opp_score));
        try testing.expect(!ev.has(.opp_bingo_prob));
        // Opened once.
        try testing.expectEqual(ev, try be.open(ref));
        var gone = ref;
        gone.name = "gone";
        try testing.expectError(error.ModelNotFound, be.open(gone));
        try testing.expect(std.mem.find(u8, be.lastError(), "unknown model") != null);

        const n = 5;
        var pu: [n * 85 * 225]u8 = undefined;
        var pf: [n * 85 * 225]f32 = undefined;
        var sc: [n * 72]f32 = undefined;
        const batch = fakeBatch(uint8, n, &pu, &pf, &sc);
        var values: [n]f32 = undefined;
        var spreads: [n]f32 = @splat(0);
        try ev.eval(&batch, .{ .value = &values, .spread = &spreads });
        for (0..n) |i| {
            const on: f32 = @floatFromInt((225 + i + 1) / (i + 2));
            try testing.expectEqual(on / 100, values[i]);
            try testing.expectEqual(if (uint8) @as(f32, @floatFromInt(i)) * 0.25 else 0, spreads[i]);
        }
    }
    thread.join();
    if (fake.failure) |err| return err;
    // The metadata, the missing model's, and the batch.
    try testing.expectEqual(3, fake.requests);
    try testing.expectEqual(@as(usize, @intFromBool(gzip)), fake.gzipped);
}

test "triton: a uint8 model with a spread, plain" {
    try testServer(true, false);
}

test "triton: a float model without a spread, gzipped" {
    try testServer(false, true);
}

test "triton: the server's address" {
    const gpa = testing.allocator;
    const a = try serverBase(gpa, "localhost:8000");
    defer gpa.free(a);
    try testing.expectEqualStrings("http://localhost:8000", a);
    const b = try serverBase(gpa, "http://h:1/");
    defer gpa.free(b);
    try testing.expectEqualStrings("http://h:1", b);
    try testing.expectError(error.NotHttp, serverBase(gpa, "https://h:1"));
    try testing.expectError(error.NotHttp, serverBase(gpa, ""));
}
