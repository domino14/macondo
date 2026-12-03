//! The value net on ONNX Runtime, loaded at run time: the engine starts
//! without the library, and only a search that needs the net asks for it.
//! It needs a build linked against the system's C library (dlopen); a
//! static build reports the backend unavailable.
//!
//! The C API is a table of functions (OrtApi), each at a fixed place: ONNX
//! Runtime only ever adds to its end. The places below are those of
//! onnxruntime_c_api.h; `min_api` is the oldest table that has them all.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const macondo = @import("macondo");
const evaluator = macondo.ml_evaluator;

/// Whether this build can load a shared library with the system's loader.
pub const available = switch (builtin.os.tag) {
    .linux => builtin.link_libc and !(builtin.abi == .musl and builtin.link_mode == .static),
    .macos, .windows => true,
    else => false,
};

/// The library's usual name, for the system's search path.
pub const default_library = switch (builtin.os.tag) {
    .macos => "libonnxruntime.dylib",
    .windows => "onnxruntime.dll",
    else => "libonnxruntime.so",
};

/// A shared library: Zig's DynLib, or on Windows (which it doesn't cover)
/// kernel32's loader.
const Lib = if (builtin.os.tag == .windows) WinLib else std.DynLib;

const WinLib = struct {
    module: *anyopaque,

    extern "kernel32" fn LoadLibraryW(name: [*:0]const u16) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn GetProcAddress(module: *anyopaque, name: [*:0]const u8) callconv(.winapi) ?*const anyopaque;
    extern "kernel32" fn FreeLibrary(module: *anyopaque) callconv(.winapi) c_int;

    fn open(path: []const u8) error{FileNotFound}!WinLib {
        var buf: [4096:0]u16 = undefined;
        if (path.len >= buf.len) return error.FileNotFound;
        const n = std.unicode.utf8ToUtf16Le(&buf, path) catch return error.FileNotFound;
        buf[n] = 0;
        return .{ .module = LoadLibraryW(buf[0..n :0]) orelse return error.FileNotFound };
    }

    fn lookup(self: *WinLib, comptime T: type, name: [:0]const u8) ?T {
        return @ptrCast(GetProcAddress(self.module, name) orelse return null);
    }

    fn close(self: *WinLib) void {
        _ = FreeLibrary(self.module);
    }
};

/// ONNX Runtime 1.16's API (ORT_API_VERSION 16): every function used here.
const min_api: u32 = 16;

const Status = opaque {};
const Env = opaque {};
const Session = opaque {};
const SessionOptions = opaque {};
const Value = opaque {};
const MemoryInfo = opaque {};
const TypeInfo = opaque {};
const TensorInfo = opaque {};
const Allocator = opaque {};

const elem_float: c_int = 1;
const elem_uint8: c_int = 2;
const log_warning: c_int = 2;

const ApiBase = extern struct {
    GetApi: *const fn (version: u32) callconv(.c) ?[*]const ?*const anyopaque,
    GetVersionString: *const fn () callconv(.c) [*:0]const u8,
};

/// The functions used, with their places in OrtApi.
const Fns = struct {
    GetErrorMessage: *const fn (*const Status) callconv(.c) [*:0]const u8,
    CreateEnv: *const fn (c_int, [*:0]const u8, *?*Env) callconv(.c) ?*Status,
    CreateSessionFromArray: *const fn (*const Env, *const anyopaque, usize, *const SessionOptions, *?*Session) callconv(.c) ?*Status,
    Run: *const fn (*Session, ?*const anyopaque, [*]const [*:0]const u8, [*]const *const Value, usize, [*]const [*:0]const u8, usize, [*]?*Value) callconv(.c) ?*Status,
    CreateSessionOptions: *const fn (*?*SessionOptions) callconv(.c) ?*Status,
    SetIntraOpNumThreads: *const fn (*SessionOptions, c_int) callconv(.c) ?*Status,
    SessionGetInputCount: *const fn (*const Session, *usize) callconv(.c) ?*Status,
    SessionGetOutputCount: *const fn (*const Session, *usize) callconv(.c) ?*Status,
    SessionGetInputTypeInfo: *const fn (*const Session, usize, *?*TypeInfo) callconv(.c) ?*Status,
    SessionGetInputName: *const fn (*const Session, usize, *Allocator, *?[*:0]u8) callconv(.c) ?*Status,
    SessionGetOutputName: *const fn (*const Session, usize, *Allocator, *?[*:0]u8) callconv(.c) ?*Status,
    CreateTensorWithDataAsOrtValue: *const fn (*const MemoryInfo, *anyopaque, usize, [*]const i64, usize, c_int, *?*Value) callconv(.c) ?*Status,
    GetTensorMutableData: *const fn (*Value, *?*anyopaque) callconv(.c) ?*Status,
    CastTypeInfoToTensorInfo: *const fn (*const TypeInfo, *?*const TensorInfo) callconv(.c) ?*Status,
    GetTensorElementType: *const fn (*const TensorInfo, *c_int) callconv(.c) ?*Status,
    GetDimensionsCount: *const fn (*const TensorInfo, *usize) callconv(.c) ?*Status,
    GetDimensions: *const fn (*const TensorInfo, [*]i64, usize) callconv(.c) ?*Status,
    CreateCpuMemoryInfo: *const fn (c_int, c_int, *?*MemoryInfo) callconv(.c) ?*Status,
    AllocatorFree: *const fn (*Allocator, ?*anyopaque) callconv(.c) ?*Status,
    GetAllocatorWithDefaultOptions: *const fn (*?*Allocator) callconv(.c) ?*Status,
    ReleaseEnv: *const fn (?*Env) callconv(.c) void,
    ReleaseStatus: *const fn (?*Status) callconv(.c) void,
    ReleaseMemoryInfo: *const fn (?*MemoryInfo) callconv(.c) void,
    ReleaseSession: *const fn (?*Session) callconv(.c) void,
    ReleaseValue: *const fn (?*Value) callconv(.c) void,
    ReleaseTypeInfo: *const fn (?*TypeInfo) callconv(.c) void,
    ReleaseSessionOptions: *const fn (?*SessionOptions) callconv(.c) void,

    const places = .{
        .GetErrorMessage = 2,
        .CreateEnv = 3,
        .CreateSessionFromArray = 8,
        .Run = 9,
        .CreateSessionOptions = 10,
        .SetIntraOpNumThreads = 24,
        .SessionGetInputCount = 30,
        .SessionGetOutputCount = 31,
        .SessionGetInputTypeInfo = 33,
        .SessionGetInputName = 36,
        .SessionGetOutputName = 37,
        .CreateTensorWithDataAsOrtValue = 49,
        .GetTensorMutableData = 51,
        .CastTypeInfoToTensorInfo = 55,
        .GetTensorElementType = 60,
        .GetDimensionsCount = 61,
        .GetDimensions = 62,
        .CreateCpuMemoryInfo = 69,
        .AllocatorFree = 76,
        .GetAllocatorWithDefaultOptions = 78,
        .ReleaseEnv = 92,
        .ReleaseStatus = 93,
        .ReleaseMemoryInfo = 94,
        .ReleaseSession = 95,
        .ReleaseValue = 96,
        .ReleaseTypeInfo = 98,
        .ReleaseSessionOptions = 100,
    };

    fn from(api: [*]const ?*const anyopaque) ?Fns {
        var f: Fns = undefined;
        inline for (@typeInfo(Fns).@"struct".field_names) |name| {
            const p = api[@field(places, name)] orelse return null;
            @field(f, name) = @ptrCast(@alignCast(p));
        }
        return f;
    }
};

/// A model loaded in a session.
const n_heads = std.enums.values(evaluator.Head).len;

const Model = struct {
    ort: *Ort,
    session: *Session,
    /// Inputs: board, scalars. Outputs: the heads the model has, value
    /// first.
    in_names: [2][*:0]u8,
    out_names: [n_heads][*:0]u8,
    out_heads: [n_heads]evaluator.Head,
    num_out: usize,
    ev: evaluator.Evaluator,
};

/// The ONNX Runtime backend: the library, its environment, and the models
/// opened, by data path, lexicon, name and version.
pub const Ort = struct {
    gpa: std.mem.Allocator,
    io: Io,
    mutex: Io.Mutex = .init,
    lib: ?Lib = null,
    fns: Fns = undefined,
    env: ?*Env = null,
    mem: ?*MemoryInfo = null,
    alloc: ?*Allocator = null,
    models: std.StringHashMapUnmanaged(*Model) = .empty,
    /// Why the last open failed, for the engine's message.
    last_error: [256]u8 = undefined,
    last_error_len: usize = 0,

    pub fn init(gpa: std.mem.Allocator, io: Io) Ort {
        return .{ .gpa = gpa, .io = io };
    }

    pub fn deinit(self: *Ort) void {
        var it = self.models.iterator();
        while (it.next()) |e| {
            const m = e.value_ptr.*;
            self.fns.ReleaseSession(m.session);
            for (m.in_names) |n| _ = self.fns.AllocatorFree(self.alloc.?, n);
            for (m.out_names[0..m.num_out]) |n| _ = self.fns.AllocatorFree(self.alloc.?, n);
            self.gpa.free(e.key_ptr.*);
            self.gpa.destroy(m);
        }
        self.models.deinit(self.gpa);
        if (self.lib != null) {
            self.fns.ReleaseMemoryInfo(self.mem);
            self.fns.ReleaseEnv(self.env);
            self.lib.?.close();
        }
    }

    pub fn backend(self: *Ort) evaluator.Backend {
        return .{ .ctx = self, .name = "ort", .openFn = open, .lastErrorFn = lastErrorOf };
    }

    /// Why the last open failed.
    pub fn lastError(self: *const Ort) []const u8 {
        return self.last_error[0..self.last_error_len];
    }

    fn lastErrorOf(ctx: *anyopaque) []const u8 {
        const self: *Ort = @ptrCast(@alignCast(ctx));
        return self.lastError();
    }

    fn setError(self: *Ort, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.last_error, fmt, args) catch self.last_error[0..];
        self.last_error_len = s.len;
    }

    /// A failed call's message, and the status released.
    fn failed(self: *Ort, what: []const u8, status: *Status) void {
        self.setError("{s}: {s}", .{ what, std.mem.span(self.fns.GetErrorMessage(status)) });
        self.fns.ReleaseStatus(status);
    }

    /// Loads the library (`library`: its path, or its name for the
    /// system's search path, empty for the usual name) and makes the
    /// environment, once.
    fn load(self: *Ort, library_in: []const u8) evaluator.Error!void {
        const library = if (library_in.len == 0) default_library else library_in;
        if (self.lib != null) return;
        if (comptime !available) {
            self.setError("this build can't load ONNX Runtime (a static build)", .{});
            return error.Unavailable;
        }
        return self.loadLibrary(library);
    }

    fn loadLibrary(self: *Ort, library: []const u8) evaluator.Error!void {
        var lib = Lib.open(library) catch {
            self.setError("can't load {s}", .{library});
            return error.Unavailable;
        };
        errdefer lib.close();
        const getBase = lib.lookup(*const fn () callconv(.c) *const ApiBase, "OrtGetApiBase") orelse {
            self.setError("{s} has no OrtGetApiBase", .{library});
            return error.Unavailable;
        };
        const base = getBase();
        const api = base.GetApi(min_api) orelse {
            self.setError("ONNX Runtime {s} is older than 1.{d}", .{ std.mem.span(base.GetVersionString()), min_api });
            return error.Unavailable;
        };
        self.fns = Fns.from(api) orelse {
            self.setError("ONNX Runtime's API is incomplete", .{});
            return error.Unavailable;
        };
        if (self.fns.CreateEnv(log_warning, "macondo", &self.env)) |s| {
            self.failed("CreateEnv", s);
            return error.Unavailable;
        }
        // OrtArenaAllocator, OrtMemTypeDefault.
        if (self.fns.CreateCpuMemoryInfo(1, 0, &self.mem)) |s| {
            self.failed("CreateCpuMemoryInfo", s);
            self.fns.ReleaseEnv(self.env);
            return error.Unavailable;
        }
        if (self.fns.GetAllocatorWithDefaultOptions(&self.alloc)) |s| {
            self.failed("GetAllocatorWithDefaultOptions", s);
            self.fns.ReleaseMemoryInfo(self.mem);
            self.fns.ReleaseEnv(self.env);
            return error.Unavailable;
        }
        self.lib = lib;
    }

    fn open(ctx: *anyopaque, ref: evaluator.ModelRef) evaluator.Error!*const evaluator.Evaluator {
        const self: *Ort = @ptrCast(@alignCast(ctx));
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        try self.load(ref.ort_library);
        const key = std.fmt.allocPrint(self.gpa, "{s}\x00{s}\x00{s}\x00{s}", .{ ref.data_path, ref.lexicon, ref.name, ref.version }) catch return error.OutOfMemory;
        if (self.models.get(key)) |m| {
            self.gpa.free(key);
            return &m.ev;
        }
        errdefer self.gpa.free(key);
        const bytes = self.readModel(ref) orelse return error.ModelNotFound;
        defer self.gpa.free(bytes);
        const m = try self.gpa.create(Model);
        errdefer self.gpa.destroy(m);
        try self.makeSession(m, bytes, ref.ort_threads);
        self.models.put(self.gpa, key, m) catch {
            self.fns.ReleaseSession(m.session);
            return error.OutOfMemory;
        };
        return &m.ev;
    }

    /// The model file: the lexicon's, else the default one.
    fn readModel(self: *Ort, ref: evaluator.ModelRef) ?[]u8 {
        for ([_][]const u8{ ref.lexicon, "default" }) |dir| {
            const path = std.fmt.allocPrint(self.gpa, "{s}/strategy/{s}/models/{s}/{s}/model.onnx", .{ ref.data_path, dir, ref.name, ref.version }) catch return null;
            defer self.gpa.free(path);
            const data = Io.Dir.cwd().readFileAlloc(self.io, path, self.gpa, .unlimited) catch continue;
            return data;
        }
        self.setError("no strategy/{s}/models/{s}/{s}/model.onnx (nor in default)", .{ ref.lexicon, ref.name, ref.version });
        return null;
    }

    fn makeSession(self: *Ort, m: *Model, bytes: []const u8, threads: u32) evaluator.Error!void {
        const f = &self.fns;
        var opts: ?*SessionOptions = null;
        if (f.CreateSessionOptions(&opts)) |s| {
            self.failed("CreateSessionOptions", s);
            return error.BadModel;
        }
        defer f.ReleaseSessionOptions(opts);
        if (threads > 0) {
            if (f.SetIntraOpNumThreads(opts.?, @intCast(threads))) |s| {
                self.failed("SetIntraOpNumThreads", s);
                return error.BadModel;
            }
        }
        var session: ?*Session = null;
        if (f.CreateSessionFromArray(self.env.?, bytes.ptr, bytes.len, opts.?, &session)) |s| {
            self.failed("loading the model", s);
            return error.BadModel;
        }
        errdefer f.ReleaseSession(session);
        m.* = .{ .ort = self, .session = session.?, .in_names = undefined, .out_names = undefined, .out_heads = undefined, .num_out = 0, .ev = undefined };

        var n_in: usize = 0;
        var n_out: usize = 0;
        if (f.SessionGetInputCount(session.?, &n_in)) |s| return self.badModel("SessionGetInputCount", s);
        if (f.SessionGetOutputCount(session.?, &n_out)) |s| return self.badModel("SessionGetOutputCount", s);
        if (n_in != 2) {
            self.setError("the model takes {d} inputs, not 2 (board, scalars)", .{n_in});
            return error.BadModel;
        }
        var dims: [2][4]i64 = @splat(@splat(0));
        var board_type: c_int = 0;
        for (0..2) |i| {
            var name: ?[*:0]u8 = null;
            if (f.SessionGetInputName(session.?, i, self.alloc.?, &name)) |s| return self.badModel("SessionGetInputName", s);
            m.in_names[i] = name.?;
            var ti: ?*TypeInfo = null;
            if (f.SessionGetInputTypeInfo(session.?, i, &ti)) |s| return self.badModel("SessionGetInputTypeInfo", s);
            defer f.ReleaseTypeInfo(ti);
            var tensor: ?*const TensorInfo = null;
            if (f.CastTypeInfoToTensorInfo(ti.?, &tensor)) |s| return self.badModel("CastTypeInfoToTensorInfo", s);
            var nd: usize = 0;
            if (f.GetDimensionsCount(tensor.?, &nd)) |s| return self.badModel("GetDimensionsCount", s);
            if (nd != @as(usize, if (i == 0) 4 else 2)) {
                self.setError("input {d} has {d} dimensions", .{ i, nd });
                return error.BadModel;
            }
            if (f.GetDimensions(tensor.?, &dims[i], nd)) |s| return self.badModel("GetDimensions", s);
            if (i == 0) {
                if (f.GetTensorElementType(tensor.?, &board_type)) |s| return self.badModel("GetTensorElementType", s);
            }
        }
        if (board_type != elem_float and board_type != elem_uint8) {
            self.setError("the board input is neither float nor uint8", .{});
            return error.BadModel;
        }
        // The heads, by name; an unnamed model's first output is its value.
        var names: [16]?[*:0]u8 = @splat(null);
        const k = @min(n_out, names.len);
        for (0..k) |i| {
            if (f.SessionGetOutputName(session.?, i, self.alloc.?, &names[i])) |s| return self.badModel("SessionGetOutputName", s);
        }
        if (k == 0) {
            self.setError("the model has no outputs", .{});
            return error.BadModel;
        }
        var at: [n_heads]?usize = @splat(null);
        for (names[0..k], 0..) |name, i| {
            if (std.meta.stringToEnum(evaluator.Head, std.mem.span(name.?))) |h| at[@backingInt(h)] = i;
        }
        if (at[@backingInt(evaluator.Head.value)] == null) at[@backingInt(evaluator.Head.value)] = 0;
        var heads: std.EnumSet(evaluator.Head) = .empty;
        m.num_out = 0;
        for (at, 0..) |i, h| {
            const idx = i orelse continue;
            m.out_names[m.num_out] = names[idx].?;
            m.out_heads[m.num_out] = @fromBackingInt(@intCast(h));
            heads.insert(@fromBackingInt(@intCast(h)));
            m.num_out += 1;
        }
        for (names[0..k], 0..) |name, i| {
            if (std.mem.findScalar(?usize, &at, i) == null) _ = f.AllocatorFree(self.alloc.?, name);
        }
        m.ev = .{
            .ctx = m,
            .board_bytes = board_type == elem_uint8,
            .planes = if (dims[0][1] > 0) @intCast(dims[0][1]) else 0,
            .scalars = if (dims[1][1] > 0) @intCast(dims[1][1]) else 0,
            .heads = heads,
            .evalFn = eval,
        };
    }

    fn badModel(self: *Ort, what: []const u8, s: *Status) evaluator.Error {
        self.failed(what, s);
        return error.BadModel;
    }

    fn eval(ctx: *anyopaque, batch: *const evaluator.Batch, out: evaluator.Outputs) evaluator.Error!void {
        const m: *Model = @ptrCast(@alignCast(ctx));
        const self = m.ort;
        const f = &self.fns;
        if (batch.n == 0) return;
        const n: i64 = @intCast(batch.n);
        const per_board: usize = if (m.ev.board_bytes) batch.planes_u8.len / batch.n else batch.planes_f32.len / batch.n;
        const planes: i64 = @intCast(per_board / 225);
        const board_shape = [_]i64{ n, planes, 15, 15 };
        const scalar_shape = [_]i64{ n, @intCast(batch.scalars.len / batch.n) };
        var board: ?*Value = null;
        const board_status = if (m.ev.board_bytes)
            f.CreateTensorWithDataAsOrtValue(self.mem.?, @constCast(batch.planes_u8.ptr), batch.planes_u8.len, &board_shape, 4, elem_uint8, &board)
        else
            f.CreateTensorWithDataAsOrtValue(self.mem.?, @ptrCast(@constCast(batch.planes_f32.ptr)), batch.planes_f32.len * 4, &board_shape, 4, elem_float, &board);
        if (board_status) |s| {
            f.ReleaseStatus(s);
            return error.EvalFailed;
        }
        defer f.ReleaseValue(board);
        var scalars: ?*Value = null;
        if (f.CreateTensorWithDataAsOrtValue(self.mem.?, @ptrCast(@constCast(batch.scalars.ptr)), batch.scalars.len * 4, &scalar_shape, 2, elem_float, &scalars)) |s| {
            f.ReleaseStatus(s);
            return error.EvalFailed;
        }
        defer f.ReleaseValue(scalars);
        const inputs = [_]*const Value{ board.?, scalars.? };
        const in_names = [_][*:0]const u8{ m.in_names[0], m.in_names[1] };
        var out_names: [n_heads][*:0]const u8 = undefined;
        for (m.out_names[0..m.num_out], 0..) |name, i| out_names[i] = name;
        var outputs: [n_heads]?*Value = @splat(null);
        if (f.Run(m.session, null, &in_names, &inputs, 2, &out_names, m.num_out, &outputs)) |s| {
            f.ReleaseStatus(s);
            return error.EvalFailed;
        }
        defer for (outputs[0..m.num_out]) |o| f.ReleaseValue(o);
        for (outputs[0..m.num_out], 0..) |o, i| {
            var p: ?*anyopaque = null;
            if (f.GetTensorMutableData(o.?, &p)) |s| {
                f.ReleaseStatus(s);
                return error.EvalFailed;
            }
            const data: [*]const f32 = @ptrCast(@alignCast(p.?));
            const dst = out.of(m.out_heads[i]);
            if (dst.len > 0) @memcpy(dst[0..batch.n], data[0..batch.n]);
        }
    }
};
