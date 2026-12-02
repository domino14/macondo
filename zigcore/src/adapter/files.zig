//! Reads the engine's data files from disk: the data source the native
//! adapters (the stdio engine, the bench tool) give the engine.

const std = @import("std");
const Io = std.Io;
const macondo = @import("macondo");

/// Reads data files from disk for the engine.
pub const Files = struct {
    io: Io,
    /// The files mapped and not yet unmapped (a handful: rack info tables
    /// and word maps), to unmap by their bytes.
    maps: [max_maps]?Io.File.MemoryMap = @splat(null),
    maps_mutex: Io.Mutex = .init,

    const max_maps = 64;

    pub fn source(self: *Files) macondo.data.Source {
        return .{ .ctx = self, .loadFn = load, .mapFn = map, .unmapFn = unmap, .sizeFn = fileSize, .saveFn = save, .createFn = create, .memoryFn = memoryFree };
    }

    /// A file written as the engine goes: each write at the end of the
    /// last.
    const Out = struct {
        io: Io,
        file: Io.File,
        offset: u64 = 0,

        fn write(ctx: *anyopaque, bytes: []const u8) macondo.data.SaveError!void {
            const self: *Out = @ptrCast(@alignCast(ctx));
            self.file.writePositionalAll(self.io, bytes, self.offset) catch return error.WriteFailed;
            self.offset += bytes.len;
        }

        fn close(ctx: *anyopaque) void {
            const self: *Out = @ptrCast(@alignCast(ctx));
            self.file.close(self.io);
            std.heap.smp_allocator.destroy(self);
        }
    };

    fn create(ctx: *anyopaque, path: []const u8) macondo.data.SaveError!macondo.data.Stream {
        const self: *Files = @ptrCast(@alignCast(ctx));
        const out = std.heap.smp_allocator.create(Out) catch return error.WriteFailed;
        errdefer std.heap.smp_allocator.destroy(out);
        const file = Io.Dir.cwd().createFile(self.io, path, .{}) catch return error.WriteFailed;
        out.* = .{ .io = self.io, .file = file };
        return .{ .ctx = out, .writeFn = Out.write, .closeFn = Out.close };
    }

    /// Maps a file read-only (rack info tables: gigabytes, used in place).
    fn map(ctx: *anyopaque, data_path: []const u8, rel_path: []const u8) macondo.data.LoadError![]align(16) const u8 {
        const self: *Files = @ptrCast(@alignCast(ctx));
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = std.fmt.bufPrint(&buf, "{s}/{s}", .{ data_path, rel_path }) catch return error.FileNotFound;
        const file = Io.Dir.cwd().openFile(self.io, path, .{}) catch |err| switch (err) {
            error.FileNotFound => return error.FileNotFound,
            else => return error.ReadFailed,
        };
        defer file.close(self.io);
        const size = file.length(self.io) catch return error.ReadFailed;
        if (size == 0) return error.ReadFailed;
        // Mapped where the system can (POSIX mmap, a Windows section), else
        // read into memory.
        var mm = Io.File.MemoryMap.create(self.io, file, .{
            .len = std.math.cast(usize, size) orelse return error.OutOfMemory,
            .protection = .{ .read = true, .write = false },
            .populate = false,
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.ReadFailed,
        };
        mm.read(self.io) catch {
            mm.destroy(self.io);
            return error.ReadFailed;
        };
        self.maps_mutex.lockUncancelable(self.io);
        defer self.maps_mutex.unlock(self.io);
        for (&self.maps) |*slot| if (slot.* == null) {
            slot.* = mm;
            return mm.memory;
        };
        mm.destroy(self.io);
        return error.OutOfMemory;
    }

    /// A file's size, unread (to skip a word map too big to use).
    fn fileSize(ctx: *anyopaque, data_path: []const u8, rel_path: []const u8) macondo.data.LoadError!u64 {
        const self: *Files = @ptrCast(@alignCast(ctx));
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = std.fmt.bufPrint(&buf, "{s}/{s}", .{ data_path, rel_path }) catch return error.FileNotFound;
        const file = Io.Dir.cwd().openFile(self.io, path, .{}) catch |err| switch (err) {
            error.FileNotFound => return error.FileNotFound,
            else => return error.ReadFailed,
        };
        defer file.close(self.io);
        return file.length(self.io) catch error.ReadFailed;
    }

    fn unmap(ctx: *anyopaque, bytes: []align(16) const u8) void {
        const self: *Files = @ptrCast(@alignCast(ctx));
        self.maps_mutex.lockUncancelable(self.io);
        defer self.maps_mutex.unlock(self.io);
        for (&self.maps) |*slot| if (slot.*) |*mm| if (mm.memory.ptr == bytes.ptr) {
            mm.destroy(self.io);
            slot.* = null;
            return;
        };
    }

    /// Writes a file the engine made: to a temporary name first, then
    /// renamed, so that a file is never there half written.
    fn save(ctx: *anyopaque, data_path: []const u8, rel_path: []const u8, bytes: []const u8) macondo.data.SaveError!void {
        const self: *Files = @ptrCast(@alignCast(ctx));
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = std.fmt.bufPrint(&buf, "{s}/{s}", .{ data_path, rel_path }) catch return error.WriteFailed;
        const tmp = std.fmt.bufPrint(&tmp_buf, "{s}.tmp", .{path}) catch return error.WriteFailed;
        const dir = Io.Dir.cwd();
        {
            const file = dir.createFile(self.io, tmp, .{}) catch return error.WriteFailed;
            defer file.close(self.io);
            file.writePositionalAll(self.io, bytes, 0) catch return error.WriteFailed;
        }
        dir.rename(tmp, dir, path, self.io) catch return error.WriteFailed;
    }

    fn load(ctx: *anyopaque, gpa: std.mem.Allocator, data_path: []const u8, rel_path: []const u8) macondo.data.LoadError![]align(4) u8 {
        const self: *Files = @ptrCast(@alignCast(ctx));
        const path = try std.fs.path.join(gpa, &.{ data_path, rel_path });
        defer gpa.free(path);
        return readAll(self.io, gpa, path) catch |err| switch (err) {
            error.FileNotFound => error.FileNotFound,
            error.OutOfMemory => error.OutOfMemory,
            else => {
                std.log.err("reading {s}: {t}", .{ path, err });
                return error.ReadFailed;
            },
        };
    }

    /// The memory the machine can still give: Linux's MemAvailable, less
    /// if a cgroup (a container) caps the engine's memory lower. Null
    /// elsewhere, or if it can't be read.
    fn memoryFree(ctx: *anyopaque) ?u64 {
        if (@import("builtin").os.tag != .linux) return null;
        const self: *Files = @ptrCast(@alignCast(ctx));
        var buf: [8192]u8 = undefined;
        const meminfo = readSmall(self.io, "/proc/meminfo", &buf) orelse return null;
        var free = memAvailable(meminfo) orelse return null;
        // cgroup v2: memory.max ("max": no cap) less memory.current.
        var max_buf: [64]u8 = undefined;
        var cur_buf: [64]u8 = undefined;
        const max_text = readSmall(self.io, "/sys/fs/cgroup/memory.max", &max_buf) orelse return free;
        const cur_text = readSmall(self.io, "/sys/fs/cgroup/memory.current", &cur_buf) orelse return free;
        const max = std.fmt.parseInt(u64, std.mem.trim(u8, max_text, " \n"), 10) catch return free;
        const cur = std.fmt.parseInt(u64, std.mem.trim(u8, cur_text, " \n"), 10) catch return free;
        free = @min(free, max -| cur);
        return free;
    }

    /// A small file (procfs and sysfs report no size): what fits in buf.
    fn readSmall(io: Io, path: []const u8, buf: []u8) ?[]const u8 {
        const file = Io.Dir.cwd().openFile(io, path, .{}) catch return null;
        defer file.close(io);
        const n = file.readPositionalAll(io, buf, 0) catch return null;
        return buf[0..n];
    }

    /// MemAvailable in /proc/meminfo's text, in bytes.
    fn memAvailable(meminfo: []const u8) ?u64 {
        var lines = std.mem.splitScalar(u8, meminfo, '\n');
        while (lines.next()) |line| {
            const rest = std.mem.cutPrefix(u8, line, "MemAvailable:") orelse continue;
            var fields = std.mem.tokenizeScalar(u8, rest, ' ');
            const kb = std.fmt.parseInt(u64, fields.next() orelse return null, 10) catch return null;
            return kb * 1024;
        }
        return null;
    }

    test memAvailable {
        try std.testing.expectEqual(659876 * 1024, memAvailable("MemTotal:         930828 kB\nMemFree:           99472 kB\nMemAvailable:     659876 kB\nBuffers:           50000 kB\n"));
        try std.testing.expectEqual(null, memAvailable("MemTotal: 1 kB\n"));
    }

    /// The whole file, read into one allocation of its size (word maps run
    /// to hundreds of MB: no growing buffer).
    fn readAll(io: Io, gpa: std.mem.Allocator, path: []const u8) ![]align(4) u8 {
        const file = try Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const size = try file.length(io);
        const buf = try gpa.alignedAlloc(u8, .of(u32), @intCast(size));
        errdefer gpa.free(buf);
        if (try file.readPositionalAll(io, buf, 0) != size) return error.ReadFailed;
        return buf;
    }
};
