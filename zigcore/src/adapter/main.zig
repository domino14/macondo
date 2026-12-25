//! Native stdio adapter: reads SIU commands from stdin, one per line, and
//! writes responses to stdout. Logs go to stderr. Ends on `quit` or EOF.

const std = @import("std");
const Io = std.Io;
const macondo = @import("macondo");
const Files = @import("files.zig").Files;
const Ort = @import("ort.zig").Ort;
const Triton = @import("triton.zig").Triton;

/// The engine speaks plain HTTP only (to a Triton server, through a tunnel
/// if it's remote).
pub const std_options: std.Options = .{ .http_disable_tls = true };

/// Longest accepted input line. CGP strings are well under this, but a
/// search given its moves (`only`) can have every play of a rack with two
/// blanks: tens of thousands, some 13 bytes each.
const max_line = 8 * 1024 * 1024;

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    // Zig's allocator even when the C library is linked (for ONNX
    // Runtime) and would be given instead: its malloc is slower for the
    // searches. Debug builds keep their checking allocator.
    const gpa = if (comptime @import("builtin").link_libc)
        (if (init.gpa.vtable == std.heap.c_allocator.vtable) std.heap.smp_allocator else init.gpa)
    else
        init.gpa;
    var files: Files = .{ .io = io };
    var ort: Ort = .init(gpa, io);
    defer ort.deinit();
    var triton: Triton = .init(gpa, io);
    defer triton.deinit();

    const in_buf = try gpa.alloc(u8, max_line);
    defer gpa.free(in_buf);
    var stdin_reader: Io.File.Reader = .init(.stdin(), io, in_buf);
    const in = &stdin_reader.interface;

    var out_buf: [4096]u8 = undefined;
    var stdout_writer: Io.File.Writer = .init(.stdout(), io, &out_buf);

    // The engine writes (and flushes) responses itself: a search running
    // in the background writes while commands are read.
    var engine = try macondo.siu.Engine.init(gpa, io, macondo.version, files.source(), &stdout_writer.interface);
    // A rack info table is made on every core (about 20 s for English).
    engine.store.table_threads = std.Thread.getCpuCount() catch 1;
    defer engine.deinit();
    engine.ml_backend = ort.backend();
    engine.triton_backend = triton.backend();

    while (true) {
        const line = in.takeDelimiter('\n') catch |err| switch (err) {
            error.StreamTooLong => {
                // Drop the rest of the oversized line and carry on.
                _ = in.discardDelimiterInclusive('\n') catch {};
                try engine.writeLine("info string error line-too-long");
                continue;
            },
            else => |e| return e,
        } orelse break;
        if (try engine.handle(line) == .quit) break;
    }
}

test {
    _ = @import("files.zig");
    _ = @import("triton.zig");
}
