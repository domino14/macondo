const std = @import("std");
const zon = @import("build.zig.zon");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const data_path = b.option([]const u8, "data-path", "Macondo data directory for tests (default ../data)") orelse "../data";
    const tsan = b.option(bool, "tsan", "Build with ThreadSanitizer (for `zig build test`: finds data races)") orelse false;

    const test_repeats = b.option(u32, "test-repeats", "Solves of each case in the tests that repeat a search (default 1), e.g. on several threads") orelse 1;

    const peg_full = b.option(bool, "peg-full", "Solve every play of the pre-endgame golden files in the tests (default: a sample of the big ones)") orelse false;

    const slow_tests = b.option(bool, "slow-tests", "Run the tests that take minutes, such as Go's stuck-tile endgame (default: skip them)") orelse false;

    const peg_write = b.option(bool, "peg-write", "Rewrite the pre-endgame golden files from the engine's results (with -Dpeg-full=true)") orelse false;

    const options = b.addOptions();
    options.addOption(u32, "test_repeats", test_repeats);
    options.addOption(bool, "peg_full", peg_full);
    options.addOption(bool, "slow_tests", slow_tests);
    options.addOption(bool, "peg_write", peg_write);
    // The version the engine names itself by (`id name`): releases and
    // `make` pass the git tag, as the Go programs get theirs.
    const version = b.option([]const u8, "version", "The engine's version, as it names itself (default: build.zig.zon's)") orelse zon.version;
    options.addOption([]const u8, "version", version);
    options.addOption([]const u8, "data_path", data_path);

    // The engine: everything except the I/O adapters. Tools, tests and the
    // later WASM build import this module.
    // Frame pointers let the bench's profiler (BENCH_PROFILE) record who
    // called each sampled function.
    const frame_pointers = b.option(bool, "frame-pointers", "Keep frame pointers, for the bench's profiler") orelse false;
    const omit_fp: ?bool = if (frame_pointers) false else null;
    const core = b.addModule("macondo", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .sanitize_thread = tsan,
        .omit_frame_pointer = omit_fp,
        .imports = &.{
            .{ .name = "build_options", .module = options.createModule() },
        },
    });
    // For the tests that hold DECISIONS.md to the constants it states.
    core.addAnonymousImport("DECISIONS.md", .{ .root_source_file = b.path("DECISIONS.md") });

    // The native stdio adapter. It links the system's C library where
    // there is one to load ONNX Runtime with (the value net); static musl
    // builds (the Lambda's, the bot image's) run without the net.
    const t = target.result;
    const default_libc = t.os.tag == .macos or (t.os.tag == .linux and !t.abi.isMusl());
    const exe_libc = b.option(bool, "libc", "Link the engine against the system's C library, to load ONNX Runtime (default: on Linux with glibc and on macOS)") orelse default_libc;
    const exe = b.addExecutable(.{
        .name = "macondo-zig",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/adapter/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = exe_libc,
            .imports = &.{
                .{ .name = "macondo", .module = core },
            },
        }),
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    const run_step = b.step("run", "Run the engine (SIU) on stdio");
    run_step.dependOn(&run_cmd.step);

    // Times the best-move search on a file of positions. Linking libc lets
    // preloading profilers (gprofng) see inside it.
    const bench_libc = b.option(bool, "bench-libc", "Link the bench tool against libc, for profilers") orelse false;
    const bench = b.addExecutable(.{
        .name = "macondo-zig-bench",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/adapter/bench.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = bench_libc,
            .omit_frame_pointer = omit_fp,
            .imports = &.{
                .{ .name = "macondo", .module = core },
            },
        }),
    });
    b.installArtifact(bench);
    const run_bench = b.addRunArtifact(bench);
    run_bench.setCwd(b.path("."));
    run_bench.addPassthruArgs();
    const bench_step = b.step("bench", "Time the best-move search on a file of positions");
    bench_step.dependOn(&run_bench.step);

    // OMGNums self-play: many games and what they add up to, or one game's
    // record (src/adapter/omgnums.zig).
    const omgnums = b.addExecutable(.{
        .name = "macondo-zig-omgnums",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/adapter/omgnums.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "macondo", .module = core },
            },
        }),
    });
    b.installArtifact(omgnums);
    const run_omgnums = b.addRunArtifact(omgnums);
    run_omgnums.addPassthruArgs();
    const omgnums_step = b.step("omgnums", "Play OMGNums games between two copies of the bot");
    omgnums_step.dependOn(&run_omgnums.step);

    // Leave values by census (src/adapter/census.zig).
    const census = b.addExecutable(.{
        .name = "macondo-zig-census",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/adapter/census.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "macondo", .module = core },
            },
        }),
    });
    b.installArtifact(census);
    const run_census = b.addRunArtifact(census);
    run_census.setCwd(b.path("."));
    run_census.addPassthruArgs();
    const census_step = b.step("census", "Make leave values by census");
    census_step.dependOn(&run_census.step);

    // The browser engine (`zig build wasm`): wasm32-wasi with threads on a
    // shared, imported memory, run by web/engine.js. Its own target, so a
    // plain `zig build` doesn't make it.
    const wasm_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .wasi,
        .cpu_features_add = std.Target.wasm.featureSet(&.{ .atomics, .bulk_memory, .simd128, .sign_ext, .nontrapping_fptoint, .mutable_globals }),
    });
    const wasm_core = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = wasm_target,
        .single_threaded = false,
        .optimize = if (optimize == .debug) .fast else optimize,
        .imports = &.{
            .{ .name = "build_options", .module = options.createModule() },
        },
    });
    wasm_core.addAnonymousImport("DECISIONS.md", .{ .root_source_file = b.path("DECISIONS.md") });
    const wasm = b.addExecutable(.{
        .name = "macondo-zig",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/adapter/wasm.zig"),
            .target = wasm_target,
            .single_threaded = false,
            .optimize = if (optimize == .debug) .fast else optimize,
            .imports = &.{
                .{ .name = "macondo", .module = wasm_core },
            },
        }),
    });
    wasm.entry = .disabled;
    wasm.rdynamic = true;
    wasm.import_memory = true;
    wasm.shared_memory = true;
    // The most a module may declare (4 GiB); the host's memory says how
    // much of it a device gets.
    wasm.max_memory = 65536 * 65536;
    wasm.initial_memory = 512 * 65536;
    const wasm_install = b.addInstallArtifact(wasm, .{ .dest_dir = .{ .override = .{ .custom = "web" } } });
    const wasm_step = b.step("wasm", "Build the browser engine (zig-out/web/macondo-zig.wasm)");
    wasm_step.dependOn(&wasm_install.step);

    const test_filters = b.option([]const []const u8, "test-filter", "Run only the tests whose names contain this text (may be given more than once)") orelse &.{};
    // The core's tests take minutes, most of them on one thread, so they
    // are dealt out to processes run side by side: as many at once as there
    // are processors, and memory for the most each uses (a few autoplay
    // tests', for a moment).
    const default_shards: u32 = if (test_filters.len > 0 or tsan) 1 else 8;
    const test_shards = @max(1, b.option(u32, "test-shards", "Processes the core's tests are dealt out to (default: 8, or 1 with -Dtest-filter or -Dtsan)") orelse default_shards);
    const core_tests = b.addTest(.{
        .root_module = core,
        .filters = test_filters,
        .test_runner = .{ .path = b.path("tools/test_runner.zig"), .mode = .server },
    });
    const exe_tests = b.addTest(.{ .root_module = exe.root_module, .filters = test_filters });
    const test_step = b.step("test", "Run unit tests");
    // Tests read data files relative to zigcore/.
    for (0..test_shards) |i| {
        const run = b.addRunArtifact(core_tests);
        run.setCwd(b.path("."));
        if (test_shards > 1) {
            run.setName(b.fmt("run test {d}/{d}", .{ i + 1, test_shards }));
            run.addArg(b.fmt("--shard={d}/{d}", .{ i, test_shards }));
            run.step.max_rss = 5_300_000_000;
        }
        test_step.dependOn(&run.step);
    }
    const run_exe_tests = b.addRunArtifact(exe_tests);
    run_exe_tests.setCwd(b.path("."));
    test_step.dependOn(&run_exe_tests.step);

    // Assignments whose aggregate reads what it has already written
    // (tools/aliaslint.zig), and the checker's own tests.
    const lint_mod = b.createModule(.{
        .root_source_file = b.path("tools/aliaslint.zig"),
        .target = b.graph.host,
    });
    const lint = b.addExecutable(.{ .name = "aliaslint", .root_module = lint_mod });
    const run_lint = b.addRunArtifact(lint);
    run_lint.setCwd(b.path("."));
    run_lint.addArgs(&.{ "src", "tools" });
    const lint_step = b.step("lint", "Find aggregates that read what they overwrite");
    lint_step.dependOn(&run_lint.step);
    const lint_tests = b.addRunArtifact(b.addTest(.{ .root_module = lint_mod, .filters = test_filters }));
    lint_step.dependOn(&lint_tests.step);
    test_step.dependOn(&lint_tests.step);
}
