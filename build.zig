const std = @import("std");

const version = "0.0.1";

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // `heavy` selects the full near-degenerate measure families in tests
    // (`zig build test-measure`); `zig build test` runs a thin slice.
    const test_options = b.addOptions();
    test_options.addOption(bool, "heavy", false);
    const heavy_options = b.addOptions();
    heavy_options.addOption(bool, "heavy", true);

    // Standalone BinaryCIF (`bcif`) and trajectory I/O (`traj`) modules from
    // zbiokit-commons.
    const commons = b.dependency("zbiokit_commons", .{
        .target = target,
        .optimize = optimize,
    });
    const bcif_mod = commons.module("bcif");
    const traj_mod = commons.module("traj");

    const mod = b.addModule("ztopo", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .imports = &.{
            .{ .name = "test_options", .module = test_options.createModule() },
            .{ .name = "zbiokit_bcif", .module = bcif_mod },
        },
    });

    const options = b.addOptions();
    options.addOption([]const u8, "version", version);
    const options_mod = options.createModule();

    // Shared library with the C API, loaded by the Python bindings (python/).
    const lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "ztopo",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/c_api.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "ztopo", .module = mod },
                .{ .name = "build_options", .module = options_mod },
            },
        }),
    });
    b.installArtifact(lib);

    const exe = b.addExecutable(.{
        .name = "ztopo",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "ztopo", .module = mod },
                .{ .name = "zbiokit_traj", .module = traj_mod },
                .{ .name = "build_options", .module = options_mod },
            },
        }),
    });
    b.installArtifact(exe);

    const run_step = b.step("run", "Run ztopo");
    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    run_step.dependOn(&run_cmd.step);

    // Triangulation timings; always optimized unless -Doptimize says otherwise.
    const bench_exe = b.addExecutable(.{
        .name = "bench-triangulate",
        .root_module = b.createModule(.{
            .root_source_file = b.path("bench/triangulate.zig"),
            .target = target,
            .optimize = if (optimize == .debug) .fast else optimize,
            .imports = &.{.{ .name = "ztopo", .module = mod }},
        }),
    });
    const bench_step = b.step("bench-triangulate", "Time the regular triangulation (args after --)");
    const bench_cmd = b.addRunArtifact(bench_exe);
    bench_cmd.addPassthruArgs();
    bench_step.dependOn(&bench_cmd.step);

    const tests = b.addTest(.{ .root_module = mod });
    const exe_tests = b.addTest(.{ .root_module = exe.root_module });
    const lib_tests = b.addTest(.{ .root_module = lib.root_module });
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&b.addRunArtifact(tests).step);
    test_step.dependOn(&b.addRunArtifact(exe_tests).step);
    test_step.dependOn(&b.addRunArtifact(lib_tests).step);

    // The full near-degenerate families of the union-of-balls measure
    // against its quadrature reference (minutes in Debug).
    const heavy_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "test_options", .module = heavy_options.createModule() },
                .{ .name = "zbiokit_bcif", .module = bcif_mod },
            },
        }),
        .filters = &.{"against the reference"},
    });
    const measure_step = b.step("test-measure", "Run the full union-of-balls property tests");
    measure_step.dependOn(&b.addRunArtifact(heavy_tests).step);
}
