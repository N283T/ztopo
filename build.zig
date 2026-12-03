const std = @import("std");

const version = "0.0.1";

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const mod = b.addModule("ztopo", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
    });

    // Only the CLI reads trajectories. `io_only` exposes just ztraj's
    // `ztraj-io` module, so ztraj's own (lazy) zsasa dependency is never
    // fetched.
    const ztraj_io = b.dependency("ztraj", .{
        .target = target,
        .optimize = optimize,
        .io_only = true,
    }).module("ztraj-io");

    const options = b.addOptions();
    options.addOption([]const u8, "version", version);

    const exe = b.addExecutable(.{
        .name = "ztopo",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "ztopo", .module = mod },
                .{ .name = "ztraj-io", .module = ztraj_io },
                .{ .name = "build_options", .module = options.createModule() },
            },
        }),
    });
    b.installArtifact(exe);

    const run_step = b.step("run", "Run ztopo");
    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    run_step.dependOn(&run_cmd.step);

    const tests = b.addTest(.{ .root_module = mod });
    const exe_tests = b.addTest(.{ .root_module = exe.root_module });
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&b.addRunArtifact(tests).step);
    test_step.dependOn(&b.addRunArtifact(exe_tests).step);
}
