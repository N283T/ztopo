//! Driver for scripts/compare_distance.py; not part of the build.
//!
//!   distance_check <file>   diagrams as lines "a|b birth death" (death may
//!                           be inf); prints bottleneck, W1, W2 and sliced
//!                           Wasserstein (50 directions) of dimension 1
//!   distance_check bench    timings on random diagrams
//!
//! Build: zig build-exe -OReleaseFast --dep ztopo -Mroot=scripts/distance_check.zig -Mztopo=src/root.zig
const std = @import("std");
const ztopo = @import("ztopo");
const distance = ztopo.distance;
const Pair = ztopo.persistence.Pair;

fn pair(birth: f64, death: f64) Pair {
    const death_simplex: u32 = if (std.math.isInf(death)) std.math.maxInt(u32) else 0;
    return .{ .dim = 1, .birth = birth, .death = death, .birth_simplex = 0, .death_simplex = death_simplex };
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 2) {
        std.debug.print("usage: distance_check <file> | bench\n", .{});
        std.process.exit(2);
    }
    var buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(init.io, &buffer);
    const w = &stdout.interface;
    if (std.mem.eql(u8, args[1], "bench")) {
        try bench(init.gpa, init.io, w);
    } else {
        try check(arena, init.io, args[1], w);
    }
    try w.flush();
}

fn check(arena: std.mem.Allocator, io: std.Io, path: []const u8, w: *std.Io.Writer) !void {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .unlimited);
    var a: std.ArrayList(Pair) = .empty;
    var b: std.ArrayList(Pair) = .empty;
    var lines = std.mem.tokenizeScalar(u8, bytes, '\n');
    while (lines.next()) |line| {
        var fields = std.mem.tokenizeScalar(u8, line, ' ');
        const side = fields.next() orelse continue;
        const p = pair(try std.fmt.parseFloat(f64, fields.next().?), try std.fmt.parseFloat(f64, fields.next().?));
        try (if (side[0] == 'a') &a else &b).append(arena, p);
    }
    const bn = try distance.bottleneck(arena, a.items, b.items, 1);
    const w1 = try distance.wasserstein(arena, a.items, b.items, 1, 1.0);
    const w2 = try distance.wasserstein(arena, a.items, b.items, 1, 2.0);
    const sw = try distance.slicedWasserstein(arena, a.items, b.items, 1, 50);
    try w.print("{d:.17} {d:.17} {d:.17} {d:.17}\n", .{ bn, w1, w2, sw });
}

fn randomDiagram(allocator: std.mem.Allocator, random: std.Random, n: usize) ![]Pair {
    const out = try allocator.alloc(Pair, n);
    for (out) |*p| {
        const b = random.float(f64) * 10.0;
        // Mostly short-lived points near the diagonal, as in real diagrams.
        const l = random.float(f64) * random.float(f64) * 3.0;
        p.* = pair(b, b + l);
    }
    return out;
}

fn seconds(io: std.Io, start: std.Io.Timestamp) f64 {
    const ns = start.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
    return @as(f64, @floatFromInt(ns)) / 1e9;
}

fn bench(gpa: std.mem.Allocator, io: std.Io, w: *std.Io.Writer) !void {
    var prng = std.Random.DefaultPrng.init(1);
    const random = prng.random();
    try w.print("n\tbottleneck_s\tW1_s\tW2_s\tsliced100_s\n", .{});
    for ([_]usize{ 100, 1000, 2000, 5000 }) |n| {
        const a = try randomDiagram(gpa, random, n);
        defer gpa.free(a);
        const b = try randomDiagram(gpa, random, n);
        defer gpa.free(b);
        var t = std.Io.Timestamp.now(io, .awake);
        const bn = try distance.bottleneck(gpa, a, b, 1);
        const t_bn = seconds(io, t);
        var t_w1: f64 = std.math.nan(f64);
        var t_w2: f64 = std.math.nan(f64);
        if (2 * n <= distance.max_wasserstein_points) {
            t = std.Io.Timestamp.now(io, .awake);
            _ = try distance.wasserstein(gpa, a, b, 1, 1.0);
            t_w1 = seconds(io, t);
            t = std.Io.Timestamp.now(io, .awake);
            _ = try distance.wasserstein(gpa, a, b, 1, 2.0);
            t_w2 = seconds(io, t);
        }
        t = std.Io.Timestamp.now(io, .awake);
        _ = try distance.slicedWasserstein(gpa, a, b, 1, 100);
        const t_sw = seconds(io, t);
        try w.print("{d}\t{d:.4}\t{d:.4}\t{d:.4}\t{d:.4}\t(bottleneck {d:.6})\n", .{ n, t_bn, t_w1, t_w2, t_sw, bn });
        try w.flush();
    }
    // Coordinates on a coarse grid: many ties and dense neighbourhoods.
    for ([_]usize{ 1000, 5000 }) |n| {
        const a = try randomDiagram(gpa, random, n);
        defer gpa.free(a);
        const b = try randomDiagram(gpa, random, n);
        defer gpa.free(b);
        for (a) |*p| p.* = pair(@round(p.birth * 4.0) / 4.0, @round(p.death * 4.0) / 4.0);
        for (b) |*p| p.* = pair(@round(p.birth * 4.0) / 4.0, @round(p.death * 4.0) / 4.0);
        const t = std.Io.Timestamp.now(io, .awake);
        const bn = try distance.bottleneck(gpa, a, b, 1);
        try w.print("{d} (grid)\t{d:.4}\t-\t-\t-\t(bottleneck {d:.6})\n", .{ n, seconds(io, t), bn });
        try w.flush();
    }
}
