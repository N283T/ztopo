//! Driver for scripts/compare_coeff.py; not part of the build.
//!
//!   coeff_pairs alpha XYZR            weighted alpha filtration (w = r^2) of
//!                                     the balls in XYZR, one simplex per line
//!                                     as `value v0 [v1 ...]`, in filtration order
//!   coeff_pairs pairs SIMPLICES P     persistence pairs over Z/P of a simplex
//!                                     list in that format (taken in the given
//!                                     order) as `dim<TAB>birth<TAB>death`
//!   coeff_pairs bench XYZR P REPEATS  best-of-REPEATS persistence time over
//!                                     Z/2 and Z/P on the alpha filtration
//!
//! Values are printed with the shortest representation that round-trips.
//!
//! Build: zig build-exe -OReleaseFast --dep ztopo -Mroot=scripts/coeff_pairs.zig -Mztopo=src/root.zig
const std = @import("std");
const ztopo = @import("ztopo");
const persistence = ztopo.persistence;

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const gpa = init.gpa;
    const io = init.io;
    const args_z = try init.minimal.args.toSlice(arena);
    const args: []const []const u8 = @ptrCast(args_z);

    var buffer: [64 * 1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &buffer);
    const w = &stdout.interface;

    if (args.len == 3 and std.mem.eql(u8, args[1], "alpha")) {
        var an = try analyzeXyzr(gpa, arena, io, args[2]);
        defer an.deinit(gpa);
        for (an.filtration.simplices) |s| {
            try w.print("{e}", .{s.value});
            for (s.vertices[0 .. @as(usize, s.dim) + 1]) |v| try w.print(" {d}", .{v});
            try w.writeByte('\n');
        }
    } else if (args.len == 4 and std.mem.eql(u8, args[1], "pairs")) {
        const simplices = try readSimplices(arena, io, args[2]);
        const p = try std.fmt.parseInt(u16, args[3], 10);
        const t0 = std.Io.Clock.awake.now(io);
        var res = try persistence.computeWithOptions(gpa, simplices, .{ .coefficient = p });
        defer res.deinit(gpa);
        const t1 = std.Io.Clock.awake.now(io);
        for (res.pairs) |pr| try w.print("{d}\t{e}\t{e}\n", .{ pr.dim, pr.birth, pr.death });
        std.debug.print("simplices={d} pairs={d} p={d} persistence_ms={d:.1}\n", .{
            simplices.len, res.pairs.len, p, ms(t0.durationTo(t1)),
        });
    } else if (args.len == 5 and std.mem.eql(u8, args[1], "bench")) {
        var an = try analyzeXyzr(gpa, arena, io, args[2]);
        defer an.deinit(gpa);
        const p = try std.fmt.parseInt(u16, args[3], 10);
        const repeats = try std.fmt.parseInt(usize, args[4], 10);
        const simplices = an.filtration.simplices;
        try w.print("simplices={d}\n", .{simplices.len});
        for ([_]u16{ 2, p }) |coefficient| {
            var best: f64 = std.math.inf(f64);
            var n_pairs: usize = 0;
            for (0..repeats) |_| {
                const t0 = std.Io.Clock.awake.now(io);
                var res = try persistence.computeWithOptions(gpa, simplices, .{ .coefficient = coefficient });
                const t1 = std.Io.Clock.awake.now(io);
                n_pairs = res.pairs.len;
                res.deinit(gpa);
                best = @min(best, ms(t0.durationTo(t1)));
            }
            try w.print("p={d} pairs={d} best_ms={d:.2}\n", .{ coefficient, n_pairs, best });
        }
    } else {
        std.debug.print("usage: coeff_pairs alpha XYZR | pairs SIMPLICES P | bench XYZR P REPEATS\n", .{});
        std.process.exit(2);
    }
    try w.flush();
}

fn analyzeXyzr(gpa: std.mem.Allocator, arena: std.mem.Allocator, io: std.Io, path: []const u8) !ztopo.Analysis {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .unlimited);
    var points: std.ArrayList(ztopo.Vec3) = .empty;
    var weights: std.ArrayList(f64) = .empty;
    var lines = std.mem.tokenizeScalar(u8, bytes, '\n');
    while (lines.next()) |raw| {
        const line = if (std.mem.indexOfScalar(u8, raw, '#')) |h| raw[0..h] else raw;
        var fields = std.mem.tokenizeAny(u8, line, " \t\r");
        var row: [4]f64 = undefined;
        var k: usize = 0;
        while (fields.next()) |f| : (k += 1) {
            if (k == 4) return error.TooManyColumns;
            row[k] = try std.fmt.parseFloat(f64, f);
        }
        if (k == 0) continue;
        if (k != 4) return error.TooFewColumns;
        try points.append(arena, .{ row[0], row[1], row[2] });
        try weights.append(arena, row[3] * row[3]);
    }
    return ztopo.analyzeWeighted(gpa, points.items, weights.items);
}

fn readSimplices(arena: std.mem.Allocator, io: std.Io, path: []const u8) ![]persistence.Simplex {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .unlimited);
    var out: std.ArrayList(persistence.Simplex) = .empty;
    var lines = std.mem.tokenizeScalar(u8, bytes, '\n');
    while (lines.next()) |line| {
        var fields = std.mem.tokenizeAny(u8, line, " \t\r");
        const value = try std.fmt.parseFloat(f64, fields.next() orelse continue);
        var s: persistence.Simplex = .{ .dim = 0, .vertices = @splat(persistence.no_vertex), .value = value };
        var k: usize = 0;
        while (fields.next()) |f| : (k += 1) {
            if (k == 4) return error.TooManyVertices;
            s.vertices[k] = try std.fmt.parseInt(u32, f, 10);
        }
        if (k == 0) return error.NoVertices;
        s.dim = @intCast(k - 1);
        try out.append(arena, s);
    }
    return out.items;
}

fn ms(d: std.Io.Duration) f64 {
    return @as(f64, @floatFromInt(d.nanoseconds)) / 1e6;
}
