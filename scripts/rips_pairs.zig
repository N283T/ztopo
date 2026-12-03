//! Print the persistence pairs of a Rips filtration, for scripts/compare_rips.py.
//!
//! Usage (from the repository root):
//!     zig run -O ReleaseFast --dep ztopo -Mroot=scripts/rips_pairs.zig -Mztopo=src/root.zig -- \
//!         [--fast] POINTS MAX_EDGE_LENGTH MAX_DIM [MAX_SIMPLICES]
//!
//! POINTS has one `x y z` per line (`#` starts a comment). Pairs go to stdout
//! as `dim<TAB>birth<TAB>death`; counts and timings go to stderr.
//!
//! By default the filtration is built (`rips.build`) and reduced with
//! `persistence.compute`, and every pair is printed. With `--fast` the pairs
//! come from `rips.pairs`, which reports only dimensions below MAX_DIM and
//! pairs with death > birth; MAX_SIMPLICES is then `Options.max_stored`.

const std = @import("std");
const ztopo = @import("ztopo");

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const gpa = init.gpa;
    const io = init.io;
    const args_z = try init.minimal.args.toSlice(arena);
    var args: []const []const u8 = @ptrCast(args_z);
    const fast = args.len > 1 and std.mem.eql(u8, args[1], "--fast");
    if (fast) args = args[1..];
    if (args.len < 4 or args.len > 5) {
        std.debug.print("usage: rips_pairs [--fast] POINTS MAX_EDGE_LENGTH MAX_DIM [MAX_SIMPLICES]\n", .{});
        std.process.exit(2);
    }

    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, args[1], arena, .unlimited);
    var points: std.ArrayList(ztopo.Vec3) = .empty;
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw| {
        const line = if (std.mem.indexOfScalar(u8, raw, '#')) |h| raw[0..h] else raw;
        var fields = std.mem.tokenizeAny(u8, line, " \t\r,");
        var p: ztopo.Vec3 = undefined;
        var k: usize = 0;
        while (fields.next()) |f| : (k += 1) {
            if (k == 3) return error.TooManyColumns;
            p[k] = try std.fmt.parseFloat(f64, f);
        }
        if (k == 0) continue;
        if (k != 3) return error.TooFewColumns;
        try points.append(arena, p);
    }

    var options: ztopo.rips.Options = .{
        .max_edge_length = try std.fmt.parseFloat(f64, args[2]),
        .max_dim = try std.fmt.parseInt(u8, args[3], 10),
    };
    if (args.len == 5) {
        const limit = try std.fmt.parseInt(usize, args[4], 10);
        options.max_simplices = limit;
        options.max_stored = limit;
    }

    var buffer: [64 * 1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &buffer);
    const w = &stdout.interface;

    if (fast) {
        const t0 = std.Io.Clock.awake.now(io);
        const pairs = try ztopo.rips.pairs(gpa, points.items, options);
        defer gpa.free(pairs);
        const t1 = std.Io.Clock.awake.now(io);
        for (pairs) |p| try w.print("{d}\t{e}\t{e}\n", .{ p.dim, p.birth, p.death });
        try w.flush();
        std.debug.print("points={d} pairs={d} persistence_ms={d:.1}\n", .{ points.items.len, pairs.len, ms(t0.durationTo(t1)) });
        return;
    }

    const t0 = std.Io.Clock.awake.now(io);
    var filtration = try ztopo.rips.build(gpa, points.items, options);
    defer filtration.deinit(gpa);
    const t1 = std.Io.Clock.awake.now(io);
    var homology = try ztopo.persistence.compute(gpa, filtration.simplices);
    defer homology.deinit(gpa);
    const t2 = std.Io.Clock.awake.now(io);

    for (homology.pairs) |p| try w.print("{d}\t{e}\t{e}\n", .{ p.dim, p.birth, p.death });
    try w.flush();

    const c = filtration.counts;
    std.debug.print(
        "points={d} edges={d} triangles={d} tetrahedra={d} total={d} build_ms={d:.1} persistence_ms={d:.1}\n",
        .{
            c.vertices,               c.edges,
            c.triangles,              c.tetrahedra,
            filtration.simplices.len, ms(t0.durationTo(t1)),
            ms(t1.durationTo(t2)),
        },
    );
}

fn ms(d: std.Io.Duration) f64 {
    return @as(f64, @floatFromInt(d.nanoseconds)) / 1e6;
}
