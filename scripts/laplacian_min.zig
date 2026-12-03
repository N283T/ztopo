//! Driver for scripts/compare_laplacian_min.py; not part of the build.
//!
//!   laplacian_min random SEEDS BALLS
//!       random weighted balls (as in the laplacian.zig tests): the smallest
//!       non-zero eigenvalue of L0, L1, L2 from `laplacian.smallestNonzero`
//!       against the dense spectrum, at every 4th distinct simplex value
//!       below the dense limit; one line per case
//!       `seed level k n zeros dense sparse rel_err` and a summary on stderr
//!   laplacian_min dump STRUCTURE LEVEL OUT_PREFIX
//!       writes the boundary matrices B1, B2, B3 of the all-atom alpha
//!       complex (vdW radii, probe 0) at LEVEL to OUT_PREFIX.B<j>.txt as
//!       `row col sign` lines (rows: (j-1)-simplices, columns: j-simplices,
//!       both numbered in filtration order, as laplacian.zig does), and
//!       prints `k n zeros min max seconds` for k = 0, 1, 2
//!   laplacian_min time STRUCTURE LEVEL K
//!       one `sparseSummary` of L_K, timed (run under /usr/bin/time -l for
//!       the peak memory)
//!
//! Build: zig build-exe -OReleaseFast --dep ztopo -Mroot=scripts/laplacian_min.zig -Mztopo=src/root.zig
const std = @import("std");
const ztopo = @import("ztopo");
const lap = ztopo.laplacian;
const Simplex = ztopo.persistence.Simplex;

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    var buffer: [64 * 1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(init.io, &buffer);
    const w = &stdout.interface;
    if (args.len == 4 and std.mem.eql(u8, args[1], "random")) {
        try random(init.gpa, w, try std.fmt.parseInt(u64, args[2], 10), try std.fmt.parseInt(usize, args[3], 10));
    } else if (args.len == 5 and std.mem.eql(u8, args[1], "dump")) {
        try dump(init.gpa, init.io, w, args[2], try std.fmt.parseFloat(f64, args[3]), args[4]);
    } else if (args.len == 5 and std.mem.eql(u8, args[1], "time")) {
        try time(init.gpa, init.io, w, args[2], try std.fmt.parseFloat(f64, args[3]), try std.fmt.parseInt(u8, args[4], 10));
    } else {
        std.debug.print("usage: laplacian_min random SEEDS BALLS | dump STRUCTURE LEVEL OUT_PREFIX | time STRUCTURE LEVEL K\n", .{});
        std.process.exit(2);
    }
    try w.flush();
}

fn random(gpa: std.mem.Allocator, w: *std.Io.Writer, seeds: u64, balls: usize) !void {
    var worst: f64 = 0.0;
    var cases: usize = 0;
    var with_kernel: [3]usize = @splat(0);
    var multi_component: usize = 0;
    var smallest: f64 = std.math.inf(f64);
    var failures: usize = 0;
    var dense_failures: usize = 0;
    for (1..seeds + 1) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        const side = 8.0 * std.math.cbrt(@as(f64, @floatFromInt(balls)) / 30.0);
        const pts = try gpa.alloc(ztopo.Vec3, balls);
        defer gpa.free(pts);
        const ws = try gpa.alloc(f64, balls);
        defer gpa.free(ws);
        for (pts, ws) |*p, *wt| {
            p.* = .{ r.float(f64) * side, r.float(f64) * side, r.float(f64) * side };
            const rad = 1.0 + r.float(f64) * 0.8;
            wt.* = rad * rad;
        }
        var an = try ztopo.analyzeWeighted(gpa, pts, ws);
        defer an.deinit(gpa);
        const simplices = an.filtration.simplices;

        var values: std.ArrayList(f64) = .empty;
        defer values.deinit(gpa);
        for (simplices) |s| try values.append(gpa, s.value);
        std.sort.pdq(f64, values.items, {}, std.sort.asc(f64));
        var levels: std.ArrayList(f64) = .empty;
        defer levels.deinit(gpa);
        var distinct: usize = 0;
        for (values.items, 0..) |x, i| {
            if (i > 0 and x == values.items[i - 1]) continue;
            if (distinct % 4 == 0) try levels.append(gpa, x);
            distinct += 1;
        }
        try levels.append(gpa, std.math.inf(f64));

        for (levels.items) |level| {
            const b = an.betti(level);
            for (0..3) |kk| {
                const k: u8 = @intCast(kk);
                var sp = lap.spectrum(gpa, simplices, k, level) catch |e| switch (e) {
                    error.TooLarge => continue,
                    error.NoConvergence => {
                        std.debug.print("DENSE FAILED: seed={d} level={d} k={d}\n", .{ seed, level, k });
                        dense_failures += 1;
                        continue;
                    },
                    else => return e,
                };
                defer sp.deinit(gpa);
                const dense = lap.summarize(sp.values, lap.default_zero_tol);
                if (dense.zeros != b[k]) return error.BettiMismatch;
                const sparse = lap.smallestNonzero(gpa, simplices, k, level, b[k]) catch |e| {
                    std.debug.print("FAILED {s}: seed={d} level={d} k={d} n={d} zeros={d} dense_min={e} dense_max={e}\n", .{ @errorName(e), seed, level, k, sp.values.len, b[k], dense.min, dense.max });
                    failures += 1;
                    continue;
                };
                if (dense.nonzero == 0) {
                    if (sparse != null) return error.UnexpectedValue;
                    continue;
                }
                const s = sparse.?;
                const err = @abs(s - dense.min) / dense.min;
                worst = @max(worst, err);
                smallest = @min(smallest, dense.min / dense.max);
                cases += 1;
                if (b[k] > 0) with_kernel[k] += 1;
                if (k == 0 and b[0] > 1) multi_component += 1;
                try w.print("{d} {d} {d} {d} {d} {e} {e} {e}\n", .{ seed, level, k, sp.values.len, b[k], dense.min, s, err });
            }
        }
    }
    std.debug.print(
        "cases={d} failures={d} dense_failures={d} worst_rel_err={e} kernel(k=1)={d} kernel(k=2)={d} disconnected(k=0)={d} smallest_min/max={e}\n",
        .{ cases, failures, dense_failures, worst, with_kernel[1], with_kernel[2], multi_component, smallest },
    );
}

const Loaded = struct {
    an: ztopo.Analysis,
    seconds: f64,
};

fn load(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !Loaded {
    var structure = try ztopo.input.readFile(gpa, io, path, .{});
    defer structure.deinit(gpa);
    const n = structure.atoms.len;
    const pts = try gpa.alloc(ztopo.Vec3, n);
    defer gpa.free(pts);
    const ws = try gpa.alloc(f64, n);
    defer gpa.free(ws);
    for (structure.atoms, pts, ws) |a, *p, *wt| {
        p.* = a.pos;
        wt.* = ztopo.radii.weight(ztopo.radii.vdwRadius(a.element).radius, 0.0);
    }
    const t0 = std.Io.Clock.awake.now(io);
    const an = try ztopo.analyzeWeighted(gpa, pts, ws);
    const t1 = std.Io.Clock.awake.now(io);
    std.debug.print("{s}: atoms={d} simplices={d} analysis_s={d:.2}\n", .{ path, n, an.filtration.simplices.len, seconds(t0.durationTo(t1)) });
    return .{ .an = an, .seconds = seconds(t0.durationTo(t1)) };
}

fn dump(gpa: std.mem.Allocator, io: std.Io, w: *std.Io.Writer, path: []const u8, level: f64, prefix: []const u8) !void {
    var loaded = try load(gpa, io, path);
    defer loaded.an.deinit(gpa);
    const simplices = loaded.an.filtration.simplices;

    // Local index of every simplex within its dimension at the level.
    var index: std.AutoHashMapUnmanaged([4]u32, u32) = .empty;
    defer index.deinit(gpa);
    var count: [4]u32 = @splat(0);
    for (simplices) |s| {
        if (s.value > level) continue;
        try index.put(gpa, s.vertices, count[s.dim]);
        count[s.dim] += 1;
    }
    for (1..4) |j| {
        const name = try std.fmt.allocPrint(gpa, "{s}.B{d}.txt", .{ prefix, j });
        defer gpa.free(name);
        const file = try std.Io.Dir.cwd().createFile(io, name, .{});
        defer file.close(io);
        var fbuf: [64 * 1024]u8 = undefined;
        var fw = file.writerStreaming(io, &fbuf);
        const out = &fw.interface;
        try out.print("{d} {d}\n", .{ count[j - 1], count[j] });
        for (simplices) |s| {
            if (s.dim != j or s.value > level) continue;
            const col = index.get(s.vertices).?;
            for (0..j + 1) |skip| {
                var face: [4]u32 = @splat(ztopo.persistence.no_vertex);
                var m: usize = 0;
                for (0..j + 1) |i| {
                    if (i == skip) continue;
                    face[m] = s.vertices[i];
                    m += 1;
                }
                const sign: i32 = if (skip % 2 == 0) 1 else -1;
                try out.print("{d} {d} {d}\n", .{ index.get(face).?, col, sign });
            }
        }
        try out.flush();
    }

    const b = loaded.an.betti(level);
    for (0..3) |kk| {
        const k: u8 = @intCast(kk);
        const t0 = std.Io.Clock.awake.now(io);
        const s = try lap.sparseSummary(gpa, simplices, k, level, b[k]);
        const t1 = std.Io.Clock.awake.now(io);
        try w.print("{d} {d} {d} {e} {e} {d:.3}\n", .{ k, count[k], b[k], s.min, s.max, seconds(t0.durationTo(t1)) });
    }
}

fn time(gpa: std.mem.Allocator, io: std.Io, w: *std.Io.Writer, path: []const u8, level: f64, k: u8) !void {
    var loaded = try load(gpa, io, path);
    defer loaded.an.deinit(gpa);
    const simplices = loaded.an.filtration.simplices;
    const b = loaded.an.betti(level);
    const t0 = std.Io.Clock.awake.now(io);
    const without = try lap.sparseSummaryWith(gpa, simplices, k, level, b[k], .{ .min = false });
    const t1 = std.Io.Clock.awake.now(io);
    const with = try lap.sparseSummary(gpa, simplices, k, level, b[k]);
    const t2 = std.Io.Clock.awake.now(io);
    try w.print(
        "k={d} n={d} zeros={d} min={e} max={e} summary_without_min_s={d:.3} summary_with_min_s={d:.3}\n",
        .{ k, with.zeros + with.nonzero, with.zeros, with.min, without.max, seconds(t0.durationTo(t1)), seconds(t1.durationTo(t2)) },
    );
}

fn seconds(d: std.Io.Duration) f64 {
    return @as(f64, @floatFromInt(d.nanoseconds)) / 1e9;
}
