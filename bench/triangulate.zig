//! Timing of the regular triangulation alone (`zig build bench-triangulate`).
//!
//!   bench-triangulate [options] INPUT...
//!
//! INPUT is a structure file (PDB/mmCIF, optionally gzipped; heavy atoms,
//! default input options) or `random:N` (N balls uniform in a cube at
//! protein-like density, radii 1.2-2.0 A, fixed seed). Options:
//!
//!   --weights vdw|zero   weights r^2 from van der Waals radii (default) or 0
//!   --probe R            inflate every radius by R (default 0)
//!   --repeat K           best of K runs (default 3)
//!   --verify             also time `regular.verify`
//!   --unsorted           `Options.sort = false` (tetrahedra in any order)
//!
//! One TSV line per input: atoms, tetrahedra, redundant points, the best
//! triangulation time in ms, atoms per second, and the verify time.
const std = @import("std");
const ztopo = @import("ztopo");
const regular = ztopo.regular;

const Weights = enum { vdw, zero };

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);

    var weights_kind: Weights = .vdw;
    var probe: f64 = 0.0;
    var repeat: usize = 3;
    var do_verify = false;
    var sorted = true;
    var inputs: std.ArrayList([]const u8) = .empty;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--weights") and i + 1 < args.len) {
            i += 1;
            weights_kind = std.meta.stringToEnum(Weights, args[i]) orelse return usage();
        } else if (std.mem.eql(u8, a, "--probe") and i + 1 < args.len) {
            i += 1;
            probe = try std.fmt.parseFloat(f64, args[i]);
        } else if (std.mem.eql(u8, a, "--repeat") and i + 1 < args.len) {
            i += 1;
            repeat = @max(1, try std.fmt.parseInt(usize, args[i], 10));
        } else if (std.mem.eql(u8, a, "--verify")) {
            do_verify = true;
        } else if (std.mem.eql(u8, a, "--unsorted")) {
            sorted = false;
        } else if (std.mem.startsWith(u8, a, "--")) {
            return usage();
        } else {
            try inputs.append(arena, a);
        }
    }
    if (inputs.items.len == 0) return usage();

    var buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &buffer);
    const w = &stdout.interface;
    try w.print("input\tatoms\ttets\tredundant\ttriangulate_ms\tatoms_per_s\tverify_ms\n", .{});
    try w.flush();

    for (inputs.items) |input| {
        var points: std.ArrayList(regular.Vec3) = .empty;
        defer points.deinit(gpa);
        var radii: std.ArrayList(f64) = .empty;
        defer radii.deinit(gpa);
        if (std.mem.startsWith(u8, input, "random:")) {
            const n = try std.fmt.parseInt(usize, input["random:".len..], 10);
            var prng = std.Random.DefaultPrng.init(1);
            const r = prng.random();
            // About one heavy atom per 12 A^3, as in a protein.
            const side = std.math.cbrt(@as(f64, @floatFromInt(n)) * 12.0);
            for (0..n) |_| {
                try points.append(gpa, .{ r.float(f64) * side, r.float(f64) * side, r.float(f64) * side });
                try radii.append(gpa, 1.2 + 0.8 * r.float(f64));
            }
        } else {
            var s = try ztopo.input.readFile(gpa, io, input, .{});
            defer s.deinit(gpa);
            for (s.atoms) |atom| {
                try points.append(gpa, atom.pos);
                try radii.append(gpa, ztopo.radii.vdwRadius(atom.element).radius);
            }
        }
        const weights = try gpa.alloc(f64, points.items.len);
        defer gpa.free(weights);
        for (radii.items, weights) |rad, *wt| wt.* = switch (weights_kind) {
            .vdw => (rad + probe) * (rad + probe),
            .zero => 0.0,
        };

        var best: f64 = std.math.inf(f64);
        var tets: usize = 0;
        var redundant: usize = 0;
        var verify_ms: f64 = 0.0;
        for (0..repeat) |_| {
            const t0 = std.Io.Clock.awake.now(io);
            var tri = try regular.triangulate(gpa, points.items, weights, .{ .sort = sorted });
            const t1 = std.Io.Clock.awake.now(io);
            defer tri.deinit(gpa);
            best = @min(best, ms(t0, t1));
            tets = tri.tets.len;
            redundant = tri.redundant.len;
            if (do_verify) {
                const v0 = std.Io.Clock.awake.now(io);
                const report = try regular.verify(gpa, points.items, weights, tri.tets, ztopo.pipeline.verify_tolerance);
                const v1 = std.Io.Clock.awake.now(io);
                if (!report.ok()) std.debug.print("{s}: verify failed\n", .{input});
                verify_ms = if (verify_ms == 0.0) ms(v0, v1) else @min(verify_ms, ms(v0, v1));
            }
        }
        const n = points.items.len;
        try w.print("{s}\t{d}\t{d}\t{d}\t{d:.1}\t{d:.0}\t{d:.1}\n", .{
            std.fs.path.basename(input),
            n,
            tets,
            redundant,
            best,
            @as(f64, @floatFromInt(n)) / (best / 1000.0),
            verify_ms,
        });
        try w.flush();
    }
}

fn ms(t0: std.Io.Timestamp, t1: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
}

fn usage() error{Usage} {
    std.debug.print("usage: bench-triangulate [--weights vdw|zero] [--probe R] [--repeat K] [--verify] [--unsorted] FILE|random:N...\n", .{});
    return error.Usage;
}
