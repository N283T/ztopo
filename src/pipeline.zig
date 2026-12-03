//! End-to-end analysis: balls -> regular triangulation -> alpha filtration ->
//! persistent homology.

const std = @import("std");
const Allocator = std.mem.Allocator;
const regular = @import("regular.zig");
const alpha = @import("alpha.zig");
const persistence = @import("persistence.zig");

pub const Vec3 = regular.Vec3;

pub const Analysis = struct {
    triangulation: regular.Triangulation,
    filtration: alpha.Filtration,
    homology: persistence.Result,
    /// Local regularity check of the triangulation.
    report: regular.Report,

    pub fn deinit(self: *Analysis, allocator: Allocator) void {
        self.triangulation.deinit(allocator);
        self.filtration.deinit(allocator);
        self.homology.deinit(allocator);
        self.* = undefined;
    }

    /// Betti numbers of the union of balls grown to squared radius `w + alpha_value`.
    pub fn betti(self: Analysis, alpha_value: f64) [3]u32 {
        return persistence.betti(self.homology.pairs, alpha_value);
    }
};

pub const Error = regular.Error || persistence.Error;

/// Analyze weighted points. `weights[i]` is the squared radius of ball `i`.
pub fn analyzeWeighted(allocator: Allocator, points: []const Vec3, weights: []const f64) Error!Analysis {
    return analyzeWeightedWith(allocator, points, weights, .{});
}

/// Like `analyzeWeighted`, with options for the homology computation (for
/// example keeping representative cycles).
pub fn analyzeWeightedWith(
    allocator: Allocator,
    points: []const Vec3,
    weights: []const f64,
    homology_options: persistence.Options,
) Error!Analysis {
    var tri = try regular.triangulate(allocator, points, weights, .{});
    errdefer tri.deinit(allocator);
    const report = try regular.verify(allocator, points, weights, tri.tets, verify_tolerance);
    var filtration = try alpha.buildCells(allocator, points, weights, tri.cells(), tri.dim);
    errdefer filtration.deinit(allocator);
    const homology = try persistence.computeWithOptions(allocator, filtration.simplices, homology_options);
    return .{ .triangulation = tri, .filtration = filtration, .homology = homology, .report = report };
}

/// Power excess (Angstrom^2) below which a face counts as irregular.
pub const verify_tolerance: f64 = 1e-5;

/// Analyze balls given by radii, each inflated by `probe`.
pub fn analyze(allocator: Allocator, points: []const Vec3, radii: []const f64, probe: f64) Error!Analysis {
    return analyzeWith(allocator, points, radii, probe, .{});
}

/// Like `analyze`, with options for the homology computation.
pub fn analyzeWith(
    allocator: Allocator,
    points: []const Vec3,
    radii: []const f64,
    probe: f64,
    homology_options: persistence.Options,
) Error!Analysis {
    if (points.len != radii.len) return error.InsufficientPoints;
    const weights = try allocator.alloc(f64, radii.len);
    defer allocator.free(weights);
    for (radii, weights) |r, *w| w.* = (r + probe) * (r + probe);
    return analyzeWeightedWith(allocator, points, weights, homology_options);
}

/// Radius-scale view of an alpha value for a reference ball radius:
/// the radius the reference ball has at that level, or 0 below `-r^2`.
pub fn alphaToRadius(alpha_value: f64, reference_radius: f64) f64 {
    const s = reference_radius * reference_radius + alpha_value;
    return if (s > 0.0) @sqrt(s) else 0.0;
}

// ===== Tests =====

const testing = std.testing;

fn countLongLived(pairs: []const persistence.Pair, dim: u8, min_persistence: f64) u32 {
    var n: u32 = 0;
    for (pairs) |p| {
        if (p.dim == dim and p.death - p.birth > min_persistence) n += 1;
    }
    return n;
}

const Rng = struct {
    state: u64,
    fn next(self: *Rng) f64 {
        self.state = self.state *% 6364136223846793005 +% 1442695040888963407;
        return @as(f64, @floatFromInt(self.state >> 11)) / @as(f64, 1 << 53);
    }
};

test "ring of balls has one loop" {
    const allocator = testing.allocator;
    // 12 balls of radius 1.5 on a circle of radius 5 (neighbor distance
    // about 2.59, so they overlap), nudged off-plane so the input is
    // full-dimensional.
    var pts: [12]Vec3 = undefined;
    var radii: [12]f64 = undefined;
    var rng = Rng{ .state = 3 };
    for (&pts, &radii, 0..) |*p, *r, i| {
        const a = 2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / 12.0;
        p.* = .{ 5.0 * @cos(a), 5.0 * @sin(a), (rng.next() - 0.5) * 0.2 };
        r.* = 1.5;
    }
    var an = try analyze(allocator, &pts, &radii, 0.0);
    defer an.deinit(allocator);
    try testing.expect(an.report.ok());
    try testing.expectEqual([3]u32{ 1, 1, 0 }, an.betti(0.0));
    // Before the balls touch: 12 components. After the hole fills: a blob.
    try testing.expectEqual([3]u32{ 12, 0, 0 }, an.betti(-1.0));
    try testing.expectEqual([3]u32{ 1, 0, 0 }, an.betti(30.0));
    try testing.expectEqual(@as(u32, 1), countLongLived(an.homology.pairs, 1, 5.0));
}

test "hollow shell of balls has one void" {
    const allocator = testing.allocator;
    // Fibonacci sphere of radius 6 with 120 balls of radius 1.6.
    const n = 120;
    var pts: [n]Vec3 = undefined;
    var radii: [n]f64 = undefined;
    const golden = std.math.pi * (3.0 - @sqrt(5.0));
    for (&pts, &radii, 0..) |*p, *r, i| {
        const fi: f64 = @floatFromInt(i);
        const z = 1.0 - 2.0 * (fi + 0.5) / @as(f64, n);
        const rho = @sqrt(1.0 - z * z);
        const th = golden * fi;
        p.* = .{ 6.0 * rho * @cos(th), 6.0 * rho * @sin(th), 6.0 * z };
        r.* = 1.6;
    }
    var an = try analyze(allocator, &pts, &radii, 0.0);
    defer an.deinit(allocator);
    try testing.expect(an.report.ok());
    try testing.expectEqual([3]u32{ 1, 0, 1 }, an.betti(0.0));
    try testing.expectEqual(@as(u32, 1), countLongLived(an.homology.pairs, 2, 5.0));
    // The void dies when the grown balls reach the center: 36 - 1.6^2.
    for (an.homology.pairs) |p| {
        if (p.dim == 2 and p.death - p.birth > 5.0) {
            try testing.expectApproxEqAbs(@as(f64, 36.0 - 1.6 * 1.6), p.death, 0.5);
        }
    }
}

test "random balls: Euler characteristic matches at every level" {
    const allocator = testing.allocator;
    var rng = Rng{ .state = 2026 };
    var pts: [150]Vec3 = undefined;
    var radii: [150]f64 = undefined;
    for (&pts, &radii) |*p, *r| {
        p.* = .{ rng.next() * 12.0, rng.next() * 12.0, rng.next() * 12.0 };
        r.* = 1.2 + rng.next() * 0.8;
    }
    var an = try analyze(allocator, &pts, &radii, 0.0);
    defer an.deinit(allocator);
    try testing.expect(an.report.ok());

    const levels = [_]f64{ -2.0, -0.5, 0.0, 0.7, 2.0, 5.0, 1e9 };
    for (levels) |level| {
        var chi: i64 = 0;
        for (an.filtration.simplices) |s| {
            if (s.value <= level) chi += if (s.dim % 2 == 0) 1 else -1;
        }
        const b = an.betti(level);
        try testing.expectEqual(chi, @as(i64, b[0]) - @as(i64, b[1]) + @as(i64, b[2]));
    }
    // The full triangulation is a convex ball.
    try testing.expectEqual([3]u32{ 1, 0, 0 }, an.betti(1e9));
}

test "alphaToRadius" {
    try testing.expectApproxEqAbs(@as(f64, 2.0), alphaToRadius(3.0, 1.0), 1e-12);
    try testing.expectEqual(@as(f64, 0.0), alphaToRadius(-2.0, 1.0));
}

test "planar ring of balls has one loop" {
    const allocator = testing.allocator;
    // The same ring exactly in the plane z = 2: the complex is the planar
    // alpha complex, without tetrahedra.
    var pts: [12]Vec3 = undefined;
    for (&pts, 0..) |*p, i| {
        const t = 2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / 12.0;
        p.* = .{ 5.0 * @cos(t), 5.0 * @sin(t), 2.0 };
    }
    const rs: [12]f64 = @splat(1.5);
    var a = try analyze(allocator, &pts, &rs, 0.0);
    defer a.deinit(allocator);
    try testing.expectEqual(@as(u8, 2), a.triangulation.dim);
    try testing.expectEqual(@as(u32, 0), a.filtration.counts.tetrahedra);
    try testing.expectEqual([3]u32{ 1, 1, 0 }, a.betti(0.0));
    try testing.expect(a.report.ok());
}

test "one and two balls" {
    const allocator = testing.allocator;
    const pts = [_]Vec3{ .{ 0, 0, 0 }, .{ 2, 0, 0 } };
    var one = try analyze(allocator, pts[0..1], &.{1.5}, 0.0);
    defer one.deinit(allocator);
    try testing.expectEqual(@as(usize, 1), one.homology.pairs.len);
    try testing.expectEqual([3]u32{ 1, 0, 0 }, one.betti(0.0));

    var two = try analyze(allocator, &pts, &.{ 1.5, 1.5 }, 0.0);
    defer two.deinit(allocator);
    // The balls of squared radius 2.25 + alpha touch at alpha = -1.25.
    try testing.expectEqual([3]u32{ 2, 0, 0 }, two.betti(-1.5));
    try testing.expectEqual([3]u32{ 1, 0, 0 }, two.betti(-1.0));
}
