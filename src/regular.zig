//! Weighted Delaunay (regular) triangulation of weighted points in 3D.
//!
//! Each point `p` with weight `w` (for a ball, `w = r^2`) is lifted to
//! `(p, |p|^2 - w)` in 4D. The lower convex hull of the lifted points projects
//! to the regular triangulation. Points whose lift is not a vertex of the
//! lower hull are redundant: their power cell is empty.
//!
//! The lifted coordinates are computed once in floating point (with a small
//! deterministic weight perturbation) and every combinatorial decision is an
//! exact predicate on those f64 values: the hull's "above facet" test, the
//! orientation of its first simplex, and the lower-facet test, which is the
//! exact orientation of the tetrahedron's input points. The result is the
//! regular triangulation of the input points for weights within the
//! perturbation (plus one rounding of the lift) of the given ones.
//! Remaining ties (an exact zero after perturbation) are resolved by the hull
//! treating a point on a facet's hyperplane as not above it; see `triangulate`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const quickhull = @import("quickhull4d.zig");
const predicates = @import("predicates.zig");

pub const Vec3 = [3]f64;

pub const Triangulation = struct {
    /// Tetrahedra as ascending vertex indices into the input.
    tets: [][4]u32,
    /// Indices of points that are not vertices of the triangulation, ascending.
    redundant: []u32,

    pub fn deinit(self: *Triangulation, allocator: Allocator) void {
        allocator.free(self.tets);
        allocator.free(self.redundant);
        self.* = undefined;
    }
};

pub const Error = error{
    /// Fewer than 5 points, or mismatched slice lengths.
    InsufficientPoints,
    /// Points are (numerically) coplanar or otherwise not full-dimensional.
    DegenerateInput,
    NonFiniteInput,
} || Allocator.Error;

fn sub(a: Vec3, b: Vec3) Vec3 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

fn dot(a: Vec3, b: Vec3) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

fn det3(a: Vec3, b: Vec3, c: Vec3) f64 {
    return a[0] * (b[1] * c[2] - b[2] * c[1]) -
        a[1] * (b[0] * c[2] - b[2] * c[0]) +
        a[2] * (b[0] * c[1] - b[1] * c[0]);
}

/// Six times the signed volume of the tetrahedron.
pub fn volume6(a: Vec3, b: Vec3, c: Vec3, d: Vec3) f64 {
    return det3(sub(b, a), sub(c, a), sub(d, a));
}

/// Smallest sphere orthogonal to up to four weighted points: its center lies
/// in their affine hull and `|c - p_i|^2 - w_i = power` for all of them.
/// For a ball of weight `r^2`, `power` is the alpha value at which the
/// simplex's balls first share a common point of their power cells.
pub const OrthoSphere = struct {
    center: Vec3,
    power: f64,

    /// Power distance of a weighted point to this sphere, minus `power`.
    /// Negative means the point is inside (conflicts with) the sphere.
    pub fn excess(self: OrthoSphere, p: Vec3, w: f64) f64 {
        const d = sub(p, self.center);
        return dot(d, d) - w - self.power;
    }
};

/// Returns null when the points are affinely dependent.
pub fn orthoSphere(pts: []const Vec3, ws: []const f64) ?OrthoSphere {
    std.debug.assert(pts.len >= 1 and pts.len <= 4 and pts.len == ws.len);
    const k = pts.len - 1;
    const p0 = pts[0];
    if (k == 0) return .{ .center = p0, .power = -ws[0] };

    // Unknown c = p0 + sum_j l_j e_j with e_j = p_j - p0.
    // Conditions: 2 e_i . (c - p0) = |e_i|^2 - (w_i - w_0).
    var e: [3]Vec3 = undefined;
    var m: [3][4]f64 = undefined;
    for (0..k) |i| e[i] = sub(pts[i + 1], p0);
    var scale: f64 = 0.0;
    for (0..k) |i| {
        for (0..k) |j| m[i][j] = 2.0 * dot(e[i], e[j]);
        m[i][k] = dot(e[i], e[i]) - (ws[i + 1] - ws[0]);
        scale = @max(scale, m[i][i]);
    }
    // Gaussian elimination with partial pivoting on a k x k system.
    var det_scale: f64 = 1.0;
    for (0..k) |col| {
        var piv = col;
        for (col + 1..k) |r| {
            if (@abs(m[r][col]) > @abs(m[piv][col])) piv = r;
        }
        if (@abs(m[piv][col]) <= 1e-14 * scale * det_scale) return null;
        det_scale = @min(det_scale, @abs(m[piv][col]) / scale);
        if (piv != col) std.mem.swap([4]f64, &m[piv], &m[col]);
        for (col + 1..k) |r| {
            const f = m[r][col] / m[col][col];
            for (col..k + 1) |c| m[r][c] -= f * m[col][c];
        }
    }
    var l: [3]f64 = undefined;
    var i: usize = k;
    while (i > 0) {
        i -= 1;
        var s = m[i][k];
        for (i + 1..k) |j| s -= m[i][j] * l[j];
        l[i] = s / m[i][i];
    }
    var d: Vec3 = .{ 0, 0, 0 };
    for (0..k) |j| {
        for (0..3) |a| d[a] += l[j] * e[j][a];
    }
    return .{
        .center = .{ p0[0] + d[0], p0[1] + d[1], p0[2] + d[2] },
        .power = dot(d, d) - ws[0],
    };
}

pub const Options = struct {
    /// Amplitude (Angstrom^2) of a deterministic per-point perturbation of the
    /// weights, used to break cospherical ties so that the triangulation is
    /// unique. Without it, a point exactly on the orthosphere of others is
    /// dropped (reported redundant) or kept depending on insertion order. The
    /// result is the regular triangulation of weights within this distance of
    /// the input. Set to 0 to disable.
    perturbation: f64 = 1e-7,
};

/// Uniform value in [-1, 1) from a point index (splitmix64).
fn jitter(i: usize) f64 {
    var z: u64 = @as(u64, i) +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    z ^= z >> 31;
    return @as(f64, @floatFromInt(z >> 11)) / @as(f64, 1 << 52) - 1.0;
}

/// Regular triangulation of `points` with `weights` (same length).
///
/// The hull input is fixed once: point i lifts to `(p_i, h_i)` with
/// `h_i = (|p_i - c|^2 - w_i + perturbation * jitter(i)) / s`, evaluated in
/// f64, where `c` is the centroid and `s` the extent if above 1 (shifting the lift by an
/// affine function of p and scaling it leaves the hull's combinatorics
/// unchanged; it only makes the floating-point filter succeed more often).
/// The xyz coordinates are the input points themselves, so tetrahedron
/// orientations are exact for the input. All predicates are exact on these
/// values. A lifted point exactly on the lower hull without being one of its
/// vertices is reported redundant; with the default perturbation this needs
/// an exact coincidence of perturbed weights.
pub fn triangulate(allocator: Allocator, points: []const Vec3, weights: []const f64, options: Options) Error!Triangulation {
    const n = points.len;
    if (n != weights.len or n < 5) return error.InsufficientPoints;

    // Lift relative to the centroid: the lift changes by an affine function,
    // so the hull is combinatorially unchanged while magnitudes shrink.
    var c: Vec3 = .{ 0, 0, 0 };
    for (points, weights) |p, w| {
        if (!std.math.isFinite(p[0] + p[1] + p[2] + w)) return error.NonFiniteInput;
        for (0..3) |a| c[a] += p[a];
    }
    for (0..3) |a| c[a] /= @floatFromInt(n);

    const lifted = try allocator.alloc(quickhull.Vec4, n);
    defer allocator.free(lifted);
    var extent: f64 = 0.0;
    for (points, weights, lifted, 0..) |p, w, *l, i| {
        const q = sub(p, c);
        l.* = .{ p[0], p[1], p[2], dot(q, q) - w + options.perturbation * jitter(i) };
        for (q) |x| extent = @max(extent, @abs(x));
    }
    // Scale the lifted coordinate to the range of the others (qhull's Qbb).
    // The predicates are exact either way; this keeps the floating-point
    // distances used to pick the next hull point well balanced.
    if (extent > 1.0) {
        for (lifted) |*l| l[3] /= extent;
    }

    var hull = quickhull.buildHull(allocator, lifted) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InsufficientPoints => return error.InsufficientPoints,
        error.DegenerateInput => return error.DegenerateInput,
    };
    defer hull.deinit();

    var tets: std.ArrayList([4]u32) = .empty;
    errdefer tets.deinit(allocator);
    const used = try allocator.alloc(bool, n);
    defer allocator.free(used);
    @memset(used, false);

    for (hull.facets) |f| {
        var v = f.vertices;
        // The outward normal's lifted component is the orientation of the
        // projected tetrahedron (the facet's vertex order makes outside
        // positive). Lower facets have it negative; zero is a vertical facet,
        // whose projection is flat.
        if (predicates.orient3d(points[v[0]], points[v[1]], points[v[2]], points[v[3]]) >= 0) continue;
        std.mem.sort(u32, &v, {}, std.sort.asc(u32));
        try tets.append(allocator, v);
        for (v) |vi| used[vi] = true;
    }
    if (tets.items.len == 0) return error.DegenerateInput;

    std.mem.sort([4]u32, tets.items, {}, lessTet);

    var redundant: std.ArrayList(u32) = .empty;
    errdefer redundant.deinit(allocator);
    for (used, 0..) |u, i| {
        if (!u) try redundant.append(allocator, @intCast(i));
    }

    const tets_owned = try tets.toOwnedSlice(allocator);
    errdefer allocator.free(tets_owned);
    return .{ .tets = tets_owned, .redundant = try redundant.toOwnedSlice(allocator) };
}

fn lessTet(_: void, a: [4]u32, b: [4]u32) bool {
    return std.mem.order(u32, &a, &b) == .lt;
}

pub const Report = struct {
    /// Triangles shared by more than two tetrahedra (must be 0).
    non_manifold_faces: u32 = 0,
    /// Interior triangles whose two tetrahedra lie on the same side (must be 0).
    overlapping_pairs: u32 = 0,
    /// Interior triangles violating local regularity beyond tolerance.
    irregular_faces: u32 = 0,
    /// Triangles with a single tetrahedron (the boundary of the hull).
    boundary_faces: u32 = 0,
    /// Most negative power excess found over interior faces.
    worst_excess: f64 = 0.0,

    pub fn ok(self: Report) bool {
        return self.non_manifold_faces == 0 and self.overlapping_pairs == 0 and self.irregular_faces == 0;
    }
};

/// Check that the tetrahedra form a locally regular triangulation: every
/// interior triangle has exactly two tetrahedra on opposite sides, and each
/// opposite vertex is outside the other's orthosphere. Local regularity of a
/// triangulation of the convex hull implies global regularity.
pub fn verify(
    allocator: Allocator,
    points: []const Vec3,
    weights: []const f64,
    tets: []const [4]u32,
    tol: f64,
) Allocator.Error!Report {
    const Side = struct { tet: [2]u32, opp: [2]u32, count: u32 };
    var faces: std.AutoHashMapUnmanaged([3]u32, Side) = .empty;
    defer faces.deinit(allocator);
    try faces.ensureTotalCapacity(allocator, @intCast(tets.len * 2 + 4));

    var report: Report = .{};
    for (tets, 0..) |t, ti| {
        for (0..4) |skip| {
            var key: [3]u32 = undefined;
            var k: usize = 0;
            for (0..4) |j| {
                if (j == skip) continue;
                key[k] = t[j];
                k += 1;
            }
            const gop = try faces.getOrPut(allocator, key);
            if (!gop.found_existing) gop.value_ptr.* = .{ .tet = .{ 0, 0 }, .opp = .{ 0, 0 }, .count = 0 };
            const s = gop.value_ptr;
            if (s.count < 2) {
                s.tet[s.count] = @intCast(ti);
                s.opp[s.count] = t[skip];
            }
            s.count += 1;
        }
    }

    var it = faces.iterator();
    while (it.next()) |entry| {
        const s = entry.value_ptr.*;
        const f = entry.key_ptr.*;
        if (s.count == 1) {
            report.boundary_faces += 1;
            continue;
        }
        if (s.count > 2) {
            report.non_manifold_faces += 1;
            continue;
        }
        const a = points[f[0]];
        const b = points[f[1]];
        const c = points[f[2]];
        const va = volume6(a, b, c, points[s.opp[0]]);
        const vb = volume6(a, b, c, points[s.opp[1]]);
        if (va * vb > 0.0) {
            report.overlapping_pairs += 1;
            continue;
        }
        const t = tets[s.tet[0]];
        const pts = [4]Vec3{ points[t[0]], points[t[1]], points[t[2]], points[t[3]] };
        const ws = [4]f64{ weights[t[0]], weights[t[1]], weights[t[2]], weights[t[3]] };
        const sphere = orthoSphere(&pts, &ws) orelse continue;
        const ex = sphere.excess(points[s.opp[1]], weights[s.opp[1]]);
        report.worst_excess = @min(report.worst_excess, ex);
        if (ex < -tol) report.irregular_faces += 1;
    }
    return report;
}

// ===== Tests =====

const testing = std.testing;

const Rng = struct {
    state: u64,
    fn next(self: *Rng) f64 {
        self.state = self.state *% 6364136223846793005 +% 1442695040888963407;
        return @as(f64, @floatFromInt(self.state >> 11)) / @as(f64, 1 << 53);
    }
};

/// O(n * tets) check of the global empty-orthosphere property.
fn expectGloballyRegular(points: []const Vec3, weights: []const f64, tri: Triangulation, tol: f64) !void {
    for (tri.tets) |t| {
        const pts = [4]Vec3{ points[t[0]], points[t[1]], points[t[2]], points[t[3]] };
        const ws = [4]f64{ weights[t[0]], weights[t[1]], weights[t[2]], weights[t[3]] };
        const s = orthoSphere(&pts, &ws).?;
        for (points, weights) |p, w| {
            try testing.expect(s.excess(p, w) > -tol);
        }
    }
}

fn hullVolume6(points: []const Vec3, tri: Triangulation) f64 {
    var v: f64 = 0.0;
    for (tri.tets) |t| v += @abs(volume6(points[t[0]], points[t[1]], points[t[2]], points[t[3]]));
    return v;
}

test "orthoSphere: unweighted tetrahedron is the circumsphere" {
    const pts = [_]Vec3{ .{ 1, 1, 1 }, .{ 1, -1, -1 }, .{ -1, 1, -1 }, .{ -1, -1, 1 } };
    const ws = [_]f64{ 0, 0, 0, 0 };
    const s = orthoSphere(&pts, &ws).?;
    try testing.expectApproxEqAbs(@as(f64, 3.0), s.power, 1e-12);
    for (s.center) |x| try testing.expectApproxEqAbs(@as(f64, 0.0), x, 1e-12);
    const e = orthoSphere(pts[0..2], ws[0..2]).?;
    try testing.expectApproxEqAbs(@as(f64, 2.0), e.power, 1e-12);
}

test "orthoSphere: two touching balls meet at power zero" {
    const pts = [_]Vec3{ .{ 0, 0, 0 }, .{ 3, 0, 0 } };
    const ws = [_]f64{ 1.0, 4.0 };
    const s = orthoSphere(&pts, &ws).?;
    try testing.expectApproxEqAbs(@as(f64, 0.0), s.power, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1.0), s.center[0], 1e-12);
}

test "orthoSphere: collinear points are rejected" {
    const pts = [_]Vec3{ .{ 0, 0, 0 }, .{ 1, 0, 0 }, .{ 2, 0, 0 } };
    const ws = [_]f64{ 0, 0, 0 };
    try testing.expect(orthoSphere(&pts, &ws) == null);
}

test "triangulate: random unweighted points are Delaunay" {
    const allocator = testing.allocator;
    var rng = Rng{ .state = 42 };
    var pts: [200]Vec3 = undefined;
    const ws: [200]f64 = @splat(0.0);
    for (&pts) |*p| p.* = .{ rng.next() * 20.0, rng.next() * 20.0, rng.next() * 20.0 };

    var tri = try triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), tri.redundant.len);
    try expectGloballyRegular(&pts, &ws, tri, 1e-8);
    const report = try verify(allocator, &pts, &ws, tri.tets, 1e-8);
    try testing.expect(report.ok());
    try testing.expect(report.boundary_faces >= 4);
}

test "triangulate: random weighted points are regular" {
    const allocator = testing.allocator;
    var rng = Rng{ .state = 7 };
    var pts: [300]Vec3 = undefined;
    var ws: [300]f64 = undefined;
    for (&pts, &ws) |*p, *w| {
        p.* = .{ rng.next() * 15.0, rng.next() * 15.0, rng.next() * 15.0 };
        const r = 1.0 + rng.next() * 2.0;
        w.* = r * r;
    }
    var tri = try triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    try expectGloballyRegular(&pts, &ws, tri, 1e-8);
    const report = try verify(allocator, &pts, &ws, tri.tets, 1e-8);
    try testing.expect(report.ok());

    // Redundant points must be exactly those missing from the tetrahedra.
    var seen: [300]bool = @splat(false);
    for (tri.tets) |t| {
        for (t) |v| seen[v] = true;
    }
    var missing: usize = 0;
    for (seen) |s| {
        if (!s) missing += 1;
    }
    try testing.expectEqual(missing, tri.redundant.len);
}

test "triangulate: a small ball buried in a big one is redundant" {
    const allocator = testing.allocator;
    const pts = [_]Vec3{
        .{ 0, 0, 0 },     .{ 4, 0, 0 },       .{ 0, 4, 0 }, .{ 0, 0, 4 }, .{ 4, 4, 4 },
        .{ 1, 1.2, 0.9 }, .{ 1.1, 1.1, 1.0 },
    };
    // Point 5 is a large ball; point 6 is a tiny ball deep inside it.
    const ws = [_]f64{ 1, 1, 1, 1, 1, 9.0, 0.01 };
    var tri = try triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    try testing.expectEqualSlices(u32, &.{6}, tri.redundant);
    try expectGloballyRegular(&pts, &ws, tri, 1e-9);
}

test "triangulate: tetrahedra fill the convex hull" {
    const allocator = testing.allocator;
    // Cube corners plus interior points; hull volume is 8, so 6V = 48.
    var pts: [8 + 40]Vec3 = undefined;
    var ws: [8 + 40]f64 = undefined;
    var rng = Rng{ .state = 99 };
    for (0..8) |i| {
        pts[i] = .{
            if (i & 1 != 0) 1.0 else -1.0,
            if (i & 2 != 0) 1.0 else -1.0,
            if (i & 4 != 0) 1.0 else -1.0,
        };
        ws[i] = 0.0;
    }
    for (8..48) |i| {
        pts[i] = .{ rng.next() * 1.8 - 0.9, rng.next() * 1.8 - 0.9, rng.next() * 1.8 - 0.9 };
        ws[i] = 0.0;
    }
    var tri = try triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    try testing.expectApproxEqAbs(@as(f64, 48.0), hullVolume6(&pts, tri), 1e-9);
    const report = try verify(allocator, &pts, &ws, tri.tets, 1e-9);
    try testing.expect(report.ok());
}

test "triangulate: rejects too few and coplanar points" {
    const allocator = testing.allocator;
    const few = [_]Vec3{ .{ 0, 0, 0 }, .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } };
    try testing.expectError(error.InsufficientPoints, triangulate(allocator, &few, &.{ 0, 0, 0, 0 }, .{}));

    var flat: [9]Vec3 = undefined;
    for (0..9) |i| flat[i] = .{ @floatFromInt(i % 3), @floatFromInt(i / 3), 0.0 };
    const ws: [9]f64 = @splat(0.0);
    try testing.expectError(error.DegenerateInput, triangulate(allocator, &flat, &ws, .{}));
}

test "triangulate: degenerate cubic grid keeps every point" {
    const allocator = testing.allocator;
    const m = 5;
    var pts: [m * m * m]Vec3 = undefined;
    const ws: [m * m * m]f64 = @splat(2.25);
    for (0..m * m * m) |i| {
        pts[i] = .{ @floatFromInt(i % m), @floatFromInt((i / m) % m), @floatFromInt(i / (m * m)) };
    }
    var tri = try triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), tri.redundant.len);
    try testing.expectApproxEqAbs(@as(f64, 6.0 * 64.0), hullVolume6(&pts, tri), 1e-9);
    const report = try verify(allocator, &pts, &ws, tri.tets, 1e-5);
    try testing.expect(report.ok());
}

test "triangulate: cospherical points all survive" {
    const allocator = testing.allocator;
    var rng = Rng{ .state = 11 };
    var pts: [60]Vec3 = undefined;
    const ws: [60]f64 = @splat(1.0);
    for (&pts) |*p| {
        var v: Vec3 = .{ rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5 };
        const len = @sqrt(dot(v, v));
        for (&v) |*x| x.* *= 7.0 / len;
        p.* = v;
    }
    var tri = try triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), tri.redundant.len);
    const report = try verify(allocator, &pts, &ws, tri.tets, 1e-5);
    try testing.expect(report.ok());
}

/// Triangulate an m x m x m grid of equal balls and check that no point is
/// lost and the result is locally regular.
fn expectGridOk(m: usize, spacing: f64, weight: f64) !void {
    try expectGridOkWith(m, spacing, weight, .{});
}

fn expectGridOkWith(m: usize, spacing: f64, weight: f64, options: Options) !void {
    const allocator = testing.allocator;
    const n = m * m * m;
    const pts = try allocator.alloc(Vec3, n);
    defer allocator.free(pts);
    const ws = try allocator.alloc(f64, n);
    defer allocator.free(ws);
    for (pts, ws, 0..) |*p, *w, i| {
        p.* = .{
            @as(f64, @floatFromInt(i % m)) * spacing,
            @as(f64, @floatFromInt((i / m) % m)) * spacing,
            @as(f64, @floatFromInt(i / (m * m))) * spacing,
        };
        w.* = weight;
    }
    var tri = try triangulate(allocator, pts, ws, options);
    defer tri.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), tri.redundant.len);
    const side = @as(f64, @floatFromInt(m - 1)) * spacing;
    try testing.expectApproxEqRel(6.0 * side * side * side, hullVolume6(pts, tri), 1e-9);
    const report = try verify(allocator, pts, ws, tri.tets, 1e-5);
    try testing.expect(report.ok());
}

test "triangulate: wide 8^3 grid keeps every point" {
    try expectGridOk(8, 50.0, 1.0);
    try expectGridOk(8, 50.0, 1.6 * 1.6);
}

test "triangulate: wide 12^3 grid is regular" {
    try expectGridOk(12, 50.0, 1.0);
    try expectGridOk(12, 50.0, 1.6 * 1.6);
}

test "triangulate: 20^3 grid at 5 A is regular" {
    try expectGridOk(20, 5.0, 1.0);
    try expectGridOk(20, 5.0, 1.6 * 1.6);
}

test "triangulate: unperturbed grid is a valid triangulation" {
    // Every lifted grid point is a hull vertex, so exact predicates keep them
    // all even without the perturbation; the cospherical cubes are split
    // arbitrarily but consistently.
    try expectGridOkWith(8, 50.0, 1.0, .{ .perturbation = 0.0 });
    try expectGridOkWith(10, 1.5, 2.25, .{ .perturbation = 0.0 });
}
