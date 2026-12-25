//! Exact volume and surface area of a union of balls from its dual complex.
//!
//! The dual complex `K` is the alpha complex at alpha = 0: the simplices of
//! the regular triangulation with filtration value <= 0. The measures follow
//! from Edelsbrunner's inclusion-exclusion over `K` ("The union of balls and
//! its dual shape", 1995) in its angle-weighted form (Edelsbrunner & Koehl;
//! the form AlphaMol uses), which needs no four-ball intersection terms.
//! For ball `i` with power cell `P_i`:
//!
//!     A_i = g_i A(S_i) - sum_j g_ij A_i;j + sum_jk g_ijk A_i;jk
//!     V_i = g_i V(B_i) - sum_j g_ij V_i;j + sum_jk g_ijk V_i;jk + sum_T F_i(T)
//!
//! with sums over the edges `ij`, triangles `ijk` and tetrahedra `T` of `K`
//! at `i`, where
//!
//! - `A_i;j`, `V_i;j`: area and volume of the cap of ball `i` beyond the
//!   radical plane with `j`;
//! - `A_i;jk`, `V_i;jk`: area and volume of the intersection of the two caps
//!   `i;j` and `i;k`;
//! - `F_i(T)`: signed volume of the part of `T` assigned to vertex `i` by the
//!   power-diagram subdivision of `T` (through the orthocenters of its edges,
//!   triangles and itself);
//! - `g_i`, `g_ij`, `g_ijk`: fraction of the solid angle at `i`, of the
//!   dihedral angle around `ij`, and of the two sides of `ijk` that is not
//!   covered by tetrahedra of `K`.
//!
//! `A_i` is the area of sphere `i` on the boundary of the union and `V_i`
//! the volume of ball `i` inside its power cell, so the per-ball values sum
//! to the totals.
//!
//! Everything is floating point. Arguments of inverse trigonometric
//! functions and square roots are clamped, so tangent and nested
//! configurations give their limit values instead of NaN.

const std = @import("std");
const Allocator = std.mem.Allocator;
const persistence = @import("persistence.zig");
const regular = @import("regular.zig");
const alpha = @import("alpha.zig");
const ortho = @import("ortho.zig");

pub const Vec3 = regular.Vec3;

const pi = std.math.pi;

pub const Measure = struct {
    volume: f64,
    area: f64,
    /// Per input point contributions (0 for redundant points); sums equal the totals.
    atom_area: []f64,
    atom_volume: []f64,
    /// Tetrahedra of the complex whose orthocenters could not be computed
    /// to `ortho.tolerance`, or whose orthosphere has positive power (the
    /// simplices do not form the dual complex of these balls). Zero means
    /// the result is exact up to rounding, given that the filtration's own
    /// `alpha.Filtration.uncertain` is zero too.
    uncertain: u32 = 0,

    pub fn deinit(self: *Measure, allocator: Allocator) void {
        allocator.free(self.atom_area);
        allocator.free(self.atom_volume);
        self.* = undefined;
    }
};

pub const Error = error{
    /// Mismatched slice lengths, a negative or non-finite weight, or a
    /// simplex that refers to a point out of range.
    InvalidInput,
} || Allocator.Error;

fn sub(a: Vec3, b: Vec3) Vec3 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

fn dot(a: Vec3, b: Vec3) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

fn dot2(a: Vec3) f64 {
    return dot(a, a);
}

fn cross(a: Vec3, b: Vec3) Vec3 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

// ===== Closed forms on one ball =====

/// Area of the part of a sphere of radius `r` beyond a plane at signed
/// distance `h` from the center.
pub fn capArea(r: f64, h: f64) f64 {
    const hc = std.math.clamp(h, -r, r);
    return 2.0 * pi * r * (r - hc);
}

/// Volume of the part of a ball of radius `r` beyond a plane at signed
/// distance `h` from the center.
pub fn capVolume(r: f64, h: f64) f64 {
    const hc = std.math.clamp(h, -r, r);
    return pi * (r - hc) * (r - hc) * (2.0 * r + hc) / 3.0;
}

pub const AreaVolume = struct { area: f64, volume: f64 };

/// Area and volume of the intersection of two caps of a ball of radius `r`
/// centered at the origin: `{x : x.u1 >= h1, x.u2 >= h2}` for unit vectors
/// `u1`, `u2` at angle `theta`.
///
/// Area by Gauss-Bonnet on the digon bounded by the two circle arcs: the
/// arc of circle `a` inside the other cap spans the angle `psi_a` and has
/// total geodesic curvature `(h_a / r) psi_a`, and the interior angle at
/// both corners is `beta`. Volume by the divergence theorem from a point on
/// the line shared by the two planes, so only the spherical patch and its
/// vector area (minus that of the two circular segments) contribute.
///
/// The angle is passed rather than its cosine, and every quantity is
/// written without cancellation for nearly identical circles (two balls
/// almost at the same place cutting a third): `1 - cos(theta)` as
/// `2 sin^2(theta / 2)`, and the corner angle by atan2 instead of acos.
/// With the cosine, `1 - cos^2` lost all digits at angles near 1e-8 and
/// the crossing points of the circles, hence the area, were wrong.
///
/// When the two circles do not cross (nested, disjoint or complementary
/// caps) the clamped expressions reduce to the correct limits.
fn doubleCap(r: f64, h1: f64, h2: f64, theta_in: f64) AreaVolume {
    const theta = std.math.clamp(theta_in, 0.0, pi);
    const half = @sin(0.5 * theta);
    return doubleCapSc(r, h1, h2, @sin(theta), @cos(theta), 2.0 * half * half);
}

/// `doubleCap` from the sine, cosine and `1 - cos` of the angle, so that
/// the caller can form them from vectors without trigonometry.
pub fn doubleCapSc(r: f64, h1_in: f64, h2_in: f64, s: f64, c: f64, one_minus_c: f64) AreaVolume {
    const h1 = std.math.clamp(h1_in, -r, r);
    const h2 = std.math.clamp(h2_in, -r, r);
    const rho1 = r * r - h1 * h1;
    const rho2 = r * r - h2 * h2;

    // Half chord of the two circles times sin(theta).
    const dh = h1 - h2;
    const chord = @sqrt(@max(0.0, r * r * s * s - dh * dh - 2.0 * h1 * h2 * one_minus_c));
    // h2 - h1 cos(theta), and h1 - h2 cos(theta).
    const psi1 = 2.0 * std.math.atan2(chord, -dh + h1 * one_minus_c);
    const psi2 = 2.0 * std.math.atan2(chord, dh + h2 * one_minus_c);

    // Angle between the circles where they cross: its cosine is
    // (r^2 c - h1 h2) / (rho1 rho2)^(1/2) and its sine r chord / (rho1 rho2)^(1/2).
    const beta = pi - std.math.atan2(r * chord, r * r * c - h1 * h2);

    const area = @max(0.0, 2.0 * r * r * beta - r * (h1 * psi1 + h2 * psi2));
    const seg1 = 0.5 * rho1 * (psi1 - sinDouble(chord, -dh + h1 * one_minus_c));
    const seg2 = 0.5 * rho2 * (psi2 - sinDouble(chord, dh + h2 * one_minus_c));
    const volume = @max(0.0, (r * area - h1 * seg1 - h2 * seg2) / 3.0);
    return .{ .area = area, .volume = volume };
}

/// `sin(2 atan2(y, x))` without trigonometry.
fn sinDouble(y: f64, x: f64) f64 {
    const n = x * x + y * y;
    return if (n > 0.0) 2.0 * x * y / n else 0.0;
}

// ===== Geometry of the complex =====

/// Signed distance from `p_i` to the radical plane of balls `i` and `j`,
/// along `p_j - p_i`. Null for coincident centers.
pub fn planeDistance(pi_: Vec3, wi: f64, pj: Vec3, wj: f64) ?f64 {
    const e = sub(pj, pi_);
    const d2 = dot(e, e);
    if (!(d2 > 0.0)) return null;
    return (d2 + wi - wj) / (2.0 * @sqrt(d2));
}

/// Interior dihedral angle of tetrahedron `a b c d` at edge `a b`.
///
/// The angle between `n_c = e x (c - a)` and `n_d = e x (d - a)`, with
/// `e = b - a`. Each normal is formed from the edge end nearest to its
/// point and the sine from `n_c x (e x (d - c))`, so the angle stays
/// accurate when `c` or `d` nearly coincides with an end of the edge or
/// with each other (balls almost at the same place); projecting `c - a`
/// and `d - a` off the edge, as before, cancelled to a relative error of
/// 1e-3 for points 1e-6 apart.
pub fn dihedral(a: Vec3, b: Vec3, c: Vec3, d: Vec3) f64 {
    const e = sub(b, a);
    if (!(dot(e, e) > 0.0)) return 0.0;
    const nc = cross(e, nearer(a, b, c));
    const nd = cross(e, nearer(a, b, d));
    const sin_part = @sqrt(dot2(cross(nc, cross(e, sub(d, c)))));
    return std.math.atan2(sin_part, dot(nc, nd));
}

/// `p - a` or `p - b`, whichever end of the edge is nearer to `p`.
fn nearer(a: Vec3, b: Vec3, p: Vec3) Vec3 {
    const pa = sub(p, a);
    const pb = sub(p, b);
    return if (dot2(pb) < dot2(pa)) pb else pa;
}

const Parts = struct {
    parts: [4]f64,
    /// Every orthosphere was computed to `ortho.tolerance`.
    reliable: bool,
    /// The tetrahedron's own orthosphere: its power must be <= 0 in K.
    sphere: ?ortho.Sphere,
};

/// Signed volumes of the four parts of tetrahedron `p` in the power cells of
/// its vertices. The parts sum to the volume. Each part is the fan of
/// simplices (vertex, edge orthocenter, triangle orthocenter, orthocenter),
/// counted with sign so that orthocenters outside the tetrahedron are handled.
fn powerParts(p: [4]Vec3, w: [4]f64) Parts {
    const total = regular.volume6(p[0], p[1], p[2], p[3]);
    var out: Parts = .{ .parts = @splat(@abs(total) / 24.0), .reliable = false, .sphere = null };
    const tet = ortho.orthoSphere(&p, &w) orelse return out;
    out.sphere = tet;
    var reliable = tet.reliable();
    const z = tet.center;

    // Orthocenters of the six edges and four triangles, each computed once.
    // Triangle `l` is the one opposite vertex `l`.
    var edge: [4][4]Vec3 = undefined;
    for (0..4) |i| {
        for (i + 1..4) |j| {
            const s = ortho.orthoSphere(&.{ p[i], p[j] }, &.{ w[i], w[j] }) orelse return out;
            reliable = reliable and s.reliable();
            edge[i][j] = s.center;
            edge[j][i] = s.center;
        }
    }
    var face: [4]Vec3 = undefined;
    for (0..4) |l| {
        var fp: [3]Vec3 = undefined;
        var fw: [3]f64 = undefined;
        var m: usize = 0;
        for (0..4) |c| {
            if (c == l) continue;
            fp[m] = p[c];
            fw[m] = w[c];
            m += 1;
        }
        const s = ortho.orthoSphere(&fp, &fw) orelse return out;
        reliable = reliable and s.reliable();
        face[l] = s.center;
    }

    // (i, j, k, l) is an even or odd permutation of (0, 1, 2, 3); its
    // orientation is that of the tetrahedron times the parity, which keeps
    // the signs consistent even for a nearly flat tetrahedron.
    const positive = total >= 0.0;
    var parts: [4]f64 = @splat(0.0);
    for (0..4) |i| {
        for (0..4) |j| {
            if (j == i) continue;
            for (0..4) |k| {
                if (k == i or k == j) continue;
                const l = 6 - i - j - k;
                const piece = regular.volume6(p[i], edge[i][j], face[l], z) / 6.0;
                const even = permutationEven(.{ i, j, k, l });
                parts[i] += if (even == positive) piece else -piece;
            }
        }
    }
    out.parts = parts;
    out.reliable = reliable;
    return out;
}

fn permutationEven(perm: [4]usize) bool {
    var inversions: usize = 0;
    for (0..4) |a| {
        for (a + 1..4) |b| {
            if (perm[a] > perm[b]) inversions += 1;
        }
    }
    return inversions % 2 == 0;
}

/// Interior triangles of K across which the triangulation is clearly not
/// regular for `weights`: the apex of one tetrahedron lies inside the
/// orthosphere of the other by more than its error bound and a margin.
///
/// The measure is exact only for the dual complex of the regular
/// triangulation of the same weights. A triangulation of perturbed weights
/// (`regular.Options.perturbation`) differs from it where the perturbation
/// decides a near tie; that is harmless for well separated balls but not
/// for two balls a distance `d` apart, whose radical plane the
/// perturbation moves by `perturbation / (2 d)`. The margin,
/// `1e-5 l^2` with `l` the shortest edge among the five points, lets the
/// first pass and catches the second.
fn irregularities(allocator: Allocator, points: []const Vec3, weights: []const f64, simplices: []const persistence.Simplex) Error!u32 {
    const none = persistence.no_vertex;
    const Cofaces = struct { apex: [2]u32 = .{ none, none }, count: u32 = 0 };
    var map: std.AutoHashMapUnmanaged([3]u32, Cofaces) = .empty;
    defer map.deinit(allocator);
    var count: u32 = 0;
    for (simplices) |s| {
        if (s.dim == 2 and s.value <= 0.0) count += 1;
    }
    try map.ensureTotalCapacity(allocator, count);
    for (simplices) |s| {
        if (s.dim != 2 or !(s.value <= 0.0)) continue;
        map.putAssumeCapacity(s.vertices[0..3].*, .{});
    }
    if (map.count() == 0) return 0;
    for (simplices) |s| {
        if (s.dim != 3) continue;
        const v = s.vertices;
        if (!inRange(&v, points.len)) return error.InvalidInput;
        for (0..4) |skip| {
            var key: [3]u32 = undefined;
            var m: usize = 0;
            for (0..4) |c| {
                if (c == skip) continue;
                key[m] = v[c];
                m += 1;
            }
            const entry = map.getPtr(key) orelse continue;
            if (entry.count < 2) entry.apex[entry.count] = v[skip];
            entry.count += 1;
        }
    }
    var bad: u32 = 0;
    var it = map.iterator();
    while (it.next()) |e| {
        const c = e.value_ptr.*;
        if (c.count != 2) continue;
        const f = e.key_ptr.*;
        const ids = [5]u32{ f[0], f[1], f[2], c.apex[0], c.apex[1] };
        const p: [4]Vec3 = .{ points[ids[0]], points[ids[1]], points[ids[2]], points[ids[3]] };
        const w: [4]f64 = .{ weights[ids[0]], weights[ids[1]], weights[ids[2]], weights[ids[3]] };
        const sphere = ortho.orthoSphere(&p, &w) orelse {
            bad += 1;
            continue;
        };
        const q = points[ids[4]];
        const wq = weights[ids[4]];
        const ex = sphere.excess(q, wq);
        if (ex >= 0.0) continue;
        var l2 = std.math.inf(f64);
        for (0..5) |a| {
            for (a + 1..5) |b| l2 = @min(l2, dot2(sub(points[ids[a]], points[ids[b]])));
        }
        if (-ex > sphere.excessErr(q, wq) + 1e-5 * l2) bad += 1;
    }
    return bad;
}

fn inRange(vertices: []const u32, n: usize) bool {
    for (vertices) |v| {
        if (v >= n) return false;
    }
    return true;
}

/// Volume and boundary area of the union of the balls with centers `points`
/// and squared radii `weights`.
///
/// `weights[i] = r_i^2`. `simplices` is the alpha filtration; only those with value <= 0 are used.
///
/// The result is exact up to rounding when `simplices` is the alpha
/// filtration of the same weighted points. Degenerate simplices of the
/// complex (coincident centers) are skipped.
///
/// `simplices` is assumed to come from `regular.triangulate` with the default
/// options. Check `Measure.uncertain` (and `alpha.Filtration.uncertain`): a
/// nonzero count means the value may be wrong. `unionOfBallsOf` runs the
/// whole pipeline and turns that into an error.
pub fn unionOfBalls(
    allocator: Allocator,
    points: []const [3]f64,
    weights: []const f64,
    simplices: []const persistence.Simplex,
) Error!Measure {
    return unionOfBallsWith(allocator, points, weights, simplices, (regular.Options{}).perturbation);
}

/// Largest shift of a radical plane by the triangulation's weight
/// perturbation, relative to the smaller radius, that is not reported.
/// Measured on nearly coincident balls, a complex built from the perturbed
/// weights gives a relative volume error below about 0.02 times this shift
/// (none above 1e-9 below a shift of 0.2), so the bound is about 2e-6.
/// Pocket alpha spheres from AFDB structures reach 1e-4 in about one
/// pocket in 80.
const perturbation_tolerance: f64 = 1e-4;

/// Bound on the rounding of the lifted coordinate `|p - c|^2 - w` in
/// `regular.triangulate` (c the centroid), which acts like a weight
/// perturbation of that size.
fn liftRounding(points: []const Vec3, weights: []const f64) f64 {
    if (points.len == 0) return 0.0;
    var c: Vec3 = .{ 0, 0, 0 };
    for (points) |p| {
        for (0..3) |a| c[a] += p[a];
    }
    for (0..3) |a| c[a] /= @floatFromInt(points.len);
    var m: f64 = 0.0;
    for (points, weights) |p, w| m = @max(m, dot2(sub(p, c)) + @abs(w));
    return 8.0 * std.math.floatEps(f64) * m;
}

/// Number of edges of the triangulation whose ends are so close that a
/// weight perturbation of up to `perturbation` per point (that of the
/// triangulation, plus the rounding of its lift) moves their radical plane
/// by more than `perturbation_tolerance` times the smaller radius, where
/// that plane cuts one of the two balls (or nearly). The triangulation then
/// belongs to visibly different balls than the ones measured: two balls at
/// distance d whose weights differ by dw have their radical plane moved by
/// dw / (2 d). A plane well outside both balls (one nested in the other)
/// can move without changing anything.
fn tooClose(points: []const Vec3, weights: []const f64, simplices: []const persistence.Simplex, perturbation: f64) u32 {
    var close: u32 = 0;
    for (simplices) |s| {
        if (s.dim != 1) continue;
        const i = s.vertices[0];
        const j = s.vertices[1];
        if (i >= points.len or j >= points.len) continue;
        const d = @sqrt(dot2(sub(points[i], points[j])));
        const ri = @sqrt(weights[i]);
        const rj = @sqrt(weights[j]);
        // Two jitters of up to `perturbation` move the plane by this much.
        const shift = perturbation / d;
        if (!(shift > perturbation_tolerance * @max(@min(ri, rj), 1e-3))) continue;
        // Signed distance of the plane from i towards j, and from j.
        const hi = (d * d + weights[i] - weights[j]) / (2.0 * d);
        const hj = d - hi;
        if (!std.math.isFinite(hi) or @abs(hi) < ri + shift or @abs(hj) < rj + shift) close += 1;
    }
    return close;
}

/// `unionOfBalls` for a filtration whose triangulation was computed with
/// `regular.Options.perturbation = perturbation`.
pub fn unionOfBallsWith(
    allocator: Allocator,
    points: []const [3]f64,
    weights: []const f64,
    simplices: []const persistence.Simplex,
    perturbation: f64,
) Error!Measure {
    const n = points.len;
    if (weights.len != n) return error.InvalidInput;
    for (weights) |w| {
        if (!(w >= 0.0) or !std.math.isFinite(w)) return error.InvalidInput;
    }

    const atom_area = try allocator.alloc(f64, n);
    errdefer allocator.free(atom_area);
    const atom_volume = try allocator.alloc(f64, n);
    errdefer allocator.free(atom_volume);
    @memset(atom_area, 0.0);
    @memset(atom_volume, 0.0);

    // Fractions covered by tetrahedra of K: solid angle at each vertex,
    // dihedral angle around each edge, sides of each triangle.
    const vertex_cover = try allocator.alloc(f64, n);
    defer allocator.free(vertex_cover);
    @memset(vertex_cover, 0.0);
    var uncertain: u32 = 0;
    var edge_cover: std.AutoHashMapUnmanaged([2]u32, f64) = .empty;
    defer edge_cover.deinit(allocator);
    var triangle_cover: std.AutoHashMapUnmanaged([3]u32, f64) = .empty;
    defer triangle_cover.deinit(allocator);

    for (simplices) |s| {
        if (s.dim != 3 or !(s.value <= 0.0)) continue;
        const v = s.vertices;
        if (!inRange(&v, n)) return error.InvalidInput;
        const p: [4]Vec3 = .{ points[v[0]], points[v[1]], points[v[2]], points[v[3]] };
        const w: [4]f64 = .{ weights[v[0]], weights[v[1]], weights[v[2]], weights[v[3]] };

        var angle_sum: [4]f64 = @splat(0.0);
        for (0..4) |a| {
            for (a + 1..4) |b| {
                // The two vertices not on the edge.
                var others: [2]usize = undefined;
                var m: usize = 0;
                for (0..4) |c| {
                    if (c != a and c != b) {
                        others[m] = c;
                        m += 1;
                    }
                }
                const angle = dihedral(p[a], p[b], p[others[0]], p[others[1]]);
                angle_sum[a] += angle;
                angle_sum[b] += angle;
                const gop = try edge_cover.getOrPut(allocator, .{ v[a], v[b] });
                if (!gop.found_existing) gop.value_ptr.* = 0.0;
                gop.value_ptr.* += angle / (2.0 * pi);
            }
        }
        for (0..4) |a| {
            // Solid angle = sum of the three dihedral angles - pi.
            vertex_cover[v[a]] += (angle_sum[a] - pi) / (4.0 * pi);

            var face: [3]u32 = undefined;
            var m: usize = 0;
            for (0..4) |c| {
                if (c != a) {
                    face[m] = v[c];
                    m += 1;
                }
            }
            const gop = try triangle_cover.getOrPut(allocator, face);
            if (!gop.found_existing) gop.value_ptr.* = 0.0;
            gop.value_ptr.* += 0.5;
        }

        const parts = powerParts(p, w);
        for (0..4) |a| atom_volume[v[a]] += parts.parts[a];
        // A tetrahedron of K has an orthosphere of power <= 0. One that is
        // clearly positive means the filtration is not that of these balls
        // (or was computed unreliably); either way the result is wrong.
        if (!parts.reliable) uncertain += 1 else if (parts.sphere) |sp| {
            if (sp.power - sp.power_err > ortho.tolerance * sp.scale) uncertain += 1;
        }
    }

    for (simplices) |s| {
        if (!(s.value <= 0.0)) continue;
        const v = s.vertices;
        switch (s.dim) {
            0 => {
                if (!inRange(v[0..1], n)) return error.InvalidInput;
                const i = v[0];
                const g = 1.0 - vertex_cover[i];
                const r = @sqrt(weights[i]);
                atom_area[i] += g * 4.0 * pi * r * r;
                atom_volume[i] += g * 4.0 * pi * r * r * r / 3.0;
            },
            1 => {
                if (!inRange(v[0..2], n)) return error.InvalidInput;
                const g = 1.0 - (edge_cover.get(.{ v[0], v[1] }) orelse 0.0);
                for (0..2) |a| {
                    const i = v[a];
                    const j = v[1 - a];
                    const h = planeDistance(points[i], weights[i], points[j], weights[j]) orelse continue;
                    const r = @sqrt(weights[i]);
                    atom_area[i] -= g * capArea(r, h);
                    atom_volume[i] -= g * capVolume(r, h);
                }
            },
            2 => {
                if (!inRange(v[0..3], n)) return error.InvalidInput;
                const g = 1.0 - (triangle_cover.get(.{ v[0], v[1], v[2] }) orelse 0.0);
                if (!(g > 0.0)) continue;
                for (0..3) |a| {
                    const i = v[a];
                    const j = v[(a + 1) % 3];
                    const k = v[(a + 2) % 3];
                    const hj = planeDistance(points[i], weights[i], points[j], weights[j]) orelse continue;
                    const hk = planeDistance(points[i], weights[i], points[k], weights[k]) orelse continue;
                    const ej = sub(points[j], points[i]);
                    const ek = sub(points[k], points[i]);
                    // Angle between the two directions; the cross product
                    // uses p_k - p_j so that it stays accurate when j and k
                    // nearly coincide.
                    const lj = @sqrt(dot2(ej));
                    const lk = @sqrt(dot2(ek));
                    const sin_t = @sqrt(dot2(cross(ej, sub(points[k], points[j])))) / (lj * lk);
                    const cos_t = dot(ej, ek) / (lj * lk);
                    // 1 - cos as sin^2 / (1 + cos) where that does not cancel.
                    const omc = if (cos_t > 0.0) sin_t * sin_t / (1.0 + cos_t) else 1.0 - cos_t;
                    const cut = doubleCapSc(@sqrt(weights[i]), hj, hk, sin_t, cos_t, omc);
                    atom_area[i] += g * cut.area;
                    atom_volume[i] += g * cut.volume;
                }
            },
            else => {},
        }
    }

    // Irregular faces come from a triangulation of other weights; with an
    // unperturbed triangulation only the rounding of its lift remains, and
    // `tooClose` accounts for that.
    if (perturbation > 0.0) uncertain += try irregularities(allocator, points, weights, simplices);
    uncertain += tooClose(points, weights, simplices, perturbation + liftRounding(points, weights));

    // Buried balls cancel to rounding noise of either sign.
    var area: f64 = 0.0;
    var volume: f64 = 0.0;
    for (atom_area, atom_volume, weights) |*a, *vol, w| {
        const r = @sqrt(w);
        if (a.* < 0.0 and a.* > -1e-9 * (r * r + 1.0)) a.* = 0.0;
        if (vol.* < 0.0 and vol.* > -1e-9 * (r * r * r + 1.0)) vol.* = 0.0;
        area += a.*;
        volume += vol.*;
    }
    return .{ .volume = volume, .area = area, .atom_area = atom_area, .atom_volume = atom_volume, .uncertain = uncertain };
}

pub const BallsError = error{
    /// The configuration could not be measured reliably (see
    /// `alpha.Filtration.uncertain` and `Measure.uncertain`); no value is
    /// returned rather than a possibly wrong one.
    Unreliable,
} || Error || regular.Error;

/// Relative perturbation of the weights in `unionOfBallsOf`.
pub const weight_perturbation: f64 = 0x1p-27;

/// Volume and boundary area of the union of the balls with centers `points`
/// and squared radii `weights`: triangulates, builds the dual complex and
/// measures it, all with the same weights, and fails with
/// `error.Unreliable` instead of returning a value it cannot vouch for.
///
/// The weights are first perturbed by a fixed relative amount of at most
/// `weight_perturbation` (7.5e-9) per index, and the triangulation itself
/// is unperturbed. Then the triangulation, the complex and the measure all
/// see the same weights, and two balls that nearly coincide differ in
/// weight by far more than the rounding of the triangulation's lift, so
/// one of them nests in the other or their radical plane is well defined.
/// The result is exact up to rounding for the perturbed balls. Weights are
/// squared radii, so each radius moves by at most half of
/// `weight_perturbation` (3.7e-9) relative; one ball's volume then moves
/// by up to 1.5 times `weight_perturbation` (1.1e-8) and its area by up to
/// `weight_perturbation` (7.5e-9). A union's volume moves by its exposed
/// area times the radius changes, the same 1.1e-8 bound whenever every
/// center lies in its own power cell; its area can be more sensitive where
/// two spheres nearly touch. Over the property tests the largest relative
/// errors were 5.4e-9 (volume) and 6.7e-9 (area).
pub fn unionOfBallsOf(allocator: Allocator, points: []const [3]f64, weights: []const f64) BallsError!Measure {
    const n = points.len;
    if (weights.len != n) return error.InvalidInput;
    for (weights) |w| {
        if (!(w >= 0.0) or !std.math.isFinite(w)) return error.InvalidInput;
    }
    if (n == 0) return unionOfBalls(allocator, points, weights, &.{});
    const perturbed = try allocator.alloc(f64, n);
    defer allocator.free(perturbed);
    for (weights, perturbed, 0..) |w, *out, i| out.* = w * (1.0 + weight_perturbation * jitter(i));

    var tri = try regular.triangulate(allocator, points, perturbed, .{ .perturbation = 0.0 });
    defer tri.deinit(allocator);
    var filtration = try alpha.buildCells(allocator, points, perturbed, tri.cells(), tri.dim);
    defer filtration.deinit(allocator);
    var m = try unionOfBallsWith(allocator, points, perturbed, filtration.simplices, 0.0);
    errdefer m.deinit(allocator);
    if (filtration.uncertain != 0 or m.uncertain != 0) return error.Unreliable;
    return m;
}

/// Uniform value in [-1, 1) from an index (splitmix64).
fn jitter(i: usize) f64 {
    var z: u64 = @as(u64, i) +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    z ^= z >> 31;
    return @as(f64, @floatFromInt(z >> 11)) / @as(f64, 1 << 52) - 1.0;
}

// ===== Tests =====

const testing = std.testing;

const Rng = struct {
    state: u64,

    /// Uniform in [0, 1) (splitmix64).
    fn next(self: *Rng) f64 {
        self.state +%= 0x9e3779b97f4a7c15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        z ^= z >> 31;
        return @as(f64, @floatFromInt(z >> 11)) / @as(f64, 1 << 53);
    }
};

/// Far-away small balls that make any test input full-dimensional.
const dummy_radius: f64 = 0.25;
const dummies = [_]Vec3{
    .{ 60.0, 1.0, 2.0 },
    .{ -3.0, 70.0, 5.0 },
    .{ 4.0, -6.0, 80.0 },
    .{ -65.0, -55.0, -75.0 },
    .{ 58.0, 66.0, 71.0 },
};

/// Triangulate, build the filtration and measure. Five disjoint dummy balls
/// are appended (`regular.triangulate` needs five full-dimensional points);
/// their exactly known contribution is checked and removed, so the result
/// covers the given balls only.
fn measureBalls(allocator: Allocator, centers: []const Vec3, radii: []const f64) !Measure {
    const n = centers.len;
    const pts = try allocator.alloc(Vec3, n + dummies.len);
    defer allocator.free(pts);
    const ws = try allocator.alloc(f64, n + dummies.len);
    defer allocator.free(ws);
    @memcpy(pts[0..n], centers);
    @memcpy(pts[n..], &dummies);
    for (radii, ws[0..n]) |r, *w| w.* = r * r;
    @memset(ws[n..], dummy_radius * dummy_radius);

    var tri = try regular.triangulate(allocator, pts, ws, .{});
    defer tri.deinit(allocator);
    var filtration = try alpha.build(allocator, pts, ws, tri.tets);
    defer filtration.deinit(allocator);
    var full = try unionOfBalls(allocator, pts, ws, filtration.simplices);
    defer full.deinit(allocator);

    const dummy_area = 4.0 * pi * dummy_radius * dummy_radius;
    const dummy_volume = dummy_area * dummy_radius / 3.0;
    for (full.atom_area[n..], full.atom_volume[n..]) |a, v| {
        try testing.expectApproxEqAbs(dummy_area, a, 1e-12);
        try testing.expectApproxEqAbs(dummy_volume, v, 1e-12);
    }

    const atom_area = try allocator.dupe(f64, full.atom_area[0..n]);
    errdefer allocator.free(atom_area);
    const atom_volume = try allocator.dupe(f64, full.atom_volume[0..n]);
    var area: f64 = 0.0;
    var volume: f64 = 0.0;
    for (atom_area, atom_volume) |a, v| {
        area += a;
        volume += v;
    }
    return .{ .volume = volume, .area = area, .atom_area = atom_area, .atom_volume = atom_volume };
}

/// Independent reference by sampling.
///
/// Area: `sphere_samples` Fibonacci points per sphere; the exposed fraction
/// times the sphere area (exact in the limit, error about
/// `1 / sphere_samples` of a sphere per arc crossing).
/// Volume: `volume_samples` uniform points in the bounding box; a point in
/// the union is credited to the ball of smallest power distance, which is
/// the ball whose power cell contains it.
fn sampleBalls(
    allocator: Allocator,
    centers: []const Vec3,
    radii: []const f64,
    sphere_samples: usize,
    volume_samples: usize,
    seed: u64,
) !Measure {
    const n = centers.len;
    const atom_area = try allocator.alloc(f64, n);
    errdefer allocator.free(atom_area);
    const atom_volume = try allocator.alloc(f64, n);
    errdefer allocator.free(atom_volume);

    const golden = pi * (3.0 - @sqrt(5.0));
    var area: f64 = 0.0;
    for (centers, radii, atom_area, 0..) |ci, ri, *out, i| {
        var exposed: usize = 0;
        for (0..sphere_samples) |s| {
            const fs: f64 = @floatFromInt(s);
            const z = 1.0 - 2.0 * (fs + 0.5) / @as(f64, @floatFromInt(sphere_samples));
            const rho = @sqrt(1.0 - z * z);
            const x: Vec3 = .{
                ci[0] + ri * rho * @cos(golden * fs),
                ci[1] + ri * rho * @sin(golden * fs),
                ci[2] + ri * z,
            };
            var buried = false;
            for (centers, radii, 0..) |cj, rj, j| {
                if (j == i) continue;
                const d = sub(x, cj);
                if (dot(d, d) < rj * rj) {
                    buried = true;
                    break;
                }
            }
            if (!buried) exposed += 1;
        }
        out.* = 4.0 * pi * ri * ri * @as(f64, @floatFromInt(exposed)) / @as(f64, @floatFromInt(sphere_samples));
        area += out.*;
    }

    var lo: Vec3 = @splat(std.math.inf(f64));
    var hi: Vec3 = @splat(-std.math.inf(f64));
    for (centers, radii) |c, r| {
        for (0..3) |a| {
            lo[a] = @min(lo[a], c[a] - r);
            hi[a] = @max(hi[a], c[a] + r);
        }
    }
    const box = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
    const counts = try allocator.alloc(usize, n);
    defer allocator.free(counts);
    @memset(counts, 0);
    var rng = Rng{ .state = seed };
    for (0..volume_samples) |_| {
        var x: Vec3 = undefined;
        for (0..3) |a| x[a] = lo[a] + (hi[a] - lo[a]) * rng.next();
        var best: f64 = 0.0;
        var owner: ?usize = null;
        for (centers, radii, 0..) |c, r, i| {
            const d = sub(x, c);
            const power = dot(d, d) - r * r;
            if (power < best) {
                best = power;
                owner = i;
            }
        }
        if (owner) |i| counts[i] += 1;
    }
    var volume: f64 = 0.0;
    for (counts, atom_volume) |c, *out| {
        out.* = box * @as(f64, @floatFromInt(c)) / @as(f64, @floatFromInt(volume_samples));
        volume += out.*;
    }
    return .{ .volume = volume, .area = area, .atom_area = atom_area, .atom_volume = atom_volume };
}

/// Volume of the union by midpoint quadrature over a `grid` x `grid`
/// lattice in x and y, with the covered length along z computed exactly in
/// each column. Deterministic; the relative error is below 1e-6 at a few
/// hundred columns per side for the clusters tested here.
fn columnVolume(centers: []const Vec3, radii: []const f64, grid: usize) f64 {
    var lo: [2]f64 = @splat(std.math.inf(f64));
    var hi: [2]f64 = @splat(-std.math.inf(f64));
    for (centers, radii) |c, r| {
        for (0..2) |a| {
            lo[a] = @min(lo[a], c[a] - r);
            hi[a] = @max(hi[a], c[a] + r);
        }
    }
    const steps: f64 = @floatFromInt(grid);
    const dx = (hi[0] - lo[0]) / steps;
    const dy = (hi[1] - lo[1]) / steps;
    const max_balls = 256;
    std.debug.assert(centers.len <= max_balls);
    var spans: [max_balls][2]f64 = undefined;
    var sum: f64 = 0.0;
    for (0..grid) |ix| {
        const x = lo[0] + (@as(f64, @floatFromInt(ix)) + 0.5) * dx;
        for (0..grid) |iy| {
            const y = lo[1] + (@as(f64, @floatFromInt(iy)) + 0.5) * dy;
            var m: usize = 0;
            for (centers, radii) |c, r| {
                const q = r * r - (x - c[0]) * (x - c[0]) - (y - c[1]) * (y - c[1]);
                if (q > 0.0) {
                    spans[m] = .{ c[2] - @sqrt(q), c[2] + @sqrt(q) };
                    m += 1;
                }
            }
            std.mem.sort([2]f64, spans[0..m], {}, spanLess);
            var end = -std.math.inf(f64);
            for (spans[0..m]) |t| {
                if (t[1] <= end) continue;
                sum += t[1] - @max(t[0], end);
                end = t[1];
            }
        }
    }
    return sum * dx * dy;
}

fn spanLess(_: void, a: [2]f64, b: [2]f64) bool {
    return a[0] < b[0];
}

fn sphereArea(r: f64) f64 {
    return 4.0 * pi * r * r;
}

fn ballVolume(r: f64) f64 {
    return 4.0 * pi * r * r * r / 3.0;
}

test "capArea and capVolume" {
    try testing.expectApproxEqAbs(sphereArea(2.0), capArea(2.0, -2.0), 1e-12);
    try testing.expectApproxEqAbs(0.5 * sphereArea(2.0), capArea(2.0, 0.0), 1e-12);
    try testing.expectEqual(@as(f64, 0.0), capArea(2.0, 2.5));
    try testing.expectApproxEqAbs(ballVolume(2.0), capVolume(2.0, -3.0), 1e-12);
    try testing.expectApproxEqAbs(0.5 * ballVolume(2.0), capVolume(2.0, 0.0), 1e-12);
    try testing.expectEqual(@as(f64, 0.0), capVolume(2.0, 2.0));
}

test "doubleCap: closed forms" {
    const r = 1.7;
    // Two orthogonal planes through the center: a quarter ball.
    var q = doubleCap(r, 0.0, 0.0, 0.5 * pi);
    try testing.expectApproxEqAbs(sphereArea(r) / 4.0, q.area, 1e-12);
    try testing.expectApproxEqAbs(ballVolume(r) / 4.0, q.volume, 1e-12);
    // Planes through the center at angle t between normals: a wedge of
    // opening pi - t.
    for ([_]f64{ 0.3, 1.0, 2.0, 3.0 }) |t| {
        q = doubleCap(r, 0.0, 0.0, t);
        try testing.expectApproxEqAbs(sphereArea(r) * (pi - t) / (2.0 * pi), q.area, 1e-12);
        try testing.expectApproxEqAbs(ballVolume(r) * (pi - t) / (2.0 * pi), q.volume, 1e-12);
    }
    // A cap halved by an orthogonal plane through the center.
    for ([_]f64{ -1.2, -0.4, 0.5, 1.6 }) |h| {
        q = doubleCap(r, h, 0.0, 0.5 * pi);
        try testing.expectApproxEqAbs(0.5 * capArea(r, h), q.area, 1e-12);
        try testing.expectApproxEqAbs(0.5 * capVolume(r, h), q.volume, 1e-12);
        q = doubleCap(r, 0.0, h, 0.5 * pi);
        try testing.expectApproxEqAbs(0.5 * capArea(r, h), q.area, 1e-12);
        try testing.expectApproxEqAbs(0.5 * capVolume(r, h), q.volume, 1e-12);
    }
}

test "doubleCap: circles that do not cross, and tangency" {
    const r = 2.0;
    // Nested (parallel planes, and tilted): the smaller cap.
    var q = doubleCap(r, 0.5, 1.5, 0.0);
    try testing.expectApproxEqAbs(capArea(r, 1.5), q.area, 1e-12);
    try testing.expectApproxEqAbs(capVolume(r, 1.5), q.volume, 1e-12);
    q = doubleCap(r, -1.0, 1.8, 0.2);
    try testing.expectApproxEqAbs(capArea(r, 1.8), q.area, 1e-12);
    try testing.expectApproxEqAbs(capVolume(r, 1.8), q.volume, 1e-12);
    // Disjoint.
    q = doubleCap(r, 1.5, 1.5, pi);
    try testing.expectApproxEqAbs(@as(f64, 0.0), q.area, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.0), q.volume, 1e-12);
    q = doubleCap(r, 1.6, 1.7, 2.5);
    try testing.expectApproxEqAbs(@as(f64, 0.0), q.area, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.0), q.volume, 1e-12);
    // Complementary caps that overlap in a band.
    q = doubleCap(r, -1.0, -0.5, pi);
    try testing.expectApproxEqAbs(capArea(r, -1.0) + capArea(r, -0.5) - sphereArea(r), q.area, 1e-12);
    try testing.expectApproxEqAbs(capVolume(r, -1.0) + capVolume(r, -0.5) - ballVolume(r), q.volume, 1e-12);
    // Degenerate caps: empty, and the whole sphere.
    q = doubleCap(r, r, 0.3, std.math.acos(@as(f64, 0.4)));
    try testing.expectApproxEqAbs(@as(f64, 0.0), q.area, 1e-12);
    q = doubleCap(r, 2.0 * r, 0.3, std.math.acos(@as(f64, 0.9)));
    try testing.expectApproxEqAbs(@as(f64, 0.0), q.area, 1e-12);
    q = doubleCap(r, -r, 0.3, std.math.acos(@as(f64, 0.4)));
    try testing.expectApproxEqAbs(capArea(r, 0.3), q.area, 1e-12);
    try testing.expectApproxEqAbs(capVolume(r, 0.3), q.volume, 1e-12);
    // Nothing is NaN on a grid that includes every boundary case.
    const hs = [_]f64{ -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0 };
    const cs = [_]f64{ -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, pi, 4.0 };
    for (hs) |h1| for (hs) |h2| for (cs) |c| {
        q = doubleCap(r, h1, h2, c);
        try testing.expect(std.math.isFinite(q.area) and std.math.isFinite(q.volume));
        try testing.expect(q.area >= 0.0 and q.volume >= 0.0);
    };
}

test "doubleCap: against sampling" {
    var rng = Rng{ .state = 11 };
    const samples = 200_000;
    const golden = pi * (3.0 - @sqrt(5.0));
    for (0..20) |_| {
        const r = 1.0 + rng.next();
        const h1 = (2.0 * rng.next() - 1.0) * r;
        const h2 = (2.0 * rng.next() - 1.0) * r;
        const t = pi * rng.next();
        const u_a: Vec3 = .{ 0.0, 0.0, 1.0 };
        const u_b: Vec3 = .{ @sin(t), 0.0, @cos(t) };
        var on_sphere: usize = 0;
        var in_ball: usize = 0;
        for (0..samples) |s| {
            const fs: f64 = @floatFromInt(s);
            const z = 1.0 - 2.0 * (fs + 0.5) / @as(f64, samples);
            const rho = @sqrt(1.0 - z * z);
            const x: Vec3 = .{ r * rho * @cos(golden * fs), r * rho * @sin(golden * fs), r * z };
            if (dot(x, u_a) >= h1 and dot(x, u_b) >= h2) on_sphere += 1;
            const y: Vec3 = .{ r * (2.0 * rng.next() - 1.0), r * (2.0 * rng.next() - 1.0), r * (2.0 * rng.next() - 1.0) };
            if (dot(y, y) <= r * r and dot(y, u_a) >= h1 and dot(y, u_b) >= h2) in_ball += 1;
        }
        const q = doubleCap(r, h1, h2, t);
        const area_ref = sphereArea(r) * @as(f64, @floatFromInt(on_sphere)) / @as(f64, samples);
        const volume_ref = 8.0 * r * r * r * @as(f64, @floatFromInt(in_ball)) / @as(f64, samples);
        // Fibonacci points: a few 1e-4 of the sphere. Monte Carlo in the
        // cube: standard error at most 0.5 / sqrt(samples) = 1.1e-3 of it.
        try testing.expectApproxEqAbs(area_ref, q.area, 1e-3 * sphereArea(r));
        try testing.expectApproxEqAbs(volume_ref, q.volume, 4.5e-3 * 8.0 * r * r * r);
    }
}

test "powerParts: sums to the volume, symmetric for a regular tetrahedron" {
    const p: [4]Vec3 = .{ .{ 1, 1, 1 }, .{ 1, -1, -1 }, .{ -1, 1, -1 }, .{ -1, -1, 1 } };
    const total = @abs(regular.volume6(p[0], p[1], p[2], p[3])) / 6.0;
    var parts = powerParts(p, .{ 1.0, 1.0, 1.0, 1.0 }).parts;
    for (parts) |x| try testing.expectApproxEqAbs(total / 4.0, x, 1e-12);
    // Unequal weights and an orthocenter outside the tetrahedron.
    const q: [4]Vec3 = .{ .{ 0, 0, 0 }, .{ 3, 0.1, 0 }, .{ 0.2, 2.5, 0 }, .{ 0.3, 0.2, 0.4 } };
    parts = powerParts(q, .{ 2.0, 1.0, 3.0, 0.5 }).parts;
    const total_q = @abs(regular.volume6(q[0], q[1], q[2], q[3])) / 6.0;
    try testing.expectApproxEqAbs(total_q, parts[0] + parts[1] + parts[2] + parts[3], 1e-12);
    // Swapping two vertices swaps their parts.
    const swapped = powerParts(.{ q[1], q[0], q[2], q[3] }, .{ 1.0, 2.0, 3.0, 0.5 }).parts;
    try testing.expectApproxEqAbs(parts[0], swapped[1], 1e-12);
    try testing.expectApproxEqAbs(parts[1], swapped[0], 1e-12);
    try testing.expectApproxEqAbs(parts[2], swapped[2], 1e-12);
}

test "one ball" {
    const allocator = testing.allocator;
    var m = try measureBalls(allocator, &.{.{ 0.5, -0.25, 1.0 }}, &.{1.9});
    defer m.deinit(allocator);
    try testing.expectApproxEqAbs(sphereArea(1.9), m.area, 1e-12);
    try testing.expectApproxEqAbs(ballVolume(1.9), m.volume, 1e-12);
}

test "one ball: simplices by hand" {
    const allocator = testing.allocator;
    const nv = persistence.no_vertex;
    var m = try unionOfBalls(allocator, &.{.{ 0, 0, 0 }}, &.{4.0}, &.{.{ .dim = 0, .vertices = .{ 0, nv, nv, nv }, .value = -4.0 }});
    defer m.deinit(allocator);
    try testing.expectApproxEqAbs(sphereArea(2.0), m.area, 1e-12);
    try testing.expectApproxEqAbs(ballVolume(2.0), m.volume, 1e-12);
}

test "two overlapping balls: lens" {
    const allocator = testing.allocator;
    const cases = [_][3]f64{
        // r1, r2, distance
        .{ 1.5, 1.5, 2.0 },
        .{ 2.0, 1.0, 2.5 },
        .{ 2.0, 1.0, 1.5 }, // center of the small ball inside the large one
        .{ 1.7, 1.2, 0.8 }, // radical plane beyond the small center
        .{ 1.0, 3.0, 3.9 },
    };
    for (cases) |c| {
        const r1 = c[0];
        const r2 = c[1];
        const d = c[2];
        var m = try measureBalls(allocator, &.{ .{ 0.1, 0.2, 0.3 }, .{ 0.1 + d, 0.2, 0.3 } }, &.{ r1, r2 });
        defer m.deinit(allocator);
        const h1 = (d * d + r1 * r1 - r2 * r2) / (2.0 * d);
        const h2 = d - h1;
        const lens = pi * (r1 + r2 - d) * (r1 + r2 - d) *
            (d * d + 2.0 * d * (r1 + r2) - 3.0 * (r1 - r2) * (r1 - r2)) / (12.0 * d);
        try testing.expectApproxEqAbs(ballVolume(r1) + ballVolume(r2) - lens, m.volume, 1e-11);
        try testing.expectApproxEqAbs(2.0 * pi * r1 * (r1 + h1) + 2.0 * pi * r2 * (r2 + h2), m.area, 1e-11);
        try testing.expectApproxEqAbs(2.0 * pi * r1 * (r1 + h1), m.atom_area[0], 1e-11);
        try testing.expectApproxEqAbs(2.0 * pi * r2 * (r2 + h2), m.atom_area[1], 1e-11);
        // Each ball keeps what lies on its side of the radical plane.
        try testing.expectApproxEqAbs(ballVolume(r1) - pi * (r1 - h1) * (r1 - h1) * (2.0 * r1 + h1) / 3.0, m.atom_volume[0], 1e-11);
        try testing.expectApproxEqAbs(ballVolume(r2) - pi * (r2 - h2) * (r2 - h2) * (2.0 * r2 + h2) / 3.0, m.atom_volume[1], 1e-11);
    }
}

test "ball inside another: redundant point contributes nothing" {
    const allocator = testing.allocator;
    var m = try measureBalls(allocator, &.{ .{ 0, 0, 0 }, .{ 0.4, 0.1, -0.2 } }, &.{ 2.5, 1.0 });
    defer m.deinit(allocator);
    try testing.expectApproxEqAbs(sphereArea(2.5), m.area, 1e-11);
    try testing.expectApproxEqAbs(ballVolume(2.5), m.volume, 1e-11);
    try testing.expectEqual(@as(f64, 0.0), m.atom_area[1]);
    try testing.expectEqual(@as(f64, 0.0), m.atom_volume[1]);
}

test "disjoint and tangent balls" {
    const allocator = testing.allocator;
    const radii = [_]f64{ 1.0, 1.5, 0.7 };
    var expected_area: f64 = 0.0;
    var expected_volume: f64 = 0.0;
    for (radii) |r| {
        expected_area += sphereArea(r);
        expected_volume += ballVolume(r);
    }
    // Far apart, then the first two exactly tangent (distance 2.5).
    const layouts = [_][3]Vec3{
        .{ .{ 0, 0, 0 }, .{ 4.0, 0.5, 0 }, .{ -1.0, 5.0, 2.0 } },
        .{ .{ 0, 0, 0 }, .{ 2.5, 0, 0 }, .{ -1.0, 5.0, 2.0 } },
    };
    for (layouts) |centers| {
        var m = try measureBalls(allocator, &centers, &radii);
        defer m.deinit(allocator);
        try testing.expectApproxEqAbs(expected_area, m.area, 1e-9);
        try testing.expectApproxEqAbs(expected_volume, m.volume, 1e-9);
    }
}

/// Compare with sampling: totals relative, per ball as a fraction of the
/// whole sphere / ball so that nearly buried balls do not dominate.
fn expectMatchesSampling(m: Measure, ref: Measure, radii: []const f64, total_tol: f64, area_tol: f64, volume_tol: f64) !void {
    try testing.expectApproxEqRel(ref.area, m.area, total_tol);
    try testing.expectApproxEqRel(ref.volume, m.volume, total_tol);
    for (m.atom_area, ref.atom_area, m.atom_volume, ref.atom_volume, radii) |a, ra, v, rv, r| {
        try testing.expect(std.math.isFinite(a) and std.math.isFinite(v));
        try testing.expect(a >= 0.0 and v >= 0.0);
        try testing.expectApproxEqAbs(ra, a, area_tol * sphereArea(r));
        try testing.expectApproxEqAbs(rv, v, volume_tol * ballVolume(r));
    }
}

test "three mutually overlapping balls" {
    const allocator = testing.allocator;
    const centers = [_]Vec3{ .{ 0, 0, 0 }, .{ 1.6, 0.1, 0 }, .{ 0.7, 1.3, 0.2 } };
    const radii = [_]f64{ 1.4, 1.1, 1.25 };
    var m = try measureBalls(allocator, &centers, &radii);
    defer m.deinit(allocator);
    // 50k Fibonacci points per sphere; 500k box samples: the standard error
    // of the total volume is about 0.15 %, of one ball about 0.3 % of it.
    var ref = try sampleBalls(allocator, &centers, &radii, 50_000, 500_000, 1);
    defer ref.deinit(allocator);
    try expectMatchesSampling(m, ref, &radii, 6e-3, 1e-3, 1.5e-2);
    try testing.expectApproxEqRel(columnVolume(&centers, &radii, 600), m.volume, 1e-5);

    // The same complex written out by hand: the full triangle.
    const nv = persistence.no_vertex;
    const by_hand = [_]persistence.Simplex{
        .{ .dim = 0, .vertices = .{ 0, nv, nv, nv }, .value = -1.0 },
        .{ .dim = 0, .vertices = .{ 1, nv, nv, nv }, .value = -1.0 },
        .{ .dim = 0, .vertices = .{ 2, nv, nv, nv }, .value = -1.0 },
        .{ .dim = 1, .vertices = .{ 0, 1, nv, nv }, .value = -0.5 },
        .{ .dim = 1, .vertices = .{ 0, 2, nv, nv }, .value = -0.5 },
        .{ .dim = 1, .vertices = .{ 1, 2, nv, nv }, .value = -0.5 },
        .{ .dim = 2, .vertices = .{ 0, 1, 2, nv }, .value = -0.1 },
        // Not in the dual complex: ignored.
        .{ .dim = 2, .vertices = .{ 0, 1, 2, nv }, .value = 0.3 },
    };
    var ws: [3]f64 = undefined;
    for (radii, &ws) |r, *w| w.* = r * r;
    var h = try unionOfBalls(allocator, &centers, &ws, &by_hand);
    defer h.deinit(allocator);
    try testing.expectApproxEqAbs(m.area, h.area, 1e-10);
    try testing.expectApproxEqAbs(m.volume, h.volume, 1e-10);
}

test "four mutually overlapping balls" {
    const allocator = testing.allocator;
    // A tight cluster with a common intersection (the tetrahedron is in the
    // dual complex), and a looser one where only pairs and triples overlap.
    const layouts = [_][4]Vec3{
        .{ .{ 0, 0, 0 }, .{ 1.5, 0.1, 0 }, .{ 0.7, 1.3, 0.1 }, .{ 0.8, 0.5, 1.2 } },
        .{ .{ 0, 0, 0 }, .{ 2.1, 0.1, 0 }, .{ 1.0, 1.9, 0.1 }, .{ 1.1, 0.6, 1.8 } },
    };
    const radii = [_]f64{ 1.4, 1.1, 1.25, 1.3 };
    for (layouts, 0..) |centers, case| {
        var m = try measureBalls(allocator, &centers, &radii);
        defer m.deinit(allocator);
        var ref = try sampleBalls(allocator, &centers, &radii, 50_000, 500_000, 2 + case);
        defer ref.deinit(allocator);
        try expectMatchesSampling(m, ref, &radii, 6e-3, 1e-3, 1.5e-2);
        try testing.expectApproxEqRel(columnVolume(&centers, &radii, 600), m.volume, 1e-5);
    }
}

test "four balls: tetrahedron of the dual complex is used" {
    const allocator = testing.allocator;
    const centers = [_]Vec3{ .{ 0, 0, 0 }, .{ 1.5, 0.1, 0 }, .{ 0.7, 1.3, 0.1 }, .{ 0.8, 0.5, 1.2 } };
    var pts: [9]Vec3 = undefined;
    var ws: [9]f64 = undefined;
    @memcpy(pts[0..4], &centers);
    @memcpy(pts[4..], &dummies);
    for ([_]f64{ 1.4, 1.1, 1.25, 1.3 }, ws[0..4]) |r, *w| w.* = r * r;
    @memset(ws[4..], dummy_radius * dummy_radius);
    var tri = try regular.triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    var filtration = try alpha.build(allocator, &pts, &ws, tri.tets);
    defer filtration.deinit(allocator);
    var in_complex: usize = 0;
    for (filtration.simplices) |s| {
        if (s.dim == 3 and s.value <= 0.0) in_complex += 1;
    }
    try testing.expectEqual(@as(usize, 1), in_complex);
}

fn randomCluster(rng: *Rng, centers: []Vec3, radii: []f64, side: f64, r_min: f64, r_max: f64) void {
    for (centers, radii) |*c, *r| {
        c.* = .{ side * rng.next(), side * rng.next(), side * rng.next() };
        r.* = r_min + (r_max - r_min) * rng.next();
    }
}

test "small dense cluster: per-ball area and volume" {
    const allocator = testing.allocator;
    var rng = Rng{ .state = 5 };
    var centers: [14]Vec3 = undefined;
    var radii: [14]f64 = undefined;
    randomCluster(&rng, &centers, &radii, 3.5, 1.0, 2.0);
    var m = try measureBalls(allocator, &centers, &radii);
    defer m.deinit(allocator);
    var ref = try sampleBalls(allocator, &centers, &radii, 30_000, 1_000_000, 6);
    defer ref.deinit(allocator);
    try expectMatchesSampling(m, ref, &radii, 6e-3, 1e-3, 1.5e-2);
    try testing.expectApproxEqRel(columnVolume(&centers, &radii, 600), m.volume, 1e-5);
}

test "random overlapping balls against sampling" {
    const allocator = testing.allocator;
    const Case = struct { n: usize, side: f64, seed: u64 };
    const cases = [_]Case{
        .{ .n = 50, .side = 7.0, .seed = 101 },
        .{ .n = 120, .side = 10.0, .seed = 202 },
        .{ .n = 200, .side = 11.0, .seed = 303 },
        // Sparse: many components and exposed balls.
        .{ .n = 80, .side = 16.0, .seed = 404 },
    };
    for (cases) |case| {
        var rng = Rng{ .state = case.seed };
        const centers = try allocator.alloc(Vec3, case.n);
        defer allocator.free(centers);
        const radii = try allocator.alloc(f64, case.n);
        defer allocator.free(radii);
        randomCluster(&rng, centers, radii, case.side, 1.0, 2.2);

        var m = try measureBalls(allocator, centers, radii);
        defer m.deinit(allocator);
        // 3000 points per sphere; 300k box samples give a standard error of
        // the total volume of about 0.3 %. A single ball gets about 1000 of
        // them, so its volume is only checked to 20 % of a ball.
        var ref = try sampleBalls(allocator, centers, radii, 3000, 300_000, case.seed + 1);
        defer ref.deinit(allocator);
        try expectMatchesSampling(m, ref, radii, 1e-2, 1e-2, 0.2);
        // The total volume is checked much tighter by quadrature.
        try testing.expectApproxEqRel(columnVolume(centers, radii, 400), m.volume, 5e-5);
    }
}

test "equal balls on a lattice: degenerate positions stay finite" {
    const allocator = testing.allocator;
    // 4 x 4 x 4 cubic lattice with spacing 2 and radius 1.2: cospherical
    // cells, many flat tetrahedra candidates and exactly symmetric overlaps.
    var centers: [64]Vec3 = undefined;
    var radii: [64]f64 = undefined;
    for (&centers, &radii, 0..) |*c, *r, i| {
        c.* = .{ 2.0 * @as(f64, @floatFromInt(i % 4)), 2.0 * @as(f64, @floatFromInt((i / 4) % 4)), 2.0 * @as(f64, @floatFromInt(i / 16)) };
        r.* = 1.2;
    }
    var m = try measureBalls(allocator, &centers, &radii);
    defer m.deinit(allocator);
    // Only neighbors along the axes overlap (the diagonal distance 2.83
    // exceeds 2.4), so the closed form is 64 balls minus 144 lenses.
    const cap_volume = pi * 0.2 * 0.2 * (2.0 * 1.2 + 1.0) / 3.0;
    const cap_area = 2.0 * pi * 1.2 * 0.2;
    try testing.expectApproxEqAbs(64.0 * ballVolume(1.2) - 144.0 * 2.0 * cap_volume, m.volume, 1e-6);
    try testing.expectApproxEqAbs(64.0 * sphereArea(1.2) - 144.0 * 2.0 * cap_area, m.area, 1e-6);
}

test "invalid input" {
    const allocator = testing.allocator;
    const nv = persistence.no_vertex;
    try testing.expectError(error.InvalidInput, unionOfBalls(allocator, &.{.{ 0, 0, 0 }}, &.{ 1.0, 2.0 }, &.{}));
    try testing.expectError(error.InvalidInput, unionOfBalls(allocator, &.{.{ 0, 0, 0 }}, &.{-1.0}, &.{}));
    try testing.expectError(error.InvalidInput, unionOfBalls(allocator, &.{.{ 0, 0, 0 }}, &.{1.0}, &.{
        .{ .dim = 1, .vertices = .{ 0, 3, nv, nv }, .value = -1.0 },
    }));
    var m = try unionOfBalls(allocator, &.{}, &.{}, &.{});
    defer m.deinit(allocator);
    try testing.expectEqual(@as(f64, 0.0), m.area);
}

// ===== Reference to near machine precision =====

/// Exposed areas and volume of a union of balls without any triangulation,
/// accurate to about 1e-12 relative. For each sphere the exposed part is
/// integrated over the height `z` of its latitude circles. On one circle
/// the parts inside other balls are exact arcs, so the exposed angle and
/// its first moments are closed forms; between breakpoints (the
/// z-extremes of the circles cut by other spheres and the z of triple
/// points) they are analytic in `z`, so tanh-sinh quadrature converges
/// exponentially despite the square-root behaviour at the breakpoints.
/// The volume follows from the divergence theorem,
/// `V = 1/3 sum_i (r_i A_i + (c_i - o) . N_i)` with `N_i` the vector area
/// of the exposed part of sphere `i`.
const Reference = struct {
    volume: f64,
    area: f64,
    atom_area: []f64,

    fn deinit(self: *Reference, allocator: Allocator) void {
        allocator.free(self.atom_area);
    }
};

/// Plane cutting sphere `i` where ball `j` covers it: a point `x` of the
/// sphere is inside ball `j` iff `n . (x - c_i) > h`.
const CutPlane = struct { n: Vec3, h: f64 };

/// Exposed angle and the integrals of cos and sin over the exposed arcs of
/// the circle at height `z` (relative to the center) on a sphere of radius
/// `r` cut by `planes`.
fn exposedArcs(r: f64, planes: []const CutPlane, arcs: [][2]f64, z: f64) [3]f64 {
    const rho2 = r * r - z * z;
    if (rho2 <= 0.0) return @splat(0.0);
    const rho = @sqrt(rho2);
    var m: usize = 0;
    for (planes) |pl| {
        // Covered where rho nxy cos(phi - phi0) > h - z nz.
        const nxy = @sqrt(pl.n[0] * pl.n[0] + pl.n[1] * pl.n[1]);
        const rhs = pl.h - z * pl.n[2];
        const den = rho * nxy;
        if (!(den > 0.0)) {
            if (rhs < 0.0) return @splat(0.0);
            continue;
        }
        const c = rhs / den;
        if (c >= 1.0) continue;
        if (c <= -1.0) return @splat(0.0);
        const half = std.math.acos(c);
        var a0 = std.math.atan2(pl.n[1], pl.n[0]) - half;
        if (a0 < 0.0) a0 += 2.0 * pi;
        const a1 = a0 + 2.0 * half;
        if (a1 > 2.0 * pi) {
            arcs[m] = .{ a0, 2.0 * pi };
            arcs[m + 1] = .{ 0.0, a1 - 2.0 * pi };
            m += 2;
        } else {
            arcs[m] = .{ a0, a1 };
            m += 1;
        }
    }
    std.mem.sort([2]f64, arcs[0..m], {}, spanLess);
    var out: [3]f64 = @splat(0.0);
    var pos: f64 = 0.0;
    for (arcs[0..m]) |t| {
        if (t[0] > pos) addExposed(&out, pos, t[0]);
        pos = @max(pos, t[1]);
    }
    if (pos < 2.0 * pi) addExposed(&out, pos, 2.0 * pi);
    return out;
}

fn addExposed(out: *[3]f64, a: f64, b: f64) void {
    out[0] += b - a;
    out[1] += @sin(b) - @sin(a);
    out[2] += @cos(a) - @cos(b);
}

/// Integral over `z` in [a, b] of the exposed area density `r * angle` and
/// the vector-area density `(rho cos, rho sin, z * angle)` of a sphere, by
/// tanh-sinh quadrature refined until successive levels agree.
fn exposedPiece(r: f64, planes: []const CutPlane, arcs: [][2]f64, a: f64, b: f64) [4]f64 {
    const half = 0.5 * (b - a);
    var prev: [4]f64 = @splat(0.0);
    var cur: [4]f64 = @splat(0.0);
    var level: u6 = 0;
    while (level <= 10) : (level += 1) {
        const h = 1.0 / @as(f64, @floatFromInt(@as(u64, 1) << level));
        var sum: [4]f64 = @splat(0.0);
        var k: usize = 0;
        while (@as(f64, @floatFromInt(k)) * h <= 3.5) : (k += 1) {
            const t = @as(f64, @floatFromInt(k)) * h;
            const u = 0.5 * pi * std.math.sinh(t);
            const weight = 0.5 * pi * std.math.cosh(t) / (std.math.cosh(u) * std.math.cosh(u));
            // Distance from the end, 1 - tanh(u), without cancellation.
            const gap = half * 2.0 / (1.0 + @exp(2.0 * u));
            for ([_]f64{ b - gap, a + gap }, 0..) |z, side| {
                if (k == 0 and side == 1) break;
                if (!(z > a and z < b)) continue;
                const e = exposedArcs(r, planes, arcs, z);
                const rho = @sqrt(@max(0.0, r * r - z * z));
                sum[0] += weight * r * e[0];
                sum[1] += weight * rho * e[1];
                sum[2] += weight * rho * e[2];
                sum[3] += weight * z * e[0];
            }
        }
        for (&cur, sum) |*c, x| c.* = x * h * half;
        if (level >= 3) {
            var diff: f64 = 0.0;
            for (cur, prev) |c, x| diff = @max(diff, @abs(c - x));
            if (diff <= 1e-14 * (@abs(cur[0]) + r * half)) break;
        }
        prev = cur;
    }
    return cur;
}

fn lessF64(_: void, a: f64, b: f64) bool {
    return a < b;
}

fn referenceUnion(allocator: Allocator, centers: []const Vec3, radii: []const f64) !Reference {
    const n = centers.len;
    const atom_area = try allocator.alloc(f64, n);
    errdefer allocator.free(atom_area);
    const arcs = try allocator.alloc([2]f64, 2 * n + 2);
    defer allocator.free(arcs);
    var breaks: std.ArrayList(f64) = .empty;
    defer breaks.deinit(allocator);
    var planes: std.ArrayList(CutPlane) = .empty;
    defer planes.deinit(allocator);

    var o: Vec3 = @splat(0.0);
    for (centers) |c| {
        for (0..3) |a| o[a] += c[a] / @as(f64, @floatFromInt(n));
    }
    var volume: f64 = 0.0;
    var area: f64 = 0.0;
    for (centers, radii, 0..) |ci, r, i| {
        breaks.clearRetainingCapacity();
        planes.clearRetainingCapacity();
        atom_area[i] = 0.0;
        var buried = false;
        for (centers, radii, 0..) |cj, rj, j| {
            if (j == i) continue;
            const d = sub(cj, ci);
            const dd = @sqrt(dot(d, d));
            if (dd >= r + rj) continue;
            // Inside ball j; of two identical balls the first counts.
            if (dd + r < rj or (dd + r == rj and (dd > 0.0 or j < i))) {
                buried = true;
                break;
            }
            if (dd + rj <= r) continue;
            const h = (dd * dd + (r - rj) * (r + rj)) / (2.0 * dd);
            const u: Vec3 = .{ d[0] / dd, d[1] / dd, d[2] / dd };
            try planes.append(allocator, .{ .n = u, .h = h });
            const rho = @sqrt(@max(0.0, r * r - h * h));
            const s = @sqrt(@max(0.0, 1.0 - u[2] * u[2]));
            try breaks.appendSlice(allocator, &.{ h * u[2] - rho * s, h * u[2] + rho * s });
        }
        if (buried) continue;
        // Triple points: sphere i meets two cut planes.
        for (planes.items, 0..) |p1, a| {
            for (planes.items[a + 1 ..]) |p2| {
                const c12 = dot(p1.n, p2.n);
                const det = 1.0 - c12 * c12;
                if (!(det > 1e-24)) continue;
                const l1 = (p1.h - p2.h * c12) / det;
                const l2 = (p2.h - p1.h * c12) / det;
                const q: Vec3 = .{ l1 * p1.n[0] + l2 * p2.n[0], l1 * p1.n[1] + l2 * p2.n[1], l1 * p1.n[2] + l2 * p2.n[2] };
                const dir = cross(p1.n, p2.n);
                const disc = r * r - dot(q, q);
                if (disc < 0.0) continue;
                const t = @sqrt(disc / dot(dir, dir));
                try breaks.appendSlice(allocator, &.{ q[2] - t * dir[2], q[2] + t * dir[2] });
            }
        }
        try breaks.append(allocator, r);
        std.mem.sort(f64, breaks.items, {}, lessF64);
        var total: [4]f64 = @splat(0.0);
        var lo = -r;
        for (breaks.items) |z| {
            const hi = std.math.clamp(z, -r, r);
            if (!(hi > lo + 1e-15 * r)) continue;
            const piece = exposedPiece(r, planes.items, arcs, lo, hi);
            for (&total, piece) |*t, x| t.* += x;
            lo = hi;
        }
        atom_area[i] = total[0];
        area += total[0];
        const co = sub(ci, o);
        volume += (r * total[0] + co[0] * total[1] + co[1] * total[2] + co[2] * total[3]) / 3.0;
    }
    return .{ .volume = volume, .area = area, .atom_area = atom_area };
}

test "reference union: closed forms" {
    const allocator = testing.allocator;
    // Lens of two balls.
    const r1 = 1.7;
    const r2 = 1.2;
    const d = 2.1;
    var ref = try referenceUnion(allocator, &.{ .{ 0.3, -0.2, 0.1 }, .{ 0.3 + d * 0.6, -0.2 + d * 0.8, 0.1 } }, &.{ r1, r2 });
    defer ref.deinit(allocator);
    const h1 = (d * d + r1 * r1 - r2 * r2) / (2.0 * d);
    try testing.expectApproxEqRel(ballVolume(r1) + ballVolume(r2) - capVolume(r1, h1) - capVolume(r2, d - h1), ref.volume, 1e-12);
    try testing.expectApproxEqRel(2.0 * pi * r1 * (r1 + h1), ref.atom_area[0], 1e-12);
    // The lattice of the test above.
    var centers: [27]Vec3 = undefined;
    var radii: [27]f64 = undefined;
    for (&centers, &radii, 0..) |*c, *r, i| {
        c.* = .{ 2.0 * @as(f64, @floatFromInt(i % 3)), 2.0 * @as(f64, @floatFromInt((i / 3) % 3)), 2.0 * @as(f64, @floatFromInt(i / 9)) };
        r.* = 1.2;
    }
    var lat = try referenceUnion(allocator, &centers, &radii);
    defer lat.deinit(allocator);
    const cap_volume = pi * 0.2 * 0.2 * (2.0 * 1.2 + 1.0) / 3.0;
    const cap_area = 2.0 * pi * 1.2 * 0.2;
    try testing.expectApproxEqRel(27.0 * ballVolume(1.2) - 54.0 * 2.0 * cap_volume, lat.volume, 1e-12);
    try testing.expectApproxEqRel(27.0 * sphereArea(1.2) - 54.0 * 2.0 * cap_area, lat.area, 1e-12);
}

// ===== Near-degenerate configurations =====

/// Triangulate, filter and measure exactly as a caller would (no dummy
/// balls), and require that nothing was flagged.
fn measurePlain(allocator: Allocator, centers: []const Vec3, radii: []const f64) !Measure {
    const ws = try allocator.alloc(f64, centers.len);
    defer allocator.free(ws);
    for (radii, ws) |r, *w| w.* = r * r;
    var tri = try regular.triangulate(allocator, centers, ws, .{});
    defer tri.deinit(allocator);
    var filtration = try alpha.buildCells(allocator, centers, ws, tri.cells(), tri.dim);
    defer filtration.deinit(allocator);
    try testing.expectEqual(@as(u32, 0), filtration.uncertain);
    var m = try unionOfBalls(allocator, centers, ws, filtration.simplices);
    errdefer m.deinit(allocator);
    try testing.expectEqual(@as(u32, 0), m.uncertain);
    return m;
}

/// The measure agrees with `referenceUnion` to `tol` (relative for the
/// totals, of the whole sphere per ball), and per-ball volumes are in range.
fn expectMatchesReference(allocator: Allocator, centers: []const Vec3, radii: []const f64, tol: f64) !void {
    var m = try measurePlain(allocator, centers, radii);
    defer m.deinit(allocator);
    var ref = try referenceUnion(allocator, centers, radii);
    defer ref.deinit(allocator);
    try testing.expectApproxEqRel(ref.volume, m.volume, tol);
    try testing.expectApproxEqRel(ref.area, m.area, tol);
    for (m.atom_area, ref.atom_area, m.atom_volume, radii) |a, ra, v, r| {
        try testing.expectApproxEqAbs(ra, a, tol * sphereArea(r));
        try testing.expect(v >= -tol * ballVolume(r) and v <= (1.0 + tol) * ballVolume(r));
    }
}

/// Through `unionOfBallsOf`: agrees with `referenceUnion` to `tol` in the
/// totals, and per ball to 1e-6 when `per_ball`: the weight perturbation of
/// `unionOfBallsOf` moves the radical plane of balls at distance d by about
/// 1e-8 r^2 / d, so the split between close balls is ill-conditioned.
/// The default pipeline on the same balls must either flag the result or
/// agree to `flag_tol`.
fn expectRobustMatch(allocator: Allocator, centers: []const Vec3, radii: []const f64, tol: f64, per_ball: bool, flag_tol: f64) !void {
    const ws = try allocator.alloc(f64, centers.len);
    defer allocator.free(ws);
    for (radii, ws) |r, *w| w.* = r * r;
    var ref = try referenceUnion(allocator, centers, radii);
    defer ref.deinit(allocator);
    var m = try unionOfBallsOf(allocator, centers, ws);
    defer m.deinit(allocator);
    try testing.expectApproxEqRel(ref.volume, m.volume, tol);
    try testing.expectApproxEqRel(ref.area, m.area, tol);
    for (m.atom_area, ref.atom_area, m.atom_volume, radii) |a, ra, v, r| {
        if (per_ball) try testing.expectApproxEqAbs(ra, a, 1e-6 * sphereArea(r));
        try testing.expect(v >= -tol * ballVolume(r) and v <= (1.0 + tol) * ballVolume(r));
    }

    var tri = try regular.triangulate(allocator, centers, ws, .{});
    defer tri.deinit(allocator);
    var filtration = try alpha.buildCells(allocator, centers, ws, tri.cells(), tri.dim);
    defer filtration.deinit(allocator);
    var plain = try unionOfBalls(allocator, centers, ws, filtration.simplices);
    defer plain.deinit(allocator);
    if (filtration.uncertain == 0 and plain.uncertain == 0) {
        try testing.expectApproxEqRel(ref.volume, plain.volume, flag_tol);
        try testing.expectApproxEqRel(ref.area, plain.area, flag_tol);
    }
}

test "two nearly coincident balls: the default pipeline flags them" {
    // The triangulation perturbs each weight by up to 1e-7; for balls 1e-8
    // apart that moves their radical plane by several Angstrom, so the
    // triangulation belongs to other balls than the ones measured.
    const allocator = testing.allocator;
    const centers = [_]Vec3{ .{ 0, 0, 0 }, .{ 1e-8, 0, 0 }, .{ 2.5, 0.3, 0 }, .{ 1.0, 2.2, 0.4 }, .{ 0.5, 0.4, 2.1 } };
    const ws = [_]f64{ 4.0, 4.0 + 2e-9, 3.0, 3.5, 2.5 };
    var tri = try regular.triangulate(allocator, &centers, &ws, .{});
    defer tri.deinit(allocator);
    var filtration = try alpha.buildCells(allocator, &centers, &ws, tri.cells(), tri.dim);
    defer filtration.deinit(allocator);
    var m = try unionOfBalls(allocator, &centers, &ws, filtration.simplices);
    defer m.deinit(allocator);
    try testing.expect(m.uncertain > 0);
    var radii: [5]f64 = undefined;
    for (ws, &radii) |w, *r| r.* = @sqrt(w);
    try expectRobustMatch(allocator, &centers, &radii, 1e-8, false, 1e-6);
}

test "five nearly coplanar balls: the flat tetrahedron is not in the dual complex" {
    // Pocket alpha spheres whose centers are Voronoi vertices of one Voronoi
    // facet of a protein: coplanar up to rounding. The orthosphere of their
    // flattest tetrahedron has power 9.136e25 (exact rational arithmetic);
    // the former Gram-matrix solve gave -3.49, put it with three of its edges
    // and four triangles in the dual complex, and lost 0.9 % of the volume.
    const allocator = testing.allocator;
    const a = [_]Vec3{
        .{ -79.89980126058686, -4.529316592578626, 3.8249664058791093 },
        .{ -79.79227773120822, -5.512998043260147, 4.92263927115941 },
        .{ -79.86368977956376, -5.937150802077377, 5.109485854045207 },
        .{ -80.42374842348192, -6.924339390622948, 4.5864146594831965 },
        .{ -81.0360452793012, -6.686716947522887, 2.895173193635079 },
    };
    const a_w = [_]f64{ 9.070649821996291, 5.164983766520211, 4.3465919964737845, 3.7228991054662144, 7.351216503914152 };
    const b = [_]Vec3{
        .{ -23.52972962352062, 22.935490616925158, -57.5764533666218 },
        .{ -22.960505855639596, 23.791459427096598, -57.56824007775328 },
        .{ -22.99749741003625, 23.88444566363754, -57.49369149806451 },
        .{ -23.125773773763097, 23.91175775396105, -57.3842885262262 },
        .{ -23.58853132732864, 23.39932064727754, -57.298290811461165 },
    };
    const b_w = [_]f64{ 3.8032539052297722, 4.2978302329476925, 4.39588802958992, 4.420175891701467, 4.035075226071906 };
    // Reference values (referenceUnion, agreeing to 1e-12 with each other
    // under rotation; the error estimate of the quadrature is ~1e-12).
    const expected = [_][2]f64{ .{ 173.685124992031, 157.540960038638 }, .{ 52.781785569672, 68.811216132588 } };
    inline for (.{ .{ &a, &a_w }, .{ &b, &b_w } }, expected) |c, e| {
        var radii: [5]f64 = undefined;
        for (c[1], &radii) |w, *r| r.* = @sqrt(w);
        var m = try measurePlain(allocator, c[0], &radii);
        defer m.deinit(allocator);
        try testing.expectApproxEqRel(e[0], m.volume, 1e-11);
        try testing.expectApproxEqRel(e[1], m.area, 1e-11);
        try expectMatchesReference(allocator, c[0], &radii, 1e-10);
    }
    // The flat tetrahedron's power, against exact rational arithmetic.
    const tet = [_]Vec3{ a[0], a[1], a[2], a[4] };
    const s = ortho.orthoSphere(&tet, &.{ a_w[0], a_w[1], a_w[2], a_w[4] }).?;
    try testing.expect(s.reliable());
    try testing.expectApproxEqRel(@as(f64, 9.136380161066274e25), s.power, 1e-9);
}

fn unitVector(rng: *Rng) Vec3 {
    while (true) {
        const v: Vec3 = .{ 2.0 * rng.next() - 1.0, 2.0 * rng.next() - 1.0, 2.0 * rng.next() - 1.0 };
        const l = @sqrt(dot(v, v));
        if (l > 0.1 and l <= 1.0) return .{ v[0] / l, v[1] / l, v[2] / l };
    }
}

/// `zig build test-measure` runs the families below in full; `zig build
/// test` runs a thin slice of each (they are slow in Debug).
const heavy_tests = @import("test_options").heavy;

/// Offsets from 1e-1 down to 0, to approach each degeneracy at every scale.
const offsets = if (heavy_tests) [_]f64{ 1e-1, 1e-4, 1e-8, 1e-12, 1e-15, 0.0 } else [_]f64{ 1e-1, 1e-12 };

test "near-degenerate families against the reference" {
    const allocator = testing.allocator;
    var rng = Rng{ .state = 2024 };
    var centers: [24]Vec3 = undefined;
    var radii: [24]f64 = undefined;
    // Tolerance for the default pipeline when it does not flag the result.
    const tol = 1e-9;
    for (offsets, 0..) |eps, it| {
        // Nearly coincident pairs, triples and quadruples, with equal and
        // slightly different radii, inside a cluster.
        for (2..5) |k| {
            for ([_]bool{ true, false }) |equal| {
                const n = 9;
                randomCluster(&rng, centers[0..n], radii[0..n], 5.0, 1.8, 3.0);
                for (1..k) |a| {
                    const u = unitVector(&rng);
                    for (0..3) |x| centers[n - 1 + a][x] = centers[0][x] + eps * rng.next() * u[x];
                    radii[n - 1 + a] = if (equal) radii[0] else radii[0] + eps * (2.0 * rng.next() - 1.0);
                }
                try expectRobustMatch(allocator, centers[0 .. n - 1 + k], radii[0 .. n - 1 + k], 1e-8, eps >= 1e-1, 1e-5);
            }
        }
        // Nearly tangent, externally and internally, from either side.
        for ([_]f64{ 1.0, -1.0 }) |sign| {
            for ([_]bool{ true, false }) |external| {
                const n = 8;
                randomCluster(&rng, centers[0..n], radii[0..n], 7.0, 1.5, 2.5);
                const u = unitVector(&rng);
                radii[n] = 1.5 + rng.next();
                const d = (if (external) radii[0] + radii[n] else @abs(radii[0] - radii[n])) + sign * eps;
                for (0..3) |x| centers[n][x] = centers[0][x] + d * u[x];
                try expectRobustMatch(allocator, centers[0 .. n + 1], radii[0 .. n + 1], 1e-8, true, tol);
            }
        }
        // Nearly cospherical centers, equal radii.
        {
            const n = 7 + it % 6;
            const big = 2.0 + 2.0 * rng.next();
            const r = 1.0 + 1.5 * rng.next();
            for (centers[0..n], radii[0..n]) |*c, *x| {
                const u = unitVector(&rng);
                const rr = big + eps * (2.0 * rng.next() - 1.0);
                c.* = .{ 10.0 + rr * u[0], -3.0 + rr * u[1], 7.0 + rr * u[2] };
                x.* = r;
            }
            try expectRobustMatch(allocator, centers[0..n], radii[0..n], 1e-8, true, tol);
        }
        // Nearly coplanar centers far from the origin (flat tetrahedra),
        // plus a few balls off the plane.
        {
            const n = 8 + it % 8;
            const o: Vec3 = .{ 160.0 * rng.next() - 80.0, 160.0 * rng.next() - 80.0, 160.0 * rng.next() - 80.0 };
            const e1 = unitVector(&rng);
            var e2 = unitVector(&rng);
            const d12 = dot(e1, e2);
            for (0..3) |x| e2[x] -= d12 * e1[x];
            const normal = unitVector(&rng);
            for (0..n) |k| {
                const s = 6.0 * rng.next() - 3.0;
                const t = 6.0 * rng.next() - 3.0;
                const h = eps * (2.0 * rng.next() - 1.0);
                for (0..3) |x| centers[k][x] = o[x] + s * e1[x] + t * e2[x] + h * normal[x];
                radii[k] = 1.8 + 1.2 * rng.next();
            }
            for (n..n + 3) |k| {
                for (0..3) |x| centers[k][x] = o[x] + 6.0 * rng.next() - 3.0;
                radii[k] = 1.8 + 1.2 * rng.next();
            }
            try expectRobustMatch(allocator, centers[0 .. n + 3], radii[0 .. n + 3], 1e-8, true, tol);
        }
        // Balls nested in another, nearly internally tangent: removing them
        // changes nothing.
        {
            const n = 8;
            randomCluster(&rng, centers[0..n], radii[0..n], 6.0, 1.5, 3.0);
            for (n..n + 2) |k| {
                const u = unitVector(&rng);
                radii[k] = radii[0] * (0.3 + 0.6 * rng.next());
                const d = radii[0] - radii[k] - eps;
                for (0..3) |x| centers[k][x] = centers[0][x] + d * u[x];
            }
            try expectRobustMatch(allocator, centers[0 .. n + 2], radii[0 .. n + 2], 1e-8, true, tol);
            var ws: [24]f64 = undefined;
            for (radii[0 .. n + 2], ws[0 .. n + 2]) |r, *w| w.* = r * r;
            var with = try unionOfBallsOf(allocator, centers[0 .. n + 2], ws[0 .. n + 2]);
            defer with.deinit(allocator);
            var without = try unionOfBallsOf(allocator, centers[0..n], ws[0..n]);
            defer without.deinit(allocator);
            try testing.expectApproxEqRel(without.volume, with.volume, 1e-12);
            try testing.expectApproxEqRel(without.area, with.area, 1e-12);
        }
    }
}

test "chains and random clusters against the reference; invariance" {
    const allocator = testing.allocator;
    var rng = Rng{ .state = 77 };
    var centers: [40]Vec3 = undefined;
    var radii: [40]f64 = undefined;
    var moved: [40]Vec3 = undefined;
    var perm_c: [40]Vec3 = undefined;
    var perm_r: [40]f64 = undefined;
    for (0..if (heavy_tests) 6 else 2) |it| {
        // A chain: straight (collinear centers) or wiggling.
        const n = 12 + 4 * it;
        var p: Vec3 = @splat(0.0);
        var dir = unitVector(&rng);
        for (centers[0..n], radii[0..n]) |*c, *r| {
            c.* = p;
            r.* = if (it % 2 == 0) 1.5 else 1.2 + 0.8 * rng.next();
            if (it >= 2) {
                const u = unitVector(&rng);
                for (0..3) |x| dir[x] += 0.3 * u[x];
                const l = @sqrt(dot(dir, dir));
                for (&dir) |*x| x.* /= l;
            }
            for (0..3) |x| p[x] += 2.0 * dir[x];
        }
        try expectMatchesReference(allocator, centers[0..n], radii[0..n], 1e-9);

        // A random pocket-sized cluster, then the same balls moved rigidly
        // and permuted.
        const m = 15 + 4 * it;
        randomCluster(&rng, centers[0..m], radii[0..m], 4.0 + @as(f64, @floatFromInt(m)) / 10.0, 1.8, 4.6);
        try expectMatchesReference(allocator, centers[0..m], radii[0..m], 1e-9);
        var base = try measurePlain(allocator, centers[0..m], radii[0..m]);
        defer base.deinit(allocator);
        const axis = unitVector(&rng);
        const angle = 2.0 * pi * rng.next();
        const shift: Vec3 = .{ 100.0 * rng.next() - 50.0, 100.0 * rng.next() - 50.0, 100.0 * rng.next() - 50.0 };
        for (centers[0..m], moved[0..m]) |c, *q| {
            const along = dot(axis, c);
            const ac = cross(axis, c);
            for (0..3) |x| q[x] = c[x] * @cos(angle) + ac[x] * @sin(angle) + axis[x] * along * (1.0 - @cos(angle)) + shift[x];
        }
        var rigid = try measurePlain(allocator, moved[0..m], radii[0..m]);
        defer rigid.deinit(allocator);
        try testing.expectApproxEqRel(base.volume, rigid.volume, 1e-11);
        try testing.expectApproxEqRel(base.area, rigid.area, 1e-11);
        for (0..m) |k| {
            perm_c[k] = centers[(k * 7 + 3) % m];
            perm_r[k] = radii[(k * 7 + 3) % m];
        }
        if (m % 7 == 0) continue; // not a permutation
        var permuted = try measurePlain(allocator, perm_c[0..m], perm_r[0..m]);
        defer permuted.deinit(allocator);
        try testing.expectApproxEqRel(base.volume, permuted.volume, 1e-12);
        try testing.expectApproxEqRel(base.area, permuted.area, 1e-12);
    }
}
