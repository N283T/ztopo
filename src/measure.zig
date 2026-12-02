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

pub const Vec3 = regular.Vec3;

const pi = std.math.pi;

pub const Measure = struct {
    volume: f64,
    area: f64,
    /// Per input point contributions (0 for redundant points); sums equal the totals.
    atom_area: []f64,
    atom_volume: []f64,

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

// ===== Closed forms on one ball =====

/// Area of the part of a sphere of radius `r` beyond a plane at signed
/// distance `h` from the center.
fn capArea(r: f64, h: f64) f64 {
    const hc = std.math.clamp(h, -r, r);
    return 2.0 * pi * r * (r - hc);
}

/// Volume of the part of a ball of radius `r` beyond a plane at signed
/// distance `h` from the center.
fn capVolume(r: f64, h: f64) f64 {
    const hc = std.math.clamp(h, -r, r);
    return pi * (r - hc) * (r - hc) * (2.0 * r + hc) / 3.0;
}

const AreaVolume = struct { area: f64, volume: f64 };

/// Area and volume of the intersection of two caps of a ball of radius `r`
/// centered at the origin: `{x : x.u1 >= h1, x.u2 >= h2}` for unit vectors
/// `u1`, `u2` with `u1.u2 = cos_t`.
///
/// Area by Gauss-Bonnet on the digon bounded by the two circle arcs: the
/// arc of circle `a` inside the other cap spans the angle `psi_a` and has
/// total geodesic curvature `(h_a / r) psi_a`, and the interior angle at
/// both corners is `beta`. Volume by the divergence theorem from a point on
/// the line shared by the two planes, so only the spherical patch and its
/// vector area (minus that of the two circular segments) contribute.
///
/// When the two circles do not cross (nested, disjoint or complementary
/// caps) the clamped expressions reduce to the correct limits.
fn doubleCap(r: f64, h1_in: f64, h2_in: f64, cos_in: f64) AreaVolume {
    const h1 = std.math.clamp(h1_in, -r, r);
    const h2 = std.math.clamp(h2_in, -r, r);
    const c = std.math.clamp(cos_in, -1.0, 1.0);
    const rho1 = r * r - h1 * h1;
    const rho2 = r * r - h2 * h2;

    // Half chord of the two circles times sin(theta).
    const chord = @sqrt(@max(0.0, r * r * (1.0 - c * c) - (h1 * h1 + h2 * h2 - 2.0 * h1 * h2 * c)));
    const psi1 = 2.0 * std.math.atan2(chord, h2 - h1 * c);
    const psi2 = 2.0 * std.math.atan2(chord, h1 - h2 * c);

    const num = r * r * c - h1 * h2;
    const den = @sqrt(rho1 * rho2);
    const cos_corner = if (den > 0.0)
        std.math.clamp(num / den, -1.0, 1.0)
    else if (num >= 0.0)
        @as(f64, 1.0)
    else
        @as(f64, -1.0);
    const beta = pi - std.math.acos(cos_corner);

    const area = @max(0.0, 2.0 * r * r * beta - r * (h1 * psi1 + h2 * psi2));
    const seg1 = 0.5 * rho1 * (psi1 - @sin(psi1));
    const seg2 = 0.5 * rho2 * (psi2 - @sin(psi2));
    const volume = @max(0.0, (r * area - h1 * seg1 - h2 * seg2) / 3.0);
    return .{ .area = area, .volume = volume };
}

// ===== Geometry of the complex =====

/// Signed distance from `p_i` to the radical plane of balls `i` and `j`,
/// along `p_j - p_i`. Null for coincident centers.
fn planeDistance(pi_: Vec3, wi: f64, pj: Vec3, wj: f64) ?f64 {
    const e = sub(pj, pi_);
    const d2 = dot(e, e);
    if (!(d2 > 0.0)) return null;
    return (d2 + wi - wj) / (2.0 * @sqrt(d2));
}

/// Interior dihedral angle of tetrahedron `a b c d` at edge `a b`.
fn dihedral(a: Vec3, b: Vec3, c: Vec3, d: Vec3) f64 {
    const e = sub(b, a);
    const ee = dot(e, e);
    if (!(ee > 0.0)) return 0.0;
    const ac = sub(c, a);
    const ad = sub(d, a);
    // Components orthogonal to the edge.
    const cos_part = dot(ac, ad) - dot(ac, e) * dot(ad, e) / ee;
    const sin_part = @abs(regular.volume6(a, b, c, d)) / @sqrt(ee);
    return std.math.atan2(sin_part, cos_part);
}

/// Signed volumes of the four parts of tetrahedron `p` in the power cells of
/// its vertices. The parts sum to the volume. Each part is the fan of
/// simplices (vertex, edge orthocenter, triangle orthocenter, orthocenter),
/// counted with sign so that orthocenters outside the tetrahedron are handled.
fn powerParts(p: [4]Vec3, w: [4]f64) [4]f64 {
    const total = regular.volume6(p[0], p[1], p[2], p[3]);
    const even_split: [4]f64 = @splat(@abs(total) / 24.0);
    const z = (regular.orthoSphere(&p, &w) orelse return even_split).center;

    var parts: [4]f64 = @splat(0.0);
    for (0..4) |i| {
        for (0..4) |j| {
            if (j == i) continue;
            const y = (regular.orthoSphere(&.{ p[i], p[j] }, &.{ w[i], w[j] }) orelse return even_split).center;
            for (0..4) |k| {
                if (k == i or k == j) continue;
                const l = 6 - i - j - k;
                const cf = (regular.orthoSphere(&.{ p[i], p[j], p[k] }, &.{ w[i], w[j], w[k] }) orelse return even_split).center;
                const orientation = regular.volume6(p[i], p[j], p[k], p[l]);
                const piece = regular.volume6(p[i], y, cf, z) / 6.0;
                parts[i] += if (orientation >= 0.0) piece else -piece;
            }
        }
    }
    return parts;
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
pub fn unionOfBalls(
    allocator: Allocator,
    points: []const [3]f64,
    weights: []const f64,
    simplices: []const persistence.Simplex,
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
        for (0..4) |a| atom_volume[v[a]] += parts[a];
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
                    const cos_t = dot(ej, ek) / @sqrt(dot(ej, ej) * dot(ek, ek));
                    const cut = doubleCap(@sqrt(weights[i]), hj, hk, cos_t);
                    atom_area[i] += g * cut.area;
                    atom_volume[i] += g * cut.volume;
                }
            },
            else => {},
        }
    }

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
    return .{ .volume = volume, .area = area, .atom_area = atom_area, .atom_volume = atom_volume };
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
    var q = doubleCap(r, 0.0, 0.0, 0.0);
    try testing.expectApproxEqAbs(sphereArea(r) / 4.0, q.area, 1e-12);
    try testing.expectApproxEqAbs(ballVolume(r) / 4.0, q.volume, 1e-12);
    // Planes through the center at angle t between normals: a wedge of
    // opening pi - t.
    for ([_]f64{ 0.3, 1.0, 2.0, 3.0 }) |t| {
        q = doubleCap(r, 0.0, 0.0, @cos(t));
        try testing.expectApproxEqAbs(sphereArea(r) * (pi - t) / (2.0 * pi), q.area, 1e-12);
        try testing.expectApproxEqAbs(ballVolume(r) * (pi - t) / (2.0 * pi), q.volume, 1e-12);
    }
    // A cap halved by an orthogonal plane through the center.
    for ([_]f64{ -1.2, -0.4, 0.5, 1.6 }) |h| {
        q = doubleCap(r, h, 0.0, 0.0);
        try testing.expectApproxEqAbs(0.5 * capArea(r, h), q.area, 1e-12);
        try testing.expectApproxEqAbs(0.5 * capVolume(r, h), q.volume, 1e-12);
        q = doubleCap(r, 0.0, h, 0.0);
        try testing.expectApproxEqAbs(0.5 * capArea(r, h), q.area, 1e-12);
        try testing.expectApproxEqAbs(0.5 * capVolume(r, h), q.volume, 1e-12);
    }
}

test "doubleCap: circles that do not cross, and tangency" {
    const r = 2.0;
    // Nested (parallel planes, and tilted): the smaller cap.
    var q = doubleCap(r, 0.5, 1.5, 1.0);
    try testing.expectApproxEqAbs(capArea(r, 1.5), q.area, 1e-12);
    try testing.expectApproxEqAbs(capVolume(r, 1.5), q.volume, 1e-12);
    q = doubleCap(r, -1.0, 1.8, @cos(0.2));
    try testing.expectApproxEqAbs(capArea(r, 1.8), q.area, 1e-12);
    try testing.expectApproxEqAbs(capVolume(r, 1.8), q.volume, 1e-12);
    // Disjoint.
    q = doubleCap(r, 1.5, 1.5, -1.0);
    try testing.expectApproxEqAbs(@as(f64, 0.0), q.area, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.0), q.volume, 1e-12);
    q = doubleCap(r, 1.6, 1.7, @cos(2.5));
    try testing.expectApproxEqAbs(@as(f64, 0.0), q.area, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.0), q.volume, 1e-12);
    // Complementary caps that overlap in a band.
    q = doubleCap(r, -1.0, -0.5, -1.0);
    try testing.expectApproxEqAbs(capArea(r, -1.0) + capArea(r, -0.5) - sphereArea(r), q.area, 1e-12);
    try testing.expectApproxEqAbs(capVolume(r, -1.0) + capVolume(r, -0.5) - ballVolume(r), q.volume, 1e-12);
    // Degenerate caps: empty, and the whole sphere.
    q = doubleCap(r, r, 0.3, 0.4);
    try testing.expectApproxEqAbs(@as(f64, 0.0), q.area, 1e-12);
    q = doubleCap(r, 2.0 * r, 0.3, 0.9);
    try testing.expectApproxEqAbs(@as(f64, 0.0), q.area, 1e-12);
    q = doubleCap(r, -r, 0.3, 0.4);
    try testing.expectApproxEqAbs(capArea(r, 0.3), q.area, 1e-12);
    try testing.expectApproxEqAbs(capVolume(r, 0.3), q.volume, 1e-12);
    // Nothing is NaN on a grid that includes every boundary case.
    const hs = [_]f64{ -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0 };
    const cs = [_]f64{ -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5 };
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
        const q = doubleCap(r, h1, h2, @cos(t));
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
    var parts = powerParts(p, .{ 1.0, 1.0, 1.0, 1.0 });
    for (parts) |x| try testing.expectApproxEqAbs(total / 4.0, x, 1e-12);
    // Unequal weights and an orthocenter outside the tetrahedron.
    const q: [4]Vec3 = .{ .{ 0, 0, 0 }, .{ 3, 0.1, 0 }, .{ 0.2, 2.5, 0 }, .{ 0.3, 0.2, 0.4 } };
    parts = powerParts(q, .{ 2.0, 1.0, 3.0, 0.5 });
    const total_q = @abs(regular.volume6(q[0], q[1], q[2], q[3])) / 6.0;
    try testing.expectApproxEqAbs(total_q, parts[0] + parts[1] + parts[2] + parts[3], 1e-12);
    // Swapping two vertices swaps their parts.
    const swapped = powerParts(.{ q[1], q[0], q[2], q[3] }, .{ 1.0, 2.0, 3.0, 0.5 });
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
