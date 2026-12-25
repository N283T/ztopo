//! Discrete flow pockets, voids, and mouths on a 3D weighted alpha complex
//! (Edelsbrunner, Facello, & Liang 1998; CASTp).
//!
//! Given a 3D weighted Delaunay (regular) triangulation and its alpha
//! filtration at `level` (typically `0.0` for solvent-accessible balls
//! `w_i = (r_vdw + r_probe)^2`):
//!
//! 1. **Discrete flow relation** `tau -> sigma`: an empty tetrahedron
//!    `tau = (a, b, c, d)` flows across an empty triangle `Delta = (a, b, c)`
//!    to its adjacent tetrahedron `sigma` (or the exterior sink `tau_inf` on
//!    the convex hull) when `tau`'s orthocenter lies strictly on the opposite
//!    side of `aff(Delta)` from `d` — algebraically equivalent to `d` lying
//!    strictly inside the smallest orthosphere of `Delta` (`excess < 0`).
//!    Evaluated with certified error bounds and double-double fallback
//!    (`ortho.zig`) plus regularity monotonicity, yielding a strictly acyclic
//!    directed graph (DAG), verified via Kahn's topological sort.
//! 2. **Pocket extraction**: reverse BFS from `tau_inf` in `O(|T_empty|)`
//!    computes `T_pocket = T_empty \ anc(tau_inf)`. Connected components of
//!    `T_pocket` across empty triangles (`Delta not in K_level`) are:
//!    - **Voids**: 0 empty boundary triangles (exact 1-to-1 match with
//!      `voids.findVoids` at the same `level`).
//!    - **Pockets**: `>= 1` empty boundary triangles.
//! 3. **Mouths**: empty boundary triangles of a pocket are partitioned into
//!    connected components across shared empty edges (`e not in K_level`).
//!    Each mouth's exact uncovered area `Area(Delta \ union D_i)`, perimeter,
//!    centroid, and outward normal are computed analytically via 2D power-cell
//!    decomposition of each triangle (exact for disjoint, pairwise-overlapping,
//!    and triple-overlapping disks).
//! 4. **Analytical SA volume and surface area**: exact inclusion-exclusion over
//!    the pocket/void tetrahedra leveraging `measure.zig`'s exact solid-angle,
//!    dihedral cap, and double-cap geometry.

const std = @import("std");
const Allocator = std.mem.Allocator;
const regular = @import("regular.zig");
const alpha = @import("alpha.zig");
const ortho = @import("ortho.zig");
const persistence = @import("persistence.zig");
const measure = @import("measure.zig");

pub const Vec3 = regular.Vec3;
pub const Simplex = persistence.Simplex;

const pi = std.math.pi;

pub const Kind = enum {
    void,
    pocket,
};

pub const Mouth = struct {
    /// Analytical uncovered mouth area (Angstrom^2):
    /// sum over triangles Delta in this mouth of Area(Delta \ union D_i).
    area: f64,
    /// Analytical mouth perimeter (Angstrom):
    /// boundary ball circular arcs plus any uncovered open boundary edges.
    perimeter: f64,
    /// Area-weighted centroid of the mouth opening.
    centroid: Vec3,
    /// Unit area-weighted outward normal of the mouth opening (out of the pocket).
    normal: Vec3,
    /// Number of empty boundary triangles forming this mouth.
    triangles: u32,
    /// Indices into `simplices` of this mouth's empty boundary triangles, ascending.
    triangle_simplices: []u32,
    /// Lining atom indices of this mouth, ascending and deduplicated.
    atoms: []u32,
};

pub const Pocket = struct {
    /// `.void` when `mouths.len == 0`, `.pocket` when `mouths.len >= 1`.
    kind: Kind,
    /// Number of empty tetrahedra in this component.
    tetrahedra: u32,
    /// Total volume of the empty tetrahedra (Angstrom^3).
    tet_volume: f64,
    /// Exact analytical solvent-accessible (SA) volume (Angstrom^3):
    /// `Vol(P) - Vol(P intersect union B_i)`.
    sa_volume: f64,
    /// Exact analytical solvent-accessible (SA) surface area (Angstrom^2):
    /// `Area(dU intersect int(P))`.
    sa_area: f64,
    /// H2 persistence birth alpha if `pairs` was provided and matched, else NaN.
    birth: f64,
    /// Alpha at which this pocket/void is completely filled (max tet filtration value).
    death: f64,
    /// Volume-weighted centroid of the component's tetrahedra.
    centroid: Vec3,
    /// Indices into `simplices` of the empty tetrahedra in this component, ascending.
    tet_simplices: []u32,
    /// Indices into `simplices` of the finite sinks (out-degree 0 in the flow DAG)
    /// belonging to this component, ascending. Nonempty for every pocket/void.
    sinks: []u32,
    /// Lining atom indices (vertices of the component's tetrahedra), ascending and deduplicated.
    atoms: []u32,
    /// Distinct mouths (connected components of empty boundary triangles across
    /// empty edges), sorted by decreasing `area`. Empty for voids.
    mouths: []Mouth,
    /// Total analytical mouth area across all mouths.
    mouth_area: f64,
    /// Total analytical mouth perimeter across all mouths.
    mouth_perimeter: f64,
};

pub const FlowStats = struct {
    /// Total empty tetrahedra (`value > level`).
    empty_tets: u32 = 0,
    /// Empty tetrahedra reaching `tau_inf` in the flow DAG (`|anc(tau_inf)|`).
    exterior_tets: u32 = 0,
    /// Empty tetrahedra in pockets and voids (`empty_tets - exterior_tets`).
    pocket_tets: u32 = 0,
    /// Total finite sinks (empty tets with out-degree 0 in the flow DAG).
    finite_sinks: u32 = 0,
    /// Total directed edges in the flow DAG (including edges to `tau_inf`).
    flow_edges: u32 = 0,
    /// Verified DAG acyclicity via Kahn's topological sort.
    acyclic: bool = true,
};

pub const Result = struct {
    /// Pockets and voids, sorted by decreasing `sa_volume` (then `death`, then `atoms[0]`).
    items: []Pocket,
    stats: FlowStats,

    pub fn deinit(self: *Result, allocator: Allocator) void {
        for (self.items) |p| freePocket(allocator, p);
        allocator.free(self.items);
        self.* = undefined;
    }

    pub fn voidCount(self: Result) usize {
        var n: usize = 0;
        for (self.items) |p| {
            if (p.kind == .void) n += 1;
        }
        return n;
    }

    pub fn pocketCount(self: Result) usize {
        var n: usize = 0;
        for (self.items) |p| {
            if (p.kind == .pocket) n += 1;
        }
        return n;
    }
};

fn freePocket(allocator: Allocator, p: Pocket) void {
    allocator.free(p.tet_simplices);
    allocator.free(p.sinks);
    allocator.free(p.atoms);
    for (p.mouths) |m| {
        allocator.free(m.triangle_simplices);
        allocator.free(m.atoms);
    }
    allocator.free(p.mouths);
}

pub const Error = error{
    /// Mismatched slice lengths, non-finite inputs, or vertex index out of range.
    InvalidInput,
} || Allocator.Error;

pub const Options = struct {
    /// Weight perturbation amplitude used when building the triangulation
    /// (`regular.Options.perturbation`). When nonzero, flow predicates use the
    /// matching perturbed weights `w_i - perturbation * jitter(i)` while
    /// analytical volumes, areas, and mouths still use the exact input `weights`.
    perturbation: f64 = 0.0,
};

pub const AnalyzeOptions = struct {
    /// Deterministic weight perturbation amplitude for breaking co-spherical
    /// ties consistently across triangulation, alpha filtration, and flow.
    perturbation: f64 = (regular.Options{}).perturbation,
    /// Also compute persistent homology to populate `Pocket.birth`.
    compute_persistence: bool = true,
};

pub const Analysis = struct {
    triangulation: regular.Triangulation,
    filtration: alpha.Filtration,
    homology: ?persistence.Result,
    result: Result,

    pub fn deinit(self: *Analysis, allocator: Allocator) void {
        self.result.deinit(allocator);
        if (self.homology) |*h| h.deinit(allocator);
        self.filtration.deinit(allocator);
        self.triangulation.deinit(allocator);
        self.* = undefined;
    }
};

pub const AnalyzeError = Error || regular.Error || persistence.Error;

// ===== Vector helpers =====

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
    return .{
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
}

/// Deterministic per-index jitter in [-1, 1), identical to `regular.zig`.
fn jitter(i: usize) f64 {
    var z: u64 = @as(u64, i) +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    z ^= z >> 31;
    return @as(f64, @floatFromInt(z >> 11)) / @as(f64, 1 << 52) - 1.0;
}

fn find(parent: []u32, x: u32) u32 {
    var r = x;
    while (parent[r] != r) r = parent[r];
    var c = x;
    while (parent[c] != r) {
        const next = parent[c];
        parent[c] = r;
        c = next;
    }
    return r;
}

fn unite(parent: []u32, a: u32, b: u32) void {
    const ra = find(parent, a);
    const rb = find(parent, b);
    if (ra != rb) parent[ra] = rb;
}

fn sortUnique(list: *std.ArrayList(u32)) void {
    std.mem.sort(u32, list.items, {}, std.sort.asc(u32));
    var n: usize = 0;
    for (list.items) |v| {
        if (n == 0 or list.items[n - 1] != v) {
            list.items[n] = v;
            n += 1;
        }
    }
    list.shrinkRetainingCapacity(n);
}

// ===== Certified flow predicate =====

/// Certified test of whether vertex `q` lies strictly inside the smallest
/// orthosphere of triangle `tri` (equivalently, the orthocenter of `(tri, q)`
/// lies strictly on the opposite side of `aff(tri)` from `q`, so `(tri, q)`
/// flows across `tri`). Uses f64 error bounds with 106-bit double-double
/// fallback via `ortho.excessWide`. Returns false on exact orthogonality (`0`)
/// or unresolvable degeneracies.
pub fn triangleConflicts(
    points: []const Vec3,
    weights: []const f64,
    tri: [3]u32,
    tri_sphere: ?ortho.Sphere,
    q: u32,
) bool {
    if (tri_sphere) |sp| {
        const ex = sp.excess(points[q], weights[q]);
        if (@abs(ex) > sp.excessErr(points[q], weights[q])) return ex < 0.0;
    }
    const pts = [3]Vec3{ points[tri[0]], points[tri[1]], points[tri[2]] };
    const ws = [3]f64{ weights[tri[0]], weights[tri[1]], weights[tri[2]] };
    const wide = ortho.excessWide(&pts, &ws, points[q], weights[q]) orelse return false;
    if (@abs(wide.value) > wide.err) return wide.value < 0.0;
    return false;
}

// ===== Exact 2D analytical mouth geometry =====

const Vec2 = [2]f64;

fn sub2(a: Vec2, b: Vec2) Vec2 {
    return .{ a[0] - b[0], a[1] - b[1] };
}

fn dot2d(a: Vec2, b: Vec2) f64 {
    return a[0] * b[0] + a[1] * b[1];
}

fn cross2d(a: Vec2, b: Vec2) f64 {
    return a[0] * b[1] - a[1] * b[0];
}

/// Sutherland-Hodgman clip of convex polygon `poly[0..len]` to the half-plane
/// `n . x <= c`. Writes into `out` and returns the new vertex count.
fn clipHalfPlane(poly: []const Vec2, n: Vec2, c: f64, out: *[8]Vec2) usize {
    if (poly.len < 3) return 0;
    var count: usize = 0;
    var prev = poly[poly.len - 1];
    var prev_d = dot2d(n, prev) - c;
    for (poly) |curr| {
        const curr_d = dot2d(n, curr) - c;
        const prev_in = prev_d <= 0.0;
        const curr_in = curr_d <= 0.0;
        if (prev_in != curr_in) {
            const denom = prev_d - curr_d;
            if (denom != 0.0) {
                const t = std.math.clamp(prev_d / denom, 0.0, 1.0);
                if (count < out.len) {
                    out[count] = .{
                        prev[0] + t * (curr[0] - prev[0]),
                        prev[1] + t * (curr[1] - prev[1]),
                    };
                    count += 1;
                }
            }
        }
        if (curr_in) {
            if (count < out.len) {
                out[count] = curr;
                count += 1;
            }
        }
        prev = curr;
        prev_d = curr_d;
    }
    return count;
}

const DiskCellMeasure = struct {
    poly_area: f64,
    poly_moment: Vec2,
    covered_area: f64,
    covered_moment: Vec2,
    arc_length: f64,
};

/// Exact area, first moment, and boundary circular arc length of the
/// intersection of a CCW convex polygon `poly` with the disk of radius `r`
/// centered at `center`, using signed fan decomposition from `center`.
fn polygonDiskMeasure(poly: []const Vec2, center: Vec2, r: f64) DiskCellMeasure {
    var poly_area: f64 = 0.0;
    var poly_moment: Vec2 = .{ 0.0, 0.0 };
    var cov_area: f64 = 0.0;
    var cov_moment: Vec2 = .{ 0.0, 0.0 };
    var arc_angle: f64 = 0.0;

    const r2 = r * r;
    const r3 = r2 * r;

    for (0..poly.len) |idx| {
        const a = sub2(poly[idx], center);
        const b = sub2(poly[(idx + 1) % poly.len], center);
        const cr = cross2d(a, b);
        const tri_a = 0.5 * cr;
        poly_area += tri_a;
        poly_moment[0] += tri_a * (a[0] + b[0]) / 3.0;
        poly_moment[1] += tri_a * (a[1] + b[1]) / 3.0;

        if (!(r > 0.0) or cr == 0.0) continue;

        const d = sub2(b, a);
        const aa = dot2d(d, d);
        if (!(aa > 0.0)) continue;
        const bb = dot2d(a, d);
        const cc = dot2d(a, a) - r2;
        const disc = bb * bb - aa * cc;

        var t1: f64 = 1.0;
        var t2: f64 = 1.0;
        var has_inside = false;
        if (disc > 0.0) {
            const sq = @sqrt(disc);
            const root1 = (-bb - sq) / aa;
            const root2 = (-bb + sq) / aa;
            if (root2 > 0.0 and root1 < 1.0) {
                t1 = @max(0.0, root1);
                t2 = @min(1.0, root2);
                if (t2 > t1) has_inside = true;
            }
        }

        if (!has_inside) {
            // Entire edge is outside the disk -> circular sector contribution.
            addSector(a, b, r, r2, r3, &cov_area, &cov_moment, &arc_angle);
        } else {
            const p1: Vec2 = .{ a[0] + t1 * d[0], a[1] + t1 * d[1] };
            const p2: Vec2 = .{ a[0] + t2 * d[0], a[1] + t2 * d[1] };
            if (t1 > 0.0) {
                addSector(a, p1, r, r2, r3, &cov_area, &cov_moment, &arc_angle);
            }
            // Inside subsegment (p1, p2) -> triangle contribution.
            const ta = 0.5 * cross2d(p1, p2);
            cov_area += ta;
            cov_moment[0] += ta * (p1[0] + p2[0]) / 3.0;
            cov_moment[1] += ta * (p1[1] + p2[1]) / 3.0;
            if (t2 < 1.0) {
                addSector(p2, b, r, r2, r3, &cov_area, &cov_moment, &arc_angle);
            }
        }
    }

    // Shift moments from center-relative back to 2D plane origin.
    poly_moment[0] += poly_area * center[0];
    poly_moment[1] += poly_area * center[1];
    cov_moment[0] += cov_area * center[0];
    cov_moment[1] += cov_area * center[1];

    return .{
        .poly_area = poly_area,
        .poly_moment = poly_moment,
        .covered_area = cov_area,
        .covered_moment = cov_moment,
        .arc_length = @max(0.0, r * arc_angle),
    };
}

fn addSector(
    u: Vec2,
    v: Vec2,
    r: f64,
    r2: f64,
    r3: f64,
    cov_area: *f64,
    cov_moment: *Vec2,
    arc_angle: *f64,
) void {
    const cr = cross2d(u, v);
    if (cr == 0.0) return;
    const dt = dot2d(u, v);
    const theta = std.math.atan2(cr, dt);
    arc_angle.* += theta;
    cov_area.* += 0.5 * r2 * theta;
    const lu = @sqrt(dot2d(u, u));
    const lv = @sqrt(dot2d(v, v));
    if (lu > 0.0 and lv > 0.0) {
        const ux = u[0] / lu;
        const uy = u[1] / lu;
        const vx = v[0] / lv;
        const vy = v[1] / lv;
        cov_moment[0] += (r3 / 3.0) * (vy - uy);
        cov_moment[1] += (r3 / 3.0) * (ux - vx);
    }
    _ = r;
}

pub const TriangleMouthMeasure = struct {
    /// Exact uncovered area `Area(Delta \ (D_0 U D_1 U D_2))`.
    area: f64,
    /// Total arc length of `dD_0, dD_1, dD_2` bounding the uncovered region inside `Delta`.
    arc_length: f64,
    /// Centroid of the uncovered region (or triangle centroid if area == 0).
    centroid: Vec3,
};

/// Exact analytical area, circular-arc perimeter contribution, and centroid of
/// `Delta \ (D_0 U D_1 U D_2)` for a triangle `(p0, p1, p2)` with vertex disk
/// radii `(r0, r1, r2)` in the plane of `Delta`.
///
/// Exact in all regimes: disjoint disks, pairwise overlapping lenses, disks
/// crossing opposite edges, and triple overlaps, via 2D power-cell partitioning.
pub fn triangleMinusDisks(p0: Vec3, p1: Vec3, p2: Vec3, r0: f64, r1: f64, r2: f64) TriangleMouthMeasure {
    const tri_centroid: Vec3 = .{
        (p0[0] + p1[0] + p2[0]) / 3.0,
        (p0[1] + p1[1] + p2[1]) / 3.0,
        (p0[2] + p1[2] + p2[2]) / 3.0,
    };
    const u = sub(p1, p0);
    const lu = @sqrt(dot2(u));
    if (!(lu > 0.0)) return .{ .area = 0.0, .arc_length = 0.0, .centroid = tri_centroid };
    const e1: Vec3 = .{ u[0] / lu, u[1] / lu, u[2] / lu };

    const v = sub(p2, p0);
    const vx = dot(v, e1);
    const vp: Vec3 = .{ v[0] - vx * e1[0], v[1] - vx * e1[1], v[2] - vx * e1[2] };
    const lv = @sqrt(dot2(vp));
    if (!(lv > 0.0)) return .{ .area = 0.0, .arc_length = 0.0, .centroid = tri_centroid };
    const e2: Vec3 = .{ vp[0] / lv, vp[1] / lv, vp[2] / lv };

    const q = [3]Vec2{ .{ 0.0, 0.0 }, .{ lu, 0.0 }, .{ vx, lv } };
    const rad = [3]f64{ @max(0.0, r0), @max(0.0, r1), @max(0.0, r2) };
    const q2 = [3]f64{ dot2d(q[0], q[0]), dot2d(q[1], q[1]), dot2d(q[2], q[2]) };
    const w = [3]f64{ rad[0] * rad[0], rad[1] * rad[1], rad[2] * rad[2] };

    var uncovered_area: f64 = 0.0;
    var uncovered_moment: Vec2 = .{ 0.0, 0.0 };
    var arc_length: f64 = 0.0;

    for (0..3) |i| {
        var buf_a: [8]Vec2 = undefined;
        var buf_b: [8]Vec2 = undefined;
        buf_a[0] = q[0];
        buf_a[1] = q[1];
        buf_a[2] = q[2];
        var len: usize = 3;
        var cur: *[8]Vec2 = &buf_a;
        var nxt: *[8]Vec2 = &buf_b;

        for (0..3) |j| {
            if (j == i) continue;
            const n = sub2(q[j], q[i]);
            const c = 0.5 * ((q2[j] - q2[i]) + (w[i] - w[j]));
            len = clipHalfPlane(cur[0..len], n, c, nxt);
            const tmp = cur;
            cur = nxt;
            nxt = tmp;
            if (len < 3) break;
        }
        if (len < 3) continue;

        const m = polygonDiskMeasure(cur[0..len], q[i], rad[i]);
        const cell_uncovered = @max(0.0, m.poly_area - m.covered_area);
        uncovered_area += cell_uncovered;
        uncovered_moment[0] += m.poly_moment[0] - m.covered_moment[0];
        uncovered_moment[1] += m.poly_moment[1] - m.covered_moment[1];
        arc_length += m.arc_length;
    }

    if (!(uncovered_area > 1e-15)) {
        return .{ .area = 0.0, .arc_length = 0.0, .centroid = tri_centroid };
    }
    const cx = uncovered_moment[0] / uncovered_area;
    const cy = uncovered_moment[1] / uncovered_area;
    const centroid: Vec3 = .{
        p0[0] + cx * e1[0] + cy * e2[0],
        p0[1] + cx * e1[1] + cy * e2[1],
        p0[2] + cx * e1[2] + cy * e2[2],
    };
    return .{
        .area = uncovered_area,
        .arc_length = arc_length,
        .centroid = centroid,
    };
}

// ===== Core discrete flow pocket/void/mouth extraction =====

/// Extract discrete-flow pockets, voids, and mouths from an alpha filtration
/// at `level` (typically `0.0` for SA balls `w_i = (r_vdw + r_probe)^2`).
///
/// `pairs` is optional: when provided, `Pocket.birth` is populated from the
/// matching H2 persistence pair (same convention as `voids.findVoids`).
pub fn findPockets(
    allocator: Allocator,
    points: []const Vec3,
    weights: []const f64,
    simplices: []const Simplex,
    pairs: ?[]const persistence.Pair,
    level: f64,
) Error!Result {
    return findPocketsWithOptions(allocator, points, weights, simplices, pairs, level, .{});
}

/// Like `findPockets`, with explicit `Options` (e.g. matching a triangulation
/// perturbation amplitude).
pub fn findPocketsWithOptions(
    allocator: Allocator,
    points: []const Vec3,
    weights: []const f64,
    simplices: []const Simplex,
    pairs: ?[]const persistence.Pair,
    level: f64,
    options: Options,
) Error!Result {
    const n = points.len;
    if (weights.len != n or !std.math.isFinite(level) or !std.math.isFinite(options.perturbation)) {
        return error.InvalidInput;
    }
    for (points, weights) |p, w| {
        if (!std.math.isFinite(p[0] + p[1] + p[2] + w)) return error.InvalidInput;
    }

    // Collect empty tetrahedra (`value > level`).
    var tet_simplex: std.ArrayList(u32) = .empty;
    defer tet_simplex.deinit(allocator);
    for (simplices, 0..) |s, i| {
        if (s.dim == 3) {
            for (s.vertices) |v| {
                if (v >= n) return error.InvalidInput;
            }
            if (s.value > level) try tet_simplex.append(allocator, @intCast(i));
        }
    }
    const n_empty: u32 = @intCast(tet_simplex.items.len);
    if (n_empty == 0) {
        return .{
            .items = try allocator.alloc(Pocket, 0),
            .stats = .{},
        };
    }

    // Weights used for the discrete flow predicates (matching the triangulation
    // perturbation if specified).
    var perturbed_buf: ?[]f64 = null;
    defer if (perturbed_buf) |buf| allocator.free(buf);
    const flow_weights: []const f64 = blk: {
        if (options.perturbation == 0.0) break :blk weights;
        const buf = try allocator.alloc(f64, n);
        for (weights, buf, 0..) |w, *out, i| {
            out.* = w - options.perturbation * jitter(i);
        }
        perturbed_buf = buf;
        break :blk buf;
    };

    // Index closed edges (`value <= level`), closed triangles (`value <= level`),
    // and open triangles (`value > level` -> filtration simplex index).
    var closed_edges: std.AutoHashMapUnmanaged([2]u32, void) = .empty;
    defer closed_edges.deinit(allocator);
    var closed_tris: std.AutoHashMapUnmanaged([3]u32, void) = .empty;
    defer closed_tris.deinit(allocator);
    var open_tri_simplex: std.AutoHashMapUnmanaged([3]u32, u32) = .empty;
    defer open_tri_simplex.deinit(allocator);

    for (simplices, 0..) |s, si| {
        switch (s.dim) {
            1 => {
                if (s.vertices[0] >= n or s.vertices[1] >= n) return error.InvalidInput;
                if (s.value <= level) try closed_edges.put(allocator, .{ s.vertices[0], s.vertices[1] }, {});
            },
            2 => {
                if (s.vertices[0] >= n or s.vertices[1] >= n or s.vertices[2] >= n) return error.InvalidInput;
                const key = [3]u32{ s.vertices[0], s.vertices[1], s.vertices[2] };
                if (s.value <= level) {
                    try closed_tris.put(allocator, key, {});
                } else {
                    try open_tri_simplex.put(allocator, key, @intCast(si));
                }
            },
            else => {},
        }
    }

    // Compute orthosphere powers for empty tetrahedra and build open-face adjacency.
    const tet_power = try allocator.alloc(f64, n_empty);
    defer allocator.free(tet_power);
    const tet_power_err = try allocator.alloc(f64, n_empty);
    defer allocator.free(tet_power_err);

    const FaceAdj = struct {
        t: [2]u32 = .{ 0, 0 },
        opp: [2]u32 = .{ 0, 0 },
        count: u8 = 0,
    };
    var open_faces: std.AutoArrayHashMapUnmanaged([3]u32, FaceAdj) = .empty;
    defer open_faces.deinit(allocator);
    try open_faces.ensureTotalCapacity(allocator, n_empty * 2 + 4);

    for (tet_simplex.items, 0..) |si, ti_usize| {
        const ti: u32 = @intCast(ti_usize);
        const v = simplices[si].vertices;
        const pts = [4]Vec3{ points[v[0]], points[v[1]], points[v[2]], points[v[3]] };
        const ws = [4]f64{ flow_weights[v[0]], flow_weights[v[1]], flow_weights[v[2]], flow_weights[v[3]] };
        if (ortho.orthoSphere(&pts, &ws)) |sp| {
            tet_power[ti] = sp.power;
            tet_power_err[ti] = sp.power_err;
        } else {
            tet_power[ti] = simplices[si].value;
            tet_power_err[ti] = ortho.tolerance * (1.0 + @abs(simplices[si].value));
        }

        for (0..4) |skip| {
            var key: [3]u32 = undefined;
            var k: usize = 0;
            for (0..4) |j| {
                if (j == skip) continue;
                key[k] = v[j];
                k += 1;
            }
            if (closed_tris.contains(key)) continue;
            const gop = try open_faces.getOrPut(allocator, key);
            if (!gop.found_existing) gop.value_ptr.* = .{};
            const adj = gop.value_ptr;
            if (adj.count < 2) {
                adj.t[adj.count] = ti;
                adj.opp[adj.count] = v[skip];
                adj.count += 1;
            }
        }
    }

    // Build discrete flow DAG. Each empty tetrahedron has at most 4 outgoing edges.
    // Node `ext_id = n_empty` represents the exterior sink `tau_inf`.
    const ext_id: u32 = n_empty;
    const out_edges = try allocator.alloc([4]u32, n_empty);
    defer allocator.free(out_edges);
    const out_len = try allocator.alloc(u8, n_empty);
    defer allocator.free(out_len);
    @memset(out_len, 0);

    var total_flow_edges: u32 = 0;
    const face_keys = open_faces.keys();
    const face_vals = open_faces.values();
    for (face_keys, face_vals) |tri_key, adj| {
        const tri_pts = [3]Vec3{ points[tri_key[0]], points[tri_key[1]], points[tri_key[2]] };
        const tri_ws = [3]f64{ flow_weights[tri_key[0]], flow_weights[tri_key[1]], flow_weights[tri_key[2]] };
        const tri_sphere = ortho.orthoSphere(&tri_pts, &tri_ws);

        if (adj.count == 1) {
            // Convex hull triangle: flows to exterior sink `tau_inf` iff obtuse.
            const t0 = adj.t[0];
            if (triangleConflicts(points, flow_weights, tri_key, tri_sphere, adj.opp[0])) {
                out_edges[t0][out_len[t0]] = ext_id;
                out_len[t0] += 1;
                total_flow_edges += 1;
            }
        } else if (adj.count == 2) {
            const t0 = adj.t[0];
            const t1 = adj.t[1];
            const c0 = triangleConflicts(points, flow_weights, tri_key, tri_sphere, adj.opp[0]);
            const c1 = triangleConflicts(points, flow_weights, tri_key, tri_sphere, adj.opp[1]);
            const p0 = tet_power[t0];
            const p1 = tet_power[t1];
            const slack = tet_power_err[t0] + tet_power_err[t1] +
                ortho.tolerance * (1.0 + @abs(p0) + @abs(p1));
            if (c0 and !c1) {
                if (p0 <= p1 + slack) {
                    out_edges[t0][out_len[t0]] = t1;
                    out_len[t0] += 1;
                    total_flow_edges += 1;
                }
            } else if (c1 and !c0) {
                if (p1 <= p0 + slack) {
                    out_edges[t1][out_len[t1]] = t0;
                    out_len[t1] += 1;
                    total_flow_edges += 1;
                }
            } else if (c0 and c1) {
                // Perturbation near-tie: direct strictly from smaller to larger power.
                if (p0 < p1) {
                    out_edges[t0][out_len[t0]] = t1;
                    out_len[t0] += 1;
                    total_flow_edges += 1;
                } else if (p1 < p0) {
                    out_edges[t1][out_len[t1]] = t0;
                    out_len[t1] += 1;
                    total_flow_edges += 1;
                }
            }
        }
    }

    // Build reverse adjacency CSR + in-degrees for Kahn acyclicity check & reverse BFS.
    const num_nodes: usize = @as(usize, n_empty) + 1;
    const rev_offsets = try allocator.alloc(u32, num_nodes + 1);
    defer allocator.free(rev_offsets);
    @memset(rev_offsets, 0);

    var finite_sinks: u32 = 0;
    for (0..n_empty) |ti| {
        if (out_len[ti] == 0) finite_sinks += 1;
        for (out_edges[ti][0..out_len[ti]]) |dst| {
            rev_offsets[@as(usize, dst) + 1] += 1;
        }
    }
    for (1..num_nodes + 1) |i| rev_offsets[i] += rev_offsets[i - 1];

    const rev_targets = try allocator.alloc(u32, total_flow_edges);
    defer allocator.free(rev_targets);
    const rev_cursor = try allocator.alloc(u32, num_nodes);
    defer allocator.free(rev_cursor);
    @memcpy(rev_cursor, rev_offsets[0..num_nodes]);

    for (0..n_empty) |ti| {
        for (out_edges[ti][0..out_len[ti]]) |dst| {
            rev_targets[rev_cursor[dst]] = @intCast(ti);
            rev_cursor[dst] += 1;
        }
    }

    // Verify DAG acyclicity via Kahn's topological sort on the reverse graph
    // (starting from sinks, which have out-degree 0 in the forward graph).
    const rem_out = try allocator.alloc(u8, num_nodes);
    defer allocator.free(rem_out);
    @memcpy(rem_out[0..n_empty], out_len);
    rem_out[ext_id] = 0;

    const queue = try allocator.alloc(u32, num_nodes);
    defer allocator.free(queue);
    var q_head: usize = 0;
    var q_tail: usize = 0;
    for (0..num_nodes) |u| {
        if (rem_out[u] == 0) {
            queue[q_tail] = @intCast(u);
            q_tail += 1;
        }
    }
    while (q_head < q_tail) {
        const u = queue[q_head];
        q_head += 1;
        for (rev_targets[rev_offsets[u]..rev_offsets[@as(usize, u) + 1]]) |pred| {
            rem_out[pred] -= 1;
            if (rem_out[pred] == 0) {
                queue[q_tail] = pred;
                q_tail += 1;
            }
        }
    }
    const acyclic = (q_tail == num_nodes);

    // Reverse BFS from exterior sink `tau_inf` (`ext_id`) to find `anc(tau_inf)`.
    const is_exterior = try allocator.alloc(bool, num_nodes);
    defer allocator.free(is_exterior);
    @memset(is_exterior, false);

    q_head = 0;
    q_tail = 0;
    is_exterior[ext_id] = true;
    queue[q_tail] = ext_id;
    q_tail += 1;
    while (q_head < q_tail) {
        const u = queue[q_head];
        q_head += 1;
        for (rev_targets[rev_offsets[u]..rev_offsets[@as(usize, u) + 1]]) |pred| {
            if (!is_exterior[pred]) {
                is_exterior[pred] = true;
                queue[q_tail] = pred;
                q_tail += 1;
            }
        }
    }
    const exterior_tets: u32 = @intCast(q_tail - 1); // exclude `ext_id`
    const pocket_tets: u32 = n_empty - exterior_tets;

    const stats: FlowStats = .{
        .empty_tets = n_empty,
        .exterior_tets = exterior_tets,
        .pocket_tets = pocket_tets,
        .finite_sinks = finite_sinks,
        .flow_edges = total_flow_edges,
        .acyclic = acyclic,
    };

    if (pocket_tets == 0) {
        return .{
            .items = try allocator.alloc(Pocket, 0),
            .stats = stats,
        };
    }

    // Group `T_pocket = T_empty \ anc(tau_inf)` into connected components across empty triangles.
    const parent = try allocator.alloc(u32, n_empty);
    defer allocator.free(parent);
    for (parent, 0..) |*p, i| p.* = @intCast(i);

    for (face_vals) |adj| {
        if (adj.count == 2 and !is_exterior[adj.t[0]] and !is_exterior[adj.t[1]]) {
            unite(parent, adj.t[0], adj.t[1]);
        }
    }

    // Optional H2 persistence birth lookup by death simplex.
    var h2_births: std.AutoHashMapUnmanaged(u32, f64) = .empty;
    defer h2_births.deinit(allocator);
    if (pairs) |ps| {
        for (ps) |p| {
            if (p.dim == 2 and !p.isEssential()) try h2_births.put(allocator, p.death_simplex, p.birth);
        }
    }

    const BoundaryTri = struct {
        key: [3]u32,
        opp: u32,
        simplex_idx: u32,
    };
    const Group = struct {
        tets: std.ArrayList(u32) = .empty,
        sinks: std.ArrayList(u32) = .empty,
        boundary_tris: std.ArrayList(BoundaryTri) = .empty,
    };

    var groups: std.AutoArrayHashMapUnmanaged(u32, Group) = .empty;
    defer {
        for (groups.values()) |*g| {
            g.tets.deinit(allocator);
            g.sinks.deinit(allocator);
            g.boundary_tris.deinit(allocator);
        }
        groups.deinit(allocator);
    }

    for (0..n_empty) |ti_usize| {
        const ti: u32 = @intCast(ti_usize);
        if (is_exterior[ti]) continue;
        const root = find(parent, ti);
        const gop = try groups.getOrPut(allocator, root);
        if (!gop.found_existing) gop.value_ptr.* = .{};
        try gop.value_ptr.tets.append(allocator, ti);
        if (out_len[ti] == 0) try gop.value_ptr.sinks.append(allocator, tet_simplex.items[ti]);
    }

    // Assign empty boundary triangles (mouth triangles) to their owning pocket group.
    for (face_keys, face_vals) |tri_key, adj| {
        const owner: ?struct { t: u32, opp: u32 } = blk: {
            if (adj.count == 1) {
                if (!is_exterior[adj.t[0]]) break :blk .{ .t = adj.t[0], .opp = adj.opp[0] };
                break :blk null;
            }
            if (adj.count == 2) {
                const in0 = !is_exterior[adj.t[0]];
                const in1 = !is_exterior[adj.t[1]];
                if (in0 and !in1) break :blk .{ .t = adj.t[0], .opp = adj.opp[0] };
                if (in1 and !in0) break :blk .{ .t = adj.t[1], .opp = adj.opp[1] };
            }
            break :blk null;
        };
        if (owner) |ow| {
            const root = find(parent, ow.t);
            const g = groups.getPtr(root).?;
            const tri_si = open_tri_simplex.get(tri_key) orelse persistence.no_vertex;
            try g.boundary_tris.append(allocator, .{
                .key = tri_key,
                .opp = ow.opp,
                .simplex_idx = tri_si,
            });
        }
    }

    // Effective ball squared radii and radii at `level` (using exact input `weights`).
    const w_eff = try allocator.alloc(f64, n);
    defer allocator.free(w_eff);
    const r_eff = try allocator.alloc(f64, n);
    defer allocator.free(r_eff);
    for (weights, w_eff, r_eff) |w, *we, *re| {
        we.* = w + level;
        re.* = if (we.* > 0.0) @sqrt(we.*) else 0.0;
    }

    var pockets: std.ArrayList(Pocket) = .empty;
    errdefer {
        for (pockets.items) |p| freePocket(allocator, p);
        pockets.deinit(allocator);
    }

    // Reusable per-component angle accumulators.
    var v_cover: std.AutoArrayHashMapUnmanaged(u32, f64) = .empty;
    defer v_cover.deinit(allocator);
    var e_cover: std.AutoArrayHashMapUnmanaged([2]u32, f64) = .empty;
    defer e_cover.deinit(allocator);
    var t_cover: std.AutoArrayHashMapUnmanaged([3]u32, f64) = .empty;
    defer t_cover.deinit(allocator);

    for (groups.values()) |*g| {
        v_cover.clearRetainingCapacity();
        e_cover.clearRetainingCapacity();
        t_cover.clearRetainingCapacity();

        var tet_volume: f64 = 0.0;
        var centroid_acc: Vec3 = .{ 0.0, 0.0, 0.0 };
        var death: f64 = -std.math.inf(f64);
        var death_simplex: u32 = 0;

        var comp_tets: std.ArrayList(u32) = .empty;
        errdefer comp_tets.deinit(allocator);
        try comp_tets.ensureTotalCapacity(allocator, g.tets.items.len);

        var comp_atoms: std.ArrayList(u32) = .empty;
        errdefer comp_atoms.deinit(allocator);

        for (g.tets.items) |ti| {
            const si = tet_simplex.items[ti];
            const s = simplices[si];
            const v = s.vertices;
            comp_tets.appendAssumeCapacity(si);
            try comp_atoms.appendSlice(allocator, &v);

            if (s.value > death or (s.value == death and si > death_simplex)) {
                death = s.value;
                death_simplex = si;
            }

            const p: [4]Vec3 = .{ points[v[0]], points[v[1]], points[v[2]], points[v[3]] };
            const vol = @abs(regular.volume6(p[0], p[1], p[2], p[3])) / 6.0;
            tet_volume += vol;
            for (0..3) |a| {
                centroid_acc[a] += vol * 0.25 * (p[0][a] + p[1][a] + p[2][a] + p[3][a]);
            }

            // Solid angle, dihedral angle, and half-face fractions inside this pocket.
            var angle_sum: [4]f64 = @splat(0.0);
            for (0..4) |a| {
                for (a + 1..4) |b| {
                    var others: [2]usize = undefined;
                    var m: usize = 0;
                    for (0..4) |c| {
                        if (c != a and c != b) {
                            others[m] = c;
                            m += 1;
                        }
                    }
                    const angle = measure.dihedral(p[a], p[b], p[others[0]], p[others[1]]);
                    angle_sum[a] += angle;
                    angle_sum[b] += angle;
                    const egop = try e_cover.getOrPut(allocator, .{ v[a], v[b] });
                    if (!egop.found_existing) egop.value_ptr.* = 0.0;
                    egop.value_ptr.* += angle / (2.0 * pi);
                }
            }
            for (0..4) |a| {
                const vgop = try v_cover.getOrPut(allocator, v[a]);
                if (!vgop.found_existing) vgop.value_ptr.* = 0.0;
                vgop.value_ptr.* += (angle_sum[a] - pi) / (4.0 * pi);

                var face: [3]u32 = undefined;
                var m: usize = 0;
                for (0..4) |c| {
                    if (c != a) {
                        face[m] = v[c];
                        m += 1;
                    }
                }
                const tgop = try t_cover.getOrPut(allocator, face);
                if (!tgop.found_existing) tgop.value_ptr.* = 0.0;
                tgop.value_ptr.* += 0.5;
            }
        }

        // Exact analytical SA volume and SA surface area via Edelsbrunner-Liang
        // inclusion-exclusion using `measure.zig`'s exact cap and double-cap formulas.
        var sa_area: f64 = 0.0;
        var balls_vol: f64 = 0.0;

        for (v_cover.keys(), v_cover.values()) |vi, phi| {
            const r = r_eff[vi];
            if (!(r > 0.0)) continue;
            sa_area += phi * 4.0 * pi * r * r;
            balls_vol += phi * 4.0 * pi * r * r * r / 3.0;
        }
        for (e_cover.keys(), e_cover.values()) |ek, phi| {
            if (!closed_edges.contains(ek)) continue;
            for (0..2) |a| {
                const i = ek[a];
                const j = ek[1 - a];
                const r = r_eff[i];
                if (!(r > 0.0)) continue;
                const h = measure.planeDistance(points[i], w_eff[i], points[j], w_eff[j]) orelse continue;
                sa_area -= phi * measure.capArea(r, h);
                balls_vol -= phi * measure.capVolume(r, h);
            }
        }
        for (t_cover.keys(), t_cover.values()) |tk, phi| {
            if (!closed_tris.contains(tk)) continue;
            for (0..3) |a| {
                const i = tk[a];
                const j = tk[(a + 1) % 3];
                const k = tk[(a + 2) % 3];
                const r = r_eff[i];
                if (!(r > 0.0)) continue;
                const hj = measure.planeDistance(points[i], w_eff[i], points[j], w_eff[j]) orelse continue;
                const hk = measure.planeDistance(points[i], w_eff[i], points[k], w_eff[k]) orelse continue;
                const ej = sub(points[j], points[i]);
                const ek = sub(points[k], points[i]);
                const lj = @sqrt(dot2(ej));
                const lk = @sqrt(dot2(ek));
                if (!(lj > 0.0) or !(lk > 0.0)) continue;
                const sin_t = @sqrt(dot2(cross(ej, sub(points[k], points[j])))) / (lj * lk);
                const cos_t = dot(ej, ek) / (lj * lk);
                const omc = if (cos_t > 0.0) sin_t * sin_t / (1.0 + cos_t) else 1.0 - cos_t;
                const cut = measure.doubleCapSc(r, hj, hk, sin_t, cos_t, omc);
                sa_area += phi * cut.area;
                balls_vol += phi * cut.volume;
            }
        }

        const sa_volume = @max(0.0, tet_volume - balls_vol);
        sa_area = @max(0.0, sa_area);

        const centroid: Vec3 = if (tet_volume > 0.0)
            .{ centroid_acc[0] / tet_volume, centroid_acc[1] / tet_volume, centroid_acc[2] / tet_volume }
        else
            points[simplices[comp_tets.items[0]].vertices[0]];

        // Extract mouths from empty boundary triangles partitioned across empty edges.
        const mouths = try extractMouths(
            allocator,
            points,
            w_eff,
            r_eff,
            &closed_edges,
            g.boundary_tris.items,
        );
        errdefer {
            for (mouths) |m| {
                allocator.free(m.triangle_simplices);
                allocator.free(m.atoms);
            }
            allocator.free(mouths);
        }

        var total_mouth_area: f64 = 0.0;
        var total_mouth_perimeter: f64 = 0.0;
        for (mouths) |m| {
            total_mouth_area += m.area;
            total_mouth_perimeter += m.perimeter;
        }

        std.mem.sort(u32, comp_tets.items, {}, std.sort.asc(u32));
        std.mem.sort(u32, g.sinks.items, {}, std.sort.asc(u32));
        sortUnique(&comp_atoms);

        const tet_slice = try comp_tets.toOwnedSlice(allocator);
        errdefer allocator.free(tet_slice);
        const sink_slice = try g.sinks.toOwnedSlice(allocator);
        errdefer allocator.free(sink_slice);
        const atom_slice = try comp_atoms.toOwnedSlice(allocator);
        errdefer allocator.free(atom_slice);

        try pockets.append(allocator, .{
            .kind = if (mouths.len == 0) .void else .pocket,
            .tetrahedra = @intCast(tet_slice.len),
            .tet_volume = tet_volume,
            .sa_volume = sa_volume,
            .sa_area = sa_area,
            .birth = h2_births.get(death_simplex) orelse std.math.nan(f64),
            .death = death,
            .centroid = centroid,
            .tet_simplices = tet_slice,
            .sinks = sink_slice,
            .atoms = atom_slice,
            .mouths = mouths,
            .mouth_area = total_mouth_area,
            .mouth_perimeter = total_mouth_perimeter,
        });
    }

    std.mem.sort(Pocket, pockets.items, {}, struct {
        fn lt(_: void, a: Pocket, b: Pocket) bool {
            if (a.sa_volume != b.sa_volume) return a.sa_volume > b.sa_volume;
            if (a.death != b.death) return a.death > b.death;
            return a.atoms[0] < b.atoms[0];
        }
    }.lt);

    return .{
        .items = try pockets.toOwnedSlice(allocator),
        .stats = stats,
    };
}

fn extractMouths(
    allocator: Allocator,
    points: []const Vec3,
    w_eff: []const f64,
    r_eff: []const f64,
    closed_edges: *const std.AutoHashMapUnmanaged([2]u32, void),
    boundary_tris: anytype,
) Allocator.Error![]Mouth {
    const m = boundary_tris.len;
    if (m == 0) return try allocator.alloc(Mouth, 0);

    const parent = try allocator.alloc(u32, m);
    defer allocator.free(parent);
    for (parent, 0..) |*p, i| p.* = @intCast(i);

    // Connect mouth triangles that share an empty edge (`e not in K_level`).
    var open_edge_first: std.AutoHashMapUnmanaged([2]u32, u32) = .empty;
    defer open_edge_first.deinit(allocator);
    try open_edge_first.ensureTotalCapacity(allocator, @intCast(m * 2 + 4));

    for (boundary_tris, 0..) |bt, idx| {
        const k = bt.key;
        const edges = [3][2]u32{ .{ k[0], k[1] }, .{ k[0], k[2] }, .{ k[1], k[2] } };
        for (edges) |ek| {
            if (closed_edges.contains(ek)) continue;
            const gop = try open_edge_first.getOrPut(allocator, ek);
            if (gop.found_existing) {
                unite(parent, gop.value_ptr.*, @intCast(idx));
            } else {
                gop.value_ptr.* = @intCast(idx);
            }
        }
    }

    var comp_map: std.AutoArrayHashMapUnmanaged(u32, std.ArrayList(u32)) = .empty;
    defer {
        for (comp_map.values()) |*list| list.deinit(allocator);
        comp_map.deinit(allocator);
    }
    for (0..m) |idx| {
        const root = find(parent, @intCast(idx));
        const gop = try comp_map.getOrPut(allocator, root);
        if (!gop.found_existing) gop.value_ptr.* = .empty;
        try gop.value_ptr.append(allocator, @intCast(idx));
    }

    var mouths: std.ArrayList(Mouth) = .empty;
    errdefer {
        for (mouths.items) |mo| {
            allocator.free(mo.triangle_simplices);
            allocator.free(mo.atoms);
        }
        mouths.deinit(allocator);
    }

    var edge_counts: std.AutoHashMapUnmanaged([2]u32, u32) = .empty;
    defer edge_counts.deinit(allocator);

    for (comp_map.values()) |tri_indices| {
        edge_counts.clearRetainingCapacity();
        var area: f64 = 0.0;
        var perimeter: f64 = 0.0;
        var w_sum: f64 = 0.0;
        var centroid_acc: Vec3 = .{ 0.0, 0.0, 0.0 };
        var centroid_fallback: Vec3 = .{ 0.0, 0.0, 0.0 };
        var normal_acc: Vec3 = .{ 0.0, 0.0, 0.0 };
        var normal_fallback: Vec3 = .{ 0.0, 0.0, 0.0 };

        var tri_simplices: std.ArrayList(u32) = .empty;
        errdefer tri_simplices.deinit(allocator);
        try tri_simplices.ensureTotalCapacity(allocator, tri_indices.items.len);

        var atoms: std.ArrayList(u32) = .empty;
        errdefer atoms.deinit(allocator);

        for (tri_indices.items) |idx| {
            const bt = boundary_tris[idx];
            const k = bt.key;
            if (bt.simplex_idx != persistence.no_vertex) {
                tri_simplices.appendAssumeCapacity(bt.simplex_idx);
            }
            try atoms.appendSlice(allocator, &k);

            const p0 = points[k[0]];
            const p1 = points[k[1]];
            const p2 = points[k[2]];
            const tri_pts = [3]Vec3{ p0, p1, p2 };
            const tm = triangleMinusDisks(p0, p1, p2, r_eff[k[0]], r_eff[k[1]], r_eff[k[2]]);

            // Exact 2D Edelsbrunner-Liang angle-weighted inclusion-exclusion over the mouth:
            //   Area(M) = sum_Delta Area(Delta)
            //           - sum_Delta sum_{i in Delta} (theta_i(Delta) / 2) r_i^2
            //           + sum_Delta sum_{ij in Delta, ij in K_level} (half_seg(i;j) + half_seg(j;i))
            //   Perim(M) = sum_Delta sum_{i in Delta} theta_i(Delta) r_i
            //            - sum_Delta sum_{ij in Delta, ij in K_level} (r_i psi_{i;j} + r_j psi_{j;i})
            //            + sum_{e in dM, e not in K_level} max(0, |e| - r_a - r_b)
            // Because adjacent rim balls can protrude across interior chord edges of a
            // triangulated mouth polygon, global angle-weighted inclusion-exclusion
            // cancels interior-chord overlaps exactly (the 2D analog of `measure.zig`).
            const cr_vec = cross(sub(p1, p0), sub(p2, p0));
            const cr_len = @sqrt(dot2(cr_vec));
            area += 0.5 * cr_len;

            for (0..3) |m_idx| {
                const vi = k[m_idx];
                const ri = r_eff[vi];
                if (!(ri > 0.0)) continue;
                const e1 = sub(tri_pts[(m_idx + 1) % 3], tri_pts[m_idx]);
                const e2 = sub(tri_pts[(m_idx + 2) % 3], tri_pts[m_idx]);
                const theta = std.math.atan2(@sqrt(dot2(cross(e1, e2))), dot(e1, e2));
                area -= 0.5 * theta * ri * ri;
                perimeter += theta * ri;
            }

            // Outward unit normal pointing away from the pocket tetrahedron's 4th vertex `opp`.
            var nrm = cr_vec;
            if (cr_len > 0.0) {
                if (dot(nrm, sub(p0, points[bt.opp])) < 0.0) {
                    nrm = .{ -nrm[0], -nrm[1], -nrm[2] };
                }
                nrm = .{ nrm[0] / cr_len, nrm[1] / cr_len, nrm[2] / cr_len };
            } else {
                nrm = .{ 0.0, 0.0, 0.0 };
            }

            // Non-negative per-triangle weight for centroid and outward normal averaging.
            const w_tri = tm.area;
            w_sum += w_tri;
            for (0..3) |a| {
                centroid_acc[a] += w_tri * tm.centroid[a];
                centroid_fallback[a] += tm.centroid[a];
                normal_acc[a] += w_tri * nrm[a];
                normal_fallback[a] += nrm[a];
            }

            const edges = [3][2]u32{ .{ k[0], k[1] }, .{ k[0], k[2] }, .{ k[1], k[2] } };
            for (edges) |ek| {
                const egop = try edge_counts.getOrPut(allocator, ek);
                if (!egop.found_existing) egop.value_ptr.* = 0;
                egop.value_ptr.* += 1;

                if (!closed_edges.contains(ek)) continue;
                for (0..2) |end_idx| {
                    const u = ek[end_idx];
                    const v = ek[1 - end_idx];
                    const ru = r_eff[u];
                    if (!(ru > 0.0)) continue;
                    const h = measure.planeDistance(points[u], w_eff[u], points[v], w_eff[v]) orelse continue;
                    const hc = std.math.clamp(h, -ru, ru);
                    const psi = std.math.acos(std.math.clamp(hc / ru, -1.0, 1.0));
                    const half_seg = 0.5 * (ru * ru * psi - hc * @sqrt(@max(0.0, ru * ru - hc * hc)));
                    area += half_seg;
                    perimeter -= ru * psi;
                }
            }
        }

        // Add any uncovered open boundary segments along odd-degree outer edges of this mouth.
        var eit = edge_counts.iterator();
        while (eit.next()) |e| {
            if (e.value_ptr.* % 2 == 0) continue;
            const ek = e.key_ptr.*;
            if (closed_edges.contains(ek)) continue;
            const d = @sqrt(dot2(sub(points[ek[1]], points[ek[0]])));
            const gap = d - r_eff[ek[0]] - r_eff[ek[1]];
            if (gap > 0.0) perimeter += gap;
        }

        area = @max(0.0, area);
        perimeter = @max(0.0, perimeter);

        const n_tris_f: f64 = @floatFromInt(tri_indices.items.len);
        const centroid: Vec3 = if (w_sum > 0.0)
            .{ centroid_acc[0] / w_sum, centroid_acc[1] / w_sum, centroid_acc[2] / w_sum }
        else
            .{ centroid_fallback[0] / n_tris_f, centroid_fallback[1] / n_tris_f, centroid_fallback[2] / n_tris_f };

        const raw_n = if (dot2(normal_acc) > 0.0) normal_acc else normal_fallback;
        const rn_len = @sqrt(dot2(raw_n));
        const normal: Vec3 = if (rn_len > 0.0)
            .{ raw_n[0] / rn_len, raw_n[1] / rn_len, raw_n[2] / rn_len }
        else
            .{ 0.0, 0.0, 0.0 };

        std.mem.sort(u32, tri_simplices.items, {}, std.sort.asc(u32));
        sortUnique(&atoms);

        const ts_slice = try tri_simplices.toOwnedSlice(allocator);
        errdefer allocator.free(ts_slice);
        const atom_slice = try atoms.toOwnedSlice(allocator);
        errdefer allocator.free(atom_slice);

        try mouths.append(allocator, .{
            .area = area,
            .perimeter = perimeter,
            .centroid = centroid,
            .normal = normal,
            .triangles = @intCast(tri_indices.items.len),
            .triangle_simplices = ts_slice,
            .atoms = atom_slice,
        });
    }

    std.mem.sort(Mouth, mouths.items, {}, struct {
        fn lt(_: void, a: Mouth, b: Mouth) bool {
            if (a.area != b.area) return a.area > b.area;
            return a.atoms[0] < b.atoms[0];
        }
    }.lt);

    return try mouths.toOwnedSlice(allocator);
}

// ===== End-to-end convenience wrappers =====

/// End-to-end discrete-flow pocket/void/mouth analysis on weighted balls
/// `(points, weights)` at `level`.
///
/// Perturbs weights once by `options.perturbation` so that `regular.triangulate`,
/// `alpha.buildCells`, and the discrete flow predicates see the exact same
/// weights (guaranteeing strict regularity and DAG acyclicity), while
/// analytical SA volume, SA surface area, and mouth areas use the exact input
/// `weights`.
pub fn analyze(
    allocator: Allocator,
    points: []const Vec3,
    weights: []const f64,
    level: f64,
    options: AnalyzeOptions,
) AnalyzeError!Analysis {
    const n = points.len;
    if (weights.len != n or !std.math.isFinite(level) or !std.math.isFinite(options.perturbation)) {
        return error.InvalidInput;
    }
    if (n == 0) return error.InsufficientPoints;

    const w_pert = try allocator.alloc(f64, n);
    defer allocator.free(w_pert);
    for (weights, w_pert, 0..) |w, *out, i| {
        if (!std.math.isFinite(w)) return error.InvalidInput;
        out.* = w - options.perturbation * jitter(i);
    }

    var tri = try regular.triangulate(allocator, points, w_pert, .{ .perturbation = 0.0 });
    errdefer tri.deinit(allocator);
    var filtration = try alpha.buildCells(allocator, points, w_pert, tri.cells(), tri.dim);
    errdefer filtration.deinit(allocator);

    var homology: ?persistence.Result = null;
    errdefer if (homology) |*h| h.deinit(allocator);
    if (options.compute_persistence) {
        homology = try persistence.compute(allocator, filtration.simplices);
    }

    const pairs: ?[]const persistence.Pair = if (homology) |h| h.pairs else null;
    const result = try findPocketsWithOptions(
        allocator,
        points,
        weights,
        filtration.simplices,
        pairs,
        level,
        .{ .perturbation = options.perturbation },
    );

    return .{
        .triangulation = tri,
        .filtration = filtration,
        .homology = homology,
        .result = result,
    };
}

/// CASTp-style analysis of atom balls `(points, vdw_radii)` inflated by
/// `probe_radius` (`w_i = (r_i + probe)^2`, `level = 0.0`).
pub fn analyzeBalls(
    allocator: Allocator,
    points: []const Vec3,
    vdw_radii: []const f64,
    probe_radius: f64,
    options: AnalyzeOptions,
) AnalyzeError!Analysis {
    if (points.len != vdw_radii.len or !std.math.isFinite(probe_radius)) {
        return error.InvalidInput;
    }
    const weights = try allocator.alloc(f64, vdw_radii.len);
    defer allocator.free(weights);
    for (vdw_radii, weights) |r, *w| {
        if (!std.math.isFinite(r)) return error.InvalidInput;
        const rr = r + probe_radius;
        w.* = rr * rr;
    }
    return analyze(allocator, points, weights, 0.0, options);
}

// ===== Tests =====

const testing = std.testing;
const voids_mod = @import("voids.zig");

/// Deterministic 3D grid quadrature inside a set of tetrahedra `tet_simplices`
/// outside the union of balls `(points, r_eff)`.
fn quadraturePocketVolume(
    points: []const Vec3,
    r_eff: []const f64,
    simplices: []const Simplex,
    tet_simplices: []const u32,
    grid_n: usize,
) f64 {
    var lo: Vec3 = .{ std.math.inf(f64), std.math.inf(f64), std.math.inf(f64) };
    var hi: Vec3 = .{ -std.math.inf(f64), -std.math.inf(f64), -std.math.inf(f64) };
    for (tet_simplices) |si| {
        for (simplices[si].vertices) |vi| {
            for (0..3) |a| {
                lo[a] = @min(lo[a], points[vi][a]);
                hi[a] = @max(hi[a], points[vi][a]);
            }
        }
    }
    const dx = (hi[0] - lo[0]) / @as(f64, @floatFromInt(grid_n));
    const dy = (hi[1] - lo[1]) / @as(f64, @floatFromInt(grid_n));
    const dz = (hi[2] - lo[2]) / @as(f64, @floatFromInt(grid_n));
    const voxel_vol = dx * dy * dz;

    var inside_empty: usize = 0;
    for (0..grid_n) |ix| {
        const x = lo[0] + (@as(f64, @floatFromInt(ix)) + 0.5) * dx;
        for (0..grid_n) |iy| {
            const y = lo[1] + (@as(f64, @floatFromInt(iy)) + 0.5) * dy;
            for (0..grid_n) |iz| {
                const z = lo[2] + (@as(f64, @floatFromInt(iz)) + 0.5) * dz;
                const q: Vec3 = .{ x, y, z };

                // Check if inside any tetrahedron of the pocket.
                var in_tet = false;
                for (tet_simplices) |si| {
                    const v = simplices[si].vertices;
                    if (pointInTet(q, points[v[0]], points[v[1]], points[v[2]], points[v[3]])) {
                        in_tet = true;
                        break;
                    }
                }
                if (!in_tet) continue;

                // Check if outside all balls.
                var in_ball = false;
                for (points, r_eff) |p, r| {
                    if (dot2(sub(q, p)) <= r * r) {
                        in_ball = true;
                        break;
                    }
                }
                if (!in_ball) inside_empty += 1;
            }
        }
    }
    return @as(f64, @floatFromInt(inside_empty)) * voxel_vol;
}

fn pointInTet(q: Vec3, a: Vec3, b: Vec3, c: Vec3, d: Vec3) bool {
    const v_all = regular.volume6(a, b, c, d);
    if (v_all == 0.0) return false;
    const s: f64 = if (v_all > 0.0) 1.0 else -1.0;
    return s * regular.volume6(q, b, c, d) >= -1e-12 and
        s * regular.volume6(a, q, c, d) >= -1e-12 and
        s * regular.volume6(a, b, q, d) >= -1e-12 and
        s * regular.volume6(a, b, c, q) >= -1e-12;
}

test "flow: triangleMinusDisks exact for disjoint, pairwise, and triple-overlap disks" {
    // 1. Equilateral triangle of side 4, disjoint disks of radius 1.
    const a: Vec3 = .{ 0.0, 0.0, 0.0 };
    const b: Vec3 = .{ 4.0, 0.0, 0.0 };
    const c: Vec3 = .{ 2.0, 2.0 * @sqrt(3.0), 0.0 };
    const m1 = triangleMinusDisks(a, b, c, 1.0, 1.0, 1.0);
    const expected_area1 = 4.0 * @sqrt(3.0) - 0.5 * pi;
    try testing.expectApproxEqRel(expected_area1, m1.area, 1e-12);
    try testing.expectApproxEqRel(pi, m1.arc_length, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 2.0), m1.centroid[0], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 2.0 * @sqrt(3.0) / 3.0), m1.centroid[1], 1e-12);

    // 2. Pairwise overlapping disks (side 4, radius 2.1 < circumradius 4/sqrt(3) ~ 2.3094).
    // Each pairwise lens inside the triangle has half-chord h = sqrt(r^2 - 2^2) and
    // half-angle alpha = acos(2 / r), so lens area inside triangle = r^2 * alpha - 2 * h.
    const r: f64 = 2.1;
    const alpha_ang = std.math.acos(2.0 / r);
    const lens_half = r * r * alpha_ang - 2.0 * @sqrt(r * r - 4.0);
    const expected_area2 = 4.0 * @sqrt(3.0) - 3.0 * (r * r * pi / 6.0) + 3.0 * lens_half;
    const expected_arc2 = 3.0 * r * (pi / 3.0 - 2.0 * alpha_ang);
    const m2 = triangleMinusDisks(a, b, c, r, r, r);
    try testing.expectApproxEqRel(expected_area2, m2.area, 1e-12);
    try testing.expectApproxEqRel(expected_arc2, m2.arc_length, 1e-12);

    // 3. Triple-overlapping disks completely covering an obtuse triangle.
    const o0: Vec3 = .{ -1.0, 0.0, 0.0 };
    const o1: Vec3 = .{ 1.0, 0.0, 0.0 };
    const o2: Vec3 = .{ 0.0, 0.1, 0.0 };
    const m3 = triangleMinusDisks(o0, o1, o2, 1.01, 1.01, 1.01);
    try testing.expectApproxEqAbs(@as(f64, 0.0), m3.area, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.0), m3.arc_length, 1e-12);
}

test "flow: regular octahedron void matches exact closed form < 1e-12" {
    const allocator = testing.allocator;
    // Six equal balls of radius r at (+-R, 0, 0), (0, +-R, 0), (0, 0, +-R).
    // Edge length = R*sqrt(2), face circumradius = R*sqrt(2/3), oct circumradius = R.
    // For R = 3.0 and r = 2.6: R*sqrt(2/3) = 2.4495 < r < R = 3.0, so all 8 faces
    // are closed in K_0 while the center is empty -> 1 exact octahedral void.
    const R: f64 = 3.0;
    const r: f64 = 2.6;
    const pts = [_]Vec3{
        .{ R, 0, 0 }, .{ -R, 0, 0 },
        .{ 0, R, 0 }, .{ 0, -R, 0 },
        .{ 0, 0, R }, .{ 0, 0, -R },
    };
    const ws: [6]f64 = @splat(r * r);

    var an = try analyze(allocator, &pts, &ws, 0.0, .{ .perturbation = 1e-9 });
    defer an.deinit(allocator);

    try testing.expect(an.result.stats.acyclic);
    try testing.expectEqual(@as(usize, 1), an.result.items.len);
    try testing.expectEqual(@as(usize, 1), an.result.voidCount());
    try testing.expectEqual(@as(usize, 0), an.result.pocketCount());

    const v = an.result.items[0];
    try testing.expectEqual(Kind.void, v.kind);
    try testing.expectEqual(@as(usize, 0), v.mouths.len);
    try testing.expect(v.sinks.len >= 1);
    try testing.expectEqual(@as(usize, 6), v.atoms.len);

    // Closed-form analytical SA volume and SA surface area of the octahedral void:
    //   V_oct = (4/3) R^3
    //   dihedral angle theta = acos(-1/3)
    //   6 vertices, solid angle fraction phi_v = (4*theta - 2*pi) / (4*pi)
    //   12 edges, length d = R*sqrt(2), plane distance h = d/2, dihedral fraction phi_e = theta / (2*pi)
    //   8 faces, each triangle has 3 vertices with angle 60 deg between adjacent edges, side fraction = 0.5
    const theta = std.math.acos(@as(f64, -1.0 / 3.0));
    const phi_v = (4.0 * theta - 2.0 * pi) / (4.0 * pi);
    const phi_e = theta / (2.0 * pi);
    const h = R * @sqrt(2.0) / 2.0;
    const cut = measure.doubleCapSc(r, h, h, @sqrt(3.0) / 2.0, 0.5, 0.5);

    const exact_area = 6.0 * phi_v * (4.0 * pi * r * r) -
        12.0 * phi_e * (2.0 * measure.capArea(r, h)) +
        8.0 * 0.5 * (3.0 * cut.area);
    const exact_balls_vol = 6.0 * phi_v * (4.0 * pi * r * r * r / 3.0) -
        12.0 * phi_e * (2.0 * measure.capVolume(r, h)) +
        8.0 * 0.5 * (3.0 * cut.volume);
    const exact_sa_vol = (4.0 / 3.0) * R * R * R - exact_balls_vol;

    try testing.expectApproxEqRel(exact_sa_vol, v.sa_volume, 1e-10);
    try testing.expectApproxEqRel(exact_area, v.sa_area, 1e-10);

    // Cross-check against 3D numerical quadrature!
    const r_eff: [6]f64 = @splat(r);
    const quad_vol = quadraturePocketVolume(&pts, &r_eff, an.filtration.simplices, v.tet_simplices, 64);
    try testing.expectApproxEqRel(exact_sa_vol, quad_vol, 0.02);

    // Cross-check against `voids.findVoids` and `b2`.
    const b = persistence.betti(an.homology.?.pairs, 0.0);
    try testing.expectEqual(@as(u32, 1), b[2]);
    var vs = try voids_mod.findVoids(allocator, &pts, an.filtration.simplices, an.homology.?.pairs, 0.0);
    defer vs.deinit(allocator);
    try testing.expectEqual(@as(usize, 1), vs.items.len);
    try testing.expectEqual(vs.items[0].tetrahedra, v.tetrahedra);
    try testing.expectApproxEqRel(vs.items[0].tet_volume, v.tet_volume, 1e-12);
    try testing.expectEqualSlices(u32, vs.items[0].atoms, v.atoms);
    try testing.expectApproxEqAbs(vs.items[0].birth, v.birth, 1e-12);
    try testing.expectApproxEqAbs(vs.items[0].death, v.death, 1e-12);
}

test "flow: hollow spherical shell has 1 void, 0 mouths, matches voids.findVoids and b2" {
    const allocator = testing.allocator;
    const n = 160;
    const R: f64 = 6.0;
    const r: f64 = 1.6;
    var pts: [n]Vec3 = undefined;
    const ws: [n]f64 = @splat(r * r);
    const golden = pi * (3.0 - @sqrt(5.0));
    for (&pts, 0..) |*p, i| {
        const fi: f64 = @floatFromInt(i);
        const z = 1.0 - 2.0 * (fi + 0.5) / @as(f64, n);
        const rho = @sqrt(1.0 - z * z);
        p.* = .{ R * rho * @cos(golden * fi), R * rho * @sin(golden * fi), R * z };
    }

    var an = try analyze(allocator, &pts, &ws, 0.0, .{});
    defer an.deinit(allocator);

    try testing.expect(an.result.stats.acyclic);
    try testing.expectEqual(@as(usize, 1), an.result.items.len);
    try testing.expectEqual(@as(usize, 1), an.result.voidCount());
    try testing.expectEqual(@as(usize, 0), an.result.pocketCount());

    const v = an.result.items[0];
    try testing.expectEqual(Kind.void, v.kind);
    try testing.expectEqual(@as(usize, 0), v.mouths.len);
    try testing.expectEqual(@as(usize, n), v.atoms.len);

    // Cross-check against `voids.findVoids` and `b2`.
    const b = persistence.betti(an.homology.?.pairs, 0.0);
    try testing.expectEqual(@as(u32, 1), b[2]);
    var vs = try voids_mod.findVoids(allocator, &pts, an.filtration.simplices, an.homology.?.pairs, 0.0);
    defer vs.deinit(allocator);
    try testing.expectEqual(@as(usize, 1), vs.items.len);
    try testing.expectEqual(vs.items[0].tetrahedra, v.tetrahedra);
    try testing.expectApproxEqRel(vs.items[0].tet_volume, v.tet_volume, 1e-12);
    try testing.expectEqualSlices(u32, vs.items[0].atoms, v.atoms);

    // Cross-check exact SA volume against union-of-balls closed-form complement:
    // Because the shell is a closed void, adding a giant interior fill is equivalent
    // to comparing against 3D quadrature AND spherical shell bounds:
    // Inner sphere radius is R - r = 4.4, volume = (4/3) pi 4.4^3 ~ 356.82.
    // Discrete balls have slightly larger enclosed empty volume (~370-385).
    const r_inner = R - r;
    const inner_sphere_vol = (4.0 / 3.0) * pi * r_inner * r_inner * r_inner;
    try testing.expect(v.sa_volume > inner_sphere_vol and v.sa_volume < inner_sphere_vol * 1.15);

    const r_eff: [n]f64 = @splat(r);
    const quad_vol = quadraturePocketVolume(&pts, &r_eff, an.filtration.simplices, v.tet_simplices, 60);
    try testing.expectApproxEqRel(v.sa_volume, quad_vol, 0.015);
}

test "flow: spherical shell with 1 circular aperture -> 1 pocket, 1 mouth, exact mouth area & quadrature SA volume" {
    const allocator = testing.allocator;
    // Sphere of radius R = 6.0 with balls of radius r = 1.6, keeping z <= z_cut = 4.0,
    // plus a dense rim ring at z = z_cut of radius a = sqrt(R^2 - z_cut^2) = sqrt(20) ~ 4.4721.
    // Because the aperture is at z = 4.0 > 0, the sphere center (0, 0, 0) lies strictly
    // inside the bowl, so all interior tetrahedra remain in T_pocket and the rim forms
    // a single circular mouth of clear opening radius (a - r) ~ 2.8721.
    const R: f64 = 6.0;
    const r: f64 = 1.6;
    const z_cut: f64 = 4.0;
    const rim_r = @sqrt(R * R - z_cut * z_cut);

    var pts: std.ArrayList(Vec3) = .empty;
    defer pts.deinit(allocator);

    // Dense rim circle of 24 balls so the rim edges are closed and circular.
    const n_rim: usize = 24;
    for (0..n_rim) |i| {
        const th = 2.0 * pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_rim));
        try pts.append(allocator, .{ rim_r * @cos(th), rim_r * @sin(th), z_cut });
    }
    // Rest of the spherical shell below z_cut - 0.5.
    const n_fib: usize = 160;
    const golden = pi * (3.0 - @sqrt(5.0));
    for (0..n_fib) |i| {
        const fi: f64 = @floatFromInt(i);
        const z = 1.0 - 2.0 * (fi + 0.5) / @as(f64, @floatFromInt(n_fib));
        if (R * z > z_cut - 0.45) continue;
        const rho = @sqrt(1.0 - z * z);
        try pts.append(allocator, .{ R * rho * @cos(golden * fi), R * rho * @sin(golden * fi), R * z });
    }

    const ws = try allocator.alloc(f64, pts.items.len);
    defer allocator.free(ws);
    @memset(ws, r * r);

    var an = try analyze(allocator, pts.items, ws, 0.0, .{});
    defer an.deinit(allocator);

    try testing.expect(an.result.stats.acyclic);
    try testing.expectEqual(@as(usize, 0), an.result.voidCount());
    try testing.expectEqual(@as(usize, 1), an.result.pocketCount());

    const p = an.result.items[0];
    try testing.expectEqual(Kind.pocket, p.kind);
    try testing.expectEqual(@as(usize, 1), p.mouths.len);
    try testing.expect(p.sinks.len >= 1);

    const m = p.mouths[0];
    // Expected mouth opening is a circular disk of radius (rim_r - r), with
    // slight scalloping from the 24 finite balls on the rim.
    const clear_r = rim_r - r;
    const disk_area = pi * clear_r * clear_r;
    try testing.expect(m.area > disk_area and m.area < disk_area * 1.10);
    // Outward mouth normal points along +z, centroid near (0, 0, z_cut).
    try testing.expectApproxEqAbs(@as(f64, 0.0), m.centroid[0], 0.15);
    try testing.expectApproxEqAbs(@as(f64, 0.0), m.centroid[1], 0.15);
    try testing.expectApproxEqAbs(z_cut, m.centroid[2], 0.05);
    try testing.expectApproxEqAbs(@as(f64, 1.0), m.normal[2], 1e-4);
    // Perimeter should be close to 2 * pi * clear_r (slightly larger due to scallops).
    try testing.expect(m.perimeter > 2.0 * pi * clear_r * 0.98 and m.perimeter < 2.0 * pi * clear_r * 1.25);

    // Cross-check SA volume against 3D numerical quadrature!
    const r_eff = try allocator.alloc(f64, pts.items.len);
    defer allocator.free(r_eff);
    @memset(r_eff, r);
    const quad_vol = quadraturePocketVolume(pts.items, r_eff, an.filtration.simplices, p.tet_simplices, 60);
    try testing.expectApproxEqRel(p.sa_volume, quad_vol, 0.015);
}

test "flow: hollow open tube -> 1 channel pocket with 2 distinct mouths" {
    const allocator = testing.allocator;
    // Open cylinder of radius R = 4.5, length L = 12.0 (z in [-6, +6]),
    // composed of 9 coaxial rings of 20 balls of radius r = 1.6.
    // Ring spacing dz = 1.5 (< 2*r = 3.2) and circumferential spacing ~ 1.41 (< 3.2),
    // so the cylinder wall is completely sealed while both ends (z = -6, +6) are open!
    const R: f64 = 4.5;
    const r: f64 = 1.6;
    const n_rings: usize = 9;
    const n_per_ring: usize = 20;

    var pts: std.ArrayList(Vec3) = .empty;
    defer pts.deinit(allocator);
    for (0..n_rings) |ri| {
        const z = -6.0 + 1.5 * @as(f64, @floatFromInt(ri));
        // Slight alternating phase offset keeps wall triangulation well-conditioned.
        const phase: f64 = if (ri % 2 == 1) pi / @as(f64, @floatFromInt(n_per_ring)) else 0.0;
        for (0..n_per_ring) |ci| {
            const th = phase + 2.0 * pi * @as(f64, @floatFromInt(ci)) / @as(f64, @floatFromInt(n_per_ring));
            try pts.append(allocator, .{ R * @cos(th), R * @sin(th), z });
        }
    }

    const ws = try allocator.alloc(f64, pts.items.len);
    defer allocator.free(ws);
    @memset(ws, r * r);

    var an = try analyze(allocator, pts.items, ws, 0.0, .{});
    defer an.deinit(allocator);

    try testing.expect(an.result.stats.acyclic);
    try testing.expectEqual(@as(usize, 0), an.result.voidCount());
    try testing.expectEqual(@as(usize, 1), an.result.pocketCount());

    const p = an.result.items[0];
    try testing.expectEqual(Kind.pocket, p.kind);
    try testing.expectEqual(@as(usize, 2), p.mouths.len);

    // One mouth at z = -6 (normal -z) and one at z = +6 (normal +z).
    const z0 = p.mouths[0].centroid[2];
    const z1 = p.mouths[1].centroid[2];
    try testing.expect(@abs(z0 - z1) > 11.5);
    try testing.expectApproxEqAbs(@as(f64, 6.0), @abs(z0), 0.1);
    try testing.expectApproxEqAbs(@as(f64, 6.0), @abs(z1), 0.1);
    try testing.expect(p.mouths[0].normal[2] * p.mouths[1].normal[2] < -0.99);

    const clear_r = R - r;
    const disk_area = pi * clear_r * clear_r;
    for (p.mouths) |mo| {
        try testing.expect(mo.area > disk_area and mo.area < disk_area * 1.12);
    }
}

test "flow: co-spherical and degenerate cubic grid inputs stay strictly acyclic and deterministic" {
    const allocator = testing.allocator;
    // 4 x 4 x 4 exact integer cubic lattice (maximally co-spherical!).
    var pts: [64]Vec3 = undefined;
    var idx: usize = 0;
    for (0..4) |ix| {
        for (0..4) |iy| {
            for (0..4) |iz| {
                pts[idx] = .{
                    @floatFromInt(ix),
                    @floatFromInt(iy),
                    @floatFromInt(iz),
                };
                idx += 1;
            }
        }
    }
    const ws: [64]f64 = @splat(0.36); // radius 0.6 -> edges of length 1.0 close, cube centers empty

    // Test both unperturbed (perturbation = 0.0) and perturbed (perturbation = 1e-7).
    inline for (.{ 0.0, 1e-7 }) |pert| {
        var an1 = try analyze(allocator, &pts, &ws, 0.0, .{ .perturbation = pert, .compute_persistence = false });
        defer an1.deinit(allocator);
        try testing.expect(an1.result.stats.acyclic);
        try testing.expect(an1.result.stats.empty_tets > 0);

        // Determinism check: identical results on repeated runs.
        var an2 = try analyze(allocator, &pts, &ws, 0.0, .{ .perturbation = pert, .compute_persistence = false });
        defer an2.deinit(allocator);
        try testing.expect(an2.result.stats.acyclic);
        try testing.expectEqual(an1.result.stats, an2.result.stats);
        try testing.expectEqual(an1.result.items.len, an2.result.items.len);
        for (an1.result.items, an2.result.items) |p1, p2| {
            try testing.expectEqual(p1.kind, p2.kind);
            try testing.expectEqual(p1.tetrahedra, p2.tetrahedra);
            try testing.expectApproxEqAbs(p1.sa_volume, p2.sa_volume, 1e-12);
            try testing.expectEqual(p1.mouths.len, p2.mouths.len);
        }
    }
}

test "flow: shallow saucer flows completely to exterior (0 pockets, 0 voids)" {
    const allocator = testing.allocator;
    // Cap of sphere of radius 6 with z <= -2.5 (less than a hemisphere):
    // sphere center (0, 0, 0) lies outside the convex hull, so all tets flow to tau_inf.
    const R: f64 = 6.0;
    const r: f64 = 1.6;
    const n_fib: usize = 200;
    const golden = pi * (3.0 - @sqrt(5.0));
    var pts: std.ArrayList(Vec3) = .empty;
    defer pts.deinit(allocator);
    for (0..n_fib) |i| {
        const fi: f64 = @floatFromInt(i);
        const z = 1.0 - 2.0 * (fi + 0.5) / @as(f64, @floatFromInt(n_fib));
        if (R * z > -2.5) continue;
        const rho = @sqrt(1.0 - z * z);
        try pts.append(allocator, .{ R * rho * @cos(golden * fi), R * rho * @sin(golden * fi), R * z });
    }
    const ws = try allocator.alloc(f64, pts.items.len);
    defer allocator.free(ws);
    @memset(ws, r * r);

    var an = try analyze(allocator, pts.items, ws, 0.0, .{ .compute_persistence = false });
    defer an.deinit(allocator);
    try testing.expect(an.result.stats.acyclic);
    try testing.expectEqual(@as(usize, 0), an.result.items.len);
    try testing.expectEqual(an.result.stats.empty_tets, an.result.stats.exterior_tets);
}

test "flow: random weighted balls match voids.findVoids and b2 across levels, strictly acyclic" {
    const allocator = testing.allocator;
    var state: u64 = 12345;
    const next = struct {
        fn f(st: *u64) f64 {
            st.* = st.* *% 6364136223846793005 +% 1442695040888963407;
            return @as(f64, @floatFromInt(st.* >> 11)) / @as(f64, 1 << 53);
        }
    }.f;

    const n = 320;
    var pts: [n]Vec3 = undefined;
    var ws: [n]f64 = undefined;
    for (&pts, &ws) |*p, *w| {
        p.* = .{ next(&state) * 15.0, next(&state) * 15.0, next(&state) * 15.0 };
        const r = 1.0 + next(&state) * 1.1;
        w.* = r * r;
    }

    // Build consistent triangulation + filtration + persistence once.
    const pert = (regular.Options{}).perturbation;
    var w_pert: [n]f64 = undefined;
    for (ws, &w_pert, 0..) |w, *out, i| out.* = w - pert * jitter(i);

    var tri = try regular.triangulate(allocator, &pts, &w_pert, .{ .perturbation = 0.0 });
    defer tri.deinit(allocator);
    var filtration = try alpha.buildCells(allocator, &pts, &w_pert, tri.cells(), tri.dim);
    defer filtration.deinit(allocator);
    var homology = try persistence.compute(allocator, filtration.simplices);
    defer homology.deinit(allocator);

    const levels = [_]f64{ -0.3, 0.0, 0.25, 0.6, 1.2, 2.5 };
    for (levels) |level| {
        var res = try findPocketsWithOptions(
            allocator,
            &pts,
            &ws,
            filtration.simplices,
            homology.pairs,
            level,
            .{ .perturbation = pert },
        );
        defer res.deinit(allocator);

        try testing.expect(res.stats.acyclic);
        try testing.expectEqual(res.stats.empty_tets, res.stats.exterior_tets + res.stats.pocket_tets);

        const b = persistence.betti(homology.pairs, level);
        try testing.expectEqual(@as(usize, b[2]), res.voidCount());

        var vs = try voids_mod.findVoids(allocator, &pts, filtration.simplices, homology.pairs, level);
        defer vs.deinit(allocator);
        try testing.expectEqual(vs.items.len, res.voidCount());

        // Collect flow voids and sort by the exact same order as `voids.findVoids` (death desc, atoms[0] asc).
        var flow_voids: std.ArrayList(Pocket) = .empty;
        defer flow_voids.deinit(allocator);
        for (res.items) |p| {
            try testing.expect(p.sinks.len >= 1);
            try testing.expect(p.sa_volume >= 0.0 and p.sa_volume <= p.tet_volume + 1e-6);
            try testing.expect(p.sa_area >= 0.0);
            if (p.kind == .void) {
                try testing.expectEqual(@as(usize, 0), p.mouths.len);
                try testing.expect(!std.math.isNan(p.birth));
                try flow_voids.append(allocator, p);
            } else {
                try testing.expect(p.mouths.len >= 1);
            }
        }
        std.mem.sort(Pocket, flow_voids.items, {}, struct {
            fn lt(_: void, a: Pocket, b_p: Pocket) bool {
                if (a.death != b_p.death) return a.death > b_p.death;
                return a.atoms[0] < b_p.atoms[0];
            }
        }.lt);
        for (vs.items, flow_voids.items) |ev, fv| {
            try testing.expectEqual(ev.tetrahedra, fv.tetrahedra);
            try testing.expectApproxEqRel(ev.tet_volume, fv.tet_volume, 1e-12);
            try testing.expectApproxEqAbs(ev.birth, fv.birth, 1e-12);
            try testing.expectApproxEqAbs(ev.death, fv.death, 1e-12);
            try testing.expectEqualSlices(u32, ev.atoms, fv.atoms);
        }
    }
}

test "flow: analyzeBalls (CASTp probe inflation) with heterogeneous protein-like radii" {
    const allocator = testing.allocator;
    // Construct a globular shell of 160 atoms with realistic C/N/O/S vdW radii
    // inflated by water probe 1.4 A (SA radii 2.92-3.20 A), radius R = 9.0 A,
    // with one circular active-site aperture at z = +6.0 A.
    const R: f64 = 9.0;
    const probe: f64 = 1.4;
    const z_cut: f64 = 6.0;
    const rim_r = @sqrt(R * R - z_cut * z_cut);
    const vdw_table = [_]f64{ 1.70, 1.55, 1.52, 1.80 }; // C, N, O, S

    var pts: std.ArrayList(Vec3) = .empty;
    defer pts.deinit(allocator);
    var vdw: std.ArrayList(f64) = .empty;
    defer vdw.deinit(allocator);

    const n_rim: usize = 24;
    for (0..n_rim) |i| {
        const th = 2.0 * pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_rim));
        try pts.append(allocator, .{ rim_r * @cos(th), rim_r * @sin(th), z_cut });
        try vdw.append(allocator, vdw_table[i % vdw_table.len]);
    }
    const n_fib: usize = 180;
    const golden = pi * (3.0 - @sqrt(5.0));
    for (0..n_fib) |i| {
        const fi: f64 = @floatFromInt(i);
        const z = 1.0 - 2.0 * (fi + 0.5) / @as(f64, @floatFromInt(n_fib));
        if (R * z > z_cut - 0.6) continue;
        const rho = @sqrt(1.0 - z * z);
        try pts.append(allocator, .{ R * rho * @cos(golden * fi), R * rho * @sin(golden * fi), R * z });
        try vdw.append(allocator, vdw_table[i % vdw_table.len]);
    }

    var an = try analyzeBalls(allocator, pts.items, vdw.items, probe, .{});
    defer an.deinit(allocator);
    try testing.expect(an.result.stats.acyclic);
    try testing.expectEqual(@as(usize, 0), an.result.voidCount());
    try testing.expectEqual(@as(usize, 1), an.result.pocketCount());

    const p = an.result.items[0];
    try testing.expectEqual(@as(usize, 1), p.mouths.len);
    try testing.expect(p.mouth_area > 0.0 and p.mouth_perimeter > 0.0);

    const r_sa = try allocator.alloc(f64, vdw.items.len);
    defer allocator.free(r_sa);
    for (vdw.items, r_sa) |r, *rs| rs.* = r + probe;
    const quad_vol = quadraturePocketVolume(pts.items, r_sa, an.filtration.simplices, p.tet_simplices, 56);
    try testing.expectApproxEqRel(p.sa_volume, quad_vol, 0.02);
}

test "flow: planar and invalid inputs handled cleanly" {
    const allocator = testing.allocator;
    // Planar points -> dim 2 -> 0 tetrahedra -> 0 pockets, acyclic.
    var pts: [8]Vec3 = undefined;
    for (&pts, 0..) |*p, i| {
        const th = 2.0 * pi * @as(f64, @floatFromInt(i)) / 8.0;
        p.* = .{ 3.0 * @cos(th), 3.0 * @sin(th), 0.0 };
    }
    const ws: [8]f64 = @splat(1.0);
    var an = try analyze(allocator, &pts, &ws, 0.0, .{ .compute_persistence = false });
    defer an.deinit(allocator);
    try testing.expect(an.result.stats.acyclic);
    try testing.expectEqual(@as(u32, 0), an.result.stats.empty_tets);
    try testing.expectEqual(@as(usize, 0), an.result.items.len);

    // Mismatched slice lengths -> InvalidInput.
    try testing.expectError(error.InvalidInput, findPockets(allocator, &pts, ws[0..4], &.{}, null, 0.0));
}
