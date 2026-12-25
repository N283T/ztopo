//! Voronoi dual-graph shortest-path tunnel finder (CAVER / MOLE style).
//!
//! Operates on the same weighted Delaunay / alpha filtration as `flow.zig`:
//! - Nodes are empty tetrahedra (`value > level`), positioned at their
//!   orthocenters `Z_tau`, plus an exterior target node `tau_inf`.
//! - Undirected edges connect empty tetrahedra sharing an empty triangle
//!   (`Delta not in K_level`), along the Voronoi dual segment `[Z_tau, Z_sigma]`.
//!   Empty convex-hull triangles connect `tau` to `tau_inf` along the exit
//!   segment `[Z_tau, Z_exit]` (to the triangle orthocenter `Z_Delta` when
//!   `Z_tau` lies inside the hull, or `Z_tau` itself when already outside).
//! - Each dual segment carries its exact 1D minimum Euclidean clearance
//!   `min_{t in [0,1]} min_i (||x(t) - p_i|| - r_i_vdw)`.
//! - A single reverse Dijkstra from `tau_inf` computes optimal tunnels from
//!   any number of interior seed tetrahedra (e.g., finite sinks from `flow.zig`
//!   or deepest pocket tetrahedra) to the exterior boundary.

const std = @import("std");
const Allocator = std.mem.Allocator;
const regular = @import("regular.zig");
const ortho = @import("ortho.zig");
const persistence = @import("persistence.zig");
const flow = @import("flow.zig");

pub const Vec3 = regular.Vec3;
pub const Simplex = persistence.Simplex;
pub const no_simplex: u32 = std.math.maxInt(u32);

pub const CostModel = enum {
    /// CAVER-style cost: `length / max(clearance, eps)^power`, favoring wide,
    /// short tunnels.
    caver,
    /// Widest-path (minimax) Dijkstra: maximizes `bottleneck_radius` along the
    /// path, breaking ties by shortest total path length.
    widest,
};

pub const Options = struct {
    /// Dijkstra objective.
    cost_model: CostModel = .caver,
    /// Exponent `p` in CAVER cost `length / max(clearance, eps)^p`.
    caver_power: f64 = 2.0,
    /// Minimum clearance floor in the CAVER denominator to avoid division by zero.
    clearance_eps: f64 = 1e-3,
    /// Minimum allowed bottleneck clearance (Angstrom) for traversing a dual edge.
    /// Edges with clearance strictly below `min_radius` are impassable.
    min_radius: f64 = 0.0,
    /// Re-evaluate extracted centerline sphere clearances and bottleneck clearance
    /// against all input atoms (exact for heterogeneous radii).
    verify_global_clearance: bool = true,
};

pub const CenterlineSphere = struct {
    center: Vec3,
    /// Exact Euclidean clearance `min_i (||center - p_i|| - r_i_vdw)` (Angstrom).
    radius: f64,
    /// Filtration simplex index of the tetrahedron whose orthocenter this is,
    /// or `no_simplex` for the exterior exit point on a convex-hull face.
    tet_simplex: u32,
};

pub const Tunnel = struct {
    /// Filtration simplex index of the starting seed tetrahedron.
    seed_simplex: u32,
    /// Exact 1D minimum Euclidean clearance along the entire tunnel centerline (Angstrom).
    bottleneck_radius: f64,
    /// 3D point where `bottleneck_radius` is attained.
    bottleneck_point: Vec3,
    /// Total centerline arc length `sum ||c_{k+1} - c_k||` (Angstrom).
    length: f64,
    /// Straight-line Euclidean distance between start and exit endpoints (Angstrom).
    straight_length: f64,
    /// Tortuosity `length / straight_length` (>= 1.0; 1.0 for a straight tunnel).
    curvature: f64,
    /// Ordered sequence of centerline spheres from seed to exterior exit.
    centerline: []CenterlineSphere,
    /// Filtration simplex indices of traversed empty tetrahedra in path order.
    tet_simplices: []u32,
    /// Lining atom indices of all traversed tetrahedra, ascending and deduplicated.
    lining_atoms: []u32,

    pub fn deinit(self: *Tunnel, allocator: Allocator) void {
        allocator.free(self.centerline);
        allocator.free(self.tet_simplices);
        allocator.free(self.lining_atoms);
        self.* = undefined;
    }
};

pub const Result = struct {
    /// One entry per requested seed (in the same order); `null` if that seed is
    /// not an empty tetrahedron or cannot reach the exterior above `min_radius`.
    items: []?Tunnel,

    pub fn deinit(self: *Result, allocator: Allocator) void {
        for (self.items) |*maybe_t| {
            if (maybe_t.*) |*t| t.deinit(allocator);
        }
        allocator.free(self.items);
        self.* = undefined;
    }
};

pub const Error = error{
    InvalidInput,
} || Allocator.Error;

// ===== Vector & exact 1D segment clearance helpers =====

fn sub(a: Vec3, b: Vec3) Vec3 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

fn dot(a: Vec3, b: Vec3) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

fn dot2(a: Vec3) f64 {
    return dot(a, a);
}

fn dist(a: Vec3, b: Vec3) f64 {
    return @sqrt(dot2(sub(a, b)));
}

const ClearancePoint = struct {
    clearance: f64,
    point: Vec3,
};

/// Exact 1D minimum Euclidean clearance `min_{t in [0,1]} (||a + t(b - a) - p|| - r)`
/// from a single atom `(p, r)` to segment `[a, b]`.
fn atomSegmentClearance(a: Vec3, b: Vec3, p: Vec3, r: f64) ClearancePoint {
    const u = sub(b, a);
    const u_len2 = dot2(u);
    const t: f64 = if (u_len2 > 0.0) std.math.clamp(dot(sub(p, a), u) / u_len2, 0.0, 1.0) else 0.0;
    const x: Vec3 = .{ a[0] + t * u[0], a[1] + t * u[1], a[2] + t * u[2] };
    return .{
        .clearance = dist(x, p) - r,
        .point = x,
    };
}

/// Exact 1D minimum Euclidean clearance along segment `[a, b]` over a small set
/// of atom indices `atoms`. Since `min_t min_i == min_i min_t`, this is exact.
pub fn segmentClearanceSubset(
    a: Vec3,
    b: Vec3,
    points: []const Vec3,
    vdw_radii: []const f64,
    atoms: []const u32,
) ClearancePoint {
    var best: ClearancePoint = .{ .clearance = std.math.inf(f64), .point = a };
    for (atoms) |i| {
        const cp = atomSegmentClearance(a, b, points[i], vdw_radii[i]);
        if (cp.clearance < best.clearance) best = cp;
    }
    return best;
}

/// Exact 1D minimum Euclidean clearance along segment `[a, b]` over all atoms.
pub fn segmentClearanceAll(
    a: Vec3,
    b: Vec3,
    points: []const Vec3,
    vdw_radii: []const f64,
) ClearancePoint {
    var best: ClearancePoint = .{ .clearance = std.math.inf(f64), .point = a };
    for (points, vdw_radii) |p, r| {
        const cp = atomSegmentClearance(a, b, p, r);
        if (cp.clearance < best.clearance) best = cp;
    }
    return best;
}

fn pointClearanceAll(x: Vec3, points: []const Vec3, vdw_radii: []const f64) f64 {
    var best = std.math.inf(f64);
    for (points, vdw_radii) |p, r| {
        const c = dist(x, p) - r;
        if (c < best) best = c;
    }
    return best;
}

fn pointClearanceSubset(x: Vec3, points: []const Vec3, vdw_radii: []const f64, atoms: []const u32) f64 {
    var best = std.math.inf(f64);
    for (atoms) |i| {
        const c = dist(x, points[i]) - vdw_radii[i];
        if (c < best) best = c;
    }
    return best;
}

// ===== Seed location helpers =====

/// Find the filtration simplex index of an empty tetrahedron (`value > level`)
/// containing 3D point `query`, or `null` if none contains it.
pub fn tetContainingPoint(
    points: []const Vec3,
    simplices: []const Simplex,
    level: f64,
    query: Vec3,
) ?u32 {
    for (simplices, 0..) |s, si| {
        if (s.dim != 3 or !(s.value > level)) continue;
        const v = s.vertices;
        const a = points[v[0]];
        const b = points[v[1]];
        const c = points[v[2]];
        const d = points[v[3]];
        const vol6 = regular.volume6(a, b, c, d);
        if (vol6 == 0.0) continue;
        const sign: f64 = if (vol6 > 0.0) 1.0 else -1.0;
        const tol = -1e-12 * @abs(vol6);
        if (sign * regular.volume6(query, b, c, d) >= tol and
            sign * regular.volume6(a, query, c, d) >= tol and
            sign * regular.volume6(a, b, query, d) >= tol and
            sign * regular.volume6(a, b, c, query) >= tol)
        {
            return @intCast(si);
        }
    }
    return null;
}

/// Find the filtration simplex index of the empty tetrahedron (`value > level`)
/// whose orthocenter is closest to `query`, or `null` if there are no empty tets.
pub fn nearestEmptyTet(
    points: []const Vec3,
    weights: []const f64,
    simplices: []const Simplex,
    level: f64,
    query: Vec3,
) ?u32 {
    var best_si: ?u32 = null;
    var best_d2 = std.math.inf(f64);
    for (simplices, 0..) |s, si| {
        if (s.dim != 3 or !(s.value > level)) continue;
        const v = s.vertices;
        const pts = [4]Vec3{ points[v[0]], points[v[1]], points[v[2]], points[v[3]] };
        const ws = [4]f64{ weights[v[0]], weights[v[1]], weights[v[2]], weights[v[3]] };
        const center: Vec3 = if (ortho.orthoSphere(&pts, &ws)) |sp| sp.center else .{
            0.25 * (pts[0][0] + pts[1][0] + pts[2][0] + pts[3][0]),
            0.25 * (pts[0][1] + pts[1][1] + pts[2][1] + pts[3][1]),
            0.25 * (pts[0][2] + pts[1][2] + pts[2][2] + pts[3][2]),
        };
        const d2 = dot2(sub(center, query));
        if (d2 < best_d2) {
            best_d2 = d2;
            best_si = @intCast(si);
        }
    }
    return best_si;
}

// ===== Dijkstra dual-graph tunnel finder =====

const DualEdge = struct {
    to: u32,
    length: f64,
    clearance: f64,
    bottleneck_point: Vec3,
    /// For edges incident to `ext_id`, stores the exterior exit point `Z_exit`.
    exit_point: Vec3,
    has_exit: bool,
};

const HeapEntry = struct {
    node: u32,
    /// For `.caver`: total path cost (minimized).
    /// For `.widest`: `-bottleneck` (minimized -> maximizes bottleneck).
    primary: f64,
    /// Secondary key (path length, minimized for tie-breaking).
    secondary: f64,
};

fn heapLess(_: void, a: HeapEntry, b: HeapEntry) std.math.Order {
    if (a.primary != b.primary) return std.math.order(a.primary, b.primary);
    if (a.secondary != b.secondary) return std.math.order(a.secondary, b.secondary);
    return std.math.order(a.node, b.node);
}

/// Find optimal Voronoi dual-graph tunnels from each seed tetrahedron in `seeds`
/// (filtration simplex indices) to the exterior boundary `tau_inf`.
///
/// - `weights`: triangulation weights (used for exact Voronoi orthocenters `Z_tau`).
/// - `vdw_radii`: physical van der Waals radii (used for Euclidean clearance).
/// - `simplices`: alpha filtration simplices.
/// - `level`: filtration level (typically `0.0`).
pub fn findTunnels(
    allocator: Allocator,
    points: []const Vec3,
    weights: []const f64,
    vdw_radii: []const f64,
    simplices: []const Simplex,
    seeds: []const u32,
    level: f64,
    options: Options,
) Error!Result {
    const n = points.len;
    if (weights.len != n or vdw_radii.len != n or !std.math.isFinite(level) or
        !std.math.isFinite(options.min_radius) or !std.math.isFinite(options.caver_power) or
        !(options.clearance_eps > 0.0))
    {
        return error.InvalidInput;
    }
    for (points, weights, vdw_radii) |p, w, r| {
        if (!std.math.isFinite(p[0] + p[1] + p[2] + w + r) or r < 0.0) return error.InvalidInput;
    }

    const out = try allocator.alloc(?Tunnel, seeds.len);
    errdefer {
        for (out) |*mt| {
            if (mt.*) |*t| t.deinit(allocator);
        }
        allocator.free(out);
    }
    @memset(out, null);

    if (seeds.len == 0) return .{ .items = out };

    // Collect empty tetrahedra (`value > level`) and map filtration simplex index -> dense id.
    var tet_simplex: std.ArrayList(u32) = .empty;
    defer tet_simplex.deinit(allocator);
    var simplex_to_tet: std.AutoHashMapUnmanaged(u32, u32) = .empty;
    defer simplex_to_tet.deinit(allocator);

    for (simplices, 0..) |s, si| {
        if (s.dim == 3) {
            for (s.vertices) |v| {
                if (v >= n) return error.InvalidInput;
            }
            if (s.value > level) {
                const ti: u32 = @intCast(tet_simplex.items.len);
                try tet_simplex.append(allocator, @intCast(si));
                try simplex_to_tet.put(allocator, @intCast(si), ti);
            }
        }
    }
    const n_empty: u32 = @intCast(tet_simplex.items.len);
    if (n_empty == 0) return .{ .items = out };

    // Collect closed triangles (`value <= level`).
    var closed_tris: std.AutoHashMapUnmanaged([3]u32, void) = .empty;
    defer closed_tris.deinit(allocator);
    for (simplices) |s| {
        if (s.dim == 2 and s.value <= level) {
            if (s.vertices[0] >= n or s.vertices[1] >= n or s.vertices[2] >= n) return error.InvalidInput;
            try closed_tris.put(allocator, .{ s.vertices[0], s.vertices[1], s.vertices[2] }, {});
        }
    }

    // Compute Voronoi vertices (orthocenters `Z_tau`) and build open-face adjacency.
    const centers = try allocator.alloc(Vec3, n_empty);
    defer allocator.free(centers);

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
        const ws = [4]f64{ weights[v[0]], weights[v[1]], weights[v[2]], weights[v[3]] };
        centers[ti] = if (ortho.orthoSphere(&pts, &ws)) |sp| sp.center else .{
            0.25 * (pts[0][0] + pts[1][0] + pts[2][0] + pts[3][0]),
            0.25 * (pts[0][1] + pts[1][1] + pts[2][1] + pts[3][1]),
            0.25 * (pts[0][2] + pts[1][2] + pts[2][2] + pts[3][2]),
        };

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

    // Build undirected dual adjacency lists (`ext_id = n_empty` is `tau_inf`).
    const ext_id: u32 = n_empty;
    const num_nodes: usize = @as(usize, n_empty) + 1;
    const adj_lists = try allocator.alloc(std.ArrayList(DualEdge), num_nodes);
    defer {
        for (adj_lists) |*l| l.deinit(allocator);
        allocator.free(adj_lists);
    }
    for (adj_lists) |*l| l.* = .empty;

    for (open_faces.keys(), open_faces.values()) |tri_key, adj| {
        if (adj.count == 2) {
            const t0 = adj.t[0];
            const t1 = adj.t[1];
            const z0 = centers[t0];
            const z1 = centers[t1];
            const atoms5 = [5]u32{ tri_key[0], tri_key[1], tri_key[2], adj.opp[0], adj.opp[1] };
            const cp = segmentClearanceSubset(z0, z1, points, vdw_radii, &atoms5);
            if (cp.clearance < options.min_radius) continue;
            const len = dist(z0, z1);
            try adj_lists[t0].append(allocator, .{
                .to = t1,
                .length = len,
                .clearance = cp.clearance,
                .bottleneck_point = cp.point,
                .exit_point = z1,
                .has_exit = false,
            });
            try adj_lists[t1].append(allocator, .{
                .to = t0,
                .length = len,
                .clearance = cp.clearance,
                .bottleneck_point = cp.point,
                .exit_point = z0,
                .has_exit = false,
            });
        } else if (adj.count == 1) {
            // Convex-hull empty triangle: exit ray from `Z_t0` to `tau_inf`.
            const t0 = adj.t[0];
            const z0 = centers[t0];
            const tri_pts = [3]Vec3{ points[tri_key[0]], points[tri_key[1]], points[tri_key[2]] };
            const tri_ws = [3]f64{ weights[tri_key[0]], weights[tri_key[1]], weights[tri_key[2]] };
            const tri_sp = ortho.orthoSphere(&tri_pts, &tri_ws);
            const already_outside = flow.triangleConflicts(points, weights, tri_key, tri_sp, adj.opp[0]);
            const z_exit: Vec3 = if (already_outside) z0 else if (tri_sp) |sp| sp.center else .{
                (tri_pts[0][0] + tri_pts[1][0] + tri_pts[2][0]) / 3.0,
                (tri_pts[0][1] + tri_pts[1][1] + tri_pts[2][1]) / 3.0,
                (tri_pts[0][2] + tri_pts[1][2] + tri_pts[2][2]) / 3.0,
            };
            const atoms4 = [4]u32{ tri_key[0], tri_key[1], tri_key[2], adj.opp[0] };
            const cp = segmentClearanceSubset(z0, z_exit, points, vdw_radii, &atoms4);
            if (cp.clearance < options.min_radius) continue;
            const len = dist(z0, z_exit);
            const has_exit = dist(z0, z_exit) > 1e-12;
            try adj_lists[ext_id].append(allocator, .{
                .to = t0,
                .length = len,
                .clearance = cp.clearance,
                .bottleneck_point = cp.point,
                .exit_point = z_exit,
                .has_exit = has_exit,
            });
        }
    }

    // Single reverse Dijkstra from `ext_id` to all empty tetrahedra.
    const best_primary = try allocator.alloc(f64, num_nodes);
    defer allocator.free(best_primary);
    const best_secondary = try allocator.alloc(f64, num_nodes);
    defer allocator.free(best_secondary);
    const next_node = try allocator.alloc(u32, num_nodes);
    defer allocator.free(next_node);
    const next_edge_idx = try allocator.alloc(u32, num_nodes);
    defer allocator.free(next_edge_idx);

    const unvisited: u32 = std.math.maxInt(u32);
    @memset(best_primary, std.math.inf(f64));
    @memset(best_secondary, std.math.inf(f64));
    @memset(next_node, unvisited);
    @memset(next_edge_idx, unvisited);

    var pq: std.PriorityQueue(HeapEntry, void, heapLess) = .empty;
    defer pq.deinit(allocator);

    switch (options.cost_model) {
        .caver => {
            best_primary[ext_id] = 0.0;
            best_secondary[ext_id] = 0.0;
            try pq.push(allocator, .{ .node = ext_id, .primary = 0.0, .secondary = 0.0 });
        },
        .widest => {
            best_primary[ext_id] = -std.math.inf(f64);
            best_secondary[ext_id] = 0.0;
            try pq.push(allocator, .{ .node = ext_id, .primary = -std.math.inf(f64), .secondary = 0.0 });
        },
    }

    while (pq.pop()) |cur| {
        const u = cur.node;
        if (cur.primary > best_primary[u] or
            (cur.primary == best_primary[u] and cur.secondary > best_secondary[u]))
        {
            continue;
        }
        for (adj_lists[u].items, 0..) |edge, ei| {
            const v = edge.to;
            var cand_p: f64 = undefined;
            var cand_s: f64 = undefined;
            switch (options.cost_model) {
                .caver => {
                    const eff_r = @max(edge.clearance, options.clearance_eps);
                    const step_cost = edge.length / std.math.pow(f64, eff_r, options.caver_power);
                    cand_p = cur.primary + step_cost;
                    cand_s = cur.secondary + edge.length;
                },
                .widest => {
                    const cur_bn = -cur.primary;
                    const new_bn = @min(cur_bn, edge.clearance);
                    cand_p = -new_bn;
                    cand_s = cur.secondary + edge.length;
                },
            }
            if (cand_p < best_primary[v] or
                (cand_p == best_primary[v] and cand_s < best_secondary[v]))
            {
                best_primary[v] = cand_p;
                best_secondary[v] = cand_s;
                next_node[v] = u;
                next_edge_idx[v] = @intCast(ei);
                try pq.push(allocator, .{ .node = v, .primary = cand_p, .secondary = cand_s });
            }
        }
    }

    // Reconstruct a tunnel for each requested seed.
    for (seeds, 0..) |seed_si, s_idx| {
        const start_ti = simplex_to_tet.get(seed_si) orelse continue;
        if (next_node[start_ti] == unvisited) continue;

        var path_tets: std.ArrayList(u32) = .empty;
        errdefer path_tets.deinit(allocator);
        var spheres: std.ArrayList(CenterlineSphere) = .empty;
        errdefer spheres.deinit(allocator);
        var atoms: std.ArrayList(u32) = .empty;
        errdefer atoms.deinit(allocator);

        var bn_radius = std.math.inf(f64);
        var bn_point = centers[start_ti];
        var total_length: f64 = 0.0;

        var u: u32 = start_ti;
        var guard: usize = 0;
        while (u != ext_id) : (guard += 1) {
            if (guard > n_empty) break; // defensive cycle guard
            const si = tet_simplex.items[u];
            try path_tets.append(allocator, si);
            const verts = simplices[si].vertices;
            try atoms.appendSlice(allocator, &verts);

            const cu = centers[u];
            if (spheres.items.len == 0 or dist(spheres.items[spheres.items.len - 1].center, cu) > 1e-12) {
                const rad = if (options.verify_global_clearance)
                    pointClearanceAll(cu, points, vdw_radii)
                else
                    pointClearanceSubset(cu, points, vdw_radii, &verts);
                try spheres.append(allocator, .{
                    .center = cu,
                    .radius = rad,
                    .tet_simplex = si,
                });
            }

            const nxt = next_node[u];
            const ei = next_edge_idx[u];
            const edge = adj_lists[nxt].items[ei];
            const seg_end = if (nxt == ext_id) edge.exit_point else centers[nxt];

            if (options.verify_global_clearance) {
                const cp = segmentClearanceAll(cu, seg_end, points, vdw_radii);
                if (cp.clearance < bn_radius) {
                    bn_radius = cp.clearance;
                    bn_point = cp.point;
                }
            } else {
                if (edge.clearance < bn_radius) {
                    bn_radius = edge.clearance;
                    bn_point = edge.bottleneck_point;
                }
            }
            total_length += dist(cu, seg_end);

            if (nxt == ext_id and edge.has_exit) {
                const rad = if (options.verify_global_clearance)
                    pointClearanceAll(edge.exit_point, points, vdw_radii)
                else
                    pointClearanceSubset(edge.exit_point, points, vdw_radii, &verts);
                try spheres.append(allocator, .{
                    .center = edge.exit_point,
                    .radius = rad,
                    .tet_simplex = no_simplex,
                });
            }
            u = nxt;
        }

        // Deduplicate lining atoms.
        std.mem.sort(u32, atoms.items, {}, std.sort.asc(u32));
        var na: usize = 0;
        for (atoms.items) |a| {
            if (na == 0 or atoms.items[na - 1] != a) {
                atoms.items[na] = a;
                na += 1;
            }
        }
        atoms.shrinkRetainingCapacity(na);

        const first_c = spheres.items[0].center;
        const last_c = spheres.items[spheres.items.len - 1].center;
        const straight = dist(first_c, last_c);
        const curvature: f64 = if (straight > 1e-12) @max(1.0, total_length / straight) else 1.0;

        const cl_slice = try spheres.toOwnedSlice(allocator);
        errdefer allocator.free(cl_slice);
        const tet_slice = try path_tets.toOwnedSlice(allocator);
        errdefer allocator.free(tet_slice);
        const atom_slice = try atoms.toOwnedSlice(allocator);
        errdefer allocator.free(atom_slice);

        out[s_idx] = .{
            .seed_simplex = seed_si,
            .bottleneck_radius = bn_radius,
            .bottleneck_point = bn_point,
            .length = total_length,
            .straight_length = straight,
            .curvature = curvature,
            .centerline = cl_slice,
            .tet_simplices = tet_slice,
            .lining_atoms = atom_slice,
        };
    }

    return .{ .items = out };
}

/// Convenience wrapper: for each pocket in `pockets.items`, pick its deepest
/// finite sink (largest filtration value among `pocket.sinks`) and compute its
/// optimal tunnel to the exterior. Voids cleanly return `null`.
pub fn findPocketTunnels(
    allocator: Allocator,
    points: []const Vec3,
    weights: []const f64,
    vdw_radii: []const f64,
    simplices: []const Simplex,
    pockets: flow.Result,
    level: f64,
    options: Options,
) Error!Result {
    const seeds = try allocator.alloc(u32, pockets.items.len);
    defer allocator.free(seeds);
    for (pockets.items, 0..) |p, i| {
        var best_si = p.tet_simplices[0];
        var best_val = simplices[best_si].value;
        const candidates = if (p.sinks.len > 0) p.sinks else p.tet_simplices;
        for (candidates) |si| {
            if (simplices[si].value > best_val) {
                best_val = simplices[si].value;
                best_si = si;
            }
        }
        seeds[i] = best_si;
    }
    return findTunnels(allocator, points, weights, vdw_radii, simplices, seeds, level, options);
}

// ===== Tests =====

const testing = std.testing;
const pi = std.math.pi;

test "tunnels: closed-one-end hourglass shell recovers exact neck bottleneck radius" {
    const allocator = testing.allocator;
    // Axisymmetric hourglass tube along z in [-6, +6]:
    //   - Sealed hemispherical cap at z <= -6
    //   - Wide chamber around z = -4 (radius R_wide = 5.0)
    //   - Narrow neck at z = 0 (radius R_neck = 3.2)
    //   - Wide open mouth at z = +6 (radius R_mouth = 4.6)
    // All atoms have vdw radius r = 1.6 -> exact physical neck clearance = 3.2 - 1.6 = 1.6 A.
    const r_vdw: f64 = 1.6;
    const n_per_ring: usize = 20;

    var pts: std.ArrayList(Vec3) = .empty;
    defer pts.deinit(allocator);

    // Rings from z = -6 to z = +6 in steps of 1.5.
    const z_vals = [_]f64{ -6.0, -4.5, -3.0, -1.5, 0.0, 1.5, 3.0, 4.5, 6.0 };
    const r_vals = [_]f64{ 4.6, 5.0, 4.6, 3.8, 3.2, 3.8, 4.4, 4.6, 4.6 };
    for (z_vals, r_vals, 0..) |z, rad, ri| {
        const phase: f64 = if (ri % 2 == 1) pi / @as(f64, @floatFromInt(n_per_ring)) else 0.0;
        for (0..n_per_ring) |ci| {
            const th = phase + 2.0 * pi * @as(f64, @floatFromInt(ci)) / @as(f64, @floatFromInt(n_per_ring));
            try pts.append(allocator, .{ rad * @cos(th), rad * @sin(th), z });
        }
    }
    // Seal the z = -6 end with a dome of balls so the ONLY exit is through the z = 0 neck!
    for (0..10) |ci| {
        const th = 2.0 * pi * @as(f64, @floatFromInt(ci)) / 10.0;
        try pts.append(allocator, .{ 2.5 * @cos(th), 2.5 * @sin(th), -7.0 });
    }
    try pts.append(allocator, .{ 0.0, 0.0, -7.5 });

    const ws = try allocator.alloc(f64, pts.items.len);
    defer allocator.free(ws);
    const vdw = try allocator.alloc(f64, pts.items.len);
    defer allocator.free(vdw);
    @memset(ws, r_vdw * r_vdw);
    @memset(vdw, r_vdw);

    var an = try flow.analyze(allocator, pts.items, ws, 0.0, .{ .compute_persistence = false });
    defer an.deinit(allocator);
    try testing.expect(an.result.stats.acyclic);
    try testing.expectEqual(@as(usize, 1), an.result.pocketCount());
    try testing.expectEqual(@as(usize, 1), an.result.items[0].mouths.len);

    // Seed inside the deep chamber at (0, 0, -4.5): must pass through the neck at z = 0 to exit at z = +6!
    const seed_si = tetContainingPoint(pts.items, an.filtration.simplices, 0.0, .{ 0.0, 0.0, -4.5 }).?;

    inline for (.{ CostModel.widest, CostModel.caver }) |model| {
        var tr = try findTunnels(
            allocator,
            pts.items,
            ws,
            vdw,
            an.filtration.simplices,
            &.{seed_si},
            0.0,
            .{ .cost_model = model },
        );
        defer tr.deinit(allocator);

        const tun = tr.items[0].?;
        // Exact neck clearance = R_neck - r_vdw = 3.2 - 1.6 = 1.6 A.
        try testing.expectApproxEqAbs(@as(f64, 1.6), tun.bottleneck_radius, 0.12);
        // Bottleneck should occur near z = 0 on the cylinder axis.
        try testing.expectApproxEqAbs(@as(f64, 0.0), tun.bottleneck_point[2], 0.8);
        try testing.expect(@sqrt(tun.bottleneck_point[0] * tun.bottleneck_point[0] +
            tun.bottleneck_point[1] * tun.bottleneck_point[1]) < 0.6);
        // Tunnel length from z ~ -4.5 to exit z ~ +6.0 is ~ 10.5 A, straight channel -> curvature ~ 1.0.
        try testing.expect(tun.length > 9.0 and tun.length < 13.0);
        try testing.expect(tun.curvature >= 1.0 and tun.curvature < 1.25);
        try testing.expect(tun.centerline.len >= 3);
        try testing.expect(tun.lining_atoms.len >= 12);
    }
}

test "tunnels: enclosed void yields null tunnel (no escape path)" {
    const allocator = testing.allocator;
    const R: f64 = 3.0;
    const r: f64 = 2.6;
    const pts = [_]Vec3{
        .{ R, 0, 0 }, .{ -R, 0, 0 },
        .{ 0, R, 0 }, .{ 0, -R, 0 },
        .{ 0, 0, R }, .{ 0, 0, -R },
    };
    const ws: [6]f64 = @splat(r * r);
    const vdw: [6]f64 = @splat(r);

    var an = try flow.analyze(allocator, &pts, &ws, 0.0, .{ .compute_persistence = false });
    defer an.deinit(allocator);
    try testing.expectEqual(@as(usize, 1), an.result.voidCount());

    var tr = try findPocketTunnels(allocator, &pts, &ws, &vdw, an.filtration.simplices, an.result, 0.0, .{});
    defer tr.deinit(allocator);
    try testing.expectEqual(@as(usize, 1), tr.items.len);
    try testing.expect(tr.items[0] == null);
}

test "tunnels: open dumbbell channel -> 2 mouths + tunnel finder recovers exact neck bottleneck" {
    const allocator = testing.allocator;
    // Open dumbbell (2 mouths at z = -6 and z = +6) with a constant-radius narrow neck
    // (R_neck = 3.0 across z in [-1.5, +1.5]) so the interior axis at z = 0 sits strictly
    // inside the neck and any exit to either mouth passes through radius 3.0 - r_vdw = 1.4 A.
    const r_vdw: f64 = 1.6;
    const n_per_ring: usize = 20;
    var pts: std.ArrayList(Vec3) = .empty;
    defer pts.deinit(allocator);

    const z_vals = [_]f64{ -6.0, -4.5, -3.0, -1.5, 0.0, 1.5, 3.0, 4.5, 6.0 };
    const r_vals = [_]f64{ 4.5, 4.8, 4.2, 3.0, 3.0, 3.0, 4.2, 4.8, 4.5 };
    for (z_vals, r_vals, 0..) |z, rad, ri| {
        const phase: f64 = if (ri % 2 == 1) pi / @as(f64, @floatFromInt(n_per_ring)) else 0.0;
        for (0..n_per_ring) |ci| {
            const th = phase + 2.0 * pi * @as(f64, @floatFromInt(ci)) / @as(f64, @floatFromInt(n_per_ring));
            try pts.append(allocator, .{ rad * @cos(th), rad * @sin(th), z });
        }
    }

    const ws = try allocator.alloc(f64, pts.items.len);
    defer allocator.free(ws);
    const vdw = try allocator.alloc(f64, pts.items.len);
    defer allocator.free(vdw);
    @memset(ws, r_vdw * r_vdw);
    @memset(vdw, r_vdw);

    var an = try flow.analyze(allocator, pts.items, ws, 0.0, .{ .compute_persistence = false });
    defer an.deinit(allocator);
    try testing.expect(an.result.stats.acyclic);
    try testing.expectEqual(@as(usize, 1), an.result.pocketCount());
    try testing.expectEqual(@as(usize, 2), an.result.items[0].mouths.len);

    // Seed right at the neck center (0, 0, 0): must exit with exact bottleneck R_neck - r_vdw = 1.4 A.
    const neck_si = nearestEmptyTet(pts.items, ws, an.filtration.simplices, 0.0, .{ 0.0, 0.0, 0.0 }).?;
    var tr = try findTunnels(
        allocator,
        pts.items,
        ws,
        vdw,
        an.filtration.simplices,
        &.{neck_si},
        0.0,
        .{ .cost_model = .widest },
    );
    defer tr.deinit(allocator);
    const tun = tr.items[0].?;
    try testing.expectApproxEqAbs(@as(f64, 3.0 - r_vdw), tun.bottleneck_radius, 0.12);
    try testing.expect(tun.length > 4.5 and tun.length < 8.0);
}

test "tunnels: curved L-shaped tube recovers curvature > 1.2 and min_radius filtering" {
    const allocator = testing.allocator;
    // Smooth 90-degree bent tube (torus quarter-arc of centerline radius R_bend = 10.0,
    // tube cross-section radius R_tube = 3.6, ball radius r_vdw = 1.6 -> clearance = 2.0 A).
    // Sealed at phi = 0 (centerline at (10, 0, 0)), open at phi = pi/2 (centerline at (0, 10, 0)).
    // For a 90-degree circular arc of radius 10: arc length = 5*pi ~ 15.71,
    // chord length = 10*sqrt(2) ~ 14.14 -> curvature ~ pi / (2*sqrt(2)) ~ 1.11;
    // using a 150-degree C-bend gives arc = 26.18, chord = 19.32 -> curvature ~ 1.355!
    const r_vdw: f64 = 1.6;
    const R_bend: f64 = 10.0;
    const R_tube: f64 = 3.6;
    const n_arc: usize = 18;
    const n_ring: usize = 16;
    const max_phi = 5.0 * pi / 6.0; // 150 degrees

    var pts: std.ArrayList(Vec3) = .empty;
    defer pts.deinit(allocator);

    for (0..n_arc) |ai| {
        const phi = max_phi * @as(f64, @floatFromInt(ai)) / @as(f64, @floatFromInt(n_arc - 1));
        const cp = @cos(phi);
        const sp = @sin(phi);
        const phase: f64 = if (ai % 2 == 1) pi / @as(f64, @floatFromInt(n_ring)) else 0.0;
        for (0..n_ring) |ri| {
            const th = phase + 2.0 * pi * @as(f64, @floatFromInt(ri)) / @as(f64, @floatFromInt(n_ring));
            const radial = R_bend + R_tube * @cos(th);
            try pts.append(allocator, .{ radial * cp, radial * sp, R_tube * @sin(th) });
        }
    }
    // Seal the phi = 0 end cap at (R_bend, 0, 0) so the tunnel must travel the whole 150-deg bend!
    for (0..8) |ri| {
        const th = 2.0 * pi * @as(f64, @floatFromInt(ri)) / 8.0;
        try pts.append(allocator, .{ R_bend + 1.8 * @cos(th), -1.0, 1.8 * @sin(th) });
    }
    try pts.append(allocator, .{ R_bend, -1.4, 0.0 });

    const ws = try allocator.alloc(f64, pts.items.len);
    defer allocator.free(ws);
    const vdw = try allocator.alloc(f64, pts.items.len);
    defer allocator.free(vdw);
    @memset(ws, r_vdw * r_vdw);
    @memset(vdw, r_vdw);

    var an = try flow.analyze(allocator, pts.items, ws, 0.0, .{ .compute_persistence = false });
    defer an.deinit(allocator);
    try testing.expect(an.result.stats.acyclic);

    // Seed near the sealed end (R_bend, 1.5, 0) inside the tube.
    const seed_si = tetContainingPoint(pts.items, an.filtration.simplices, 0.0, .{ R_bend, 1.5, 0.0 }).?;

    var tr = try findTunnels(
        allocator,
        pts.items,
        ws,
        vdw,
        an.filtration.simplices,
        &.{seed_si},
        0.0,
        .{ .cost_model = .caver, .min_radius = 1.0 },
    );
    defer tr.deinit(allocator);

    const tun = tr.items[0].?;
    // Tube clearance ~ R_tube - r_vdw = 2.0 A.
    try testing.expectApproxEqAbs(@as(f64, R_tube - r_vdw), tun.bottleneck_radius, 0.25);
    // 150-degree bent tunnel must have curvature strictly > 1.2!
    try testing.expect(tun.curvature > 1.2);
    try testing.expect(tun.length > 20.0);

    // Setting min_radius above the tube clearance must block the tunnel cleanly (null).
    var blocked = try findTunnels(
        allocator,
        pts.items,
        ws,
        vdw,
        an.filtration.simplices,
        &.{seed_si},
        0.0,
        .{ .cost_model = .widest, .min_radius = 3.0 },
    );
    defer blocked.deinit(allocator);
    try testing.expect(blocked.items[0] == null);
}
