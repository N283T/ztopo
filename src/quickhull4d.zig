//! 4D Quickhull convex hull algorithm.
//!
//! Computes the convex hull of a set of points in 4D space using the
//! Quickhull algorithm (Barber, Dobkin & Huhdanpaa, 1996).
//!
//! Used by regular.zig to compute weighted Delaunay (regular) triangulations
//! via the paraboloid lift: (x,y,z) with weight w goes to (x,y,z,x²+y²+z²-w),
//! and the lower convex hull projects to the triangulation.
//!
//! Ported from zpocket. Every sign decision (is a point strictly above a
//! facet's hyperplane) is the exact sign of a 5-point orientation of the
//! input coordinates (`predicates.zig`); the floating-point distances are
//! only used to pick the furthest point. A point exactly on a hyperplane
//! counts as not above it, so points on the boundary of the current hull are
//! never added: the result is a triangulation of the boundary of the convex
//! hull whose vertices are hull vertices of the input, and coplanar facets
//! may be adjacent.

const std = @import("std");
const math = std.math;
const predicates = @import("predicates.zig");
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;

// ===== Types =====

pub const Vec4 = [4]f64;

const NO_INDEX: u32 = std.math.maxInt(u32);

pub const Facet = struct {
    /// Ordered so that orient4d(vertices..., x) > 0 exactly when x is
    /// strictly outside.
    vertices: [4]u32,
    /// Outward unit normal (approximate) and offset: dot(normal, x) + offset
    /// approximates the signed distance.
    normal: Vec4,
    offset: f64,
    neighbors: [4]u32,
    deleted: bool,
    /// Filter error bound per coordinate (see `predicates.Plane4`).
    err: Vec4 = .{ 0, 0, 0, 0 },
};

const HorizonRidge = struct {
    visible_facet: u32,
    ridge_pos: u8,
    neighbor_facet: u32,
    neighbor_ridge_pos: u8,
};

pub const HullResult = struct {
    facets: []Facet,
    allocator: Allocator,

    pub fn deinit(self: *HullResult) void {
        self.allocator.free(self.facets);
    }
};

// ===== Vec4 math =====

fn dot4(a: Vec4, b: Vec4) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

fn sub4(a: Vec4, b: Vec4) Vec4 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3] };
}

fn distToFacet(f: Facet, point: Vec4) f64 {
    return dot4(f.normal, point) + f.offset;
}

// ===== Hyperplanes =====

/// Facet through `v`, oriented by the vertex order: points x with
/// orient4d(v..., x) > 0 are outside.
fn makeFacet(points: []const Vec4, v: [4]u32) Facet {
    const plane = predicates.Plane4.init(points[v[0]], points[v[1]], points[v[2]], points[v[3]]);
    return .{
        .vertices = v,
        .normal = plane.normal,
        .offset = -dot4(plane.normal, points[v[0]]),
        .neighbors = .{ NO_INDEX, NO_INDEX, NO_INDEX, NO_INDEX },
        .deleted = false,
        .err = plane.err,
    };
}

/// Approximate signed distance of point `pi` above facet `f` if it is
/// exactly strictly above it, null otherwise.
inline fn above(f: Facet, points: []const Vec4, pi: u32) ?f64 {
    const plane: predicates.Plane4 = .{ .normal = f.normal, .err = f.err };
    const v0 = points[f.vertices[0]];
    const r = plane.eval(v0, points[pi]);
    if (r.certain) return if (r.dist > 0.0) r.dist else null;
    const s = predicates.orient4dExact(v0, points[f.vertices[1]], points[f.vertices[2]], points[f.vertices[3]], points[pi]);
    return if (s > 0) r.dist else null;
}

/// Approximate signed distance used for the furthest-point heuristic.
inline fn facetDist(f: Facet, points: []const Vec4, pi: u32) f64 {
    return dot4(f.normal, sub4(points[pi], points[f.vertices[0]]));
}

// ===== Initial simplex =====

/// Find 5 affinely independent points to form a non-degenerate 4-simplex.
pub fn findInitialSimplex(points: []const Vec4) ![5]u32 {
    const n = points.len;
    if (n < 5) return error.InsufficientPoints;

    // v0, v1: pair with maximum distance among axis extremes
    var min_idx: [4]u32 = .{ 0, 0, 0, 0 };
    var max_idx: [4]u32 = .{ 0, 0, 0, 0 };

    for (0..n) |i| {
        const idx: u32 = @intCast(i);
        inline for (0..4) |d| {
            if (points[i][d] < points[min_idx[d]][d]) min_idx[d] = idx;
            if (points[i][d] > points[max_idx[d]][d]) max_idx[d] = idx;
        }
    }

    var best_dist: f64 = -1.0;
    var v0: u32 = 0;
    var v1: u32 = 1;

    const cands = min_idx ++ max_idx;
    for (cands, 0..) |ci, i| {
        for (cands[i + 1 ..]) |cj| {
            if (ci == cj) continue;
            const d = sub4(points[ci], points[cj]);
            const d2 = dot4(d, d);
            if (d2 > best_dist) {
                best_dist = d2;
                v0 = ci;
                v1 = cj;
            }
        }
    }

    if (best_dist <= 0.0) return error.DegenerateInput;

    // v2: furthest from line v0-v1
    const line_dir = sub4(points[v1], points[v0]);
    const line_len_sq = dot4(line_dir, line_dir);
    var v2: u32 = 0;
    var max_d2: f64 = -1.0;

    for (0..n) |i| {
        const idx: u32 = @intCast(i);
        if (idx == v0 or idx == v1) continue;
        const w = sub4(points[i], points[v0]);
        const proj = dot4(w, line_dir) / line_len_sq;
        const residual = Vec4{
            w[0] - proj * line_dir[0],
            w[1] - proj * line_dir[1],
            w[2] - proj * line_dir[2],
            w[3] - proj * line_dir[3],
        };
        const d2 = dot4(residual, residual);
        if (d2 > max_d2) {
            max_d2 = d2;
            v2 = idx;
        }
    }

    if (!(max_d2 > 0.0)) return error.DegenerateInput;

    // v3: furthest from 2-plane spanned by (v0,v1,v2)
    // Gram-Schmidt to get orthonormal basis of plane
    const e1 = sub4(points[v1], points[v0]);
    const e2_raw = sub4(points[v2], points[v0]);
    const e1_len_sq = dot4(e1, e1);
    const proj_21 = dot4(e2_raw, e1) / e1_len_sq;
    const e2 = Vec4{
        e2_raw[0] - proj_21 * e1[0],
        e2_raw[1] - proj_21 * e1[1],
        e2_raw[2] - proj_21 * e1[2],
        e2_raw[3] - proj_21 * e1[3],
    };
    const e2_len_sq = dot4(e2, e2);

    var v3: u32 = 0;
    max_d2 = -1.0;

    for (0..n) |i| {
        const idx: u32 = @intCast(i);
        if (idx == v0 or idx == v1 or idx == v2) continue;
        const w = sub4(points[i], points[v0]);
        const p1 = dot4(w, e1) / e1_len_sq;
        const p2 = dot4(w, e2) / e2_len_sq;
        const residual = Vec4{
            w[0] - p1 * e1[0] - p2 * e2[0],
            w[1] - p1 * e1[1] - p2 * e2[1],
            w[2] - p1 * e1[2] - p2 * e2[2],
            w[3] - p1 * e1[3] - p2 * e2[3],
        };
        const d2 = dot4(residual, residual);
        if (d2 > max_d2) {
            max_d2 = d2;
            v3 = idx;
        }
    }

    if (!(max_d2 > 0.0)) return error.DegenerateInput;

    // v4: furthest from the hyperplane of (v0,v1,v2,v3), then any point off
    // it by the exact test if rounding picked one on it.
    const plane = predicates.Plane4.init(points[v0], points[v1], points[v2], points[v3]);

    var v4: u32 = NO_INDEX;
    var max_abs: f64 = -1.0;

    for (0..n) |i| {
        const idx: u32 = @intCast(i);
        if (idx == v0 or idx == v1 or idx == v2 or idx == v3) continue;
        const d = @abs(plane.eval(points[v0], points[i]).dist);
        if (d > max_abs) {
            max_abs = d;
            v4 = idx;
        }
    }

    const side = struct {
        fn f(p: []const Vec4, pl: predicates.Plane4, s: [4]u32, x: u32) i8 {
            return pl.side(p[s[0]], p[s[1]], p[s[2]], p[s[3]], p[x]);
        }
    }.f;
    const base = [4]u32{ v0, v1, v2, v3 };
    if (side(points, plane, base, v4) == 0) {
        v4 = NO_INDEX;
        for (0..n) |i| {
            const idx: u32 = @intCast(i);
            if (idx == v0 or idx == v1 or idx == v2 or idx == v3) continue;
            if (side(points, plane, base, idx) != 0) {
                v4 = idx;
                break;
            }
        }
        if (v4 == NO_INDEX) return error.DegenerateInput;
    }

    return .{ v0, v1, v2, v3, v4 };
}

// ===== Ridge utilities =====

/// Find which ridge position in facet fi corresponds to the shared ridge with fj.
/// Ridge i = all vertices except vertices[i].
fn findSharedRidge(facets: []const Facet, fi: u32, fj: u32) ?u8 {
    const fv = facets[fi].vertices;
    const ov = facets[fj].vertices;
    for (0..4) |i| {
        var shared: u8 = 0;
        for (0..4) |j| {
            if (j == i) continue;
            for (0..4) |k| {
                if (fv[j] == ov[k]) {
                    shared += 1;
                    break;
                }
            }
        }
        if (shared == 3) return @intCast(i);
    }
    return null;
}

fn hasNeighbor(f: Facet, other: u32) bool {
    for (f.neighbors) |ni| {
        if (ni == other) return true;
    }
    return false;
}

// ===== Outside sets =====

/// Per-facet bookkeeping kept alongside `Facet` (same index).
const FacetAux = struct {
    /// First point of this facet's outside list, linked through `next_point`.
    head: u32 = NO_INDEX,
    /// Furthest outside point (ties: lowest index) and its distance.
    best: u32 = NO_INDEX,
    best_dist: f64 = 0.0,
    /// Scratch flag for the visibility search; false between iterations.
    visited: bool = false,
};

fn pushOutside(aux: []FacetAux, point_facet: []u32, next_point: []u32, fi: u32, pi: u32, d: f64) void {
    const a = &aux[fi];
    next_point[pi] = a.head;
    a.head = pi;
    point_facet[pi] = fi;
    if (a.best == NO_INDEX or d > a.best_dist or (d == a.best_dist and pi < a.best)) {
        a.best = pi;
        a.best_dist = d;
    }
}

/// Remove the furthest point of facet `fi` from its outside list and
/// recompute the furthest of the remaining ones.
fn removeFurthest(
    facets: []const Facet,
    aux: []FacetAux,
    points: []const Vec4,
    point_facet: []u32,
    next_point: []u32,
    fi: u32,
) void {
    const a = &aux[fi];
    const gone = a.best;
    var link: *u32 = &a.head;
    a.best = NO_INDEX;
    a.best_dist = 0.0;
    while (link.* != NO_INDEX) {
        const pi = link.*;
        if (pi == gone) {
            link.* = next_point[pi];
            next_point[pi] = NO_INDEX;
            point_facet[pi] = NO_INDEX;
            continue;
        }
        const d = facetDist(facets[fi], points, pi);
        if (a.best == NO_INDEX or d > a.best_dist or (d == a.best_dist and pi < a.best)) {
            a.best = pi;
            a.best_dist = d;
        }
        link = &next_point[pi];
    }
}

/// Binary max-heap ordered by distance, then by lowest point index.
const ApexHeap = struct {
    const Entry = struct { dist: f64, point: u32, facet: u32 };

    items: ArrayList(Entry) = .empty,

    fn deinit(self: *ApexHeap, allocator: Allocator) void {
        self.items.deinit(allocator);
    }

    fn before(a: Entry, b: Entry) bool {
        return a.dist > b.dist or (a.dist == b.dist and a.point < b.point);
    }

    fn push(self: *ApexHeap, allocator: Allocator, e: Entry) !void {
        try self.items.append(allocator, e);
        const h = self.items.items;
        var i = h.len - 1;
        while (i > 0) {
            const parent = (i - 1) / 2;
            if (!before(e, h[parent])) break;
            h[i] = h[parent];
            i = parent;
        }
        h[i] = e;
    }

    fn pop(self: *ApexHeap) ?Entry {
        const h = self.items.items;
        if (h.len == 0) return null;
        const top = h[0];
        const last = h[h.len - 1];
        self.items.items.len -= 1;
        const len = h.len - 1;
        if (len > 0) {
            var i: usize = 0;
            while (true) {
                var child = 2 * i + 1;
                if (child >= len) break;
                if (child + 1 < len and before(h[child + 1], h[child])) child += 1;
                if (!before(h[child], last)) break;
                h[i] = h[child];
                i = child;
            }
            h[i] = last;
        }
        return top;
    }
};

/// Open-addressing map from an unordered vertex pair to a (facet, ridge)
/// slot, cleared in O(1) between cones by bumping a stamp.
const RidgeTable = struct {
    const Slot = struct { key: u64 = 0, stamp: u32 = 0, facet: u32 = 0, pos: u8 = 0 };

    slots: []Slot = &.{},
    stamp: u32 = 0,
    shift: u6 = 0,

    fn deinit(self: *RidgeTable, allocator: Allocator) void {
        allocator.free(self.slots);
    }

    /// Start a new cone that will insert at most `count` ridges.
    fn begin(self: *RidgeTable, allocator: Allocator, count: usize) !void {
        const want = @max(16, std.math.ceilPowerOfTwoAssert(usize, count * 2));
        if (want > self.slots.len) {
            const grown = try allocator.alloc(Slot, want);
            allocator.free(self.slots);
            self.slots = grown;
            @memset(self.slots, .{});
            self.stamp = 0;
            self.shift = @intCast(64 - @as(u32, math.log2_int(usize, want)));
        }
        self.stamp +%= 1;
        if (self.stamp == 0) {
            @memset(self.slots, .{});
            self.stamp = 1;
        }
    }

    fn getOrPut(self: *RidgeTable, a: u32, b: u32) struct { slot: *Slot, found: bool } {
        const lo = @min(a, b);
        const hi = @max(a, b);
        const key = (@as(u64, lo) << 32) | hi;
        const mask = self.slots.len - 1;
        var i: usize = @intCast((key *% 0x9e3779b97f4a7c15) >> self.shift);
        while (true) : (i = (i + 1) & mask) {
            const s = &self.slots[i];
            if (s.stamp != self.stamp) {
                s.stamp = self.stamp;
                s.key = key;
                return .{ .slot = s, .found = false };
            }
            if (s.key == key) return .{ .slot = s, .found = true };
        }
    }
};

// ===== Hull builder =====

pub fn buildHull(allocator: Allocator, points: []const Vec4) !HullResult {
    const n: u32 = @intCast(points.len);
    if (n < 5) return error.InsufficientPoints;

    // ---- Build initial 4-simplex ----
    const simplex = try findInitialSimplex(points);
    const orientation = predicates.orient4d(
        points[simplex[0]],
        points[simplex[1]],
        points[simplex[2]],
        points[simplex[3]],
        points[simplex[4]],
    );
    if (orientation == 0) return error.DegenerateInput;

    var facets: ArrayList(Facet) = .empty;
    defer facets.deinit(allocator);

    // 5 facets of the 4-simplex (face i = all vertices except simplex[i]).
    // Moving simplex[skip] to the end takes 4 - skip transpositions, so the
    // face in order sees it with sign orientation * (-1)^(4 - skip); it must
    // be negative (inside), otherwise two vertices are swapped.
    for (0..5) |skip| {
        var verts: [4]u32 = undefined;
        var vi: usize = 0;
        for (0..5) |j| {
            if (j == skip) continue;
            verts[vi] = simplex[j];
            vi += 1;
        }
        const opposite_sign = if ((4 - skip) % 2 == 0) orientation else -orientation;
        if (opposite_sign > 0) std.mem.swap(u32, &verts[0], &verts[1]);
        try facets.append(allocator, makeFacet(points, verts));
    }

    // Connect initial facet neighbors
    for (0..5) |i| {
        for (i + 1..5) |j| {
            const fi: u32 = @intCast(i);
            const fj: u32 = @intCast(j);
            if (findSharedRidge(facets.items, fi, fj)) |ri| {
                if (findSharedRidge(facets.items, fj, fi)) |rj| {
                    facets.items[fi].neighbors[ri] = fj;
                    facets.items[fj].neighbors[rj] = fi;
                }
            }
        }
    }

    // ---- Outside sets ----
    // Every point that is above some facet is kept in the outside list of
    // the facet it is furthest above. Lists are singly linked through
    // `next_point`; `point_facet[i]` is the owning facet or NO_INDEX.
    const point_facet = try allocator.alloc(u32, n);
    defer allocator.free(point_facet);
    @memset(point_facet, NO_INDEX);
    const next_point = try allocator.alloc(u32, n);
    defer allocator.free(next_point);
    @memset(next_point, NO_INDEX);

    var aux: ArrayList(FacetAux) = .empty;
    defer aux.deinit(allocator);
    try aux.appendNTimes(allocator, .{}, facets.items.len);

    // Max-heap of (distance, point) over the furthest point of each facet,
    // with lazy deletion: entries are validated when popped.
    var heap: ApexHeap = .{};
    defer heap.deinit(allocator);

    // Assign non-simplex points to their best (furthest) facet
    for (0..n) |pi| {
        var is_simplex = false;
        for (simplex) |si| {
            if (pi == si) {
                is_simplex = true;
                break;
            }
        }
        if (is_simplex) continue;

        var best_f: u32 = NO_INDEX;
        var best_d: f64 = -math.inf(f64);
        for (facets.items, 0..) |f, fi| {
            const d = above(f, points, @intCast(pi)) orelse continue;
            if (d > best_d) {
                best_d = d;
                best_f = @intCast(fi);
            }
        }
        if (best_f != NO_INDEX) {
            pushOutside(aux.items, point_facet, next_point, best_f, @intCast(pi), best_d);
        }
    }
    for (aux.items, 0..) |a, fi| {
        if (a.head != NO_INDEX) {
            try heap.push(allocator, .{ .dist = a.best_dist, .point = a.best, .facet = @intCast(fi) });
        }
    }

    // ---- Main Quickhull loop ----
    var visible_set = ArrayList(u32).empty;
    defer visible_set.deinit(allocator);
    var visit_stack = ArrayList(u32).empty;
    defer visit_stack.deinit(allocator);
    var horizon_buf = ArrayList(HorizonRidge).empty;
    defer horizon_buf.deinit(allocator);
    var new_facets_buf = ArrayList(u32).empty;
    defer new_facets_buf.deinit(allocator);
    var orphan_pts = ArrayList(u32).empty;
    defer orphan_pts.deinit(allocator);
    var ridge_table: RidgeTable = .{};
    defer ridge_table.deinit(allocator);

    // Slots of deleted facets, reused for new facets. A slot is only recycled
    // while every neighbor link is known to be mutual, so that no live facet
    // can still point at it; `links_clean` is cleared for good the first time
    // a degenerate configuration breaks that, and deleted facets then simply
    // stay in place as tombstones.
    var free_slots = ArrayList(u32).empty;
    defer free_slots.deinit(allocator);
    var links_clean = true;

    while (heap.pop()) |top| {
        // The next apex is the outside point furthest above its facet over
        // all facets (ties: lowest point index). Stale heap entries are
        // skipped: the facet was deleted, recycled, or its furthest point
        // has changed.
        const apex = top.point;
        const start_facet = top.facet;
        if (point_facet[apex] != start_facet) continue;
        if (aux.items[start_facet].best != apex or aux.items[start_facet].best_dist != top.dist) continue;

        // DFS: find all visible facets from apex
        visible_set.clearRetainingCapacity();
        visit_stack.clearRetainingCapacity();

        aux.items[start_facet].visited = true;
        try visit_stack.append(allocator, start_facet);

        while (visit_stack.items.len > 0) {
            const fi = visit_stack.pop().?;
            try visible_set.append(allocator, fi);

            for (facets.items[fi].neighbors) |ni| {
                if (ni == NO_INDEX or ni >= facets.items.len) continue;
                if (aux.items[ni].visited or facets.items[ni].deleted) continue;
                if (above(facets.items[ni], points, apex) != null) {
                    aux.items[ni].visited = true;
                    try visit_stack.append(allocator, ni);
                }
            }
        }

        // Find horizon ridges
        horizon_buf.clearRetainingCapacity();
        for (visible_set.items) |vi| {
            for (0..4) |ri| {
                const ni = facets.items[vi].neighbors[ri];
                if (ni == NO_INDEX or ni >= facets.items.len) continue;
                if (facets.items[ni].deleted) continue;
                if (!aux.items[ni].visited) {
                    // ni is NOT visible -> this is a horizon ridge
                    var nb_ridge: u8 = 0;
                    for (0..4) |nri| {
                        if (facets.items[ni].neighbors[nri] == vi) {
                            nb_ridge = @intCast(nri);
                            break;
                        }
                    }
                    try horizon_buf.append(allocator, .{
                        .visible_facet = vi,
                        .ridge_pos = @intCast(ri),
                        .neighbor_facet = ni,
                        .neighbor_ridge_pos = nb_ridge,
                    });
                }
            }
        }

        if (horizon_buf.items.len < 4) {
            // Degenerate case: cannot build cone, skip this point.
            // Drop it from its outside list and requeue the facet.
            for (visible_set.items) |vi| aux.items[vi].visited = false;
            removeFurthest(facets.items, aux.items, points, point_facet, next_point, start_facet);
            const a = aux.items[start_facet];
            if (a.head != NO_INDEX) {
                try heap.push(allocator, .{ .dist = a.best_dist, .point = a.best, .facet = start_facet });
            }
            continue;
        }

        // Collect orphaned outside points from visible facets
        orphan_pts.clearRetainingCapacity();
        for (visible_set.items) |vi| {
            var pi = aux.items[vi].head;
            while (pi != NO_INDEX) {
                const next = next_point[pi];
                point_facet[pi] = NO_INDEX;
                next_point[pi] = NO_INDEX;
                if (pi != apex) try orphan_pts.append(allocator, pi);
                pi = next;
            }
            aux.items[vi].head = NO_INDEX;
            aux.items[vi].best = NO_INDEX;
        }

        // Build cone: one new facet per horizon ridge
        new_facets_buf.clearRetainingCapacity();
        for (horizon_buf.items) |hr| {
            const vf = facets.items[hr.visible_facet].vertices;
            var ridge_verts: [3]u32 = undefined;
            var rvi: usize = 0;
            for (0..4) |k| {
                if (k == hr.ridge_pos) continue;
                ridge_verts[rvi] = vf[k];
                rvi += 1;
            }

            // The visible facet with its vertex at ridge_pos replaced by
            // the apex keeps the outward orientation (its old vertex is then
            // strictly inside). Moving the apex to the end takes
            // 3 - ridge_pos transpositions; an odd count is undone by
            // swapping the first two ridge vertices.
            if ((3 - hr.ridge_pos) % 2 == 1) std.mem.swap(u32, &ridge_verts[0], &ridge_verts[1]);
            const new_verts = [4]u32{ ridge_verts[0], ridge_verts[1], ridge_verts[2], apex };
            const new_facet = makeFacet(points, new_verts);
            var new_fi: u32 = undefined;
            if (free_slots.pop()) |slot| {
                new_fi = slot;
                facets.items[slot] = new_facet;
                aux.items[slot] = .{};
            } else {
                new_fi = @intCast(facets.items.len);
                try facets.append(allocator, new_facet);
                try aux.append(allocator, .{});
            }

            // Connect to horizon neighbor
            if (findSharedRidge(facets.items, new_fi, hr.neighbor_facet)) |rp| {
                const back = &facets.items[hr.neighbor_facet].neighbors[hr.neighbor_ridge_pos];
                // The neighbor's slot must still hold the visible facet;
                // otherwise two horizon ridges share it and a link is lost.
                if (back.* != hr.visible_facet) links_clean = false;
                facets.items[new_fi].neighbors[rp] = hr.neighbor_facet;
                back.* = new_fi;
            } else {
                links_clean = false;
            }

            try new_facets_buf.append(allocator, new_fi);
        }

        // Connect new facets to each other. Two cone facets meet in a ridge
        // that contains the apex, so the two other ridge vertices identify it.
        try ridge_table.begin(allocator, new_facets_buf.items.len * 3);
        for (new_facets_buf.items) |fi| {
            const v = facets.items[fi].vertices;
            // New facets are (r0, r1, r2, apex); ridge i omits vertex i.
            inline for (.{ [2]u8{ 1, 2 }, [2]u8{ 0, 2 }, [2]u8{ 0, 1 } }, 0..) |pair, ri| {
                const entry = ridge_table.getOrPut(v[pair[0]], v[pair[1]]);
                if (!entry.found) {
                    entry.slot.facet = fi;
                    entry.slot.pos = ri;
                } else {
                    const fj = entry.slot.facet;
                    const rj = entry.slot.pos;
                    if (facets.items[fj].neighbors[rj] != NO_INDEX) {
                        // Ridge already paired (non-manifold cone): start a
                        // new pair, like the first-come pairwise matching did.
                        entry.slot.facet = fi;
                        entry.slot.pos = ri;
                    } else if (!hasNeighbor(facets.items[fi], fj)) {
                        facets.items[fi].neighbors[ri] = fj;
                        facets.items[fj].neighbors[rj] = fi;
                    }
                }
            }
        }

        // Mark visible facets as deleted
        for (visible_set.items) |vi| {
            facets.items[vi].deleted = true;
            aux.items[vi].visited = false;
        }
        if (links_clean) try free_slots.appendSlice(allocator, visible_set.items);

        // Redistribute orphaned points to new facets
        for (orphan_pts.items) |pi| {
            var best_f: u32 = NO_INDEX;
            var best_d: f64 = -math.inf(f64);
            for (new_facets_buf.items) |fi| {
                const d = above(facets.items[fi], points, pi) orelse continue;
                if (d > best_d) {
                    best_d = d;
                    best_f = fi;
                }
            }
            if (best_f != NO_INDEX) {
                pushOutside(aux.items, point_facet, next_point, best_f, pi, best_d);
            }
        }
        for (new_facets_buf.items) |fi| {
            const a = aux.items[fi];
            if (a.head != NO_INDEX) {
                try heap.push(allocator, .{ .dist = a.best_dist, .point = a.best, .facet = fi });
            }
        }
    }

    // ---- Collect non-deleted facets ----
    var live: usize = 0;
    for (facets.items) |f| {
        if (!f.deleted) live += 1;
    }
    const result = try allocator.alloc(Facet, live);
    live = 0;
    for (facets.items) |f| {
        if (!f.deleted) {
            result[live] = f;
            live += 1;
        }
    }

    return .{
        .facets = result,
        .allocator = allocator,
    };
}

// ===== Tests =====

test "dot4: known values" {
    const a = Vec4{ 1.0, 2.0, 3.0, 4.0 };
    const b = Vec4{ 5.0, 6.0, 7.0, 8.0 };
    try std.testing.expectApproxEqAbs(@as(f64, 70.0), dot4(a, b), 1e-12);
}

test "makeFacet: normal orthogonal to edges" {
    const pts = [_]Vec4{
        .{ 0, 0, 0, 0 },
        .{ 1, 0, 0, 0 },
        .{ 0, 1, 0, 0 },
        .{ 0, 0, 1, 0 },
        .{ 0, 0, 0, 1 },
    };
    const f = makeFacet(&pts, .{ 0, 1, 2, 3 });

    const e1 = sub4(pts[1], pts[0]);
    const e2 = sub4(pts[2], pts[0]);
    const e3 = sub4(pts[3], pts[0]);

    try std.testing.expectApproxEqAbs(@as(f64, 0.0), dot4(f.normal, e1), 1e-10);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), dot4(f.normal, e2), 1e-10);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), dot4(f.normal, e3), 1e-10);
}

test "makeFacet: vertex order sets the outside" {
    const pts = [_]Vec4{
        .{ 0, 0, 0, 0 },
        .{ 1, 0, 0, 0 },
        .{ 0, 1, 0, 0 },
        .{ 0, 0, 1, 0 },
        .{ 0, 0, 0, 1 },
        .{ 0.2, 0.2, 0.2, -0.2 },
    };
    // orient4d(e0, e1, e2, e3, e4) = +1: point 4 is outside.
    const f = makeFacet(&pts, .{ 0, 1, 2, 3 });
    try std.testing.expect(f.normal[3] > 0.0);
    try std.testing.expect(above(f, &pts, 4) != null);
    try std.testing.expect(above(f, &pts, 5) == null);
    try std.testing.expect(above(f, &pts, 0) == null);
    const g = makeFacet(&pts, .{ 1, 0, 2, 3 });
    try std.testing.expect(above(g, &pts, 4) == null);
    try std.testing.expect(above(g, &pts, 5) != null);
}

test "initial simplex: all distinct" {
    const pts = [_]Vec4{
        .{ 1, 1, 1, -0.5 },
        .{ 1, -1, -1, -0.5 },
        .{ -1, 1, -1, -0.5 },
        .{ -1, -1, 1, -0.5 },
        .{ 0, 0, 0, 1.5 },
        .{ 0.1, 0.1, 0.1, 0.0 },
    };
    const simplex = try findInitialSimplex(&pts);
    for (0..5) |i| {
        for (i + 1..5) |j| {
            try std.testing.expect(simplex[i] != simplex[j]);
        }
    }
}

test "buildHull: 4-simplex has 5 facets" {
    const allocator = std.testing.allocator;
    const pts = [_]Vec4{
        .{ 0, 0, 0, 0 },
        .{ 1, 0, 0, 0 },
        .{ 0, 1, 0, 0 },
        .{ 0, 0, 1, 0 },
        .{ 0, 0, 0, 1 },
    };
    var result = try buildHull(allocator, &pts);
    defer result.deinit();
    try std.testing.expectEqual(@as(usize, 5), result.facets.len);
}

test "buildHull: 6 points" {
    const allocator = std.testing.allocator;
    const pts = [_]Vec4{
        .{ 0, 0, 0, 0 },
        .{ 10, 0, 0, 0 },
        .{ 0, 10, 0, 0 },
        .{ 0, 0, 10, 0 },
        .{ 0, 0, 0, 10 },
        .{ 2, 2, 2, 2 }, // interior
    };
    var result = try buildHull(allocator, &pts);
    defer result.deinit();
    // 5 hull vertices, interior point absorbed -> still 5 facets
    try std.testing.expectEqual(@as(usize, 5), result.facets.len);
}

test "buildHull: all points on or inside hull" {
    const allocator = std.testing.allocator;
    var pts: [20]Vec4 = undefined;
    var seed: u64 = 0xdeadbeef;

    for (0..20) |i| {
        for (0..4) |d| {
            seed = seed *% 6364136223846793005 +% 1442695040888963407;
            pts[i][d] = @as(f64, @floatFromInt(seed >> 11)) / @as(f64, 1 << 53) * 10.0;
        }
    }

    var result = try buildHull(allocator, &pts);
    defer result.deinit();

    // Every point should be on or inside every facet (dist <= tolerance)
    for (pts) |p| {
        for (result.facets) |f| {
            const d = distToFacet(f, p);
            try std.testing.expect(d < 1e-6);
        }
    }
}

test "buildHull: 4D cross-polytope" {
    const allocator = std.testing.allocator;
    // 8 vertices of 4D cross-polytope (hyperoctahedron)
    const pts = [_]Vec4{
        .{ 1, 0, 0, 0 },
        .{ -1, 0, 0, 0 },
        .{ 0, 1, 0, 0 },
        .{ 0, -1, 0, 0 },
        .{ 0, 0, 1, 0 },
        .{ 0, 0, -1, 0 },
        .{ 0, 0, 0, 1 },
        .{ 0, 0, 0, -1 },
    };
    var result = try buildHull(allocator, &pts);
    defer result.deinit();

    // 4D cross-polytope has 16 tetrahedral facets
    try std.testing.expectEqual(@as(usize, 16), result.facets.len);
}

/// Every point is exactly on or below every facet, and neighbor links are
/// mutual.
fn expectValidHull(pts: []const Vec4, hull: HullResult) !void {
    for (hull.facets) |f| {
        for (0..pts.len) |pi| {
            try std.testing.expect(above(f, pts, @intCast(pi)) == null);
        }
    }
    // Neighbor indices refer to the internal facet array, so check the
    // combinatorics instead: every ridge is shared by exactly two facets.
    var ridges: std.AutoHashMapUnmanaged([3]u32, u32) = .empty;
    defer ridges.deinit(std.testing.allocator);
    for (hull.facets) |f| {
        for (0..4) |skip| {
            var key: [3]u32 = undefined;
            var k: usize = 0;
            for (0..4) |j| {
                if (j == skip) continue;
                key[k] = f.vertices[j];
                k += 1;
            }
            std.mem.sort(u32, &key, {}, std.sort.asc(u32));
            const gop = try ridges.getOrPut(std.testing.allocator, key);
            if (!gop.found_existing) gop.value_ptr.* = 0;
            gop.value_ptr.* += 1;
        }
    }
    var it = ridges.valueIterator();
    while (it.next()) |c| try std.testing.expectEqual(@as(u32, 2), c.*);
}

test "buildHull: 4D grid is the tesseract boundary, exactly" {
    const allocator = std.testing.allocator;
    var pts: [81]Vec4 = undefined;
    for (&pts, 0..) |*p, i| {
        p.* = .{
            @floatFromInt(i % 3),
            @floatFromInt((i / 3) % 3),
            @floatFromInt((i / 9) % 3),
            @floatFromInt(i / 27),
        };
    }
    var result = try buildHull(allocator, &pts);
    defer result.deinit();
    try expectValidHull(&pts, result);
    // Only the 16 corners are vertices.
    var is_vertex: [81]bool = @splat(false);
    for (result.facets) |f| {
        for (f.vertices) |v| is_vertex[v] = true;
    }
    for (pts, is_vertex) |p, v| {
        var corner = true;
        for (p) |x| corner = corner and x != 1.0;
        try std.testing.expectEqual(corner, v);
    }
}

test "buildHull: random points give a closed hull" {
    const allocator = std.testing.allocator;
    var pts: [500]Vec4 = undefined;
    var seed: u64 = 12345;
    for (&pts) |*p| {
        for (0..4) |d| {
            seed = seed *% 6364136223846793005 +% 1442695040888963407;
            p[d] = @as(f64, @floatFromInt(seed >> 11)) / @as(f64, 1 << 53);
        }
    }
    var result = try buildHull(allocator, &pts);
    defer result.deinit();
    try expectValidHull(&pts, result);
}
