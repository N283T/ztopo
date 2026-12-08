//! Incremental regular triangulation: the lower hull of the lifted points,
//! built by inserting the points one at a time in a spatially sorted order.
//!
//! This is the fast path of `regular.triangulate`; `quickhull4d` stays the
//! reference and the fallback. The structure is the boundary of the convex
//! hull of the lifted points plus one point at infinity straight up (CGAL's
//! "infinite vertex"): finite facets are the lower facets (the tetrahedra),
//! infinite facets join a triangle of the boundary of the xyz convex hull to
//! the point at infinity. Inserting a point is the same step as in
//! Quickhull: find the facets it is strictly above, replace them by the cone
//! from the point over their horizon. A point that is above no facet is
//! inside the current hull and stays inside, so it is never a vertex.
//!
//! The visible region is found by walking to the tetrahedron that contains
//! the point (orient3d) and searching outward from there with the same
//! exact "strictly above" test as `quickhull4d` (a filter on a cached facet
//! plane, then the exact orient4d). The point order is a biased randomized
//! insertion order (BRIO): random rounds of doubling size, each sorted
//! along a Hilbert curve, so the walks are short.
//!
//! Ties are not handled here: the first exact zero of a decision predicate
//! (a point on a facet's hyperplane), or a ridge that is not strictly
//! convex when it is made, makes `build` return null and the caller falls
//! back to Quickhull. Without ties the strictly convex simplicial hull is
//! unique, so the tetrahedra are exactly the ones Quickhull finds; see
//! `build`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const predicates = @import("predicates.zig");

pub const Vec4 = [4]f64;
const Vec3 = [3]f64;

const none: u32 = std.math.maxInt(u32);

/// A facet of the hull: four vertices (one of them may be the point at
/// infinity, index `n`) ordered so that `side(x) > 0` exactly when x is
/// strictly outside. The filter data of a finite facet shares its cache
/// line with the vertices; the neighbors live in a separate array.
const Facet = extern struct {
    /// Unnormalized normal and filter coefficient from
    /// `predicates.Plane4.normalWithBound`: the sign of
    /// `dot(normal, x - v0)` is certain when it exceeds `err * |x - v0|_1`.
    /// Zero for infinite facets.
    normal: [4]f64 align(64),
    err: f64,
    verts: [4]u32,
    /// Insertion stamp of the last visibility test (see `findVisible`).
    mark: u32,
    _pad: u32 = 0,
};

/// The neighbor across the ridge opposite each vertex, packed as
/// `facet << 2 | position of that ridge in the neighbor`.
const Links = [4]u32;

/// Facet ids must fit in 30 bits for the packing above. Points are limited
/// to 2^26, but a 4-polytope can have quadratically many facets, so
/// `newFacet` gives up (the caller falls back to Quickhull) at this count.
const max_facets: u32 = 1 << 30;

const Abort = error{Tie};

const Builder = struct {
    allocator: Allocator,
    lifted: []const Vec4,
    /// Index of the point at infinity.
    inf: u32,
    facets: std.ArrayList(Facet) = .empty,
    links: std.ArrayList(Links) = .empty,
    free: std.ArrayList(u32) = .empty,
    stack: std.ArrayList(u32) = .empty,
    visible: std.ArrayList(u32) = .empty,
    horizon: std.ArrayList(Horizon) = .empty,
    edges: EdgeTable = .{},
    /// The cone facets of the current insertion, in horizon order.
    fresh: std.ArrayList(u32) = .empty,
    /// Cone ridges to certify, as (packed side, packed other side).
    pairs: std.ArrayList([2]u32) = .empty,
    /// Some live finite facet near the last insertion, where walks start.
    hint: u32 = 0,
    stamp: u32 = 0,
    /// `max_facets`, lowered only by tests.
    facet_limit: u32 = max_facets,

    const Horizon = struct { facet: u32, pos: u8, nbr: u32 };

    fn deinit(b: *Builder) void {
        b.facets.deinit(b.allocator);
        b.links.deinit(b.allocator);
        b.free.deinit(b.allocator);
        b.stack.deinit(b.allocator);
        b.visible.deinit(b.allocator);
        b.horizon.deinit(b.allocator);
        b.edges.deinit(b.allocator);
        b.fresh.deinit(b.allocator);
        b.pairs.deinit(b.allocator);
    }

    fn xyz(b: *const Builder, i: u32) Vec3 {
        const l = b.lifted[i];
        return .{ l[0], l[1], l[2] };
    }

    /// The filtered sign of the orientation of finite facet `f` against
    /// the lifted point `x`: 1 or -1 when certain, 0 when the filter cannot
    /// decide or the facet is infinite.
    inline fn filter(b: *const Builder, f: *const Facet, x: Vec4) i8 {
        const v = f.verts;
        if (v[0] == b.inf or v[1] == b.inf or v[2] == b.inf or v[3] == b.inf) return 0;
        const a = b.lifted[v[0]];
        const d = Vec4{ x[0] - a[0], x[1] - a[1], x[2] - a[2], x[3] - a[3] };
        const n = f.normal;
        const dist = n[0] * d[0] + n[1] * d[1] + n[2] * d[2] + n[3] * d[3];
        const bound = f.err * (@abs(d[0]) + @abs(d[1]) + @abs(d[2]) + @abs(d[3])) + 0x1p-1000;
        return @as(i8, @intFromBool(dist > bound)) - @intFromBool(dist < -bound);
    }

    /// Exact sign of the orientation of facet `f` against point `p`:
    /// positive when p is strictly outside.
    fn side(b: *const Builder, f: *const Facet, p: u32) i8 {
        const q = b.filter(f, b.lifted[p]);
        if (q != 0) return q;
        const v = f.verts;
        if (b.isFinite(v)) {
            return predicates.orient4dExact(b.lifted[v[0]], b.lifted[v[1]], b.lifted[v[2]], b.lifted[v[3]], b.lifted[p]);
        }
        return b.sideInfinite(v, p);
    }

    fn sideInfinite(b: *const Builder, v: [4]u32, p: u32) i8 {
        const k: u8 = if (v[0] == b.inf) 0 else if (v[1] == b.inf) 1 else if (v[2] == b.inf) 2 else 3;
        // orient4d with the point at infinity (0, 0, 0, M) in row k: for
        // large M its sign is (-1)^k times orient3d of the other rows.
        var o: [3]u32 = undefined;
        var j: usize = 0;
        for (v, 0..) |x, i| {
            if (i == k) continue;
            o[j] = x;
            j += 1;
        }
        const s = predicates.orient3d(b.xyz(o[0]), b.xyz(o[1]), b.xyz(o[2]), b.xyz(p));
        return if (k % 2 == 0) s else -s;
    }

    /// Whether `p` lies on the vertical hyperplane of the infinite facet
    /// `f` only because it is straight below one of f's vertices (the same
    /// xyz, a strictly lower lift). That vertex stops being one, and f is
    /// replaced like a visible facet: the cone facet that takes its place
    /// has the same hyperplane with p instead of the vertex. Any other zero
    /// is a tie.
    fn buriesVertex(b: *const Builder, f: *const Facet, p: u32) bool {
        if (b.isFinite(f.verts)) return false;
        const x = b.lifted[p];
        for (f.verts) |v| {
            if (v == b.inf) continue;
            const y = b.lifted[v];
            if (y[0] == x[0] and y[1] == x[1] and y[2] == x[2] and y[3] > x[3]) return true;
        }
        return false;
    }

    fn isFinite(b: *const Builder, v: [4]u32) bool {
        return v[0] != b.inf and v[1] != b.inf and v[2] != b.inf and v[3] != b.inf;
    }

    fn newFacet(b: *Builder, v: [4]u32) (Abort || Allocator.Error)!u32 {
        var f: Facet = .{ .normal = @splat(0), .err = 0, .verts = v, .mark = 0 };
        if (b.isFinite(v)) {
            const plane = predicates.Plane4.normalWithBound(b.lifted[v[0]], b.lifted[v[1]], b.lifted[v[2]], b.lifted[v[3]]);
            f.normal = plane.normal;
            f.err = plane.err;
        }
        if (b.free.pop()) |slot| {
            b.facets.items[slot] = f;
            return slot;
        }
        if (b.facets.items.len >= b.facet_limit) return error.Tie;
        try b.facets.append(b.allocator, f);
        try b.links.append(b.allocator, undefined);
        return @intCast(b.facets.items.len - 1);
    }

    /// The hull of a tetrahedron and the point at infinity: one finite and
    /// four infinite facets.
    fn start(b: *Builder, tet: [4]u32) (Abort || Allocator.Error)!void {
        const simplex = [5]u32{ tet[0], tet[1], tet[2], tet[3], b.inf };
        // orient4d(a, b, c, d, inf) has the sign of orient3d(a, b, c, d).
        const orientation = predicates.orient3d(b.xyz(tet[0]), b.xyz(tet[1]), b.xyz(tet[2]), b.xyz(tet[3]));
        std.debug.assert(orientation != 0);
        var ids: [5]u32 = undefined;
        for (0..5) |skip| {
            var v: [4]u32 = undefined;
            var j: usize = 0;
            for (0..5) |i| {
                if (i == skip) continue;
                v[j] = simplex[i];
                j += 1;
            }
            // As in quickhull4d: the omitted vertex must be inside.
            const opposite = if ((4 - skip) % 2 == 0) orientation else -orientation;
            if (opposite > 0) std.mem.swap(u32, &v[0], &v[1]);
            ids[skip] = try b.newFacet(v);
        }
        for (0..5) |i| {
            for (0..5) |j| {
                if (i == j) continue;
                // Facets i and j share everything but simplex[i] and
                // simplex[j]; in facet i that ridge omits simplex[j].
                const pi = std.mem.indexOfScalar(u32, &b.facets.items[ids[i]].verts, simplex[j]).?;
                const pj = std.mem.indexOfScalar(u32, &b.facets.items[ids[j]].verts, simplex[i]).?;
                b.links.items[ids[i]][pi] = ids[j] << 2 | @as(u32, @intCast(pj));
            }
        }
        b.hint = ids[4];
    }

    /// A facet that `p` is strictly above (outside of), or null when p is
    /// strictly inside the tetrahedron containing it in xyz: its lift is
    /// then over the lower hull, so it is inside the hull for good.
    fn locate(b: *Builder, p: u32) Abort!?u32 {
        const q = b.xyz(p);
        var t = b.hint;
        var prev: u32 = none;
        var steps: usize = 0;
        walk: while (true) {
            steps += 1;
            if (steps > b.facets.items.len + 16) return error.Tie;
            const f = &b.facets.items[t];
            const v = f.verts;
            const links = b.links.items[t];
            // Finite facets have orient3d < 0; p is beyond the face
            // opposite vertex i when replacing that vertex flips it.
            const s = predicates.orient3dSwap(.{ b.xyz(v[0]), b.xyz(v[1]), b.xyz(v[2]), b.xyz(v[3]) }, q);
            for (0..4) |i| {
                const g = links[i] >> 2;
                if (s[i] <= 0 or g == prev) continue;
                if (!b.isFinite(b.facets.items[g].verts)) {
                    // Outside the xyz hull across a boundary triangle:
                    // its infinite facet sees p.
                    if (b.side(&b.facets.items[g], p) <= 0) return error.Tie;
                    return g;
                }
                prev = t;
                t = g;
                continue :walk;
            }
            // p is in the closed tetrahedron t.
            const sp = b.side(f, p);
            if (sp == 0) return error.Tie;
            return if (sp > 0) t else null;
        }
    }

    /// Insert point `p`: replace the facets it sees by the cone over their
    /// horizon. Returns false when p is hidden (above no facet).
    fn insert(b: *Builder, p: u32) (Abort || Allocator.Error)!bool {
        const first = (try b.locate(p)) orelse return false;
        try b.findVisible(p, first);
        try b.cone(p);
        return true;
    }

    /// The facets `p` sees, from one of them, into `visible`, and the
    /// ridges between them and the rest into `horizon`.
    fn findVisible(b: *Builder, p: u32, first: u32) (Abort || Allocator.Error)!void {
        b.stamp += 2;
        const not_visible = b.stamp;
        const visible = b.stamp + 1;
        b.stack.clearRetainingCapacity();
        b.visible.clearRetainingCapacity();
        b.horizon.clearRetainingCapacity();
        b.facets.items[first].mark = visible;
        try b.stack.append(b.allocator, first);
        const x = b.lifted[p];
        while (b.stack.pop()) |f| {
            try b.visible.append(b.allocator, f);
            try b.stack.ensureUnusedCapacity(b.allocator, 4);
            try b.horizon.ensureUnusedCapacity(b.allocator, 4);
            const links = b.links.items[f];
            // Filter all four neighbors first: independent loads and
            // arithmetic, then the branches.
            var quick: [4]i8 = undefined;
            inline for (0..4) |i| quick[i] = b.filter(&b.facets.items[links[i] >> 2], x);
            for (0..4) |i| {
                const packed_nbr = links[i];
                const g = &b.facets.items[packed_nbr >> 2];
                if (g.mark == visible) continue;
                if (g.mark != not_visible) {
                    var s = if (quick[i] != 0) quick[i] else b.side(g, p);
                    if (s == 0) {
                        if (!b.buriesVertex(g, p)) return error.Tie;
                        s = 1;
                    }
                    if (s > 0) {
                        g.mark = visible;
                        b.stack.appendAssumeCapacity(packed_nbr >> 2);
                        continue;
                    }
                    g.mark = not_visible;
                }
                b.horizon.appendAssumeCapacity(.{ .facet = f, .pos = @intCast(i), .nbr = packed_nbr });
            }
        }
        if (b.horizon.items.len < 4) return error.Tie;
    }

    /// Replace the visible facets by the cone from `p` over the horizon.
    fn cone(b: *Builder, p: u32) (Abort || Allocator.Error)!void {

        // One new facet per horizon ridge: the visible facet with the vertex
        // opposite the ridge replaced by p keeps its orientation (see
        // quickhull4d); p goes last, which takes 3 - pos transpositions.
        try b.edges.begin(b.allocator, b.horizon.items.len * 3);
        var finite_new: u32 = none;
        try b.fresh.resize(b.allocator, b.horizon.items.len);
        for (b.horizon.items, b.fresh.items) |h, *fresh| {
            const v = b.facets.items[h.facet].verts;
            var r: [3]u32 = undefined;
            var j: usize = 0;
            for (0..4) |k| {
                if (k == h.pos) continue;
                r[j] = v[k];
                j += 1;
            }
            if ((3 - h.pos) % 2 == 1) std.mem.swap(u32, &r[0], &r[1]);
            const nf = try b.newFacet(.{ r[0], r[1], r[2], p });
            fresh.* = nf;
            const links = b.links.items;
            links[nf][3] = h.nbr;
            links[h.nbr >> 2][h.nbr & 3] = nf << 2 | 3;
            if (b.isFinite(r ++ [1]u32{p})) finite_new = nf;
            // The ridge opposite r[j] is (e, p) for an edge e of the
            // horizon triangle r; with the facets consistently oriented, the
            // cone facet on its other side has e in the opposite direction.
            // Ridge j's edge, directed: r1 -> r2, r2 -> r0, r0 -> r1.
            inline for (0..3) |jj| {
                if (!b.edges.put(r[(jj + 1) % 3], r[(jj + 2) % 3], nf << 2 | @as(u32, jj))) return error.Tie;
            }
        }
        b.pairs.clearRetainingCapacity();
        try b.pairs.ensureTotalCapacity(b.allocator, 3 * b.fresh.items.len);
        const links = b.links.items;
        for (b.fresh.items) |nf| {
            const r = b.facets.items[nf].verts;
            inline for (0..3) |jj| {
                const other = b.edges.get(r[(jj + 2) % 3], r[(jj + 1) % 3]) orelse return error.Tie;
                const here: u32 = nf << 2 | @as(u32, jj);
                links[nf][jj] = other;
                // Each ridge is certified once, from the side with the
                // smaller packed index.
                b.pairs.items.ptr[b.pairs.items.len] = .{ here, other };
                b.pairs.items.len += @intFromBool(here < other);
            }
        }
        for (b.pairs.items) |pair| try b.certify(pair[0] >> 2, b.facets.items[pair[1] >> 2].verts[pair[1] & 3]);
        for (b.visible.items) |f| b.facets.items[f].verts[0] = none;
        try b.free.appendSlice(b.allocator, b.visible.items);
        if (finite_new == none) return error.Tie;
        b.hint = finite_new;
    }

    /// Strict convexity at the ridge between two new cone facets: the
    /// vertex `opp` of one opposite the ridge is strictly inside the other,
    /// `f`. The other ridges of a cone are horizon ridges, where `p` was
    /// found strictly inside the old facet; so every ridge of the final hull
    /// is certified strictly convex once, when it is made.
    fn certify(b: *const Builder, f: u32, opp: u32) Abort!void {
        const facet = &b.facets.items[f];
        if (opp == b.inf) {
            // Against the point at infinity a finite facet is convex when
            // it is lower: orient4d(f, inf) has the sign of orient3d(f).
            if (!b.isFinite(facet.verts)) return error.Tie;
            const v = facet.verts;
            if (predicates.orient3d(b.xyz(v[0]), b.xyz(v[1]), b.xyz(v[2]), b.xyz(v[3])) >= 0) return error.Tie;
            return;
        }
        if (b.side(facet, opp) >= 0) return error.Tie;
    }
};

/// Map from a directed vertex pair to a packed (facet, ridge), cleared in
/// O(1) per cone by bumping a stamp.
const EdgeTable = struct {
    const Slot = struct { key: u64 = 0, stamp: u32 = 0, value: u32 = 0 };

    slots: []Slot = &.{},
    stamp: u32 = 0,
    shift: u6 = 0,

    fn deinit(self: *EdgeTable, allocator: Allocator) void {
        allocator.free(self.slots);
    }

    fn begin(self: *EdgeTable, allocator: Allocator, count: usize) Allocator.Error!void {
        const want = @max(64, std.math.ceilPowerOfTwoAssert(usize, count * 2));
        if (want > self.slots.len) {
            const grown = try allocator.alloc(Slot, want);
            allocator.free(self.slots);
            self.slots = grown;
            @memset(self.slots, .{});
            self.stamp = 0;
            self.shift = @intCast(64 - @as(u32, std.math.log2_int(usize, want)));
        }
        self.stamp +%= 1;
        if (self.stamp == 0) {
            @memset(self.slots, .{});
            self.stamp = 1;
        }
    }

    /// Insert the directed edge a -> b; false if it is already there.
    fn put(self: *EdgeTable, a: u32, b: u32, value: u32) bool {
        const key = (@as(u64, a) << 32) | b;
        const mask = self.slots.len - 1;
        var i: usize = @intCast((key *% 0x9e3779b97f4a7c15) >> self.shift);
        while (true) : (i = (i + 1) & mask) {
            const s = &self.slots[i];
            if (s.stamp != self.stamp) {
                s.* = .{ .key = key, .stamp = self.stamp, .value = value };
                return true;
            }
            if (s.key == key) return false;
        }
    }

    fn get(self: *const EdgeTable, a: u32, b: u32) ?u32 {
        const key = (@as(u64, a) << 32) | b;
        const mask = self.slots.len - 1;
        var i: usize = @intCast((key *% 0x9e3779b97f4a7c15) >> self.shift);
        while (true) : (i = (i + 1) & mask) {
            const s = &self.slots[i];
            if (s.stamp != self.stamp) return null;
            if (s.key == key) return s.value;
        }
    }
};

// ===== Insertion order =====

/// 3D Hilbert index of a point on a 2^bits grid (Skilling 2004).
fn hilbert(x: u32, y: u32, z: u32, comptime bits: u5) u32 {
    var c = [3]u32{ x, y, z };
    const m: u32 = 1 << (bits - 1);
    var q = m;
    while (q > 1) : (q >>= 1) {
        const p = q - 1;
        for (0..3) |i| {
            if (c[i] & q != 0) {
                c[0] ^= p;
            } else {
                const t = (c[0] ^ c[i]) & p;
                c[0] ^= t;
                c[i] ^= t;
            }
        }
    }
    c[1] ^= c[0];
    c[2] ^= c[1];
    var t: u32 = 0;
    q = m;
    while (q > 1) : (q >>= 1) {
        if (c[2] & q != 0) t ^= q - 1;
    }
    for (&c) |*v| v.* ^= t;
    var key: u32 = 0;
    var bit: u5 = bits;
    while (bit > 0) {
        bit -= 1;
        key = (key << 3) | ((c[0] >> bit) & 1) << 2 | ((c[1] >> bit) & 1) << 1 | ((c[2] >> bit) & 1);
    }
    return key;
}

/// Biased randomized insertion order: point i goes to a round by a hash of
/// its index (each round about twice the previous one), and each round is
/// sorted along a Hilbert curve. Deterministic.
fn insertionOrder(allocator: Allocator, lifted: []const Vec4) Allocator.Error![]u32 {
    const n = lifted.len;
    const bits = 9;
    var lo: Vec3 = @splat(std.math.inf(f64));
    var hi: Vec3 = @splat(-std.math.inf(f64));
    for (lifted) |l| {
        for (0..3) |a| {
            lo[a] = @min(lo[a], l[a]);
            hi[a] = @max(hi[a], l[a]);
        }
    }
    var scale: Vec3 = undefined;
    for (0..3) |a| scale[a] = if (hi[a] > lo[a]) (@as(f64, 1 << bits) - 0.5) / (hi[a] - lo[a]) else 0.0;
    // Rounds: the first holds about 32 points.
    const log_n = std.math.log2_int(usize, @max(n, 1));
    const rounds: u5 = @intCast(std.math.clamp(@as(usize, log_n) -| 5, 1, 31));

    const keys = try allocator.alloc(u64, n);
    defer allocator.free(keys);
    for (lifted, keys, 0..) |l, *k, i| {
        var c: [3]u32 = undefined;
        for (0..3) |a| c[a] = @intFromFloat(@min(@as(f64, (1 << bits) - 1), (l[a] - lo[a]) * scale[a]));
        // Round r (0 = last, half the points) with probability 2^-(r+1).
        const h = splitmix(i);
        const r: u32 = @min(@ctz(h), rounds - 1);
        const round = (rounds - 1) - r;
        const key: u32 = (round << (3 * bits)) | hilbert(c[0], c[1], c[2], bits);
        k.* = @as(u64, key) << 32 | @as(u32, @intCast(i));
    }
    const tmp = try allocator.alloc(u64, n);
    defer allocator.free(tmp);
    radixSortHigh(keys, tmp);
    const order = try allocator.alloc(u32, n);
    for (order, keys) |*o, k| o.* = @truncate(k);
    return order;
}

fn splitmix(i: usize) u64 {
    var z: u64 = @as(u64, i) +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

/// Stable LSD radix sort of `keys` by their upper 32 bits.
pub fn radixSortHigh(keys: []u64, tmp: []u64) void {
    var src = keys;
    var dst = tmp;
    var shift: u6 = 32;
    while (true) : (shift += 8) {
        var count: [257]usize = @splat(0);
        for (src) |k| count[(@as(usize, @truncate(k >> shift)) & 0xff) + 1] += 1;
        for (1..257) |i| count[i] += count[i - 1];
        for (src) |k| {
            const d = @as(usize, @truncate(k >> shift)) & 0xff;
            dst[count[d]] = k;
            count[d] += 1;
        }
        std.mem.swap([]u64, &src, &dst);
        if (shift == 56) break;
    }
    // Four passes: the result is back in `keys`.
}

// ===== Entry point =====

/// The finite facets (lower hull) of the lifted points, each ordered so
/// that its outward side is below, or null when an exact tie was met (the
/// caller then uses Quickhull). `lifted[i]` is `(p_i, h_i)`; at least four
/// points must be affinely independent in xyz, else null as well.
///
/// Why the result equals Quickhull's: every decision is an exact sign, and
/// any zero aborts (except a point straight below a hull vertex, see
/// `buriesVertex`), so the structure is a correct hull of the inserted
/// points plus the point at infinity, and points left out were strictly
/// inside when tested (the hull only grows). Every ridge was certified
/// strictly convex when it was made (`certify`) and every finite facet is
/// checked strictly lower below, so all faces are simplicial and the hull
/// is determined by its vertex set, the extreme points. Its finite facets
/// are then the lower facets of the input's hull, which Quickhull also
/// returns (Quickhull's choices only matter on non-simplicial faces).
pub fn build(allocator: Allocator, lifted: []const Vec4) Allocator.Error!?[][4]u32 {
    return buildLimited(allocator, lifted, max_facets);
}

fn buildLimited(allocator: Allocator, lifted: []const Vec4, facet_limit: u32) Allocator.Error!?[][4]u32 {
    std.debug.assert(facet_limit <= max_facets);
    const n = lifted.len;
    if (n < 5 or n > (1 << 26)) return null;
    const order = try insertionOrder(allocator, lifted);
    defer allocator.free(order);

    var b: Builder = .{ .allocator = allocator, .lifted = lifted, .inf = @intCast(n), .facet_limit = facet_limit };
    defer b.deinit();
    const reserve = @min(7 * n + 64, facet_limit);
    try b.facets.ensureTotalCapacity(allocator, reserve);
    try b.links.ensureTotalCapacity(allocator, reserve);

    const tet = firstTetrahedron(&b, order) orelse return null;
    b.start(tet) catch |err| switch (err) {
        error.Tie => return null,
        error.OutOfMemory => return error.OutOfMemory,
    };
    for (order) |p| {
        if (p == tet[0] or p == tet[1] or p == tet[2] or p == tet[3]) continue;
        _ = b.insert(p) catch |err| switch (err) {
            error.Tie => return null,
            error.OutOfMemory => return error.OutOfMemory,
        };
    }

    var count: usize = 0;
    for (b.facets.items) |f| {
        if (f.verts[0] != none and b.isFinite(f.verts)) count += 1;
    }
    const out = try allocator.alloc([4]u32, count);
    errdefer allocator.free(out);
    count = 0;
    for (b.facets.items) |f| {
        if (f.verts[0] != none and b.isFinite(f.verts)) {
            // Finite facets are strictly lower (a flat one would be
            // vertical).
            const v = f.verts;
            if (predicates.orient3d(b.xyz(v[0]), b.xyz(v[1]), b.xyz(v[2]), b.xyz(v[3])) >= 0) {
                allocator.free(out);
                return null;
            }
            out[count] = v;
            count += 1;
        }
    }
    return out;
}

/// Four affinely independent points, the first ones in `order` that are.
fn firstTetrahedron(b: *const Builder, order: []const u32) ?[4]u32 {
    const a = order[0];
    const pa = b.xyz(a);
    const ib = for (order) |i| {
        const p = b.xyz(i);
        if (p[0] != pa[0] or p[1] != pa[1] or p[2] != pa[2]) break i;
    } else return null;
    const pb = b.xyz(ib);
    const ic = for (order) |i| {
        if (!collinear(pa, pb, b.xyz(i))) break i;
    } else return null;
    const pc = b.xyz(ic);
    const id = for (order) |i| {
        if (predicates.orient3d(pa, pb, pc, b.xyz(i)) != 0) break i;
    } else return null;
    return .{ a, ib, ic, id };
}

fn collinear(a: Vec3, b: Vec3, c: Vec3) bool {
    // Collinear exactly when every axis-aligned projection is degenerate.
    const axes = [3][2]u8{ .{ 0, 1 }, .{ 0, 2 }, .{ 1, 2 } };
    for (axes) |ax| {
        const s = predicates.orient3d(
            .{ a[ax[0]], a[ax[1]], 0 },
            .{ b[ax[0]], b[ax[1]], 0 },
            .{ c[ax[0]], c[ax[1]], 0 },
            .{ 0, 0, 1 },
        );
        if (s != 0) return false;
    }
    return true;
}

// ===== Tests =====

const testing = std.testing;

test "hilbert: a bijection on a small grid with unit steps" {
    var seen: [512]bool = @splat(false);
    var at: [512][3]u32 = undefined;
    for (0..8) |x| for (0..8) |y| for (0..8) |z| {
        const h = hilbert(@intCast(x), @intCast(y), @intCast(z), 3);
        try testing.expect(!seen[h]);
        seen[h] = true;
        at[h] = .{ @intCast(x), @intCast(y), @intCast(z) };
    };
    for (at[0..511], at[1..]) |p, q| {
        var d: u32 = 0;
        for (0..3) |a| d += @max(p[a], q[a]) - @min(p[a], q[a]);
        try testing.expectEqual(@as(u32, 1), d);
    }
}

test "radixSortHigh: sorts by the upper half, stable" {
    var keys = [_]u64{ 5 << 32 | 1, 3 << 32 | 2, 5 << 32 | 0, 0 << 32 | 9, 0xffff_ffff << 32 };
    var tmp: [5]u64 = undefined;
    radixSortHigh(&keys, &tmp);
    try testing.expectEqualSlices(u64, &.{ 0 << 32 | 9, 3 << 32 | 2, 5 << 32 | 1, 5 << 32 | 0, 0xffff_ffff << 32 }, &keys);
}

test "build: an exact lattice tie gives up" {
    // Unperturbed cospherical cube corners plus its center.
    var l: [9]Vec4 = undefined;
    for (0..8) |i| {
        const p = Vec3{ @floatFromInt(i & 1), @floatFromInt((i >> 1) & 1), @floatFromInt(i >> 2) };
        l[i] = .{ p[0], p[1], p[2], p[0] * p[0] + p[1] * p[1] + p[2] * p[2] };
    }
    l[8] = .{ 0.5, 0.5, 0.5, 0.75 - 1.0 };
    try testing.expect(try build(testing.allocator, &l) == null);
}

test "build: gives up at the facet limit" {
    var l: [200]Vec4 = undefined;
    var prng = std.Random.DefaultPrng.init(11);
    const r = prng.random();
    for (&l) |*x| {
        const p = Vec3{ r.float(f64) * 10, r.float(f64) * 10, r.float(f64) * 10 };
        x.* = .{ p[0], p[1], p[2], p[0] * p[0] + p[1] * p[1] + p[2] * p[2] };
    }
    const full = (try build(testing.allocator, &l)).?;
    defer testing.allocator.free(full);
    // Within the limit the result does not depend on it.
    const roomy = (try buildLimited(testing.allocator, &l, 1 << 20)).?;
    defer testing.allocator.free(roomy);
    try testing.expectEqualSlices([4]u32, full, roomy);
    // The initial hull needs five facets, the first insertion more.
    for ([_]u32{ 0, 4, 5, @intCast(full.len / 2) }) |limit| {
        try testing.expect(try buildLimited(testing.allocator, &l, limit) == null);
    }
}
