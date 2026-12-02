//! Representative cycles of persistence pairs.
//!
//! The representative of a finite pair is the reduced boundary column of its
//! death simplex, kept by `persistence.computeWithOptions` with
//! `.keep_cycles = true`. It is a Z/2 cycle whose youngest simplex is the
//! birth simplex, so every simplex in it has value <= birth, and it is the
//! boundary of a chain of simplices with index <= the death simplex (and of
//! no chain of earlier ones). H1 representatives are sets of edges, H2 ones
//! sets of triangles. Essential H1/H2 classes cannot occur for an alpha
//! complex in R^3 (the full complex is a convex ball), and H0 is out of
//! scope.
//!
//! On top of that: ordering an H1 cycle into closed vertex loops (`loops`),
//! an optional greedy shortening that stays in the same homology class
//! (`shorten`), and per-vertex participation counts (`participation`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const persistence = @import("persistence.zig");
const regular = @import("regular.zig");

pub const Simplex = persistence.Simplex;
pub const Vec3 = regular.Vec3;

pub const Error = error{
    /// The pair never dies; it has no bounding representative.
    EssentialClass,
    /// Only dimension 1 and 2 pairs have representatives here.
    UnsupportedDimension,
    /// The result was computed without `keep_cycles`, or the pair was
    /// filtered out by `cycle_min_persistence`.
    CycleNotStored,
    /// A vertex of a 1-chain has odd degree (input is not a cycle).
    NotACycle,
    /// An edge or triangle is missing from the complex.
    MissingSimplex,
    OutOfMemory,
};

pub const Cycle = struct {
    /// 1: edges, 2: triangles.
    dim: u8,
    /// Indices into the filtration, ascending.
    simplices: []u32,

    pub fn deinit(self: *Cycle, allocator: Allocator) void {
        allocator.free(self.simplices);
        self.* = undefined;
    }
};

/// Representative cycle of `result.pairs[pair_index]` (a copy of the reduced
/// column of its death simplex). `result` must come from
/// `persistence.computeWithOptions(.., .{ .keep_cycles = true })`.
pub fn representative(allocator: Allocator, result: persistence.Result, pair_index: usize) Error!Cycle {
    const p = result.pairs[pair_index];
    if (p.dim != 1 and p.dim != 2) return error.UnsupportedDimension;
    if (p.isEssential()) return error.EssentialClass;
    const col = result.cycles.get(p.birth_simplex) orelse return error.CycleNotStored;
    std.debug.assert(col[col.len - 1] == p.birth_simplex);
    return .{ .dim = p.dim, .simplices = try allocator.dupe(u32, col) };
}

// ---------------------------------------------------------------------------
// Ordering H1 cycles
// ---------------------------------------------------------------------------

pub const Loop = struct {
    /// Closed walk: consecutive vertices are joined by an edge of the cycle,
    /// and so are the last and the first. No vertex repeats.
    vertices: []u32,
    /// Sum of Euclidean edge lengths.
    length: f64,
};

pub fn freeLoops(allocator: Allocator, items: []Loop) void {
    for (items) |l| allocator.free(l.vertices);
    allocator.free(items);
}

fn dist(points: []const Vec3, a: u32, b: u32) f64 {
    const p = points[a];
    const q = points[b];
    const d: Vec3 = .{ p[0] - q[0], p[1] - q[1], p[2] - q[2] };
    return @sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
}

/// Total Euclidean length of a 1-chain.
pub fn length(points: []const Vec3, simplices: []const Simplex, cycle: Cycle) f64 {
    var total: f64 = 0.0;
    for (cycle.simplices) |e| total += dist(points, simplices[e].vertices[0], simplices[e].vertices[1]);
    return total;
}

/// Split a 1-cycle into edge-disjoint simple closed loops (one for a plain
/// loop). Free with `freeLoops`.
pub fn loops(allocator: Allocator, points: []const Vec3, simplices: []const Simplex, cycle: Cycle) Error![]Loop {
    if (cycle.dim != 1) return error.UnsupportedDimension;
    const edges = cycle.simplices;

    // Dense vertex ids and a CSR adjacency (vertex -> incident cycle edges).
    var ids: std.AutoArrayHashMapUnmanaged(u32, u32) = .empty;
    defer ids.deinit(allocator);
    for (edges) |e| {
        for (simplices[e].vertices[0..2]) |v| {
            const gop = try ids.getOrPut(allocator, v);
            if (!gop.found_existing) gop.value_ptr.* = 0;
            gop.value_ptr.* += 1;
        }
    }
    const nv = ids.count();
    const start = try allocator.alloc(u32, nv + 1);
    defer allocator.free(start);
    start[0] = 0;
    for (ids.values(), 0..) |*deg, i| {
        if (deg.* % 2 != 0) return error.NotACycle;
        start[i + 1] = start[i] + deg.*;
        deg.* = @intCast(i);
    }
    const adj = try allocator.alloc(u32, start[nv]);
    defer allocator.free(adj);
    const fill = try allocator.dupe(u32, start[0..nv]);
    defer allocator.free(fill);
    for (edges, 0..) |e, k| {
        for (simplices[e].vertices[0..2]) |v| {
            const i = ids.get(v).?;
            adj[fill[i]] = @intCast(k);
            fill[i] += 1;
        }
    }
    // `fill` is reused as the next unexamined slot per vertex.
    @memcpy(fill, start[0..nv]);
    const used = try allocator.alloc(bool, edges.len);
    defer allocator.free(used);
    @memset(used, false);
    // Position of a vertex on the current path, or none.
    const none = std.math.maxInt(u32);
    const on_path = try allocator.alloc(u32, nv);
    defer allocator.free(on_path);
    @memset(on_path, none);

    var path: std.ArrayList(u32) = .empty;
    defer path.deinit(allocator);
    var out: std.ArrayList(Loop) = .empty;
    errdefer {
        for (out.items) |l| allocator.free(l.vertices);
        out.deinit(allocator);
    }
    const keys = ids.keys();

    for (0..edges.len) |first| {
        if (used[first]) continue;
        const s = ids.get(simplices[edges[first]].vertices[0]).?;
        path.clearRetainingCapacity();
        try path.append(allocator, s);
        on_path[s] = 0;
        var cur = s;
        while (true) {
            // Next unused edge at `cur`; parity guarantees one exists unless
            // the walk is back at its start with nothing left.
            while (fill[cur] < start[cur + 1] and used[adj[fill[cur]]]) fill[cur] += 1;
            if (fill[cur] == start[cur + 1]) {
                std.debug.assert(path.items.len == 1);
                break;
            }
            const k = adj[fill[cur]];
            used[k] = true;
            const ev = simplices[edges[k]].vertices;
            const a = ids.get(ev[0]).?;
            const w = if (a == cur) ids.get(ev[1]).? else a;
            if (on_path[w] == none) {
                on_path[w] = @intCast(path.items.len);
                try path.append(allocator, w);
                cur = w;
                continue;
            }
            // Closed a simple loop path[p..] + w.
            const p = on_path[w];
            const seg = path.items[p..];
            const verts = try allocator.alloc(u32, seg.len);
            errdefer allocator.free(verts);
            var len: f64 = 0.0;
            for (seg, 0..) |x, i| {
                verts[i] = keys[x];
                if (i > 0) len += dist(points, verts[i - 1], verts[i]);
            }
            len += dist(points, verts[seg.len - 1], verts[0]);
            try out.append(allocator, .{ .vertices = verts, .length = len });
            for (path.items[p + 1 ..]) |x| on_path[x] = none;
            path.shrinkRetainingCapacity(p + 1);
            cur = w;
        }
        on_path[s] = none;
    }
    return out.toOwnedSlice(allocator);
}

// ---------------------------------------------------------------------------
// Shortening H1 cycles
// ---------------------------------------------------------------------------

/// Edge lookup and edge -> coface triangle incidence for a filtration, built
/// once and shared by `shorten` calls. About 8 bytes per edge, 12 per
/// triangle and 4 per vertex.
pub const EdgeIndex = struct {
    /// Edges `{u, v}` with `u < v` are grouped by `u`: positions
    /// `vstart[u]..vstart[u + 1]` hold `v` in `nbr` and the edge's filtration
    /// index in `ids`.
    vstart: []u32,
    nbr: []u32,
    ids: []u32,
    /// Triangles containing the edge at position `i`:
    /// `tris[tri_start[i]..tri_start[i + 1]]`.
    tri_start: []u32,
    tris: []u32,

    pub fn init(allocator: Allocator, simplices: []const Simplex) Error!EdgeIndex {
        var n_edges: usize = 0;
        var n_tris: usize = 0;
        var n_vertices: usize = 0;
        for (simplices) |s| {
            if (s.dim == 1) {
                n_edges += 1;
                n_vertices = @max(n_vertices, @as(usize, s.vertices[1]) + 1);
            }
            if (s.dim == 2) n_tris += 1;
        }

        var self: EdgeIndex = .{ .vstart = &.{}, .nbr = &.{}, .ids = &.{}, .tri_start = &.{}, .tris = &.{} };
        errdefer self.deinit(allocator);
        self.vstart = try allocator.alloc(u32, n_vertices + 1);
        self.nbr = try allocator.alloc(u32, n_edges);
        self.ids = try allocator.alloc(u32, n_edges);
        self.tri_start = try allocator.alloc(u32, n_edges + 1);
        self.tris = try allocator.alloc(u32, 3 * n_tris);

        // Counting sort of the edges by their first vertex.
        @memset(self.vstart, 0);
        for (simplices) |s| {
            if (s.dim == 1) self.vstart[s.vertices[0] + 1] += 1;
        }
        for (1..n_vertices + 1) |i| self.vstart[i] += self.vstart[i - 1];
        const fill = try allocator.alloc(u32, @max(n_vertices, n_edges));
        defer allocator.free(fill);
        @memcpy(fill[0..n_vertices], self.vstart[0..n_vertices]);
        for (simplices, 0..) |s, i| {
            if (s.dim != 1) continue;
            const u = s.vertices[0];
            self.nbr[fill[u]] = s.vertices[1];
            self.ids[fill[u]] = @intCast(i);
            fill[u] += 1;
        }

        @memset(self.tri_start, 0);
        for (simplices) |s| {
            if (s.dim != 2) continue;
            for (triangleEdges(s.vertices)) |key| {
                const i = self.find(key) orelse return error.MissingSimplex;
                self.tri_start[i + 1] += 1;
            }
        }
        for (1..n_edges + 1) |i| self.tri_start[i] += self.tri_start[i - 1];
        @memcpy(fill[0..n_edges], self.tri_start[0..n_edges]);
        for (simplices, 0..) |s, t| {
            if (s.dim != 2) continue;
            for (triangleEdges(s.vertices)) |key| {
                const i = self.find(key).?;
                self.tris[fill[i]] = @intCast(t);
                fill[i] += 1;
            }
        }
        return self;
    }

    pub fn deinit(self: *EdgeIndex, allocator: Allocator) void {
        allocator.free(self.vstart);
        allocator.free(self.nbr);
        allocator.free(self.ids);
        allocator.free(self.tri_start);
        allocator.free(self.tris);
        self.* = undefined;
    }

    /// Position of edge `key` (ascending vertices).
    fn find(self: EdgeIndex, key: [2]u32) ?usize {
        if (key[0] + 1 >= self.vstart.len) return null;
        const lo = self.vstart[key[0]];
        const i = std.mem.indexOfScalar(u32, self.nbr[lo..self.vstart[key[0] + 1]], key[1]) orelse return null;
        return lo + i;
    }

    /// Filtration index of the edge `{a, b}`.
    pub fn edge(self: EdgeIndex, a: u32, b: u32) ?u32 {
        const i = self.find(if (a < b) .{ a, b } else .{ b, a }) orelse return null;
        return self.ids[i];
    }
};

fn triangleEdges(v: [4]u32) [3][2]u32 {
    return .{ .{ v[0], v[1] }, .{ v[0], v[2] }, .{ v[1], v[2] } };
}

pub const Shortened = struct {
    cycle: Cycle,
    /// Triangles whose boundaries were added, in order: the new cycle is the
    /// old one plus the sum of their boundaries (mod 2).
    applied: []u32,

    pub fn deinit(self: *Shortened, allocator: Allocator) void {
        self.cycle.deinit(allocator);
        allocator.free(self.applied);
        self.* = undefined;
    }
};

/// Minimum length decrease (Angstrom) for a move; guards against rounding
/// loops on degenerate (collinear) triangles.
const shorten_tolerance: f64 = 1e-9;

/// Greedy shortening of an H1 representative, staying in its homology class.
///
/// Repeatedly adds the boundary of a triangle that has at least two of its
/// edges in the cycle (two edges replaced by the third, or all three
/// removed) when that makes the cycle shorter. Only triangles with
/// `value <= pair.birth` and filtration index below `pair.death_simplex` are
/// used, so the result differs from `cycle` by a boundary in the complex
/// just before the death simplex, where the class is still non-trivial: it
/// is a non-zero cycle in the same class, alive over the same interval. It
/// need not contain the birth simplex, and it is a local minimum, not a
/// shortest representative. Replacing one edge by the other two of a
/// triangle never shortens a Euclidean cycle, so that move is not tried.
pub fn shorten(
    allocator: Allocator,
    index: *const EdgeIndex,
    points: []const Vec3,
    simplices: []const Simplex,
    pair: persistence.Pair,
    cycle: Cycle,
) Error!Shortened {
    if (cycle.dim != 1 or pair.dim != 1) return error.UnsupportedDimension;
    if (pair.isEssential()) return error.EssentialClass;

    var in_cycle: std.AutoArrayHashMapUnmanaged(u32, void) = .empty;
    defer in_cycle.deinit(allocator);
    var work: std.ArrayList(u32) = .empty;
    defer work.deinit(allocator);
    for (cycle.simplices) |e| try in_cycle.put(allocator, e, {});
    try work.appendSlice(allocator, cycle.simplices);
    var applied: std.ArrayList(u32) = .empty;
    errdefer applied.deinit(allocator);

    while (work.pop()) |e| {
        if (!in_cycle.contains(e)) continue;
        const ev = simplices[e].vertices;
        const pos = index.find(.{ ev[0], ev[1] }) orelse return error.MissingSimplex;
        for (index.tris[index.tri_start[pos]..index.tri_start[pos + 1]]) |t| {
            const ts = simplices[t];
            if (ts.value > pair.birth or t >= pair.death_simplex) continue;
            var te: [3]u32 = undefined;
            var delta: f64 = 0.0;
            var hits: u32 = 0;
            for (triangleEdges(ts.vertices), 0..) |key, k| {
                te[k] = index.edge(key[0], key[1]) orelse return error.MissingSimplex;
                const l = dist(points, key[0], key[1]);
                if (in_cycle.contains(te[k])) {
                    hits += 1;
                    delta -= l;
                } else delta += l;
            }
            if (hits < 2 or delta >= -shorten_tolerance) continue;
            for (te) |x| {
                if (in_cycle.swapRemove(x)) continue;
                try in_cycle.put(allocator, x, {});
                try work.append(allocator, x);
            }
            // Neighbours of the removed edges may now admit a move too.
            try work.appendSlice(allocator, &te);
            try applied.append(allocator, t);
            break;
        }
    }

    const out = try allocator.dupe(u32, in_cycle.keys());
    errdefer allocator.free(out);
    std.mem.sort(u32, out, {}, std.sort.asc(u32));
    return .{
        .cycle = .{ .dim = 1, .simplices = out },
        .applied = try applied.toOwnedSlice(allocator),
    };
}

// ---------------------------------------------------------------------------
// Participation
// ---------------------------------------------------------------------------

/// For every vertex `0..n_vertices`, the number of `cycles` with a simplex
/// on it, or the sum of `weights[i]` (e.g. persistence) over those cycles.
pub fn participation(
    allocator: Allocator,
    n_vertices: usize,
    simplices: []const Simplex,
    cycles: []const Cycle,
    weights: ?[]const f64,
) Allocator.Error![]f64 {
    const out = try allocator.alloc(f64, n_vertices);
    errdefer allocator.free(out);
    @memset(out, 0.0);
    const seen = try allocator.alloc(u32, n_vertices);
    defer allocator.free(seen);
    @memset(seen, std.math.maxInt(u32));
    for (cycles, 0..) |c, ci| {
        const w = if (weights) |ws| ws[ci] else 1.0;
        for (c.simplices) |si| {
            const s = simplices[si];
            for (s.vertices[0 .. @as(usize, s.dim) + 1]) |v| {
                if (seen[v] == ci) continue;
                seen[v] = @intCast(ci);
                out[v] += w;
            }
        }
    }
    return out;
}

// ===== Tests =====

const testing = std.testing;
const alpha = @import("alpha.zig");
const voids = @import("voids.zig");

const Rng = struct {
    state: u64,
    fn next(self: *Rng) f64 {
        self.state = self.state *% 6364136223846793005 +% 1442695040888963407;
        return @as(f64, @floatFromInt(self.state >> 11)) / @as(f64, 1 << 53);
    }
};

const Fixture = struct {
    tri: regular.Triangulation,
    filtration: alpha.Filtration,
    homology: persistence.Result,

    fn init(points: []const Vec3, weights: []const f64) !Fixture {
        const a = testing.allocator;
        var tri = try regular.triangulate(a, points, weights, .{});
        errdefer tri.deinit(a);
        var filtration = try alpha.build(a, points, weights, tri.tets);
        errdefer filtration.deinit(a);
        const homology = try persistence.computeWithOptions(a, filtration.simplices, .{ .keep_cycles = true });
        return .{ .tri = tri, .filtration = filtration, .homology = homology };
    }

    fn deinit(self: *Fixture) void {
        const a = testing.allocator;
        self.tri.deinit(a);
        self.filtration.deinit(a);
        self.homology.deinit(a);
    }
};

/// Mod-2 boundary of a chain of simplices (vertex keys of the faces).
fn boundary(a: Allocator, simplices: []const Simplex, chain: []const u32) !std.AutoArrayHashMapUnmanaged([4]u32, void) {
    var out: std.AutoArrayHashMapUnmanaged([4]u32, void) = .empty;
    errdefer out.deinit(a);
    for (chain) |si| {
        const s = simplices[si];
        const nv: usize = @as(usize, s.dim) + 1;
        for (0..nv) |skip| {
            var key: [4]u32 = @splat(persistence.no_vertex);
            var m: usize = 0;
            for (0..nv) |k| {
                if (k == skip) continue;
                key[m] = s.vertices[k];
                m += 1;
            }
            if (!out.swapRemove(key)) try out.put(a, key, {});
        }
    }
    return out;
}

/// Independent oracle for "is the `d`-chain `z` a mod-2 boundary of
/// `(d + 1)`-simplices with index < `end`?". The `(d + 1)`-columns are
/// reduced once, plainly left to right (no clearing), and remember their
/// column index. Those with index < `end` are a basis of the boundaries of
/// that prefix with distinct pivots, so `z` is a boundary there iff reducing
/// it with only those columns gives zero.
const Oracle = struct {
    arena: std.heap.ArenaAllocator,
    /// Pivot row -> reduced column and its column index.
    by_pivot: std.AutoHashMapUnmanaged(u32, struct { col: u32, rows: []const u32 }) = .empty,

    fn init(a: Allocator, simplices: []const Simplex, d: u8) !Oracle {
        var self: Oracle = .{ .arena = std.heap.ArenaAllocator.init(a) };
        errdefer self.arena.deinit();
        const ar = self.arena.allocator();
        var key_to_index: std.AutoHashMapUnmanaged([4]u32, u32) = .empty;
        for (simplices, 0..) |s, i| {
            if (s.dim == d) try key_to_index.put(ar, s.vertices, @intCast(i));
        }
        for (simplices, 0..) |s, j| {
            if (s.dim != d + 1) continue;
            var bd = try boundary(ar, simplices, &.{@as(u32, @intCast(j))});
            var col: std.ArrayList(u32) = .empty;
            for (bd.keys()) |k| try col.append(ar, key_to_index.get(k).?);
            bd.deinit(ar);
            std.mem.sort(u32, col.items, {}, std.sort.asc(u32));
            const r = try self.reduce(ar, col.items, simplices.len);
            if (r.len > 0) try self.by_pivot.put(ar, r[r.len - 1], .{ .col = @intCast(j), .rows = r });
        }
        return self;
    }

    fn deinit(self: *Oracle) void {
        self.arena.deinit();
    }

    /// Reduce `start` by the stored columns with index < `end`.
    fn reduce(self: *const Oracle, ar: Allocator, start: []const u32, end: usize) ![]u32 {
        var cur: []u32 = try ar.dupe(u32, start);
        while (cur.len > 0) {
            const other = self.by_pivot.get(cur[cur.len - 1]) orelse break;
            if (other.col >= end) break;
            var next: std.ArrayList(u32) = .empty;
            var i: usize = 0;
            var k: usize = 0;
            const o = other.rows;
            while (i < cur.len or k < o.len) {
                if (k == o.len or (i < cur.len and cur[i] < o[k])) {
                    try next.append(ar, cur[i]);
                    i += 1;
                } else if (i == cur.len or o[k] < cur[i]) {
                    try next.append(ar, o[k]);
                    k += 1;
                } else {
                    i += 1;
                    k += 1;
                }
            }
            cur = next.items;
        }
        return cur;
    }

    fn isBoundary(self: *const Oracle, z: []const u32, end: usize) !bool {
        for (z) |x| {
            if (x >= end) return false;
        }
        var tmp = std.heap.ArenaAllocator.init(testing.allocator);
        defer tmp.deinit();
        return (try self.reduce(tmp.allocator(), z, end)).len == 0;
    }
};

/// Every pair of a finite dim 1/2 representative's checks except the
/// boundary oracle.
fn expectValidRepresentative(f: *const Fixture, p: persistence.Pair, c: Cycle) !void {
    const s = f.filtration.simplices;
    try testing.expectEqual(p.dim, c.dim);
    try testing.expect(std.mem.indexOfScalar(u32, c.simplices, p.birth_simplex) != null);
    try testing.expectEqual(p.birth_simplex, c.simplices[c.simplices.len - 1]);
    for (c.simplices, 0..) |x, i| {
        try testing.expectEqual(p.dim, s[x].dim);
        try testing.expect(s[x].value <= p.birth);
        if (i > 0) try testing.expect(c.simplices[i - 1] < x);
    }
    var bd = try boundary(testing.allocator, s, c.simplices);
    defer bd.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 0), bd.count());
}

test "cycles: ring of balls is one loop through every ball" {
    const a = testing.allocator;
    const n = 12;
    var pts: [n]Vec3 = undefined;
    var ws: [n]f64 = undefined;
    var rng = Rng{ .state = 3 };
    for (&pts, &ws, 0..) |*p, *w, i| {
        const t = 2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / n;
        p.* = .{ 5.0 * @cos(t), 5.0 * @sin(t), (rng.next() - 0.5) * 0.2 };
        w.* = 1.5 * 1.5;
    }
    var f = try Fixture.init(&pts, &ws);
    defer f.deinit();

    var found: usize = 0;
    for (f.homology.pairs, 0..) |p, pi| {
        if (p.dim != 1 or p.death - p.birth < 5.0) continue;
        found += 1;
        var c = try representative(a, f.homology, pi);
        defer c.deinit(a);
        try expectValidRepresentative(&f, p, c);
        try testing.expectEqual(@as(usize, n), c.simplices.len);

        const ls = try loops(a, &pts, f.filtration.simplices, c);
        defer freeLoops(a, ls);
        try testing.expectEqual(@as(usize, 1), ls.len);
        try testing.expectEqual(@as(usize, n), ls[0].vertices.len);
        var seen: [n]bool = @splat(false);
        for (ls[0].vertices) |v| {
            try testing.expect(!seen[v]);
            seen[v] = true;
        }
        // Consecutive ring neighbours: the loop goes around in order.
        for (ls[0].vertices, 0..) |v, i| {
            const w = ls[0].vertices[(i + 1) % n];
            const step = (w + n - v) % n;
            try testing.expect(step == 1 or step == n - 1);
        }
        // 12 chords of a radius-5 circle (the z jitter adds a little).
        const chord = 2.0 * 5.0 * @sin(std.math.pi / @as(f64, n));
        try testing.expectApproxEqAbs(n * chord, ls[0].length, 0.05);
        try testing.expectApproxEqAbs(length(&pts, f.filtration.simplices, c), ls[0].length, 1e-9);

        // Nothing to shorten: no triangle exists at the birth level.
        var index = try EdgeIndex.init(a, f.filtration.simplices);
        defer index.deinit(a);
        var sh = try shorten(a, &index, &pts, f.filtration.simplices, p, c);
        defer sh.deinit(a);
        try testing.expectEqualSlices(u32, c.simplices, sh.cycle.simplices);
        try testing.expectEqual(@as(usize, 0), sh.applied.len);

        // Participation: every ring ball is on the loop once.
        const counts = try participation(a, n, f.filtration.simplices, &.{c}, null);
        defer a.free(counts);
        for (counts) |x| try testing.expectEqual(@as(f64, 1.0), x);
        const weighted = try participation(a, n, f.filtration.simplices, &.{ c, c }, &.{ 2.0, 0.5 });
        defer a.free(weighted);
        for (weighted) |x| try testing.expectEqual(@as(f64, 2.5), x);
    }
    try testing.expectEqual(@as(usize, 1), found);
}

test "cycles: hollow shell's H2 representative is the closed shell around the void" {
    const a = testing.allocator;
    const n = 120;
    var pts: [n]Vec3 = undefined;
    const ws: [n]f64 = @splat(1.6 * 1.6);
    const golden = std.math.pi * (3.0 - @sqrt(5.0));
    for (&pts, 0..) |*p, i| {
        const fi: f64 = @floatFromInt(i);
        const z = 1.0 - 2.0 * (fi + 0.5) / @as(f64, n);
        const rho = @sqrt(1.0 - z * z);
        p.* = .{ 6.0 * rho * @cos(golden * fi), 6.0 * rho * @sin(golden * fi), 6.0 * z };
    }
    var f = try Fixture.init(&pts, &ws);
    defer f.deinit();
    const s = f.filtration.simplices;

    var vs = try voids.findVoids(a, &pts, s, f.homology.pairs, 0.0);
    defer vs.deinit(a);
    try testing.expectEqual(@as(usize, 1), vs.items.len);

    var found: usize = 0;
    for (f.homology.pairs, 0..) |p, pi| {
        if (p.dim != 2 or p.death - p.birth < 5.0) continue;
        found += 1;
        try testing.expectEqual(vs.items[0].death, p.death);
        var c = try representative(a, f.homology, pi);
        defer c.deinit(a);
        try expectValidRepresentative(&f, p, c);

        // Closed: every edge lies on an even number of its triangles.
        var edge_count: std.AutoHashMapUnmanaged([2]u32, u32) = .empty;
        defer edge_count.deinit(a);
        var verts: std.AutoArrayHashMapUnmanaged(u32, void) = .empty;
        defer verts.deinit(a);
        for (c.simplices) |t| {
            const v = s[t].vertices;
            for (triangleEdges(v)) |e| {
                const gop = try edge_count.getOrPut(a, e);
                if (!gop.found_existing) gop.value_ptr.* = 0;
                gop.value_ptr.* += 1;
            }
            for (v[0..3]) |x| try verts.put(a, x, {});
        }
        var it = edge_count.valueIterator();
        while (it.next()) |k| try testing.expect(k.* % 2 == 0);

        // The void at level 0 is lined by every ball, and so is the shell
        // cycle: its vertex set equals the void's lining atoms.
        verts.sort(struct {
            keys: []const u32,
            pub fn lessThan(ctx: @This(), x: usize, y: usize) bool {
                return ctx.keys[x] < ctx.keys[y];
            }
        }{ .keys = verts.keys() });
        try testing.expectEqualSlices(u32, vs.items[0].atoms, verts.keys());
        // A closed triangulated sphere: V - E + F = 2.
        const chi = @as(i64, @intCast(verts.count())) - @as(i64, @intCast(edge_count.count())) +
            @as(i64, @intCast(c.simplices.len));
        try testing.expectEqual(@as(i64, 2), chi);

        var oracle = try Oracle.init(a, s, 2);
        defer oracle.deinit();
        try testing.expect(try oracle.isBoundary(c.simplices, p.death_simplex + 1));
        try testing.expect(!try oracle.isBoundary(c.simplices, p.death_simplex));
    }
    try testing.expectEqual(@as(usize, 1), found);
}

test "cycles: random balls, every finite H1/H2 representative" {
    const a = testing.allocator;
    var rng = Rng{ .state = 99 };
    const n = 300;
    var pts: [n]Vec3 = undefined;
    var ws: [n]f64 = undefined;
    for (&pts, &ws) |*p, *w| {
        p.* = .{ rng.next() * 14.0, rng.next() * 14.0, rng.next() * 14.0 };
        const r = 1.0 + rng.next();
        w.* = r * r;
    }
    var f = try Fixture.init(&pts, &ws);
    defer f.deinit();
    const s = f.filtration.simplices;
    var index = try EdgeIndex.init(a, s);
    defer index.deinit(a);

    var oracles: [2]Oracle = .{ try Oracle.init(a, s, 1), undefined };
    defer oracles[0].deinit();
    oracles[1] = try Oracle.init(a, s, 2);
    defer oracles[1].deinit();

    var checked: [3]usize = .{ 0, 0, 0 };
    var shortened: usize = 0;
    var essential: usize = 0;
    for (f.homology.pairs, 0..) |p, pi| {
        if (p.dim == 0 or p.dim > 2) {
            try testing.expectError(error.UnsupportedDimension, representative(a, f.homology, pi));
            continue;
        }
        if (p.isEssential()) {
            essential += 1;
            try testing.expectError(error.EssentialClass, representative(a, f.homology, pi));
            continue;
        }
        var c = try representative(a, f.homology, pi);
        defer c.deinit(a);
        try expectValidRepresentative(&f, p, c);
        checked[p.dim] += 1;

        // A boundary at the death simplex and not just before.
        const o = &oracles[p.dim - 1];
        try testing.expect(try o.isBoundary(c.simplices, p.death_simplex + 1));
        try testing.expect(!try o.isBoundary(c.simplices, p.death_simplex));

        if (p.dim != 1) continue;
        const ls = try loops(a, &pts, s, c);
        defer freeLoops(a, ls);
        var n_edges: usize = 0;
        var total: f64 = 0.0;
        for (ls) |l| {
            try testing.expect(l.vertices.len >= 3);
            n_edges += l.vertices.len;
            total += l.length;
            for (l.vertices, 0..) |v, i| {
                const w = l.vertices[(i + 1) % l.vertices.len];
                const e = index.edge(v, w) orelse return error.TestUnexpectedResult;
                try testing.expect(std.mem.indexOfScalar(u32, c.simplices, e) != null);
            }
        }
        try testing.expectEqual(c.simplices.len, n_edges);
        const len0 = length(&pts, s, c);
        try testing.expectApproxEqAbs(len0, total, 1e-9 * (1.0 + len0));

        var sh = try shorten(a, &index, &pts, s, p, c);
        defer sh.deinit(a);
        if (sh.applied.len > 0) shortened += 1;
        // Still a cycle, not longer, built from triangles at the birth level.
        var bd = try boundary(a, s, sh.cycle.simplices);
        defer bd.deinit(a);
        try testing.expectEqual(@as(usize, 0), bd.count());
        try testing.expect(sh.cycle.simplices.len > 0);
        try testing.expect(length(&pts, s, sh.cycle) <= len0);
        for (sh.cycle.simplices) |e| try testing.expect(s[e].value <= p.birth);
        // c + shortened == boundary of the applied triangles (mod 2).
        var diff: std.AutoArrayHashMapUnmanaged(u32, void) = .empty;
        defer diff.deinit(a);
        for (c.simplices) |e| try diff.put(a, e, {});
        for (sh.cycle.simplices) |e| {
            if (!diff.swapRemove(e)) try diff.put(a, e, {});
        }
        for (sh.applied) |t| {
            try testing.expect(s[t].value <= p.birth and t < p.death_simplex);
            for (triangleEdges(s[t].vertices)) |key| {
                const e = index.edge(key[0], key[1]).?;
                if (!diff.swapRemove(e)) try diff.put(a, e, {});
            }
        }
        try testing.expectEqual(@as(usize, 0), diff.count());
        // Same class: a boundary exactly from the same death simplex on.
        try testing.expect(try o.isBoundary(sh.cycle.simplices, p.death_simplex + 1));
        try testing.expect(!try o.isBoundary(sh.cycle.simplices, p.death_simplex));
    }
    // Essential classes of dimension >= 1 do not occur in an alpha complex.
    try testing.expectEqual(@as(usize, 0), essential);
    try testing.expect(checked[1] > 50 and checked[2] > 5);
    try testing.expect(shortened > 0);
}

test "cycles: errors and filtered stores" {
    const a = testing.allocator;
    var rng = Rng{ .state = 5 };
    var pts: [80]Vec3 = undefined;
    var ws: [80]f64 = undefined;
    for (&pts, &ws) |*p, *w| {
        p.* = .{ rng.next() * 9.0, rng.next() * 9.0, rng.next() * 9.0 };
        w.* = 1.0 + rng.next();
    }
    var tri = try regular.triangulate(a, &pts, &ws, .{});
    defer tri.deinit(a);
    var filtration = try alpha.build(a, &pts, &ws, tri.tets);
    defer filtration.deinit(a);
    var plain = try persistence.compute(a, filtration.simplices);
    defer plain.deinit(a);
    var all = try persistence.computeWithOptions(a, filtration.simplices, .{ .keep_cycles = true });
    defer all.deinit(a);
    const min_pers = 0.05;
    var some = try persistence.computeWithOptions(a, filtration.simplices, .{
        .keep_cycles = true,
        .cycle_min_persistence = min_pers,
    });
    defer some.deinit(a);

    var kept: usize = 0;
    for (all.pairs, 0..) |p, pi| {
        if ((p.dim != 1 and p.dim != 2) or p.isEssential()) continue;
        try testing.expectError(error.CycleNotStored, representative(a, plain, pi));
        var c = try representative(a, all, pi);
        defer c.deinit(a);
        if (p.death - p.birth >= min_pers) {
            kept += 1;
            var d = try representative(a, some, pi);
            defer d.deinit(a);
            try testing.expectEqualSlices(u32, c.simplices, d.simplices);
        } else {
            try testing.expectError(error.CycleNotStored, representative(a, some, pi));
        }
    }
    try testing.expect(kept > 0);
    try testing.expect(some.cycles.bytes() < all.cycles.bytes());

    // A 1-chain with an odd-degree vertex is rejected.
    var e: u32 = 0;
    while (filtration.simplices[e].dim != 1) e += 1;
    var bad: [1]u32 = .{e};
    try testing.expectError(error.NotACycle, loops(a, &pts, filtration.simplices, .{ .dim = 1, .simplices = &bad }));
}
