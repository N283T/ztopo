//! Vietoris-Rips filtration of a point cloud.
//!
//! A set of points spans a simplex once all its pairwise distances are at
//! most the threshold, so a simplex's value is its longest edge (its
//! diameter) and vertices enter at 0. This is the convention of Ripser and
//! GUDHI's `RipsComplex`. Values are plain Euclidean lengths, not squared:
//! they are not on the same scale as the alpha filtration's.
//!
//! The complex is truncated twice: edges longer than `max_edge_length` are
//! left out, and so are simplices of dimension above `max_dim`. Homology
//! dimension k is only meaningful when (k+1)-simplices are present to kill
//! k-classes, so with `max_dim = d` the pairs of dimension < d are correct
//! (up to the edge threshold, beyond which surviving classes are reported as
//! essential) and those of dimension d are not: every d-simplex that does
//! not kill a (d-1)-class opens a d-class that is never closed. In practice:
//!
//! - `max_dim = 1`: H0 only.
//! - `max_dim = 2`: H0 and H1. H2 pairs are meaningless.
//! - `max_dim = 3`: H0, H1 and H2. The dimension 3 pairs that
//!   `persistence.compute` reports are meaningless.
//!
//! Rips complexes grow combinatorially with the threshold, so the number of
//! simplices is counted (and checked against `Options.max_simplices`) before
//! anything proportional to it is allocated.

const std = @import("std");
const Allocator = std.mem.Allocator;
const alpha = @import("alpha.zig");
const persistence = @import("persistence.zig");

pub const Vec3 = alpha.Vec3;
pub const Simplex = persistence.Simplex;
pub const Filtration = alpha.Filtration;
pub const Counts = alpha.Counts;
const no_vertex = persistence.no_vertex;

/// Default for `Options.max_simplices`. The filtration plus the boundary
/// matrix, face index and reduction in `persistence.compute` take roughly
/// 100-150 bytes per simplex, so this keeps a run around 1-2 GB.
pub const default_max_simplices: usize = 10_000_000;

pub const Options = struct {
    /// Edges longer than this are left out (the comparison is `<=`). `inf`
    /// gives the full complex, which is only practical for small inputs.
    max_edge_length: f64,
    /// Largest simplex dimension: 1 (edges), 2 (triangles) or 3
    /// (tetrahedra). See the module comment for which homology dimensions
    /// each value supports.
    max_dim: u8 = 2,
    /// Total simplex count (all dimensions) above which `build` fails with
    /// `error.TooManySimplices`. Values above what `persistence` can index
    /// are clamped.
    max_simplices: usize = default_max_simplices,
};

pub const Error = error{
    /// `max_dim` outside 1..3, or `max_edge_length` negative or NaN.
    InvalidOptions,
    /// A coordinate is NaN or infinite.
    InvalidPoint,
    /// The complex has more simplices than `Options.max_simplices`.
    TooManySimplices,
    OutOfMemory,
};

/// Build the Rips filtration of `points`, sorted with
/// `persistence.sortFiltration`: by value, then dimension, then vertices
/// lexicographically. A face never has a larger value than its cofaces
/// (its edges are a subset), so this puts faces first and is ready for
/// `persistence.compute`.
pub fn build(allocator: Allocator, points: []const Vec3, options: Options) Error!Filtration {
    if (options.max_dim < 1 or options.max_dim > 3) return error.InvalidOptions;
    if (std.math.isNan(options.max_edge_length) or options.max_edge_length < 0.0) return error.InvalidOptions;
    for (points) |p| {
        for (p) |x| if (!std.math.isFinite(x)) return error.InvalidPoint;
    }
    // `persistence` indexes simplices with u32 and reserves maxInt(u32).
    const limit = @min(options.max_simplices, std.math.maxInt(u32) - 1);
    if (points.len > limit) return error.TooManySimplices;

    var graph = try Graph.init(allocator, points, options.max_edge_length, limit - points.len);
    defer graph.deinit(allocator);

    var counter: Counter = .{ .budget = limit - points.len - graph.nbr.len };
    try graph.cliques(allocator, options.max_dim, &counter);

    const counts: Counts = .{
        .vertices = @intCast(points.len),
        .edges = @intCast(graph.nbr.len),
        .triangles = @intCast(counter.triangles),
        .tetrahedra = @intCast(counter.tetrahedra),
    };
    const total = points.len + graph.nbr.len + counter.triangles + counter.tetrahedra;
    const simplices = try allocator.alloc(Simplex, total);
    errdefer allocator.free(simplices);

    var emitter: Emitter = .{ .out = simplices };
    for (0..points.len) |v| try emitter.put(&.{@intCast(v)}, 0.0);
    for (0..points.len) |a| {
        for (graph.up(@intCast(a))) |e| try emitter.put(&.{ @intCast(a), e.v }, e.len);
    }
    try graph.cliques(allocator, options.max_dim, &emitter);
    std.debug.assert(emitter.n == total);

    persistence.sortFiltration(simplices);
    return .{ .simplices = simplices, .counts = counts };
}

/// A Rips filtration together with its persistent homology.
pub const Analysis = struct {
    filtration: Filtration,
    homology: persistence.Result,
    max_dim: u8,

    pub fn deinit(self: *Analysis, allocator: Allocator) void {
        self.filtration.deinit(allocator);
        self.homology.deinit(allocator);
        self.* = undefined;
    }

    /// Betti numbers (b0, b1, b2) of the Rips complex at `length`. Only the
    /// entries below `max_dim` are meaningful; the others are set to 0.
    pub fn betti(self: Analysis, length: f64) [3]u32 {
        var b = persistence.betti(self.homology.pairs, length);
        for (@as(usize, self.max_dim)..3) |d| b[d] = 0;
        return b;
    }
};

pub const AnalyzeError = Error || persistence.Error;

/// Build the Rips filtration and compute its persistent homology. The pairs
/// are returned unfiltered; see the module comment for which dimensions to
/// trust.
pub fn analyze(allocator: Allocator, points: []const Vec3, options: Options) AnalyzeError!Analysis {
    return analyzeWith(allocator, points, options, .{});
}

/// Like `analyze`, with options for the homology computation.
pub fn analyzeWith(
    allocator: Allocator,
    points: []const Vec3,
    options: Options,
    homology_options: persistence.Options,
) AnalyzeError!Analysis {
    var filtration = try build(allocator, points, options);
    errdefer filtration.deinit(allocator);
    const homology = try persistence.computeWithOptions(allocator, filtration.simplices, homology_options);
    return .{ .filtration = filtration, .homology = homology, .max_dim = options.max_dim };
}

const Neighbor = struct {
    v: u32,
    len: f64,

    fn lessThan(_: void, a: Neighbor, b: Neighbor) bool {
        return a.v < b.v;
    }
};

/// The 1-skeleton as adjacency lists of higher-numbered neighbours only, so
/// that every clique is found exactly once from its lowest vertex.
const Graph = struct {
    /// `nbr[off[v]..off[v + 1]]`: neighbours of `v` above `v`, ascending.
    off: []usize,
    nbr: []Neighbor,

    fn deinit(self: *Graph, allocator: Allocator) void {
        allocator.free(self.off);
        allocator.free(self.nbr);
        self.* = undefined;
    }

    fn up(self: Graph, v: u32) []const Neighbor {
        return self.nbr[self.off[v]..self.off[v + 1]];
    }

    fn init(allocator: Allocator, points: []const Vec3, threshold: f64, max_edges: usize) Error!Graph {
        const n = points.len;
        var grid = try Grid.init(allocator, points, threshold);
        defer grid.deinit(allocator);

        const off = try allocator.alloc(usize, n + 1);
        errdefer allocator.free(off);
        // Count first, so an oversized complex fails before its edges are
        // stored.
        off[0] = 0;
        for (0..n) |i| {
            var deg: usize = 0;
            var it = grid.neighbors(points, @intCast(i), threshold);
            while (it.next()) |_| deg += 1;
            off[i + 1] = off[i] + deg;
            if (off[i + 1] > max_edges) return error.TooManySimplices;
        }

        const nbr = try allocator.alloc(Neighbor, off[n]);
        errdefer allocator.free(nbr);
        for (0..n) |i| {
            const list = nbr[off[i]..off[i + 1]];
            var k: usize = 0;
            var it = grid.neighbors(points, @intCast(i), threshold);
            while (it.next()) |e| : (k += 1) list[k] = e;
            std.debug.assert(k == list.len);
            std.sort.pdq(Neighbor, list, {}, Neighbor.lessThan);
        }
        return .{ .off = off, .nbr = nbr };
    }

    /// Feed every triangle (and tetrahedron if `max_dim == 3`) to `sink`.
    /// Triangles {a, b, c} with a < b < c are found by intersecting up(a)
    /// and up(b); tetrahedra by intersecting the rest of that list with
    /// up(c). Each intersection carries the longest edge seen so far.
    fn cliques(self: Graph, allocator: Allocator, max_dim: u8, sink: anytype) Error!void {
        if (max_dim < 2) return;
        var max_deg: usize = 0;
        for (0..self.off.len - 1) |v| max_deg = @max(max_deg, self.off[v + 1] - self.off[v]);
        const common = try allocator.alloc(Neighbor, max_deg);
        defer allocator.free(common);

        for (0..self.off.len - 1) |a_index| {
            const a: u32 = @intCast(a_index);
            const up_a = self.up(a);
            for (up_a, 0..) |ab, ib| {
                const b = ab.v;
                // Every c with a < b < c adjacent to both, with
                // max(|ac|, |bc|).
                const nc = intersect(up_a[ib + 1 ..], self.up(b), common);
                for (common[0..nc], 0..) |cc, ic| {
                    const tri_value = @max(ab.len, cc.len);
                    try sink.put(&.{ a, b, cc.v }, tri_value);
                    if (max_dim < 3) continue;
                    // d must follow c in `common` and be adjacent to c.
                    const rest = common[ic + 1 .. nc];
                    const up_c = self.up(cc.v);
                    var i: usize = 0;
                    var j: usize = 0;
                    while (i < rest.len and j < up_c.len) {
                        if (rest[i].v < up_c[j].v) {
                            i += 1;
                        } else if (up_c[j].v < rest[i].v) {
                            j += 1;
                        } else {
                            const value = @max(tri_value, @max(rest[i].len, up_c[j].len));
                            try sink.put(&.{ a, b, cc.v, rest[i].v }, value);
                            i += 1;
                            j += 1;
                        }
                    }
                }
            }
        }
    }
};

/// Intersect two ascending neighbour lists into `out`, keeping the longer
/// of the two edge lengths. Returns the number written.
fn intersect(x: []const Neighbor, y: []const Neighbor, out: []Neighbor) usize {
    var i: usize = 0;
    var j: usize = 0;
    var k: usize = 0;
    while (i < x.len and j < y.len) {
        if (x[i].v < y[j].v) {
            i += 1;
        } else if (y[j].v < x[i].v) {
            j += 1;
        } else {
            out[k] = .{ .v = x[i].v, .len = @max(x[i].len, y[j].len) };
            k += 1;
            i += 1;
            j += 1;
        }
    }
    return k;
}

const Counter = struct {
    budget: usize,
    triangles: usize = 0,
    tetrahedra: usize = 0,

    fn put(self: *Counter, v: []const u32, _: f64) Error!void {
        if (self.budget == 0) return error.TooManySimplices;
        self.budget -= 1;
        if (v.len == 3) self.triangles += 1 else self.tetrahedra += 1;
    }
};

const Emitter = struct {
    out: []Simplex,
    n: usize = 0,

    fn put(self: *Emitter, v: []const u32, value: f64) Error!void {
        var key: [4]u32 = @splat(no_vertex);
        @memcpy(key[0..v.len], v);
        self.out[self.n] = .{ .dim = @intCast(v.len - 1), .vertices = key, .value = value };
        self.n += 1;
    }
};

/// Uniform grid over the bounding box with cells at least `threshold` wide,
/// so all neighbours of a point lie in its 3x3x3 block of cells. Cells are
/// widened when the threshold is small relative to the extent, to keep their
/// number near the point count.
const Grid = struct {
    dims: [3]usize,
    /// Points sorted by cell (ascending index within a cell).
    order: []u32,
    /// `order[start[c]..start[c + 1]]` are the points of cell `c`.
    start: []usize,
    /// Cell of each point.
    cell_of: [][3]usize,

    fn deinit(self: *Grid, allocator: Allocator) void {
        allocator.free(self.order);
        allocator.free(self.start);
        allocator.free(self.cell_of);
        self.* = undefined;
    }

    fn init(allocator: Allocator, points: []const Vec3, threshold: f64) Error!Grid {
        var lo: Vec3 = @splat(0.0);
        var hi: Vec3 = @splat(0.0);
        if (points.len > 0) {
            lo = points[0];
            hi = points[0];
        }
        for (points) |p| {
            for (0..3) |k| {
                lo[k] = @min(lo[k], p[k]);
                hi[k] = @max(hi[k], p[k]);
            }
        }
        const extent = @max(hi[0] - lo[0], @max(hi[1] - lo[1], hi[2] - lo[2]));
        const per_axis = std.math.cbrt(2.0 * @as(f64, @floatFromInt(points.len)) + 1.0);
        var cell = @max(threshold, extent / per_axis);
        if (!(cell > 0.0)) cell = 1.0;

        var dims: [3]usize = undefined;
        for (0..3) |k| dims[k] = axisCell(hi[k] - lo[k], cell) + 1;
        const n_cells = dims[0] * dims[1] * dims[2];

        const order = try allocator.alloc(u32, points.len);
        errdefer allocator.free(order);
        const start = try allocator.alloc(usize, n_cells + 1);
        errdefer allocator.free(start);
        const cell_of = try allocator.alloc([3]usize, points.len);
        errdefer allocator.free(cell_of);
        const fill = try allocator.alloc(usize, n_cells);
        defer allocator.free(fill);
        var grid: Grid = .{ .dims = dims, .order = order, .start = start, .cell_of = cell_of };

        @memset(grid.start, 0);
        for (points, grid.cell_of) |p, *c| {
            for (0..3) |k| c[k] = @min(axisCell(p[k] - lo[k], cell), dims[k] - 1);
            grid.start[grid.flat(c.*) + 1] += 1;
        }
        for (1..grid.start.len) |c| grid.start[c] += grid.start[c - 1];
        // Stable counting sort: fill each cell in index order.
        @memcpy(fill, grid.start[0..n_cells]);
        for (grid.cell_of, 0..) |c, i| {
            const f = grid.flat(c);
            grid.order[fill[f]] = @intCast(i);
            fill[f] += 1;
        }
        return grid;
    }

    fn axisCell(offset: f64, cell: f64) usize {
        const x = @floor(offset / cell);
        return if (x > 0.0) @intFromFloat(x) else 0;
    }

    fn flat(self: Grid, c: [3]usize) usize {
        return (c[2] * self.dims[1] + c[1]) * self.dims[0] + c[0];
    }

    fn neighbors(self: *const Grid, points: []const Vec3, i: u32, threshold: f64) NeighborIterator {
        return .{ .grid = self, .points = points, .i = i, .threshold = threshold };
    }
};

/// Points `j > i` with `|p_i - p_j| <= threshold`, in no particular order.
const NeighborIterator = struct {
    grid: *const Grid,
    points: []const Vec3,
    i: u32,
    threshold: f64,
    /// Offset in the 3x3x3 block, 0..27.
    block: u8 = 0,
    pos: usize = 0,
    end: usize = 0,

    fn next(self: *NeighborIterator) ?Neighbor {
        const g = self.grid;
        const p = self.points[self.i];
        while (true) {
            while (self.pos < self.end) {
                const j = g.order[self.pos];
                self.pos += 1;
                if (j <= self.i) continue;
                const q = self.points[j];
                const dx = p[0] - q[0];
                const dy = p[1] - q[1];
                const dz = p[2] - q[2];
                const len = @sqrt(dx * dx + dy * dy + dz * dz);
                if (len <= self.threshold) return .{ .v = j, .len = len };
            }
            if (self.block == 27) return null;
            const b = self.block;
            self.block += 1;
            const home = g.cell_of[self.i];
            var c: [3]usize = undefined;
            const shift = [3]u8{ b % 3, (b / 3) % 3, b / 9 };
            var inside = true;
            for (0..3) |k| {
                // shift - 1 in {-1, 0, 1}, done without signed arithmetic.
                if (home[k] + shift[k] < 1 or home[k] + shift[k] - 1 >= g.dims[k]) {
                    inside = false;
                    break;
                }
                c[k] = home[k] + shift[k] - 1;
            }
            if (!inside) continue;
            const f = g.flat(c);
            self.pos = g.start[f];
            self.end = g.start[f + 1];
        }
    }
};

// ===== Tests =====

const testing = std.testing;
const inf = std.math.inf(f64);

fn countPersistent(pairs: []const persistence.Pair, dim: u8, min_persistence: f64) u32 {
    var n: u32 = 0;
    for (pairs) |p| {
        if (p.dim == dim and p.death - p.birth > min_persistence) n += 1;
    }
    return n;
}

fn findPersistent(pairs: []const persistence.Pair, dim: u8, min_persistence: f64) ?persistence.Pair {
    for (pairs) |p| {
        if (p.dim == dim and p.death - p.birth > min_persistence) return p;
    }
    return null;
}

const Rng = struct {
    state: u64,
    fn next(self: *Rng) f64 {
        self.state = self.state *% 6364136223846793005 +% 1442695040888963407;
        return @as(f64, @floatFromInt(self.state >> 11)) / @as(f64, 1 << 53);
    }
};

fn dist(a: Vec3, b: Vec3) f64 {
    const d = [3]f64{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
    return @sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
}

/// Faces precede cofaces, values are non-decreasing, every simplex's value
/// is its longest edge (0 for vertices), and the order is the
/// `sortFiltration` order.
fn expectValidFiltration(points: []const Vec3, f: Filtration) !void {
    var index: std.AutoHashMapUnmanaged([4]u32, u32) = .empty;
    defer index.deinit(testing.allocator);
    for (f.simplices, 0..) |s, i| {
        if (i > 0) {
            const prev = f.simplices[i - 1];
            try testing.expect(prev.value <= s.value);
            if (prev.value == s.value) try testing.expect(prev.dim <= s.dim);
        }
        const nv: usize = @as(usize, s.dim) + 1;
        var longest: f64 = 0.0;
        for (0..nv) |x| {
            for (x + 1..nv) |y| longest = @max(longest, dist(points[s.vertices[x]], points[s.vertices[y]]));
        }
        try testing.expectEqual(longest, s.value);
        if (s.dim > 0) {
            for (0..nv) |skip| {
                var key: [4]u32 = @splat(no_vertex);
                var m: usize = 0;
                for (0..nv) |k| {
                    if (k == skip) continue;
                    key[m] = s.vertices[k];
                    m += 1;
                }
                const face = index.get(key) orelse return error.TestUnexpectedResult;
                try testing.expect(face < i);
            }
        }
        try index.put(testing.allocator, s.vertices, @intCast(i));
    }
}

/// Brute-force clique counts for small inputs.
fn bruteCounts(points: []const Vec3, threshold: f64, max_dim: u8) Counts {
    const n = points.len;
    var c: Counts = .{ .vertices = @intCast(n) };
    for (0..n) |a| for (a + 1..n) |b| {
        if (dist(points[a], points[b]) > threshold) continue;
        c.edges += 1;
        if (max_dim < 2) continue;
        for (b + 1..n) |cc| {
            if (dist(points[a], points[cc]) > threshold or dist(points[b], points[cc]) > threshold) continue;
            c.triangles += 1;
            if (max_dim < 3) continue;
            for (cc + 1..n) |d| {
                if (dist(points[a], points[d]) > threshold or dist(points[b], points[d]) > threshold or
                    dist(points[cc], points[d]) > threshold) continue;
                c.tetrahedra += 1;
            }
        }
    };
    return c;
}

test "rips: points on a circle have one H1 bar" {
    const allocator = testing.allocator;
    const n = 12;
    var pts: [n]Vec3 = undefined;
    for (&pts, 0..) |*p, i| {
        const a = 2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / n;
        p.* = .{ @cos(a), @sin(a), 0.0 };
    }
    var an = try analyze(allocator, &pts, .{ .max_edge_length = inf, .max_dim = 2 });
    defer an.deinit(allocator);
    try expectValidFiltration(&pts, an.filtration);

    // Born with the shortest chords, filled once chords spanning a third of
    // the circle appear (Adamaszek-Adams: VR of 12 evenly spaced points is a
    // circle while chords span fewer than 4 steps).
    try testing.expectEqual(@as(u32, 1), countPersistent(an.homology.pairs, 1, 1e-9));
    const p = findPersistent(an.homology.pairs, 1, 1e-9).?;
    try testing.expectApproxEqAbs(2.0 * @sin(std.math.pi / 12.0), p.birth, 1e-12);
    try testing.expectApproxEqAbs(@sqrt(3.0), p.death, 1e-12);
    try testing.expectEqual([3]u32{ 1, 1, 0 }, an.betti(0.9));
    try testing.expectEqual([3]u32{ 12, 0, 0 }, an.betti(0.5));
    try testing.expectEqual([3]u32{ 1, 0, 0 }, an.betti(1.8));
}

test "rips: regular tetrahedron" {
    const allocator = testing.allocator;
    const pts = [_]Vec3{ .{ 1, 1, 1 }, .{ 1, -1, -1 }, .{ -1, 1, -1 }, .{ -1, -1, 1 } };
    const edge = @sqrt(8.0);

    var an = try analyze(allocator, &pts, .{ .max_edge_length = inf, .max_dim = 3 });
    defer an.deinit(allocator);
    try testing.expectEqual(Counts{ .vertices = 4, .edges = 6, .triangles = 4, .tetrahedra = 1 }, an.filtration.counts);
    try expectValidFiltration(&pts, an.filtration);
    for (an.filtration.simplices[4..]) |s| try testing.expectEqual(edge, s.value);
    // Everything beyond the first component dies at the edge length.
    for (an.homology.pairs) |q| {
        if (q.isEssential()) {
            try testing.expectEqual(@as(u8, 0), q.dim);
        } else {
            try testing.expectEqual(q.death - q.birth, @as(f64, if (q.dim == 0) edge else 0.0));
        }
    }
    try testing.expectEqual([3]u32{ 1, 0, 0 }, an.betti(edge));

    // Without the tetrahedron the hollow boundary is an (unkillable) H2
    // class: the top dimension is not meaningful.
    var hollow = try analyze(allocator, &pts, .{ .max_edge_length = inf, .max_dim = 2 });
    defer hollow.deinit(allocator);
    try testing.expectEqual(@as(usize, 14), hollow.filtration.simplices.len);
    try testing.expectEqual(@as(u32, 1), countPersistent(hollow.homology.pairs, 2, 1.0));
    try testing.expectEqual([3]u32{ 1, 0, 0 }, hollow.betti(edge));
}

test "rips: octahedron has an H2 bar" {
    const allocator = testing.allocator;
    const pts = [_]Vec3{ .{ 1, 0, 0 }, .{ -1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, -1, 0 }, .{ 0, 0, 1 }, .{ 0, 0, -1 } };
    var an = try analyze(allocator, &pts, .{ .max_edge_length = inf, .max_dim = 3 });
    defer an.deinit(allocator);
    try expectValidFiltration(&pts, an.filtration);
    // The 8 faces close up at sqrt(2); the diagonals (length 2) fill it.
    try testing.expectEqual(@as(u32, 1), countPersistent(an.homology.pairs, 2, 1e-9));
    const p = findPersistent(an.homology.pairs, 2, 1e-9).?;
    try testing.expectEqual(@sqrt(2.0), p.birth);
    try testing.expectEqual(@as(f64, 2.0), p.death);
    try testing.expectEqual(@as(u32, 0), countPersistent(an.homology.pairs, 1, 0.0));
    try testing.expectEqual([3]u32{ 1, 0, 1 }, an.betti(1.5));
    try testing.expectEqual([3]u32{ 1, 0, 0 }, an.betti(2.0));
}

test "rips: threshold is inclusive and truncates" {
    const allocator = testing.allocator;
    // Unit square: sides 1, diagonals sqrt(2).
    const pts = [_]Vec3{ .{ 0, 0, 0 }, .{ 1, 0, 0 }, .{ 1, 1, 0 }, .{ 0, 1, 0 } };

    var none_ = try build(allocator, &pts, .{ .max_edge_length = 0.0 });
    defer none_.deinit(allocator);
    try testing.expectEqual(Counts{ .vertices = 4 }, none_.counts);

    // Sides only: the loop never dies within the threshold.
    var square = try analyze(allocator, &pts, .{ .max_edge_length = 1.0 });
    defer square.deinit(allocator);
    try testing.expectEqual(Counts{ .vertices = 4, .edges = 4 }, square.filtration.counts);
    const open = findPersistent(square.homology.pairs, 1, 0.0).?;
    try testing.expectEqual(@as(f64, 1.0), open.birth);
    try testing.expect(open.isEssential());

    var filled = try analyze(allocator, &pts, .{ .max_edge_length = 1.5 });
    defer filled.deinit(allocator);
    try testing.expectEqual(Counts{ .vertices = 4, .edges = 6, .triangles = 4 }, filled.filtration.counts);
    const closed = findPersistent(filled.homology.pairs, 1, 0.0).?;
    try testing.expectEqual(@as(f64, 1.0), closed.birth);
    try testing.expectEqual(@sqrt(2.0), closed.death);

    // max_dim = 1 keeps the edges only.
    var skeleton = try build(allocator, &pts, .{ .max_edge_length = 1.5, .max_dim = 1 });
    defer skeleton.deinit(allocator);
    try testing.expectEqual(Counts{ .vertices = 4, .edges = 6 }, skeleton.counts);
}

test "rips: simplex limit" {
    const allocator = testing.allocator;
    const pts = [_]Vec3{ .{ 1, 1, 1 }, .{ 1, -1, -1 }, .{ -1, 1, -1 }, .{ -1, -1, 1 } };
    // 15 simplices in all.
    var exact = try build(allocator, &pts, .{ .max_edge_length = inf, .max_dim = 3, .max_simplices = 15 });
    exact.deinit(allocator);
    for ([_]usize{ 0, 3, 4, 10, 14 }) |limit| {
        try testing.expectError(error.TooManySimplices, build(allocator, &pts, .{
            .max_edge_length = inf,
            .max_dim = 3,
            .max_simplices = limit,
        }));
    }

    // 2000 points with no threshold would be about 1.3e12 tetrahedra; the
    // count stops at the limit long before.
    var rng = Rng{ .state = 7 };
    const many = try allocator.alloc(Vec3, 2000);
    defer allocator.free(many);
    for (many) |*p| p.* = .{ rng.next(), rng.next(), rng.next() };
    try testing.expectError(error.TooManySimplices, build(allocator, many, .{
        .max_edge_length = inf,
        .max_dim = 3,
        .max_simplices = 100_000,
    }));
    try testing.expectError(error.TooManySimplices, analyze(allocator, many, .{
        .max_edge_length = inf,
        .max_dim = 1,
        .max_simplices = 100_000,
    }));
}

test "rips: random clouds match brute force and are valid filtrations" {
    const allocator = testing.allocator;
    var rng = Rng{ .state = 2026 };
    var pts: [40]Vec3 = undefined;
    for (&pts) |*p| p.* = .{ rng.next() * 5.0, rng.next() * 5.0, rng.next() * 5.0 };
    for ([_]f64{ 0.3, 1.0, 1.7, 2.5, inf }) |threshold| {
        for ([_]u8{ 1, 2, 3 }) |max_dim| {
            var an = try analyze(allocator, &pts, .{ .max_edge_length = threshold, .max_dim = max_dim });
            defer an.deinit(allocator);
            try testing.expectEqual(bruteCounts(&pts, threshold, max_dim), an.filtration.counts);
            try expectValidFiltration(&pts, an.filtration);

            // Euler characteristic matches the Betti numbers below the top
            // dimension at every level where the complex is complete in
            // the dimensions that matter.
            if (max_dim == 3) {
                for ([_]f64{ 0.2, 0.8, 1.4, 2.0 }) |level| {
                    if (level > threshold) continue;
                    var chi: i64 = 0;
                    for (an.filtration.simplices) |s| {
                        if (s.value <= level) chi += if (s.dim % 2 == 0) 1 else -1;
                    }
                    var b3: i64 = 0;
                    for (an.homology.pairs) |q| {
                        if (q.dim == 3 and q.birth <= level and (q.isEssential() or q.death > level)) b3 += 1;
                    }
                    const b = persistence.betti(an.homology.pairs, level);
                    try testing.expectEqual(chi, @as(i64, b[0]) - @as(i64, b[1]) + @as(i64, b[2]) - b3);
                }
            }
        }
    }
}

test "rips: grid stays small for a tiny threshold over a large extent" {
    const allocator = testing.allocator;
    var rng = Rng{ .state = 11 };
    var pts: [300]Vec3 = undefined;
    for (&pts) |*p| p.* = .{ rng.next() * 1e6, rng.next() * 1e6, rng.next() * 1e6 };
    pts[1] = .{ pts[0][0] + 1e-4, pts[0][1], pts[0][2] };
    var f = try build(allocator, &pts, .{ .max_edge_length = 1e-3 });
    defer f.deinit(allocator);
    try testing.expectEqual(Counts{ .vertices = 300, .edges = 1 }, f.counts);
}

test "rips: duplicate points" {
    const allocator = testing.allocator;
    const pts = [_]Vec3{ .{ 0, 0, 0 }, .{ 2, 0, 0 }, .{ 0, 0, 0 }, .{ 2, 0, 0 }, .{ 1, 1, 0 } };
    var an = try analyze(allocator, &pts, .{ .max_edge_length = 3.0, .max_dim = 3 });
    defer an.deinit(allocator);
    try expectValidFiltration(&pts, an.filtration);
    try testing.expectEqual(bruteCounts(&pts, 3.0, 3), an.filtration.counts);
    // Coincident points merge at 0; three distinct places remain.
    try testing.expectEqual([3]u32{ 3, 0, 0 }, an.betti(0.0));
    try testing.expectEqual([3]u32{ 1, 0, 0 }, an.betti(2.0));
    // Two bars of length sqrt(2) plus the essential one; the duplicates give
    // zero-length bars only.
    try testing.expectEqual(@as(u32, 3), countPersistent(an.homology.pairs, 0, 0.0));

    // All points identical.
    const same: [5]Vec3 = @splat(.{ 3, 3, 3 });
    var s = try analyze(allocator, &same, .{ .max_edge_length = 0.0, .max_dim = 3 });
    defer s.deinit(allocator);
    try testing.expectEqual(Counts{ .vertices = 5, .edges = 10, .triangles = 10, .tetrahedra = 5 }, s.filtration.counts);
    try testing.expectEqual([3]u32{ 1, 0, 0 }, s.betti(0.0));
}

test "rips: invalid input and empty input" {
    const allocator = testing.allocator;
    const pts = [_]Vec3{ .{ 0, 0, 0 }, .{ 1, 0, 0 } };
    try testing.expectError(error.InvalidOptions, build(allocator, &pts, .{ .max_edge_length = 1.0, .max_dim = 0 }));
    try testing.expectError(error.InvalidOptions, build(allocator, &pts, .{ .max_edge_length = 1.0, .max_dim = 4 }));
    try testing.expectError(error.InvalidOptions, build(allocator, &pts, .{ .max_edge_length = -1.0 }));
    try testing.expectError(error.InvalidOptions, build(allocator, &pts, .{ .max_edge_length = std.math.nan(f64) }));
    const bad = [_]Vec3{ .{ 0, 0, 0 }, .{ inf, 0, 0 } };
    try testing.expectError(error.InvalidPoint, build(allocator, &bad, .{ .max_edge_length = 1.0 }));

    var empty = try analyze(allocator, &.{}, .{ .max_edge_length = inf, .max_dim = 3 });
    defer empty.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), empty.filtration.simplices.len);
    try testing.expectEqual(@as(usize, 0), empty.homology.pairs.len);
}
