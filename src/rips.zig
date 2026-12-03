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
//!
//! There are two ways to get the persistence pairs:
//!
//! - `build` / `analyze` materialise the filtration and reduce its boundary
//!   matrix with `persistence.compute`. Every pair has a filtration index,
//!   which representative cycles and Laplacians need.
//! - `pairs` never stores the complex. It follows Ripser (Bauer 2021):
//!   simplices are numbered by the combinatorial number system and their
//!   cofaces enumerated from the edge graph on demand; H0 comes from
//!   union-find over the sorted edges; dimensions >= 1 are reduced as
//!   persistent cohomology with clearing, implicit (recomputed) coboundary
//!   columns, and zero-persistence apparent and emergent pairs are
//!   recognised without reducing or storing anything. Only the edges, the
//!   graph, the columns of the dimension being reduced and the non-trivial
//!   pairs are stored. See `pairs` for what it returns and guarantees.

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
    /// are clamped. Not used by `pairs`.
    max_simplices: usize = default_max_simplices,
    /// `pairs` only: the most edges, and separately the most columns of one
    /// dimension, that it stores (see `pairs`). Above either it fails with
    /// `error.TooManySimplices`.
    max_stored: usize = default_max_stored,
};

/// Default for `Options.max_stored`. Edges take 24 bytes each (the sorted
/// edge list plus both adjacency entries) and columns 16, so this caps each
/// of those at about 1.2 GB; the pivot table and the reduction's working
/// columns come on top.
pub const default_max_stored: usize = 50_000_000;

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
    try validate(points, options);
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

fn validate(points: []const Vec3, options: Options) error{ InvalidOptions, InvalidPoint }!void {
    if (options.max_dim < 1 or options.max_dim > 3) return error.InvalidOptions;
    if (std.math.isNan(options.max_edge_length) or options.max_edge_length < 0.0) return error.InvalidOptions;
    for (points) |p| {
        for (p) |x| if (!std.math.isFinite(x)) return error.InvalidPoint;
    }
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

// ===== Persistence without materialising the complex =====

/// A persistence pair from `pairs`, with the vertices of its birth and death
/// simplices instead of filtration indices.
pub const Pair = struct {
    /// Homology dimension: the dimension of the birth simplex.
    dim: u8,
    birth: f64,
    /// `std.math.inf(f64)` for essential classes.
    death: f64,
    /// Vertices of the birth simplex, ascending; `dim + 1` are used and the
    /// rest are `no_vertex`.
    birth_vertices: [4]u32,
    /// Vertices of the death simplex, ascending (`dim + 2` used), or all
    /// `no_vertex` for an essential class.
    death_vertices: [4]u32,

    pub fn isEssential(self: Pair) bool {
        return self.death_vertices[0] == no_vertex;
    }

    pub fn birthSimplex(self: Pair) Simplex {
        return .{ .dim = self.dim, .vertices = self.birth_vertices, .value = self.birth };
    }

    /// Null for an essential class.
    pub fn deathSimplex(self: Pair) ?Simplex {
        if (self.isEssential()) return null;
        return .{ .dim = self.dim + 1, .vertices = self.death_vertices, .value = self.death };
    }

    fn lessThan(_: void, a: Pair, b: Pair) bool {
        if (a.dim != b.dim) return a.dim < b.dim;
        if (a.birth != b.birth) return a.birth < b.birth;
        if (a.death != b.death) return a.death < b.death;
        const ka = a.birth_vertices ++ a.death_vertices;
        const kb = b.birth_vertices ++ b.death_vertices;
        return std.mem.order(u32, &ka, &kb) == .lt;
    }
};

pub const PairsError = error{
    /// `max_dim` outside 1..3, or `max_edge_length` negative or NaN.
    InvalidOptions,
    /// A coordinate is NaN or infinite.
    InvalidPoint,
    /// Simplex numbers of dimension `max_dim` do not fit in 64 bits (more
    /// than about 145 000 points with `max_dim = 3`).
    TooManyPoints,
    /// More edges, or more columns in one dimension, than
    /// `Options.max_stored`.
    TooManySimplices,
    OutOfMemory,
};

/// Persistence pairs of the Rips filtration of `points` with Z/2
/// coefficients, computed without building the filtration (see the module
/// comment for the method).
///
/// Returned, sorted by dimension, birth, death (then vertices):
///
/// - only dimensions below `max_dim`, the ones that are meaningful (the
///   pairs `analyze` reports for dimension `max_dim` are not produced);
/// - only pairs with `death > birth` and essential classes
///   (`death == inf`). Zero-persistence pairs are left out, as Ripser does.
///
/// Guarantee: the multiset of (dim, birth, death) equals that of
/// `analyze(...).homology.pairs` restricted to `dim < max_dim` and
/// `death > birth`, bit for bit. Values are computed with the same
/// expression (`@sqrt` of the squared distance), and a persistence diagram
/// does not depend on how simplices of equal value are ordered. The birth
/// and death simplices are deterministic but may differ from `analyze`'s
/// among simplices of equal value: within a dimension this filtration
/// orders simplices by value and then by descending combinatorial index
/// (Ripser's order), while `analyze` orders them lexicographically, and
/// vertices are older the lower their index (so H0 follows the elder rule
/// with that order). Each simplex's value is its diameter, exactly.
///
/// Memory: the edge list is checked against `Options.max_stored` before it
/// is allocated, and so is the column list of each dimension as it is
/// assembled; `Options.max_simplices` is not used. What is stored is about
/// 24 bytes per edge, 16 per column of the dimension being reduced, and per
/// non-trivial pair a pivot table entry plus its (usually short) column of
/// the reduction matrix. The working coboundary of a column is not bounded.
pub fn pairs(allocator: Allocator, points: []const Vec3, options: Options) PairsError![]Pair {
    try validate(points, options);
    var out: std.ArrayList(Pair) = .empty;
    errdefer out.deinit(allocator);
    if (points.len == 0) return out.toOwnedSlice(allocator);
    if (points.len >= no_vertex) return error.TooManyPoints;

    var cx = try Complex.init(allocator, points, options);
    defer cx.deinit(allocator);

    var columns = try cx.zeroDimension(allocator, options, &out);
    defer allocator.free(columns);

    var pivots: PivotMap = .empty;
    defer pivots.deinit(allocator);
    var k: usize = 1;
    while (k < options.max_dim) : (k += 1) {
        if (k > 1) {
            const next = try cx.assembleColumns(allocator, k, &pivots, options.max_stored);
            allocator.free(columns);
            columns = next;
        }
        pivots.clearRetainingCapacity();
        // Cohomology is reduced from the end of the filtration.
        std.sort.pdq(Entry, columns, {}, Entry.after);
        try cx.reduce(allocator, k, columns, &pivots, &out);
    }

    const result = try out.toOwnedSlice(allocator);
    std.sort.pdq(Pair, result, {}, Pair.lessThan);
    return result;
}

/// A simplex by its value and combinatorial index: the k-simplex with
/// vertices u_0 > u_1 > ... > u_k has index sum_t C(u_t, k + 1 - t).
const Entry = struct {
    diam: f64,
    index: u64,

    /// Filtration order within a dimension: by value, then descending index.
    fn before(a: Entry, b: Entry) bool {
        if (a.diam != b.diam) return a.diam < b.diam;
        return a.index > b.index;
    }

    fn after(_: void, a: Entry, b: Entry) bool {
        return before(b, a);
    }

    fn beforeCtx(_: void, a: Entry, b: Entry) bool {
        return before(a, b);
    }
};

/// A reduced column of the dimension being processed, by its pivot: the
/// column's simplex and its column of the reduction matrix (the other
/// simplices whose coboundaries were added) in `Complex.reduce`'s store.
const Reduced = struct {
    sigma: u64,
    start: usize,
    len: usize,
};

const PivotMap = std.AutoHashMapUnmanaged(u64, Reduced);

/// Vertices of a simplex, descending, `no_vertex` past the end.
const Vertices = [4]u32;

fn ascending(v: Vertices, count: usize) Vertices {
    var out: Vertices = @splat(no_vertex);
    for (0..count) |t| out[t] = v[count - 1 - t];
    return out;
}

/// The Rips graph plus what is needed to enumerate simplices implicitly.
const Complex = struct {
    points: []const Vec3,
    threshold: f64,
    n: u32,
    /// `binom[j * stride + v] = C(v, j)` for `j <= max_dim + 1`, `v <= n`.
    binom: []u64,
    stride: usize,
    /// `nbr[off[v]..off[v + 1]]`: all neighbours of `v`, descending.
    off: []usize,
    nbr: []u32,
    /// Edges in filtration order; freed by `zeroDimension`.
    edges: []Entry,

    fn deinit(self: *Complex, allocator: Allocator) void {
        allocator.free(self.binom);
        allocator.free(self.off);
        allocator.free(self.nbr);
        allocator.free(self.edges);
        self.* = undefined;
    }

    fn init(allocator: Allocator, points: []const Vec3, options: Options) PairsError!Complex {
        const n: u32 = @intCast(points.len);
        const stride: usize = @as(usize, n) + 1;
        const rows: usize = @as(usize, options.max_dim) + 2;
        const binom = try allocator.alloc(u64, rows * stride);
        errdefer allocator.free(binom);
        for (0..rows) |j| {
            for (0..stride) |v| {
                binom[j * stride + v] = if (j == 0) 1 else if (v == 0) 0 else blk: {
                    const sum = @addWithOverflow(binom[(j - 1) * stride + v - 1], binom[j * stride + v - 1]);
                    if (sum[1] != 0) return error.TooManyPoints;
                    break :blk sum[0];
                };
            }
        }

        const threshold = options.max_edge_length;
        var grid = try Grid.init(allocator, points, threshold);
        defer grid.deinit(allocator);

        const off = try allocator.alloc(usize, stride);
        errdefer allocator.free(off);
        @memset(off, 0);
        // Count first, so an oversized graph fails before it is stored.
        var n_edges: usize = 0;
        for (0..n) |i| {
            var it = grid.neighbors(points, @intCast(i), threshold);
            while (it.next()) |e| {
                off[i + 1] += 1;
                off[e.v + 1] += 1;
                n_edges += 1;
                if (n_edges > options.max_stored) return error.TooManySimplices;
            }
        }
        for (1..stride) |v| off[v] += off[v - 1];

        const nbr = try allocator.alloc(u32, 2 * n_edges);
        errdefer allocator.free(nbr);
        const edges = try allocator.alloc(Entry, n_edges);
        errdefer allocator.free(edges);
        const fill = try allocator.dupe(usize, off[0..n]);
        defer allocator.free(fill);

        var self: Complex = .{
            .points = points,
            .threshold = threshold,
            .n = n,
            .binom = binom,
            .stride = stride,
            .off = off,
            .nbr = nbr,
            .edges = edges,
        };
        var m: usize = 0;
        for (0..n) |i| {
            var it = grid.neighbors(points, @intCast(i), threshold);
            while (it.next()) |e| : (m += 1) {
                nbr[fill[i]] = e.v;
                fill[i] += 1;
                nbr[fill[e.v]] = @intCast(i);
                fill[e.v] += 1;
                edges[m] = .{ .diam = e.len, .index = self.choose(e.v, 2) + @as(u64, i) };
            }
        }
        std.debug.assert(m == n_edges);
        for (0..n) |v| std.sort.pdq(u32, nbr[off[v]..off[v + 1]], {}, std.sort.desc(u32));
        std.sort.pdq(Entry, edges, {}, Entry.beforeCtx);
        return self;
    }

    fn choose(self: *const Complex, v: u32, j: usize) u64 {
        return self.binom[j * self.stride + v];
    }

    fn neighbors(self: *const Complex, v: u32) []const u32 {
        return self.nbr[self.off[v]..self.off[v + 1]];
    }

    /// Squared distance, with the same expression as `NeighborIterator`.
    fn sq(self: *const Complex, a: u32, b: u32) f64 {
        const p = self.points[a];
        const q = self.points[b];
        const dx = p[0] - q[0];
        const dy = p[1] - q[1];
        const dz = p[2] - q[2];
        return dx * dx + dy * dy + dz * dz;
    }

    /// Largest squared edge length; its square root is the diameter, equal
    /// to the longest of the `@sqrt` edge lengths since `@sqrt` is monotone.
    fn maxSq(self: *const Complex, v: []const u32) f64 {
        var m: f64 = 0.0;
        for (v, 0..) |a, x| {
            for (v[x + 1 ..]) |b| m = @max(m, self.sq(a, b));
        }
        return m;
    }

    fn encode(self: *const Complex, v: Vertices, dim: usize) u64 {
        var index: u64 = 0;
        for (0..dim + 1) |t| index += self.choose(v[t], dim + 1 - t);
        return index;
    }

    fn decode(self: *const Complex, index: u64, dim: usize) Vertices {
        var out: Vertices = @splat(no_vertex);
        var rest = index;
        var hi: u32 = self.n;
        for (0..dim + 1) |t| {
            const j = dim + 1 - t;
            // Largest v < hi with C(v, j) <= rest; C(j - 1, j) = 0.
            var lo: u32 = @intCast(j - 1);
            var top = hi;
            while (top - lo > 1) {
                const mid = lo + (top - lo) / 2;
                if (self.choose(mid, j) <= rest) lo = mid else top = mid;
            }
            out[t] = lo;
            rest -= self.choose(lo, j);
            hi = lo;
        }
        return out;
    }

    /// Cofaces of the `dim`-simplex `v` (descending vertices) within the
    /// threshold, in descending index order.
    fn cofaces(self: *const Complex, v: Vertices, dim: usize) Cofaces {
        var list = self.neighbors(v[0]);
        for (v[1 .. dim + 1]) |u| {
            const l = self.neighbors(u);
            if (l.len < list.len) list = l;
        }
        return .{
            .cx = self,
            .verts = v,
            .dim = dim,
            .sq_max = self.maxSq(v[0 .. dim + 1]),
            .list = list,
            .below = self.encode(v, dim),
        };
    }

    /// The latest facet of `tau` if it has the same value as `tau`: among
    /// facets of equal value, the one with the smallest index.
    fn zeroPivotFacet(self: *const Complex, tau: Entry, dim: usize) ?Entry {
        const v = self.decode(tau.index, dim);
        // Dropping larger vertices first gives ascending facet indices.
        for (0..dim + 1) |drop| {
            var f: Vertices = @splat(no_vertex);
            var m: usize = 0;
            for (0..dim + 1) |t| {
                if (t == drop) continue;
                f[m] = v[t];
                m += 1;
            }
            const d = @sqrt(self.maxSq(f[0..dim]));
            if (d == tau.diam) return .{ .diam = d, .index = self.encode(f, dim - 1) };
        }
        return null;
    }

    /// The earliest coface of `sigma` if it has the same value as `sigma`.
    fn zeroPivotCoface(self: *const Complex, sigma: Entry, dim: usize) ?Entry {
        var it = self.cofaces(self.decode(sigma.index, dim), dim);
        while (it.next()) |c| {
            if (c.diam == sigma.diam) return c;
        }
        return null;
    }

    /// If (sigma, coface) is an apparent pair of zero persistence (the
    /// coface is sigma's earliest coface and sigma its latest facet, at the
    /// same value), the coface.
    fn zeroApparentCoface(self: *const Complex, sigma: Entry, dim: usize) ?Entry {
        const c = self.zeroPivotCoface(sigma, dim) orelse return null;
        const f = self.zeroPivotFacet(c, dim + 1) orelse return null;
        return if (f.index == sigma.index) c else null;
    }

    /// If (facet, tau) is an apparent pair of zero persistence, the facet.
    fn zeroApparentFacet(self: *const Complex, tau: Entry, dim: usize) ?Entry {
        const f = self.zeroPivotFacet(tau, dim) orelse return null;
        const c = self.zeroPivotCoface(f, dim - 1) orelse return null;
        return if (c.index == tau.index) f else null;
    }

    /// H0 by union-find over the edges in filtration order. Returns the
    /// columns for dimension 1: edges that close a cycle and are not in a
    /// zero-persistence apparent pair (empty if `max_dim == 1`). Frees the
    /// edge list.
    fn zeroDimension(self: *Complex, allocator: Allocator, options: Options, out: *std.ArrayList(Pair)) PairsError![]Entry {
        // Each component is rooted at its oldest (lowest) vertex.
        const parent = try allocator.alloc(u32, self.n);
        defer allocator.free(parent);
        for (parent, 0..) |*p, v| p.* = @intCast(v);

        var columns: std.ArrayList(Entry) = .empty;
        errdefer columns.deinit(allocator);
        for (self.edges) |e| {
            const v = self.decode(e.index, 1);
            const ra = find(parent, v[0]);
            const rb = find(parent, v[1]);
            if (ra == rb) {
                if (options.max_dim >= 2 and self.zeroApparentCoface(e, 1) == null) {
                    try columns.append(allocator, e);
                }
                continue;
            }
            const young = @max(ra, rb);
            parent[young] = @min(ra, rb);
            if (e.diam > 0.0) try out.append(allocator, .{
                .dim = 0,
                .birth = 0.0,
                .death = e.diam,
                .birth_vertices = .{ young, no_vertex, no_vertex, no_vertex },
                .death_vertices = ascending(v, 2),
            });
        }
        for (parent, 0..) |p, v| {
            if (p != v) continue;
            try out.append(allocator, .{
                .dim = 0,
                .birth = 0.0,
                .death = inf_value,
                .birth_vertices = .{ @intCast(v), no_vertex, no_vertex, no_vertex },
                .death_vertices = @splat(no_vertex),
            });
        }
        allocator.free(self.edges);
        self.edges = &.{};
        return columns.toOwnedSlice(allocator);
    }

    fn find(parent: []u32, v: u32) u32 {
        var x = v;
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    /// Columns for dimension `dim` (only 2 occurs, as `max_dim <= 3`): its
    /// simplices that are not paired with a (dim-1)-simplex, either in
    /// `pivots` (dimension dim - 1's pairs) or as a zero-persistence
    /// apparent pair, and are not the birth of a zero-persistence apparent
    /// pair.
    fn assembleColumns(self: *const Complex, allocator: Allocator, dim: usize, pivots: *const PivotMap, max_stored: usize) PairsError![]Entry {
        std.debug.assert(dim == 2);
        var columns: std.ArrayList(Entry) = .empty;
        errdefer columns.deinit(allocator);
        for (0..self.n) |a_index| {
            const a: u32 = @intCast(a_index);
            const list = self.neighbors(a);
            var n_up: usize = 0;
            while (n_up < list.len and list[n_up] > a) n_up += 1;
            const up = list[0..n_up];
            for (up, 0..) |c, x| {
                for (up[x + 1 ..]) |b| {
                    const v: Vertices = .{ c, b, a, no_vertex };
                    const d = @sqrt(self.maxSq(v[0..3]));
                    if (!(d <= self.threshold)) continue;
                    const t: Entry = .{ .diam = d, .index = self.encode(v, 2) };
                    if (pivots.contains(t.index)) continue;
                    if (self.zeroApparentFacet(t, 2) != null) continue;
                    if (self.zeroApparentCoface(t, 2) != null) continue;
                    if (columns.items.len >= max_stored) return error.TooManySimplices;
                    try columns.append(allocator, t);
                }
            }
        }
        return columns.toOwnedSlice(allocator);
    }

    fn pushCoboundary(self: *const Complex, allocator: Allocator, heap: *Heap, index: u64, dim: usize) PairsError!void {
        var it = self.cofaces(self.decode(index, dim), dim);
        while (it.next()) |c| try heap.push(allocator, c);
    }

    /// Reduce the coboundary columns of dimension `dim` (sorted from the
    /// end of the filtration), appending the pairs with `death > birth` and
    /// the essential classes to `out`, and recording every pair found by
    /// reduction in `pivots` (keyed by its (dim+1)-simplex).
    fn reduce(
        self: *const Complex,
        allocator: Allocator,
        dim: usize,
        columns: []const Entry,
        pivots: *PivotMap,
        out: *std.ArrayList(Pair),
    ) PairsError!void {
        var heap: Heap = .{};
        defer heap.items.deinit(allocator);
        var work: std.ArrayList(u64) = .empty;
        defer work.deinit(allocator);
        // Columns of the reduction matrix, concatenated.
        var store: std.ArrayList(u64) = .empty;
        defer store.deinit(allocator);

        for (columns) |sigma| {
            heap.items.clearRetainingCapacity();
            work.clearRetainingCapacity();

            // Emergent pair: the earliest coface has sigma's value and is
            // nobody's pivot yet, so the column needs no reduction.
            var pivot: ?Entry = null;
            var emergent = false;
            {
                var it = self.cofaces(self.decode(sigma.index, dim), dim);
                var check = true;
                while (it.next()) |c| {
                    if (check and c.diam == sigma.diam) {
                        if (!pivots.contains(c.index) and self.zeroApparentFacet(c, dim + 1) == null) {
                            pivot = c;
                            emergent = true;
                            break;
                        }
                        check = false;
                    }
                    try heap.push(allocator, c);
                }
                if (!emergent) pivot = heap.getPivot();
            }

            while (true) {
                const p = pivot orelse {
                    try out.append(allocator, .{
                        .dim = @intCast(dim),
                        .birth = sigma.diam,
                        .death = inf_value,
                        .birth_vertices = ascending(self.decode(sigma.index, dim), dim + 1),
                        .death_vertices = @splat(no_vertex),
                    });
                    break;
                };
                if (!emergent) {
                    if (pivots.get(p.index)) |r| {
                        try work.append(allocator, r.sigma);
                        try work.appendSlice(allocator, store.items[r.start..][0..r.len]);
                        try self.pushCoboundary(allocator, &heap, r.sigma, dim);
                        for (store.items[r.start..][0..r.len]) |s| try self.pushCoboundary(allocator, &heap, s, dim);
                        pivot = heap.getPivot();
                        continue;
                    }
                    if (self.zeroApparentFacet(p, dim + 1)) |f| {
                        // The apparent pair's column is its plain coboundary.
                        try work.append(allocator, f.index);
                        try self.pushCoboundary(allocator, &heap, f.index, dim);
                        pivot = heap.getPivot();
                        continue;
                    }
                }
                if (p.diam > sigma.diam) try out.append(allocator, .{
                    .dim = @intCast(dim),
                    .birth = sigma.diam,
                    .death = p.diam,
                    .birth_vertices = ascending(self.decode(sigma.index, dim), dim + 1),
                    .death_vertices = ascending(self.decode(p.index, dim + 1), dim + 2),
                });
                // Z/2: simplices added an even number of times cancel.
                std.sort.pdq(u64, work.items, {}, std.sort.asc(u64));
                const start = store.items.len;
                var i: usize = 0;
                while (i < work.items.len) {
                    var j = i + 1;
                    while (j < work.items.len and work.items[j] == work.items[i]) j += 1;
                    if ((j - i) % 2 == 1) try store.append(allocator, work.items[i]);
                    i = j;
                }
                try pivots.put(allocator, p.index, .{ .sigma = sigma.index, .start = start, .len = store.items.len - start });
                break;
            }
        }
    }
};

const inf_value = std.math.inf(f64);

/// Enumerates the cofaces of a simplex by adding each neighbour `w` of its
/// lowest-degree vertex, in descending order of `w` and so of the coface
/// index. The index of the coface is maintained incrementally: vertices of
/// the simplex above `w` move up one position in the combinatorial number.
const Cofaces = struct {
    cx: *const Complex,
    verts: Vertices,
    dim: usize,
    sq_max: f64,
    list: []const u32,
    pos: usize = 0,
    /// Vertices of the simplex above the current `w`.
    p: usize = 0,
    /// Index terms of `verts[0..p]` at their positions in the coface.
    above: u64 = 0,
    /// Index terms of `verts[p..]`, unchanged positions.
    below: u64,

    fn next(self: *Cofaces) ?Entry {
        const cx = self.cx;
        const k = self.dim;
        while (self.pos < self.list.len) {
            const w = self.list[self.pos];
            self.pos += 1;
            while (self.p <= k and self.verts[self.p] > w) {
                const u = self.verts[self.p];
                self.above += cx.choose(u, k + 2 - self.p);
                self.below -= cx.choose(u, k + 1 - self.p);
                self.p += 1;
            }
            if (self.p <= k and self.verts[self.p] == w) continue;
            var m = self.sq_max;
            for (self.verts[0 .. k + 1]) |u| m = @max(m, cx.sq(u, w));
            const d = @sqrt(m);
            if (!(d <= cx.threshold)) continue;
            return .{ .diam = d, .index = self.above + cx.choose(w, k + 2 - self.p) + self.below };
        }
        return null;
    }
};

/// Binary heap of coboundary entries with the earliest (in filtration
/// order) on top; equal entries cancel in pairs when popped.
const Heap = struct {
    items: std.ArrayList(Entry) = .empty,

    fn push(self: *Heap, allocator: Allocator, e: Entry) error{OutOfMemory}!void {
        try self.items.append(allocator, e);
        const a = self.items.items;
        var i = a.len - 1;
        while (i > 0) {
            const parent = (i - 1) / 2;
            if (!Entry.before(a[i], a[parent])) break;
            std.mem.swap(Entry, &a[i], &a[parent]);
            i = parent;
        }
    }

    fn popTop(self: *Heap) Entry {
        const a = self.items.items;
        const top = a[0];
        const last = self.items.pop().?;
        const len = self.items.items.len;
        if (len == 0) return top;
        a[0] = last;
        var i: usize = 0;
        while (true) {
            const l = 2 * i + 1;
            if (l >= len) break;
            var c = l;
            if (l + 1 < len and Entry.before(a[l + 1], a[l])) c = l + 1;
            if (!Entry.before(a[c], a[i])) break;
            std.mem.swap(Entry, &a[i], &a[c]);
            i = c;
        }
        return top;
    }

    /// Remove and return the earliest entry that does not cancel.
    fn popPivot(self: *Heap) ?Entry {
        while (self.items.items.len > 0) {
            const p = self.popTop();
            if (self.items.items.len == 0 or self.items.items[0].index != p.index) return p;
            _ = self.popTop();
        }
        return null;
    }

    /// The earliest entry that does not cancel, left in the heap.
    fn getPivot(self: *Heap) ?Entry {
        const p = self.popPivot() orelse return null;
        // A pop never releases capacity, so the push back cannot fail.
        self.items.appendAssumeCapacity(p);
        const a = self.items.items;
        var i = a.len - 1;
        while (i > 0) {
            const parent = (i - 1) / 2;
            if (!Entry.before(a[i], a[parent])) break;
            std.mem.swap(Entry, &a[i], &a[parent]);
            i = parent;
        }
        return p;
    }
};

// ===== Tests =====

const testing = std.testing;
const inf = std.math.inf(f64);

fn countPersistent(list: []const persistence.Pair, dim: u8, min_persistence: f64) u32 {
    var n: u32 = 0;
    for (list) |p| {
        if (p.dim == dim and p.death - p.birth > min_persistence) n += 1;
    }
    return n;
}

fn findPersistent(list: []const persistence.Pair, dim: u8, min_persistence: f64) ?persistence.Pair {
    for (list) |p| {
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

// ----- `pairs` against `analyze` -----

const Bar = struct { dim: u8, birth: f64, death: f64 };

fn diameterOf(points: []const Vec3, v: [4]u32, count: usize) f64 {
    var d: f64 = 0.0;
    for (0..count) |x| {
        for (x + 1..count) |y| d = @max(d, dist(points[v[x]], points[v[y]]));
    }
    return d;
}

fn expectVertices(points: []const Vec3, v: [4]u32, count: usize, value: f64) !void {
    for (0..4) |t| {
        if (t < count) {
            try testing.expect(v[t] < points.len);
            if (t > 0) try testing.expect(v[t - 1] < v[t]);
        } else {
            try testing.expectEqual(no_vertex, v[t]);
        }
    }
    try testing.expectEqual(value, diameterOf(points, v, count));
}

/// `pairs` gives exactly `analyze`'s diagram below `max_dim` without the
/// zero-persistence pairs, and every pair's simplices have its values.
/// Returns the number of pairs.
fn expectFastMatches(points: []const Vec3, threshold: f64, max_dim: u8) !usize {
    const a = testing.allocator;
    const options: Options = .{ .max_edge_length = threshold, .max_dim = max_dim };
    var an = try analyze(a, points, options);
    defer an.deinit(a);
    const fast = try pairs(a, points, options);
    defer a.free(fast);

    var expected: std.ArrayList(Bar) = .empty;
    defer expected.deinit(a);
    for (an.homology.pairs) |p| {
        if (p.dim >= max_dim or !(p.death > p.birth)) continue;
        try expected.append(a, .{ .dim = p.dim, .birth = p.birth, .death = p.death });
    }
    try testing.expectEqual(expected.items.len, fast.len);
    for (expected.items, fast) |e, f| {
        try testing.expectEqual(e.dim, f.dim);
        try testing.expectEqual(e.birth, f.birth);
        try testing.expectEqual(e.death, f.death);
    }
    for (fast, 0..) |f, i| {
        if (i > 0) try testing.expect(!Pair.lessThan({}, f, fast[i - 1]));
        try expectVertices(points, f.birth_vertices, @as(usize, f.dim) + 1, f.birth);
        try testing.expectEqual(f.birth, f.birthSimplex().value);
        if (f.isEssential()) {
            try testing.expectEqual(inf, f.death);
            try testing.expectEqual(@as(?Simplex, null), f.deathSimplex());
        } else {
            try expectVertices(points, f.death_vertices, @as(usize, f.dim) + 2, f.death);
            try testing.expectEqual(f.dim + 1, f.deathSimplex().?.dim);
        }
    }
    return fast.len;
}

test "rips pairs: random clouds match analyze" {
    var total: usize = 0;
    for ([_]u64{ 1, 2, 3, 4, 5, 6 }) |seed| {
        var rng = Rng{ .state = seed };
        for ([_]usize{ 6, 15, 30, 50 }) |n| {
            var buf: [50]Vec3 = undefined;
            const pts = buf[0..n];
            for (pts) |*p| p.* = .{ rng.next() * 5.0, rng.next() * 5.0, rng.next() * 5.0 };
            for ([_]f64{ 0.8, 1.5, 2.5, 4.0, inf }) |threshold| {
                if (n > 30 and threshold > 2.5) continue;
                for ([_]u8{ 1, 2, 3 }) |max_dim| total += try expectFastMatches(pts, threshold, max_dim);
            }
        }
    }
    try testing.expect(total > 1000);
}

test "rips pairs: lattices and integer clouds with many equal distances" {
    // 4 x 4 x 3 unit lattice.
    var lattice: [48]Vec3 = undefined;
    for (&lattice, 0..) |*p, i| p.* = .{ @floatFromInt(i % 4), @floatFromInt((i / 4) % 4), @floatFromInt(i / 16) };
    for ([_]f64{ 0.0, 1.0, @sqrt(2.0), 1.5, @sqrt(3.0), 2.0 }) |threshold| {
        for ([_]u8{ 1, 2, 3 }) |max_dim| _ = try expectFastMatches(&lattice, threshold, max_dim);
    }
    // A small lattice without a threshold.
    for ([_]u8{ 1, 2, 3 }) |max_dim| _ = try expectFastMatches(lattice[0..16], inf, max_dim);

    // Random points on a coarse integer grid: duplicates and ties.
    for ([_]u64{ 10, 11, 12, 13 }) |seed| {
        var rng = Rng{ .state = seed };
        var pts: [25]Vec3 = undefined;
        for (&pts) |*p| p.* = .{ @floor(rng.next() * 4.0), @floor(rng.next() * 4.0), @floor(rng.next() * 3.0) };
        for ([_]f64{ 1.0, @sqrt(2.0), 2.0, @sqrt(5.0), inf }) |threshold| {
            for ([_]u8{ 1, 2, 3 }) |max_dim| _ = try expectFastMatches(&pts, threshold, max_dim);
        }
    }
}

test "rips pairs: degenerate inputs" {
    const a = testing.allocator;
    const empty = try pairs(a, &.{}, .{ .max_edge_length = inf, .max_dim = 3 });
    defer a.free(empty);
    try testing.expectEqual(@as(usize, 0), empty.len);

    const one = [_]Vec3{.{ 1, 2, 3 }};
    const two = [_]Vec3{ .{ 0, 0, 0 }, .{ 0, 0, 2 } };
    const same: [6]Vec3 = @splat(.{ 3, 3, 3 });
    const dup = [_]Vec3{ .{ 0, 0, 0 }, .{ 2, 0, 0 }, .{ 0, 0, 0 }, .{ 2, 0, 0 }, .{ 1, 1, 0 }, .{ 1, 1, 0 } };
    var line: [7]Vec3 = undefined;
    for (&line, 0..) |*p, i| p.* = .{ @floatFromInt(i), 0, 0 };
    const tet = [_]Vec3{ .{ 1, 1, 1 }, .{ 1, -1, -1 }, .{ -1, 1, -1 }, .{ -1, -1, 1 } };
    const oct = [_]Vec3{ .{ 1, 0, 0 }, .{ -1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, -1, 0 }, .{ 0, 0, 1 }, .{ 0, 0, -1 } };
    var circle: [12]Vec3 = undefined;
    for (&circle, 0..) |*p, i| {
        const t = 2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / 12.0;
        p.* = .{ @cos(t), @sin(t), 0.0 };
    }
    const inputs = [_][]const Vec3{ &one, &two, &same, &dup, &line, &tet, &oct, &circle };
    for (inputs) |pts| {
        for ([_]f64{ 0.0, 1.0, 1.5, 2.0, inf }) |threshold| {
            for ([_]u8{ 1, 2, 3 }) |max_dim| _ = try expectFastMatches(pts, threshold, max_dim);
        }
    }

    // One point: one essential H0 class.
    const p1 = try pairs(a, &one, .{ .max_edge_length = inf, .max_dim = 3 });
    defer a.free(p1);
    try testing.expectEqual(@as(usize, 1), p1.len);
    try testing.expect(p1[0].isEssential());
    try testing.expectEqual([4]u32{ 0, no_vertex, no_vertex, no_vertex }, p1[0].birth_vertices);

    // Octahedron: the H2 class dies with a tetrahedron on two diagonals.
    const po = try pairs(a, &oct, .{ .max_edge_length = inf, .max_dim = 3 });
    defer a.free(po);
    const h2 = po[po.len - 1];
    try testing.expectEqual(@as(u8, 2), h2.dim);
    try testing.expectEqual(@sqrt(2.0), h2.birth);
    try testing.expectEqual(@as(f64, 2.0), h2.death);
    try testing.expectEqual(@as(u8, 3), h2.deathSimplex().?.dim);
}

test "rips pairs: errors and memory guard" {
    const a = testing.allocator;
    const pts = [_]Vec3{ .{ 0, 0, 0 }, .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } };
    try testing.expectError(error.InvalidOptions, pairs(a, &pts, .{ .max_edge_length = 1.0, .max_dim = 0 }));
    try testing.expectError(error.InvalidOptions, pairs(a, &pts, .{ .max_edge_length = 1.0, .max_dim = 4 }));
    try testing.expectError(error.InvalidOptions, pairs(a, &pts, .{ .max_edge_length = std.math.nan(f64) }));
    const bad = [_]Vec3{ .{ 0, 0, 0 }, .{ std.math.nan(f64), 0, 0 } };
    try testing.expectError(error.InvalidPoint, pairs(a, &bad, .{ .max_edge_length = 1.0 }));

    // 6 edges; with max_dim 3 there are 4 triangles, of which the columns
    // are those not paired at zero persistence.
    try testing.expectError(error.TooManySimplices, pairs(a, &pts, .{ .max_edge_length = inf, .max_stored = 5 }));
    const ok = try pairs(a, &pts, .{ .max_edge_length = inf, .max_dim = 3, .max_stored = 6 });
    a.free(ok);

    // C(150000, 4) does not fit in 64 bits.
    const many = try a.alloc(Vec3, 150_000);
    defer a.free(many);
    @memset(many, .{ 0, 0, 0 });
    try testing.expectError(error.TooManyPoints, pairs(a, many, .{ .max_edge_length = 0.0, .max_dim = 3 }));
}
