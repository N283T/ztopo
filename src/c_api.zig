//! C ABI for the ztopo library, used by the Python bindings (`pyztopo`).
//!
//! Conventions:
//!
//! - Every function that can fail returns a status code (`ZTOPO_OK` or a
//!   negative `ZTOPO_ERROR_*`). After a failure, `ztopo_last_error()` returns
//!   the name of the underlying Zig error (for example "DegenerateInput");
//!   it is thread-local, so it describes the last failure on the calling
//!   thread.
//! - Inputs are caller-owned and only read during the call. Points are
//!   `n * 3` doubles (x, y, z per point, row-major).
//! - Results that the caller cannot size in advance (persistence results and
//!   parsed structures) are opaque handles: the caller queries their sizes,
//!   copies the data out into its own buffers and releases the handle with
//!   the matching `*_free` function. Everything else writes into
//!   caller-provided buffers.
//! - Persistence diagrams passed in are `n * 3` doubles per row
//!   `(dim, birth, death)`, with `death = +inf` for essential classes.
//!
//! The library holds no global state besides the thread-local error name, so
//! calls may run concurrently from several threads.

const std = @import("std");
const ztopo = @import("ztopo");
const build_options = @import("build_options");

const Allocator = std.mem.Allocator;
const Vec3 = ztopo.Vec3;
const Pair = ztopo.persistence.Pair;
const no_vertex = ztopo.persistence.no_vertex;

// ===== Status codes =====

pub const ZTOPO_OK: c_int = 0;
/// Invalid arguments: null pointers, mismatched or non-finite values, bad options.
pub const ZTOPO_ERROR_INVALID_INPUT: c_int = -1;
pub const ZTOPO_ERROR_OUT_OF_MEMORY: c_int = -2;
/// The structure could not be parsed (or has no atoms after filtering).
pub const ZTOPO_ERROR_PARSE: c_int = -3;
/// The input exceeds a size limit (Rips simplex budget, Wasserstein size).
pub const ZTOPO_ERROR_TOO_LARGE: c_int = -4;
/// The computation failed for another reason (for example a degenerate input).
pub const ZTOPO_ERROR_FAILED: c_int = -5;

threadlocal var last_error: [*:0]const u8 = "";

/// Name of the last error on the calling thread ("" if there was none).
export fn ztopo_last_error() callconv(.c) [*:0]const u8 {
    return last_error;
}

const version: [:0]const u8 = std.fmt.comptimePrint("{s}", .{build_options.version});

export fn ztopo_version() callconv(.c) [*:0]const u8 {
    return version;
}

/// Bumped whenever an exported signature or struct layout changes. The
/// Python package refuses a library whose number differs from its own, since
/// calling through mismatched declarations crashes.
pub const abi_version: u32 = 2;

export fn ztopo_abi_version() callconv(.c) u32 {
    return abi_version;
}

fn invalid(comptime name: [:0]const u8) c_int {
    last_error = name;
    return ZTOPO_ERROR_INVALID_INPUT;
}

/// Records `err` as the last error and returns its status code.
fn fail(err: anyerror) c_int {
    last_error = @errorName(err);
    return switch (err) {
        error.OutOfMemory => ZTOPO_ERROR_OUT_OF_MEMORY,
        error.InsufficientPoints,
        error.NonFiniteInput,
        error.InputOutOfRange,
        error.InvalidInput,
        error.InvalidOptions,
        error.InvalidPoint,
        error.InvalidDiagram,
        error.InvalidCoefficient,
        error.InvalidLevels,
        => ZTOPO_ERROR_INVALID_INPUT,
        error.ModelNotFound,
        error.NoAtoms,
        error.InvalidCoordinate,
        error.MissingAtomSite,
        error.InvalidAtomSite,
        error.InvalidCif,
        error.InvalidGzip,
        error.GzipChecksumMismatch,
        => ZTOPO_ERROR_PARSE,
        error.TooManySimplices, error.TooManyPoints, error.TooLarge => ZTOPO_ERROR_TOO_LARGE,
        else => ZTOPO_ERROR_FAILED,
    };
}

const allocator = std.heap.c_allocator;

// ===== Persistence results =====

/// Persistent homology of a filtration, with the filtration kept so that the
/// vertices of birth and death simplices can be looked up.
const Persistence = struct {
    analysis: ztopo.Analysis,
    /// False when the complex was never stored (the Z/2 Rips path): the
    /// filtration then holds only the birth and death simplices of the
    /// pairs, and only the vertex count is known.
    counts_known: bool,

    fn destroy(self: *Persistence, gpa: Allocator) void {
        self.analysis.deinit(gpa);
        gpa.destroy(self);
    }

    fn create(gpa: Allocator, analysis: ztopo.Analysis, counts_known: bool) Allocator.Error!*Persistence {
        const self = try gpa.create(Persistence);
        self.* = .{ .analysis = analysis, .counts_known = counts_known };
        return self;
    }
};

/// Drops the pairs of dimension `>= limit`, and with `drop_zero` the pairs
/// with `death == birth`, keeping the order.
fn keepPairs(gpa: Allocator, homology: *ztopo.persistence.Result, limit: u8, drop_zero: bool) Allocator.Error!void {
    var n: usize = 0;
    for (homology.pairs) |p| {
        if (p.dim >= limit) continue;
        if (drop_zero and p.death == p.birth) continue;
        homology.pairs[n] = p;
        n += 1;
    }
    homology.pairs = try gpa.realloc(homology.pairs, n);
}

/// The coefficient field Z/p as a `persistence.Options.coefficient`, or
/// null if `p` is not a prime below `persistence.max_coefficient`.
fn coefficientOf(p: u32) ?u16 {
    if (p > std.math.maxInt(u16)) return null;
    const c: u16 = @intCast(p);
    return if (ztopo.persistence.isValidCoefficient(c)) c else null;
}

/// Exclusive upper bound of the coefficient primes that `ztopo_alpha` and
/// `ztopo_rips` accept.
export fn ztopo_max_coefficient() callconv(.c) u32 {
    return ztopo.persistence.max_coefficient;
}

/// Sizes and diagnostics of a persistence result.
pub const Summary = extern struct {
    n_pairs: usize,
    /// Input points that are not vertices of the regular triangulation
    /// (always 0 for Rips).
    n_redundant: usize,
    n_vertices: u32,
    n_edges: u32,
    n_triangles: u32,
    n_tetrahedra: u32,
    /// Dimension of the affine hull of the points (alpha), or the largest
    /// simplex dimension (Rips).
    dim: u32,
    /// 1 if the triangulation passed the local regularity check (always 1
    /// for Rips).
    regular: u32,
    non_manifold_faces: u32,
    overlapping_pairs: u32,
    irregular_faces: u32,
    worst_excess: f64,
    /// 1 if `n_edges`, `n_triangles` and `n_tetrahedra` are the sizes of the
    /// complex. 0 when the complex was never stored (Rips over Z/2): they
    /// are then 0 and only `n_vertices` is meaningful.
    counts_known: u32,
};

fn alphaImpl(gpa: Allocator, xyz: []const f64, radii: ?[]const f64, probe: f64, coefficient: u16) !*Persistence {
    const n = xyz.len / 3;
    const weights = try gpa.alloc(f64, n);
    defer gpa.free(weights);
    for (weights, 0..) |*w, i| {
        const r = (if (radii) |rs| rs[i] else 0.0) + probe;
        if (!std.math.isFinite(r) or r < 0.0) return error.InvalidInput;
        w.* = r * r;
    }
    const points: []const Vec3 = @ptrCast(xyz);
    var analysis = try ztopo.pipeline.analyzeWeightedWith(gpa, points, weights, .{ .coefficient = coefficient });
    errdefer analysis.deinit(gpa);
    // Unpaired tetrahedra (dimension 3) cannot occur in R^3; drop them like
    // the CLI does.
    try keepPairs(gpa, &analysis.homology, 3, false);
    return Persistence.create(gpa, analysis, true);
}

/// Weighted alpha complex of balls centred at `xyz` (`n * 3` doubles) with
/// radii `radii[i] + probe` (`radii` may be null for radius 0, the
/// unweighted alpha complex), and its persistent homology with coefficients
/// in Z/`coefficient`, a prime below `ztopo_max_coefficient()`. Filtration
/// values are alpha in Angstrom^2. On success `*out` is a handle for the
/// `ztopo_result_*` functions.
export fn ztopo_alpha(
    xyz: ?[*]const f64,
    radii: ?[*]const f64,
    n: usize,
    probe: f64,
    coefficient: u32,
    out: ?*?*anyopaque,
) callconv(.c) c_int {
    const out_ptr = out orelse return invalid("NullPointer");
    out_ptr.* = null;
    if (n == 0) return invalid("NoPoints");
    const coords = xyz orelse return invalid("NullPointer");
    if (!std.math.isFinite(probe)) return invalid("InvalidProbe");
    const field = coefficientOf(coefficient) orelse return invalid("InvalidCoefficient");
    const result = alphaImpl(allocator, coords[0 .. 3 * n], if (radii) |r| r[0..n] else null, probe, field) catch |err| return fail(err);
    out_ptr.* = result;
    return ZTOPO_OK;
}

/// Rips persistence over Z/2 from `rips.pairs`, which never stores the
/// complex. The filtration holds just the birth and death simplices of the
/// pairs (an essential pair's death slot repeats its birth simplex and is
/// never read), so only the vertex count is known.
fn ripsPairsImpl(gpa: Allocator, points: []const Vec3, options: ztopo.rips.Options) !*Persistence {
    const fast = try ztopo.rips.pairs(gpa, points, options);
    defer gpa.free(fast);
    const simplices = try gpa.alloc(ztopo.persistence.Simplex, 2 * fast.len);
    errdefer gpa.free(simplices);
    const pairs = try gpa.alloc(Pair, fast.len);
    errdefer gpa.free(pairs);
    for (fast, pairs, 0..) |f, *p, i| {
        const birth: u32 = @intCast(2 * i);
        simplices[birth] = f.birthSimplex();
        const death = f.deathSimplex();
        simplices[birth + 1] = death orelse simplices[birth];
        p.* = .{
            .dim = f.dim,
            .birth = f.birth,
            .death = f.death,
            .birth_simplex = birth,
            .death_simplex = if (death != null) birth + 1 else no_vertex,
        };
    }
    const analysis: ztopo.Analysis = .{
        .triangulation = .{ .tets = &.{}, .redundant = &.{}, .dim = options.max_dim },
        .filtration = .{ .simplices = simplices, .counts = .{ .vertices = @intCast(points.len) } },
        .homology = .{ .pairs = pairs },
        .report = .{},
    };
    return Persistence.create(gpa, analysis, false);
}

/// Rips persistence over Z/`coefficient` from the stored complex
/// (`rips.analyzeWith`).
fn ripsComplexImpl(gpa: Allocator, points: []const Vec3, options: ztopo.rips.Options, coefficient: u16) !*Persistence {
    var result = try ztopo.rips.analyzeWith(gpa, points, options, .{ .coefficient = coefficient });
    errdefer result.deinit(gpa);
    // Only the dimensions below `max_dim` are meaningful. Zero-persistence
    // pairs are dropped so that this path returns what `rips.pairs` returns.
    try keepPairs(gpa, &result.homology, options.max_dim, true);
    const analysis: ztopo.Analysis = .{
        .triangulation = .{ .tets = &.{}, .redundant = &.{}, .dim = options.max_dim },
        .filtration = result.filtration,
        .homology = result.homology,
        .report = .{},
    };
    return Persistence.create(gpa, analysis, true);
}

/// Rips persistence by the path `ztopo_rips` describes. `max_simplices` of
/// 0 selects the library default of the cap of that path.
fn ripsImpl(gpa: Allocator, xyz: []const f64, max_edge_length: f64, max_dim: u8, max_simplices: usize, coefficient: u16) !*Persistence {
    const points: []const Vec3 = @ptrCast(xyz);
    var options: ztopo.rips.Options = .{ .max_edge_length = max_edge_length, .max_dim = max_dim };
    if (coefficient == 2) {
        if (max_simplices != 0) options.max_stored = max_simplices;
        return ripsPairsImpl(gpa, points, options);
    }
    if (max_simplices != 0) options.max_simplices = max_simplices;
    return ripsComplexImpl(gpa, points, options, coefficient);
}

/// Vietoris-Rips complex of the points with edges up to `max_edge_length`
/// (may be +inf) and simplices up to `max_dim` (1..3), and its persistent
/// homology with coefficients in Z/`coefficient`. Only pairs of dimension
/// below `max_dim` with `death > birth`, and essential classes, are kept.
///
/// With `coefficient == 2` the pairs come from `rips.pairs`, which never
/// stores the complex: `max_simplices` caps the stored edges and, separately,
/// the columns of one dimension (`rips.Options.max_stored`), and the
/// summary's simplex counts are unknown (`counts_known == 0`). Otherwise the
/// complex is built and `max_simplices` caps its size. 0 selects the library
/// default of either cap.
export fn ztopo_rips(
    xyz: ?[*]const f64,
    n: usize,
    max_edge_length: f64,
    max_dim: u32,
    max_simplices: usize,
    coefficient: u32,
    out: ?*?*anyopaque,
) callconv(.c) c_int {
    const out_ptr = out orelse return invalid("NullPointer");
    out_ptr.* = null;
    const coords = xyz orelse return invalid("NullPointer");
    if (max_dim < 1 or max_dim > 3) return invalid("InvalidOptions");
    const field = coefficientOf(coefficient) orelse return invalid("InvalidCoefficient");
    const result = ripsImpl(allocator, coords[0 .. 3 * n], max_edge_length, @intCast(max_dim), max_simplices, field) catch |err| return fail(err);
    out_ptr.* = result;
    return ZTOPO_OK;
}

fn resultOf(handle: ?*anyopaque) ?*Persistence {
    return @ptrCast(@alignCast(handle orelse return null));
}

fn summaryOf(p: *const Persistence) Summary {
    const a = &p.analysis;
    const c = a.filtration.counts;
    const r = a.report;
    return .{
        .n_pairs = a.homology.pairs.len,
        .n_redundant = a.triangulation.redundant.len,
        .n_vertices = c.vertices,
        .n_edges = c.edges,
        .n_triangles = c.triangles,
        .n_tetrahedra = c.tetrahedra,
        .dim = a.triangulation.dim,
        .regular = @intFromBool(r.ok()),
        .non_manifold_faces = r.non_manifold_faces,
        .overlapping_pairs = r.overlapping_pairs,
        .irregular_faces = r.irregular_faces,
        .worst_excess = r.worst_excess,
        .counts_known = @intFromBool(p.counts_known),
    };
}

export fn ztopo_result_summary(handle: ?*anyopaque, out: ?*Summary) callconv(.c) c_int {
    const p = resultOf(handle) orelse return invalid("NullPointer");
    const o = out orelse return invalid("NullPointer");
    o.* = summaryOf(p);
    return ZTOPO_OK;
}

fn copyPairs(
    p: *const Persistence,
    dims: ?[*]u8,
    births: ?[*]f64,
    deaths: ?[*]f64,
    birth_vertices: ?[*][4]u32,
    death_vertices: ?[*][4]u32,
) void {
    const simplices = p.analysis.filtration.simplices;
    for (p.analysis.homology.pairs, 0..) |pair, i| {
        if (dims) |d| d[i] = pair.dim;
        if (births) |b| b[i] = pair.birth;
        if (deaths) |d| d[i] = pair.death;
        if (birth_vertices) |v| v[i] = simplices[pair.birth_simplex].vertices;
        if (death_vertices) |v| {
            v[i] = if (pair.isEssential()) @splat(no_vertex) else simplices[pair.death_simplex].vertices;
        }
    }
}

/// Copies the pairs out; every buffer may be null and otherwise holds
/// `n_pairs` entries (`n_pairs * 4` for the vertex buffers). Pairs are
/// sorted by dimension, birth, death. Vertices of a simplex are ascending
/// point indices padded with 0xFFFFFFFF; an essential class has no death
/// simplex and gets four 0xFFFFFFFF.
export fn ztopo_result_pairs(
    handle: ?*anyopaque,
    dims: ?[*]u8,
    births: ?[*]f64,
    deaths: ?[*]f64,
    birth_vertices: ?[*]u32,
    death_vertices: ?[*]u32,
) callconv(.c) c_int {
    const p = resultOf(handle) orelse return invalid("NullPointer");
    copyPairs(p, dims, births, deaths, @ptrCast(birth_vertices), @ptrCast(death_vertices));
    return ZTOPO_OK;
}

/// Copies the indices of the redundant points (`n_redundant` entries).
export fn ztopo_result_redundant(handle: ?*anyopaque, out: ?[*]u32) callconv(.c) c_int {
    const p = resultOf(handle) orelse return invalid("NullPointer");
    const redundant = p.analysis.triangulation.redundant;
    if (redundant.len == 0) return ZTOPO_OK;
    const o = out orelse return invalid("NullPointer");
    @memcpy(o[0..redundant.len], redundant);
    return ZTOPO_OK;
}

export fn ztopo_result_free(handle: ?*anyopaque) callconv(.c) void {
    const p = resultOf(handle) orelse return;
    p.destroy(allocator);
}

// ===== Hodge Laplacians =====

/// Spectrum summary of the Hodge Laplacian `L_k` of a complex at one level.
pub const LaplacianSummary = extern struct {
    /// Number of k-simplices with value `<= level`: the size of `L_k`.
    size: usize,
    /// Zero eigenvalues: the Betti number `b_k` at the level.
    zeros: u32,
    /// Non-zero eigenvalues; the statistics below describe them and are 0
    /// when there are none.
    nonzero: u32,
    /// 1 if the whole spectrum was computed (dense solver). 0 if `L_k` was
    /// above `laplacian.max_dimension` and the summary came from the sparse
    /// method; statistics it does not compute are NaN.
    dense: u32,
    min: f64,
    max: f64,
    mean: f64,
    /// Population standard deviation.
    std: f64,
    median: f64,
    sum_squares: f64,
};

/// `L_k` of the complex of `p` at `level`, as the CLI's `--laplacian`
/// reports it: dense up to `laplacian.max_dimension` k-simplices, sparse
/// above, with the Betti number from the pairs as its kernel dimension.
fn laplacianOf(gpa: Allocator, p: *const Persistence, k: u8, level: f64) !LaplacianSummary {
    const lap = ztopo.laplacian;
    const simplices = p.analysis.filtration.simplices;
    var size: usize = 0;
    var dense = true;
    const s: lap.Summary = summary: {
        var spec = lap.spectrum(gpa, simplices, k, level) catch |err| switch (err) {
            error.TooLarge => {
                const zeros = ztopo.persistence.betti(p.analysis.homology.pairs, level)[k];
                const sparse = try lap.sparseSummary(gpa, simplices, k, level, zeros);
                size = @as(usize, sparse.zeros) + sparse.nonzero;
                dense = false;
                break :summary sparse;
            },
            else => |e| return e,
        };
        defer spec.deinit(gpa);
        size = spec.values.len;
        break :summary lap.summarize(spec.values, lap.default_zero_tol);
    };
    return .{
        .size = size,
        .zeros = s.zeros,
        .nonzero = s.nonzero,
        .dense = @intFromBool(dense),
        .min = s.min,
        .max = s.max,
        .mean = s.mean,
        .std = s.std,
        .median = s.median,
        .sum_squares = s.sum_squares,
    };
}

fn laplacianImpl(gpa: Allocator, xyz: []const f64, radii: ?[]const f64, probe: f64, levels: []const f64, out: [][3]LaplacianSummary) !void {
    const p = try alphaImpl(gpa, xyz, radii, probe, 2);
    defer p.destroy(gpa);
    for (levels, out) |level, *row| {
        for (row, 0..) |*s, k| s.* = try laplacianOf(gpa, p, @intCast(k), level);
    }
}

/// Spectrum summaries of the Hodge Laplacians `L_0`, `L_1` and `L_2` of the
/// weighted alpha complex of `ztopo_alpha` (coefficients in R) at each of
/// the `n_levels` alpha values in `levels`: `out[3 * i + k]` for level `i`
/// and dimension `k`.
export fn ztopo_alpha_laplacian(
    xyz: ?[*]const f64,
    radii: ?[*]const f64,
    n: usize,
    probe: f64,
    levels: ?[*]const f64,
    n_levels: usize,
    out: ?[*]LaplacianSummary,
) callconv(.c) c_int {
    if (n == 0) return invalid("NoPoints");
    const coords = xyz orelse return invalid("NullPointer");
    if (!std.math.isFinite(probe)) return invalid("InvalidProbe");
    if (n_levels == 0) return ZTOPO_OK;
    const ls = levels orelse return invalid("NullPointer");
    const o = out orelse return invalid("NullPointer");
    for (ls[0..n_levels]) |level| if (std.math.isNan(level)) return invalid("InvalidLevels");
    const dst: [*][3]LaplacianSummary = @ptrCast(o);
    laplacianImpl(allocator, coords[0 .. 3 * n], if (radii) |r| r[0..n] else null, probe, ls[0..n_levels], dst[0..n_levels]) catch |err| return fail(err);
    return ZTOPO_OK;
}

// ===== Union of balls =====

fn unionImpl(
    gpa: Allocator,
    xyz: []const f64,
    radii: []const f64,
    probe: f64,
    atom_area: ?[]f64,
    atom_volume: ?[]f64,
) ![2]f64 {
    const n = radii.len;
    const weights = try gpa.alloc(f64, n);
    defer gpa.free(weights);
    for (radii, weights) |r0, *w| {
        const r = r0 + probe;
        if (!std.math.isFinite(r) or r < 0.0) return error.InvalidInput;
        w.* = r * r;
    }
    const points: []const Vec3 = @ptrCast(xyz);
    var tri = try ztopo.regular.triangulate(gpa, points, weights, .{});
    defer tri.deinit(gpa);
    var filtration = try ztopo.alpha.buildCells(gpa, points, weights, tri.cells(), tri.dim);
    defer filtration.deinit(gpa);
    var m = try ztopo.measure.unionOfBalls(gpa, points, weights, filtration.simplices);
    defer m.deinit(gpa);
    if (atom_area) |a| @memcpy(a, m.atom_area);
    if (atom_volume) |v| @memcpy(v, m.atom_volume);
    return .{ m.volume, m.area };
}

/// Volume and surface area of the union of balls with radii
/// `radii[i] + probe`. `atom_area` and `atom_volume` (`n` entries each) may
/// be null; otherwise they receive the per-ball contributions.
export fn ztopo_union_of_balls(
    xyz: ?[*]const f64,
    radii: ?[*]const f64,
    n: usize,
    probe: f64,
    volume: ?*f64,
    area: ?*f64,
    atom_area: ?[*]f64,
    atom_volume: ?[*]f64,
) callconv(.c) c_int {
    if (n == 0) return invalid("NoPoints");
    const coords = xyz orelse return invalid("NullPointer");
    const rs = radii orelse return invalid("NullPointer");
    const vol = volume orelse return invalid("NullPointer");
    const ar = area orelse return invalid("NullPointer");
    if (!std.math.isFinite(probe)) return invalid("InvalidProbe");
    const totals = unionImpl(
        allocator,
        coords[0 .. 3 * n],
        rs[0..n],
        probe,
        if (atom_area) |a| a[0..n] else null,
        if (atom_volume) |v| v[0..n] else null,
    ) catch |err| return fail(err);
    vol.* = totals[0];
    ar.* = totals[1];
    return ZTOPO_OK;
}

// ===== Diagrams =====

/// Converts `n` rows of `(dim, birth, death)` into pairs. The simplex
/// indices are not meaningful; an infinite death marks an essential class.
fn diagramPairs(gpa: Allocator, rows: ?[*]const f64, n: usize) ![]Pair {
    const pairs = try gpa.alloc(Pair, n);
    errdefer gpa.free(pairs);
    if (n == 0) return pairs;
    const r = rows orelse return error.InvalidInput;
    for (pairs, 0..) |*p, i| {
        const dim = r[3 * i];
        const birth = r[3 * i + 1];
        const death = r[3 * i + 2];
        if (!(dim >= 0.0 and dim <= 255.0) or dim != @floor(dim)) return error.InvalidDiagram;
        if (!std.math.isFinite(birth) or std.math.isNan(death) or death < birth) return error.InvalidDiagram;
        const essential = std.math.isInf(death);
        p.* = .{
            .dim = @intFromFloat(dim),
            .birth = birth,
            .death = death,
            .birth_simplex = 0,
            .death_simplex = if (essential) no_vertex else 0,
        };
    }
    return pairs;
}

const DistanceKind = union(enum) {
    bottleneck,
    wasserstein: f64,
    sliced: u32,
};

fn distanceImpl(gpa: Allocator, a: ?[*]const f64, na: usize, b: ?[*]const f64, nb: usize, dim: u8, kind: DistanceKind) !f64 {
    const pa = try diagramPairs(gpa, a, na);
    defer gpa.free(pa);
    const pb = try diagramPairs(gpa, b, nb);
    defer gpa.free(pb);
    return switch (kind) {
        .bottleneck => ztopo.distance.bottleneck(gpa, pa, pb, dim),
        .wasserstein => |q| ztopo.distance.wasserstein(gpa, pa, pb, dim, q),
        .sliced => |directions| ztopo.distance.slicedWasserstein(gpa, pa, pb, dim, directions),
    };
}

fn distanceExport(a: ?[*]const f64, na: usize, b: ?[*]const f64, nb: usize, dim: u32, kind: DistanceKind, out: ?*f64) c_int {
    const o = out orelse return invalid("NullPointer");
    if (dim > 255) return invalid("InvalidDimension");
    o.* = distanceImpl(allocator, a, na, b, nb, @intCast(dim), kind) catch |err| return fail(err);
    return ZTOPO_OK;
}

/// Bottleneck distance between the `dim` pairs of two diagrams.
export fn ztopo_bottleneck(a: ?[*]const f64, na: usize, b: ?[*]const f64, nb: usize, dim: u32, out: ?*f64) callconv(.c) c_int {
    return distanceExport(a, na, b, nb, dim, .bottleneck, out);
}

/// q-Wasserstein distance (`q >= 1`) between the `dim` pairs of two diagrams.
/// Fails with `ZTOPO_ERROR_TOO_LARGE` above the library's size limit.
export fn ztopo_wasserstein(a: ?[*]const f64, na: usize, b: ?[*]const f64, nb: usize, dim: u32, q: f64, out: ?*f64) callconv(.c) c_int {
    if (!(q >= 1.0) or !std.math.isFinite(q)) return invalid("InvalidExponent");
    return distanceExport(a, na, b, nb, dim, .{ .wasserstein = q }, out);
}

/// Sliced Wasserstein distance with `directions >= 1` directions.
export fn ztopo_sliced_wasserstein(a: ?[*]const f64, na: usize, b: ?[*]const f64, nb: usize, dim: u32, directions: u32, out: ?*f64) callconv(.c) c_int {
    if (directions < 1) return invalid("InvalidDirections");
    return distanceExport(a, na, b, nb, dim, .{ .sliced = directions }, out);
}

/// Largest diagram size (both diagrams, finite off-diagonal points) that
/// `ztopo_wasserstein` accepts.
export fn ztopo_max_wasserstein_points() callconv(.c) usize {
    return ztopo.distance.max_wasserstein_points;
}

fn validGrid(lo: f64, hi: f64, n: u32) bool {
    return std.math.isFinite(lo) and std.math.isFinite(hi) and hi >= lo and n >= 1;
}

fn bettiCurveImpl(gpa: Allocator, rows: ?[*]const f64, n: usize, grid: ztopo.vectorize.Grid, out: [][3]u32) !void {
    const pairs = try diagramPairs(gpa, rows, n);
    defer gpa.free(pairs);
    const curve = try ztopo.vectorize.bettiCurve(gpa, pairs, grid);
    defer gpa.free(curve);
    @memcpy(out, curve);
}

/// Betti numbers (b0, b1, b2) at `n_samples` equally spaced levels from `lo`
/// to `hi`: `out[3 * i + d]` for sample `i` and dimension `d`.
export fn ztopo_betti_curve(rows: ?[*]const f64, n: usize, lo: f64, hi: f64, n_samples: u32, out: ?[*]u32) callconv(.c) c_int {
    const o = out orelse return invalid("NullPointer");
    if (!validGrid(lo, hi, n_samples)) return invalid("InvalidGrid");
    const grid: ztopo.vectorize.Grid = .{ .lo = lo, .hi = hi, .n = n_samples };
    const dst: [*][3]u32 = @ptrCast(o);
    bettiCurveImpl(allocator, rows, n, grid, dst[0..n_samples]) catch |err| return fail(err);
    return ZTOPO_OK;
}

/// Summary statistics of the finite pairs of one dimension.
pub const Stats = extern struct {
    count: u32,
    essential: u32,
    total_persistence: f64,
    max_persistence: f64,
    mean_persistence: f64,
    mean_birth: f64,
    mean_death: f64,
    entropy: f64,
};

/// Per-dimension statistics (H0, H1, H2) of the pairs with
/// `death - birth > min_persistence`; `out` holds three entries.
export fn ztopo_stats(rows: ?[*]const f64, n: usize, min_persistence: f64, out: ?[*]Stats) callconv(.c) c_int {
    const o = out orelse return invalid("NullPointer");
    if (std.math.isNan(min_persistence)) return invalid("InvalidThreshold");
    const pairs = diagramPairs(allocator, rows, n) catch |err| return fail(err);
    defer allocator.free(pairs);
    for (ztopo.vectorize.stats(pairs, min_persistence), 0..) |s, d| {
        o[d] = .{
            .count = s.count,
            .essential = s.essential,
            .total_persistence = s.total_persistence,
            .max_persistence = s.max_persistence,
            .mean_persistence = s.meanPersistence(),
            .mean_birth = s.mean_birth,
            .mean_death = s.mean_death,
            .entropy = s.entropy,
        };
    }
    return ZTOPO_OK;
}

fn imageImpl(gpa: Allocator, rows: ?[*]const f64, n: usize, grid: ztopo.vectorize.ImageGrid, out: []f64) !void {
    const pairs = try diagramPairs(gpa, rows, n);
    defer gpa.free(pairs);
    const images = try ztopo.vectorize.persistenceImage(gpa, pairs, grid);
    defer for (images) |image| gpa.free(image);
    const pixels = grid.pixels();
    for (images, 0..) |image, d| @memcpy(out[d * pixels ..][0..pixels], image);
}

/// Persistence images of H0, H1 and H2 sampled on `nb` births from `b_lo`
/// to `b_hi` and `np_` persistence values from `p_lo` to `p_hi`, with
/// Gaussians of width `sigma`. `out` holds `3 * np_ * nb` values:
/// `out[(d * np_ + j) * nb + i]` for dimension `d`, persistence sample `j`
/// and birth sample `i`.
export fn ztopo_persistence_image(
    rows: ?[*]const f64,
    n: usize,
    b_lo: f64,
    b_hi: f64,
    nb: u32,
    p_lo: f64,
    p_hi: f64,
    np_: u32,
    sigma: f64,
    out: ?[*]f64,
) callconv(.c) c_int {
    const o = out orelse return invalid("NullPointer");
    if (!validGrid(b_lo, b_hi, nb) or !validGrid(p_lo, p_hi, np_)) return invalid("InvalidGrid");
    if (!(sigma > 0.0) or !std.math.isFinite(sigma)) return invalid("InvalidSigma");
    const grid: ztopo.vectorize.ImageGrid = .{
        .birth = .{ .lo = b_lo, .hi = b_hi, .n = nb },
        .persistence = .{ .lo = p_lo, .hi = p_hi, .n = np_ },
        .sigma = sigma,
    };
    imageImpl(allocator, rows, n, grid, o[0 .. ztopo.vectorize.dims * grid.pixels()]) catch |err| return fail(err);
    return ZTOPO_OK;
}

fn landscapeImpl(gpa: Allocator, rows: ?[*]const f64, n: usize, dim: u8, grid: ztopo.vectorize.Grid, layers: usize, out: []f64) !void {
    const pairs = try diagramPairs(gpa, rows, n);
    defer gpa.free(pairs);
    const values = try ztopo.vectorize.landscape(gpa, pairs, dim, grid, layers);
    defer gpa.free(values);
    @memcpy(out, values);
}

/// Persistence landscapes (Bubenik 2015) of the finite pairs of dimension
/// `dim` at `n_samples` equally spaced levels from `lo` to `hi`:
/// `out[k * n_samples + i]` (`layers * n_samples` values) is the
/// `(k + 1)`-th largest tent height `min(t - birth, death - t)` at sample
/// `i`, 0 where fewer tents are alive. GUDHI's `Landscape` returns these
/// values times sqrt(2).
export fn ztopo_landscape(
    rows: ?[*]const f64,
    n: usize,
    dim: u32,
    lo: f64,
    hi: f64,
    n_samples: u32,
    layers: u32,
    out: ?[*]f64,
) callconv(.c) c_int {
    const o = out orelse return invalid("NullPointer");
    if (dim > 255) return invalid("InvalidDimension");
    if (!validGrid(lo, hi, n_samples)) return invalid("InvalidGrid");
    if (layers < 1) return invalid("InvalidLayers");
    const grid: ztopo.vectorize.Grid = .{ .lo = lo, .hi = hi, .n = n_samples };
    const len = @as(usize, layers) * n_samples;
    landscapeImpl(allocator, rows, n, @intCast(dim), grid, layers, o[0..len]) catch |err| return fail(err);
    return ZTOPO_OK;
}

fn silhouetteImpl(gpa: Allocator, rows: ?[*]const f64, n: usize, grid: ztopo.vectorize.Grid, power: f64, out: [][3]f64) !void {
    const pairs = try diagramPairs(gpa, rows, n);
    defer gpa.free(pairs);
    const values = try ztopo.vectorize.silhouette(gpa, pairs, grid, power);
    defer gpa.free(values);
    @memcpy(out, values);
}

/// Persistence silhouettes (Chazal et al. 2014) of H0, H1 and H2 at
/// `n_samples` equally spaced levels from `lo` to `hi`: the average of the
/// tents of the finite pairs weighted by `persistence^power` (`power` finite
/// and >= 0). `out[3 * i + d]` for sample `i` and dimension `d`. GUDHI's
/// `Silhouette` returns these values times sqrt(2).
export fn ztopo_silhouette(rows: ?[*]const f64, n: usize, lo: f64, hi: f64, n_samples: u32, power: f64, out: ?[*]f64) callconv(.c) c_int {
    const o = out orelse return invalid("NullPointer");
    if (!validGrid(lo, hi, n_samples)) return invalid("InvalidGrid");
    if (!(power >= 0.0) or !std.math.isFinite(power)) return invalid("InvalidPower");
    const grid: ztopo.vectorize.Grid = .{ .lo = lo, .hi = hi, .n = n_samples };
    const dst: [*][3]f64 = @ptrCast(o);
    silhouetteImpl(allocator, rows, n, grid, power, dst[0..n_samples]) catch |err| return fail(err);
    return ZTOPO_OK;
}

// ===== Structures =====

const Structure = struct {
    structure: ztopo.input.Structure,

    fn destroy(self: *Structure, gpa: Allocator) void {
        self.structure.deinit(gpa);
        gpa.destroy(self);
    }
};

fn parseImpl(gpa: Allocator, bytes: []const u8, name: []const u8, options: ztopo.input.Options) !*Structure {
    const gzip_magic = [_]u8{ 0x1f, 0x8b };
    var structure = if (std.mem.startsWith(u8, bytes, &gzip_magic)) blk: {
        const plain = try ztopo.input.gunzip(gpa, bytes);
        defer gpa.free(plain);
        break :blk try ztopo.input.parse(gpa, plain, ztopo.input.detectFormat(name, plain), options);
    } else try ztopo.input.parse(gpa, bytes, ztopo.input.detectFormat(name, bytes), options);
    errdefer structure.deinit(gpa);
    const self = try gpa.create(Structure);
    self.* = .{ .structure = structure };
    return self;
}

/// Parses a PDB or mmCIF file held in memory (gzip-compressed or not).
/// `name` (may be null) is the file name used to detect the format; without
/// a known extension the content decides. `altloc`: 0 first, 1 highest
/// occupancy, 2 all. On success `*out` is a handle for the
/// `ztopo_structure_*` functions.
export fn ztopo_parse_structure(
    bytes: ?[*]const u8,
    len: usize,
    name: ?[*:0]const u8,
    model: u32,
    hydrogens: u8,
    hetatm: u8,
    water: u8,
    altloc: u8,
    out: ?*?*anyopaque,
) callconv(.c) c_int {
    const out_ptr = out orelse return invalid("NullPointer");
    out_ptr.* = null;
    const data: []const u8 = if (len == 0) &.{} else (bytes orelse return invalid("NullPointer"))[0..len];
    if (model < 1) return invalid("InvalidModel");
    const policy: ztopo.input.AltlocPolicy = switch (altloc) {
        0 => .first,
        1 => .highest_occupancy,
        2 => .all,
        else => return invalid("InvalidAltlocPolicy"),
    };
    const options: ztopo.input.Options = .{
        .model = model,
        .include_hydrogens = hydrogens != 0,
        .include_hetatm = hetatm != 0,
        .include_water = water != 0,
        .altloc = policy,
    };
    const file_name: []const u8 = if (name) |s| std.mem.span(s) else "";
    const result = parseImpl(allocator, data, file_name, options) catch |err| return fail(err);
    out_ptr.* = result;
    return ZTOPO_OK;
}

fn structureOf(handle: ?*anyopaque) ?*Structure {
    return @ptrCast(@alignCast(handle orelse return null));
}

/// Number of atoms kept, and of atom records in the model before filtering.
export fn ztopo_structure_size(handle: ?*anyopaque, n_atoms: ?*usize, n_records: ?*usize) callconv(.c) c_int {
    const s = structureOf(handle) orelse return invalid("NullPointer");
    if (n_atoms) |p| p.* = s.structure.atoms.len;
    if (n_records) |p| p.* = s.structure.records;
    return ZTOPO_OK;
}

/// Copies the atoms out; every buffer may be null and otherwise holds one
/// entry per atom (`xyz`: 3 doubles; `element`: 2 bytes; `name`,
/// `resname`, `chain`: 4 bytes, space padded). `radii` receives the van der
/// Waals radius of the element and `radius_known` whether the element was in
/// the table (otherwise the radius is the 1.8 A default).
export fn ztopo_structure_atoms(
    handle: ?*anyopaque,
    xyz: ?[*]f64,
    radii: ?[*]f64,
    radius_known: ?[*]u8,
    element: ?[*]u8,
    name: ?[*]u8,
    resname: ?[*]u8,
    chain: ?[*]u8,
    resseq: ?[*]i32,
    icode: ?[*]u8,
    altloc: ?[*]u8,
    is_hetatm: ?[*]u8,
    serial: ?[*]u32,
    index: ?[*]u32,
) callconv(.c) c_int {
    const s = structureOf(handle) orelse return invalid("NullPointer");
    for (s.structure.atoms, 0..) |a, i| {
        if (xyz) |p| @memcpy(p[3 * i ..][0..3], &a.pos);
        const rad = ztopo.radii.vdwRadius(a.element);
        if (radii) |p| p[i] = rad.radius;
        if (radius_known) |p| p[i] = @intFromBool(rad.known);
        if (element) |p| @memcpy(p[2 * i ..][0..2], &a.element);
        if (name) |p| @memcpy(p[4 * i ..][0..4], &a.name);
        if (resname) |p| @memcpy(p[4 * i ..][0..4], &a.resname);
        if (chain) |p| @memcpy(p[4 * i ..][0..4], &a.chain);
        if (resseq) |p| p[i] = a.resseq;
        if (icode) |p| p[i] = a.icode;
        if (altloc) |p| p[i] = a.altloc;
        if (is_hetatm) |p| p[i] = @intFromBool(a.is_hetatm);
        if (serial) |p| p[i] = a.serial;
        if (index) |p| p[i] = a.index;
    }
    return ZTOPO_OK;
}

export fn ztopo_structure_free(handle: ?*anyopaque) callconv(.c) void {
    const s = structureOf(handle) orelse return;
    s.destroy(allocator);
}

// ===== Tests =====
//
// The `*Impl` functions take an allocator, so these tests run them under
// `std.testing.allocator`, which fails on leaks and double frees, including
// the handle `destroy` paths and the error paths.

const testing = std.testing;

fn ring(comptime n: usize) [3 * n]f64 {
    var xyz: [3 * n]f64 = undefined;
    for (0..n) |i| {
        const t = 2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / @as(f64, n);
        xyz[3 * i] = 5.0 * @cos(t);
        xyz[3 * i + 1] = 5.0 * @sin(t);
        xyz[3 * i + 2] = if (i % 2 == 0) 0.1 else -0.1;
    }
    return xyz;
}

test "alpha: ring of balls has one long H1 class" {
    const xyz = ring(12);
    const radii: [12]f64 = @splat(1.5);
    const p = try alphaImpl(testing.allocator, &xyz, &radii, 0.0, 2);
    defer p.destroy(testing.allocator);
    const s = summaryOf(p);
    try testing.expectEqual(@as(u32, 12), s.n_vertices);
    try testing.expectEqual(@as(u32, 1), s.regular);
    try testing.expectEqual(@as(u32, 1), s.counts_known);

    const n = s.n_pairs;
    const dims = try testing.allocator.alloc(u8, n);
    defer testing.allocator.free(dims);
    const births = try testing.allocator.alloc(f64, n);
    defer testing.allocator.free(births);
    const deaths = try testing.allocator.alloc(f64, n);
    defer testing.allocator.free(deaths);
    const bv = try testing.allocator.alloc([4]u32, n);
    defer testing.allocator.free(bv);
    const dv = try testing.allocator.alloc([4]u32, n);
    defer testing.allocator.free(dv);
    copyPairs(p, dims.ptr, births.ptr, deaths.ptr, bv.ptr, dv.ptr);

    var long_h1: usize = 0;
    var essential: usize = 0;
    for (dims, births, deaths, bv, dv) |d, b, e, birth_v, death_v| {
        try testing.expect(d <= 2);
        if (std.math.isInf(e)) {
            essential += 1;
            try testing.expectEqual(@as(u32, no_vertex), death_v[0]);
        }
        if (d == 1 and e - b > 5.0) {
            long_h1 += 1;
            // Born at an edge, killed by a triangle.
            try testing.expect(birth_v[1] != no_vertex and birth_v[2] == no_vertex);
            try testing.expect(death_v[2] != no_vertex and death_v[3] == no_vertex);
        }
    }
    try testing.expectEqual(@as(usize, 1), long_h1);
    try testing.expectEqual(@as(usize, 1), essential);
}

test "alpha: errors free everything" {
    const xyz = ring(6);
    var radii: [6]f64 = @splat(1.0);
    radii[2] = -3.0;
    try testing.expectError(error.InvalidInput, alphaImpl(testing.allocator, &xyz, &radii, 0.0, 2));
    var bad = xyz;
    bad[4] = std.math.nan(f64);
    try testing.expectError(error.NonFiniteInput, alphaImpl(testing.allocator, &bad, null, 0.0, 2));
    try testing.expectEqual(ZTOPO_ERROR_INVALID_INPUT, fail(error.NonFiniteInput));
    try testing.expectEqualStrings("NonFiniteInput", std.mem.span(ztopo_last_error()));
}

fn expectSameDiagram(a: *const Persistence, b: *const Persistence) !void {
    const pa = a.analysis.homology.pairs;
    const pb = b.analysis.homology.pairs;
    try testing.expectEqual(pa.len, pb.len);
    for (pa, pb) |x, y| {
        try testing.expectEqual(x.dim, y.dim);
        try testing.expectEqual(x.birth, y.birth);
        try testing.expectEqual(x.death, y.death);
    }
}

test "alpha: coefficients" {
    const xyz = ring(12);
    const radii: [12]f64 = @splat(1.5);
    const z2 = try alphaImpl(testing.allocator, &xyz, &radii, 0.0, 2);
    defer z2.destroy(testing.allocator);
    const z3 = try alphaImpl(testing.allocator, &xyz, &radii, 0.0, 3);
    defer z3.destroy(testing.allocator);
    // A subcomplex of a triangulation of R^3 has no torsion.
    try expectSameDiagram(z2, z3);

    try testing.expectEqual(@as(?u16, 3), coefficientOf(3));
    try testing.expectEqual(@as(?u16, null), coefficientOf(4));
    try testing.expectEqual(@as(?u16, null), coefficientOf(1));
    try testing.expectEqual(@as(?u16, null), coefficientOf(65537));
    try testing.expectEqual(@as(?u16, null), coefficientOf(ztopo_max_coefficient()));
    var out: ?*anyopaque = undefined;
    try testing.expectEqual(ZTOPO_ERROR_INVALID_INPUT, ztopo_alpha(&xyz, &radii, 12, 0.0, 4, &out));
    try testing.expectEqual(@as(?*anyopaque, null), out);
    try testing.expectEqualStrings("InvalidCoefficient", std.mem.span(ztopo_last_error()));
    try testing.expectEqual(ZTOPO_ERROR_INVALID_INPUT, ztopo_rips(&xyz, 12, 1.0, 2, 0, 0, &out));
}

test "rips: keeps dimensions below max_dim and reports oversized complexes" {
    const xyz = ring(12);
    // Z/3: the stored complex.
    const p = try ripsImpl(testing.allocator, &xyz, 20.0, 2, 0, 3);
    defer p.destroy(testing.allocator);
    for (p.analysis.homology.pairs) |pair| try testing.expect(pair.dim < 2 and pair.death > pair.birth);
    try testing.expectEqual(@as(u32, 66), summaryOf(p).n_edges);
    try testing.expectEqual(@as(u32, 1), summaryOf(p).counts_known);
    try testing.expectError(error.TooManySimplices, ripsImpl(testing.allocator, &xyz, 20.0, 3, 100, 3));
    // Z/2: `rips.pairs` caps the stored edges (66 here).
    try testing.expectError(error.TooManySimplices, ripsImpl(testing.allocator, &xyz, 20.0, 3, 50, 2));
}

test "rips: the Z/2 path matches the stored complex" {
    const xyz = ring(12);
    for ([_]f64{ 2.0, 6.0, std.math.inf(f64) }) |length| {
        for (1..4) |max_dim| {
            const fast = try ripsImpl(testing.allocator, &xyz, length, @intCast(max_dim), 0, 2);
            defer fast.destroy(testing.allocator);
            const s = summaryOf(fast);
            try testing.expectEqual(@as(u32, 0), s.counts_known);
            try testing.expectEqual(@as(u32, 12), s.n_vertices);
            try testing.expectEqual(@as(u32, 0), s.n_edges);

            const points: []const Vec3 = @ptrCast(&xyz);
            const stored = try ripsComplexImpl(testing.allocator, points, .{ .max_edge_length = length, .max_dim = @intCast(max_dim) }, 2);
            defer stored.destroy(testing.allocator);
            try expectSameDiagram(fast, stored);

            // Birth and death simplices have the pair's dimension and values.
            const n = s.n_pairs;
            const bv = try testing.allocator.alloc([4]u32, n);
            defer testing.allocator.free(bv);
            const dv = try testing.allocator.alloc([4]u32, n);
            defer testing.allocator.free(dv);
            copyPairs(fast, null, null, null, bv.ptr, dv.ptr);
            for (fast.analysis.homology.pairs, bv, dv) |pair, b, d| {
                try testing.expect(b[pair.dim] != no_vertex);
                if (pair.dim < 3) try testing.expectEqual(no_vertex, b[pair.dim + 1]);
                if (pair.isEssential()) {
                    try testing.expectEqual(@as([4]u32, @splat(no_vertex)), d);
                } else {
                    try testing.expect(d[pair.dim + 1] != no_vertex);
                }
            }
        }
    }
}

test "laplacian: L_k of an alpha complex" {
    const xyz = ring(12);
    const radii: [12]f64 = @splat(1.5);
    const levels = [_]f64{ -10.0, 0.0, 100.0 };
    var out: [3][3]LaplacianSummary = undefined;
    try laplacianImpl(testing.allocator, &xyz, &radii, 0.0, &levels, &out);
    // Below every ball: an empty complex.
    for (out[0]) |s| try testing.expectEqual(@as(usize, 0), s.size);
    // At alpha 0 the balls form a ring: b0 = b1 = 1.
    try testing.expectEqual(@as(u32, 12), out[1][0].zeros + out[1][0].nonzero);
    try testing.expectEqual(@as(u32, 1), out[1][0].zeros);
    try testing.expectEqual(@as(u32, 1), out[1][1].zeros);
    try testing.expectEqual(@as(u32, 1), out[1][0].dense);
    // At a large level the complex is contractible: only b0 = 1.
    try testing.expectEqual(@as(u32, 1), out[2][0].zeros);
    try testing.expectEqual(@as(u32, 0), out[2][1].zeros);
    try testing.expectEqual(@as(u32, 0), out[2][2].zeros);
    try testing.expect(out[2][1].min > 0.0 and out[2][1].max >= out[2][1].min);

    var bad: [1][3]LaplacianSummary = undefined;
    var neg = radii;
    neg[0] = -5.0;
    try testing.expectError(error.InvalidInput, laplacianImpl(testing.allocator, &xyz, &neg, 0.0, &levels, &bad));
    try testing.expectEqual(ZTOPO_ERROR_INVALID_INPUT, ztopo_alpha_laplacian(&xyz, &radii, 12, 0.0, &[_]f64{std.math.nan(f64)}, 1, @ptrCast(&bad)));
}

test "union of balls: one ball" {
    const xyz = [_]f64{ 1, 2, 3 };
    var area: [1]f64 = undefined;
    var volume: [1]f64 = undefined;
    const totals = try unionImpl(testing.allocator, &xyz, &.{2.0}, 0.0, &area, &volume);
    try testing.expectApproxEqRel(4.0 / 3.0 * std.math.pi * 8.0, totals[0], 1e-12);
    try testing.expectApproxEqRel(4.0 * std.math.pi * 4.0, totals[1], 1e-12);
    try testing.expectApproxEqRel(totals[1], area[0], 1e-12);
}

test "diagrams: distances, curves, stats and images" {
    const inf = std.math.inf(f64);
    const a = [_]f64{ 0, 0, inf, 0, 0, 1, 1, 1, 3 };
    const b = [_]f64{ 0, 0, inf, 1, 1, 4 };
    try testing.expectApproxEqAbs(@as(f64, 1.0), try distanceImpl(testing.allocator, &a, 3, &b, 2, 1, .bottleneck), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1.0), try distanceImpl(testing.allocator, &a, 3, &b, 2, 1, .{ .wasserstein = 1.0 }), 1e-12);
    _ = try distanceImpl(testing.allocator, &a, 3, &b, 2, 1, .{ .sliced = 8 });
    // Dimension 0: one essential class each, and a pair at (0, 1).
    try testing.expectApproxEqAbs(@as(f64, 0.5), try distanceImpl(testing.allocator, &a, 3, &b, 2, 0, .bottleneck), 1e-12);

    var curve: [3][3]u32 = undefined;
    try bettiCurveImpl(testing.allocator, &a, 3, .{ .lo = 0, .hi = 2, .n = 3 }, &curve);
    try testing.expectEqual([3]u32{ 2, 0, 0 }, curve[0]);
    try testing.expectEqual([3]u32{ 1, 1, 0 }, curve[1]);

    var image: [3 * 4]f64 = undefined;
    try imageImpl(testing.allocator, &a, 3, .{
        .birth = .{ .lo = 0, .hi = 1, .n = 2 },
        .persistence = .{ .lo = 0, .hi = 2, .n = 2 },
        .sigma = 1.0,
    }, &image);
    try testing.expect(image[4] > 0.0);
    try testing.expectEqual(@as(f64, 0.0), image[8]);

    // H1 pair (1, 3): a tent of height 1 at t = 2.
    var land: [2 * 5]f64 = undefined;
    try landscapeImpl(testing.allocator, &a, 3, 1, .{ .lo = 0, .hi = 4, .n = 5 }, 2, &land);
    try testing.expectEqualSlices(f64, &.{ 0, 0, 1, 0, 0, 0, 0, 0, 0, 0 }, &land);
    var sil: [5][3]f64 = undefined;
    try silhouetteImpl(testing.allocator, &a, 3, .{ .lo = 0, .hi = 4, .n = 5 }, 1.0, &sil);
    try testing.expectEqual([3]f64{ 0, 1, 0 }, sil[2]);
    // H0 pair (0, 1) is the only finite H0 pair; the essential one has no tent.
    try testing.expectEqual(@as(f64, 0.0), sil[1][0]);
    try testing.expectEqual(ZTOPO_ERROR_INVALID_INPUT, ztopo_silhouette(&a, 3, 0, 4, 5, -1.0, @ptrCast(&sil)));
    try testing.expectEqual(ZTOPO_ERROR_INVALID_INPUT, ztopo_landscape(&a, 3, 1, 0, 4, 5, 0, &land));

    const bad = [_]f64{ 0.5, 0, 1 };
    try testing.expectError(error.InvalidDiagram, distanceImpl(testing.allocator, &bad, 1, &b, 2, 0, .bottleneck));
    const reversed = [_]f64{ 1, 2, 1 };
    try testing.expectError(error.InvalidDiagram, bettiCurveImpl(testing.allocator, &reversed, 1, .{ .lo = 0, .hi = 1, .n = 1 }, curve[0..1]));
    try testing.expectEqual(ZTOPO_ERROR_INVALID_INPUT, fail(error.InvalidDiagram));
}

test "structure: parse PDB and gzip, and report parse errors" {
    const pdb =
        \\ATOM      1  N   GLY A   1       0.000   0.000   0.000  1.00  0.00           N
        \\ATOM      2  CA  GLY A   1       1.450   0.000   0.000  1.00  0.00           C
        \\HETATM    3  O   HOH A 101       5.000   5.000   5.000  1.00  0.00           O
        \\END
        \\
    ;
    const s = try parseImpl(testing.allocator, pdb, "x.pdb", .{});
    defer s.destroy(testing.allocator);
    try testing.expectEqual(@as(usize, 2), s.structure.atoms.len);
    try testing.expectEqual(@as(usize, 3), s.structure.records);

    try testing.expectError(error.ModelNotFound, parseImpl(testing.allocator, pdb, "x.pdb", .{ .model = 2 }));
    try testing.expectEqual(ZTOPO_ERROR_PARSE, fail(error.ModelNotFound));

    // A stored (uncompressed) deflate block wrapped in gzip.
    var gz: std.ArrayList(u8) = .empty;
    defer gz.deinit(testing.allocator);
    try gz.appendSlice(testing.allocator, &.{ 0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff, 1 });
    const len: u16 = pdb.len;
    try gz.appendSlice(testing.allocator, &std.mem.toBytes(std.mem.nativeToLittle(u16, len)));
    try gz.appendSlice(testing.allocator, &std.mem.toBytes(std.mem.nativeToLittle(u16, ~len)));
    try gz.appendSlice(testing.allocator, pdb);
    try gz.appendSlice(testing.allocator, &std.mem.toBytes(std.mem.nativeToLittle(u32, std.hash.Crc32.hash(pdb))));
    try gz.appendSlice(testing.allocator, &std.mem.toBytes(std.mem.nativeToLittle(u32, @as(u32, pdb.len))));
    const z = try parseImpl(testing.allocator, gz.items, "x.pdb.gz", .{});
    defer z.destroy(testing.allocator);
    try testing.expectEqual(@as(usize, 2), z.structure.atoms.len);

    try testing.expectError(error.InvalidGzip, parseImpl(testing.allocator, gz.items[0..20], "x.pdb.gz", .{}));
}
