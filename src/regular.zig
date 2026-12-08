//! Weighted Delaunay (regular) triangulation of weighted points in 3D.
//!
//! Each point `p` with weight `w` (for a ball, `w = r^2`) is lifted to
//! `(p, |p|^2 - w)` in 4D. The lower convex hull of the lifted points projects
//! to the regular triangulation. Points whose lift is not a vertex of the
//! lower hull are redundant: their power cell is empty.
//!
//! The lifted coordinates are computed once in floating point (with a small
//! deterministic weight perturbation) and every combinatorial decision is an
//! exact predicate on those f64 values: the hull's "above facet" test, the
//! orientation of its first simplex, and the lower-facet test, which is the
//! exact orientation of the tetrahedron's input points. The result is the
//! regular triangulation of the input points for weights within the
//! perturbation (plus one rounding of the lift) of the given ones.
//! Remaining ties (an exact zero after perturbation) are resolved by the hull
//! treating a point on a facet's hyperplane as not above it; see `triangulate`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const quickhull = @import("quickhull4d.zig");
const incremental = @import("incremental.zig");
const predicates = @import("predicates.zig");
const ortho = @import("ortho.zig");

pub const Vec3 = [3]f64;

pub const Triangulation = struct {
    /// Tetrahedra as ascending vertex indices into the input.
    tets: [][4]u32,
    /// Indices of points that are not vertices of the triangulation, ascending.
    redundant: []u32,
    /// Dimension of the affine hull of the points: 3 unless they all lie in
    /// a plane (2), on a line (1) or at one position (0).
    dim: u8 = 3,
    /// With `dim < 3` there are no tetrahedra; the triangulation then lives
    /// in that plane or line and these are its top simplices (`dim + 1`
    /// ascending vertices, padded with `no_vertex`).
    lower: [][4]u32 = &.{},

    /// The top simplices, whatever the dimension.
    pub fn cells(self: Triangulation) []const [4]u32 {
        return if (self.dim == 3) self.tets else self.lower;
    }

    pub fn deinit(self: *Triangulation, allocator: Allocator) void {
        allocator.free(self.lower);
        allocator.free(self.tets);
        allocator.free(self.redundant);
        self.* = undefined;
    }
};

pub const no_vertex = std.math.maxInt(u32);

pub const Error = error{
    /// No points, or mismatched slice lengths.
    InsufficientPoints,
    /// The hull could not be started although the points are not coplanar,
    /// or the lifted points of a planar input are themselves coplanar.
    DegenerateInput,
    NonFiniteInput,
    /// A coordinate or lifted height (see `triangulate`) is nonzero with a
    /// magnitude outside `predicates.min_magnitude..predicates.max_magnitude`,
    /// where the predicates are not guaranteed exact.
    InputOutOfRange,
} || Allocator.Error;

fn sub(a: Vec3, b: Vec3) Vec3 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

fn dot(a: Vec3, b: Vec3) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

fn det3(a: Vec3, b: Vec3, c: Vec3) f64 {
    return a[0] * (b[1] * c[2] - b[2] * c[1]) -
        a[1] * (b[0] * c[2] - b[2] * c[0]) +
        a[2] * (b[0] * c[1] - b[1] * c[0]);
}

/// Six times the signed volume of the tetrahedron.
pub fn volume6(a: Vec3, b: Vec3, c: Vec3, d: Vec3) f64 {
    return det3(sub(b, a), sub(c, a), sub(d, a));
}

/// Smallest sphere orthogonal to up to four weighted points: its center lies
/// in their affine hull and `|c - p_i|^2 - w_i = power` for all of them.
/// For a ball of weight `r^2`, `power` is the alpha value at which the
/// simplex's balls first share a common point of their power cells.
pub const OrthoSphere = struct {
    center: Vec3,
    power: f64,

    /// Power distance of a weighted point to this sphere, minus `power`.
    /// Negative means the point is inside (conflicts with) the sphere.
    pub fn excess(self: OrthoSphere, p: Vec3, w: f64) f64 {
        const d = sub(p, self.center);
        return dot(d, d) - w - self.power;
    }
};

/// Returns null when the points are affinely dependent, or so nearly that
/// the sphere is not known to `ortho.tolerance` even in double-double. Solved by
/// `ortho.orthoSphere` (certified, with a double-double retry), so a nearly flat
/// tetrahedron gets its huge power rather than rounding noise.
pub fn orthoSphere(pts: []const Vec3, ws: []const f64) ?OrthoSphere {
    std.debug.assert(pts.len >= 1 and pts.len <= 4 and pts.len == ws.len);
    const s = ortho.orthoSphere(pts, ws) orelse return null;
    if (!s.reliable()) return null;
    return .{ .center = s.center, .power = s.power };
}

pub const Options = struct {
    /// Amplitude (Angstrom^2) of a deterministic per-point perturbation of the
    /// weights, used to break cospherical ties so that the triangulation is
    /// unique. Without it, a point exactly on the orthosphere of others is
    /// dropped (reported redundant) or kept depending on insertion order. The
    /// result is the regular triangulation of weights within this distance of
    /// the input. Set to 0 to disable.
    perturbation: f64 = 1e-7,
    /// Sort the tetrahedra lexicographically. When false they come in an
    /// unspecified (but deterministic) order, each still with ascending
    /// vertices; `redundant`, `dim` and `lower` are unaffected.
    sort: bool = true,
};

/// Uniform value in [-1, 1) from a point index (splitmix64).
fn jitter(i: usize) f64 {
    var z: u64 = @as(u64, i) +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    z ^= z >> 31;
    return @as(f64, @floatFromInt(z >> 11)) / @as(f64, 1 << 52) - 1.0;
}

/// Regular triangulation of `points` with `weights` (same length).
///
/// The hull input is fixed once: point i lifts to `(p_i, h_i)` with
/// `h_i = (|p_i - c|^2 - w_i + perturbation * jitter(i)) / s`, evaluated in
/// f64, where `c` is the centroid and `s` the extent if above 1 (shifting the lift by an
/// affine function of p and scaling it leaves the hull's combinatorics
/// unchanged; it only makes the floating-point filter succeed more often).
/// The xyz coordinates are the input points themselves, so tetrahedron
/// orientations are exact for the input. All predicates are exact on these
/// values. A lifted point exactly on the lower hull without being one of its
/// vertices is reported redundant; with the default perturbation this needs
/// an exact coincidence of perturbed weights.
///
/// Exactness needs every coordinate and every h_i to be 0 or of magnitude
/// between 2^-128 and 2^128 (about 2.9e-39 to 3.4e38); otherwise the result
/// is `error.InputOutOfRange`. As |h_i| <= 3 s + |w_i - perturbation *
/// jitter(i)| / s, this only rules out absurdly large coordinates or
/// weights, or a height that cancels to a tiny nonzero value.
///
/// Points that all lie in a plane or on a line, and inputs of fewer than 5
/// points, are triangulated in their affine hull (see `Triangulation.dim`).
pub fn triangulate(allocator: Allocator, points: []const Vec3, weights: []const f64, options: Options) Error!Triangulation {
    if (points.len != weights.len or points.len == 0) return error.InsufficientPoints;
    return triangulateLifted(allocator, points, weights, options, .auto);
}

/// Delaunay triangulation of `points`: `triangulate` with all weights zero,
/// without a weights slice. The result is identical.
pub fn delaunay(allocator: Allocator, points: []const Vec3, options: Options) Error!Triangulation {
    if (points.len == 0) return error.InsufficientPoints;
    return triangulateLifted(allocator, points, null, options, .auto);
}

/// `auto` is the incremental construction with Quickhull as fallback; the
/// tests also run Quickhull alone.
const Method = enum { auto, quickhull };

fn triangulateLifted(allocator: Allocator, points: []const Vec3, weights: ?[]const f64, options: Options, method: Method) Error!Triangulation {
    const n = points.len;

    // Lift relative to the centroid: the lift changes by an affine function,
    // so the hull is combinatorially unchanged while magnitudes shrink.
    var c: Vec3 = .{ 0, 0, 0 };
    for (points, 0..) |p, i| {
        const w = if (weights) |ws| ws[i] else 0.0;
        if (!std.math.isFinite(p[0] + p[1] + p[2] + w)) return error.NonFiniteInput;
        for (0..3) |a| c[a] += p[a];
    }
    for (0..3) |a| c[a] /= @floatFromInt(n);

    const lifted = try allocator.alloc(quickhull.Vec4, n);
    defer allocator.free(lifted);
    var extent: f64 = 0.0;
    for (points, lifted, 0..) |p, *l, i| {
        const w = if (weights) |ws| ws[i] else 0.0;
        const q = sub(p, c);
        l.* = .{ p[0], p[1], p[2], dot(q, q) - w + options.perturbation * jitter(i) };
        for (q) |x| extent = @max(extent, @abs(x));
    }
    // Scale the lifted coordinate to the range of the others (qhull's Qbb).
    // The predicates are exact either way; this keeps the floating-point
    // distances used to pick the next hull point well balanced.
    // The predicates are exact on these values only within a magnitude
    // range (see predicates.zig); this also rejects an infinite or NaN lift
    // from finite but huge input. (Dividing by 1 changes nothing.)
    const scale = if (extent > 1.0) extent else 1.0;
    var in_range = true;
    for (lifted) |*l| {
        l[3] /= scale;
        in_range = in_range and predicates.inRange(l[0]) and predicates.inRange(l[1]) and
            predicates.inRange(l[2]) and predicates.inRange(l[3]);
    }
    if (!in_range) return error.InputOutOfRange;

    if (n < 5) return lowerDimensional(allocator, points, lifted);
    // Quickhull's start decides whether the input counts as
    // full-dimensional; the fast path only runs when it does, so both paths
    // fail on the same inputs.
    const simplex = quickhull.findInitialSimplex(lifted) catch return lowerDimensional(allocator, points, lifted);
    const s = simplex;
    if (predicates.orient4d(lifted[s[0]], lifted[s[1]], lifted[s[2]], lifted[s[3]], lifted[s[4]]) == 0) {
        return lowerDimensional(allocator, points, lifted);
    }

    // Incremental construction; on an exact tie, Quickhull (see
    // `incremental.build` for why both give the same tetrahedra).
    if (method == .auto) {
        if (try incremental.build(allocator, lifted)) |facets| {
            return finishTets(allocator, n, facets, options);
        }
    }

    var hull = quickhull.buildHull(allocator, lifted) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InsufficientPoints => return error.InsufficientPoints,
        error.DegenerateInput => return lowerDimensional(allocator, points, lifted),
    };
    defer hull.deinit();

    var tets: std.ArrayList([4]u32) = .empty;
    errdefer tets.deinit(allocator);
    for (hull.facets) |f| {
        const v = f.vertices;
        // The outward normal's lifted component is the orientation of the
        // projected tetrahedron (the facet's vertex order makes outside
        // positive). Lower facets have it negative; zero is a vertical facet,
        // whose projection is flat.
        if (predicates.orient3d(points[v[0]], points[v[1]], points[v[2]], points[v[3]]) >= 0) continue;
        try tets.append(allocator, v);
    }
    if (tets.items.len == 0) return error.DegenerateInput;
    return finishTets(allocator, n, try tets.toOwnedSlice(allocator), options);
}

/// Takes ownership of `tets` (lower facets of the lifted hull): sorts each
/// tetrahedron's vertices, the list if asked, and finds the redundant points.
fn finishTets(allocator: Allocator, n: usize, tets: [][4]u32, options: Options) Error!Triangulation {
    errdefer allocator.free(tets);
    const used = try allocator.alloc(bool, n);
    defer allocator.free(used);
    @memset(used, false);
    for (tets) |*t| {
        t.* = sort4(t.*);
        for (t) |v| used[v] = true;
    }
    if (options.sort) try sortTets(allocator, tets, n);

    var count: usize = 0;
    for (used) |u| count += @intFromBool(!u);
    const redundant = try allocator.alloc(u32, count);
    count = 0;
    for (used, 0..) |u, i| {
        if (!u) {
            redundant[count] = @intCast(i);
            count += 1;
        }
    }
    return .{ .tets = tets, .redundant = redundant };
}

/// The four values in ascending order (a sorting network).
fn sort4(t: [4]u32) [4]u32 {
    var v = t;
    inline for (.{ .{ 0, 1 }, .{ 2, 3 }, .{ 0, 2 }, .{ 1, 3 }, .{ 1, 2 } }) |p| {
        const lo = @min(v[p[0]], v[p[1]]);
        const hi = @max(v[p[0]], v[p[1]]);
        v[p[0]] = lo;
        v[p[1]] = hi;
    }
    return v;
}

/// Lexicographic sort of tetrahedra with ascending vertices below `n`:
/// counting sort by the first vertex, then insertion sort of the (short)
/// runs that share it.
fn sortTets(allocator: Allocator, tets: [][4]u32, n: usize) Allocator.Error!void {
    const start = try allocator.alloc(u32, n + 1);
    defer allocator.free(start);
    @memset(start, 0);
    for (tets) |t| start[t[0] + 1] += 1;
    for (1..n + 1) |i| start[i] += start[i - 1];
    const tmp = try allocator.alloc([4]u32, tets.len);
    defer allocator.free(tmp);
    for (tets) |t| {
        tmp[start[t[0]]] = t;
        start[t[0]] += 1;
    }
    // start[v] is now the end of run v. Runs are short for most inputs,
    // but one vertex can be in almost every tetrahedron (a point at the
    // centre of a sphere of points), so long runs get an O(k log k) sort.
    var begin: usize = 0;
    for (start[0..n]) |end| {
        const run = tmp[begin..end];
        begin = end;
        if (run.len > 32) {
            std.sort.pdq([4]u32, run, {}, lessTailCtx);
            continue;
        }
        var i: usize = 1;
        while (i < run.len) : (i += 1) {
            const x = run[i];
            var j = i;
            while (j > 0 and lessTail(x, run[j - 1])) : (j -= 1) run[j] = run[j - 1];
            run[j] = x;
        }
    }
    @memcpy(tets, tmp);
}

/// Exact sign of the orientation of three points in the plane of the
/// coordinates `axes`; positive is counter-clockwise.
fn orient2d(a: [2]f64, b: [2]f64, c: [2]f64) i8 {
    // The same determinant as the orientation of the three points at height
    // 0 and a fourth one above them.
    const sign = predicates.orient3d(.{ a[0], a[1], 0 }, .{ b[0], b[1], 0 }, .{ c[0], c[1], 0 }, .{ 0, 0, 1 });
    const unit = predicates.orient3d(.{ 0, 0, 0 }, .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 });
    return sign * unit;
}

const axis_pairs = [3][2]u8{ .{ 0, 1 }, .{ 0, 2 }, .{ 1, 2 } };

/// Triangulation of points that the 4D hull cannot take: fewer than five,
/// or all in one plane. `lifted[i]` is `(p_i, h_i)`.
///
/// The affine hull of the points is found exactly. Within it the lifted
/// points are related to `(coordinates, h)` by an affine map that keeps the
/// h direction, where `coordinates` are one or two input coordinates on
/// which the hull projects injectively; so the regular triangulation is the
/// lower hull of those lower-dimensional points, again with exact
/// predicates on fixed values.
fn lowerDimensional(allocator: Allocator, points: []const Vec3, lifted: []const quickhull.Vec4) Error!Triangulation {
    const n = points.len;
    const p0 = points[0];
    const one = for (points[1..], 1..) |p, i| {
        if (p[0] != p0[0] or p[1] != p0[1] or p[2] != p0[2]) break i;
    } else return lowestPoint(allocator, lifted);
    const p1 = points[one];

    var pair: [2]u8 = undefined;
    const two = search: for (points, 0..) |p, i| {
        for (axis_pairs) |ax| {
            if (orient2d(.{ p0[ax[0]], p0[ax[1]] }, .{ p1[ax[0]], p1[ax[1]] }, .{ p[ax[0]], p[ax[1]] }) != 0) {
                pair = ax;
                break :search i;
            }
        }
    } else {
        const axis: u8 = for (0..3) |a| {
            if (p0[a] != p1[a]) break @intCast(a);
        } else unreachable;
        return lowerHull2(allocator, lifted, axis);
    };

    const three = for (points, 0..) |p, i| {
        if (predicates.orient3d(p0, p1, points[two], p) != 0) break i;
    } else return lowerHull3(allocator, lifted, pair, .{ 0, @intCast(one), @intCast(two) });

    // Full-dimensional after all: four points are one tetrahedron, and five
    // or more should not have ended up here.
    if (n != 4) return error.DegenerateInput;
    _ = three;
    const tets = try allocator.alloc([4]u32, 1);
    tets[0] = .{ 0, 1, 2, 3 };
    return .{ .tets = tets, .redundant = &.{} };
}

fn finishLower(allocator: Allocator, n: usize, dim: u8, cells: *std.ArrayList([4]u32)) Error!Triangulation {
    const used = try allocator.alloc(bool, n);
    defer allocator.free(used);
    @memset(used, false);
    for (cells.items) |*c| {
        std.mem.sort(u32, c[0 .. dim + 1], {}, std.sort.asc(u32));
        for (c[0 .. dim + 1]) |v| used[v] = true;
    }
    std.mem.sort([4]u32, cells.items, {}, lessTet);
    var redundant: std.ArrayList(u32) = .empty;
    errdefer redundant.deinit(allocator);
    for (used, 0..) |u, i| {
        if (!u) try redundant.append(allocator, @intCast(i));
    }
    const redundant_owned = try redundant.toOwnedSlice(allocator);
    errdefer allocator.free(redundant_owned);
    return .{ .tets = &.{}, .redundant = redundant_owned, .dim = dim, .lower = try cells.toOwnedSlice(allocator) };
}

/// All points at one position: the heaviest ball (lowest lift) hides the rest.
fn lowestPoint(allocator: Allocator, lifted: []const quickhull.Vec4) Error!Triangulation {
    var best: u32 = 0;
    for (lifted, 0..) |l, i| {
        if (l[3] < lifted[best][3]) best = @intCast(i);
    }
    var cells: std.ArrayList([4]u32) = .empty;
    defer cells.deinit(allocator);
    try cells.append(allocator, .{ best, no_vertex, no_vertex, no_vertex });
    return finishLower(allocator, lifted.len, 0, &cells);
}

/// Points on a line that `axis` parametrises: the lower hull of `(x, h)`.
fn lowerHull2(allocator: Allocator, lifted: []const quickhull.Vec4, axis: u8) Error!Triangulation {
    const order = try allocator.alloc(u32, lifted.len);
    defer allocator.free(order);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    const Context = struct {
        lifted: []const quickhull.Vec4,
        axis: u8,
        fn less(ctx: @This(), a: u32, b: u32) bool {
            const xa = ctx.lifted[a][ctx.axis];
            const xb = ctx.lifted[b][ctx.axis];
            if (xa != xb) return xa < xb;
            if (ctx.lifted[a][3] != ctx.lifted[b][3]) return ctx.lifted[a][3] < ctx.lifted[b][3];
            return a < b;
        }
    };
    std.mem.sort(u32, order, Context{ .lifted = lifted, .axis = axis }, Context.less);

    var chain: std.ArrayList(u32) = .empty;
    defer chain.deinit(allocator);
    for (order) |i| {
        const p: [2]f64 = .{ lifted[i][axis], lifted[i][3] };
        // Of several points at one position only the lowest can be a vertex.
        if (chain.items.len > 0 and lifted[chain.items[chain.items.len - 1]][axis] == p[0]) continue;
        while (chain.items.len >= 2) {
            const a = lifted[chain.items[chain.items.len - 2]];
            const b = lifted[chain.items[chain.items.len - 1]];
            // A point on the segment is not a vertex ("on is not below").
            if (orient2d(.{ a[axis], a[3] }, .{ b[axis], b[3] }, p) > 0) break;
            _ = chain.pop();
        }
        try chain.append(allocator, i);
    }
    var cells: std.ArrayList([4]u32) = .empty;
    defer cells.deinit(allocator);
    for (chain.items[0 .. chain.items.len - 1], chain.items[1..]) |a, b| {
        try cells.append(allocator, .{ a, b, no_vertex, no_vertex });
    }
    return finishLower(allocator, lifted.len, 1, &cells);
}

/// Points in a plane that the coordinates `pair` parametrise: the lower
/// hull of `(u, v, h)`, built by inserting the points one at a time.
/// `seed` are three points that are not collinear. Every insertion scans
/// all faces, which is quadratic and fine for the inputs that end up here.
fn lowerHull3(allocator: Allocator, lifted: []const quickhull.Vec4, pair: [2]u8, seed: [3]u32) Error!Triangulation {
    const n = lifted.len;
    const q = try allocator.alloc(Vec3, n);
    defer allocator.free(q);
    for (q, lifted) |*o, l| o.* = .{ l[pair[0]], l[pair[1]], l[3] };

    var cells: std.ArrayList([4]u32) = .empty;
    defer cells.deinit(allocator);

    const apex = for (0..n) |i| {
        if (predicates.orient3d(q[seed[0]], q[seed[1]], q[seed[2]], q[i]) != 0) break @as(u32, @intCast(i));
    } else {
        // The lifted points are coplanar: three points are one triangle,
        // more would need weights that cancel the paraboloid exactly.
        if (n != 3) return error.DegenerateInput;
        try cells.append(allocator, .{ seed[0], seed[1], seed[2], no_vertex });
        return finishLower(allocator, n, 2, &cells);
    };

    // Faces are oriented so that a point outside the hull is on the
    // positive side of a face it can see.
    var faces: std.ArrayList([3]u32) = .empty;
    defer faces.deinit(allocator);
    const corners = [4]u32{ seed[0], seed[1], seed[2], apex };
    for (0..4) |skip| {
        var f: [3]u32 = undefined;
        var j: usize = 0;
        for (corners, 0..) |c, i| {
            if (i == skip) continue;
            f[j] = c;
            j += 1;
        }
        if (predicates.orient3d(q[f[0]], q[f[1]], q[f[2]], q[corners[skip]]) > 0) std.mem.swap(u32, &f[1], &f[2]);
        try faces.append(allocator, f);
    }

    var visible_edges: std.AutoHashMapUnmanaged([2]u32, void) = .empty;
    defer visible_edges.deinit(allocator);
    var horizon: std.ArrayList([2]u32) = .empty;
    defer horizon.deinit(allocator);

    for (0..n) |pi| {
        const p: u32 = @intCast(pi);
        if (std.mem.indexOfScalar(u32, &corners, p) != null) continue;
        visible_edges.clearRetainingCapacity();
        horizon.clearRetainingCapacity();
        // Visible faces are removed by swapping the last face in.
        var i: usize = 0;
        while (i < faces.items.len) {
            const f = faces.items[i];
            if (predicates.orient3d(q[f[0]], q[f[1]], q[f[2]], q[p]) > 0) {
                for (0..3) |e| try visible_edges.put(allocator, .{ f[e], f[(e + 1) % 3] }, {});
                _ = faces.swapRemove(i);
            } else i += 1;
        }
        // An edge of the visible region whose other side stays is on the
        // horizon; the new face keeps the edge's direction.
        var it = visible_edges.keyIterator();
        while (it.next()) |e| {
            if (!visible_edges.contains(.{ e[1], e[0] })) try horizon.append(allocator, e.*);
        }
        for (horizon.items) |e| try faces.append(allocator, .{ e[0], e[1], p });
    }

    for (faces.items) |f| {
        // A face is on the lower hull when a point straight below one of
        // its corners is outside.
        var below = q[f[0]];
        below[2] -= @max(1.0, @abs(below[2]));
        if (predicates.orient3d(q[f[0]], q[f[1]], q[f[2]], below) > 0) {
            try cells.append(allocator, .{ f[0], f[1], f[2], no_vertex });
        }
    }
    if (cells.items.len == 0) return error.DegenerateInput;
    return finishLower(allocator, n, 2, &cells);
}

/// Lexicographic order of the last three entries.
inline fn lessTail(a: [4]u32, b: [4]u32) bool {
    const ka = @as(u64, a[1]) << 32 | a[2];
    const kb = @as(u64, b[1]) << 32 | b[2];
    return ka < kb or (ka == kb and a[3] < b[3]);
}

fn lessTailCtx(_: void, a: [4]u32, b: [4]u32) bool {
    return lessTail(a, b);
}

fn lessTet(_: void, a: [4]u32, b: [4]u32) bool {
    return std.mem.order(u32, &a, &b) == .lt;
}

/// Counts saturate at `maxInt(u32)`.
pub const Report = struct {
    /// Triangles shared by more than two tetrahedra (must be 0).
    non_manifold_faces: u32 = 0,
    /// Interior triangles whose two tetrahedra lie on the same side (must be 0).
    overlapping_pairs: u32 = 0,
    /// Interior triangles violating local regularity beyond tolerance.
    irregular_faces: u32 = 0,
    /// Triangles with a single tetrahedron (the boundary of the hull).
    boundary_faces: u32 = 0,
    /// Most negative power excess found over interior faces.
    worst_excess: f64 = 0.0,

    pub fn ok(self: Report) bool {
        return self.non_manifold_faces == 0 and self.overlapping_pairs == 0 and self.irregular_faces == 0;
    }
};

/// Check that the tetrahedra form a locally regular triangulation: every
/// interior triangle has exactly two tetrahedra on opposite sides, and each
/// opposite vertex is outside the other's orthosphere. Local regularity of a
/// triangulation of the convex hull implies global regularity.
pub fn verify(
    allocator: Allocator,
    points: []const Vec3,
    weights: []const f64,
    tets: []const [4]u32,
    tol: f64,
) Allocator.Error!Report {
    if (tets.len == 0) return .{};
    // Faces are packed as `tet << 2 | position`; 32 bits hold them up to
    // 2^30 tetrahedra, which covers any realistic input at half the memory.
    if (tets.len <= std.math.maxInt(u32) / 4) return verifyIndexed(u32, allocator, points, weights, tets, tol);
    return verifyIndexed(u64, allocator, points, weights, tets, tol);
}

/// `verify` with faces, group bounds and table slots indexed by `Index`.
fn verifyIndexed(
    comptime Index: type,
    allocator: Allocator,
    points: []const Vec3,
    weights: []const f64,
    tets: []const [4]u32,
    tol: f64,
) Allocator.Error!Report {
    var report: Report = .{};

    // Faces as `tet << 2 | omitted position`, grouped by their first
    // vertex with a counting sort that keeps tetrahedron order.
    var vertices: usize = 0;
    for (tets) |t| {
        for (t) |v| vertices = @max(vertices, @as(usize, v) + 1);
    }
    const start = try allocator.alloc(Index, vertices + 1);
    defer allocator.free(start);
    @memset(start, 0);
    for (tets) |t| {
        // The first vertex of the face omitting position 0 is t[1], of
        // the others t[0].
        start[t[1] + 1] += 1;
        start[t[0] + 1] += 3;
    }
    for (1..vertices + 1) |i| start[i] += start[i - 1];
    const faces = try allocator.alloc(Index, 4 * tets.len);
    defer allocator.free(faces);
    for (tets, 0..) |t, ti| {
        for (0..4) |skip| {
            const first = t[if (skip == 0) 1 else 0];
            faces[start[first]] = @intCast(ti << 2 | skip);
            start[first] += 1;
        }
    }
    // start[v] is now the end of group v.

    // For an interior face that passes the side test, the opposite vertex
    // of its second tetrahedron, stored at the first one's face: the
    // orthosphere test then runs once per tetrahedron.
    const across = try allocator.alloc(u32, 4 * tets.len);
    defer allocator.free(across);
    @memset(across, no_vertex);
    var any_across = false;

    // Within a group, equal faces meet in a small open-addressing table
    // keyed by the other two vertices; slots hold the first two faces (in
    // tetrahedron order) and the count.
    const Slot = struct { key: u64 = 0, stamp: u32 = 0, count: u32 = 0, face: [2]Index = .{ 0, 0 } };
    var table: []Slot = &.{};
    defer allocator.free(table);
    var used: std.ArrayList(Index) = .empty;
    defer used.deinit(allocator);
    var stamp: u32 = 0;
    var shift: u6 = 0;

    var begin: usize = 0;
    for (start[0..vertices]) |end| {
        defer begin = end;
        if (end == begin) continue;
        const want = @max(64, std.math.ceilPowerOfTwoAssert(usize, 2 * (end - begin)));
        if (want > table.len) {
            allocator.free(table);
            table = &.{};
            table = try allocator.alloc(Slot, want);
            @memset(table, .{});
            stamp = 0;
            shift = @intCast(64 - @as(u32, std.math.log2_int(usize, want)));
        }
        stamp +%= 1;
        if (stamp == 0) {
            @memset(table, .{});
            stamp = 1;
        }
        used.clearRetainingCapacity();
        try used.ensureTotalCapacity(allocator, end - begin);
        const mask = table.len - 1;
        for (faces[begin..end]) |face| {
            const f = faceKey(tets[face >> 2], @intCast(face & 3));
            const key = @as(u64, f[1]) << 32 | f[2];
            var i: usize = @intCast((key *% 0x9e3779b97f4a7c15) >> shift);
            while (true) : (i = (i + 1) & mask) {
                const slot = &table[i];
                if (slot.stamp != stamp) {
                    slot.* = .{ .key = key, .stamp = stamp, .count = 1, .face = .{ face, 0 } };
                    used.appendAssumeCapacity(@intCast(i));
                    break;
                }
                if (slot.key == key) {
                    if (slot.count < 2) slot.face[slot.count] = face;
                    slot.count +|= 1;
                    break;
                }
            }
        }
        for (used.items) |si| {
            const slot = table[si];
            if (slot.count == 1) {
                report.boundary_faces +|= 1;
                continue;
            }
            if (slot.count > 2) {
                report.non_manifold_faces +|= 1;
                continue;
            }
            const fa = slot.face[0];
            const fb = slot.face[1];
            const f = faceKey(tets[fa >> 2], @intCast(fa & 3));
            const opp_a = tets[fa >> 2][fa & 3];
            const opp_b = tets[fb >> 2][fb & 3];
            const a = points[f[0]];
            const b = points[f[1]];
            const c = points[f[2]];
            const va = volume6(a, b, c, points[opp_a]);
            const vb = volume6(a, b, c, points[opp_b]);
            if (va * vb > 0.0) {
                report.overlapping_pairs +|= 1;
                continue;
            }
            across[fa] = opp_b;
            any_across = true;
        }
    }
    if (!any_across) return report;

    for (tets, 0..) |t, ti| {
        const opp = across[4 * ti ..][0..4];
        if (opp[0] == no_vertex and opp[1] == no_vertex and opp[2] == no_vertex and opp[3] == no_vertex) continue;
        const pts = [4]Vec3{ points[t[0]], points[t[1]], points[t[2]], points[t[3]] };
        const ws = [4]f64{ weights[t[0]], weights[t[1]], weights[t[2]], weights[t[3]] };
        const sphere = ortho.orthoSphere(&pts, &ws) orelse continue;
        for (opp) |o| {
            if (o == no_vertex) continue;
            const ex = certifiedExcess(sphere, &pts, &ws, points[o], weights[o], tol) orelse continue;
            report.worst_excess = @min(report.worst_excess, ex);
            if (ex < -tol) report.irregular_faces +|= 1;
        }
    }
    return report;
}

/// Power excess of `(q, wq)` over the orthosphere of `pts`, accurate to a
/// small fraction of `tol`: the f64 value when its error bound allows,
/// otherwise recomputed in double-double. A nearly flat tetrahedron has a huge
/// orthosphere, and the excess of its neighbor is then a small difference
/// of huge terms. Null when even double-double cannot resolve the sign, which only a
/// tetrahedron flat to about 1e-22 of its size can cause.
fn certifiedExcess(sphere: ortho.Sphere, pts: []const Vec3, ws: []const f64, q: Vec3, wq: f64, tol: f64) ?f64 {
    const ex = sphere.excess(q, wq);
    const err = sphere.excessErr(q, wq);
    const slack = 1e-3 * tol;
    if (err <= slack or ex - err >= 0.0) return ex;
    const wide = ortho.excessWide(pts, ws, q, wq) orelse return null;
    if (wide.err <= slack or wide.value - wide.err >= 0.0) return wide.value;
    if (wide.value + wide.err < -tol) return wide.value;
    return null;
}

/// The face of `t` omitting position `skip`, in order.
fn faceKey(t: [4]u32, skip: u32) [3]u32 {
    return switch (skip) {
        0 => .{ t[1], t[2], t[3] },
        1 => .{ t[0], t[2], t[3] },
        2 => .{ t[0], t[1], t[3] },
        else => .{ t[0], t[1], t[2] },
    };
}

// ===== Tests =====

const testing = std.testing;

const Rng = struct {
    state: u64,
    fn next(self: *Rng) f64 {
        self.state = self.state *% 6364136223846793005 +% 1442695040888963407;
        return @as(f64, @floatFromInt(self.state >> 11)) / @as(f64, 1 << 53);
    }
};

/// O(n * tets) check of the global empty-orthosphere property.
fn expectGloballyRegular(points: []const Vec3, weights: []const f64, tri: Triangulation, tol: f64) !void {
    for (tri.tets) |t| {
        const pts = [4]Vec3{ points[t[0]], points[t[1]], points[t[2]], points[t[3]] };
        const ws = [4]f64{ weights[t[0]], weights[t[1]], weights[t[2]], weights[t[3]] };
        const s = orthoSphere(&pts, &ws).?;
        for (points, weights) |p, w| {
            try testing.expect(s.excess(p, w) > -tol);
        }
    }
}

fn hullVolume6(points: []const Vec3, tri: Triangulation) f64 {
    var v: f64 = 0.0;
    for (tri.tets) |t| v += @abs(volume6(points[t[0]], points[t[1]], points[t[2]], points[t[3]]));
    return v;
}

test "orthoSphere: unweighted tetrahedron is the circumsphere" {
    const pts = [_]Vec3{ .{ 1, 1, 1 }, .{ 1, -1, -1 }, .{ -1, 1, -1 }, .{ -1, -1, 1 } };
    const ws = [_]f64{ 0, 0, 0, 0 };
    const s = orthoSphere(&pts, &ws).?;
    try testing.expectApproxEqAbs(@as(f64, 3.0), s.power, 1e-12);
    for (s.center) |x| try testing.expectApproxEqAbs(@as(f64, 0.0), x, 1e-12);
    const e = orthoSphere(pts[0..2], ws[0..2]).?;
    try testing.expectApproxEqAbs(@as(f64, 2.0), e.power, 1e-12);
}

test "orthoSphere: two touching balls meet at power zero" {
    const pts = [_]Vec3{ .{ 0, 0, 0 }, .{ 3, 0, 0 } };
    const ws = [_]f64{ 1.0, 4.0 };
    const s = orthoSphere(&pts, &ws).?;
    try testing.expectApproxEqAbs(@as(f64, 0.0), s.power, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1.0), s.center[0], 1e-12);
}

test "orthoSphere and verify: nearly coplanar pocket spheres" {
    // Alpha-sphere centers on one Voronoi facet of a protein, coplanar to
    // rounding. The tetrahedron {0, 1, 2, 4} has orthosphere power 9.136e25
    // (exact rational arithmetic); the former Gram-matrix solve gave -3.49
    // and made `verify` report two irregular faces at excess -0.13.
    const allocator = testing.allocator;
    const pts = [_]Vec3{
        .{ -79.89980126058686, -4.529316592578626, 3.8249664058791093 },
        .{ -79.79227773120822, -5.512998043260147, 4.92263927115941 },
        .{ -79.86368977956376, -5.937150802077377, 5.109485854045207 },
        .{ -80.42374842348192, -6.924339390622948, 4.5864146594831965 },
        .{ -81.0360452793012, -6.686716947522887, 2.895173193635079 },
    };
    const ws = [_]f64{ 9.070649821996291, 5.164983766520211, 4.3465919964737845, 3.7228991054662144, 7.351216503914152 };
    const s = orthoSphere(&.{ pts[0], pts[1], pts[2], pts[4] }, &.{ ws[0], ws[1], ws[2], ws[4] }).?;
    try testing.expectApproxEqRel(@as(f64, 9.136380161066274e25), s.power, 1e-9);
    var tri = try triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    const report = try verify(allocator, &pts, &ws, tri.tets, 1e-5);
    try testing.expect(report.ok());
    try testing.expect(report.worst_excess > -1e-9);
}

test "orthoSphere: collinear points are rejected" {
    const pts = [_]Vec3{ .{ 0, 0, 0 }, .{ 1, 0, 0 }, .{ 2, 0, 0 } };
    const ws = [_]f64{ 0, 0, 0 };
    try testing.expect(orthoSphere(&pts, &ws) == null);
}

test "triangulate: random unweighted points are Delaunay" {
    const allocator = testing.allocator;
    var rng = Rng{ .state = 42 };
    var pts: [200]Vec3 = undefined;
    const ws: [200]f64 = @splat(0.0);
    for (&pts) |*p| p.* = .{ rng.next() * 20.0, rng.next() * 20.0, rng.next() * 20.0 };

    var tri = try triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), tri.redundant.len);
    try expectGloballyRegular(&pts, &ws, tri, 1e-8);
    const report = try verify(allocator, &pts, &ws, tri.tets, 1e-8);
    try testing.expect(report.ok());
    try testing.expect(report.boundary_faces >= 4);
}

test "triangulate: random weighted points are regular" {
    const allocator = testing.allocator;
    var rng = Rng{ .state = 7 };
    var pts: [300]Vec3 = undefined;
    var ws: [300]f64 = undefined;
    for (&pts, &ws) |*p, *w| {
        p.* = .{ rng.next() * 15.0, rng.next() * 15.0, rng.next() * 15.0 };
        const r = 1.0 + rng.next() * 2.0;
        w.* = r * r;
    }
    var tri = try triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    try expectGloballyRegular(&pts, &ws, tri, 1e-8);
    const report = try verify(allocator, &pts, &ws, tri.tets, 1e-8);
    try testing.expect(report.ok());

    // Redundant points must be exactly those missing from the tetrahedra.
    var seen: [300]bool = @splat(false);
    for (tri.tets) |t| {
        for (t) |v| seen[v] = true;
    }
    var missing: usize = 0;
    for (seen) |s| {
        if (!s) missing += 1;
    }
    try testing.expectEqual(missing, tri.redundant.len);
}

test "triangulate: a small ball buried in a big one is redundant" {
    const allocator = testing.allocator;
    const pts = [_]Vec3{
        .{ 0, 0, 0 },     .{ 4, 0, 0 },       .{ 0, 4, 0 }, .{ 0, 0, 4 }, .{ 4, 4, 4 },
        .{ 1, 1.2, 0.9 }, .{ 1.1, 1.1, 1.0 },
    };
    // Point 5 is a large ball; point 6 is a tiny ball deep inside it.
    const ws = [_]f64{ 1, 1, 1, 1, 1, 9.0, 0.01 };
    var tri = try triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    try testing.expectEqualSlices(u32, &.{6}, tri.redundant);
    try expectGloballyRegular(&pts, &ws, tri, 1e-9);
}

test "triangulate: tetrahedra fill the convex hull" {
    const allocator = testing.allocator;
    // Cube corners plus interior points; hull volume is 8, so 6V = 48.
    var pts: [8 + 40]Vec3 = undefined;
    var ws: [8 + 40]f64 = undefined;
    var rng = Rng{ .state = 99 };
    for (0..8) |i| {
        pts[i] = .{
            if (i & 1 != 0) 1.0 else -1.0,
            if (i & 2 != 0) 1.0 else -1.0,
            if (i & 4 != 0) 1.0 else -1.0,
        };
        ws[i] = 0.0;
    }
    for (8..48) |i| {
        pts[i] = .{ rng.next() * 1.8 - 0.9, rng.next() * 1.8 - 0.9, rng.next() * 1.8 - 0.9 };
        ws[i] = 0.0;
    }
    var tri = try triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    try testing.expectApproxEqAbs(@as(f64, 48.0), hullVolume6(&pts, tri), 1e-9);
    const report = try verify(allocator, &pts, &ws, tri.tets, 1e-9);
    try testing.expect(report.ok());
}

test "triangulate: four points are one tetrahedron" {
    const allocator = testing.allocator;
    const few = [_]Vec3{ .{ 0, 0, 0 }, .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } };
    var tri = try triangulate(allocator, &few, &.{ 0, 0, 0, 0 }, .{});
    defer tri.deinit(allocator);
    try testing.expectEqual(@as(u8, 3), tri.dim);
    try testing.expectEqualSlices([4]u32, &.{.{ 0, 1, 2, 3 }}, tri.cells());
    try testing.expectEqual(@as(usize, 0), tri.redundant.len);
    try testing.expectError(error.InsufficientPoints, triangulate(allocator, &.{}, &.{}, .{}));
}

test "triangulate: planar grids are triangulated in their plane" {
    const allocator = testing.allocator;
    const m = 6;
    // Coefficients that keep the points exactly coplanar in f64; a plane
    // with rounded coordinates is a (thin) full-dimensional input.
    const planes = [_][3]f64{ .{ 0, 0, 2.5 }, .{ 1, 2, 0 }, .{ -0.25, 0.5, 11 } };
    for (planes) |pl| {
        for ([_]u8{ 0, 1, 2 }) |up| {
            var pts: [m * m]Vec3 = undefined;
            for (&pts, 0..) |*p, i| {
                const u: f64 = @floatFromInt(i % m);
                const v: f64 = @floatFromInt(i / m);
                // `up` is the coordinate that depends on the other two.
                p.*[up] = pl[0] * u + pl[1] * v + pl[2];
                p.*[(up + 1) % 3] = u;
                p.*[(up + 2) % 3] = v;
            }
            const ws: [m * m]f64 = @splat(1.0);
            var tri = try triangulate(allocator, &pts, &ws, .{});
            defer tri.deinit(allocator);
            try testing.expectEqual(@as(u8, 2), tri.dim);
            try testing.expectEqual(@as(usize, 0), tri.tets.len);
            try testing.expectEqual(@as(usize, 2 * (m - 1) * (m - 1)), tri.cells().len);
            try testing.expectEqual(@as(usize, 0), tri.redundant.len);
            for (tri.cells()) |c| {
                try testing.expect(c[0] < c[1] and c[1] < c[2]);
                try testing.expectEqual(no_vertex, c[3]);
            }
        }
    }
}

test "triangulate: a buried point of a planar input is redundant" {
    const allocator = testing.allocator;
    const pts = [_]Vec3{ .{ 0, 0, 1 }, .{ 4, 0, 1 }, .{ 0, 4, 1 }, .{ 1, 1, 1 }, .{ 4, 4, 1 } };
    // Point 3 is a much smaller ball inside the others.
    var tri = try triangulate(allocator, &pts, &.{ 9, 9, 9, -50, 9 }, .{});
    defer tri.deinit(allocator);
    try testing.expectEqual(@as(u8, 2), tri.dim);
    try testing.expectEqual(@as(usize, 2), tri.cells().len);
    try testing.expectEqualSlices(u32, &.{3}, tri.redundant);

    // Three points are one triangle.
    var one = try triangulate(allocator, pts[0..3], &.{ 1, 2, 3 }, .{});
    defer one.deinit(allocator);
    try testing.expectEqualSlices([4]u32, &.{.{ 0, 1, 2, no_vertex }}, one.cells());
}

test "triangulate: collinear points become a chain" {
    const allocator = testing.allocator;
    // Out of order along the line, with a duplicate position and a buried ball.
    const pts = [_]Vec3{ .{ 3, 6, -3 }, .{ 0, 0, 0 }, .{ 1, 2, -1 }, .{ 2, 4, -2 }, .{ 1, 2, -1 }, .{ 4, 8, -4 } };
    var tri = try triangulate(allocator, &pts, &.{ 1, 1, 1, -30, 0.5, 1 }, .{});
    defer tri.deinit(allocator);
    try testing.expectEqual(@as(u8, 1), tri.dim);
    const expected = [_][4]u32{
        .{ 0, 2, no_vertex, no_vertex },
        .{ 0, 5, no_vertex, no_vertex },
        .{ 1, 2, no_vertex, no_vertex },
    };
    try testing.expectEqualSlices([4]u32, &expected, tri.cells());
    try testing.expectEqualSlices(u32, &.{ 3, 4 }, tri.redundant);

    var two = try triangulate(allocator, pts[0..2], &.{ 0, 0 }, .{});
    defer two.deinit(allocator);
    try testing.expectEqualSlices([4]u32, &.{.{ 0, 1, no_vertex, no_vertex }}, two.cells());
}

test "triangulate: coincident points keep the largest ball" {
    const allocator = testing.allocator;
    const pts = [_]Vec3{ .{ 1, 2, 3 }, .{ 1, 2, 3 }, .{ 1, 2, 3 } };
    var tri = try triangulate(allocator, &pts, &.{ 1, 4, 2 }, .{});
    defer tri.deinit(allocator);
    try testing.expectEqual(@as(u8, 0), tri.dim);
    try testing.expectEqualSlices([4]u32, &.{.{ 1, no_vertex, no_vertex, no_vertex }}, tri.cells());
    try testing.expectEqualSlices(u32, &.{ 0, 2 }, tri.redundant);

    var single = try triangulate(allocator, pts[0..1], &.{0}, .{});
    defer single.deinit(allocator);
    try testing.expectEqual(@as(usize, 1), single.cells().len);
}

test "triangulate: degenerate cubic grid keeps every point" {
    const allocator = testing.allocator;
    const m = 5;
    var pts: [m * m * m]Vec3 = undefined;
    const ws: [m * m * m]f64 = @splat(2.25);
    for (0..m * m * m) |i| {
        pts[i] = .{ @floatFromInt(i % m), @floatFromInt((i / m) % m), @floatFromInt(i / (m * m)) };
    }
    var tri = try triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), tri.redundant.len);
    try testing.expectApproxEqAbs(@as(f64, 6.0 * 64.0), hullVolume6(&pts, tri), 1e-9);
    const report = try verify(allocator, &pts, &ws, tri.tets, 1e-5);
    try testing.expect(report.ok());
}

test "triangulate: cospherical points all survive" {
    const allocator = testing.allocator;
    var rng = Rng{ .state = 11 };
    var pts: [60]Vec3 = undefined;
    const ws: [60]f64 = @splat(1.0);
    for (&pts) |*p| {
        var v: Vec3 = .{ rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5 };
        const len = @sqrt(dot(v, v));
        for (&v) |*x| x.* *= 7.0 / len;
        p.* = v;
    }
    var tri = try triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), tri.redundant.len);
    const report = try verify(allocator, &pts, &ws, tri.tets, 1e-5);
    try testing.expect(report.ok());
}

test "verify: 64-bit face indices give the same report" {
    // Inputs over 2^30 tetrahedra take the u64 path; check it on a small
    // one, also with defects (a repeated tetrahedron, an overlap).
    const allocator = testing.allocator;
    var rng = Rng{ .state = 5 };
    var pts: [300]Vec3 = undefined;
    var ws: [300]f64 = undefined;
    for (&pts, &ws) |*p, *w| {
        p.* = .{ rng.next() * 20.0, rng.next() * 20.0, rng.next() * 20.0 };
        w.* = 1.0 + rng.next();
    }
    var tri = try triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    const bad = try allocator.alloc([4]u32, tri.tets.len + 2);
    defer allocator.free(bad);
    @memcpy(bad[0..tri.tets.len], tri.tets);
    bad[tri.tets.len] = tri.tets[7];
    bad[tri.tets.len + 1] = .{ tri.tets[3][0], tri.tets[3][1], tri.tets[3][2], tri.tets[9][3] };
    for ([_][]const [4]u32{ tri.tets, bad }) |tets| {
        const a = try verifyIndexed(u32, allocator, &pts, &ws, tets, 1e-5);
        const b = try verifyIndexed(u64, allocator, &pts, &ws, tets, 1e-5);
        try testing.expectEqual(a, b);
        try testing.expectEqual(a, try verify(allocator, &pts, &ws, tets, 1e-5));
        try testing.expectEqual(tets.ptr != bad.ptr, a.ok());
    }
}

/// Triangulate an m x m x m grid of equal balls and check that no point is
/// lost and the result is locally regular.
fn expectGridOk(m: usize, spacing: f64, weight: f64) !void {
    try expectGridOkWith(m, spacing, weight, .{});
}

fn expectGridOkWith(m: usize, spacing: f64, weight: f64, options: Options) !void {
    const allocator = testing.allocator;
    const n = m * m * m;
    const pts = try allocator.alloc(Vec3, n);
    defer allocator.free(pts);
    const ws = try allocator.alloc(f64, n);
    defer allocator.free(ws);
    for (pts, ws, 0..) |*p, *w, i| {
        p.* = .{
            @as(f64, @floatFromInt(i % m)) * spacing,
            @as(f64, @floatFromInt((i / m) % m)) * spacing,
            @as(f64, @floatFromInt(i / (m * m))) * spacing,
        };
        w.* = weight;
    }
    var tri = try triangulate(allocator, pts, ws, options);
    defer tri.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), tri.redundant.len);
    const side = @as(f64, @floatFromInt(m - 1)) * spacing;
    try testing.expectApproxEqRel(6.0 * side * side * side, hullVolume6(pts, tri), 1e-9);
    const report = try verify(allocator, pts, ws, tri.tets, 1e-5);
    try testing.expect(report.ok());
}

test "triangulate: wide 8^3 grid keeps every point" {
    try expectGridOk(8, 50.0, 1.0);
    try expectGridOk(8, 50.0, 1.6 * 1.6);
}

test "triangulate: wide 12^3 grid is regular" {
    try expectGridOk(12, 50.0, 1.0);
    try expectGridOk(12, 50.0, 1.6 * 1.6);
}

test "triangulate: 20^3 grid at 5 A is regular" {
    try expectGridOk(20, 5.0, 1.0);
    try expectGridOk(20, 5.0, 1.6 * 1.6);
}

test "triangulate: unperturbed grid is a valid triangulation" {
    // Every lifted grid point is a hull vertex, so exact predicates keep them
    // all even without the perturbation; the cospherical cubes are split
    // arbitrarily but consistently.
    try expectGridOkWith(8, 50.0, 1.0, .{ .perturbation = 0.0 });
    try expectGridOkWith(10, 1.5, 2.25, .{ .perturbation = 0.0 });
}

fn expectSameAsQuickhull(points: []const Vec3, weights: []const f64, options: Options) !void {
    const allocator = testing.allocator;
    var fast = try triangulateLifted(allocator, points, weights, options, .auto);
    defer fast.deinit(allocator);
    var hull = try triangulateLifted(allocator, points, weights, options, .quickhull);
    defer hull.deinit(allocator);
    try testing.expectEqual(hull.dim, fast.dim);
    try testing.expectEqualSlices([4]u32, hull.tets, fast.tets);
    try testing.expectEqualSlices(u32, hull.redundant, fast.redundant);
    try testing.expectEqualSlices([4]u32, hull.lower, fast.lower);
}

test "triangulate: the incremental path gives Quickhull's triangulation" {
    const allocator = testing.allocator;
    var rng = Rng{ .state = 2024 };
    for ([_]usize{ 5, 9, 40, 400, 3000 }) |n| {
        const pts = try allocator.alloc(Vec3, n);
        defer allocator.free(pts);
        const ws = try allocator.alloc(f64, n);
        defer allocator.free(ws);
        for (0..4) |kind| {
            for (pts, ws, 0..) |*p, *w, i| {
                p.* = .{ rng.next() * 30.0, rng.next() * 30.0, rng.next() * 30.0 };
                const r = 1.2 + 0.8 * rng.next();
                w.* = switch (kind) {
                    0 => 0.0,
                    1 => r * r,
                    // Probe-inflated balls: many redundant points.
                    2 => (r + 1.4) * (r + 1.4),
                    else => r * r,
                };
                if (kind == 3) {
                    // Coordinates on a 0.001 grid (as in PDB files) and
                    // exact duplicates, some below the point they copy.
                    for (p) |*x| x.* = @round(x.* * 1000.0) / 1000.0;
                    if (i > 0 and i % 5 == 0) p.* = pts[i - 1];
                }
            }
            try expectSameAsQuickhull(pts, ws, .{});
        }
    }
}

test "triangulate: exact at the ends of the magnitude range" {
    // Scaling coordinates by 2^k and weights by 4^k scales the lift exactly
    // (or keeps the triangulation combinatorially), so without perturbation
    // the tetrahedra must not change.
    const allocator = testing.allocator;
    var rng = Rng{ .state = 99 };
    var base: [300]Vec3 = undefined;
    var base_w: [300]f64 = undefined;
    for (&base, &base_w, 0..) |*p, *w, i| {
        p.* = .{ rng.next() * 30.0, rng.next() * 30.0, rng.next() * 30.0 };
        // A few exact zeros, which are always in range.
        if (i % 50 == 0) p.*[i % 3] = 0.0;
        w.* = 1.0 + rng.next();
    }
    var want = try triangulate(allocator, &base, &base_w, .{ .perturbation = 0 });
    defer want.deinit(allocator);
    for ([_]i32{ -60, 120 }) |k| {
        var pts: [300]Vec3 = undefined;
        var ws: [300]f64 = undefined;
        // Multiplying by a power of two is exact (std.math.ldexp(0, k) is
        // not 0 in this Zig version).
        const f = std.math.ldexp(@as(f64, 1.0), k);
        for (&pts, &ws, base, base_w) |*p, *w, bp, bw| {
            for (p, bp) |*x, bx| x.* = bx * f;
            w.* = bw * f * f;
        }
        var got = try triangulate(allocator, &pts, &ws, .{ .perturbation = 0 });
        defer got.deinit(allocator);
        try testing.expectEqualSlices([4]u32, want.tets, got.tets);
        try expectSameAsQuickhull(&pts, &ws, .{ .perturbation = 0 });
    }
}

test "triangulate: rejects magnitudes outside the exact range" {
    const allocator = testing.allocator;
    var pts = [_]Vec3{ .{ 0, 0, 0 }, .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 }, .{ 1, 1, 1 }, .{ 0.3, 0.2, 0.4 } };
    var ws: [6]f64 = @splat(0.0);
    var ok = try triangulate(allocator, &pts, &ws, .{});
    ok.deinit(allocator);
    const cases = [_]struct { coord: f64, weight: f64 }{
        // Beyond max_magnitude (1e103 used to panic, 1e80 gave wrong output).
        .{ .coord = 0x1p129, .weight = 0 },
        .{ .coord = 1e103, .weight = 0 },
        .{ .coord = -1e80, .weight = 0 },
        // A nonzero coordinate below min_magnitude.
        .{ .coord = 0x1p-129, .weight = 0 },
        .{ .coord = -1e-300, .weight = 0 },
        // A weight so large that the lifted height leaves the range.
        .{ .coord = 0.5, .weight = 1e300 },
    };
    for (cases) |c| {
        pts[5][1] = c.coord;
        ws[5] = c.weight;
        try testing.expectError(error.InputOutOfRange, triangulate(allocator, &pts, &ws, .{}));
        if (c.weight == 0) try testing.expectError(error.InputOutOfRange, delaunay(allocator, &pts, .{}));
    }
    // Non-finite input keeps its own error.
    pts[5][1] = std.math.nan(f64);
    ws[5] = 0;
    try testing.expectError(error.NonFiniteInput, triangulate(allocator, &pts, &ws, .{}));
    // The limits themselves are accepted.
    try testing.expect(predicates.inRange(predicates.min_magnitude) and predicates.inRange(-predicates.max_magnitude));
    try testing.expect(!predicates.inRange(std.math.inf(f64)) and !predicates.inRange(std.math.nan(f64)));
    pts[5][1] = predicates.min_magnitude;
    var small = try triangulate(allocator, &pts, &ws, .{});
    small.deinit(allocator);
}

test "triangulate: a vertex in every tetrahedron sorts like any other" {
    // A point at the centre of a sphere of points is in all tetrahedra, so
    // sortTets sees one run as long as the output.
    const allocator = testing.allocator;
    var rng = Rng{ .state = 77 };
    const n = 2000;
    const pts = try allocator.alloc(Vec3, n + 1);
    defer allocator.free(pts);
    const ws = try allocator.alloc(f64, n + 1);
    defer allocator.free(ws);
    @memset(ws, 0.0);
    pts[0] = .{ 0, 0, 0 };
    for (pts[1..]) |*p| {
        var v: Vec3 = .{ rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5 };
        const len = @sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for (&v) |*x| x.* *= 10.0 / len;
        p.* = v;
    }
    try expectSameAsQuickhull(pts, ws, .{});
    var tri = try triangulate(allocator, pts, ws, .{});
    defer tri.deinit(allocator);
    try testing.expect(tri.tets.len > 2 * n - 10);
    for (tri.tets) |t| try testing.expectEqual(@as(u32, 0), t[0]);
    for (tri.tets[1..], tri.tets[0 .. tri.tets.len - 1]) |b, a| try testing.expect(lessTet({}, a, b));
}

test "triangulate: lattices take the fallback and keep their result" {
    // Exact coplanarities on the hull boundary are ties for the
    // incremental path; the result must not change.
    const allocator = testing.allocator;
    const m = 5;
    var pts: [m * m * m]Vec3 = undefined;
    for (&pts, 0..) |*p, i| p.* = .{ @floatFromInt(i % m), @floatFromInt((i / m) % m), @floatFromInt(i / (m * m)) };
    const ws: [m * m * m]f64 = @splat(0.25);
    try expectSameAsQuickhull(&pts, &ws, .{});
    var tri = try triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), tri.redundant.len);
}

test "delaunay: same as zero weights; sort = false only reorders" {
    const allocator = testing.allocator;
    var rng = Rng{ .state = 77 };
    var pts: [500]Vec3 = undefined;
    for (&pts) |*p| p.* = .{ rng.next() * 20.0, rng.next() * 20.0, rng.next() * 20.0 };
    const ws: [500]f64 = @splat(0.0);
    var a = try triangulate(allocator, &pts, &ws, .{});
    defer a.deinit(allocator);
    var b = try delaunay(allocator, &pts, .{});
    defer b.deinit(allocator);
    try testing.expectEqualSlices([4]u32, a.tets, b.tets);
    try testing.expectEqualSlices(u32, a.redundant, b.redundant);

    var c = try delaunay(allocator, &pts, .{ .sort = false });
    defer c.deinit(allocator);
    for (c.tets) |t| try testing.expect(t[0] < t[1] and t[1] < t[2] and t[2] < t[3]);
    std.mem.sort([4]u32, c.tets, {}, lessTet);
    try testing.expectEqualSlices([4]u32, a.tets, c.tets);
    try testing.expectError(error.InsufficientPoints, delaunay(allocator, &.{}, .{}));
}
