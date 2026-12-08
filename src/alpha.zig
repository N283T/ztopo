//! Weighted alpha complex filtration on top of a regular triangulation.
//!
//! Every simplex of the triangulation gets the smallest alpha at which it
//! enters the alpha complex, where at level alpha each ball has squared
//! radius `w + alpha`. With `w = r^2`, alpha = 0 is the union of the input
//! balls, negative values are shrunken balls, and a vertex is born at `-w`.
//!
//! A simplex whose smallest orthogonal sphere is free of conflicts with the
//! opposite vertices of its cofaces (Gabriel, "unattached") enters at that
//! sphere's power. Otherwise ("attached") it enters together with its
//! earliest coface. Values match GUDHI's weighted `AlphaComplex` convention.

const std = @import("std");
const Allocator = std.mem.Allocator;
const regular = @import("regular.zig");
const persistence = @import("persistence.zig");
const ortho = @import("ortho.zig");

pub const Vec3 = regular.Vec3;
pub const Simplex = persistence.Simplex;
pub const no_vertex = persistence.no_vertex;

pub const Counts = struct {
    vertices: u32 = 0,
    edges: u32 = 0,
    triangles: u32 = 0,
    tetrahedra: u32 = 0,
};

pub const Filtration = struct {
    /// All simplices in filtration order (faces before cofaces).
    simplices: []Simplex,
    counts: Counts,
    /// Simplices whose membership in the complex at alpha = 0 (the dual
    /// complex of the balls, which `measure.unionOfBalls` uses) is not
    /// certain: the sign of their value could not be decided, even in double-double,
    /// beyond a near tie whose outcome does not matter. Zero for all but
    /// pathological input (simplices flat to about 1e-22 of their size).
    /// When nonzero, the union-of-balls measure from this filtration may be
    /// wrong.
    uncertain: u32 = 0,

    pub fn deinit(self: *Filtration, allocator: Allocator) void {
        allocator.free(self.simplices);
        self.* = undefined;
    }
};

/// Whether a simplex is in the complex at alpha = 0, as far as is certain.
const Member = enum {
    in,
    out,
    unknown,

    fn either(a: Member, b: Member) Member {
        if (a == .in or b == .in) return .in;
        if (a == .out and b == .out) return .out;
        return .unknown;
    }
};

/// Membership from a power with an error bound. A reliable power decides
/// it: a wrong sign is then a near tie, where the simplex enters at alpha
/// within rounding of 0 and the measure does not depend on the outcome.
fn memberOf(sphere: ?ortho.Sphere) Member {
    const sp = sphere orelse return .unknown;
    if (sp.reliable()) return if (sp.power <= 0.0) .in else .out;
    if (sp.power - sp.power_err > 0.0) return .out;
    if (sp.power + sp.power_err <= 0.0) return .in;
    return .unknown;
}

const Face = struct {
    /// Smallest orthogonal sphere; null when it cannot be computed.
    sphere: ?ortho.Sphere,
    /// Smallest filtration value among cofaces seen so far.
    min_coface: f64 = std.math.inf(f64),
    /// Membership of the cofaces seen so far, combined: in if any is in.
    cofaces: Member = .out,
    attached: bool = false,
    /// An attachment test was undecidable and may change the value.
    undecided: bool = false,

    fn power(self: Face) f64 {
        return if (self.sphere) |sp| sp.power else std.math.inf(f64);
    }

    fn value(self: Face) f64 {
        // `min` also keeps the filtration monotone under rounding.
        return if (self.attached) self.min_coface else @min(self.power(), self.min_coface);
    }

    fn member(self: Face) Member {
        if (self.cofaces == .in) return .in;
        const own = memberOf(self.sphere);
        if (self.undecided) {
            // Attached or not: in if a coface is, or perhaps by itself.
            return if (self.cofaces == .out and own == .out) .out else .unknown;
        }
        return if (self.attached) self.cofaces else Member.either(own, self.cofaces);
    }
};

fn gather(points: []const Vec3, weights: []const f64, v: []const u32, pts: *[4]Vec3, ws: *[4]f64) void {
    for (v, 0..) |vi, i| {
        pts[i] = points[vi];
        ws[i] = weights[vi];
    }
}

fn sphereOf(points: []const Vec3, weights: []const f64, v: []const u32) ?ortho.Sphere {
    var pts: [4]Vec3 = undefined;
    var ws: [4]f64 = undefined;
    gather(points, weights, v, &pts, &ws);
    return ortho.orthoSphere(pts[0..v.len], ws[0..v.len]);
}

fn FaceMap(comptime k: usize) type {
    return std.AutoArrayHashMapUnmanaged([k]u32, Face);
}

/// Whether the opposite vertex `q` of a coface conflicts with (lies inside)
/// the smallest orthosphere of face `key`: the face is then attached. Null
/// when the sign cannot be decided even in double-double.
fn conflicts(points: []const Vec3, weights: []const f64, key: []const u32, sphere: ortho.Sphere, q: u32) ?bool {
    const ex = sphere.excess(points[q], weights[q]);
    if (@abs(ex) > sphere.excessErr(points[q], weights[q])) return ex < 0.0;
    var pts: [4]Vec3 = undefined;
    var ws: [4]f64 = undefined;
    gather(points, weights, key, &pts, &ws);
    const wide = ortho.excessWide(pts[0..key.len], ws[0..key.len], points[q], weights[q]) orelse return null;
    if (@abs(wide.value) > wide.err) return wide.value < 0.0;
    // Exactly orthogonal is not inside.
    if (wide.value == 0.0 and wide.err == 0.0) return false;
    return null;
}

/// Record coface `(verts, coface_value)` on each of its facets in `map`.
/// `coface_sphere` is the coface's own smallest orthosphere: when an
/// attachment test is a near tie, the face's value does not depend on its
/// outcome as long as the coface's sphere is about the face's own.
fn pushDown(
    comptime k: usize,
    allocator: Allocator,
    map: *FaceMap(k),
    points: []const Vec3,
    weights: []const f64,
    verts: [k + 1]u32,
    coface_value: f64,
    coface_member: Member,
    coface_sphere: ?ortho.Sphere,
) Allocator.Error!void {
    for (0..k + 1) |skip| {
        var key: [k]u32 = undefined;
        var j: usize = 0;
        for (0..k + 1) |i| {
            if (i == skip) continue;
            key[j] = verts[i];
            j += 1;
        }
        const gop = try map.getOrPut(allocator, key);
        if (!gop.found_existing) gop.value_ptr.* = .{ .sphere = sphereOf(points, weights, &key) };
        const f = gop.value_ptr;
        f.min_coface = @min(f.min_coface, coface_value);
        f.cofaces = switch (f.cofaces) {
            .in => .in,
            .out => coface_member,
            .unknown => if (coface_member == .in) .in else .unknown,
        };
        if (f.attached) continue;
        const sphere = f.sphere orelse {
            // Cannot be computed: treat as attached, and flag it.
            f.attached = true;
            f.undecided = true;
            continue;
        };
        if (conflicts(points, weights, &key, sphere, verts[skip])) |c| {
            if (c) f.attached = true;
        } else {
            f.attached = true;
            // Undecidable. A near tie of the exact test means the coface's
            // sphere nearly is the face's, and then either outcome gives
            // about the same value.
            const cs = coface_sphere orelse {
                f.undecided = true;
                continue;
            };
            const gap = @abs(cs.power - sphere.power);
            const slack = cs.power_err + sphere.power_err + ortho.tolerance * (sphere.scale + @abs(sphere.power));
            if (gap > slack) f.undecided = true;
        }
    }
}

/// A lower bound on the power of a simplex's orthosphere: it is orthogonal
/// to the vertices of each facet, so its power is at least the facet's.
fn facetLowerBound(comptime k: usize, points: []const Vec3, weights: []const f64, verts: [k + 1]u32) f64 {
    var lower = -std.math.inf(f64);
    for (0..k + 1) |skip| {
        var key: [k]u32 = undefined;
        var j: usize = 0;
        for (0..k + 1) |i| {
            if (i == skip) continue;
            key[j] = verts[i];
            j += 1;
        }
        const sp = sphereOf(points, weights, &key) orelse continue;
        lower = @max(lower, sp.power - sp.power_err);
    }
    return lower;
}

/// Build the alpha filtration of the triangulation given by `tets`.
pub fn build(
    allocator: Allocator,
    points: []const Vec3,
    weights: []const f64,
    tets: []const [4]u32,
) Allocator.Error!Filtration {
    return buildCells(allocator, points, weights, tets, 3);
}

/// Top simplex of a lower-dimensional triangulation: it has no coface, so
/// it enters at the power of its own smallest orthogonal sphere.
fn seed(comptime k: usize, allocator: Allocator, map: *FaceMap(k), points: []const Vec3, weights: []const f64, cell: [4]u32) Allocator.Error!void {
    const key: [k]u32 = cell[0..k].*;
    try map.put(allocator, key, .{ .sphere = sphereOf(points, weights, &key) });
}

/// Build the alpha filtration from the top simplices `cells` of a
/// triangulation of dimension `dim` (`regular.Triangulation.cells()`):
/// tetrahedra for 3, and triangles, edges or a vertex when the points span
/// less than space.
pub fn buildCells(
    allocator: Allocator,
    points: []const Vec3,
    weights: []const f64,
    cells: []const [4]u32,
    dim: u8,
) Allocator.Error!Filtration {
    std.debug.assert(dim <= 3);
    const tets: []const [4]u32 = if (dim == 3) cells else &.{};
    var tris: FaceMap(3) = .empty;
    defer tris.deinit(allocator);
    var edges: FaceMap(2) = .empty;
    defer edges.deinit(allocator);
    var verts: FaceMap(1) = .empty;
    defer verts.deinit(allocator);

    var out: std.ArrayList(Simplex) = .empty;
    errdefer out.deinit(allocator);
    var uncertain: u32 = 0;

    for (tets) |t| {
        const s = sphereOf(points, weights, &t);
        // A tetrahedron of a triangulation is never flat, so null means
        // flat beyond double-double resolution; its power is then unknown, but no
        // smaller than that of any of its faces.
        var v = if (s) |sp| sp.power else std.math.inf(f64);
        var m = memberOf(s);
        if (m == .unknown) {
            const lower = facetLowerBound(3, points, weights, t);
            if (lower > 0.0) {
                m = .out;
                v = @max(v, lower);
            }
        }
        if (m == .unknown) uncertain += 1;
        try out.append(allocator, .{ .dim = 3, .vertices = t, .value = v });
        try pushDown(3, allocator, &tris, points, weights, t, v, m, s);
    }
    for (cells) |c| switch (dim) {
        2 => try seed(3, allocator, &tris, points, weights, c),
        1 => try seed(2, allocator, &edges, points, weights, c),
        0 => try seed(1, allocator, &verts, points, weights, c),
        else => {},
    };
    for (tris.keys(), tris.values()) |k, f| {
        const v = f.value();
        const m = f.member();
        if (m == .unknown) uncertain += 1;
        try out.append(allocator, .{ .dim = 2, .vertices = .{ k[0], k[1], k[2], no_vertex }, .value = v });
        try pushDown(2, allocator, &edges, points, weights, k, v, m, f.sphere);
    }
    for (edges.keys(), edges.values()) |k, f| {
        const v = f.value();
        const m = f.member();
        if (m == .unknown) uncertain += 1;
        try out.append(allocator, .{ .dim = 1, .vertices = .{ k[0], k[1], no_vertex, no_vertex }, .value = v });
        try pushDown(1, allocator, &verts, points, weights, k, v, m, f.sphere);
    }
    for (verts.keys(), verts.values()) |k, f| {
        if (f.member() == .unknown) uncertain += 1;
        try out.append(allocator, .{ .dim = 0, .vertices = .{ k[0], no_vertex, no_vertex, no_vertex }, .value = f.value() });
    }

    const counts: Counts = .{
        .vertices = @intCast(verts.count()),
        .edges = @intCast(edges.count()),
        .triangles = @intCast(tris.count()),
        .tetrahedra = @intCast(tets.len),
    };
    const simplices = try out.toOwnedSlice(allocator);
    persistence.sortFiltration(simplices);
    return .{ .simplices = simplices, .counts = counts, .uncertain = uncertain };
}

// ===== Tests =====

const testing = std.testing;

fn findValue(f: Filtration, dim: u8, v: []const u32) ?f64 {
    for (f.simplices) |s| {
        if (s.dim != dim) continue;
        if (std.mem.eql(u32, s.vertices[0..v.len], v)) return s.value;
    }
    return null;
}

test "alpha: regular tetrahedron with a center point" {
    const allocator = testing.allocator;
    const pts = [_]Vec3{ .{ 1, 1, 1 }, .{ 1, -1, -1 }, .{ -1, 1, -1 }, .{ -1, -1, 1 }, .{ 0, 0, 0 } };
    const ws: [5]f64 = @splat(0.0);
    var tri = try regular.triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    try testing.expectEqual(@as(usize, 4), tri.tets.len);

    var f = try build(allocator, &pts, &ws, tri.tets);
    defer f.deinit(allocator);
    try testing.expectEqual(Counts{ .vertices = 5, .edges = 10, .triangles = 10, .tetrahedra = 4 }, f.counts);
    try testing.expectEqual(@as(usize, 29), f.simplices.len);

    // Vertices at 0; center-corner edges at (sqrt(3)/2)^2.
    try testing.expectApproxEqAbs(@as(f64, 0.0), findValue(f, 0, &.{4}).?, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.75), findValue(f, 1, &.{ 0, 4 }).?, 1e-12);
    // Outer edge of length 2*sqrt(2): its diametral sphere has squared
    // radius 2 and the center point (distance^2 1 from the midpoint) is
    // inside, so the edge is attached and enters with a coface triangle.
    const outer_edge = findValue(f, 1, &.{ 0, 1 }).?;
    const tri_014 = findValue(f, 2, &.{ 0, 1, 4 }).?;
    try testing.expectApproxEqAbs(tri_014, outer_edge, 1e-12);
    try testing.expect(outer_edge > 2.0);

    // Monotone: faces never after cofaces.
    for (f.simplices, 0..) |s, i| {
        if (i > 0) try testing.expect(f.simplices[i - 1].value <= s.value);
    }
}

test "alpha: weighted vertices are born at minus weight" {
    const allocator = testing.allocator;
    const pts = [_]Vec3{ .{ 0, 0, 0 }, .{ 3, 0, 0 }, .{ 0, 3, 0 }, .{ 0, 0, 3 }, .{ 3, 3, 3 } };
    const ws = [_]f64{ 1.0, 4.0, 1.0, 1.0, 2.25 };
    var tri = try regular.triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    var f = try build(allocator, &pts, &ws, tri.tets);
    defer f.deinit(allocator);
    try testing.expectApproxEqAbs(@as(f64, -4.0), findValue(f, 0, &.{1}).?, 1e-12);
    // Balls of radius 1 and 2 at distance 3 touch exactly at alpha = 0.
    try testing.expectApproxEqAbs(@as(f64, 0.0), findValue(f, 1, &.{ 0, 1 }).?, 1e-12);
}

test {
    _ = @import("ortho.zig");
}
