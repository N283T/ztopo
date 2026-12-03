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

    pub fn deinit(self: *Filtration, allocator: Allocator) void {
        allocator.free(self.simplices);
        self.* = undefined;
    }
};

const Face = struct {
    /// Power of the smallest orthogonal sphere.
    power: f64,
    center: Vec3,
    /// Smallest filtration value among cofaces seen so far.
    min_coface: f64 = std.math.inf(f64),
    attached: bool = false,

    fn value(self: Face) f64 {
        // `min` also keeps the filtration monotone under rounding.
        return if (self.attached) self.min_coface else @min(self.power, self.min_coface);
    }
};

fn sphereOf(points: []const Vec3, weights: []const f64, v: []const u32) regular.OrthoSphere {
    var pts: [4]Vec3 = undefined;
    var ws: [4]f64 = undefined;
    for (v, 0..) |vi, i| {
        pts[i] = points[vi];
        ws[i] = weights[vi];
    }
    if (regular.orthoSphere(pts[0..v.len], ws[0..v.len])) |s| return s;
    // Affinely dependent simplex (flat sliver): it can only enter with a
    // coface, or never as a Gabriel simplex.
    return .{ .center = pts[0], .power = std.math.inf(f64) };
}

fn FaceMap(comptime k: usize) type {
    return std.AutoArrayHashMapUnmanaged([k]u32, Face);
}

/// Record coface `(verts, coface_value)` on each of its facets in `map`.
fn pushDown(
    comptime k: usize,
    allocator: Allocator,
    map: *FaceMap(k),
    points: []const Vec3,
    weights: []const f64,
    verts: [k + 1]u32,
    coface_value: f64,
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
        if (!gop.found_existing) {
            const s = sphereOf(points, weights, &key);
            gop.value_ptr.* = .{ .power = s.power, .center = s.center };
        }
        const f = gop.value_ptr;
        f.min_coface = @min(f.min_coface, coface_value);
        if (!f.attached) {
            const q = verts[skip];
            const s: regular.OrthoSphere = .{ .center = f.center, .power = f.power };
            // Not finite power means a degenerate face: treat as attached.
            if (!std.math.isFinite(f.power) or s.excess(points[q], weights[q]) < 0.0) f.attached = true;
        }
    }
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
    const s = sphereOf(points, weights, &key);
    try map.put(allocator, key, .{ .power = s.power, .center = s.center });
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

    for (tets) |t| {
        const s = sphereOf(points, weights, &t);
        try out.append(allocator, .{ .dim = 3, .vertices = t, .value = s.power });
        try pushDown(3, allocator, &tris, points, weights, t, s.power);
    }
    for (cells) |c| switch (dim) {
        2 => try seed(3, allocator, &tris, points, weights, c),
        1 => try seed(2, allocator, &edges, points, weights, c),
        0 => try seed(1, allocator, &verts, points, weights, c),
        else => {},
    };
    for (tris.keys(), tris.values()) |k, f| {
        const v = f.value();
        try out.append(allocator, .{ .dim = 2, .vertices = .{ k[0], k[1], k[2], no_vertex }, .value = v });
        try pushDown(2, allocator, &edges, points, weights, k, v);
    }
    for (edges.keys(), edges.values()) |k, f| {
        const v = f.value();
        try out.append(allocator, .{ .dim = 1, .vertices = .{ k[0], k[1], no_vertex, no_vertex }, .value = v });
        try pushDown(1, allocator, &verts, points, weights, k, v);
    }
    for (verts.keys(), verts.values()) |k, f| {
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
    return .{ .simplices = simplices, .counts = counts };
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
