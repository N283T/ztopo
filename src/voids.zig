//! Voids (enclosed cavities) of the union of balls at a filtration level.
//!
//! A tetrahedron of the triangulation that is not yet in the alpha complex
//! at `level` is empty. Empty tetrahedra are connected through triangles
//! that are also not in the complex; a boundary triangle of the convex hull
//! connects to the outside. Components that do not reach the outside are the
//! voids, and by Alexander duality there are exactly b2(level) of them.
//!
//! The last tetrahedron of a void to enter the complex is the death simplex
//! of the H2 class that the void represents, which links each void to its
//! persistence pair.

const std = @import("std");
const Allocator = std.mem.Allocator;
const persistence = @import("persistence.zig");
const regular = @import("regular.zig");

pub const Simplex = persistence.Simplex;
pub const Vec3 = regular.Vec3;

pub const Void = struct {
    /// Number of empty tetrahedra.
    tetrahedra: u32,
    /// Total volume of the empty tetrahedra (Angstrom^3). This is the region
    /// of the triangulation spanned by the void, including the parts of the
    /// lining balls that reach into it, so it is an upper bound on the
    /// empty volume.
    tet_volume: f64,
    /// Alpha at which the void was enclosed, from its persistence pair.
    birth: f64,
    /// Alpha at which the void is filled.
    death: f64,
    /// Lining atoms: vertices of the empty tetrahedra, ascending.
    atoms: []u32,
};

pub const Voids = struct {
    /// Sorted by decreasing `death`.
    items: []Void,

    pub fn deinit(self: *Voids, allocator: Allocator) void {
        for (self.items) |v| allocator.free(v.atoms);
        allocator.free(self.items);
        self.* = undefined;
    }
};

const outside: u32 = std.math.maxInt(u32);

fn find(parent: []u32, x: u32) u32 {
    var r = x;
    while (parent[r] != r) r = parent[r];
    var c = x;
    while (parent[c] != r) {
        const next = parent[c];
        parent[c] = r;
        c = next;
    }
    return r;
}

/// `simplices` is the alpha filtration and `pairs` its persistence pairs.
pub fn findVoids(
    allocator: Allocator,
    points: []const Vec3,
    simplices: []const Simplex,
    pairs: []const persistence.Pair,
    level: f64,
) Allocator.Error!Voids {
    // Empty tetrahedra get dense ids; slot `n_empty` stands for the outside.
    var tet_simplex: std.ArrayList(u32) = .empty;
    defer tet_simplex.deinit(allocator);
    for (simplices, 0..) |s, i| {
        if (s.dim == 3 and s.value > level) try tet_simplex.append(allocator, @intCast(i));
    }
    const n_empty: u32 = @intCast(tet_simplex.items.len);
    if (n_empty == 0) return .{ .items = try allocator.alloc(Void, 0) };

    const parent = try allocator.alloc(u32, n_empty + 1);
    defer allocator.free(parent);
    for (parent, 0..) |*p, i| p.* = @intCast(i);

    // Triangle -> first empty tetrahedron seen on it.
    var open_faces: std.AutoHashMapUnmanaged([3]u32, u32) = .empty;
    defer open_faces.deinit(allocator);
    try open_faces.ensureTotalCapacity(allocator, n_empty * 2 + 4);

    // Triangles of the complex block the connection: collect them first.
    var closed: std.AutoHashMapUnmanaged([3]u32, void) = .empty;
    defer closed.deinit(allocator);
    for (simplices) |s| {
        if (s.dim == 2 and s.value <= level) {
            try closed.put(allocator, .{ s.vertices[0], s.vertices[1], s.vertices[2] }, {});
        }
    }

    for (tet_simplex.items, 0..) |si, ti| {
        const v = simplices[si].vertices;
        for (0..4) |skip| {
            var key: [3]u32 = undefined;
            var k: usize = 0;
            for (0..4) |j| {
                if (j == skip) continue;
                key[k] = v[j];
                k += 1;
            }
            if (closed.contains(key)) continue;
            const gop = try open_faces.getOrPut(allocator, key);
            if (gop.found_existing) {
                const a = find(parent, gop.value_ptr.*);
                const b = find(parent, @intCast(ti));
                if (a != b) parent[a] = b;
                // Each triangle has at most two tetrahedra: mark as matched.
                gop.value_ptr.* = outside;
            } else {
                gop.value_ptr.* = @intCast(ti);
            }
        }
    }
    // An open triangle seen once is either on the convex hull or its other
    // tetrahedron is in the complex. The latter cannot happen (a tetrahedron
    // in the complex has all faces in it), so it leads outside.
    var it = open_faces.valueIterator();
    while (it.next()) |t| {
        if (t.* == outside) continue;
        const a = find(parent, t.*);
        const b = find(parent, n_empty);
        if (a != b) parent[a] = b;
    }

    const out_root = find(parent, n_empty);

    // Death simplex -> birth value for H2 pairs.
    var births: std.AutoHashMapUnmanaged(u32, f64) = .empty;
    defer births.deinit(allocator);
    for (pairs) |p| {
        if (p.dim == 2 and !p.isEssential()) try births.put(allocator, p.death_simplex, p.birth);
    }

    const Acc = struct {
        tetrahedra: u32 = 0,
        tet_volume: f64 = 0.0,
        death: f64 = -std.math.inf(f64),
        death_simplex: u32 = 0,
        atoms: std.ArrayList(u32) = .empty,
    };
    var groups: std.AutoArrayHashMapUnmanaged(u32, Acc) = .empty;
    defer {
        for (groups.values()) |*g| g.atoms.deinit(allocator);
        groups.deinit(allocator);
    }
    for (tet_simplex.items, 0..) |si, ti| {
        const root = find(parent, @intCast(ti));
        if (root == out_root) continue;
        const gop = try groups.getOrPut(allocator, root);
        if (!gop.found_existing) gop.value_ptr.* = .{};
        const g = gop.value_ptr;
        const s = simplices[si];
        const v = s.vertices;
        g.tetrahedra += 1;
        g.tet_volume += @abs(regular.volume6(points[v[0]], points[v[1]], points[v[2]], points[v[3]])) / 6.0;
        // Filtration order breaks ties the same way the reduction does.
        if (s.value > g.death or (s.value == g.death and si > g.death_simplex)) {
            g.death = s.value;
            g.death_simplex = si;
        }
        try g.atoms.appendSlice(allocator, &v);
    }

    var items: std.ArrayList(Void) = .empty;
    errdefer {
        for (items.items) |v| allocator.free(v.atoms);
        items.deinit(allocator);
    }
    for (groups.values()) |*g| {
        std.mem.sort(u32, g.atoms.items, {}, std.sort.asc(u32));
        var n: usize = 0;
        for (g.atoms.items) |a| {
            if (n == 0 or g.atoms.items[n - 1] != a) {
                g.atoms.items[n] = a;
                n += 1;
            }
        }
        g.atoms.shrinkRetainingCapacity(n);
        const atoms = try g.atoms.toOwnedSlice(allocator);
        errdefer allocator.free(atoms);
        try items.append(allocator, .{
            .tetrahedra = g.tetrahedra,
            .tet_volume = g.tet_volume,
            .birth = births.get(g.death_simplex) orelse std.math.nan(f64),
            .death = g.death,
            .atoms = atoms,
        });
    }
    std.mem.sort(Void, items.items, {}, struct {
        fn lt(_: void, a: Void, b: Void) bool {
            if (a.death != b.death) return a.death > b.death;
            return a.atoms[0] < b.atoms[0];
        }
    }.lt);
    return .{ .items = try items.toOwnedSlice(allocator) };
}

// ===== Tests =====

const testing = std.testing;
const alpha = @import("alpha.zig");

const Rng = struct {
    state: u64,
    fn next(self: *Rng) f64 {
        self.state = self.state *% 6364136223846793005 +% 1442695040888963407;
        return @as(f64, @floatFromInt(self.state >> 11)) / @as(f64, 1 << 53);
    }
};

fn expectVoidsMatchBetti(points: []const Vec3, weights: []const f64, levels: []const f64) !void {
    const allocator = testing.allocator;
    var tri = try regular.triangulate(allocator, points, weights, .{});
    defer tri.deinit(allocator);
    var filtration = try alpha.build(allocator, points, weights, tri.tets);
    defer filtration.deinit(allocator);
    var homology = try persistence.compute(allocator, filtration.simplices);
    defer homology.deinit(allocator);

    for (levels) |level| {
        var voids = try findVoids(allocator, points, filtration.simplices, homology.pairs, level);
        defer voids.deinit(allocator);
        const b = persistence.betti(homology.pairs, level);
        try testing.expectEqual(@as(usize, b[2]), voids.items.len);
        for (voids.items) |v| {
            // Every void is tied to a pair that is alive at this level.
            try testing.expect(!std.math.isNan(v.birth));
            try testing.expect(v.birth <= level and level < v.death);
            try testing.expect(v.tet_volume > 0.0 and v.atoms.len >= 4);
        }
    }
}

test "voids: hollow shell has one void lined by every ball" {
    const allocator = testing.allocator;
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
    var tri = try regular.triangulate(allocator, &pts, &ws, .{});
    defer tri.deinit(allocator);
    var filtration = try alpha.build(allocator, &pts, &ws, tri.tets);
    defer filtration.deinit(allocator);
    var homology = try persistence.compute(allocator, filtration.simplices);
    defer homology.deinit(allocator);

    var voids = try findVoids(allocator, &pts, filtration.simplices, homology.pairs, 0.0);
    defer voids.deinit(allocator);
    try testing.expectEqual(@as(usize, 1), voids.items.len);
    const v = voids.items[0];
    try testing.expectEqual(@as(usize, n), v.atoms.len);
    try testing.expectApproxEqAbs(@as(f64, 36.0 - 1.6 * 1.6), v.death, 0.5);
    try testing.expect(v.birth < 0.0);
    // The inscribed polytope of a radius-6 sphere, a bit below 4/3 pi 6^3.
    try testing.expect(v.tet_volume > 800.0 and v.tet_volume < 905.0);

    // Once the balls have grown past the center there is no void left.
    var none = try findVoids(allocator, &pts, filtration.simplices, homology.pairs, 40.0);
    defer none.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), none.items.len);
}

test "voids: count equals b2 at every level for random balls" {
    var rng = Rng{ .state = 77 };
    var pts: [400]Vec3 = undefined;
    var ws: [400]f64 = undefined;
    for (&pts, &ws) |*p, *w| {
        p.* = .{ rng.next() * 16.0, rng.next() * 16.0, rng.next() * 16.0 };
        const r = 1.0 + rng.next();
        w.* = r * r;
    }
    try expectVoidsMatchBetti(&pts, &ws, &.{ -1.0, -0.3, 0.0, 0.2, 0.5, 1.0, 2.0, 4.0, 100.0 });
}
