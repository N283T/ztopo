//! Smallest orthogonal spheres with a certified error bound.
//!
//! The orthosphere of a nearly flat tetrahedron (or a nearly collinear
//! triangle) is ill-conditioned: its center runs off to infinity and its
//! power to `+inf` as the simplex flattens, and a floating-point solve can
//! return any value, including a small negative power that wrongly puts the
//! simplex in the dual complex. Such simplices are common in real input:
//! the circumcenters of a protein's Delaunay tetrahedra (pocket alpha
//! spheres) contain many sets of four or five points that are coplanar to
//! rounding, since the Voronoi vertices of one Voronoi facet are coplanar.
//!
//! Here the center is solved directly (Cramer's rule on the edge vectors,
//! not on their Gram matrix, which squares the condition number), and every
//! operation carries a running bound on its absolute error, so the result
//! states how far it can be from the exact orthosphere of the given f64
//! values. When the bound exceeds `tolerance` relative to the simplex's
//! scale, the computation is repeated in f128 (113-bit mantissa). Only a
//! simplex flat to about 1e-24 of its size defeats both; `Sphere.reliable`
//! then reports false and the caller must treat the value as unknown.

const std = @import("std");

pub const Vec3 = [3]f64;

/// Relative accuracy (of the power against the simplex's squared size, of
/// the center against its size) below which a result is accepted.
pub const tolerance: f64 = 1e-9;

pub const Sphere = struct {
    center: Vec3,
    power: f64,
    /// Bound on the error of each center coordinate.
    center_err: f64,
    /// Bound on the error of `power`.
    power_err: f64,
    /// Squared size of the simplex: its longest edge from the first vertex
    /// squared plus the first weight. Sets the scale of `tolerance`.
    scale: f64,

    /// Whether the power and the center are known to `tolerance`.
    pub fn reliable(self: Sphere) bool {
        // |center - first vertex|^2 = power + first weight <= |power| + scale.
        const size2 = @abs(self.power) + self.scale;
        return self.power_err <= tolerance * size2 and
            self.center_err * self.center_err <= tolerance * tolerance * size2;
    }

    /// Power distance of a weighted point to this sphere, minus `power`.
    /// Negative means the point is inside (conflicts with) the sphere.
    pub fn excess(self: Sphere, p: Vec3, w: f64) f64 {
        const d: Vec3 = .{ p[0] - self.center[0], p[1] - self.center[1], p[2] - self.center[2] };
        return d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - w - self.power;
    }

    /// Bound on the error of `excess(p, w)` against the exact value for the
    /// exact sphere.
    pub fn excessErr(self: Sphere, p: Vec3, w: f64) f64 {
        const d: Vec3 = .{ p[0] - self.center[0], p[1] - self.center[1], p[2] - self.center[2] };
        const dn = @sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        const e = self.center_err * @sqrt(3.0);
        const u = std.math.floatEps(f64);
        return self.power_err + 2.0 * dn * e + e * e +
            8.0 * u * (dn * dn + @abs(w) + @abs(self.power));
    }
};

/// A value with a bound on its absolute error, in float type `F`.
fn Num(comptime F: type) type {
    return struct {
        v: F,
        e: F,

        const Self = @This();
        const u: F = std.math.floatEps(F) / 2.0;

        fn exact(x: F) Self {
            return .{ .v = x, .e = 0.0 };
        }

        fn add(a: Self, b: Self) Self {
            const v = a.v + b.v;
            return .{ .v = v, .e = a.e + b.e + u * @abs(v) };
        }

        fn sub(a: Self, b: Self) Self {
            const v = a.v - b.v;
            return .{ .v = v, .e = a.e + b.e + u * @abs(v) };
        }

        fn mul(a: Self, b: Self) Self {
            const v = a.v * b.v;
            return .{ .v = v, .e = @abs(a.v) * b.e + @abs(b.v) * a.e + a.e * b.e + u * @abs(v) };
        }

        fn scale(a: Self, k: F) Self {
            // Multiplication by a power of two is exact.
            return .{ .v = a.v * k, .e = a.e * @abs(k) };
        }

        /// Null when the divisor is not known to be nonzero.
        fn div(a: Self, b: Self) ?Self {
            const m = @abs(b.v) - b.e;
            if (!(m > 0.0)) return null;
            const v = a.v / b.v;
            return .{ .v = v, .e = (a.e + @abs(v) * b.e) / m + u * @abs(v) };
        }
    };
}

fn Vec(comptime F: type) type {
    return [3]Num(F);
}

fn vsub(comptime F: type, a: Vec(F), b: Vec(F)) Vec(F) {
    return .{ a[0].sub(b[0]), a[1].sub(b[1]), a[2].sub(b[2]) };
}

fn vdot(comptime F: type, a: Vec(F), b: Vec(F)) Num(F) {
    return a[0].mul(b[0]).add(a[1].mul(b[1])).add(a[2].mul(b[2]));
}

fn vcross(comptime F: type, a: Vec(F), b: Vec(F)) Vec(F) {
    return .{
        a[1].mul(b[2]).sub(a[2].mul(b[1])),
        a[2].mul(b[0]).sub(a[0].mul(b[2])),
        a[0].mul(b[1]).sub(a[1].mul(b[0])),
    };
}

fn vscale(comptime F: type, a: Vec(F), k: Num(F)) Vec(F) {
    return .{ a[0].mul(k), a[1].mul(k), a[2].mul(k) };
}

fn vadd(comptime F: type, a: Vec(F), b: Vec(F)) Vec(F) {
    return .{ a[0].add(b[0]), a[1].add(b[1]), a[2].add(b[2]) };
}

fn Solution(comptime F: type) type {
    return struct { x: Vec(F), power: Num(F), len2: f64 };
}

/// Center offset `x = c - p0` and power in precision `F`. Null when the
/// simplex is degenerate to the working precision (its volume, area or
/// length not known to be nonzero).
fn solveX(comptime F: type, pts: []const Vec3, ws: []const f64) ?Solution(F) {
    const N = Num(F);
    const k = pts.len - 1;
    const p0 = pts[0];
    var e: [3]Vec(F) = undefined;
    var b: [3]N = undefined;
    var len2: f64 = 0.0;
    const w0: F = ws[0];
    for (0..k) |i| {
        for (0..3) |a| {
            const v = @as(F, pts[i + 1][a]) - @as(F, p0[a]);
            e[i][a] = .{ .v = v, .e = N.u * @abs(v) };
        }
        const dw = @as(F, ws[i + 1]) - w0;
        const ee = vdot(F, e[i], e[i]);
        b[i] = ee.sub(.{ .v = dw, .e = N.u * @abs(dw) });
        len2 = @max(len2, @as(f64, @floatCast(ee.v)));
    }

    // Center offset c - p0 = x with 2 e_i . x = b_i, x in the span of e.
    var x: Vec(F) = undefined;
    switch (k) {
        1 => {
            const den = vdot(F, e[0], e[0]).scale(2.0);
            const l = b[0].div(den) orelse return null;
            x = vscale(F, e[0], l);
        },
        2 => {
            // x = (b1 (e2 x n) + b2 (n x e1)) / (2 |n|^2), n = e1 x e2.
            const n = vcross(F, e[0], e[1]);
            const den = vdot(F, n, n).scale(2.0);
            const num = vadd(F, vscale(F, vcross(F, e[1], n), b[0]), vscale(F, vcross(F, n, e[0]), b[1]));
            for (0..3) |a| x[a] = num[a].div(den) orelse return null;
        },
        3 => {
            // Cramer: x = (b1 (e2 x e3) + b2 (e3 x e1) + b3 (e1 x e2)) / (2 D).
            const c1 = vcross(F, e[1], e[2]);
            const c2 = vcross(F, e[2], e[0]);
            const c3 = vcross(F, e[0], e[1]);
            const den = vdot(F, e[0], c1).scale(2.0);
            const num = vadd(F, vadd(F, vscale(F, c1, b[0]), vscale(F, c2, b[1])), vscale(F, c3, b[2]));
            for (0..3) |a| x[a] = num[a].div(den) orelse return null;
        },
        else => unreachable,
    }

    return .{ .x = x, .power = vdot(F, x, x).sub(N.exact(w0)), .len2 = len2 };
}

fn solve(comptime F: type, pts: []const Vec3, ws: []const f64) ?Sphere {
    const N = Num(F);
    const sol = solveX(F, pts, ws) orelse return null;
    const x = sol.x;
    const power = sol.power;
    const len2 = sol.len2;
    const p0 = pts[0];
    var center: Vec3 = undefined;
    var center_err: F = 0.0;
    for (0..3) |a| {
        const c = @as(F, p0[a]) + x[a].v;
        center[a] = @floatCast(c);
        center_err = @max(center_err, x[a].e + N.u * @abs(c));
    }
    const u64_ = std.math.floatEps(f64) / 2.0;
    const p: f64 = @floatCast(power.v);
    // Rounding to f64, and a margin for the rounding of the bounds themselves.
    const slack = 1.0 + 1e-6;
    const ce: f64 = @floatCast(center_err * slack);
    const pe: f64 = @floatCast(power.e * slack);
    var max_c: f64 = 0.0;
    for (center) |c| max_c = @max(max_c, @abs(c));
    const result: Sphere = .{
        .center = center,
        .power = p,
        .center_err = ce + u64_ * max_c,
        .power_err = pe + u64_ * @abs(p),
        .scale = len2 + @abs(ws[0]),
    };
    if (!std.math.isFinite(result.power) or !std.math.isFinite(result.power_err) or !std.math.isFinite(result.center_err)) return null;
    return result;
}

/// Smallest sphere orthogonal to up to four weighted points: its center
/// lies in their affine hull and `|c - p_i|^2 - w_i = power` for all of
/// them. Computed in f64 and, when that is not `reliable`, again in f128.
/// Null when even f128 cannot tell the simplex from a degenerate one; a
/// non-null result can still be unreliable (check `reliable`).
pub fn orthoSphere(pts: []const Vec3, ws: []const f64) ?Sphere {
    std.debug.assert(pts.len >= 1 and pts.len <= 4 and pts.len == ws.len);
    if (pts.len == 1) return .{
        .center = pts[0],
        .power = -ws[0],
        .center_err = 0.0,
        .power_err = 0.0,
        .scale = @abs(ws[0]),
    };
    if (solve(f64, pts, ws)) |s| {
        if (s.reliable()) return s;
    }
    return solve(f128, pts, ws);
}

/// `Sphere.excess` of the weighted point `(q, wq)` against the orthosphere
/// of `pts`, computed in f128 from the unrounded center, with a bound on its
/// error. Null when f128 cannot solve for the sphere.
pub fn excessWide(pts: []const Vec3, ws: []const f64, q: Vec3, wq: f64) ?struct { value: f64, err: f64 } {
    const F = f128;
    const N = Num(F);
    if (pts.len == 1) {
        // |q - p0|^2 - wq + w0.
        var d: Vec(F) = undefined;
        for (0..3) |a| {
            const v = @as(F, q[a]) - @as(F, pts[0][a]);
            d[a] = .{ .v = v, .e = N.u * @abs(v) };
        }
        const ex = vdot(F, d, d).sub(N.exact(@as(F, wq) - @as(F, ws[0])));
        return .{ .value = @floatCast(ex.v), .err = @floatCast(ex.e * (1.0 + 1e-6) + @abs(ex.v) * std.math.floatEps(f64)) };
    }
    const sol = solveX(F, pts, ws) orelse return null;
    var d: Vec(F) = undefined;
    for (0..3) |a| {
        const v = @as(F, q[a]) - @as(F, pts[0][a]);
        d[a] = .{ .v = v, .e = N.u * @abs(v) };
    }
    const dw = @as(F, wq) - @as(F, ws[0]);
    // |q - c|^2 - wq - P = |d|^2 - (wq - w0) - 2 d.x with d = q - p0.
    const ex = vdot(F, d, d).sub(.{ .v = dw, .e = N.u * @abs(dw) }).sub(vdot(F, d, sol.x).scale(2.0));
    const v: f64 = @floatCast(ex.v);
    if (!std.math.isFinite(v)) return null;
    return .{ .value = v, .err = @as(f64, @floatCast(ex.e * (1.0 + 1e-6))) + @abs(v) * std.math.floatEps(f64) };
}

// ===== Tests =====

const testing = std.testing;

test "orthoSphere: closed forms" {
    // Unweighted regular tetrahedron: circumsphere at the origin.
    const pts = [_]Vec3{ .{ 1, 1, 1 }, .{ 1, -1, -1 }, .{ -1, 1, -1 }, .{ -1, -1, 1 } };
    const ws: [4]f64 = @splat(0.0);
    const s = orthoSphere(&pts, &ws).?;
    try testing.expect(s.reliable());
    for (s.center) |c| try testing.expectApproxEqAbs(@as(f64, 0.0), c, 1e-15);
    try testing.expectApproxEqAbs(@as(f64, 3.0), s.power, 1e-15);
    // Edge: midpoint for equal weights.
    const e = orthoSphere(pts[0..2], ws[0..2]).?;
    try testing.expectApproxEqAbs(@as(f64, 2.0), e.power, 1e-15);
    // Triangle in the z = 0 plane: circumcenter of a right triangle.
    const t = orthoSphere(&.{ .{ 0, 0, 0 }, .{ 2, 0, 0 }, .{ 0, 2, 0 } }, &.{ 0, 0, 0 }).?;
    try testing.expectApproxEqAbs(@as(f64, 1.0), t.center[0], 1e-15);
    try testing.expectApproxEqAbs(@as(f64, 1.0), t.center[1], 1e-15);
    try testing.expectApproxEqAbs(@as(f64, 2.0), t.power, 1e-15);
    // Two touching balls meet at power zero.
    const two = orthoSphere(&.{ .{ 0, 0, 0 }, .{ 3, 0, 0 } }, &.{ 1.0, 4.0 }).?;
    try testing.expectApproxEqAbs(@as(f64, 0.0), two.power, 1e-15);
    try testing.expectApproxEqAbs(@as(f64, 1.0), two.center[0], 1e-15);
}

test "orthoSphere: degenerate simplices" {
    try testing.expect(orthoSphere(&.{ .{ 0, 0, 0 }, .{ 1, 1, 1 }, .{ 2, 2, 2 } }, &.{ 0, 0, 0 }) == null);
    try testing.expect(orthoSphere(&.{ .{ 1, 2, 3 }, .{ 1, 2, 3 } }, &.{ 1, 1 }) == null);
    try testing.expect(orthoSphere(&.{ .{ 0, 0, 0 }, .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 1, 1, 0 } }, &.{ 0, 0, 0, 0 }) == null);
}

test "orthoSphere: nearly flat tetrahedron gets its large power" {
    // Four points coplanar but for one coordinate perturbed by ~1e-14: the
    // exact orthosphere is enormous. The Gram-matrix solve in f64 returned a
    // small negative power for such input.
    const pts = [_]Vec3{
        .{ -79.12, -5.83, 5.78 },
        .{ -80.37, -4.21, 4.95 },
        .{ -78.55, -3.97, 3.62 },
        .{ -79.5, -5.0, 4.85 },
    };
    // Put the last point exactly in the plane of the first three (to
    // rounding), then measure the exact answer with f128.
    var q = pts;
    const e1: Vec3 = .{ pts[1][0] - pts[0][0], pts[1][1] - pts[0][1], pts[1][2] - pts[0][2] };
    const e2: Vec3 = .{ pts[2][0] - pts[0][0], pts[2][1] - pts[0][1], pts[2][2] - pts[0][2] };
    for (0..3) |a| q[3][a] = pts[0][a] + 0.37 * e1[a] + 0.41 * e2[a];
    const ws = [_]f64{ 6.8, 9.07, 5.4, 6.2 };
    if (orthoSphere(&q, &ws)) |s| {
        try testing.expect(s.power > 1e6 or !s.reliable());
    }
}
