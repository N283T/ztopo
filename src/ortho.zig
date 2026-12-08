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
//! scale, the computation is repeated in double-double (about 106 bits,
//! error-free transformations on f64; no soft-float f128). Only a simplex
//! flat to about 1e-22 of its size defeats both; `Sphere.reliable` then
//! reports false and the caller must treat the value as unknown.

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

/// Double-double: an unevaluated sum `hi + lo` with `|lo| <= ulp(hi) / 2`,
/// about 106 bits. Plain f64 operations with error-free transformations,
/// so far faster than soft-float f128, and no compiler-rt routines.
pub const DD = struct {
    hi: f64,
    lo: f64,

    /// Bound on the relative error of one operation below (with margin; the
    /// algorithms are the sloppy ones of Dekker and Bailey, within a few
    /// units of 2^-106 of the operands' magnitude).
    const unit: f64 = 0x1p-100;

    fn of(x: f64) DD {
        return .{ .hi = x, .lo = 0.0 };
    }

    fn twoSum(a: f64, b: f64) DD {
        const s = a + b;
        const bb = s - a;
        return .{ .hi = s, .lo = (a - (s - bb)) + (b - bb) };
    }

    fn quickTwoSum(a: f64, b: f64) DD {
        const s = a + b;
        return .{ .hi = s, .lo = b - (s - a) };
    }

    /// `a - b` exactly.
    fn diff(a: f64, b: f64) DD {
        return twoSum(a, -b);
    }

    fn add(x: DD, y: DD) DD {
        const s = twoSum(x.hi, y.hi);
        const t = twoSum(x.lo, y.lo);
        const u = quickTwoSum(s.hi, s.lo + t.hi);
        return quickTwoSum(u.hi, u.lo + t.lo);
    }

    fn neg(x: DD) DD {
        return .{ .hi = -x.hi, .lo = -x.lo };
    }

    fn mul(x: DD, y: DD) DD {
        const p = x.hi * y.hi;
        const e = @mulAdd(f64, x.hi, y.hi, -p);
        return quickTwoSum(p, e + (x.hi * y.lo + x.lo * y.hi));
    }

    fn scale(x: DD, k: f64) DD {
        return .{ .hi = x.hi * k, .lo = x.lo * k };
    }

    fn div(x: DD, y: DD) DD {
        const q1 = x.hi / y.hi;
        const r1 = add(x, neg(mul(y, of(q1))));
        const q2 = r1.hi / y.hi;
        const r2 = add(r1, neg(mul(y, of(q2))));
        const q3 = r2.hi / y.hi;
        return add(quickTwoSum(q1, q2), of(q3));
    }

    fn mag(x: DD) f64 {
        return @abs(x.hi) + @abs(x.lo);
    }

    fn toF64(x: DD) f64 {
        return x.hi + x.lo;
    }
};

/// Arithmetic in `F` (f64 or `DD`) with a relative rounding bound `u` per
/// operation, measured against the operands' magnitudes.
fn Arith(comptime F: type) type {
    return struct {
        const u: f64 = if (F == DD) DD.unit else std.math.floatEps(f64) / 2.0;
        fn of(x: f64) F {
            return if (F == DD) DD.of(x) else x;
        }
        /// `a - b` with its rounding error bound (0 for `DD`: exact).
        fn diff(a: f64, b: f64) struct { v: F, e: f64 } {
            if (F == DD) return .{ .v = DD.diff(a, b), .e = 0.0 };
            const v = a - b;
            return .{ .v = v, .e = u * @abs(v) };
        }
        fn add(a: F, b: F) F {
            return if (F == DD) DD.add(a, b) else a + b;
        }
        fn sub(a: F, b: F) F {
            return if (F == DD) DD.add(a, DD.neg(b)) else a - b;
        }
        fn mul(a: F, b: F) F {
            return if (F == DD) DD.mul(a, b) else a * b;
        }
        fn scale(a: F, k: f64) F {
            return if (F == DD) DD.scale(a, k) else a * k;
        }
        fn div(a: F, b: F) F {
            return if (F == DD) DD.div(a, b) else a / b;
        }
        fn mag(a: F) f64 {
            return if (F == DD) DD.mag(a) else @abs(a);
        }
        fn toF64(a: F) f64 {
            return if (F == DD) DD.toF64(a) else a;
        }
    };
}

/// A value in `F` with a bound (in f64) on its absolute error.
fn Num(comptime F: type) type {
    return struct {
        v: F,
        e: f64,

        const Self = @This();
        const A = Arith(F);
        const u = A.u;

        fn exact(x: f64) Self {
            return .{ .v = A.of(x), .e = 0.0 };
        }

        fn diff(a: f64, b: f64) Self {
            const d = A.diff(a, b);
            return .{ .v = d.v, .e = d.e };
        }

        fn add(a: Self, b: Self) Self {
            return .{ .v = A.add(a.v, b.v), .e = a.e + b.e + u * (A.mag(a.v) + A.mag(b.v)) };
        }

        fn sub(a: Self, b: Self) Self {
            return .{ .v = A.sub(a.v, b.v), .e = a.e + b.e + u * (A.mag(a.v) + A.mag(b.v)) };
        }

        fn mul(a: Self, b: Self) Self {
            const ma = A.mag(a.v);
            const mb = A.mag(b.v);
            return .{ .v = A.mul(a.v, b.v), .e = ma * b.e + mb * a.e + a.e * b.e + u * ma * mb };
        }

        fn scale(a: Self, k: f64) Self {
            // Multiplication by a power of two is exact.
            return .{ .v = A.scale(a.v, k), .e = a.e * @abs(k) };
        }

        /// Null when the divisor is not known to be nonzero.
        fn div(a: Self, b: Self) ?Self {
            const m = A.mag(b.v) - b.e;
            if (!(m > 0.0)) return null;
            const v = A.div(a.v, b.v);
            return .{ .v = v, .e = (a.e + A.mag(v) * b.e) / m + u * A.mag(v) };
        }
    };
}

fn Vec(comptime F: type) type {
    return [3]Num(F);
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
    for (0..k) |i| {
        for (0..3) |a| e[i][a] = N.diff(pts[i + 1][a], p0[a]);
        const ee = vdot(F, e[i], e[i]);
        b[i] = ee.sub(N.diff(ws[i + 1], ws[0]));
        len2 = @max(len2, N.A.toF64(ee.v));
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

    return .{ .x = x, .power = vdot(F, x, x).sub(N.exact(ws[0])), .len2 = len2 };
}

/// The orthosphere of an edge, triangle or tetrahedron in plain f64 (the
/// formulas of `solveX`), with an a-priori error bound instead of a running
/// one: every intermediate is off by at most a few units of roundoff
/// relative to the absolute values that enter it, and those are bounded
/// through the edge lengths. The constant has a factor of four to spare
/// over the first-order count. Several times faster than
/// `solve(f64, ...)`; nearly degenerate simplices fail `reliable` here and
/// take the careful path.
fn quickSphere(pts: []const Vec3, ws: []const f64) ?Sphere {
    const u = std.math.floatEps(f64) / 2.0;
    const g = 64.0 * u;
    const k = pts.len - 1;
    const p0 = pts[0];
    var e: [3]Vec3 = undefined;
    var len: [3]f64 = undefined;
    var b: [3]f64 = undefined;
    var b_abs: [3]f64 = undefined;
    var len2: f64 = 0.0;
    for (0..k) |i| {
        e[i] = .{ pts[i + 1][0] - p0[0], pts[i + 1][1] - p0[1], pts[i + 1][2] - p0[2] };
        const ee = e[i][0] * e[i][0] + e[i][1] * e[i][1] + e[i][2] * e[i][2];
        const dw = ws[i + 1] - ws[0];
        len[i] = @sqrt(ee);
        b[i] = ee - dw;
        b_abs[i] = ee + @abs(ws[i + 1]) + @abs(ws[0]);
        len2 = @max(len2, ee);
    }
    // x = num / den componentwise, with bounds on the errors of both.
    var num: Vec3 = undefined;
    var num_err: f64 = undefined;
    var den: f64 = undefined;
    var den_err: f64 = undefined;
    switch (k) {
        1 => {
            num = .{ b[0] * e[0][0], b[0] * e[0][1], b[0] * e[0][2] };
            num_err = g * b_abs[0] * len[0];
            den = 2.0 * len[0] * len[0];
            den_err = g * den;
        },
        2 => {
            const n = cross(e[0], e[1]);
            const c1 = cross(e[1], n);
            const c2 = cross(n, e[0]);
            for (0..3) |a| num[a] = b[0] * c1[a] + b[1] * c2[a];
            const l12 = len[0] * len[1];
            num_err = g * l12 * (b_abs[0] * len[1] + b_abs[1] * len[0]);
            den = 2.0 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            den_err = g * l12 * l12;
        },
        3 => {
            const c1 = cross(e[1], e[2]);
            const c2 = cross(e[2], e[0]);
            const c3 = cross(e[0], e[1]);
            for (0..3) |a| num[a] = b[0] * c1[a] + b[1] * c2[a] + b[2] * c3[a];
            num_err = g * (b_abs[0] * len[1] * len[2] + b_abs[1] * len[2] * len[0] + b_abs[2] * len[0] * len[1]);
            den = 2.0 * (e[0][0] * c1[0] + e[0][1] * c1[1] + e[0][2] * c1[2]);
            den_err = g * len[0] * len[1] * len[2];
        },
        else => unreachable,
    }
    if (!(@abs(den) > 2.0 * den_err)) return null;
    var x: Vec3 = undefined;
    var x_max: f64 = 0.0;
    for (0..3) |a| {
        x[a] = num[a] / den;
        x_max = @max(x_max, @abs(x[a]));
    }
    const x_err = (num_err + x_max * den_err) / (@abs(den) - den_err);
    const x2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
    const power = x2 - ws[0];
    var center: Vec3 = undefined;
    var max_c: f64 = 0.0;
    for (0..3) |a| {
        center[a] = p0[a] + x[a];
        max_c = @max(max_c, @abs(center[a]));
    }
    const result: Sphere = .{
        .center = center,
        .power = power,
        .center_err = x_err + 2.0 * u * max_c,
        .power_err = 2.0 * @sqrt(3.0 * x2) * x_err + 3.0 * x_err * x_err + 4.0 * u * (x2 + @abs(ws[0])),
        .scale = len2 + @abs(ws[0]),
    };
    if (!std.math.isFinite(result.power) or !std.math.isFinite(result.power_err) or !std.math.isFinite(result.center_err)) return null;
    return result;
}

fn cross(a: Vec3, b: Vec3) Vec3 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

fn solve(comptime F: type, pts: []const Vec3, ws: []const f64) ?Sphere {
    const N = Num(F);
    const sol = solveX(F, pts, ws) orelse return null;
    const u64_ = std.math.floatEps(f64) / 2.0;
    var center: Vec3 = undefined;
    var center_err: f64 = 0.0;
    var max_c: f64 = 0.0;
    for (0..3) |a| {
        const c = N.exact(pts[0][a]).add(sol.x[a]);
        center[a] = N.A.toF64(c.v);
        center_err = @max(center_err, c.e);
        max_c = @max(max_c, @abs(center[a]));
    }
    const p = N.A.toF64(sol.power.v);
    // Rounding to f64, and a margin for the rounding of the bounds themselves.
    const slack = 1.0 + 1e-6;
    const result: Sphere = .{
        .center = center,
        .power = p,
        .center_err = center_err * slack + u64_ * max_c,
        .power_err = sol.power.e * slack + u64_ * @abs(p),
        .scale = sol.len2 + @abs(ws[0]),
    };
    if (!std.math.isFinite(result.power) or !std.math.isFinite(result.power_err) or !std.math.isFinite(result.center_err)) return null;
    return result;
}

/// Smallest sphere orthogonal to up to four weighted points: its center
/// lies in their affine hull and `|c - p_i|^2 - w_i = power` for all of
/// them. Computed in f64 (a quick pass with an a-priori bound, then one
/// with a running bound) and, when that is not `reliable`, again in
/// double-double. Null when even double-double cannot tell the simplex from
/// a degenerate one; a non-null result can still be unreliable (check
/// `reliable`).
pub fn orthoSphere(pts: []const Vec3, ws: []const f64) ?Sphere {
    std.debug.assert(pts.len >= 1 and pts.len <= 4 and pts.len == ws.len);
    if (pts.len == 1) return .{
        .center = pts[0],
        .power = -ws[0],
        .center_err = 0.0,
        .power_err = 0.0,
        .scale = @abs(ws[0]),
    };
    if (quickSphere(pts, ws)) |s| {
        if (s.reliable()) return s;
    }
    if (solve(f64, pts, ws)) |s| {
        if (s.reliable()) return s;
    }
    return solve(DD, pts, ws);
}

/// `Sphere.excess` of the weighted point `(q, wq)` against the orthosphere
/// of `pts`, computed in double-double from the unrounded center, with a
/// bound on its error. Null when double-double cannot solve for the sphere.
pub fn excessWide(pts: []const Vec3, ws: []const f64, q: Vec3, wq: f64) ?struct { value: f64, err: f64 } {
    const F = DD;
    const N = Num(F);
    var d: Vec(F) = undefined;
    for (0..3) |a| d[a] = N.diff(q[a], pts[0][a]);
    // |q - c|^2 - wq - P = |d|^2 - (wq - w0) - 2 d.x with d = q - p0.
    var ex = vdot(F, d, d).sub(N.diff(wq, ws[0]));
    if (pts.len > 1) {
        const sol = solveX(F, pts, ws) orelse return null;
        ex = ex.sub(vdot(F, d, sol.x).scale(2.0));
    }
    const v = N.A.toF64(ex.v);
    if (!std.math.isFinite(v)) return null;
    return .{ .value = v, .err = ex.e * (1.0 + 1e-6) + @abs(v) * std.math.floatEps(f64) };
}

// ===== Tests =====

const testing = std.testing;

test "quickSphere: agrees with the careful solve within its bounds" {
    var state: u64 = 99;
    const next = struct {
        fn f(st: *u64) f64 {
            st.* = st.* *% 6364136223846793005 +% 1442695040888963407;
            return @as(f64, @floatFromInt(st.* >> 11)) / @as(f64, 1 << 53);
        }
    }.f;
    var reliable: usize = 0;
    for (0..2000) |it| {
        var pts: [4]Vec3 = undefined;
        var ws: [4]f64 = undefined;
        const flat = @as(f64, @floatFromInt(it % 12));
        for (&pts, &ws) |*p, *w| {
            p.* = .{ 100.0 * next(&state) - 50.0, 6.0 * next(&state), 6.0 * next(&state) * std.math.pow(f64, 10.0, -flat) };
            w.* = 9.0 * next(&state);
        }
        for (2..5) |m| {
            const q = quickSphere(pts[0..m], ws[0..m]) orelse continue;
            if (!q.reliable()) continue;
            reliable += 1;
            const c = solve(DD, pts[0..m], ws[0..m]).?;
            try testing.expect(@abs(q.power - c.power) <= q.power_err + c.power_err);
            for (0..3) |a| try testing.expect(@abs(q.center[a] - c.center[a]) <= q.center_err + c.center_err);
        }
    }
    try testing.expect(reliable > 300);
}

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
    // rounding).
    var q = pts;
    const e1: Vec3 = .{ pts[1][0] - pts[0][0], pts[1][1] - pts[0][1], pts[1][2] - pts[0][2] };
    const e2: Vec3 = .{ pts[2][0] - pts[0][0], pts[2][1] - pts[0][1], pts[2][2] - pts[0][2] };
    for (0..3) |a| q[3][a] = pts[0][a] + 0.37 * e1[a] + 0.41 * e2[a];
    const ws = [_]f64{ 6.8, 9.07, 5.4, 6.2 };
    if (orthoSphere(&q, &ws)) |s| {
        try testing.expect(s.power > 1e6 or !s.reliable());
    }
}
