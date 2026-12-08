//! Exact orientation predicates on f64 input.
//!
//! Each predicate returns the exact sign of a determinant of the given f64
//! coordinates, as if computed with infinite precision. A floating-point
//! filter (the determinant in f64 plus a forward error bound from the
//! permanent of the same expression, as in Shewchuk 1997) decides almost
//! every call; when it cannot, the determinant is evaluated exactly with
//! floating-point expansions (Shewchuk's `scale_expansion_zeroelim` and
//! merge-based `fast_expansion_sum_zeroelim`, with an FMA two-product) from
//! the raw coordinates, so no rounded difference enters the exact path.
//!
//! Conventions:
//!   orient3d(a, b, c, d) = sign det[b - a; c - a; d - a]
//!   orient4d(a, b, c, d, e) = sign det[b - a; c - a; d - a; e - a]
//!
//! Range. The results are exact, and the filters' error bounds valid, when
//! every coordinate passed in is 0 or has a magnitude in [2^-128, 2^128]
//! (`inRange`); callers check this (`regular.triangulate` does). Outside it,
//! overflow or underflow can give wrong signs (an underflowed product breaks
//! the error-free two-product, and its absolute error can be amplified by
//! later large factors, beyond any fixed slack). Why the range suffices:
//!
//!   - Grid. A nonzero double of magnitude >= 2^-128 is a multiple of
//!     2^-180, and so is any difference or rounded sum of such values
//!     (rounding goes to a coarser power-of-two grid). A product of k such
//!     factors is a multiple of 2^(-180 k); for k <= 4 that is >= 2^-1074,
//!     so a product that lands in the subnormal range is exact, and the
//!     residual of every two-product is representable. With the degree-4
//!     determinants here (degree 3 in orient3d), no operation of the exact
//!     path or of the filters loses anything to underflow; each rounding has
//!     relative error u.
//!   - Normalization. `Plane4.init` scales its normal by 1/len with len <
//!     2^500 (else not at all). A nonzero cofactor is >= 2^-540 (degree 3)
//!     and len <= 2^391 (cofactors are at most 6 (2^129)^3), so scaled
//!     components and error coefficients stay >= 2^-1022: normal numbers.
//!   - Overflow. Every intermediate is bounded by the determinant's
//!     permanent, at most 10 * 2 * 2^128 * 6 * 2^384 < 2^522 for orient4d.
//!
//! The margins are wide: values derived from in-range ones with a few more
//! bits or a factor of a few in magnitude (as `regular` builds for its
//! lower-dimensional cases) are covered as well.
//!
//! The absolute slack `tiny` = 2^-1000 added to each bound then only covers
//! the final products of a filter sum underflowing, at most 2^-1075 each.

const std = @import("std");

pub const Vec3 = [3]f64;
pub const Vec4 = [4]f64;

/// Magnitude range of nonzero coordinates on which the predicates are exact
/// (see the top of this file).
pub const min_magnitude: f64 = 0x1p-128;
pub const max_magnitude: f64 = 0x1p128;

/// Whether `x` is 0 or has a magnitude in [min_magnitude, max_magnitude]
/// (false for NaN and infinities).
pub inline fn inRange(x: f64) bool {
    const a = @abs(x);
    return a == 0.0 or (a >= min_magnitude and a <= max_magnitude);
}

/// Unit roundoff of f64.
const u: f64 = 0x1p-53;
/// Absolute slack added to error bounds (see the top of this file).
const tiny: f64 = 0x1p-1000;
/// Relative error of the filtered 3x3 determinant (8 roundings per term,
/// rounded up generously).
const orient3d_bound: f64 = 12.0 * u;
/// Relative error of the filtered 4x4 determinant through `Plane4` (14
/// roundings per term including the normal scaling, rounded up generously).
const plane4_bound: f64 = 20.0 * u;

// ===== Error-free transformations =====

const Pair = struct { hi: f64, lo: f64 };

inline fn twoSum(a: f64, b: f64) Pair {
    const s = a + b;
    const bv = s - a;
    const av = s - bv;
    return .{ .hi = s, .lo = (a - av) + (b - bv) };
}

inline fn twoProduct(a: f64, b: f64) Pair {
    const p = a * b;
    return .{ .hi = p, .lo = @mulAdd(f64, a, b, -p) };
}

// ===== Expansions =====
//
// An expansion is a slice of nonoverlapping f64 components in increasing
// magnitude whose exact sum is the represented value. Zero components are
// eliminated; zero itself is the one-component expansion {0}.

fn push(h: []f64, len: *usize, x: f64) void {
    if (x != 0.0) {
        h[len.*] = x;
        len.* += 1;
    }
}

fn finish(h: []f64, len: usize, q: f64) []f64 {
    var n = len;
    if (q != 0.0 or n == 0) {
        h[n] = q;
        n += 1;
    }
    return h[0..n];
}

/// h = e * b. `h` needs room for 2 * e.len components.
fn scale(e: []const f64, b: f64, h: []f64) []f64 {
    var n: usize = 0;
    const p0 = twoProduct(e[0], b);
    push(h, &n, p0.lo);
    var q = p0.hi;
    for (e[1..]) |x| {
        const p = twoProduct(x, b);
        const s = twoSum(q, p.lo);
        push(h, &n, s.lo);
        const t = twoSum(p.hi, s.hi);
        push(h, &n, t.lo);
        q = t.hi;
    }
    return finish(h, n, q);
}

/// h = e + f. `h` needs room for e.len + f.len components.
fn sum(e: []const f64, f: []const f64, h: []f64) []f64 {
    var ei: usize = 0;
    var fi: usize = 0;
    var n: usize = 0;
    var q: f64 = 0.0;
    var first = true;
    while (ei < e.len or fi < f.len) {
        // Merge by increasing magnitude.
        var x: f64 = undefined;
        if (fi >= f.len or (ei < e.len and ((f[fi] > e[ei]) == (f[fi] > -e[ei])))) {
            x = e[ei];
            ei += 1;
        } else {
            x = f[fi];
            fi += 1;
        }
        if (first) {
            q = x;
            first = false;
            continue;
        }
        const s = twoSum(q, x);
        push(h, &n, s.lo);
        q = s.hi;
    }
    return finish(h, n, q);
}

fn negate(e: []f64) void {
    for (e) |*x| x.* = -x.*;
}

fn signOf(e: []const f64) i8 {
    const top = e[e.len - 1];
    return if (top > 0.0) 1 else if (top < 0.0) -1 else 0;
}

/// x_p * y_q - x_q * y_p as an expansion of at most 4 components.
fn minorXY(p: []const f64, q: []const f64, h: *[4]f64) []f64 {
    var eb: [2]f64 = undefined;
    var fb: [2]f64 = undefined;
    const e = fromPair(twoProduct(p[0], q[1]), &eb);
    const f = fromPair(twoProduct(-q[0], p[1]), &fb);
    return sum(e, f, h);
}

/// A two-component result as an expansion (zero low part dropped).
fn fromPair(p: Pair, buf: *[2]f64) []f64 {
    if (p.lo != 0.0) {
        buf.* = .{ p.lo, p.hi };
        return buf[0..2];
    }
    buf[0] = p.hi;
    return buf[0..1];
}

/// Determinant of the xyz rows of three points, given their pairwise xy
/// minors: p_z m(q, r) - q_z m(p, r) + r_z m(p, q).
fn triple(pz: f64, qz: f64, rz: f64, mqr: []const f64, mpr: []const f64, mpq: []const f64, h: *[24]f64) []f64 {
    var a: [8]f64 = undefined;
    var b: [8]f64 = undefined;
    var c: [8]f64 = undefined;
    var ab: [16]f64 = undefined;
    const sa = scale(mqr, pz, &a);
    const sb = scale(mpr, -qz, &b);
    const sc = scale(mpq, rz, &c);
    return sum(sum(sa, sb, &ab), sc, h);
}

/// Exact sign of det[b - a; c - a; d - a] for 3D points.
pub fn orient3dExact(a: Vec3, b: Vec3, c: Vec3, d: Vec3) i8 {
    const pts = [4]Vec3{ a, b, c, d };
    // Pairwise xy minors.
    var mbuf: [4][4][4]f64 = undefined;
    var m: [4][4][]f64 = undefined;
    for (0..4) |i| {
        for (i + 1..4) |k| m[i][k] = minorXY(&pts[i], &pts[k], &mbuf[i][k]);
    }
    // det = T(bcd) - T(acd) + T(abd) - T(abc), T(i<j<k) the xyz determinant.
    var acc_buf: [2][96]f64 = undefined;
    var acc: []f64 = acc_buf[0][0..1];
    acc[0] = 0.0;
    var which: usize = 1;
    for (0..4) |skip| {
        var idx: [3]usize = undefined;
        var n: usize = 0;
        for (0..4) |j| {
            if (j == skip) continue;
            idx[n] = j;
            n += 1;
        }
        const q0 = idx[0];
        const q1 = idx[1];
        const q2 = idx[2];
        var tb: [24]f64 = undefined;
        const t = triple(pts[q0][2], pts[q1][2], pts[q2][2], m[q1][q2], m[q0][q2], m[q0][q1], &tb);
        if (skip % 2 == 1) negate(t);
        acc = sum(acc, t, &acc_buf[which]);
        which ^= 1;
    }
    return signOf(acc);
}

/// Exact sign of det[b - a; c - a; d - a; e - a] for 4D points.
pub fn orient4dExact(a: Vec4, b: Vec4, c: Vec4, d: Vec4, e: Vec4) i8 {
    const pts = [5]Vec4{ a, b, c, d, e };
    var mbuf: [5][5][4]f64 = undefined;
    var m: [5][5][]f64 = undefined;
    for (0..5) |i| {
        for (i + 1..5) |k| m[i][k] = minorXY(&pts[i], &pts[k], &mbuf[i][k]);
    }
    // The determinant equals that of the 5x5 matrix with rows (p, 1).
    // Laplace expansion along its last two columns (w, 1):
    //   sum over i < k of (-1)^(i+k+1) (w_i - w_k) T(rest),
    // T the xyz determinant of the three remaining points in order.
    var acc_buf: [2][1024]f64 = undefined;
    var acc: []f64 = acc_buf[0][0..1];
    acc[0] = 0.0;
    var which: usize = 1;
    for (0..5) |i| {
        for (i + 1..5) |k| {
            var idx: [3]usize = undefined;
            var n: usize = 0;
            for (0..5) |j| {
                if (j == i or j == k) continue;
                idx[n] = j;
                n += 1;
            }
            const r0 = idx[0];
            const r1 = idx[1];
            const r2 = idx[2];
            var tb: [24]f64 = undefined;
            const t = triple(pts[r0][2], pts[r1][2], pts[r2][2], m[r1][r2], m[r0][r2], m[r0][r1], &tb);
            const w = twoSum(pts[i][3], -pts[k][3]);
            var lo_buf: [48]f64 = undefined;
            var hi_buf: [48]f64 = undefined;
            var term_buf: [96]f64 = undefined;
            var term: []f64 = scale(t, w.hi, &hi_buf);
            if (w.lo != 0.0) term = sum(scale(t, w.lo, &lo_buf), term, &term_buf);
            if ((i + k) % 2 == 0) negate(term);
            acc = sum(acc, term, &acc_buf[which]);
            which ^= 1;
        }
    }
    return signOf(acc);
}

// ===== Filtered predicates =====

/// Sign of det[b - a; c - a; d - a] for 3D points, exact.
pub fn orient3d(a: Vec3, b: Vec3, c: Vec3, d: Vec3) i8 {
    const e1 = [3]f64{ b[0] - a[0], b[1] - a[1], b[2] - a[2] };
    const e2 = [3]f64{ c[0] - a[0], c[1] - a[1], c[2] - a[2] };
    const e3 = [3]f64{ d[0] - a[0], d[1] - a[1], d[2] - a[2] };
    const p12 = e2[1] * e3[2];
    const p21 = e2[2] * e3[1];
    const p02 = e2[0] * e3[2];
    const p20 = e2[2] * e3[0];
    const p01 = e2[0] * e3[1];
    const p10 = e2[1] * e3[0];
    const det = e1[0] * (p12 - p21) - e1[1] * (p02 - p20) + e1[2] * (p01 - p10);
    const perm = @abs(e1[0]) * (@abs(p12) + @abs(p21)) +
        @abs(e1[1]) * (@abs(p02) + @abs(p20)) +
        @abs(e1[2]) * (@abs(p01) + @abs(p10));
    const bound = orient3d_bound * perm + tiny;
    if (det > bound) return 1;
    if (det < -bound) return -1;
    return orient3dExact(a, b, c, d);
}

/// Exact signs of orient3d(t with t[i] replaced by q) for i = 0..3: the
/// four tests of a point against the faces of a tetrahedron, sharing their
/// differences and cross products.
pub fn orient3dSwap(t: [4]Vec3, q: Vec3) [4]i8 {
    // With every point translated by -q, orient3d(w) for w[i] = q is
    // (-1)^i det of the other three rows in order: the 4x4 determinant
    // with rows (w_k, 1) equals -orient3d and has the unit row (0, 0, 0, 1)
    // at i.
    var r: [4]Vec3 = undefined;
    for (0..4) |k| r[k] = .{ t[k][0] - q[0], t[k][1] - q[1], t[k][2] - q[2] };
    const cd = cross(r[2], r[3]);
    const bd = cross(r[1], r[3]);
    const bc = cross(r[1], r[2]);
    const dets = [4][2]f64{ dotPerm(r[1], cd), dotPerm(r[0], cd), dotPerm(r[0], bd), dotPerm(r[0], bc) };
    var out: [4]i8 = undefined;
    inline for (0..4) |i| {
        // Each is the 3x3 determinant of rounded differences, as in
        // `orient3d`, so the same bound holds.
        const det = if (i % 2 == 0) dets[i][0] else -dets[i][0];
        const bound = orient3d_bound * dets[i][1] + tiny;
        out[i] = if (det > bound) 1 else if (det < -bound) -1 else exact: {
            var w = t;
            w[i] = q;
            break :exact orient3dExact(w[0], w[1], w[2], w[3]);
        };
    }
    return out;
}

/// Products of a cross product y x z, kept apart for the permanent.
const Cross = struct { p: [3][2]f64 };

inline fn cross(y: Vec3, z: Vec3) Cross {
    return .{ .p = .{
        .{ y[1] * z[2], y[2] * z[1] },
        .{ y[0] * z[2], y[2] * z[0] },
        .{ y[0] * z[1], y[1] * z[0] },
    } };
}

/// det[x; y; z] given y x z, with its permanent.
inline fn dotPerm(x: Vec3, c: Cross) [2]f64 {
    const p = c.p;
    const det = x[0] * (p[0][0] - p[0][1]) - x[1] * (p[1][0] - p[1][1]) + x[2] * (p[2][0] - p[2][1]);
    const perm = @abs(x[0]) * (@abs(p[0][0]) + @abs(p[0][1])) +
        @abs(x[1]) * (@abs(p[1][0]) + @abs(p[1][1])) +
        @abs(x[2]) * (@abs(p[2][0]) + @abs(p[2][1]));
    return .{ det, perm };
}

/// Sign of det[b - a; c - a; d - a; e - a] for 4D points, exact.
pub fn orient4d(a: Vec4, b: Vec4, c: Vec4, d: Vec4, e: Vec4) i8 {
    return Plane4.init(a, b, c, d).side(a, b, c, d, e);
}

/// 3x3 determinant of columns `cols` of the rows e1, e2, e3, with its
/// permanent (the same expression on absolute values).
inline fn minor3(e1: Vec4, e2: Vec4, e3: Vec4, comptime cols: [3]usize) [2]f64 {
    const i = cols[0];
    const j = cols[1];
    const k = cols[2];
    const jk = e2[j] * e3[k];
    const kj = e2[k] * e3[j];
    const ik = e2[i] * e3[k];
    const ki = e2[k] * e3[i];
    const ij = e2[i] * e3[j];
    const ji = e2[j] * e3[i];
    const det = e1[i] * (jk - kj) - e1[j] * (ik - ki) + e1[k] * (ij - ji);
    const perm = @abs(e1[i]) * (@abs(jk) + @abs(kj)) +
        @abs(e1[j]) * (@abs(ik) + @abs(ki)) +
        @abs(e1[k]) * (@abs(ij) + @abs(ji));
    return .{ det, perm };
}

/// The 3x3 determinant of `minor3` without the permanent.
inline fn det3cols(e1: Vec4, e2: Vec4, e3: Vec4, comptime cols: [3]usize) f64 {
    const i = cols[0];
    const j = cols[1];
    const k = cols[2];
    return e1[i] * (e2[j] * e3[k] - e2[k] * e3[j]) - e1[j] * (e2[i] * e3[k] - e2[k] * e3[i]) + e1[k] * (e2[i] * e3[j] - e2[j] * e3[i]);
}

/// The oriented hyperplane through four 4D points a, b, c, d, prepared for
/// repeated orientation tests: `side(x)` is the exact sign of
/// orient4d(a, b, c, d, x).
pub const Plane4 = struct {
    /// Normal of unit length (approximately), pointing to the positive side:
    /// dot(normal, x - a) approximates the signed distance of x.
    normal: Vec4,
    /// Per-coordinate error bound: |dot(normal, x - a) - exact| is at most
    /// dot(err, |x - a|) for the exact (scaled) determinant.
    err: Vec4,

    pub fn init(a: Vec4, b: Vec4, c: Vec4, d: Vec4) Plane4 {
        return initScaled(a, b, c, d, true);
    }

    /// Like `init` without normalizing the normal (no square root or
    /// division): `normal` has the length of the cofactor vector. Signs,
    /// and so the filter, are unaffected; the error bound is the one `init`
    /// uses when it cannot scale.
    pub fn initUnscaled(a: Vec4, b: Vec4, c: Vec4, d: Vec4) Plane4 {
        return initScaled(a, b, c, d, false);
    }

    inline fn initScaled(a: Vec4, b: Vec4, c: Vec4, d: Vec4, comptime normalize: bool) Plane4 {
        var e1: Vec4 = undefined;
        var e2: Vec4 = undefined;
        var e3: Vec4 = undefined;
        for (0..4) |i| {
            e1[i] = b[i] - a[i];
            e2[i] = c[i] - a[i];
            e3[i] = d[i] - a[i];
        }
        // det[e1; e2; e3; x] = sum_i x_i (-1)^(i+3) M_i with M_i the minor
        // without column i.
        const m0 = minor3(e1, e2, e3, .{ 1, 2, 3 });
        const m1 = minor3(e1, e2, e3, .{ 0, 2, 3 });
        const m2 = minor3(e1, e2, e3, .{ 0, 1, 3 });
        const m3 = minor3(e1, e2, e3, .{ 0, 1, 2 });
        const n = Vec4{ -m0[0], m1[0], -m2[0], m3[0] };
        const s: f64 = if (normalize) scale: {
            const len = @sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2] + n[3] * n[3]);
            break :scale if (len > 0x1p-500 and len < 0x1p500) 1.0 / len else 1.0;
        } else 1.0;
        const k = plane4_bound * s;
        return .{
            .normal = .{ n[0] * s, n[1] * s, n[2] * s, n[3] * s },
            .err = .{ m0[1] * k, m1[1] * k, m2[1] * k, m3[1] * k },
        };
    }

    /// The unscaled normal of `initUnscaled` with a single, cruder error
    /// coefficient: |dot(normal, x - a) - exact| <= err * |x - a|_1. Each
    /// permanent in `init` is at most the product of the rows' 1-norms
    /// (expanding that product gives every permutation term and more, all
    /// nonnegative), so this bounds every per-coordinate coefficient; the
    /// factor 2 covers the rounding of the norms. Cheaper to set up, and as
    /// decisive away from degeneracy.
    pub fn normalWithBound(a: Vec4, b: Vec4, c: Vec4, d: Vec4) struct { normal: Vec4, err: f64 } {
        var e1: Vec4 = undefined;
        var e2: Vec4 = undefined;
        var e3: Vec4 = undefined;
        for (0..4) |i| {
            e1[i] = b[i] - a[i];
            e2[i] = c[i] - a[i];
            e3[i] = d[i] - a[i];
        }
        const n = Vec4{ -det3cols(e1, e2, e3, .{ 1, 2, 3 }), det3cols(e1, e2, e3, .{ 0, 2, 3 }), -det3cols(e1, e2, e3, .{ 0, 1, 3 }), det3cols(e1, e2, e3, .{ 0, 1, 2 }) };
        const n1 = @abs(e1[0]) + @abs(e1[1]) + @abs(e1[2]) + @abs(e1[3]);
        const n2 = @abs(e2[0]) + @abs(e2[1]) + @abs(e2[2]) + @abs(e2[3]);
        const n3 = @abs(e3[0]) + @abs(e3[1]) + @abs(e3[2]) + @abs(e3[3]);
        return .{ .normal = n, .err = 2.0 * plane4_bound * (n1 * n2 * n3) };
    }

    /// Filtered value: the approximate signed distance of x and whether its
    /// sign is certain.
    pub inline fn eval(self: Plane4, a: Vec4, x: Vec4) struct { dist: f64, certain: bool } {
        const d = Vec4{ x[0] - a[0], x[1] - a[1], x[2] - a[2], x[3] - a[3] };
        const s = self.normal[0] * d[0] + self.normal[1] * d[1] + self.normal[2] * d[2] + self.normal[3] * d[3];
        const bound = self.err[0] * @abs(d[0]) + self.err[1] * @abs(d[1]) +
            self.err[2] * @abs(d[2]) + self.err[3] * @abs(d[3]) + tiny;
        return .{ .dist = s, .certain = s > bound or s < -bound };
    }

    /// Exact sign of orient4d(a, b, c, d, x); a..d must be the points the
    /// plane was built from.
    pub fn side(self: Plane4, a: Vec4, b: Vec4, c: Vec4, d: Vec4, x: Vec4) i8 {
        const r = self.eval(a, x);
        if (r.certain) return if (r.dist > 0.0) 1 else -1;
        return orient4dExact(a, b, c, d, x);
    }
};

// ===== Tests =====

const testing = std.testing;

const Rng = struct {
    state: u64,
    fn next(self: *Rng) f64 {
        self.state = self.state *% 6364136223846793005 +% 1442695040888963407;
        return @as(f64, @floatFromInt(self.state >> 11)) / @as(f64, 1 << 53);
    }
};

fn det3(a: Vec3, b: Vec3, c: Vec3) f64 {
    return a[0] * (b[1] * c[2] - b[2] * c[1]) -
        a[1] * (b[0] * c[2] - b[2] * c[0]) +
        a[2] * (b[0] * c[1] - b[1] * c[0]);
}

test "expansions: sum and scale are exact" {
    var h: [8]f64 = undefined;
    const big = [1]f64{0x1p60};
    const small = [1]f64{1.0};
    const s = sum(&small, &big, &h);
    try testing.expectEqual(@as(usize, 2), s.len);
    try testing.expectEqual(@as(f64, 1.0), s[0]);
    var g: [4]f64 = undefined;
    const neg = [1]f64{-0x1p60};
    const z = sum(s, &neg, &g);
    try testing.expectEqual(@as(f64, 1.0), z[z.len - 1]);
    var k: [4]f64 = undefined;
    var tenth: f64 = 0.1;
    _ = &tenth;
    const third = scale(&[1]f64{tenth}, 3.0, &k);
    try testing.expect(third.len == 2);
    try testing.expectEqual(tenth * 3.0, third[1]);
}

test "orient3d: unit tetrahedron and coplanar points" {
    const o = Vec3{ 0, 0, 0 };
    try testing.expectEqual(@as(i8, 1), orient3d(o, .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 }));
    try testing.expectEqual(@as(i8, -1), orient3d(o, .{ 0, 1, 0 }, .{ 1, 0, 0 }, .{ 0, 0, 1 }));
    try testing.expectEqual(@as(i8, 0), orient3d(o, .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 1, 1, 0 }));
    try testing.expectEqual(@as(i8, 1), orient3dExact(o, .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 }));
    try testing.expectEqual(@as(i8, 0), orient3dExact(o, .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 1, 1, 0 }));
}

test "orient3d: nearly coplanar points get the exact sign" {
    // d = (0.1, 0.1, z) above or below the plane z = 0 by one ulp-sized step,
    // with a large common offset so the filter cannot decide.
    const off: f64 = 1e8;
    const a = Vec3{ off, off, off };
    const b = Vec3{ off + 1, off, off };
    const c = Vec3{ off, off + 1, off };
    try testing.expectEqual(@as(i8, 0), orient3d(a, b, c, .{ off + 0.5, off + 0.5, off }));
    const up = std.math.nextAfter(f64, off, std.math.inf(f64));
    const down = std.math.nextAfter(f64, off, -std.math.inf(f64));
    try testing.expectEqual(@as(i8, 1), orient3d(a, b, c, .{ off + 0.5, off + 0.5, up }));
    try testing.expectEqual(@as(i8, -1), orient3d(a, b, c, .{ off + 0.5, off + 0.5, down }));
}

test "orient3d: exact and filtered agree on random points" {
    var rng = Rng{ .state = 3 };
    for (0..2000) |_| {
        var p: [4]Vec3 = undefined;
        for (&p) |*v| v.* = .{ rng.next() * 10 - 5, rng.next() * 10 - 5, rng.next() * 10 - 5 };
        const approx = det3(
            .{ p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2] },
            .{ p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2] },
            .{ p[3][0] - p[0][0], p[3][1] - p[0][1], p[3][2] - p[0][2] },
        );
        const want: i8 = if (approx > 0) 1 else -1;
        try testing.expectEqual(want, orient3dExact(p[0], p[1], p[2], p[3]));
        try testing.expectEqual(want, orient3d(p[0], p[1], p[2], p[3]));
    }
}

test "orient3dSwap: matches orient3d, including exact zeros" {
    var rng = Rng{ .state = 23 };
    for (0..3000) |iter| {
        var t: [4]Vec3 = undefined;
        for (&t) |*v| v.* = .{ rng.next() * 10 - 5, rng.next() * 10 - 5, rng.next() * 10 - 5 };
        var q: Vec3 = .{ rng.next() * 10 - 5, rng.next() * 10 - 5, rng.next() * 10 - 5 };
        if (iter % 3 == 1) {
            // On the plane of a face (an affine combination with exact
            // binary weights) or on a vertex.
            for (0..3) |a| q[a] = 0.25 * t[0][a] + 0.75 * t[1][a] + (t[2][a] - t[1][a]) * 0.5;
            for (&t) |*v| {
                for (v) |*x| x.* = @round(x.* * 8) / 8;
            }
            for (&q) |*x| x.* = @round(x.* * 8) / 8;
            for (0..3) |a| q[a] = 0.5 * t[0][a] + 0.5 * t[1][a];
        } else if (iter % 3 == 2) {
            q = t[iter % 4];
        }
        const s = orient3dSwap(t, q);
        for (0..4) |i| {
            var w = t;
            w[i] = q;
            try testing.expectEqual(orient3d(w[0], w[1], w[2], w[3]), s[i]);
        }
    }
}

test "orient4d: unit simplex, permutations and degenerate input" {
    const o = Vec4{ 0, 0, 0, 0 };
    const e = [4]Vec4{ .{ 1, 0, 0, 0 }, .{ 0, 1, 0, 0 }, .{ 0, 0, 1, 0 }, .{ 0, 0, 0, 1 } };
    try testing.expectEqual(@as(i8, 1), orient4d(o, e[0], e[1], e[2], e[3]));
    try testing.expectEqual(@as(i8, 1), orient4dExact(o, e[0], e[1], e[2], e[3]));
    try testing.expectEqual(@as(i8, -1), orient4dExact(o, e[1], e[0], e[2], e[3]));
    try testing.expectEqual(@as(i8, -1), orient4dExact(e[0], o, e[1], e[2], e[3]));
    try testing.expectEqual(@as(i8, 1), orient4dExact(e[3], o, e[0], e[1], e[2]));
    // Five points on the hyperplane w = 2.
    const f = [5]Vec4{ .{ 0, 0, 0, 2 }, .{ 3, 0, 0, 2 }, .{ 0, 5, 0, 2 }, .{ 0, 0, 7, 2 }, .{ 1, 1, 1, 2 } };
    try testing.expectEqual(@as(i8, 0), orient4d(f[0], f[1], f[2], f[3], f[4]));
    try testing.expectEqual(@as(i8, 0), orient4dExact(f[0], f[1], f[2], f[3], f[4]));
}

test "orient4d: exact and filtered agree on random points" {
    var rng = Rng{ .state = 5 };
    for (0..2000) |_| {
        var p: [5]Vec4 = undefined;
        for (&p) |*v| v.* = .{ rng.next() * 10 - 5, rng.next() * 10 - 5, rng.next() * 10 - 5, rng.next() * 50 };
        const plane = Plane4.init(p[0], p[1], p[2], p[3]);
        const r = plane.eval(p[0], p[4]);
        const s = orient4dExact(p[0], p[1], p[2], p[3], p[4]);
        try testing.expect(s != 0);
        if (r.certain) try testing.expectEqual(s, @as(i8, if (r.dist > 0) 1 else -1));
        try testing.expectEqual(s, orient4d(p[0], p[1], p[2], p[3], p[4]));
    }
}

test "orient4d: lifted cospherical points are exactly degenerate" {
    // Integer points on the sphere |p|^2 = 25 lifted to (p, |p|^2): exact zero.
    const pts = [5]Vec3{ .{ 3, 4, 0 }, .{ 0, 3, 4 }, .{ 4, 0, 3 }, .{ -5, 0, 0 }, .{ 0, 0, -5 } };
    var l: [5]Vec4 = undefined;
    for (pts, &l) |p, *q| q.* = .{ p[0], p[1], p[2], p[0] * p[0] + p[1] * p[1] + p[2] * p[2] };
    try testing.expectEqual(@as(i8, 0), orient4d(l[0], l[1], l[2], l[3], l[4]));
    // A tiny lift of one point inside makes it positive or negative, exactly.
    var up = l;
    up[4][3] = std.math.nextAfter(f64, 25.0, std.math.inf(f64));
    var down = l;
    down[4][3] = std.math.nextAfter(f64, 25.0, -std.math.inf(f64));
    const su = orient4d(up[0], up[1], up[2], up[3], up[4]);
    const sd = orient4d(down[0], down[1], down[2], down[3], down[4]);
    try testing.expect(su != 0 and sd == -su);
    // Large offsets: translate everything by 1e6 in xyz; the lift is still
    // exactly cospherical relative to the new center only up to the affine
    // term, which the determinant ignores. Recompute the lift exactly.
    var t: [5]Vec4 = undefined;
    for (pts, &t) |p, *q| {
        const x = Vec3{ p[0] + 1e6, p[1] + 1e6, p[2] + 1e6 };
        // |x|^2 = |p|^2 + 2e6 (p0+p1+p2) + 3e12 exactly in f64 for these values.
        q.* = .{ x[0], x[1], x[2], 25.0 + 2e6 * (p[0] + p[1] + p[2]) + 3e12 };
    }
    try testing.expectEqual(@as(i8, 0), orient4d(t[0], t[1], t[2], t[3], t[4]));
}

fn det4Int(m: [4][4]i128) i128 {
    var total: i128 = 0;
    for (0..4) |col| {
        var sub: [3][3]i128 = undefined;
        for (1..4) |r| {
            var cc: usize = 0;
            for (0..4) |c| {
                if (c == col) continue;
                sub[r - 1][cc] = m[r][c];
                cc += 1;
            }
        }
        const d3 = sub[0][0] * (sub[1][1] * sub[2][2] - sub[1][2] * sub[2][1]) -
            sub[0][1] * (sub[1][0] * sub[2][2] - sub[1][2] * sub[2][0]) +
            sub[0][2] * (sub[1][0] * sub[2][1] - sub[1][1] * sub[2][0]);
        const term = m[0][col] * d3;
        total += if (col % 2 == 0) term else -term;
    }
    return total;
}

test "orient4d: matches integer arithmetic on near-degenerate input" {
    var rng = Rng{ .state = 17 };
    var zeros: usize = 0;
    for (0..3000) |iter| {
        var p: [5][4]i64 = undefined;
        for (0..4) |i| {
            for (0..3) |c| p[i][c] = @as(i64, @intFromFloat(rng.next() * 2e6)) - 1_000_000;
            p[i][3] = @as(i64, @intFromFloat(rng.next() * 2e12)) - 1_000_000_000_000;
        }
        // Fifth point: an affine combination of the others with small integer
        // weights summing to one, then nudged by -1, 0 or 1 in one coordinate.
        const wts = [4]i64{ 1 - @as(i64, @intCast(iter % 3)), @intCast(iter % 3), 1, -1 };
        for (0..4) |c| {
            var s: i64 = 0;
            for (0..4) |i| s += wts[i] * p[i][c];
            p[4][c] = s;
        }
        p[4][iter % 4] += @as(i64, @intCast(iter % 3)) - 1;
        var f: [5]Vec4 = undefined;
        for (0..5) |i| {
            for (0..4) |c| f[i][c] = @floatFromInt(p[i][c]);
        }
        var m: [4][4]i128 = undefined;
        for (0..4) |r| {
            for (0..4) |c| m[r][c] = @as(i128, p[r + 1][c]) - p[0][c];
        }
        const d = det4Int(m);
        const want: i8 = if (d > 0) 1 else if (d < 0) -1 else 0;
        if (want == 0) zeros += 1;
        try testing.expectEqual(want, orient4dExact(f[0], f[1], f[2], f[3], f[4]));
        try testing.expectEqual(want, orient4d(f[0], f[1], f[2], f[3], f[4]));
        // Permuting two points flips the sign.
        try testing.expectEqual(-want, orient4d(f[1], f[0], f[2], f[3], f[4]));
    }
    try testing.expect(zeros > 500);
}
