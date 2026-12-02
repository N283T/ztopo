//! Spectra of combinatorial (Hodge) Laplacians of a filtered complex, and of
//! persistent Laplacians between two filtration levels.
//!
//! Chains have real coefficients and each simplex is oriented by its
//! ascending vertex order, so the face that omits vertex `i` has sign
//! `(-1)^i`. With `K_a` the simplices of value `<= a` and `B_k` the boundary
//! `C_k -> C_{k-1}`:
//!
//! - `L_k(a) = B_k^T B_k + B_{k+1} B_{k+1}^T` on the k-simplices of `K_a`
//!   (no down term for `k = 0`). Its kernel dimension is the Betti number
//!   `b_k(K_a)` over R, which for subcomplexes of a triangulated 3-ball equals
//!   the Z/2 Betti number of `persistence.betti`.
//! - The persistent Laplacian `L_k^{a,b}` for `a <= b` (Wang, Nguyen, Wei
//!   2020; Memoli, Wan, Wang 2022) keeps the down term of `K_a` and replaces
//!   the up term by the one of the (k+1)-chains of `K_b` whose boundary lies
//!   in `C_k(K_a)`. Memoli, Wan and Wang show that this up term is the
//!   generalized Schur complement of the up-Laplacian of `K_b` onto the
//!   k-simplices of `K_a`, eliminating the k-simplices of `K_b \ K_a`, which
//!   is how it is computed here. Its kernel dimension is the persistent Betti
//!   number: the pairs of dimension `k` born at or before `a` that die after
//!   `b`. The tests check both the kernel dimension and the spectrum against
//!   the definition (projection onto those (k+1)-chains).
//!
//! Matrices are dense and eigenvalues come from a Householder
//! tridiagonalisation followed by implicit QL. This is meant for C-alpha
//! complexes and local neighbourhoods (up to a few thousand simplices), not
//! all-atom proteins; larger inputs return `error.TooLarge`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const persistence = @import("persistence.zig");

pub const Simplex = persistence.Simplex;
const no_vertex = persistence.no_vertex;

/// Largest Laplacian dimension (number of k-simplices of `K_a`). A dense
/// matrix of this size takes 128 MB and its spectrum about 7 s (ReleaseFast,
/// Apple M-series); 2000 takes under 1 s.
pub const max_dimension: usize = 4000;

/// Largest working dimension of the persistent Laplacian: the k-simplices of
/// `K_a` plus the k-simplices of `K_b \ K_a` connected to them through
/// (k+1)-simplices of `K_b` (512 MB as a dense matrix).
pub const max_working_dimension: usize = 8000;

/// Default for `summarize`: an eigenvalue counts as zero when its magnitude
/// is at most this fraction of the largest one, or of 1 if that is smaller
/// (a Laplacian whose eigenvalues are all rounding noise is zero). Rounding
/// errors of the solver are about `1e-15` relative, while the smallest
/// non-zero eigenvalue of a path of 4000 vertices is about `1.5e-7`
/// relative.
pub const default_zero_tol: f64 = 1e-10;

pub const Error = error{
    /// The Laplacian or the persistent working matrix exceeds
    /// `max_dimension` or `max_working_dimension`.
    TooLarge,
    /// `k > 2`.
    InvalidDimension,
    /// `a > b` or a level is NaN.
    InvalidLevels,
    /// A face of a simplex within the level is not in the input with a
    /// value at or below that level.
    MissingFace,
    /// The QL iteration did not converge (not expected for finite input).
    NoConvergence,
    OutOfMemory,
};

pub const Spectrum = struct {
    /// Eigenvalues in ascending order.
    values: []f64,

    pub fn deinit(self: *Spectrum, allocator: Allocator) void {
        allocator.free(self.values);
        self.* = undefined;
    }
};

/// Spectrum of `L_k(level)`, the Hodge Laplacian of the k-simplices with
/// value `<= level`. `simplices` is a filtration as produced by
/// `alpha.build`: faces have values no larger than their cofaces.
pub fn spectrum(allocator: Allocator, simplices: []const Simplex, k: u8, level: f64) Error!Spectrum {
    const m = try hodgeMatrix(allocator, simplices, k, level);
    defer allocator.free(m.data);
    const values = try symmetricEigenvalues(allocator, m.data, m.n);
    return .{ .values = values };
}

/// Spectrum of the persistent Laplacian `L_k^{a,b}`, `a <= b`. With
/// `a == b` it is the spectrum of `L_k(a)`.
pub fn persistentSpectrum(allocator: Allocator, simplices: []const Simplex, k: u8, a: f64, b: f64) Error!Spectrum {
    const m = try persistentMatrix(allocator, simplices, k, a, b);
    defer allocator.free(m.data);
    const values = try symmetricEigenvalues(allocator, m.data, m.n);
    return .{ .values = values };
}

/// Statistics of the non-zero eigenvalues, the per-level features of the
/// persistent Laplacian literature.
pub const Summary = struct {
    /// Eigenvalues counted as zero: the (persistent) Betti number.
    zeros: u32 = 0,
    /// Eigenvalues counted as non-zero; the fields below describe them and
    /// are 0 when there are none.
    nonzero: u32 = 0,
    min: f64 = 0.0,
    max: f64 = 0.0,
    mean: f64 = 0.0,
    /// Population standard deviation.
    std: f64 = 0.0,
    /// Middle value, or the mean of the two middle values.
    median: f64 = 0.0,
    sum_squares: f64 = 0.0,
};

/// Summarize ascending eigenvalues (`Spectrum.values`). A value is zero when
/// `|x| <= zero_tol * max(1, max|x|)` (see `default_zero_tol`).
pub fn summarize(values: []const f64, zero_tol: f64) Summary {
    var largest: f64 = 0.0;
    for (values) |x| largest = @max(largest, @abs(x));
    const cut = zero_tol * @max(largest, 1.0);

    var s: Summary = .{};
    var sum: f64 = 0.0;
    for (values) |x| {
        if (@abs(x) <= cut) {
            s.zeros += 1;
            continue;
        }
        if (s.nonzero == 0) {
            s.min = x;
            s.max = x;
        }
        s.nonzero += 1;
        s.min = @min(s.min, x);
        s.max = @max(s.max, x);
        sum += x;
        s.sum_squares += x * x;
    }
    if (s.nonzero == 0) return s;
    const n: f64 = @floatFromInt(s.nonzero);
    s.mean = sum / n;
    var dev: f64 = 0.0;
    for (values) |x| {
        if (@abs(x) > cut) dev += (x - s.mean) * (x - s.mean);
    }
    s.std = @sqrt(dev / n);

    // The non-zero values are a subsequence of an ascending list.
    const lo = (s.nonzero - 1) / 2;
    const hi = s.nonzero / 2;
    var i: u32 = 0;
    var m_lo: f64 = 0.0;
    var m_hi: f64 = 0.0;
    for (values) |x| {
        if (@abs(x) <= cut) continue;
        if (i == lo) m_lo = x;
        if (i == hi) {
            m_hi = x;
            break;
        }
        i += 1;
    }
    s.median = 0.5 * (m_lo + m_hi);
    return s;
}

// ===== Laplacian assembly =====

/// Dense row-major `n x n` matrix.
const Dense = struct {
    data: []f64,
    n: usize,
};

fn keyOf(s: Simplex) [4]u32 {
    var key: [4]u32 = @splat(no_vertex);
    for (0..@as(usize, s.dim) + 1) |i| key[i] = s.vertices[i];
    return key;
}

/// Key of the face of `s` that omits vertex `skip`.
fn faceKey(s: Simplex, skip: usize) [4]u32 {
    var key: [4]u32 = @splat(no_vertex);
    var m: usize = 0;
    for (0..@as(usize, s.dim) + 1) |i| {
        if (i == skip) continue;
        key[m] = s.vertices[i];
        m += 1;
    }
    return key;
}

fn faceSign(skip: usize) f64 {
    return if (skip % 2 == 0) 1.0 else -1.0;
}

const UnionFind = struct {
    parent: []u32,

    fn find(self: UnionFind, x: u32) u32 {
        var r = x;
        while (self.parent[r] != r) r = self.parent[r];
        var y = x;
        while (self.parent[y] != r) {
            const next = self.parent[y];
            self.parent[y] = r;
            y = next;
        }
        return r;
    }

    fn unite(self: UnionFind, x: u32, y: u32) void {
        const rx = self.find(x);
        const ry = self.find(y);
        if (rx == ry) return;
        // Keep the smaller root so node 0 (all of K_a) stays its own root.
        if (rx < ry) self.parent[ry] = rx else self.parent[rx] = ry;
    }
};

/// Matrix of `L_k(level)` on the k-simplices of `K_level` (in input order).
fn hodgeMatrix(allocator: Allocator, simplices: []const Simplex, k: u8, level: f64) Error!Dense {
    if (k > 2) return error.InvalidDimension;
    if (std.math.isNan(level)) return error.InvalidLevels;
    var cols: std.ArrayList(u32) = .empty;
    defer cols.deinit(allocator);
    for (simplices, 0..) |s, i| {
        if (s.dim == k and s.value <= level) try cols.append(allocator, @intCast(i));
    }
    const n = cols.items.len;
    if (n > max_dimension) return error.TooLarge;

    var index: std.AutoHashMapUnmanaged([4]u32, u32) = .empty;
    defer index.deinit(allocator);
    try index.ensureTotalCapacity(allocator, @intCast(n));
    for (cols.items, 0..) |si, c| index.putAssumeCapacity(keyOf(simplices[si]), @intCast(c));

    const out = try allocator.alloc(f64, n * n);
    errdefer allocator.free(out);
    @memset(out, 0.0);
    // Up term B_{k+1} B_{k+1}^T.
    for (simplices) |s| {
        if (s.dim != k + 1 or s.value > level) continue;
        var faces: [4]u32 = undefined;
        for (0..@as(usize, k) + 2) |skip| {
            faces[skip] = index.get(faceKey(s, skip)) orelse return error.MissingFace;
        }
        for (0..@as(usize, k) + 2) |i| {
            for (0..@as(usize, k) + 2) |j| out[faces[i] * n + faces[j]] += faceSign(i) * faceSign(j);
        }
    }
    if (k > 0) try addDown(allocator, out, n, simplices, cols.items);
    return .{ .data = out, .n = n };
}

/// Matrix of `L_k^{a,b}` on the k-simplices of `K_a` (in input order).
fn persistentMatrix(allocator: Allocator, simplices: []const Simplex, k: u8, a: f64, b: f64) Error!Dense {
    if (k > 2) return error.InvalidDimension;
    if (std.math.isNan(a) or std.math.isNan(b) or a > b) return error.InvalidLevels;

    // k-simplices of K_b: those of K_a first, then those of K_b \ K_a.
    var order: std.ArrayList(u32) = .empty;
    defer order.deinit(allocator);
    for (simplices, 0..) |s, i| {
        if (s.dim == k and s.value <= a) try order.append(allocator, @intCast(i));
    }
    const n_a = order.items.len;
    if (n_a > max_dimension) return error.TooLarge;
    for (simplices, 0..) |s, i| {
        if (s.dim == k and s.value > a and s.value <= b) try order.append(allocator, @intCast(i));
    }
    const n_b = order.items.len;

    var index: std.AutoHashMapUnmanaged([4]u32, u32) = .empty;
    defer index.deinit(allocator);
    try index.ensureTotalCapacity(allocator, @intCast(n_b));
    for (order.items, 0..) |si, local| {
        index.putAssumeCapacity(keyOf(simplices[si]), @intCast(local));
    }

    // (k+1)-simplices of K_b with the local indices and signs of their faces.
    const Coface = struct { faces: [4]u32, signs: [4]f64 };
    var cofaces: std.ArrayList(Coface) = .empty;
    defer cofaces.deinit(allocator);
    for (simplices) |s| {
        if (s.dim != k + 1 or s.value > b) continue;
        var c: Coface = .{ .faces = @splat(0), .signs = @splat(0.0) };
        for (0..@as(usize, k) + 2) |skip| {
            c.faces[skip] = index.get(faceKey(s, skip)) orelse return error.MissingFace;
            c.signs[skip] = faceSign(skip);
        }
        try cofaces.append(allocator, c);
    }
    const nf: usize = @as(usize, k) + 2;

    // Only k-simplices of K_b \ K_a connected to K_a through (k+1)-simplices
    // of K_b affect the Schur complement. Node 0 stands for all of K_a,
    // node 1 + j for the j-th simplex of K_b \ K_a.
    const n_d = n_b - n_a;
    const parent = try allocator.alloc(u32, n_d + 1);
    defer allocator.free(parent);
    for (parent, 0..) |*p, i| p.* = @intCast(i);
    const uf: UnionFind = .{ .parent = parent };
    const node = struct {
        fn of(local: u32, na: usize) u32 {
            return if (local < na) 0 else @intCast(local - na + 1);
        }
    }.of;
    for (cofaces.items) |c| {
        const first = node(c.faces[0], n_a);
        for (c.faces[1..nf]) |f| uf.unite(first, node(f, n_a));
    }

    // Working position of every local index, or `none` if not kept.
    const none = std.math.maxInt(u32);
    const pos = try allocator.alloc(u32, n_b);
    defer allocator.free(pos);
    var m: usize = n_a;
    for (pos, 0..) |*p, i| {
        if (i < n_a) {
            p.* = @intCast(i);
        } else if (uf.find(@intCast(i - n_a + 1)) == 0) {
            p.* = @intCast(m);
            m += 1;
        } else {
            p.* = none;
        }
    }
    if (m > max_working_dimension) return error.TooLarge;

    const w = try allocator.alloc(f64, m * m);
    defer allocator.free(w);
    @memset(w, 0.0);
    for (cofaces.items) |c| {
        if (pos[c.faces[0]] == none) continue;
        for (0..nf) |i| {
            const pi = pos[c.faces[i]];
            for (0..nf) |j| w[pi * m + pos[c.faces[j]]] += c.signs[i] * c.signs[j];
        }
    }
    try eliminate(allocator, w, m, n_a);

    // Copy the K_a block and add the down term B_k^T B_k of K_a.
    const out = try allocator.alloc(f64, n_a * n_a);
    errdefer allocator.free(out);
    for (0..n_a) |i| @memcpy(out[i * n_a ..][0..n_a], w[i * m ..][0..n_a]);
    if (k > 0) try addDown(allocator, out, n_a, simplices, order.items[0..n_a]);
    return .{ .data = out, .n = n_a };
}

/// Schur complement of the symmetric positive semidefinite `w` (`m x m`)
/// onto its first `keep` rows and columns, in place.
///
/// The other rows are eliminated one at a time, last row first (for the
/// persistent Laplacian: latest simplex first, which keeps fill-in lower than
/// largest-diagonal pivoting, 2.3 s instead of 6 s on a 4400-edge example).
/// Semidefiniteness makes this valid in any order: Schur complements stay
/// semidefinite, so a diagonal that is (numerically) zero has a zero row and
/// column and is skipped. Skipping those rows is exactly the generalized
/// Schur complement with the pseudo-inverse of the eliminated block.
/// "Zero" is `<= 1e-9` times the largest initial diagonal (at least 1); the
/// matrices here have small integer entries, so genuine pivots are far
/// larger and rounding noise far smaller.
fn eliminate(allocator: Allocator, w: []f64, m: usize, keep: usize) Allocator.Error!void {
    if (m == keep) return;
    var scale: f64 = 0.0;
    for (0..m) |i| scale = @max(scale, w[i * m + i]);
    const tol = 1e-9 * @max(scale, 1.0);

    const done = try allocator.alloc(bool, m);
    defer allocator.free(done);
    @memset(done, false);
    const nz = try allocator.alloc(u32, m);
    defer allocator.free(nz);

    var p = m;
    while (p > keep) {
        p -= 1;
        done[p] = true;
        const pivot = w[p * m + p];
        if (pivot <= tol) continue;

        // Non-zeros of the pivot row among the rows still present.
        var len: usize = 0;
        const row_p = w[p * m ..][0..m];
        for (row_p, 0..) |x, j| {
            if (x != 0.0 and !done[j]) {
                nz[len] = @intCast(j);
                len += 1;
            }
        }
        const inv = 1.0 / pivot;
        for (nz[0..len]) |i| {
            const f = w[i * m + p] * inv;
            const row_i = w[i * m ..][0..m];
            for (nz[0..len]) |j| row_i[j] -= f * row_p[j];
        }
    }
}

/// Add `B_k^T B_k` over the k-simplices `cols` (indices into `simplices`).
fn addDown(allocator: Allocator, out: []f64, n: usize, simplices: []const Simplex, cols: []const u32) Allocator.Error!void {
    const Entry = struct {
        face: [4]u32,
        col: u32,
        sign: f64,

        fn lessThan(_: void, x: @This(), y: @This()) bool {
            return std.mem.order(u32, &x.face, &y.face) == .lt;
        }
    };
    var entries: std.ArrayList(Entry) = .empty;
    defer entries.deinit(allocator);
    for (cols, 0..) |si, c| {
        const s = simplices[si];
        for (0..@as(usize, s.dim) + 1) |skip| {
            try entries.append(allocator, .{ .face = faceKey(s, skip), .col = @intCast(c), .sign = faceSign(skip) });
        }
    }
    std.sort.pdq(Entry, entries.items, {}, Entry.lessThan);
    var start: usize = 0;
    while (start < entries.items.len) {
        var end = start + 1;
        while (end < entries.items.len and std.mem.eql(u32, &entries.items[end].face, &entries.items[start].face)) end += 1;
        for (entries.items[start..end]) |x| {
            for (entries.items[start..end]) |y| out[x.col * n + y.col] += x.sign * y.sign;
        }
        start = end;
    }
}

// ===== Symmetric eigenvalues =====

const V = @Vector(4, f64);

fn dot(x: []const f64, y: []const f64) f64 {
    var acc: V = @splat(0.0);
    var i: usize = 0;
    while (i + 4 <= x.len) : (i += 4) {
        const xv: V = x[i..][0..4].*;
        const yv: V = y[i..][0..4].*;
        acc += xv * yv;
    }
    var s = @reduce(.Add, acc);
    while (i < x.len) : (i += 1) s += x[i] * y[i];
    return s;
}

/// `y += alpha * x`
fn axpy(alpha: f64, x: []const f64, y: []f64) void {
    const av: V = @splat(alpha);
    var i: usize = 0;
    while (i + 4 <= x.len) : (i += 4) {
        const xv: V = x[i..][0..4].*;
        const yv: V = y[i..][0..4].*;
        y[i..][0..4].* = yv + av * xv;
    }
    while (i < x.len) : (i += 1) y[i] += alpha * x[i];
}

/// `row -= a * x + b * y`
fn rank2Row(row: []f64, a: f64, x: []const f64, b: f64, y: []const f64) void {
    const av: V = @splat(a);
    const bv: V = @splat(b);
    var i: usize = 0;
    while (i + 4 <= row.len) : (i += 4) {
        const rv: V = row[i..][0..4].*;
        const xv: V = x[i..][0..4].*;
        const yv: V = y[i..][0..4].*;
        row[i..][0..4].* = rv - av * xv - bv * yv;
    }
    while (i < row.len) : (i += 1) row[i] -= a * x[i] + b * y[i];
}

/// Eigenvalues, ascending, of the symmetric `n x n` row-major matrix `a`.
/// Only the lower triangle is read, and `a` is overwritten. Caller frees the
/// result.
pub fn symmetricEigenvalues(allocator: Allocator, a: []f64, n: usize) (Allocator.Error || error{NoConvergence})![]f64 {
    std.debug.assert(a.len >= n * n);
    const d = try allocator.alloc(f64, n);
    errdefer allocator.free(d);
    if (n == 0) return d;
    const e = try allocator.alloc(f64, n);
    defer allocator.free(e);
    const work = try allocator.alloc(f64, 2 * n);
    defer allocator.free(work);
    tridiagonalize(a, n, d, e, work);
    try tridiagonalEigenvalues(d, e);
    std.sort.pdq(f64, d, {}, std.sort.asc(f64));
    return d;
}

/// Householder reduction of the lower triangle of `a` to tridiagonal form:
/// diagonal `d`, subdiagonal `e[0..n-1]` (`e[n-1] = 0`).
fn tridiagonalize(a: []f64, n: usize, d: []f64, e: []f64, work: []f64) void {
    var k: usize = 0;
    while (k + 2 < n) : (k += 1) {
        const off = k + 1;
        const len = n - off;
        const v = work[0..len];
        const p = work[n..][0..len];
        // v = column k below the diagonal.
        var sigma: f64 = 0.0;
        for (v, 0..) |*x, i| {
            x.* = a[(off + i) * n + k];
            sigma += x.* * x.*;
        }
        d[k] = a[k * n + k];
        if (sigma == 0.0) {
            e[k] = 0.0;
            continue;
        }
        const norm = @sqrt(sigma);
        const x0 = v[0];
        const alpha = if (x0 > 0.0) -norm else norm;
        e[k] = alpha;
        v[0] = x0 - alpha;
        // H = I - beta v v^T with v^T v = 2 (sigma - x0 alpha).
        const beta = 1.0 / (sigma - x0 * alpha);

        // p = beta * A22 v from the lower triangle.
        @memset(p, 0.0);
        for (0..len) |i| {
            const row = a[(off + i) * n + off ..][0 .. i + 1];
            p[i] += dot(row[0..i], v[0..i]) + row[i] * v[i];
            axpy(v[i], row[0..i], p[0..i]);
        }
        for (p) |*x| x.* *= beta;
        // w = p - (beta/2)(v^T p) v, stored in p.
        const kk = 0.5 * beta * dot(v, p);
        axpy(-kk, v, p);
        // A22 -= v w^T + w v^T on the lower triangle.
        for (0..len) |i| {
            const row = a[(off + i) * n + off ..][0 .. i + 1];
            rank2Row(row, v[i], p[0 .. i + 1], p[i], v[0 .. i + 1]);
        }
    }
    if (n >= 2) {
        d[n - 2] = a[(n - 2) * n + n - 2];
        e[n - 2] = a[(n - 1) * n + n - 2];
    }
    d[n - 1] = a[(n - 1) * n + n - 1];
    e[n - 1] = 0.0;
}

/// Eigenvalues of the symmetric tridiagonal matrix (`d`, `e`) by implicit QL
/// with Wilkinson-style shifts; the result overwrites `d` (unsorted).
fn tridiagonalEigenvalues(d: []f64, e: []f64) error{NoConvergence}!void {
    const n = d.len;
    const eps = std.math.floatEps(f64);
    // Off-diagonals below eps * |T| are dropped as well: relative to their
    // neighbours alone, entries next to (near) zero diagonals would never
    // count as negligible, and dropping them perturbs the eigenvalues by no
    // more than the rounding already does.
    var norm: f64 = 0.0;
    for (d, e) |x, y| norm = @max(norm, @abs(x) + 2.0 * @abs(y));
    const floor = eps * norm;
    var l: usize = 0;
    while (l < n) : (l += 1) {
        var iter: u32 = 0;
        while (true) {
            var m = l;
            while (m + 1 < n) : (m += 1) {
                const dd = @abs(d[m]) + @abs(d[m + 1]);
                if (@abs(e[m]) <= eps * dd or @abs(e[m]) <= floor) break;
            }
            if (m == l) break;
            iter += 1;
            if (iter > 60) return error.NoConvergence;

            var g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            var r = std.math.hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + std.math.copysign(r, g));
            var s: f64 = 1.0;
            var c: f64 = 1.0;
            var p: f64 = 0.0;
            var underflow = false;
            var i = m;
            while (i > l) {
                i -= 1;
                const f = s * e[i];
                const bb = c * e[i];
                r = std.math.hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    underflow = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * bb;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - bb;
            }
            if (underflow) continue;
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
}

// ===== Tests =====

const testing = std.testing;
const regular = @import("regular.zig");
const alpha_mod = @import("alpha.zig");

fn expectSpectrum(expected: []const f64, actual: []const f64, tol: f64) !void {
    try testing.expectEqual(expected.len, actual.len);
    const sorted = try testing.allocator.dupe(f64, expected);
    defer testing.allocator.free(sorted);
    std.sort.pdq(f64, sorted, {}, std.sort.asc(f64));
    for (sorted, actual) |x, y| try testing.expectApproxEqAbs(x, y, tol);
}

fn eigenOf(m: []const f64, n: usize) ![]f64 {
    const copy = try testing.allocator.dupe(f64, m);
    defer testing.allocator.free(copy);
    return symmetricEigenvalues(testing.allocator, copy, n);
}

const Rng = struct {
    state: u64,
    fn next(self: *Rng) f64 {
        self.state = self.state *% 6364136223846793005 +% 1442695040888963407;
        return @as(f64, @floatFromInt(self.state >> 11)) / @as(f64, 1 << 53);
    }
};

/// Laplacian of a graph on `n` vertices.
fn graphLaplacian(allocator: Allocator, n: usize, edges: []const [2]usize) ![]f64 {
    const m = try allocator.alloc(f64, n * n);
    @memset(m, 0.0);
    for (edges) |ed| {
        const i = ed[0];
        const j = ed[1];
        m[i * n + i] += 1;
        m[j * n + j] += 1;
        m[i * n + j] -= 1;
        m[j * n + i] -= 1;
    }
    return m;
}

test "eigenvalues: small and diagonal matrices" {
    const allocator = testing.allocator;
    {
        const empty = try symmetricEigenvalues(allocator, &.{}, 0);
        defer allocator.free(empty);
        try testing.expectEqual(@as(usize, 0), empty.len);
    }
    {
        const ev = try eigenOf(&.{-3.5}, 1);
        defer allocator.free(ev);
        try expectSpectrum(&.{-3.5}, ev, 0.0);
    }
    {
        // [[2, 1], [1, 2]] -> 1, 3
        const ev = try eigenOf(&.{ 2, 1, 1, 2 }, 2);
        defer allocator.free(ev);
        try expectSpectrum(&.{ 1, 3 }, ev, 1e-14);
    }
    {
        const diag = [_]f64{ 5, -1, 0, 3, 3, 7.25, -2 };
        const n = diag.len;
        var m: [n * n]f64 = @splat(0.0);
        for (diag, 0..) |x, i| m[i * n + i] = x;
        const ev = try eigenOf(&m, n);
        defer allocator.free(ev);
        try expectSpectrum(&diag, ev, 1e-14);
    }
}

test "eigenvalues: path, cycle and complete graphs" {
    const allocator = testing.allocator;
    for ([_]usize{ 2, 3, 7, 40, 101 }) |n| {
        var edges: std.ArrayList([2]usize) = .empty;
        defer edges.deinit(allocator);
        var expected: std.ArrayList(f64) = .empty;
        defer expected.deinit(allocator);
        const nf: f64 = @floatFromInt(n);

        // Path: 2 - 2 cos(pi j / n).
        for (0..n - 1) |i| try edges.append(allocator, .{ i, i + 1 });
        for (0..n) |j| try expected.append(allocator, 2.0 - 2.0 * @cos(std.math.pi * @as(f64, @floatFromInt(j)) / nf));
        {
            const m = try graphLaplacian(allocator, n, edges.items);
            defer allocator.free(m);
            const ev = try symmetricEigenvalues(allocator, m, n);
            defer allocator.free(ev);
            try expectSpectrum(expected.items, ev, 1e-12);
        }

        // Cycle: 2 - 2 cos(2 pi j / n).
        if (n >= 3) {
            try edges.append(allocator, .{ n - 1, 0 });
            for (expected.items, 0..) |*x, j| x.* = 2.0 - 2.0 * @cos(2.0 * std.math.pi * @as(f64, @floatFromInt(j)) / nf);
            const m = try graphLaplacian(allocator, n, edges.items);
            defer allocator.free(m);
            const ev = try symmetricEigenvalues(allocator, m, n);
            defer allocator.free(ev);
            try expectSpectrum(expected.items, ev, 1e-12);
        }

        // Complete graph: 0 once, n with multiplicity n - 1.
        edges.clearRetainingCapacity();
        for (0..n) |i| for (i + 1..n) |j| try edges.append(allocator, .{ i, j });
        for (expected.items, 0..) |*x, j| x.* = if (j == 0) 0.0 else nf;
        {
            const m = try graphLaplacian(allocator, n, edges.items);
            defer allocator.free(m);
            const ev = try symmetricEigenvalues(allocator, m, n);
            defer allocator.free(ev);
            try expectSpectrum(expected.items, ev, 1e-10);
        }
    }
}

test "eigenvalues: trace and Frobenius norm of random symmetric matrices" {
    const allocator = testing.allocator;
    var rng = Rng{ .state = 7 };
    for ([_]usize{ 3, 10, 64, 150 }) |n| {
        const m = try allocator.alloc(f64, n * n);
        defer allocator.free(m);
        var trace: f64 = 0.0;
        var frob: f64 = 0.0;
        for (0..n) |i| {
            for (0..i + 1) |j| {
                const x = rng.next() * 2.0 - 1.0;
                m[i * n + j] = x;
                m[j * n + i] = x;
                frob += if (i == j) x * x else 2.0 * x * x;
            }
            trace += m[i * n + i];
        }
        const ev = try symmetricEigenvalues(allocator, m, n);
        defer allocator.free(ev);
        var sum: f64 = 0.0;
        var sq: f64 = 0.0;
        for (ev, 0..) |x, i| {
            if (i > 0) try testing.expect(ev[i - 1] <= x);
            sum += x;
            sq += x * x;
        }
        try testing.expectApproxEqAbs(trace, sum, 1e-10);
        try testing.expectApproxEqRel(frob, sq, 1e-12);
    }
}

test "eigenvalues: rotated rank-deficient matrix with repeated eigenvalues" {
    // Q D Q^T with a random orthogonal Q and a spectrum shaped like a
    // Laplacian's: half zeros, the rest a few repeated values.
    const allocator = testing.allocator;
    const n = 80;
    var rng = Rng{ .state = 99 };
    const q = try allocator.alloc(f64, n * n);
    defer allocator.free(q);
    for (q) |*x| x.* = rng.next() - 0.5;
    for (0..n) |r| {
        const row = q[r * n ..][0..n];
        for (0..2) |_| {
            for (0..r) |s| {
                const prev = q[s * n ..][0..n];
                axpy(-dot(row, prev), prev, row);
            }
        }
        const norm = @sqrt(dot(row, row));
        for (row) |*x| x.* /= norm;
    }
    var diag: [n]f64 = undefined;
    for (&diag, 0..) |*x, i| x.* = if (i < n / 2) 0.0 else @floatFromInt(1 + i % 3);
    const m = try allocator.alloc(f64, n * n);
    defer allocator.free(m);
    for (0..n) |i| {
        for (0..n) |j| {
            var s: f64 = 0.0;
            for (0..n) |l| s += q[l * n + i] * diag[l] * q[l * n + j];
            m[i * n + j] = s;
        }
    }
    const ev = try symmetricEigenvalues(allocator, m, n);
    defer allocator.free(ev);
    try expectSpectrum(&diag, ev, 1e-12);
    try testing.expectEqual(@as(u32, n / 2), summarize(ev, default_zero_tol).zeros);
}

fn sx(verts: []const u32, value: f64) Simplex {
    var s: Simplex = .{ .dim = @intCast(verts.len - 1), .vertices = @splat(no_vertex), .value = value };
    @memcpy(s.vertices[0..verts.len], verts);
    return s;
}

test "L0 of a square with a diagonal is the graph Laplacian" {
    const allocator = testing.allocator;
    // Square 0-1-2-3 at 1; diagonal 0-2 at 2; triangles at 3.
    const simplices = [_]Simplex{
        sx(&.{0}, 0),      sx(&.{1}, 0),         sx(&.{2}, 0),         sx(&.{3}, 0),
        sx(&.{ 0, 1 }, 1), sx(&.{ 1, 2 }, 1),    sx(&.{ 2, 3 }, 1),    sx(&.{ 0, 3 }, 1),
        sx(&.{ 0, 2 }, 2), sx(&.{ 0, 1, 2 }, 3), sx(&.{ 0, 2, 3 }, 3),
    };
    {
        var sp = try spectrum(allocator, &simplices, 0, 1.0);
        defer sp.deinit(allocator);
        try expectSpectrum(&.{ 0, 2, 2, 4 }, sp.values, 1e-12);
        // L1 of the 4-cycle: same non-zero spectrum, one loop.
        var sp1 = try spectrum(allocator, &simplices, 1, 1.0);
        defer sp1.deinit(allocator);
        try expectSpectrum(&.{ 0, 2, 2, 4 }, sp1.values, 1e-12);
    }
    {
        // Square plus a diagonal: eigenvalues 0, 2, 4, 4.
        var sp = try spectrum(allocator, &simplices, 0, 2.0);
        defer sp.deinit(allocator);
        try expectSpectrum(&.{ 0, 2, 4, 4 }, sp.values, 1e-12);
    }
    {
        // Below every vertex: empty.
        var sp = try spectrum(allocator, &simplices, 0, -1.0);
        defer sp.deinit(allocator);
        try testing.expectEqual(@as(usize, 0), sp.values.len);
    }
}

test "L1 of a filled triangle is 3 I" {
    const allocator = testing.allocator;
    const simplices = [_]Simplex{
        sx(&.{0}, 0),         sx(&.{1}, 0),      sx(&.{2}, 0),
        sx(&.{ 0, 1 }, 1),    sx(&.{ 0, 2 }, 1), sx(&.{ 1, 2 }, 1),
        sx(&.{ 0, 1, 2 }, 2),
    };
    var hollow = try spectrum(allocator, &simplices, 1, 1.0);
    defer hollow.deinit(allocator);
    try expectSpectrum(&.{ 0, 3, 3 }, hollow.values, 1e-12);
    var filled = try spectrum(allocator, &simplices, 1, 2.0);
    defer filled.deinit(allocator);
    try expectSpectrum(&.{ 3, 3, 3 }, filled.values, 1e-12);
    var l2 = try spectrum(allocator, &simplices, 2, 2.0);
    defer l2.deinit(allocator);
    try expectSpectrum(&.{3}, l2.values, 1e-12);
    // The loop born at 1 dies at 2.
    var p = try persistentSpectrum(allocator, &simplices, 1, 1.0, 2.0);
    defer p.deinit(allocator);
    try testing.expectEqual(@as(u32, 0), summarize(p.values, default_zero_tol).zeros);

    try testing.expectError(error.InvalidLevels, persistentSpectrum(allocator, &simplices, 1, 2.0, 1.0));
    try testing.expectError(error.InvalidDimension, spectrum(allocator, &simplices, 3, 2.0));
    const broken = [_]Simplex{ sx(&.{0}, 0), sx(&.{ 0, 1 }, 1) };
    try testing.expectError(error.MissingFace, spectrum(allocator, &broken, 0, 1.0));
}

test "summarize" {
    const s = summarize(&.{ -1e-14, 0.0, 1e-13, 1.0, 2.0, 4.0, 5.0 }, default_zero_tol);
    try testing.expectEqual(@as(u32, 3), s.zeros);
    try testing.expectEqual(@as(u32, 4), s.nonzero);
    try testing.expectEqual(@as(f64, 1.0), s.min);
    try testing.expectEqual(@as(f64, 5.0), s.max);
    try testing.expectEqual(@as(f64, 3.0), s.mean);
    try testing.expectEqual(@as(f64, 3.0), s.median);
    try testing.expectEqual(@as(f64, 46.0), s.sum_squares);
    try testing.expectApproxEqAbs(@sqrt(2.5), s.std, 1e-15);
    const odd = summarize(&.{ 0.0, 1.0, 2.0, 10.0 }, default_zero_tol);
    try testing.expectEqual(@as(f64, 2.0), odd.median);
    const none = summarize(&.{ 0.0, 0.0 }, default_zero_tol);
    try testing.expectEqual(Summary{ .zeros = 2 }, none);
    try testing.expectEqual(Summary{}, summarize(&.{}, default_zero_tol));
}

const Complex = struct {
    filtration: alpha_mod.Filtration,
    homology: persistence.Result,

    fn deinit(self: *Complex) void {
        self.filtration.deinit(testing.allocator);
        self.homology.deinit(testing.allocator);
    }
};

fn randomComplex(seed: u64, n: usize) !Complex {
    const allocator = testing.allocator;
    var rng = Rng{ .state = seed };
    const pts = try allocator.alloc(regular.Vec3, n);
    defer allocator.free(pts);
    const ws = try allocator.alloc(f64, n);
    defer allocator.free(ws);
    for (pts, ws) |*p, *w| {
        p.* = .{ rng.next() * 8.0, rng.next() * 8.0, rng.next() * 8.0 };
        const r = 1.0 + rng.next() * 0.8;
        w.* = r * r;
    }
    var tri = try regular.triangulate(allocator, pts, ws, .{});
    defer tri.deinit(allocator);
    var f = try alpha_mod.build(allocator, pts, ws, tri.tets);
    errdefer f.deinit(allocator);
    const h = try persistence.compute(allocator, f.simplices);
    return .{ .filtration = f, .homology = h };
}

/// Levels between consecutive distinct pair values, plus both ends.
fn testLevels(allocator: Allocator, pairs: []const persistence.Pair) ![]f64 {
    var vals: std.ArrayList(f64) = .empty;
    defer vals.deinit(allocator);
    for (pairs) |p| {
        if (p.birth == p.death) continue;
        try vals.append(allocator, p.birth);
        if (!p.isEssential()) try vals.append(allocator, p.death);
    }
    std.sort.pdq(f64, vals.items, {}, std.sort.asc(f64));
    var out: std.ArrayList(f64) = .empty;
    errdefer out.deinit(allocator);
    try out.append(allocator, vals.items[0] - 1.0);
    for (vals.items, 0..) |x, i| {
        try out.append(allocator, x);
        if (i + 1 < vals.items.len and vals.items[i + 1] > x) try out.append(allocator, 0.5 * (x + vals.items[i + 1]));
    }
    try out.append(allocator, vals.items[vals.items.len - 1] + 1.0);
    return out.toOwnedSlice(allocator);
}

fn persistentBetti(pairs: []const persistence.Pair, k: u8, a: f64, b: f64) u32 {
    var n: u32 = 0;
    for (pairs) |p| {
        if (p.dim == k and p.birth <= a and (p.isEssential() or p.death > b)) n += 1;
    }
    return n;
}

test "random balls: kernel dimension of L_k equals the Betti number" {
    const allocator = testing.allocator;
    for ([_]u64{ 11, 12 }) |seed| {
        var cx = try randomComplex(seed, 30);
        defer cx.deinit();
        const levels = try testLevels(allocator, cx.homology.pairs);
        defer allocator.free(levels);
        var checked_loops = false;
        for (levels, 0..) |level, li| {
            // Every third level keeps the Debug-mode test fast.
            if (li % 3 != 0) continue;
            const b = persistence.betti(cx.homology.pairs, level);
            for (0..3) |k| {
                var sp = try spectrum(allocator, cx.filtration.simplices, @intCast(k), level);
                defer sp.deinit(allocator);
                try testing.expectEqual(b[k], summarize(sp.values, default_zero_tol).zeros);
                if (k > 0 and b[k] > 0) checked_loops = true;
            }
        }
        try testing.expect(checked_loops);
    }
}

/// Persistent up term from its definition: `B P B^T` with `B` the rows of
/// `B_{k+1}(K_b)` on the k-simplices of `K_a` and `P` the orthogonal
/// projection onto the (k+1)-chains whose boundary has no other k-simplices.
fn referencePersistent(allocator: Allocator, simplices: []const Simplex, k: u8, a: f64, b: f64) ![]f64 {
    var ka: std.ArrayList(u32) = .empty;
    defer ka.deinit(allocator);
    var kd: std.ArrayList(u32) = .empty;
    defer kd.deinit(allocator);
    var up: std.ArrayList(u32) = .empty;
    defer up.deinit(allocator);
    for (simplices, 0..) |s, i| {
        if (s.dim == k and s.value <= a) try ka.append(allocator, @intCast(i));
        if (s.dim == k and s.value > a and s.value <= b) try kd.append(allocator, @intCast(i));
        if (s.dim == k + 1 and s.value <= b) try up.append(allocator, @intCast(i));
    }
    const na = ka.items.len;
    const nd = kd.items.len;
    const nu = up.items.len;
    // Dense boundary rows for K_a (ba) and K_b \ K_a (bd).
    const ba = try allocator.alloc(f64, na * nu);
    defer allocator.free(ba);
    const bd = try allocator.alloc(f64, nd * nu);
    defer allocator.free(bd);
    @memset(ba, 0.0);
    @memset(bd, 0.0);
    for (up.items, 0..) |ui, c| {
        const s = simplices[ui];
        for (0..@as(usize, k) + 2) |skip| {
            const key = faceKey(s, skip);
            for (ka.items, 0..) |si, r| {
                if (std.mem.eql(u32, &keyOf(simplices[si]), &key)) ba[r * nu + c] = faceSign(skip);
            }
            for (kd.items, 0..) |si, r| {
                if (std.mem.eql(u32, &keyOf(simplices[si]), &key)) bd[r * nu + c] = faceSign(skip);
            }
        }
    }
    // Orthonormalize the rows of bd (Gram-Schmidt, twice for stability).
    var rank: usize = 0;
    for (0..nd) |r| {
        const row = bd[r * nu ..][0..nu];
        for (0..2) |_| {
            for (0..rank) |q| {
                const basis = bd[q * nu ..][0..nu];
                axpy(-dot(row, basis), basis, row);
            }
        }
        const norm = @sqrt(dot(row, row));
        if (norm < 1e-9) continue;
        for (row) |*x| x.* /= norm;
        if (rank != r) @memcpy(bd[rank * nu ..][0..nu], row);
        rank += 1;
    }
    // Project the rows of ba onto the complement of that row space.
    for (0..na) |r| {
        const row = ba[r * nu ..][0..nu];
        for (0..rank) |q| {
            const basis = bd[q * nu ..][0..nu];
            axpy(-dot(row, basis), basis, row);
        }
    }
    const out = try allocator.alloc(f64, na * na);
    for (0..na) |i| {
        for (0..na) |j| out[i * na + j] = dot(ba[i * nu ..][0..nu], ba[j * nu ..][0..nu]);
    }
    if (k > 0) try addDown(allocator, out, na, simplices, ka.items);
    return out;
}

test "random balls: persistent Laplacian kernel and definition" {
    const allocator = testing.allocator;
    // (a, b) with a positive persistent Betti number in some dimension k
    // (seen[k]) and a < b, and cases where it differs from b_k(a).
    var seen: [3]u32 = @splat(0);
    var nontrivial: u32 = 0;
    for ([_]u64{22}) |seed| {
        var cx = try randomComplex(seed, 30);
        defer cx.deinit();
        const pairs = cx.homology.pairs;
        const simplices = cx.filtration.simplices;

        // Levels around the lifetimes of H1 and H2 classes, plus a sparse
        // grid of (a, b) over all levels.
        // `k == 3` stands for every dimension.
        const Case = struct { a: f64, b: f64, k: u8 = 3 };
        var cases: std.ArrayList(Case) = .empty;
        defer cases.deinit(allocator);
        for (pairs) |p| {
            if (p.dim == 0 or p.isEssential() or p.death <= p.birth) continue;
            const len = p.death - p.birth;
            try cases.append(allocator, .{ .a = p.birth, .b = p.birth + 0.5 * len, .k = p.dim });
            try cases.append(allocator, .{ .a = p.birth, .b = p.death, .k = p.dim });
            try cases.append(allocator, .{ .a = p.birth + 0.5 * len, .b = p.death + 1.0, .k = p.dim });
        }
        const levels = try testLevels(allocator, pairs);
        defer allocator.free(levels);
        var i: usize = 0;
        while (i < levels.len) : (i += 11) {
            var j = i;
            while (j < levels.len) : (j += 13) try cases.append(allocator, .{ .a = levels[i], .b = levels[j] });
        }

        for (cases.items, 0..) |c, ci| {
            const a = c.a;
            const b = c.b;
            for (0..3) |kk| {
                const k: u8 = @intCast(kk);
                if (c.k != 3 and c.k != k) continue;
                var sp = try persistentSpectrum(allocator, simplices, k, a, b);
                defer sp.deinit(allocator);
                const expected = persistentBetti(pairs, k, a, b);
                try testing.expectEqual(expected, summarize(sp.values, default_zero_tol).zeros);
                if (a < b and expected > 0) seen[k] += 1;
                if (expected != persistence.betti(pairs, a)[k]) nontrivial += 1;

                // Same spectrum as the matrix built from the definition.
                if (ci % 2 == 0) {
                    const ref = try referencePersistent(allocator, simplices, k, a, b);
                    defer allocator.free(ref);
                    const ev = try symmetricEigenvalues(allocator, ref, sp.values.len);
                    defer allocator.free(ev);
                    try expectSpectrum(ev, sp.values, 1e-9);
                }

                // L^{a,a} = L(a), computed without the Schur complement.
                if (a == b) {
                    var plain = try spectrum(allocator, simplices, k, a);
                    defer plain.deinit(allocator);
                    try expectSpectrum(plain.values, sp.values, 1e-12);
                }
            }
        }
    }
    for (seen) |x| try testing.expect(x > 0);
    try testing.expect(nontrivial > 0);
}
