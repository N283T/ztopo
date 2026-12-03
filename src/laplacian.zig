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
//!
//! `sparseSummary` covers `L_k(a)` at any size: it keeps `L_k` as a sparse
//! matrix and returns only what is exact or reliable from it (the moments
//! from its trace and Frobenius norm, the largest and the smallest non-zero
//! eigenvalue by Lanczos, the latter also from `smallestNonzero`), taking
//! the Betti number from the caller.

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
    /// `max_dimension` or `max_working_dimension` (for `sparseSummary`:
    /// 2^31 k-simplices).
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
    /// NaN from `sparseSummary` (when `nonzero > 0`): not computed.
    min: f64 = 0.0,
    max: f64 = 0.0,
    mean: f64 = 0.0,
    /// Population standard deviation.
    std: f64 = 0.0,
    /// Middle value, or the mean of the two middle values. NaN from
    /// `sparseSummary` (when `nonzero > 0`): not computed.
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

// ===== Sparse summary =====

pub const SparseError = Error || error{
    /// `zeros` exceeds the number of k-simplices at the level.
    InvalidZeros,
};

/// `summarize(spectrum(...).values, default_zero_tol)` without the dense
/// solver and with no size limit other than memory (`O(nnz(L_k))` plus a
/// Krylov basis of `lanczos_basis` vectors).
///
/// `zeros` is the Betti number `b_k` of `K_level`, which by the Hodge theorem
/// is the kernel dimension of `L_k(level)` (for example from
/// `persistence.betti`); `nonzero` is the number of k-simplices minus
/// `zeros`.
///
/// - `mean`, `std` (population) and `sum_squares` are exact: they follow
///   from `trace(L)` and `||L||_F^2`, which are integers, since the zero
///   eigenvalues add nothing to either.
/// - `max` is the largest eigenvalue from thick-restart Lanczos with full
///   reorthogonalisation, to a residual of `lanczos_tol` relative to it;
///   `error.NoConvergence` if that is not reached.
/// - `min` is the smallest non-zero eigenvalue (see `smallestNonzero`), or
///   NaN if that does not converge within `SparseOptions.min_max_products`
///   products with the matrix (or is not asked for). Its checks of `zeros`
///   apply: `error.InvalidZeros` if they fail.
/// - `median` is NaN: it would need the middle of the spectrum, which
///   Lanczos does not give at this scale.
///
/// With no k-simplices, or `nonzero == 0`, the result is the one of
/// `summarize` (`Summary{ .zeros = zeros }`).
pub fn sparseSummary(allocator: Allocator, simplices: []const Simplex, k: u8, level: f64, zeros: usize) SparseError!Summary {
    return sparseSummaryWith(allocator, simplices, k, level, zeros, .{});
}

pub const SparseOptions = struct {
    /// Compute `min`; it usually costs far more than the rest of the
    /// summary (hundreds to thousands of products with `L_k` instead of
    /// tens). When false, `min` is NaN.
    min: bool = true,
    /// Products with `L_k` allowed for `min` before it gives up (NaN).
    min_max_products: usize = min_lanczos_max_products,
};

/// `sparseSummary` with options.
pub fn sparseSummaryWith(
    allocator: Allocator,
    simplices: []const Simplex,
    k: u8,
    level: f64,
    zeros: usize,
    options: SparseOptions,
) SparseError!Summary {
    var m = try sparseHodge(allocator, simplices, k, level);
    defer m.deinit(allocator);
    if (zeros > m.n) return error.InvalidZeros;
    const nonzero = m.n - zeros;
    if (nonzero == 0) return .{ .zeros = @intCast(zeros) };

    var trace: u64 = 0;
    var frob: u64 = 0;
    for (m.diag) |d| {
        trace += d;
        frob += @as(u64, d) * d;
    }
    for (m.vals) |x| frob += @as(u64, @intCast(@as(i32, x) * x));
    // sum over the nonzero eigenvalues of (x - mean)^2, times nonzero, in
    // integers: dense rounding would otherwise cancel badly for clustered
    // spectra. A wrong `zeros` can make it negative.
    const nz: i128 = @intCast(nonzero);
    const spread = @max(nz * @as(i128, frob) - @as(i128, trace) * @as(i128, trace), 0);
    const nzf: f64 = @floatFromInt(nonzero);
    const max = try largestEigenvalue(allocator, m);
    const min = if (!options.min) std.math.nan(f64) else smallestNonzeroEigenvalue(allocator, m, k, zeros, max, options.min_max_products) catch |err| switch (err) {
        error.NoConvergence => std.math.nan(f64),
        else => |e| return e,
    };

    return .{
        .zeros = @intCast(zeros),
        .nonzero = @intCast(nonzero),
        .min = min,
        .max = max,
        .mean = @as(f64, @floatFromInt(trace)) / nzf,
        .std = @sqrt(@as(f64, @floatFromInt(spread))) / nzf,
        .median = std.math.nan(f64),
        .sum_squares = @floatFromInt(frob),
    };
}

/// Smallest non-zero eigenvalue of `L_k(level)`, the spectral gap above the
/// harmonic forms; null when every eigenvalue is zero (or there are no
/// k-simplices). `zeros` is the Betti number `b_k` of `K_level`, as for
/// `sparseSummary`.
///
/// "Non-zero" means above `default_zero_tol * max(1, lambda_max)`, as in
/// `summarize`. The value comes from thick-restart Lanczos on `L_k` itself
/// with a start vector in its range, and is the Rayleigh quotient of a
/// vector whose residual `||L u - theta u||` is at most `min_lanczos_tol`
/// times theta plus `min_lanczos_floor` times lambda_max, checked with an
/// explicit product: there is an eigenvalue within that distance, and
/// theta is no smaller than the smallest non-zero eigenvalue up to
/// rounding. See `smallestNonzeroEigenvalue` for how the kernel is kept out
/// and for what is not certified.
///
/// Errors: `error.NoConvergence` when the residual is not reached within
/// `min_lanczos_max_products` products; `error.InvalidZeros` when `zeros`
/// exceeds the number of k-simplices or contradicts the matrix (for
/// `k = 0` it must equal the number of connected components; for any `k`,
/// more than `zeros` Ritz values at or below the zero threshold prove that
/// many eigenvalues there).
pub fn smallestNonzero(allocator: Allocator, simplices: []const Simplex, k: u8, level: f64, zeros: usize) SparseError!?f64 {
    var m = try sparseHodge(allocator, simplices, k, level);
    defer m.deinit(allocator);
    if (zeros > m.n) return error.InvalidZeros;
    if (zeros == m.n) return null;
    const max = try largestEigenvalue(allocator, m);
    return try smallestNonzeroEigenvalue(allocator, m, k, zeros, max, min_lanczos_max_products);
}

/// Symmetric sparse matrix with small integer entries (a Hodge Laplacian):
/// the diagonal, and the off-diagonal non-zeros of each row in CSR form with
/// ascending columns.
const Sparse = struct {
    n: usize,
    diag: []u32,
    row_start: []usize,
    cols: []u32,
    vals: []i8,

    fn deinit(self: *Sparse, allocator: Allocator) void {
        allocator.free(self.diag);
        allocator.free(self.row_start);
        allocator.free(self.cols);
        allocator.free(self.vals);
        self.* = undefined;
    }

    /// `y = A x`
    fn multiply(self: Sparse, x: []const f64, y: []f64) void {
        for (y, 0..) |*yi, i| {
            var acc = @as(f64, @floatFromInt(self.diag[i])) * x[i];
            for (self.row_start[i]..self.row_start[i + 1]) |p| {
                acc += @as(f64, @floatFromInt(self.vals[p])) * x[self.cols[p]];
            }
            yi.* = acc;
        }
    }

    /// Gershgorin bound on the spectral radius.
    fn gershgorin(self: Sparse) f64 {
        var bound: u64 = 0;
        for (0..self.n) |i| {
            var r: u64 = self.diag[i];
            for (self.vals[self.row_start[i]..self.row_start[i + 1]]) |x| r += @abs(x);
            bound = @max(bound, r);
        }
        return @floatFromInt(bound);
    }
};

/// `L_k(level)` as a `Sparse` matrix, rows in the order of `hodgeMatrix`.
///
/// Every (k+1)-simplex and every shared (k-1)-face contributes `+-1` to a
/// pair of k-simplices; the contributions are first scattered into per-row
/// buckets sized by a counting pass, then each row is sorted and merged in
/// place. Signs are packed into the low bit of the column so a bucket is one
/// `u32` slice. Up and down terms of two k-simplices on a common
/// (k+1)-simplex cancel, so merged zeros are dropped.
fn sparseHodge(allocator: Allocator, simplices: []const Simplex, k: u8, level: f64) Error!Sparse {
    if (k > 2) return error.InvalidDimension;
    if (std.math.isNan(level)) return error.InvalidLevels;
    const nf: usize = @as(usize, k) + 2;

    var index: std.AutoHashMapUnmanaged([4]u32, u32) = .empty;
    defer index.deinit(allocator);
    var n_up: usize = 0;
    for (simplices) |s| {
        if (s.value > level) continue;
        if (s.dim == k) {
            const local: u32 = @intCast(index.count());
            // The sign bit packing needs the top bit of every column free.
            if (local >= 1 << 31) return error.TooLarge;
            try index.put(allocator, keyOf(s), local);
        } else if (s.dim == k + 1) {
            n_up += 1;
        }
    }
    const n: usize = index.count();

    // B_{k+1}: the local indices of the faces of each (k+1)-simplex, face
    // `i` (omitting vertex `i`) with sign (-1)^i.
    const up = try allocator.alloc(u32, n_up * nf);
    defer allocator.free(up);
    {
        var c: usize = 0;
        for (simplices) |s| {
            if (s.dim != k + 1 or s.value > level) continue;
            for (0..nf) |skip| {
                up[c * nf + skip] = index.get(faceKey(s, skip)) orelse return error.MissingFace;
            }
            c += 1;
        }
    }

    // B_k, grouped by (k-1)-face: `members[group_start[f]..group_start[f+1]]`
    // are the k-simplices on face `f`, packed as `local << 1 | (skip & 1)`.
    // Faces are matched by key, as in `addDown`.
    var group_start: []usize = &.{};
    defer allocator.free(group_start);
    var members: []u32 = &.{};
    defer allocator.free(members);
    if (k > 0) {
        const nd: usize = k;
        const face_of = try allocator.alloc(u32, n * (nd + 1));
        defer allocator.free(face_of);
        var faces: std.AutoHashMapUnmanaged([4]u32, u32) = .empty;
        defer faces.deinit(allocator);
        for (simplices) |s| {
            if (s.dim != k or s.value > level) continue;
            const local = index.get(keyOf(s)).?;
            for (0..nd + 1) |skip| {
                const gop = try faces.getOrPut(allocator, faceKey(s, skip));
                if (!gop.found_existing) gop.value_ptr.* = @intCast(faces.count() - 1);
                face_of[local * (nd + 1) + skip] = gop.value_ptr.*;
            }
        }
        const n_faces: usize = faces.count();
        group_start = try allocator.alloc(usize, n_faces + 1);
        @memset(group_start, 0);
        for (face_of) |f| group_start[f + 1] += 1;
        for (1..n_faces + 1) |f| group_start[f] += group_start[f - 1];
        members = try allocator.alloc(u32, face_of.len);
        const cursor = try allocator.alloc(usize, n_faces);
        defer allocator.free(cursor);
        @memcpy(cursor, group_start[0..n_faces]);
        for (face_of, 0..) |f, e| {
            const local: u32 = @intCast(e / (nd + 1));
            const skip: u32 = @intCast(e % (nd + 1));
            members[cursor[f]] = local << 1 | (skip & 1);
            cursor[f] += 1;
        }
    }

    const diag = try allocator.alloc(u32, n);
    errdefer allocator.free(diag);
    @memset(diag, if (k > 0) @as(u32, k) + 1 else 0);
    const row_start = try allocator.alloc(usize, n + 1);
    errdefer allocator.free(row_start);
    @memset(row_start, 0);
    for (0..n_up) |c| {
        for (up[c * nf ..][0..nf]) |f| {
            diag[f] += 1;
            row_start[f + 1] += nf - 1;
        }
    }
    if (k > 0) {
        for (0..group_start.len - 1) |f| {
            const g = members[group_start[f]..group_start[f + 1]];
            for (g) |x| row_start[(x >> 1) + 1] += g.len - 1;
        }
    }
    for (1..n + 1) |i| row_start[i] += row_start[i - 1];

    var cols = try allocator.alloc(u32, row_start[n]);
    errdefer allocator.free(cols);
    const cursor = try allocator.alloc(usize, n);
    defer allocator.free(cursor);
    @memcpy(cursor, row_start[0..n]);
    // Entry `col << 1 | 1` is +1, `col << 1` is -1.
    for (0..n_up) |c| {
        const fs = up[c * nf ..][0..nf];
        for (fs, 0..) |fi, i| {
            for (fs, 0..) |fj, j| {
                if (i == j) continue;
                cols[cursor[fi]] = fj << 1 | @intFromBool((i + j) % 2 == 0);
                cursor[fi] += 1;
            }
        }
    }
    if (k > 0) {
        for (0..group_start.len - 1) |f| {
            const g = members[group_start[f]..group_start[f + 1]];
            for (g) |x| {
                for (g) |y| {
                    if (x == y) continue;
                    const row = x >> 1;
                    cols[cursor[row]] = (y >> 1) << 1 | @intFromBool((x ^ y) & 1 == 0);
                    cursor[row] += 1;
                }
            }
        }
    }

    // Sort and merge each row, compacting towards the front.
    var vals = try allocator.alloc(i8, cols.len);
    errdefer allocator.free(vals);
    var out: usize = 0;
    for (0..n) |i| {
        const row = cols[row_start[i]..row_start[i + 1]];
        row_start[i] = out;
        std.sort.pdq(u32, row, {}, std.sort.asc(u32));
        var p: usize = 0;
        while (p < row.len) {
            const col = row[p] >> 1;
            var sum: i8 = 0;
            while (p < row.len and row[p] >> 1 == col) : (p += 1) {
                sum += if (row[p] & 1 == 1) 1 else -1;
            }
            if (sum == 0) continue;
            cols[out] = col;
            vals[out] = sum;
            out += 1;
        }
    }
    row_start[n] = out;
    cols = try allocator.realloc(cols, out);
    vals = try allocator.realloc(vals, out);
    return .{ .n = n, .diag = diag, .row_start = row_start, .cols = cols, .vals = vals };
}

/// Krylov basis size of `largestEigenvalue`: the basis takes
/// `(lanczos_basis + 1) * n` doubles.
pub const lanczos_basis: usize = 40;
/// Ritz vectors kept at a thick restart.
pub const lanczos_keep: usize = 12;
/// Restarts before `error.NoConvergence`; each one costs
/// `lanczos_basis - lanczos_keep` products with the matrix.
pub const lanczos_max_restarts: usize = 500;
/// Residual `||A u - theta u||` of the largest Ritz pair, relative to theta,
/// at which it is accepted. The eigenvalue error is about its square times
/// theta over the gap to the next eigenvalue.
pub const lanczos_tol: f64 = 1e-10;

/// Largest eigenvalue of the positive semidefinite `a` by thick-restart
/// Lanczos (Wu and Simon 2000) with full reorthogonalisation.
///
/// The projected matrix `H = V^T A V` is kept dense and filled from the
/// Gram-Schmidt coefficients, so the arrowhead left by a restart needs no
/// special handling. The start vector is a fixed pseudo-random one, so the
/// result is deterministic; a structured start such as all ones could lie in
/// the kernel.
fn largestEigenvalue(allocator: Allocator, a: Sparse) (Allocator.Error || error{NoConvergence})!f64 {
    const n = a.n;
    if (n == 0) return 0.0;
    const m: usize = @min(lanczos_basis, n);
    const keep: usize = @min(lanczos_keep, m - 1);

    const basis = try allocator.alloc(f64, (m + 1) * n);
    defer allocator.free(basis);
    const w = try allocator.alloc(f64, n);
    defer allocator.free(w);
    const h = try allocator.alloc(f64, m * m);
    defer allocator.free(h);
    const t = try allocator.alloc(f64, m * m);
    defer allocator.free(t);
    const y = try allocator.alloc(f64, m * m);
    defer allocator.free(y);
    var coef: [lanczos_basis]f64 = undefined;
    var order: [lanczos_basis]usize = undefined;
    var ritz: [lanczos_basis]f64 = undefined;

    const v0 = basis[0..n];
    var state: u64 = 0x9e3779b97f4a7c15;
    for (v0) |*x| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        x.* = @as(f64, @floatFromInt(state >> 11)) / @as(f64, 1 << 53) - 0.5;
    }
    scaleBy(1.0 / @sqrt(dot(v0, v0)), v0);

    // An invariant subspace is reached when the new direction is rounding
    // noise relative to the matrix.
    const breakdown = 1e-12 * a.gershgorin();
    @memset(h, 0.0);
    var j: usize = 0;
    var restarts: usize = 0;
    while (true) {
        a.multiply(basis[j * n ..][0..n], w);
        @memset(coef[0 .. j + 1], 0.0);
        for (0..2) |_| {
            for (0..j + 1) |i| {
                const v = basis[i * n ..][0..n];
                const c = dot(w, v);
                axpy(-c, v, w);
                coef[i] += c;
            }
        }
        for (0..j + 1) |i| {
            h[i * m + j] = coef[i];
            h[j * m + i] = coef[i];
        }
        const beta = @sqrt(dot(w, w));
        j += 1;
        const invariant = beta <= breakdown;

        if (j == m or invariant) {
            for (0..j) |r| @memcpy(t[r * j ..][0..j], h[r * m ..][0..j]);
            try jacobiEigen(t[0 .. j * j], y[0 .. j * j], j);
            for (0..j) |i| {
                ritz[i] = t[i * j + i];
                order[i] = i;
            }
            std.sort.pdq(usize, order[0..j], @as([]const f64, ritz[0..j]), struct {
                fn desc(r: []const f64, p: usize, q: usize) bool {
                    return r[p] > r[q];
                }
            }.desc);
            const top = ritz[order[0]];
            if (invariant or j == n) return top;
            const residual = beta * @abs(y[(j - 1) * j + order[0]]);
            if (residual <= lanczos_tol * @abs(top)) return top;
            if (restarts == lanczos_max_restarts) return error.NoConvergence;
            restarts += 1;

            // Basis <- the leading Ritz vectors, then the residual
            // direction; one coordinate at a time, so in place.
            for (0..n) |r| {
                var row: [lanczos_basis]f64 = undefined;
                for (0..keep) |i| {
                    var s: f64 = 0.0;
                    for (0..j) |l| s += basis[l * n + r] * y[l * j + order[i]];
                    row[i] = s;
                }
                for (0..keep) |i| basis[i * n + r] = row[i];
            }
            const next = basis[keep * n ..][0..n];
            @memcpy(next, w);
            scaleBy(1.0 / beta, next);
            @memset(h, 0.0);
            for (0..keep) |i| {
                h[i * m + i] = ritz[order[i]];
                const c = beta * y[(j - 1) * j + order[i]];
                h[i * m + keep] = c;
                h[keep * m + i] = c;
            }
            j = keep;
            continue;
        }
        const next = basis[j * n ..][0..n];
        @memcpy(next, w);
        scaleBy(1.0 / beta, next);
    }
}

/// Krylov basis size of `smallestNonzeroEigenvalue`: the basis takes
/// `(min_lanczos_basis + 1) * n` doubles.
pub const min_lanczos_basis: usize = 64;
/// Ritz vectors above the zero threshold kept at a thick restart (those at
/// or below it are kept as well).
pub const min_lanczos_keep: usize = 24;
/// Products with the matrix before `error.NoConvergence`.
pub const min_lanczos_max_products: usize = 100_000;
/// Residual `||A u - theta u||` of the smallest non-zero Ritz pair, relative
/// to theta, at which it is accepted (checked with an explicit product),
/// plus `min_lanczos_floor * lambda_max`: a computed residual does not go
/// much below `1e-15 * lambda_max`, the accuracy of any double precision
/// eigensolver (the dense one included) for small eigenvalues. The error
/// of the result is at most that residual, and in practice about its
/// square over the gap to the next eigenvalue.
pub const min_lanczos_tol: f64 = 1e-9;
/// See `min_lanczos_tol`: 64 times the machine epsilon.
pub const min_lanczos_floor: f64 = 64.0 * std.math.floatEps(f64);

/// Connected components of the graph of a graph Laplacian (`k = 0`), whose
/// indicator vectors span its kernel.
const Components = struct {
    label: []u32,
    size: []f64,
    sum: []f64,

    fn init(allocator: Allocator, a: Sparse) Allocator.Error!Components {
        const parent = try allocator.alloc(u32, a.n);
        defer allocator.free(parent);
        for (parent, 0..) |*p, i| p.* = @intCast(i);
        const uf: UnionFind = .{ .parent = parent };
        for (0..a.n) |i| {
            for (a.cols[a.row_start[i]..a.row_start[i + 1]]) |j| uf.unite(@intCast(i), j);
        }
        const label = try allocator.alloc(u32, a.n);
        errdefer allocator.free(label);
        // Roots are the smallest member, so they come first in their
        // component and labels can be assigned in one pass.
        var count: u32 = 0;
        for (0..a.n) |i| {
            const r = uf.find(@intCast(i));
            if (r == i) {
                label[i] = count;
                count += 1;
            } else {
                label[i] = label[r];
            }
        }
        const size = try allocator.alloc(f64, count);
        errdefer allocator.free(size);
        @memset(size, 0.0);
        for (label) |c| size[c] += 1.0;
        const sum = try allocator.alloc(f64, count);
        return .{ .label = label, .size = size, .sum = sum };
    }

    fn deinit(self: *Components, allocator: Allocator) void {
        allocator.free(self.label);
        allocator.free(self.size);
        allocator.free(self.sum);
        self.* = undefined;
    }

    /// Orthogonal projection of `v` onto the complement of the kernel:
    /// subtract the mean over each component.
    fn project(self: Components, v: []f64) void {
        @memset(self.sum, 0.0);
        for (v, self.label) |x, c| self.sum[c] += x;
        for (self.sum, self.size) |*s, z| s.* /= z;
        for (v, self.label) |*x, c| x.* -= self.sum[c];
    }
};

/// Smallest eigenvalue above `default_zero_tol * max(1, lambda_max)` of the
/// Hodge Laplacian `a`, whose kernel has dimension `zeros < a.n`, by
/// thick-restart Lanczos with full reorthogonalisation.
///
/// The kernel is kept out of the Krylov space rather than computed:
///
/// - For `k = 0` it is spanned by the indicator vectors of the connected
///   components, which are projected out of the start vector and of every
///   product, so it never enters. Their number must equal `zeros`.
/// - For `k > 0` the harmonic forms are not known explicitly. The start
///   vector `A r` (random `r`) lies in the range of `A`, which `A` maps to
///   itself, so in exact arithmetic so does the whole Krylov space. Rounding
///   adds kernel components of relative size about 1e-16 per step, and
///   Lanczos amplifies them (0 lies below the rest of the spectrum), so over
///   long runs kernel directions do enter the basis. Rayleigh-Ritz then
///   shows them as Ritz values at or below the zero threshold; they are
///   skipped when picking the target and kept through restarts, so later
///   vectors stay orthogonal to them. By Cauchy interlacing, `p` Ritz values
///   at or below the threshold prove `p` eigenvalues there, so `p > zeros`
///   is `error.InvalidZeros`.
///
/// The target Ritz pair is accepted when its estimated residual meets
/// `min_lanczos_tol` (plus the rounding floor), and then only if the
/// residual of the explicitly formed Ritz vector `u` does too; the result
/// is the Rayleigh quotient of `u`. A small residual also bounds the kernel
/// content of `u` (the kernel part contributes `theta` times its norm to
/// the residual), so theta is an upper bound on the smallest non-zero
/// eigenvalue up to rounding.
///
/// Not certified: that no non-zero eigenvalue lies below the accepted one.
/// Lanczos finds the bottom of the spectrum first unless the start vector
/// is (numerically) orthogonal to its eigenvectors; the start vector is
/// pseudo-random, so this would be a coincidence. A multiple eigenvalue is
/// found once, which does not affect the value.
fn smallestNonzeroEigenvalue(
    allocator: Allocator,
    a: Sparse,
    k: u8,
    zeros: usize,
    lambda_max: f64,
    max_products: usize,
) (Allocator.Error || error{ NoConvergence, InvalidZeros })!f64 {
    const n = a.n;
    std.debug.assert(zeros < n);
    const cut = default_zero_tol * @max(lambda_max, 1.0);
    const floor = min_lanczos_floor * lambda_max;

    var comps: ?Components = null;
    defer if (comps) |*c| c.deinit(allocator);
    if (k == 0) {
        comps = try Components.init(allocator, a);
        if (comps.?.size.len != zeros) return error.InvalidZeros;
    }

    const m: usize = @min(min_lanczos_basis, n);
    const basis = try allocator.alloc(f64, (m + 1) * n);
    defer allocator.free(basis);
    const w = try allocator.alloc(f64, n);
    defer allocator.free(w);
    const u = try allocator.alloc(f64, n);
    defer allocator.free(u);
    const au = try allocator.alloc(f64, n);
    defer allocator.free(au);
    const h = try allocator.alloc(f64, m * m);
    defer allocator.free(h);
    const t = try allocator.alloc(f64, m * m);
    defer allocator.free(t);
    const y = try allocator.alloc(f64, m * m);
    defer allocator.free(y);
    var coef: [min_lanczos_basis]f64 = undefined;
    var order: [min_lanczos_basis]usize = undefined;
    var ritz: [min_lanczos_basis]f64 = undefined;

    // Start vector: pseudo-random, then moved into the range of `a`.
    const v0 = basis[0..n];
    var state: u64 = 0x2545f4914f6cdd1d;
    for (u) |*x| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        x.* = @as(f64, @floatFromInt(state >> 11)) / @as(f64, 1 << 53) - 0.5;
    }
    if (comps) |c| {
        @memcpy(v0, u);
        c.project(v0);
    } else {
        a.multiply(u, v0);
    }
    const norm0 = @sqrt(dot(v0, v0));
    // Only a zero matrix maps a random vector to zero, and then every
    // eigenvalue is zero.
    if (norm0 == 0.0) return error.InvalidZeros;
    scaleBy(1.0 / norm0, v0);

    const breakdown = 1e-12 * a.gershgorin();
    @memset(h, 0.0);
    var j: usize = 0;
    var products: usize = 0;
    // Index of the first vector after the kept Ritz vectors.
    var restarted: usize = 0;
    while (true) {
        a.multiply(basis[j * n ..][0..n], w);
        products += 1;
        // The three-term recurrence (after a restart: the arrowhead row of
        // `h`) names the vectors `w` has large components on; they go
        // first. Then full Gram-Schmidt against the basis, repeated while
        // it still cancels much of `w` (Daniel, Gragg, Kaufman, Stewart
        // 1976); usually one pass only removes rounding.
        @memset(coef[0 .. j + 1], 0.0);
        for ((if (j > restarted) j - 1 else 0)..j + 1) |i| {
            const v = basis[i * n ..][0..n];
            const c = dot(w, v);
            axpy(-c, v, w);
            coef[i] += c;
        }
        var before = @sqrt(dot(w, w));
        var beta: f64 = 0.0;
        for (0..3) |_| {
            for (0..j + 1) |i| {
                const v = basis[i * n ..][0..n];
                const c = dot(w, v);
                axpy(-c, v, w);
                coef[i] += c;
            }
            beta = @sqrt(dot(w, w));
            if (beta > 0.7 * before) break;
            before = beta;
        }
        // The projection's rounding has no kernel component left to
        // amplify once it comes last.
        if (comps) |c| {
            c.project(w);
            beta = @sqrt(dot(w, w));
        }
        for (0..j + 1) |i| {
            h[i * m + j] = coef[i];
            h[j * m + i] = coef[i];
        }
        j += 1;
        const invariant = beta <= breakdown or j == n;

        if (j < m and !invariant) {
            const next = basis[j * n ..][0..n];
            @memcpy(next, w);
            scaleBy(1.0 / beta, next);
            continue;
        }

        for (0..j) |r| @memcpy(t[r * j ..][0..j], h[r * m ..][0..j]);
        try jacobiEigen(t[0 .. j * j], y[0 .. j * j], j);
        for (0..j) |i| {
            ritz[i] = t[i * j + i];
            order[i] = i;
        }
        std.sort.pdq(usize, order[0..j], @as([]const f64, ritz[0..j]), struct {
            fn asc(r: []const f64, p: usize, q: usize) bool {
                return r[p] < r[q];
            }
        }.asc);
        var p: usize = 0;
        while (p < j and ritz[order[p]] <= cut) p += 1;
        if (p > zeros) return error.InvalidZeros;
        if (p == j) return error.NoConvergence;

        const target = order[p];
        const theta = ritz[target];
        const estimate = if (invariant) 0.0 else beta * @abs(y[(j - 1) * j + target]);
        if (estimate <= min_lanczos_tol * theta + floor) {
            // u = V y_target, then its explicit residual.
            @memset(u, 0.0);
            for (0..j) |l| axpy(y[l * j + target], basis[l * n ..][0..n], u);
            const scale = 1.0 / @sqrt(dot(u, u));
            scaleBy(scale, u);
            a.multiply(u, au);
            products += 1;
            const rq = dot(u, au);
            axpy(-rq, u, au);
            const residual = @sqrt(dot(au, au));
            if (rq > cut and residual <= min_lanczos_tol * rq + floor) return rq;
        }
        if (invariant or products >= max_products) return error.NoConvergence;
        if (p + 2 > m - 1) return error.NoConvergence;
        const keep = @min(p + min_lanczos_keep, m - 2);

        // Basis <- the lowest Ritz vectors, then the residual direction.
        for (0..n) |r| {
            var row: [min_lanczos_basis]f64 = undefined;
            for (0..keep) |i| {
                var s: f64 = 0.0;
                for (0..j) |l| s += basis[l * n + r] * y[l * j + order[i]];
                row[i] = s;
            }
            for (0..keep) |i| basis[i * n + r] = row[i];
        }
        const next = basis[keep * n ..][0..n];
        @memcpy(next, w);
        scaleBy(1.0 / beta, next);
        @memset(h, 0.0);
        for (0..keep) |i| {
            h[i * m + i] = ritz[order[i]];
            const c = beta * y[(j - 1) * j + order[i]];
            h[i * m + keep] = c;
            h[keep * m + i] = c;
        }
        j = keep;
        restarted = keep;
    }
}

fn scaleBy(alpha: f64, x: []f64) void {
    for (x) |*v| v.* *= alpha;
}

/// Eigen-decomposition of the symmetric `m x m` row-major `a` by cyclic
/// Jacobi rotations: on return the eigenvalues are on the diagonal of `a`
/// and the eigenvectors in the columns of `v`. Only used on the small
/// projected matrices of the Lanczos solvers, where it is simpler than
/// tridiagonal QL with eigenvectors and accurate to rounding.
fn jacobiEigen(a: []f64, v: []f64, m: usize) error{NoConvergence}!void {
    @memset(v, 0.0);
    for (0..m) |i| v[i * m + i] = 1.0;
    var sweep: u32 = 0;
    while (true) {
        var off: f64 = 0.0;
        var total: f64 = 0.0;
        for (0..m) |i| {
            for (0..m) |l| {
                const x = a[i * m + l] * a[i * m + l];
                total += x;
                if (i != l) off += x;
            }
        }
        if (off <= 1e-32 * total) return;
        if (sweep == 100) return error.NoConvergence;
        sweep += 1;
        for (0..m) |p| {
            for (p + 1..m) |q| {
                const apq = a[p * m + q];
                if (apq == 0.0) continue;
                // Rotation that zeroes a[p][q]: t = tan(phi) with
                // cot(2 phi) = theta, taking the smaller root.
                const theta = (a[q * m + q] - a[p * m + p]) / (2.0 * apq);
                const tn = std.math.copysign(1.0 / (@abs(theta) + std.math.hypot(theta, 1.0)), theta);
                const c = 1.0 / @sqrt(tn * tn + 1.0);
                const s = tn * c;
                for (0..m) |r| {
                    const arp = a[r * m + p];
                    const arq = a[r * m + q];
                    a[r * m + p] = c * arp - s * arq;
                    a[r * m + q] = s * arp + c * arq;
                }
                for (0..m) |r| {
                    const apr = a[p * m + r];
                    const aqr = a[q * m + r];
                    a[p * m + r] = c * apr - s * aqr;
                    a[q * m + r] = s * apr + c * aqr;
                }
                a[p * m + q] = 0.0;
                a[q * m + p] = 0.0;
                for (0..m) |r| {
                    const vrp = v[r * m + p];
                    const vrq = v[r * m + q];
                    v[r * m + p] = c * vrp - s * vrq;
                    v[r * m + q] = s * vrp + c * vrq;
                }
            }
        }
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
///
/// A column whose part below the diagonal has norm at most `eps` times the
/// largest entry of `a` is rounding noise and is dropped (`e[k] = 0`), which
/// perturbs the eigenvalues no more than rounding does. Reflecting such a
/// column instead shrinks the noise geometrically in the following columns
/// of a matrix with many zero rows (an L0 with isolated vertices) until its
/// square underflows and the reflection becomes NaN.
fn tridiagonalize(a: []f64, n: usize, d: []f64, e: []f64, work: []f64) void {
    var scale: f64 = 0.0;
    for (0..n) |i| {
        for (a[i * n ..][0 .. i + 1]) |x| scale = @max(scale, @abs(x));
    }
    const negligible = std.math.floatEps(f64) * scale;
    var k: usize = 0;
    while (k + 2 < n) : (k += 1) {
        const off = k + 1;
        const len = n - off;
        const v = work[0..len];
        const p = work[n..][0..len];
        // v = column k below the diagonal.
        var sigma: f64 = 0.0;
        var largest: f64 = 0.0;
        for (v, 0..) |*x, i| {
            x.* = a[(off + i) * n + k];
            largest = @max(largest, @abs(x.*));
        }
        d[k] = a[k * n + k];
        if (largest * @sqrt(@as(f64, @floatFromInt(len))) <= negligible) {
            e[k] = 0.0;
            continue;
        }
        for (v) |x| sigma += x * x;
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

test "eigenvalues: graph Laplacian with many isolated vertices" {
    // L0 of a random alpha complex at a low level (86 vertices, 57
    // components). Householder used to shrink rounding noise in the zero
    // columns until it underflowed and turned the spectrum into NaN.
    const allocator = testing.allocator;
    const edges = [_][2]usize{
        .{ 3, 4 },   .{ 3, 34 },  .{ 3, 54 },  .{ 4, 17 },  .{ 5, 15 },  .{ 5, 57 },
        .{ 6, 40 },  .{ 6, 71 },  .{ 8, 31 },  .{ 10, 15 }, .{ 11, 43 }, .{ 12, 38 },
        .{ 13, 48 }, .{ 14, 21 }, .{ 14, 32 }, .{ 15, 18 }, .{ 16, 61 }, .{ 18, 52 },
        .{ 22, 55 }, .{ 24, 27 }, .{ 25, 61 }, .{ 26, 44 }, .{ 28, 84 }, .{ 29, 35 },
        .{ 37, 47 }, .{ 40, 66 }, .{ 42, 44 }, .{ 42, 50 }, .{ 44, 50 }, .{ 47, 82 },
    };
    const m = try graphLaplacian(allocator, 86, &edges);
    defer allocator.free(m);
    const ev = try symmetricEigenvalues(allocator, m, 86);
    defer allocator.free(ev);
    const s = summarize(ev, default_zero_tol);
    try testing.expectEqual(@as(u32, 57), s.zeros);
    // Reference values from numpy.linalg.eigvalsh.
    try testing.expectApproxEqAbs(0.38196601125010515, s.min, 1e-12);
    try testing.expectApproxEqAbs(4.302775637731993, s.max, 1e-12);
    try testing.expectApproxEqAbs(60.0, s.mean * @as(f64, @floatFromInt(s.nonzero)), 1e-10);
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

/// `sparseSummary` against the dense spectrum of `L_k(level)`, with the
/// Betti number `zeros`.
fn expectSparseMatchesDense(simplices: []const Simplex, k: u8, level: f64, zeros: usize) !void {
    const allocator = testing.allocator;
    var sp = try spectrum(allocator, simplices, k, level);
    defer sp.deinit(allocator);
    const dense = summarize(sp.values, default_zero_tol);
    try testing.expectEqual(@as(u32, @intCast(zeros)), dense.zeros);
    const sparse = try sparseSummary(allocator, simplices, k, level, zeros);
    if (dense.nonzero == 0) {
        try testing.expectEqual(dense, sparse);
        return;
    }
    try testing.expectEqual(dense.zeros, sparse.zeros);
    try testing.expectEqual(dense.nonzero, sparse.nonzero);
    try testing.expect(std.math.isNan(sparse.median));
    const tol = 1e-9;
    try testing.expectApproxEqRel(dense.min, sparse.min, 1e-8);
    try testing.expectApproxEqRel(dense.max, sparse.max, tol);
    try testing.expectApproxEqRel(dense.mean, sparse.mean, tol);
    try testing.expectApproxEqRel(dense.sum_squares, sparse.sum_squares, tol);
    // The dense std carries rounding of order 1e-15 * mean, which is not
    // small relative to a std near zero (a spectrum like 3 I).
    try testing.expectApproxEqAbs(dense.std, sparse.std, tol * @max(dense.std, dense.mean));
}

test "sparse summary: small complexes agree with the dense spectrum" {
    const allocator = testing.allocator;
    const square = [_]Simplex{
        sx(&.{0}, 0),      sx(&.{1}, 0),         sx(&.{2}, 0),         sx(&.{3}, 0),
        sx(&.{ 0, 1 }, 1), sx(&.{ 1, 2 }, 1),    sx(&.{ 2, 3 }, 1),    sx(&.{ 0, 3 }, 1),
        sx(&.{ 0, 2 }, 2), sx(&.{ 0, 1, 2 }, 3), sx(&.{ 0, 2, 3 }, 3),
    };
    const triangle = [_]Simplex{
        sx(&.{0}, 0),         sx(&.{1}, 0),      sx(&.{2}, 0),
        sx(&.{ 0, 1 }, 1),    sx(&.{ 0, 2 }, 1), sx(&.{ 1, 2 }, 1),
        sx(&.{ 0, 1, 2 }, 2),
    };
    for ([_][]const Simplex{ &square, &triangle }) |simplices| {
        var h = try persistence.compute(allocator, simplices);
        defer h.deinit(allocator);
        for ([_]f64{ -1, 0, 0.5, 1, 1.5, 2, 3, 10 }) |level| {
            const b = persistence.betti(h.pairs, level);
            for (0..3) |k| try expectSparseMatchesDense(simplices, @intCast(k), level, b[k]);
        }
    }
}

test "sparse summary: random balls agree with the dense spectrum" {
    const allocator = testing.allocator;
    for ([_]u64{ 11, 31 }) |seed| {
        var cx = try randomComplex(seed, 40);
        defer cx.deinit();
        const levels = try testLevels(allocator, cx.homology.pairs);
        defer allocator.free(levels);
        var li: usize = 0;
        while (li < levels.len) : (li += 5) {
            const b = persistence.betti(cx.homology.pairs, levels[li]);
            for (0..3) |k| try expectSparseMatchesDense(cx.filtration.simplices, @intCast(k), levels[li], b[k]);
        }
        const last = levels[levels.len - 1];
        const b = persistence.betti(cx.homology.pairs, last);
        for (0..3) |k| try expectSparseMatchesDense(cx.filtration.simplices, @intCast(k), last, b[k]);
    }
}

test "sparse summary: empty levels, zero spectra and invalid input" {
    const allocator = testing.allocator;
    const simplices = [_]Simplex{
        sx(&.{0}, 0), sx(&.{1}, 0), sx(&.{2}, 0), sx(&.{ 0, 1 }, 1), sx(&.{ 1, 2 }, 1),
    };
    for (0..3) |k| {
        try testing.expectEqual(Summary{}, try sparseSummary(allocator, &simplices, @intCast(k), -1.0, 0));
    }
    // Three isolated vertices: L0 = 0.
    try testing.expectEqual(summarize(&.{ 0, 0, 0 }, default_zero_tol), try sparseSummary(allocator, &simplices, 0, 0.5, 3));
    try testing.expectEqual(Summary{ .zeros = 3 }, try sparseSummary(allocator, &simplices, 0, 0.5, 3));
    // Vertices but no edges yet: L1 is empty.
    try testing.expectEqual(Summary{}, try sparseSummary(allocator, &simplices, 1, 0.5, 0));

    try testing.expectError(error.InvalidZeros, sparseSummary(allocator, &simplices, 0, 0.5, 4));
    try testing.expectError(error.InvalidDimension, sparseSummary(allocator, &simplices, 3, 1.0, 0));
    try testing.expectError(error.InvalidLevels, sparseSummary(allocator, &simplices, 0, std.math.nan(f64), 0));
    const broken = [_]Simplex{ sx(&.{0}, 0), sx(&.{ 0, 1 }, 1) };
    try testing.expectError(error.MissingFace, sparseSummary(allocator, &broken, 0, 1.0, 1));
}

test "sparse summary: complexes beyond the dense limit" {
    const allocator = testing.allocator;
    const pipeline = @import("pipeline.zig");
    // The density of `randomComplex(_, 30)` in its 8 A box.
    const n = 4500;
    const side = 8.0 * std.math.cbrt(@as(f64, n) / 30.0);
    var rng = Rng{ .state = 5 };
    const pts = try allocator.alloc(regular.Vec3, n);
    defer allocator.free(pts);
    const ws = try allocator.alloc(f64, n);
    defer allocator.free(ws);
    for (pts, ws) |*p, *w| {
        p.* = .{ rng.next() * side, rng.next() * side, rng.next() * side };
        const r = 1.0 + rng.next() * 0.8;
        w.* = r * r;
    }
    var an = try pipeline.analyzeWeighted(allocator, pts, ws);
    defer an.deinit(allocator);
    const simplices = an.filtration.simplices;

    for ([_]f64{ 1.0, std.math.inf(f64) }) |level| {
        const b = an.betti(level);
        var mins: [3]f64 = undefined;
        for (0..3) |kk| {
            const k: u8 = @intCast(kk);
            var m = try sparseHodge(allocator, simplices, k, level);
            defer m.deinit(allocator);
            try testing.expect(m.n > max_dimension);
            try testing.expectError(error.TooLarge, spectrum(allocator, simplices, k, level));

            // `min` only at one level: Debug builds are slow at it.
            const s = try sparseSummaryWith(allocator, simplices, k, level, b[k], .{ .min = level == 1.0 });
            try testing.expectEqual(m.n, @as(usize, s.zeros) + s.nonzero);
            try testing.expect(s.mean > 0.0);
            try testing.expect(s.max >= s.mean);
            try testing.expect(s.max <= m.gershgorin() * (1.0 + 1e-12));
            // Rayleigh quotients of unit vectors bound it from below.
            var largest_diag: u32 = 0;
            for (m.diag) |d| largest_diag = @max(largest_diag, d);
            try testing.expect(s.max >= @as(f64, @floatFromInt(largest_diag)) * (1.0 - 1e-12));
            mins[k] = s.min;
            if (level != 1.0) {
                try testing.expect(std.math.isNan(s.min));
                continue;
            }
            try testing.expect(s.min > 0.0 and s.min <= s.mean);
        }
        if (level != 1.0) continue;
        // Hodge decomposition: the non-zero spectrum of L_k is the union of
        // those of B_k^T B_k and B_{k+1} B_{k+1}^T, and the first equals
        // the one of B_k B_k^T, part of L_{k-1}. So min L1 <= min L0, and
        // where they differ min L1 comes from B_2 B_2^T, part of L2:
        // min L2 <= min L1.
        const tol = 1e-8;
        try testing.expect(mins[1] <= mins[0] * (1.0 + tol));
        if (mins[1] < mins[0] * (1.0 - tol)) try testing.expect(mins[2] <= mins[1] * (1.0 + tol));
    }
}

/// Closure of `tops` (vertex lists, ascending), with value = dimension, in
/// filtration order. Caller frees.
fn closure(allocator: Allocator, tops: []const []const u32) ![]Simplex {
    var seen: std.AutoHashMapUnmanaged([4]u32, void) = .empty;
    defer seen.deinit(allocator);
    var by_dim: [4]std.ArrayList(Simplex) = @splat(.empty);
    defer for (&by_dim) |*l| l.deinit(allocator);
    for (tops) |t| {
        for (1..@as(usize, 1) << @intCast(t.len)) |mask| {
            var verts: [4]u32 = undefined;
            var len: usize = 0;
            for (t, 0..) |v, i| {
                if (mask >> @intCast(i) & 1 == 1) {
                    verts[len] = v;
                    len += 1;
                }
            }
            const s = sx(verts[0..len], @floatFromInt(len - 1));
            const gop = try seen.getOrPut(allocator, keyOf(s));
            if (!gop.found_existing) try by_dim[len - 1].append(allocator, s);
        }
    }
    var out: std.ArrayList(Simplex) = .empty;
    errdefer out.deinit(allocator);
    for (by_dim) |l| try out.appendSlice(allocator, l.items);
    return out.toOwnedSlice(allocator);
}

/// `smallestNonzero` of `L_k` at levels 0 to 3 of `closure(tops)` against
/// the dense spectrum, with the Betti numbers from persistent homology.
fn expectSmallestMatchesDense(tops: []const []const u32) !void {
    const allocator = testing.allocator;
    const simplices = try closure(allocator, tops);
    defer allocator.free(simplices);
    var h = try persistence.compute(allocator, simplices);
    defer h.deinit(allocator);
    for ([_]f64{ 0, 1, 2, 3 }) |level| {
        const b = persistence.betti(h.pairs, level);
        for (0..3) |kk| {
            const k: u8 = @intCast(kk);
            var sp = try spectrum(allocator, simplices, k, level);
            defer sp.deinit(allocator);
            const dense = summarize(sp.values, default_zero_tol);
            try testing.expectEqual(b[k], dense.zeros);
            const sparse = try smallestNonzero(allocator, simplices, k, level, b[k]);
            if (dense.nonzero == 0) {
                try testing.expectEqual(@as(?f64, null), sparse);
                continue;
            }
            try testing.expectApproxEqRel(dense.min, sparse.?, 1e-8);
        }
    }
}

test "sparse min: cycles and paths against closed forms" {
    const allocator = testing.allocator;
    var tops: std.ArrayList([]const u32) = .empty;
    defer tops.deinit(allocator);
    var edges: [400][2]u32 = undefined;

    // Cycle of 300 vertices: L0 and L1 (one loop) share the non-zero
    // spectrum 2 - 2 cos(2 pi j / n), each value twice.
    const n_cycle = 300;
    for (0..n_cycle) |i| {
        edges[i] = .{ @intCast(i), @intCast((i + 1) % n_cycle) };
        if (edges[i][0] > edges[i][1]) std.mem.swap(u32, &edges[i][0], &edges[i][1]);
        try tops.append(allocator, &edges[i]);
    }
    const cycle = try closure(allocator, tops.items);
    defer allocator.free(cycle);
    const gap_cycle = 2.0 - 2.0 * @cos(2.0 * std.math.pi / @as(f64, n_cycle));
    try testing.expectApproxEqRel(gap_cycle, (try smallestNonzero(allocator, cycle, 0, 1.0, 1)).?, 1e-8);
    try testing.expectApproxEqRel(gap_cycle, (try smallestNonzero(allocator, cycle, 1, 1.0, 1)).?, 1e-8);
    try testing.expectEqual(@as(?f64, null), try smallestNonzero(allocator, cycle, 0, 0.0, n_cycle));

    // Paths of 150 and 151 vertices: two components, no loop, and the two
    // smallest non-zero eigenvalues 2 - 2 cos(pi / 151) and
    // 2 - 2 cos(pi / 150) 1.3% apart.
    tops.clearRetainingCapacity();
    var e: usize = 0;
    for ([_]u32{ 0, 150 }, [_]u32{ 150, 151 }) |first, len| {
        for (0..len - 1) |i| {
            edges[e] = .{ first + @as(u32, @intCast(i)), first + @as(u32, @intCast(i)) + 1 };
            try tops.append(allocator, &edges[e]);
            e += 1;
        }
    }
    const paths = try closure(allocator, tops.items);
    defer allocator.free(paths);
    const gap_paths = 2.0 - 2.0 * @cos(std.math.pi / 151.0);
    try testing.expectApproxEqRel(gap_paths, (try smallestNonzero(allocator, paths, 0, 1.0, 2)).?, 1e-8);
    try testing.expectApproxEqRel(gap_paths, (try smallestNonzero(allocator, paths, 1, 1.0, 0)).?, 1e-8);
    // The number of components is checked for L0.
    try testing.expectError(error.InvalidZeros, smallestNonzero(allocator, paths, 0, 1.0, 1));
    try testing.expectError(error.InvalidZeros, smallestNonzero(allocator, paths, 0, 1.0, 3));

    // A failure to converge is NaN in the summary, the rest stays.
    const capped = try sparseSummaryWith(allocator, paths, 0, 1.0, 2, .{ .min_max_products = 20 });
    try testing.expect(std.math.isNan(capped.min));
    const full = try sparseSummary(allocator, paths, 0, 1.0, 2);
    try testing.expectApproxEqRel(gap_paths, full.min, 1e-8);
    try testing.expectEqual(full.max, capped.max);
    try testing.expectEqual(full.mean, capped.mean);
}

test "sparse min: tetrahedron strips and a hollow octahedron agree with the dense spectrum" {
    const allocator = testing.allocator;
    var tets: [200][4]u32 = undefined;
    var tops: std.ArrayList([]const u32) = .empty;
    defer tops.deinit(allocator);

    // One strip of 60 tetrahedra {i, i+1, i+2, i+3}: small eigenvalues
    // near (pi / length)^2 in every dimension.
    for (0..60) |i| {
        const v: u32 = @intCast(i);
        tets[i] = .{ v, v + 1, v + 2, v + 3 };
        try tops.append(allocator, &tets[i]);
    }
    try expectSmallestMatchesDense(tops.items);

    // A second, disjoint strip one tetrahedron longer: two components and
    // nearly equal smallest eigenvalues.
    for (0..61) |i| {
        const v: u32 = @intCast(100 + i);
        tets[60 + i] = .{ v, v + 1, v + 2, v + 3 };
        try tops.append(allocator, &tets[60 + i]);
    }
    try expectSmallestMatchesDense(tops.items);

    // Boundary of an octahedron, a 2-sphere (b2 = 1), next to the strips.
    var tris: [8][3]u32 = undefined;
    for (0..8) |i| {
        tris[i] = .{ 200 + @as(u32, @intCast(i & 1)), 202 + @as(u32, @intCast(i >> 1 & 1)), 204 + @as(u32, @intCast(i >> 2)) };
        try tops.append(allocator, &tris[i]);
    }
    try expectSmallestMatchesDense(tops.items);
    try expectSmallestMatchesDense(tops.items[tops.items.len - 8 ..]);
}
