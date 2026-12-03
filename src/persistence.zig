//! Persistent homology of a filtered simplicial complex of dimension <= 3,
//! over Z/2 by default or over Z/p for a prime p (`Options.coefficient`).
//!
//! The Z/p reduction (`ReducerModP`) works on oriented boundaries with
//! coefficient-carrying columns and uses the same clearing; everything below
//! describes the Z/2 reduction.
//!
//! The boundary matrix is reduced column by column with the twist (clearing)
//! optimization: dimensions are processed from high to low, and the column of
//! a simplex that was already found to be the pivot (birth) of a higher
//! dimensional column is known to reduce to zero and is skipped.
//!
//! Columns are sparse, stored as ascending lists of row indices, and added
//! with a symmetric-difference merge.
//!
//! The reduced column of a death simplex is a cycle whose youngest simplex is
//! the birth simplex: a representative of the class. Every reduced column is
//! already held in memory during the reduction, so `computeWithOptions` can
//! keep the dimension 1 and 2 ones (`Options.keep_cycles`) by handing that
//! store over plus a small index, instead of recomputing anything; see
//! `CycleStore` and `cycles.zig`.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const no_vertex: u32 = std.math.maxInt(u32);

/// Sentinel for "no simplex" (essential classes, unpaired rows).
const none: u32 = std.math.maxInt(u32);

pub const Simplex = struct {
    /// 0..3
    dim: u8,
    /// Ascending; unused slots = `no_vertex`.
    vertices: [4]u32,
    /// Filtration value.
    value: f64,
};

pub const Pair = struct {
    /// Homology dimension (dimension of the birth simplex).
    dim: u8,
    birth: f64,
    /// `std.math.inf(f64)` for essential classes.
    death: f64,
    /// Index into the input slice.
    birth_simplex: u32,
    /// Index into the input slice, or `maxInt(u32)` if essential.
    death_simplex: u32,

    pub fn isEssential(self: Pair) bool {
        return self.death_simplex == none;
    }
};

pub const Result = struct {
    pairs: []Pair,
    /// Reduced columns of dimension 1 and 2 pairs; empty unless requested
    /// with `Options.keep_cycles`.
    cycles: CycleStore = .{},

    pub fn deinit(self: *Result, allocator: Allocator) void {
        allocator.free(self.pairs);
        self.cycles.deinit(allocator);
        self.* = undefined;
    }
};

/// Reduced boundary columns of finite pairs whose birth simplex is an edge
/// (H1, a 1-cycle of edges) or a triangle (H2, a 2-cycle of triangles),
/// looked up by birth simplex. Each column lists filtration indices in
/// ascending order and ends with the birth simplex.
pub const CycleStore = struct {
    /// Birth simplices, ascending.
    births: []u32 = &.{},
    /// Start of each column in `entries` (parallel to `births`).
    offsets: []usize = &.{},
    /// Length of each column (parallel to `births`).
    lens: []u32 = &.{},
    entries: []u32 = &.{},

    pub fn deinit(self: *CycleStore, allocator: Allocator) void {
        allocator.free(self.births);
        allocator.free(self.offsets);
        allocator.free(self.lens);
        allocator.free(self.entries);
        self.* = .{};
    }

    /// The reduced column of the pair born at `birth_simplex`, or null if it
    /// was not kept.
    pub fn get(self: CycleStore, birth_simplex: u32) ?[]const u32 {
        const i = std.sort.binarySearch(u32, self.births, birth_simplex, struct {
            fn order(key: u32, item: u32) std.math.Order {
                return std.math.order(key, item);
            }
        }.order) orelse return null;
        return self.entries[self.offsets[i]..][0..self.lens[i]];
    }

    /// Bytes held by the store.
    pub fn bytes(self: CycleStore) usize {
        return self.births.len * (@sizeOf(u32) + @sizeOf(usize) + @sizeOf(u32)) +
            self.entries.len * @sizeOf(u32);
    }
};

pub const Options = struct {
    /// Keep the reduced columns of finite dimension 1 and 2 pairs in
    /// `Result.cycles`. Only supported with `coefficient == 2`.
    keep_cycles: bool = false,
    /// Only keep columns of pairs with `death - birth >= cycle_min_persistence`.
    /// With a positive value the kept columns are copied out and the rest
    /// freed; with the default every column is kept in place.
    cycle_min_persistence: f64 = 0.0,
    /// Coefficient field Z/p. Must be a prime below `max_coefficient`.
    /// 2 uses the Z/2 reduction; any other prime a reduction with oriented
    /// boundaries and coefficient-carrying columns.
    coefficient: u16 = 2,
};

/// Exclusive upper bound for `Options.coefficient`; keeps every product of
/// two coefficients well inside a `u32`.
pub const max_coefficient: u16 = 1 << 15;

pub const Error = error{
    /// A face of a simplex does not appear earlier in the input.
    MissingFace,
    /// The same vertex set appears twice.
    DuplicateSimplex,
    /// `dim > 3`, vertices not strictly ascending, or a vertex equal to `no_vertex`.
    InvalidSimplex,
    /// More than `maxInt(u32) - 1` simplices.
    TooManySimplices,
    /// `Options.coefficient` is not a prime below `max_coefficient`.
    InvalidCoefficient,
    /// The combination of options is not supported (`keep_cycles` with a
    /// coefficient other than 2).
    UnsupportedOption,
    OutOfMemory,
};

/// True if `p` is a valid `Options.coefficient`: a prime below
/// `max_coefficient`.
pub fn isValidCoefficient(p: u16) bool {
    if (p < 2 or p >= max_coefficient) return false;
    var d: u16 = 2;
    while (@as(u32, d) * d <= p) : (d += 1) {
        if (p % d == 0) return false;
    }
    return true;
}

/// `simplices` must already be in filtration order: every face precedes its
/// cofaces (ties broken by the caller). Returns `error.MissingFace` if a face
/// is not present earlier.
///
/// All pairs are returned, including zero-persistence ones, sorted by
/// dimension, then birth, then death. Essential classes have
/// `death == inf` and `death_simplex == maxInt(u32)`. Unpaired tetrahedra
/// (essential H3 classes, impossible for complexes embedded in R^3) are
/// reported with `dim == 3`.
pub fn compute(allocator: Allocator, simplices: []const Simplex) Error!Result {
    return reduce(allocator, simplices, .twist, .{});
}

/// `compute` with options, e.g. to keep representative cycles or to use
/// Z/p coefficients. Returns `error.InvalidCoefficient` if
/// `options.coefficient` is not a prime below `max_coefficient`, and
/// `error.UnsupportedOption` for `keep_cycles` with a coefficient other
/// than 2. Pairs follow the same conventions as `compute`.
pub fn computeWithOptions(allocator: Allocator, simplices: []const Simplex, options: Options) Error!Result {
    if (options.coefficient == 2) return reduce(allocator, simplices, .twist, options);
    if (!isValidCoefficient(options.coefficient)) return error.InvalidCoefficient;
    if (options.keep_cycles) return error.UnsupportedOption;
    return reduceModP(allocator, simplices, .twist, options.coefficient);
}

/// Sort simplices in place into a valid filtration order: by value, then
/// dimension, then vertices lexicographically. Valid provided no simplex has a
/// smaller value than one of its faces.
pub fn sortFiltration(simplices: []Simplex) void {
    std.sort.pdq(Simplex, simplices, {}, simplexLessThan);
}

/// Betti numbers (b0, b1, b2) of the subcomplex with value <= threshold,
/// derived from the pairs: classes with `birth <= threshold < death`.
pub fn betti(pairs: []const Pair, threshold: f64) [3]u32 {
    var b: [3]u32 = .{ 0, 0, 0 };
    for (pairs) |p| {
        if (p.dim > 2) continue;
        if (p.birth <= threshold and (p.isEssential() or p.death > threshold)) b[p.dim] += 1;
    }
    return b;
}

fn simplexLessThan(_: void, a: Simplex, b: Simplex) bool {
    if (a.value != b.value) return a.value < b.value;
    if (a.dim != b.dim) return a.dim < b.dim;
    for (a.vertices, b.vertices) |va, vb| {
        if (va != vb) return va < vb;
    }
    return false;
}

fn pairLessThan(_: void, a: Pair, b: Pair) bool {
    if (a.dim != b.dim) return a.dim < b.dim;
    if (a.birth != b.birth) return a.birth < b.birth;
    if (a.death != b.death) return a.death < b.death;
    return a.birth_simplex < b.birth_simplex;
}

const Strategy = enum {
    /// Dimensions high to low, with clearing.
    twist,
    /// Plain left-to-right reduction without clearing (test oracle).
    naive,
};

/// For every simplex, the input indices of its codimension-1 faces in
/// ascending order (`dim + 1` entries; none for vertices).
fn buildBoundaries(allocator: Allocator, simplices: []const Simplex) Error![][4]u32 {
    const n = simplices.len;
    const faces = try allocator.alloc([4]u32, n);
    errdefer allocator.free(faces);

    var index: std.AutoHashMapUnmanaged([4]u32, u32) = .empty;
    defer index.deinit(allocator);
    try index.ensureTotalCapacity(allocator, @intCast(n));

    for (simplices, 0..) |s, i| {
        if (s.dim > 3) return error.InvalidSimplex;
        const nv: usize = @as(usize, s.dim) + 1;
        var key: [4]u32 = @splat(no_vertex);
        for (0..nv) |k| {
            const v = s.vertices[k];
            if (v == no_vertex) return error.InvalidSimplex;
            if (k > 0 and s.vertices[k - 1] >= v) return error.InvalidSimplex;
            key[k] = v;
        }

        var f: [4]u32 = @splat(none);
        if (s.dim > 0) {
            for (0..nv) |skip| {
                var face_key: [4]u32 = @splat(no_vertex);
                var m: usize = 0;
                for (0..nv) |k| {
                    if (k == skip) continue;
                    face_key[m] = key[k];
                    m += 1;
                }
                f[skip] = index.get(face_key) orelse return error.MissingFace;
            }
            std.sort.insertion(u32, f[0..nv], {}, std.sort.asc(u32));
        }
        faces[i] = f;

        const gop = index.getOrPutAssumeCapacity(key);
        if (gop.found_existing) return error.DuplicateSimplex;
        gop.value_ptr.* = @intCast(i);
    }
    return faces;
}

const Reducer = struct {
    allocator: Allocator,
    simplices: []const Simplex,
    faces: []const [4]u32,
    /// Indexed by row (birth simplex): the column whose pivot is this row.
    death_of: []u32,
    /// Indexed by column: true if the reduced column is non-zero.
    is_death: []bool,
    /// Indexed by pivot row: location of the reduced column in `store`.
    col_off: []usize,
    col_len: []u32,
    store: std.ArrayList(u32) = .empty,
    cur: std.ArrayList(u32) = .empty,
    tmp: std.ArrayList(u32) = .empty,

    fn reduceColumn(self: *Reducer, j: u32) Error!void {
        const a = self.allocator;
        const nv: usize = @as(usize, self.simplices[j].dim) + 1;
        self.cur.clearRetainingCapacity();
        try self.cur.appendSlice(a, self.faces[j][0..nv]);

        while (self.cur.items.len > 0) {
            const pivot = self.cur.items[self.cur.items.len - 1];
            if (self.death_of[pivot] == none) break;
            const off = self.col_off[pivot];
            const other = self.store.items[off..][0..self.col_len[pivot]];
            try self.addColumn(other);
        }

        const col = self.cur.items;
        if (col.len == 0) return;
        const pivot = col[col.len - 1];
        self.death_of[pivot] = j;
        self.is_death[j] = true;
        self.col_off[pivot] = self.store.items.len;
        self.col_len[pivot] = @intCast(col.len);
        try self.store.appendSlice(a, col);
    }

    /// cur <- cur XOR other (both ascending).
    fn addColumn(self: *Reducer, other: []const u32) Error!void {
        const x = self.cur.items;
        self.tmp.clearRetainingCapacity();
        try self.tmp.ensureTotalCapacity(self.allocator, x.len + other.len);
        var i: usize = 0;
        var k: usize = 0;
        while (i < x.len and k < other.len) {
            const xa = x[i];
            const ob = other[k];
            if (xa < ob) {
                self.tmp.appendAssumeCapacity(xa);
                i += 1;
            } else if (ob < xa) {
                self.tmp.appendAssumeCapacity(ob);
                k += 1;
            } else {
                i += 1;
                k += 1;
            }
        }
        self.tmp.appendSliceAssumeCapacity(x[i..]);
        self.tmp.appendSliceAssumeCapacity(other[k..]);
        std.mem.swap(std.ArrayList(u32), &self.cur, &self.tmp);
    }
};

fn reduce(allocator: Allocator, simplices: []const Simplex, strategy: Strategy, options: Options) Error!Result {
    const n = simplices.len;
    if (n >= none) return error.TooManySimplices;

    const faces = try buildBoundaries(allocator, simplices);
    defer allocator.free(faces);

    const death_of = try allocator.alloc(u32, n);
    defer allocator.free(death_of);
    @memset(death_of, none);
    const is_death = try allocator.alloc(bool, n);
    defer allocator.free(is_death);
    @memset(is_death, false);
    const col_off = try allocator.alloc(usize, n);
    defer allocator.free(col_off);
    const col_len = try allocator.alloc(u32, n);
    defer allocator.free(col_len);

    var r: Reducer = .{
        .allocator = allocator,
        .simplices = simplices,
        .faces = faces,
        .death_of = death_of,
        .is_death = is_death,
        .col_off = col_off,
        .col_len = col_len,
    };
    defer r.store.deinit(allocator);
    defer r.cur.deinit(allocator);
    defer r.tmp.deinit(allocator);

    switch (strategy) {
        .twist => {
            var d: u8 = 3;
            while (d >= 1) : (d -= 1) {
                for (simplices, 0..) |s, j| {
                    if (s.dim != d) continue;
                    // Clearing: a paired birth simplex has a zero column.
                    if (death_of[j] != none) continue;
                    try r.reduceColumn(@intCast(j));
                }
            }
        },
        .naive => {
            for (simplices, 0..) |s, j| {
                if (s.dim == 0) continue;
                try r.reduceColumn(@intCast(j));
            }
        },
    }

    const pairs = try collectPairs(allocator, simplices, is_death, death_of);
    errdefer allocator.free(pairs);
    const cycles: CycleStore = if (options.keep_cycles) try keepCycles(&r, options) else .{};
    return .{ .pairs = pairs, .cycles = cycles };
}

/// One pair per simplex whose reduced column is zero, sorted by
/// `pairLessThan`.
fn collectPairs(allocator: Allocator, simplices: []const Simplex, is_death: []const bool, death_of: []const u32) Error![]Pair {
    var n_pairs: usize = 0;
    for (is_death) |d| {
        if (!d) n_pairs += 1;
    }
    const pairs = try allocator.alloc(Pair, n_pairs);

    var m: usize = 0;
    for (simplices, 0..) |s, i| {
        if (is_death[i]) continue;
        const dj = death_of[i];
        pairs[m] = .{
            .dim = s.dim,
            .birth = s.value,
            .death = if (dj == none) std.math.inf(f64) else simplices[dj].value,
            .birth_simplex = @intCast(i),
            .death_simplex = dj,
        };
        m += 1;
    }
    std.debug.assert(m == n_pairs);

    std.sort.pdq(Pair, pairs, {}, pairLessThan);
    return pairs;
}

/// Boundary-matrix reduction over Z/p for an odd prime p (any prime works;
/// p = 2 is used by tests as a cross-check of the Z/2 reducer).
///
/// A simplex `[v0 < v1 < ... < vd]` has the oriented boundary
/// `sum_k (-1)^k [v0 .. ^vk .. vd]`. Columns are sparse lists of
/// (row, coefficient) pairs in ascending row order, with coefficients in
/// `1..p-1`. Every stored reduced column is scaled so that its pivot
/// coefficient is 1; eliminating a pivot `c` then adds `(p - c)` times the
/// stored column. Clearing is valid over any field and is applied exactly as
/// in the Z/2 reducer.
const ReducerModP = struct {
    allocator: Allocator,
    simplices: []const Simplex,
    faces: []const [4]u32,
    p: u32,
    death_of: []u32,
    is_death: []bool,
    col_off: []usize,
    col_len: []u32,
    store_rows: std.ArrayList(u32) = .empty,
    store_coefs: std.ArrayList(u16) = .empty,
    cur_rows: std.ArrayList(u32) = .empty,
    cur_coefs: std.ArrayList(u16) = .empty,
    tmp_rows: std.ArrayList(u32) = .empty,
    tmp_coefs: std.ArrayList(u16) = .empty,

    fn deinit(self: *ReducerModP) void {
        const a = self.allocator;
        self.store_rows.deinit(a);
        self.store_coefs.deinit(a);
        self.cur_rows.deinit(a);
        self.cur_coefs.deinit(a);
        self.tmp_rows.deinit(a);
        self.tmp_coefs.deinit(a);
    }

    /// Load the oriented boundary of simplex `j` into `cur`.
    fn loadBoundary(self: *ReducerModP, j: u32) Error!void {
        const a = self.allocator;
        const s = self.simplices[j];
        const nv: usize = @as(usize, s.dim) + 1;
        self.cur_rows.clearRetainingCapacity();
        self.cur_coefs.clearRetainingCapacity();
        try self.cur_rows.ensureTotalCapacity(a, nv);
        try self.cur_coefs.ensureTotalCapacity(a, nv);
        if (s.dim == 0) return;
        // `faces[j]` is sorted by filtration index; recover for each face the
        // position k of the vertex it omits, which fixes the sign (-1)^k.
        for (self.faces[j][0..nv]) |fi| {
            const fv = self.simplices[fi].vertices;
            var k: usize = 0;
            while (k + 1 < nv and fv[k] == s.vertices[k]) k += 1;
            self.cur_rows.appendAssumeCapacity(fi);
            self.cur_coefs.appendAssumeCapacity(if (k % 2 == 0) 1 else @intCast(self.p - 1));
        }
    }

    fn reduceColumn(self: *ReducerModP, j: u32) Error!void {
        const a = self.allocator;
        try self.loadBoundary(j);

        while (self.cur_rows.items.len > 0) {
            const last = self.cur_rows.items.len - 1;
            const pivot = self.cur_rows.items[last];
            if (self.death_of[pivot] == none) break;
            const off = self.col_off[pivot];
            const len = self.col_len[pivot];
            const factor = self.p - self.cur_coefs.items[last];
            try self.addScaled(self.store_rows.items[off..][0..len], self.store_coefs.items[off..][0..len], factor);
        }

        const rows = self.cur_rows.items;
        if (rows.len == 0) return;
        const coefs = self.cur_coefs.items;
        const pivot = rows[rows.len - 1];
        const inv = inverse(coefs[coefs.len - 1], self.p);
        if (inv != 1) {
            for (coefs) |*c| c.* = @intCast((@as(u32, c.*) * inv) % self.p);
        }
        self.death_of[pivot] = j;
        self.is_death[j] = true;
        self.col_off[pivot] = self.store_rows.items.len;
        self.col_len[pivot] = @intCast(rows.len);
        try self.store_rows.appendSlice(a, rows);
        try self.store_coefs.appendSlice(a, coefs);
    }

    /// cur <- cur + factor * other (rows ascending), dropping zero entries.
    fn addScaled(self: *ReducerModP, other_rows: []const u32, other_coefs: []const u16, factor: u32) Error!void {
        const a = self.allocator;
        const p = self.p;
        const xr = self.cur_rows.items;
        const xc = self.cur_coefs.items;
        self.tmp_rows.clearRetainingCapacity();
        self.tmp_coefs.clearRetainingCapacity();
        try self.tmp_rows.ensureTotalCapacity(a, xr.len + other_rows.len);
        try self.tmp_coefs.ensureTotalCapacity(a, xr.len + other_rows.len);
        var i: usize = 0;
        var k: usize = 0;
        while (i < xr.len and k < other_rows.len) {
            const xa = xr[i];
            const ob = other_rows[k];
            if (xa < ob) {
                self.tmp_rows.appendAssumeCapacity(xa);
                self.tmp_coefs.appendAssumeCapacity(xc[i]);
                i += 1;
            } else if (ob < xa) {
                self.tmp_rows.appendAssumeCapacity(ob);
                self.tmp_coefs.appendAssumeCapacity(@intCast((factor * other_coefs[k]) % p));
                k += 1;
            } else {
                const c = (xc[i] + factor * other_coefs[k]) % p;
                if (c != 0) {
                    self.tmp_rows.appendAssumeCapacity(xa);
                    self.tmp_coefs.appendAssumeCapacity(@intCast(c));
                }
                i += 1;
                k += 1;
            }
        }
        self.tmp_rows.appendSliceAssumeCapacity(xr[i..]);
        self.tmp_coefs.appendSliceAssumeCapacity(xc[i..]);
        while (k < other_rows.len) : (k += 1) {
            self.tmp_rows.appendAssumeCapacity(other_rows[k]);
            self.tmp_coefs.appendAssumeCapacity(@intCast((factor * other_coefs[k]) % p));
        }
        std.mem.swap(std.ArrayList(u32), &self.cur_rows, &self.tmp_rows);
        std.mem.swap(std.ArrayList(u16), &self.cur_coefs, &self.tmp_coefs);
    }
};

/// Multiplicative inverse of `c` (non-zero) modulo the prime `p`, by
/// Fermat's little theorem.
fn inverse(c: u32, p: u32) u32 {
    var result: u32 = 1;
    var base: u32 = c % p;
    var e: u32 = p - 2;
    while (e > 0) : (e >>= 1) {
        if (e & 1 != 0) result = (result * base) % p;
        base = (base * base) % p;
    }
    return result;
}

fn reduceModP(allocator: Allocator, simplices: []const Simplex, strategy: Strategy, p: u16) Error!Result {
    std.debug.assert(isValidCoefficient(p));
    const n = simplices.len;
    if (n >= none) return error.TooManySimplices;

    const faces = try buildBoundaries(allocator, simplices);
    defer allocator.free(faces);

    const death_of = try allocator.alloc(u32, n);
    defer allocator.free(death_of);
    @memset(death_of, none);
    const is_death = try allocator.alloc(bool, n);
    defer allocator.free(is_death);
    @memset(is_death, false);
    const col_off = try allocator.alloc(usize, n);
    defer allocator.free(col_off);
    const col_len = try allocator.alloc(u32, n);
    defer allocator.free(col_len);

    var r: ReducerModP = .{
        .allocator = allocator,
        .simplices = simplices,
        .faces = faces,
        .p = p,
        .death_of = death_of,
        .is_death = is_death,
        .col_off = col_off,
        .col_len = col_len,
    };
    defer r.deinit();

    switch (strategy) {
        .twist => {
            var d: u8 = 3;
            while (d >= 1) : (d -= 1) {
                for (simplices, 0..) |s, j| {
                    if (s.dim != d) continue;
                    if (death_of[j] != none) continue;
                    try r.reduceColumn(@intCast(j));
                }
            }
        },
        .naive => {
            for (simplices, 0..) |s, j| {
                if (s.dim == 0) continue;
                try r.reduceColumn(@intCast(j));
            }
        },
    }

    return .{ .pairs = try collectPairs(allocator, simplices, is_death, death_of) };
}

/// Move the reduced columns of finite dimension 1 and 2 pairs out of the
/// reducer into a `CycleStore`.
fn keepCycles(r: *Reducer, options: Options) Error!CycleStore {
    const a = r.allocator;
    const simplices = r.simplices;
    const filter = options.cycle_min_persistence > 0.0;

    const kept = struct {
        fn f(rr: *const Reducer, opts: Options, row: usize) bool {
            const d = rr.simplices[row].dim;
            if (d != 1 and d != 2) return false;
            const dj = rr.death_of[row];
            if (dj == none) return false;
            return rr.simplices[dj].value - rr.simplices[row].value >= opts.cycle_min_persistence;
        }
    }.f;

    var count: usize = 0;
    var total: usize = 0;
    for (0..simplices.len) |row| {
        if (!kept(r, options, row)) continue;
        count += 1;
        total += r.col_len[row];
    }

    var store: CycleStore = .{};
    errdefer store.deinit(a);
    store.births = try a.alloc(u32, count);
    store.offsets = try a.alloc(usize, count);
    store.lens = try a.alloc(u32, count);
    if (filter) store.entries = try a.alloc(u32, total);

    var k: usize = 0;
    var off: usize = 0;
    for (0..simplices.len) |row| {
        if (!kept(r, options, row)) continue;
        store.births[k] = @intCast(row);
        store.lens[k] = r.col_len[row];
        if (filter) {
            @memcpy(store.entries[off..][0..r.col_len[row]], r.store.items[r.col_off[row]..][0..r.col_len[row]]);
            store.offsets[k] = off;
            off += r.col_len[row];
        } else {
            store.offsets[k] = r.col_off[row];
        }
        k += 1;
    }
    // Without a filter the reducer's column store is handed over as is; it
    // also holds the (short) dimension 0 columns, which are not indexed.
    if (!filter) store.entries = try r.store.toOwnedSlice(a);
    return store;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;
const inf = std.math.inf(f64);

fn sx(verts: []const u32, value: f64) Simplex {
    var v: [4]u32 = @splat(no_vertex);
    @memcpy(v[0..verts.len], verts);
    return .{ .dim = @intCast(verts.len - 1), .vertices = v, .value = value };
}

/// Essential classes per dimension 0..3.
fn essentialCounts(pairs: []const Pair) [4]u32 {
    var b: [4]u32 = .{ 0, 0, 0, 0 };
    for (pairs) |p| {
        if (p.isEssential()) b[p.dim] += 1;
    }
    return b;
}

fn expectPair(p: Pair, dim: u8, birth: f64, death: f64) !void {
    try testing.expectEqual(dim, p.dim);
    try testing.expectEqual(birth, p.birth);
    try testing.expectEqual(death, p.death);
}

fn expectSorted(pairs: []const Pair) !void {
    for (1..pairs.len) |i| {
        try testing.expect(!pairLessThan({}, pairs[i], pairs[i - 1]));
    }
}

test "empty complex" {
    var res = try compute(testing.allocator, &.{});
    defer res.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 0), res.pairs.len);
    try testing.expectEqual([3]u32{ 0, 0, 0 }, betti(res.pairs, inf));
}

test "single point" {
    const s = [_]Simplex{sx(&.{7}, 0.5)};
    var res = try compute(testing.allocator, &s);
    defer res.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), res.pairs.len);
    try expectPair(res.pairs[0], 0, 0.5, inf);
    try testing.expectEqual(@as(u32, 0), res.pairs[0].birth_simplex);
    try testing.expectEqual(@as(u32, std.math.maxInt(u32)), res.pairs[0].death_simplex);
    try testing.expectEqual([3]u32{ 0, 0, 0 }, betti(res.pairs, 0.4));
    try testing.expectEqual([3]u32{ 1, 0, 0 }, betti(res.pairs, 0.5));
    try testing.expectEqual([3]u32{ 1, 0, 0 }, betti(res.pairs, inf));
}

test "hollow vs filled triangle" {
    var s = [_]Simplex{
        sx(&.{0}, 0),         sx(&.{1}, 0),      sx(&.{2}, 0),
        sx(&.{ 0, 1 }, 1),    sx(&.{ 0, 2 }, 2), sx(&.{ 1, 2 }, 3),
        sx(&.{ 0, 1, 2 }, 5),
    };
    sortFiltration(&s);

    // Hollow: drop the triangle.
    {
        var res = try compute(testing.allocator, s[0..6]);
        defer res.deinit(testing.allocator);
        try expectSorted(res.pairs);
        try testing.expectEqual(@as(usize, 4), res.pairs.len);
        try expectPair(res.pairs[0], 0, 0, 1);
        try expectPair(res.pairs[1], 0, 0, 2);
        try expectPair(res.pairs[2], 0, 0, inf);
        try expectPair(res.pairs[3], 1, 3, inf);
        try testing.expectEqual([3]u32{ 1, 1, 0 }, betti(res.pairs, inf));
        try testing.expectEqual([3]u32{ 3, 0, 0 }, betti(res.pairs, 0.5));
        try testing.expectEqual([3]u32{ 1, 0, 0 }, betti(res.pairs, 2.5));
    }
    // Filled.
    {
        var res = try compute(testing.allocator, &s);
        defer res.deinit(testing.allocator);
        try expectSorted(res.pairs);
        try testing.expectEqual(@as(usize, 4), res.pairs.len);
        try expectPair(res.pairs[3], 1, 3, 5);
        try testing.expectEqual(@as(u32, 5), res.pairs[3].birth_simplex);
        try testing.expectEqual(@as(u32, 6), res.pairs[3].death_simplex);
        try testing.expectEqual([3]u32{ 1, 1, 0 }, betti(res.pairs, 4));
        try testing.expectEqual([3]u32{ 1, 0, 0 }, betti(res.pairs, 5));
        try testing.expectEqual([3]u32{ 1, 0, 0 }, betti(res.pairs, inf));
    }
}

fn tetrahedron(filled: bool) [15]Simplex {
    return .{
        sx(&.{0}, 0),         sx(&.{1}, 0),         sx(&.{2}, 0),                               sx(&.{3}, 0),
        sx(&.{ 0, 1 }, 1),    sx(&.{ 0, 2 }, 1),    sx(&.{ 0, 3 }, 1),                          sx(&.{ 1, 2 }, 1),
        sx(&.{ 1, 3 }, 1),    sx(&.{ 2, 3 }, 1),    sx(&.{ 0, 1, 2 }, 2),                       sx(&.{ 0, 1, 3 }, 2),
        sx(&.{ 0, 2, 3 }, 2), sx(&.{ 1, 2, 3 }, 2),
        // For the hollow case the last entry is ignored by the caller.
        sx(&.{ 0, 1, 2, 3 }, if (filled) 3 else 0),
    };
}

test "hollow tetrahedron boundary" {
    const s = tetrahedron(false);
    var res = try compute(testing.allocator, s[0..14]);
    defer res.deinit(testing.allocator);
    try expectSorted(res.pairs);
    try testing.expectEqual([3]u32{ 1, 0, 1 }, betti(res.pairs, inf));
    try testing.expectEqual([3]u32{ 1, 3, 0 }, betti(res.pairs, 1));
    try testing.expectEqual([4]u32{ 1, 0, 1, 0 }, essentialCounts(res.pairs));
    // 4 vertices + 3 cycle-creating edges + 1 void-creating triangle.
    try testing.expectEqual(@as(usize, 8), res.pairs.len);
    const last = res.pairs[res.pairs.len - 1];
    try expectPair(last, 2, 2, inf);
    try testing.expectEqual(@as(u32, 13), last.birth_simplex);
}

test "filled tetrahedron" {
    const s = tetrahedron(true);
    var res = try compute(testing.allocator, &s);
    defer res.deinit(testing.allocator);
    try expectSorted(res.pairs);
    try testing.expectEqual([3]u32{ 1, 0, 0 }, betti(res.pairs, inf));
    try testing.expectEqual([3]u32{ 1, 0, 1 }, betti(res.pairs, 2));
    try testing.expectEqual([4]u32{ 1, 0, 0, 0 }, essentialCounts(res.pairs));
    const last = res.pairs[res.pairs.len - 1];
    try expectPair(last, 2, 2, 3);
    try testing.expectEqual(@as(u32, 14), last.death_simplex);
}

test "two components merging (elder rule)" {
    const s = [_]Simplex{
        sx(&.{0}, 0),
        sx(&.{1}, 1),
        sx(&.{ 0, 1 }, 3),
    };
    var res = try compute(testing.allocator, &s);
    defer res.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 2), res.pairs.len);
    try expectPair(res.pairs[0], 0, 0, inf);
    try expectPair(res.pairs[1], 0, 1, 3);
    try testing.expectEqual(@as(u32, 1), res.pairs[1].birth_simplex);
    try testing.expectEqual(@as(u32, 2), res.pairs[1].death_simplex);
    try testing.expectEqual([3]u32{ 1, 0, 0 }, betti(res.pairs, 0.5));
    try testing.expectEqual([3]u32{ 2, 0, 0 }, betti(res.pairs, 2));
    try testing.expectEqual([3]u32{ 1, 0, 0 }, betti(res.pairs, 3));
}

test "octahedron surface" {
    // Opposite vertex pairs: (0,1), (2,3), (4,5).
    var list: std.ArrayList(Simplex) = .empty;
    defer list.deinit(testing.allocator);
    for (0..6) |v| try list.append(testing.allocator, sx(&.{@intCast(v)}, 0));
    for (0..6) |a| {
        for (a + 1..6) |b| {
            if (a / 2 == b / 2) continue;
            try list.append(testing.allocator, sx(&.{ @intCast(a), @intCast(b) }, 1));
        }
    }
    for (0..2) |a| {
        for (2..4) |b| {
            for (4..6) |c| {
                try list.append(testing.allocator, sx(&.{ @intCast(a), @intCast(b), @intCast(c) }, 2));
            }
        }
    }
    try testing.expectEqual(@as(usize, 6 + 12 + 8), list.items.len);
    sortFiltration(list.items);

    var res = try compute(testing.allocator, list.items);
    defer res.deinit(testing.allocator);
    try expectSorted(res.pairs);
    try testing.expectEqual([3]u32{ 1, 0, 1 }, betti(res.pairs, inf));
    try testing.expectEqual([3]u32{ 1, 7, 0 }, betti(res.pairs, 1));
    try testing.expectEqual([3]u32{ 6, 0, 0 }, betti(res.pairs, 0));
}

test "torus surface" {
    // 3x3 periodic grid, each square split along the same diagonal: the
    // minimal-style 9-vertex torus (V=9, E=27, F=18).
    const a = testing.allocator;
    var set: std.AutoHashMapUnmanaged([4]u32, void) = .empty;
    defer set.deinit(a);
    const g = 3;
    for (0..g) |i| {
        for (0..g) |j| {
            const v00: u32 = @intCast(i * g + j);
            const v10: u32 = @intCast(((i + 1) % g) * g + j);
            const v01: u32 = @intCast(i * g + (j + 1) % g);
            const v11: u32 = @intCast(((i + 1) % g) * g + (j + 1) % g);
            try addWithFaces(a, &set, &.{ v00, v10, v11 });
            try addWithFaces(a, &set, &.{ v00, v01, v11 });
        }
    }
    const s = try setToSimplices(a, &set);
    defer a.free(s);
    for (s) |*x| x.value = @floatFromInt(x.dim);
    sortFiltration(s);
    try testing.expectEqual(@as(usize, 9 + 27 + 18), s.len);

    var res = try compute(a, s);
    defer res.deinit(a);
    try testing.expectEqual([3]u32{ 1, 2, 1 }, betti(res.pairs, inf));
    try testing.expectEqual([4]u32{ 1, 2, 1, 0 }, essentialCounts(res.pairs));
}

test "errors" {
    const a = testing.allocator;
    // Edge before one of its vertices.
    try testing.expectError(error.MissingFace, compute(a, &.{
        sx(&.{0}, 0), sx(&.{ 0, 1 }, 0), sx(&.{1}, 0),
    }));
    // Triangle with a missing edge.
    try testing.expectError(error.MissingFace, compute(a, &.{
        sx(&.{0}, 0),      sx(&.{1}, 0),      sx(&.{2}, 0),
        sx(&.{ 0, 1 }, 0), sx(&.{ 0, 2 }, 0), sx(&.{ 0, 1, 2 }, 0),
    }));
    try testing.expectError(error.DuplicateSimplex, compute(a, &.{ sx(&.{0}, 0), sx(&.{0}, 1) }));
    try testing.expectError(error.InvalidSimplex, compute(a, &.{
        sx(&.{0}, 0), sx(&.{1}, 0), sx(&.{ 1, 0 }, 0),
    }));
    try testing.expectError(error.InvalidSimplex, compute(a, &.{
        .{ .dim = 4, .vertices = .{ 0, 1, 2, 3 }, .value = 0 },
    }));
}

// --- helpers for generated complexes ---

/// Insert the simplex and all of its non-empty faces into `set`.
fn addWithFaces(a: Allocator, set: *std.AutoHashMapUnmanaged([4]u32, void), verts: []const u32) !void {
    const n = verts.len;
    var mask: u32 = 1;
    while (mask < (@as(u32, 1) << @intCast(n))) : (mask += 1) {
        var key: [4]u32 = @splat(no_vertex);
        var m: usize = 0;
        for (0..n) |k| {
            if (mask & (@as(u32, 1) << @intCast(k)) != 0) {
                key[m] = verts[k];
                m += 1;
            }
        }
        std.sort.insertion(u32, key[0..m], {}, std.sort.asc(u32));
        try set.put(a, key, {});
    }
}

fn setToSimplices(a: Allocator, set: *const std.AutoHashMapUnmanaged([4]u32, void)) ![]Simplex {
    const out = try a.alloc(Simplex, set.count());
    var it = set.keyIterator();
    var i: usize = 0;
    while (it.next()) |key| : (i += 1) {
        var dim: u8 = 0;
        while (dim < 3 and key[dim + 1] != no_vertex) dim += 1;
        out[i] = .{ .dim = dim, .vertices = key.*, .value = 0 };
    }
    return out;
}

/// Lower-star filtration: value of a simplex = max of its vertex values.
fn assignLowerStar(simplices: []Simplex, vertex_values: []const f64) void {
    for (simplices) |*s| {
        var v: f64 = -inf;
        for (s.vertices[0 .. @as(usize, s.dim) + 1]) |vi| v = @max(v, vertex_values[vi]);
        s.value = v;
    }
}

fn eulerCharacteristic(simplices: []const Simplex) i64 {
    var chi: i64 = 0;
    for (simplices) |s| chi += if (s.dim % 2 == 0) 1 else -1;
    return chi;
}

fn componentCount(a: Allocator, simplices: []const Simplex, n_vertices: usize) !u32 {
    const parent = try a.alloc(u32, n_vertices);
    defer a.free(parent);
    for (parent, 0..) |*p, i| p.* = @intCast(i);
    var count: u32 = 0;
    for (simplices) |s| {
        if (s.dim == 0) count += 1;
    }
    for (simplices) |s| {
        if (s.dim != 1) continue;
        var x = s.vertices[0];
        while (parent[x] != x) x = parent[x];
        var y = s.vertices[1];
        while (parent[y] != y) y = parent[y];
        if (x != y) {
            parent[x] = y;
            count -= 1;
        }
    }
    return count;
}

/// Random flag-like complex on `nv` vertices: random edges, then triangles and
/// tetrahedra whose boundaries are present, each kept with some probability.
/// Values are coarse (many ties): random on vertices, max of faces plus a
/// random non-negative bump on higher simplices.
fn randomComplex(a: Allocator, rng: std.Random, nv: u32, p_edge: f64, p_fill: f64) ![]Simplex {
    var list: std.ArrayList(Simplex) = .empty;
    errdefer list.deinit(a);
    var val: std.AutoHashMapUnmanaged([4]u32, f64) = .empty;
    defer val.deinit(a);

    const Bump = struct {
        fn get(r: std.Random) f64 {
            return if (r.boolean()) 0 else @floatFromInt(r.uintLessThan(u32, 3));
        }
    };

    for (0..nv) |i| {
        const s = sx(&.{@intCast(i)}, @floatFromInt(rng.uintLessThan(u32, 4)));
        try val.put(a, s.vertices, s.value);
        try list.append(a, s);
    }
    for (0..nv) |i| {
        for (i + 1..nv) |j| {
            if (rng.float(f64) >= p_edge) continue;
            const vi = val.get(sx(&.{@intCast(i)}, 0).vertices).?;
            const vj = val.get(sx(&.{@intCast(j)}, 0).vertices).?;
            const s = sx(&.{ @intCast(i), @intCast(j) }, @max(vi, vj) + Bump.get(rng));
            try val.put(a, s.vertices, s.value);
            try list.append(a, s);
        }
    }
    for (0..nv) |i| {
        for (i + 1..nv) |j| {
            for (j + 1..nv) |k| {
                const t = [3]u32{ @intCast(i), @intCast(j), @intCast(k) };
                const e0 = val.get(sx(&.{ t[0], t[1] }, 0).vertices) orelse continue;
                const e1 = val.get(sx(&.{ t[0], t[2] }, 0).vertices) orelse continue;
                const e2 = val.get(sx(&.{ t[1], t[2] }, 0).vertices) orelse continue;
                if (rng.float(f64) >= p_fill) continue;
                const s = sx(&t, @max(e0, @max(e1, e2)) + Bump.get(rng));
                try val.put(a, s.vertices, s.value);
                try list.append(a, s);
            }
        }
    }
    for (0..nv) |i| {
        for (i + 1..nv) |j| {
            for (j + 1..nv) |k| {
                for (k + 1..nv) |l| {
                    const t = [4]u32{ @intCast(i), @intCast(j), @intCast(k), @intCast(l) };
                    const f0 = val.get(sx(&.{ t[0], t[1], t[2] }, 0).vertices) orelse continue;
                    const f1 = val.get(sx(&.{ t[0], t[1], t[3] }, 0).vertices) orelse continue;
                    const f2 = val.get(sx(&.{ t[0], t[2], t[3] }, 0).vertices) orelse continue;
                    const f3 = val.get(sx(&.{ t[1], t[2], t[3] }, 0).vertices) orelse continue;
                    if (rng.float(f64) >= p_fill) continue;
                    try list.append(a, sx(&t, @max(@max(f0, f1), @max(f2, f3)) + Bump.get(rng)));
                }
            }
        }
    }
    return list.toOwnedSlice(a);
}

fn expectPairsEqual(expected: []const Pair, actual: []const Pair) !void {
    try testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |e, x| {
        try testing.expectEqual(e.dim, x.dim);
        try testing.expectEqual(e.birth, x.birth);
        try testing.expectEqual(e.death, x.death);
        try testing.expectEqual(e.birth_simplex, x.birth_simplex);
        try testing.expectEqual(e.death_simplex, x.death_simplex);
    }
}

test "random complexes: Euler characteristic, components, twist vs naive" {
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x7a746f706f);
    const rng = prng.random();

    var saw_h1 = false;
    var saw_h2 = false;
    var saw_finite_h2 = false;
    for (0..300) |_| {
        const nv = 3 + rng.uintLessThan(u32, 12);
        const p_edge = 0.2 + 0.7 * rng.float(f64);
        const p_fill = 0.3 + 0.7 * rng.float(f64);
        const s = try randomComplex(a, rng, nv, p_edge, p_fill);
        defer a.free(s);
        sortFiltration(s);

        var res = try compute(a, s);
        defer res.deinit(a);
        var ref = try reduce(a, s, .naive, .{});
        defer ref.deinit(a);

        try expectSorted(res.pairs);
        try expectPairsEqual(ref.pairs, res.pairs);

        // Every simplex is exactly one of: birth, death.
        var n_finite: usize = 0;
        for (res.pairs) |p| {
            try testing.expectEqual(s[p.birth_simplex].dim, p.dim);
            try testing.expectEqual(s[p.birth_simplex].value, p.birth);
            if (p.isEssential()) {
                try testing.expectEqual(inf, p.death);
            } else {
                n_finite += 1;
                try testing.expectEqual(p.dim + 1, s[p.death_simplex].dim);
                try testing.expectEqual(s[p.death_simplex].value, p.death);
                try testing.expect(p.birth <= p.death);
                try testing.expect(p.birth_simplex < p.death_simplex);
                if (p.dim == 2) saw_finite_h2 = true;
            }
        }
        try testing.expectEqual(s.len, res.pairs.len + n_finite);

        const ess = essentialCounts(res.pairs);
        const b = betti(res.pairs, inf);
        try testing.expectEqual([3]u32{ ess[0], ess[1], ess[2] }, b);
        const alt = @as(i64, ess[0]) - @as(i64, ess[1]) + @as(i64, ess[2]) - @as(i64, ess[3]);
        try testing.expectEqual(eulerCharacteristic(s), alt);
        try testing.expectEqual(try componentCount(a, s, nv), b[0]);
        if (b[1] > 0) saw_h1 = true;
        if (b[2] > 0) saw_h2 = true;

        // Euler characteristic of every sublevel set (values are small integers).
        var t: f64 = 0;
        while (t <= 10) : (t += 1) {
            var m: usize = 0;
            while (m < s.len and s[m].value <= t) m += 1;
            var sub = try compute(a, s[0..m]);
            defer sub.deinit(a);
            const sub_ess = essentialCounts(sub.pairs);
            const bt = betti(res.pairs, t);
            try testing.expectEqual([3]u32{ sub_ess[0], sub_ess[1], sub_ess[2] }, bt);
        }
    }
    // The generator must actually exercise higher homology.
    try testing.expect(saw_h1 and saw_h2 and saw_finite_h2);
}

test "kept cycles: twist columns equal the plain reduction's" {
    // Clearing only skips columns that reduce to zero, and columns of
    // different dimensions never interact, so the kept reduced columns are
    // exactly those of the plain left-to-right reduction.
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x6379636c6573);
    const rng = prng.random();
    var n_cycles: usize = 0;
    for (0..100) |_| {
        const nv = 4 + rng.uintLessThan(u32, 10);
        const s = try randomComplex(a, rng, nv, 0.3 + 0.6 * rng.float(f64), 0.3 + 0.7 * rng.float(f64));
        defer a.free(s);
        sortFiltration(s);
        var res = try computeWithOptions(a, s, .{ .keep_cycles = true });
        defer res.deinit(a);
        var ref = try reduce(a, s, .naive, .{ .keep_cycles = true });
        defer ref.deinit(a);
        try testing.expectEqualSlices(u32, ref.cycles.births, res.cycles.births);
        for (res.pairs) |p| {
            const col = res.cycles.get(p.birth_simplex);
            if ((p.dim != 1 and p.dim != 2) or p.isEssential()) {
                try testing.expect(col == null);
                continue;
            }
            n_cycles += 1;
            try testing.expectEqualSlices(u32, ref.cycles.get(p.birth_simplex).?, col.?);
            try testing.expectEqual(p.birth_simplex, col.?[col.?.len - 1]);
        }
    }
    try testing.expect(n_cycles > 100);
}

/// Freudenthal triangulation of a g^3 vertex grid (a solid cube).
fn gridComplex(a: Allocator, g: u32) ![]Simplex {
    var set: std.AutoHashMapUnmanaged([4]u32, void) = .empty;
    defer set.deinit(a);
    const perms = [6][3]u32{
        .{ 0, 1, 2 }, .{ 0, 2, 1 }, .{ 1, 0, 2 },
        .{ 1, 2, 0 }, .{ 2, 0, 1 }, .{ 2, 1, 0 },
    };
    const stride = [3]u32{ 1, g, g * g };
    var x: u32 = 0;
    while (x + 1 < g) : (x += 1) {
        var y: u32 = 0;
        while (y + 1 < g) : (y += 1) {
            var z: u32 = 0;
            while (z + 1 < g) : (z += 1) {
                const base = x + y * g + z * g * g;
                for (perms) |p| {
                    var tet: [4]u32 = undefined;
                    tet[0] = base;
                    for (p, 1..) |axis, k| tet[k] = tet[k - 1] + stride[axis];
                    try addWithFaces(a, &set, &tet);
                }
            }
        }
    }
    return setToSimplices(a, &set);
}

test "solid grid with random lower-star filtration is contractible" {
    const a = testing.allocator;
    const g = 7;
    const s = try gridComplex(a, g);
    defer a.free(s);

    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    const vals = try a.alloc(f64, g * g * g);
    defer a.free(vals);
    for (vals) |*v| v.* = rng.float(f64);
    assignLowerStar(s, vals);
    sortFiltration(s);

    var res = try compute(a, s);
    defer res.deinit(a);
    var ref = try reduce(a, s, .naive, .{});
    defer ref.deinit(a);
    try expectPairsEqual(ref.pairs, res.pairs);
    try expectSorted(res.pairs);

    try testing.expectEqual(@as(i64, 1), eulerCharacteristic(s));
    try testing.expectEqual([3]u32{ 1, 0, 0 }, betti(res.pairs, inf));
    try testing.expectEqual([4]u32{ 1, 0, 0, 0 }, essentialCounts(res.pairs));
    // Below every vertex value nothing exists yet.
    try testing.expectEqual([3]u32{ 0, 0, 0 }, betti(res.pairs, -1));
}

// --- Z/p coefficients ---

fn computeModP(a: Allocator, s: []const Simplex, p: u16) Error!Result {
    return computeWithOptions(a, s, .{ .coefficient = p });
}

test "coefficient validation" {
    const a = testing.allocator;
    const s = [_]Simplex{ sx(&.{0}, 0), sx(&.{1}, 0), sx(&.{ 0, 1 }, 1) };
    for ([_]u16{ 0, 1, 4, 9, 15, 25, 32767, 32771, 65535 }) |p| {
        try testing.expect(!isValidCoefficient(p));
        try testing.expectError(error.InvalidCoefficient, computeModP(a, &s, p));
    }
    for ([_]u16{ 2, 3, 5, 7, 11, 13, 97, 32749 }) |p| {
        try testing.expect(isValidCoefficient(p));
        var res = try computeModP(a, &s, p);
        defer res.deinit(a);
        try testing.expectEqual(@as(usize, 2), res.pairs.len);
    }
    try testing.expectError(error.UnsupportedOption, computeWithOptions(a, &s, .{ .coefficient = 3, .keep_cycles = true }));
    var res = try computeWithOptions(a, &s, .{ .coefficient = 2, .keep_cycles = true });
    res.deinit(a);
}

test "inverse modulo a prime" {
    for ([_]u32{ 2, 3, 5, 7, 13, 32749 }) |p| {
        var c: u32 = 1;
        while (c < p) : (c += if (p > 100) 97 else 1) {
            try testing.expectEqual(@as(u32, 1), (c * inverse(c, p)) % p);
        }
    }
}

/// The Z/p pairs of `s` equal its Z/2 pairs, simplex indices included.
fn expectSameAsZ2(a: Allocator, s: []const Simplex, p: u16) !void {
    var z2 = try compute(a, s);
    defer z2.deinit(a);
    var zp = try computeModP(a, s, p);
    defer zp.deinit(a);
    try expectPairsEqual(z2.pairs, zp.pairs);
}

test "Z/p equals Z/2 on torsion-free complexes" {
    const a = testing.allocator;
    for ([_]u16{ 3, 7, 32749 }) |p| {
        const tet = tetrahedron(true);
        try expectSameAsZ2(a, &tet, p);
        try expectSameAsZ2(a, tet[0..14], p);

        var tri = [_]Simplex{
            sx(&.{0}, 0),         sx(&.{1}, 0),      sx(&.{2}, 0),
            sx(&.{ 0, 1 }, 1),    sx(&.{ 0, 2 }, 2), sx(&.{ 1, 2 }, 3),
            sx(&.{ 0, 1, 2 }, 5),
        };
        sortFiltration(&tri);
        try expectSameAsZ2(a, &tri, p);

        const torus = try gridSurface(a, 3, false);
        defer a.free(torus);
        try expectSameAsZ2(a, torus, p);

        // A random lower-star filtration of a solid triangulated cube.
        const g = 6;
        const grid = try gridComplex(a, g);
        defer a.free(grid);
        var prng = std.Random.DefaultPrng.init(p);
        const vals = try a.alloc(f64, g * g * g);
        defer a.free(vals);
        for (vals) |*v| v.* = prng.random().float(f64);
        assignLowerStar(grid, vals);
        sortFiltration(grid);
        try expectSameAsZ2(a, grid, p);
    }
}

test "Z/p random complexes: twist vs naive, Euler characteristic, sublevel Betti numbers" {
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x7a2f70);
    const rng = prng.random();
    for (0..150) |iter| {
        const nv = 3 + rng.uintLessThan(u32, 12);
        const s = try randomComplex(a, rng, nv, 0.2 + 0.7 * rng.float(f64), 0.3 + 0.7 * rng.float(f64));
        defer a.free(s);
        sortFiltration(s);

        // The Z/p reducer with p = 2 must reproduce the Z/2 reducer exactly.
        {
            var z2 = try compute(a, s);
            defer z2.deinit(a);
            var as_p = try reduceModP(a, s, .twist, 2);
            defer as_p.deinit(a);
            try expectPairsEqual(z2.pairs, as_p.pairs);
        }

        const p: u16 = if (iter % 2 == 0) 3 else 7;
        var res = try computeModP(a, s, p);
        defer res.deinit(a);
        var ref = try reduceModP(a, s, .naive, p);
        defer ref.deinit(a);
        try expectSorted(res.pairs);
        try expectPairsEqual(ref.pairs, res.pairs);

        var n_finite: usize = 0;
        for (res.pairs) |pr| {
            try testing.expectEqual(s[pr.birth_simplex].dim, pr.dim);
            if (!pr.isEssential()) {
                n_finite += 1;
                try testing.expectEqual(pr.dim + 1, s[pr.death_simplex].dim);
                try testing.expect(pr.birth_simplex < pr.death_simplex);
            }
        }
        try testing.expectEqual(s.len, res.pairs.len + n_finite);
        const ess = essentialCounts(res.pairs);
        const alt = @as(i64, ess[0]) - @as(i64, ess[1]) + @as(i64, ess[2]) - @as(i64, ess[3]);
        try testing.expectEqual(eulerCharacteristic(s), alt);
        try testing.expectEqual(try componentCount(a, s, nv), ess[0]);

        var t: f64 = 0;
        while (t <= 10) : (t += 1) {
            var m: usize = 0;
            while (m < s.len and s[m].value <= t) m += 1;
            var sub = try computeModP(a, s[0..m], p);
            defer sub.deinit(a);
            const sub_ess = essentialCounts(sub.pairs);
            try testing.expectEqual([3]u32{ sub_ess[0], sub_ess[1], sub_ess[2] }, betti(res.pairs, t));
        }
    }
}

/// Minimal 6-vertex triangulation of the real projective plane, with
/// vertices at 0, edges at 1 and triangles at 2.
fn projectivePlane(a: Allocator) ![]Simplex {
    const triangles = [10][3]u32{
        .{ 0, 1, 2 }, .{ 0, 2, 3 }, .{ 0, 3, 4 }, .{ 0, 4, 5 }, .{ 0, 1, 5 },
        .{ 1, 2, 4 }, .{ 1, 3, 4 }, .{ 1, 3, 5 }, .{ 2, 3, 5 }, .{ 2, 4, 5 },
    };
    var set: std.AutoHashMapUnmanaged([4]u32, void) = .empty;
    defer set.deinit(a);
    for (triangles) |t| try addWithFaces(a, &set, &t);
    const s = try setToSimplices(a, &set);
    for (s) |*x| x.value = @floatFromInt(x.dim);
    sortFiltration(s);
    return s;
}

test "real projective plane: Z/2 sees the torsion, Z/3 does not" {
    const a = testing.allocator;
    const s = try projectivePlane(a);
    defer a.free(s);
    try testing.expectEqual(@as(usize, 6 + 15 + 10), s.len);

    var z2 = try compute(a, s);
    defer z2.deinit(a);
    try testing.expectEqual([4]u32{ 1, 1, 1, 0 }, essentialCounts(z2.pairs));
    try testing.expectEqual([3]u32{ 1, 10, 0 }, betti(z2.pairs, 1));

    for ([_]u16{ 3, 7 }) |p| {
        var zp = try computeModP(a, s, p);
        defer zp.deinit(a);
        try expectSorted(zp.pairs);
        try testing.expectEqual([4]u32{ 1, 0, 0, 0 }, essentialCounts(zp.pairs));
        try testing.expectEqual([3]u32{ 1, 10, 0 }, betti(zp.pairs, 1));
        // 6 H0 pairs, then all 10 H1 classes born at 1 die at 2.
        try testing.expectEqual(@as(usize, 6 + 10), zp.pairs.len);
        for (zp.pairs[6..]) |pr| try expectPair(pr, 1, 1, 2);
    }
}

/// Triangulated g x g grid with the identifications of a torus, or of a
/// Klein bottle if `twisted` (crossing the j seam reflects i). Vertices at
/// 0, edges at 1, triangles at 2.
fn gridSurface(a: Allocator, g: u32, twisted: bool) ![]Simplex {
    const vertex = struct {
        fn f(gg: u32, tw: bool, i: u32, j: u32) u32 {
            var ii = i % gg;
            if (j >= gg and tw) ii = (gg - ii) % gg;
            return ii * gg + j % gg;
        }
    }.f;
    var set: std.AutoHashMapUnmanaged([4]u32, void) = .empty;
    defer set.deinit(a);
    for (0..g) |iu| {
        for (0..g) |ju| {
            const i: u32 = @intCast(iu);
            const j: u32 = @intCast(ju);
            const v00 = vertex(g, twisted, i, j);
            const v10 = vertex(g, twisted, i + 1, j);
            const v01 = vertex(g, twisted, i, j + 1);
            const v11 = vertex(g, twisted, i + 1, j + 1);
            try addWithFaces(a, &set, &.{ v00, v10, v11 });
            try addWithFaces(a, &set, &.{ v00, v01, v11 });
        }
    }
    const s = try setToSimplices(a, &set);
    for (s) |*x| x.value = @floatFromInt(x.dim);
    sortFiltration(s);
    return s;
}

test "Klein bottle: Z/2 and Z/3 Betti numbers differ" {
    const a = testing.allocator;
    const g = 4;
    const s = try gridSurface(a, g, true);
    defer a.free(s);
    try testing.expectEqual(@as(usize, g * g + 3 * g * g + 2 * g * g), s.len);
    try testing.expectEqual(@as(i64, 0), eulerCharacteristic(s));

    var z2 = try compute(a, s);
    defer z2.deinit(a);
    try testing.expectEqual([4]u32{ 1, 2, 1, 0 }, essentialCounts(z2.pairs));
    for ([_]u16{ 3, 7 }) |p| {
        var zp = try computeModP(a, s, p);
        defer zp.deinit(a);
        try testing.expectEqual([4]u32{ 1, 1, 0, 0 }, essentialCounts(zp.pairs));
    }
    // The torus built the same way has no torsion.
    const t = try gridSurface(a, g, false);
    defer a.free(t);
    try expectSameAsZ2(a, t, 3);
}

test "Moebius band: field-dependent pairs with field-independent final homology" {
    // Triangles {i, i+1, i+2} mod 5. The boundary circle (edges {i, i+2})
    // comes first at 1, the core edges at 2, the triangles at 3. The boundary
    // is twice the core in H1, so it dies over Z/2 but survives over Z/3.
    // A Moebius band embeds in R^3, so filtrations of 3D complexes can have
    // field-dependent pairs although every complex in them is torsion-free.
    const a = testing.allocator;
    var list: std.ArrayList(Simplex) = .empty;
    defer list.deinit(a);
    for (0..5) |v| try list.append(a, sx(&.{@intCast(v)}, 0));
    for (0..5) |iu| {
        const i: u32 = @intCast(iu);
        var b = [2]u32{ i, (i + 2) % 5 };
        std.sort.insertion(u32, &b, {}, std.sort.asc(u32));
        try list.append(a, sx(&b, 1));
        var c = [2]u32{ i, (i + 1) % 5 };
        std.sort.insertion(u32, &c, {}, std.sort.asc(u32));
        try list.append(a, sx(&c, 2));
        var t = [3]u32{ i, (i + 1) % 5, (i + 2) % 5 };
        std.sort.insertion(u32, &t, {}, std.sort.asc(u32));
        try list.append(a, sx(&t, 3));
    }
    sortFiltration(list.items);

    var z2 = try compute(a, list.items);
    defer z2.deinit(a);
    var z3 = try computeModP(a, list.items, 3);
    defer z3.deinit(a);
    try testing.expectEqual([4]u32{ 1, 1, 0, 0 }, essentialCounts(z2.pairs));
    try testing.expectEqual([4]u32{ 1, 1, 0, 0 }, essentialCounts(z3.pairs));

    // H1 pairs follow the 5 H0 pairs.
    const h1_z2 = z2.pairs[5..];
    try testing.expectEqual(@as(usize, 6), h1_z2.len);
    try expectPair(h1_z2[0], 1, 1, 3);
    for (h1_z2[1..5]) |pr| try expectPair(pr, 1, 2, 3);
    try expectPair(h1_z2[5], 1, 2, inf);

    const h1_z3 = z3.pairs[5..];
    try testing.expectEqual(@as(usize, 6), h1_z3.len);
    try expectPair(h1_z3[0], 1, 1, inf);
    for (h1_z3[1..]) |pr| try expectPair(pr, 1, 2, 3);
}
