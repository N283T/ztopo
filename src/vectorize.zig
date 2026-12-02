//! Fixed-size summaries of a persistence diagram.
//!
//! Betti curves sample the Betti numbers on a grid of filtration levels;
//! `Stats` condenses the finite pairs of one dimension into a few numbers.
//! Both are the usual inputs of machine-learning models built on persistent
//! homology.

const std = @import("std");
const Allocator = std.mem.Allocator;
const persistence = @import("persistence.zig");

pub const Pair = persistence.Pair;

/// Number of homology dimensions reported (H0, H1, H2).
pub const dims = 3;

pub const Grid = struct {
    lo: f64,
    hi: f64,
    /// Number of sample points, at least 1. With `n == 1` the only sample is
    /// `lo`.
    n: u32,

    pub fn at(self: Grid, i: usize) f64 {
        if (self.n <= 1) return self.lo;
        const t = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(self.n - 1));
        return self.lo + (self.hi - self.lo) * t;
    }

    /// Index of the first sample with value >= `x`, or `n` if there is none.
    fn firstAtLeast(self: Grid, x: f64) usize {
        // Binary search on `at`, so the answer agrees with the values that
        // are printed even when `x` sits on a sample up to rounding.
        var a: usize = 0;
        var b: usize = self.n;
        while (a < b) {
            const m = a + (b - a) / 2;
            if (self.at(m) >= x) b = m else a = m + 1;
        }
        return a;
    }
};

/// Betti numbers at every sample of `grid`: `out[i][d]` counts the pairs of
/// dimension `d` with `birth <= grid.at(i) < death`, which is what
/// `persistence.betti` returns at that level. Caller frees the result.
pub fn bettiCurve(allocator: Allocator, pairs: []const Pair, grid: Grid) Allocator.Error![][dims]u32 {
    std.debug.assert(grid.n >= 1 and grid.hi >= grid.lo);
    const n: usize = grid.n;
    // Difference array: +1 where a class appears, -1 where it disappears.
    const delta = try allocator.alloc([dims]i64, n + 1);
    defer allocator.free(delta);
    @memset(delta, @splat(0));
    for (pairs) |p| {
        if (p.dim >= dims) continue;
        const from = grid.firstAtLeast(p.birth);
        // Alive at samples with value < death: up to the first sample >= death.
        const to = if (p.isEssential()) n else grid.firstAtLeast(p.death);
        if (from >= to) continue;
        delta[from][p.dim] += 1;
        delta[to][p.dim] -= 1;
    }
    const out = try allocator.alloc([dims]u32, n);
    var acc: [dims]i64 = @splat(0);
    for (out, delta[0..n]) |*o, d| {
        for (0..dims) |k| {
            acc[k] += d[k];
            o[k] = @intCast(acc[k]);
        }
    }
    return out;
}

/// Summary of the finite pairs of one dimension.
pub const Stats = struct {
    /// Finite pairs with persistence above the threshold.
    count: u32 = 0,
    /// Essential classes (never die).
    essential: u32 = 0,
    total_persistence: f64 = 0.0,
    max_persistence: f64 = 0.0,
    mean_birth: f64 = 0.0,
    mean_death: f64 = 0.0,
    /// Shannon entropy of the persistence values normalised to sum 1
    /// (natural logarithm); 0 when there are no pairs.
    entropy: f64 = 0.0,

    pub fn meanPersistence(self: Stats) f64 {
        return if (self.count == 0) 0.0 else self.total_persistence / @as(f64, @floatFromInt(self.count));
    }
};

/// Per-dimension statistics of the pairs with `death - birth > min_persistence`.
pub fn stats(pairs: []const Pair, min_persistence: f64) [dims]Stats {
    var s: [dims]Stats = @splat(.{});
    for (pairs) |p| {
        if (p.dim >= dims) continue;
        const d = &s[p.dim];
        if (p.isEssential()) {
            d.essential += 1;
            continue;
        }
        const life = p.death - p.birth;
        if (!(life > min_persistence)) continue;
        d.count += 1;
        d.total_persistence += life;
        d.max_persistence = @max(d.max_persistence, life);
        d.mean_birth += p.birth;
        d.mean_death += p.death;
    }
    for (&s) |*d| {
        if (d.count == 0) continue;
        const n: f64 = @floatFromInt(d.count);
        d.mean_birth /= n;
        d.mean_death /= n;
    }
    // Entropy needs the totals, so a second pass.
    for (pairs) |p| {
        if (p.dim >= dims or p.isEssential()) continue;
        const life = p.death - p.birth;
        if (!(life > min_persistence) or !(life > 0.0)) continue;
        const d = &s[p.dim];
        const q = life / d.total_persistence;
        d.entropy -= q * @log(q);
    }
    return s;
}

// ===== Tests =====

const testing = std.testing;

fn pair(dim: u8, birth: f64, death: f64) Pair {
    const death_simplex: u32 = if (std.math.isInf(death)) std.math.maxInt(u32) else 0;
    return .{ .dim = dim, .birth = birth, .death = death, .birth_simplex = 0, .death_simplex = death_simplex };
}

test "bettiCurve: half-open lifetimes on the grid" {
    const inf = std.math.inf(f64);
    const pairs = [_]Pair{
        pair(0, -1.0, inf),
        pair(0, -1.0, 0.5),
        pair(1, 1.0, 2.0),
        pair(1, 1.5, 1.6), // falls between samples
        pair(2, 2.0, 3.0),
    };
    const grid: Grid = .{ .lo = -2.0, .hi = 3.0, .n = 6 }; // -2 -1 0 1 2 3
    const curve = try bettiCurve(testing.allocator, &pairs, grid);
    defer testing.allocator.free(curve);
    const expected = [_][dims]u32{
        .{ 0, 0, 0 },
        .{ 2, 0, 0 },
        .{ 2, 0, 0 },
        .{ 1, 1, 0 },
        .{ 1, 0, 1 }, // H1 dies at 2 (excluded), H2 is born at 2 (included)
        .{ 1, 0, 0 },
    };
    try testing.expectEqualSlices([dims]u32, &expected, curve);
}

test "bettiCurve: agrees with persistence.betti at every sample" {
    var state: u64 = 5;
    var pairs: [300]Pair = undefined;
    for (&pairs, 0..) |*p, i| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        const a = @as(f64, @floatFromInt(state >> 40)) / @as(f64, 1 << 24) * 10.0 - 5.0;
        state = state *% 6364136223846793005 +% 1442695040888963407;
        const b = a + @as(f64, @floatFromInt(state >> 40)) / @as(f64, 1 << 24) * 3.0;
        p.* = pair(@intCast(i % 3), a, if (i % 17 == 0) std.math.inf(f64) else b);
    }
    const grid: Grid = .{ .lo = -6.0, .hi = 9.0, .n = 151 };
    const curve = try bettiCurve(testing.allocator, &pairs, grid);
    defer testing.allocator.free(curve);
    for (curve, 0..) |c, i| {
        try testing.expectEqual(persistence.betti(&pairs, grid.at(i)), c);
    }
}

test "bettiCurve: single sample" {
    const pairs = [_]Pair{pair(1, 0.0, 1.0)};
    const curve = try bettiCurve(testing.allocator, &pairs, .{ .lo = 0.5, .hi = 0.5, .n = 1 });
    defer testing.allocator.free(curve);
    try testing.expectEqual([dims]u32{ 0, 1, 0 }, curve[0]);
}

test "stats: totals, means and entropy" {
    const inf = std.math.inf(f64);
    const pairs = [_]Pair{
        pair(0, 0.0, inf),
        pair(1, 0.0, 1.0),
        pair(1, 1.0, 4.0),
        pair(1, 2.0, 2.0005), // below the threshold
    };
    const s = stats(&pairs, 1e-3);
    try testing.expectEqual(@as(u32, 1), s[0].essential);
    try testing.expectEqual(@as(u32, 0), s[0].count);
    try testing.expectEqual(@as(u32, 2), s[1].count);
    try testing.expectApproxEqAbs(@as(f64, 4.0), s[1].total_persistence, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 3.0), s[1].max_persistence, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 2.0), s[1].meanPersistence(), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.5), s[1].mean_birth, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 2.5), s[1].mean_death, 1e-12);
    // Persistence 1 and 3: -(1/4 ln 1/4 + 3/4 ln 3/4).
    try testing.expectApproxEqAbs(@as(f64, 0.5623351446188083), s[1].entropy, 1e-12);
    try testing.expectEqual(@as(f64, 0.0), s[2].entropy);
}
