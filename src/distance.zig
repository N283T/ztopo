//! Distances between persistence diagrams.
//!
//! Every function compares the pairs of one homology dimension `dim` of two
//! diagrams and ignores the pairs of other dimensions. Points are compared
//! with the L-infinity ground metric, as in GUDHI and Hera, and any point
//! may be matched to the diagonal at cost `(death - birth) / 2`, its
//! L-infinity distance to the diagonal. Pairs with `death == birth` lie on
//! the diagonal and never change a distance.
//!
//! Essential pairs (`Pair.isEssential()`) can only be matched to essential
//! pairs of the other diagram. They are matched by sorted birth, which is
//! optimal for every distance here because the cost between two of them is
//! `|birth - birth'|`. When the two diagrams have different numbers of
//! essential pairs in `dim` there is no finite matching and the distance is
//! `+inf`.
//!
//! An empty diagram is allowed: the distance to it is the cost of sending
//! every point to the diagonal (and `+inf` if the other diagram has an
//! essential pair).

const std = @import("std");
const Allocator = std.mem.Allocator;
const persistence = @import("persistence.zig");

pub const Pair = persistence.Pair;

const inf = std.math.inf(f64);

/// Largest number of finite off-diagonal points (both diagrams together)
/// that `wasserstein` accepts. The assignment problem has that many rows,
/// and the solver takes O(rows^3) time in the worst case and needs
/// 8 n m bytes for the costs. In ReleaseFast on random diagrams that is
/// about 0.4 s at 2000 rows (two diagrams of 1000 points) and 2-3 s and
/// 32 MB at this limit, growing eightfold for every doubling beyond it.
/// Larger diagrams should use `slicedWasserstein`.
pub const max_wasserstein_points: usize = 4000;

pub const WassersteinError = Allocator.Error || error{TooLarge};

/// Exact bottleneck distance between the `dim` pairs of `a` and `b`: the
/// smallest `t` such that the points can be matched with every matched pair
/// (or point and diagonal) at L-infinity distance at most `t`.
///
/// The answer is one of the pairwise coordinate differences or half
/// persistences. A randomised search over that candidate set, which is
/// counted and sampled from sorted coordinates in O(n log n) without
/// listing its O(n^2) members, narrows it in expected O(log n) rounds to
/// O(n) values that are then bisected. Every round is a matching test by
/// Hopcroft-Karp, whose neighbour queries remove points from 2-d trees, so
/// no edge list is built and memory stays O(n). A test has O(sqrt(n))
/// phases of O(n log^2 n + n sqrt(n)) each, so the worst case is
/// O(n^2 log n) overall; in practice about 0.2 s for two diagrams of
/// 5000 points in ReleaseFast.
pub fn bottleneck(allocator: Allocator, a: []const Pair, b: []const Pair, dim: u8) Allocator.Error!f64 {
    var sa = try Diagram.init(allocator, a, dim);
    defer sa.deinit(allocator);
    var sb = try Diagram.init(allocator, b, dim);
    defer sb.deinit(allocator);
    if (sa.essential.len != sb.essential.len) return inf;
    var essential: f64 = 0.0;
    for (sa.essential, sb.essential) |x, y| essential = @max(essential, @abs(x - y));
    return @max(essential, try bottleneckFinite(allocator, sa.points, sb.points));
}

/// Exact q-Wasserstein distance between the `dim` pairs of `a` and `b`:
/// `(min over matchings of the sum of cost^q)^(1/q)` with L-infinity costs.
/// `q >= 1`; 1 and 2 are the usual choices. Solved as a dense assignment
/// problem (Hungarian method with potentials), O((n + m)^3) time and
/// O(n m) memory for `n` and `m` finite off-diagonal points. Returns
/// `error.TooLarge` when `n + m > max_wasserstein_points`.
pub fn wasserstein(allocator: Allocator, a: []const Pair, b: []const Pair, dim: u8, q: f64) WassersteinError!f64 {
    std.debug.assert(q >= 1.0);
    var sa = try Diagram.init(allocator, a, dim);
    defer sa.deinit(allocator);
    var sb = try Diagram.init(allocator, b, dim);
    defer sb.deinit(allocator);
    if (sa.essential.len != sb.essential.len) return inf;
    if (sa.points.len + sb.points.len > max_wasserstein_points) return error.TooLarge;
    var total: f64 = 0.0;
    for (sa.essential, sb.essential) |x, y| total += power(@abs(x - y), q);
    total += try assignmentCost(allocator, sa.points, sb.points, q);
    return if (q == 1.0) total else std.math.pow(f64, total, 1.0 / q);
}

/// Sliced Wasserstein distance (Carriere, Cuturi and Oudot 2017) between the
/// `dim` pairs of `a` and `b`, with `directions >= 1` equally spaced
/// directions in [-pi/2, pi/2). Each diagram is completed with the diagonal
/// projections of the other's points, both are projected on every
/// direction, and the 1-d Wasserstein distances of the sorted projections
/// are averaged; this is GUDHI's `SlicedWassersteinDistance`. The essential
/// pairs add their exact 1-Wasserstein cost, the sum of `|birth - birth'|`.
/// O(directions * (n + m) log(n + m)) time, O(n + m) memory, so it suits
/// diagrams too large for `wasserstein`. It approximates neither of the
/// other distances, but is equivalent to the 1-Wasserstein distance up to
/// constants that depend on the number of points.
pub fn slicedWasserstein(allocator: Allocator, a: []const Pair, b: []const Pair, dim: u8, directions: u32) Allocator.Error!f64 {
    std.debug.assert(directions >= 1);
    var sa = try Diagram.init(allocator, a, dim);
    defer sa.deinit(allocator);
    var sb = try Diagram.init(allocator, b, dim);
    defer sb.deinit(allocator);
    if (sa.essential.len != sb.essential.len) return inf;
    var essential: f64 = 0.0;
    for (sa.essential, sb.essential) |x, y| essential += @abs(x - y);

    const n = sa.points.len + sb.points.len;
    if (n == 0) return essential;
    const xs = try allocator.alloc(f64, 2 * n);
    defer allocator.free(xs);
    const ys = xs[n..];
    var sum: f64 = 0.0;
    for (0..directions) |k| {
        const theta = -std.math.pi / 2.0 + std.math.pi * @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(directions));
        const c = @cos(theta);
        const s = @sin(theta);
        project(xs[0..n], sa.points, sb.points, c, s);
        project(ys, sb.points, sa.points, c, s);
        std.mem.sortUnstable(f64, xs[0..n], {}, std.sort.asc(f64));
        std.mem.sortUnstable(f64, ys, {}, std.sort.asc(f64));
        var l1: f64 = 0.0;
        for (xs[0..n], ys) |x, y| l1 += @abs(x - y);
        sum += l1;
    }
    return sum / @as(f64, @floatFromInt(directions)) + essential;
}

/// Projections of `own` and of the diagonal projections of `other`.
fn project(out: []f64, own: []const Point, other: []const Point, c: f64, s: f64) void {
    for (own, out[0..own.len]) |p, *o| o.* = p.b * c + p.d * s;
    for (other, out[own.len..]) |p, *o| o.* = (p.b + p.d) / 2.0 * (c + s);
}

fn power(x: f64, q: f64) f64 {
    if (q == 1.0) return x;
    if (q == 2.0) return x * x;
    return std.math.pow(f64, x, q);
}

const Point = struct {
    b: f64,
    d: f64,

    /// L-infinity distance to the diagonal.
    fn half(p: Point) f64 {
        return (p.d - p.b) * 0.5;
    }

    fn dist(p: Point, o: Point) f64 {
        return @max(@abs(p.b - o.b), @abs(p.d - o.d));
    }

    /// Same rounding as `dist`, so that tests at a candidate value agree
    /// with the candidate exactly.
    fn within(p: Point, o: Point, t: f64) bool {
        return @abs(p.b - o.b) <= t and @abs(p.d - o.d) <= t;
    }
};

/// The pairs of one dimension: finite off-diagonal points and the sorted
/// births of the essential pairs.
const Diagram = struct {
    points: []Point,
    essential: []f64,

    fn init(allocator: Allocator, pairs: []const Pair, dim: u8) Allocator.Error!Diagram {
        var n_points: usize = 0;
        var n_essential: usize = 0;
        for (pairs) |p| {
            if (p.dim != dim) continue;
            if (p.isEssential()) {
                n_essential += 1;
            } else if (p.death > p.birth) {
                n_points += 1;
            }
        }
        const points = try allocator.alloc(Point, n_points);
        errdefer allocator.free(points);
        const essential = try allocator.alloc(f64, n_essential);
        var i: usize = 0;
        var j: usize = 0;
        for (pairs) |p| {
            if (p.dim != dim) continue;
            if (p.isEssential()) {
                essential[j] = p.birth;
                j += 1;
            } else if (p.death > p.birth) {
                points[i] = .{ .b = p.birth, .d = p.death };
                i += 1;
            }
        }
        std.mem.sortUnstable(f64, essential, {}, std.sort.asc(f64));
        return .{ .points = points, .essential = essential };
    }

    fn deinit(self: *Diagram, allocator: Allocator) void {
        allocator.free(self.points);
        allocator.free(self.essential);
        self.* = undefined;
    }
};

// ===== Bottleneck =====

fn bottleneckFinite(allocator: Allocator, a: []const Point, b: []const Point) Allocator.Error!f64 {
    if (a.len + b.len == 0) return 0.0;
    var cand = try Candidates.init(allocator, a, b);
    defer cand.deinit(allocator);
    var m = try Matcher.init(allocator, a, b);
    defer m.deinit(allocator);

    // Invariant: `hi` is feasible, `lo` is not (or below every candidate),
    // and the answer is `hi` or a candidate strictly between the two.
    // Sending everything to the diagonal is feasible at the largest half
    // persistence.
    var hi = cand.halves[cand.halves.len - 1];
    var lo: f64 = -1.0;
    var prng = std.Random.DefaultPrng.init(0x5eed_d157);
    const random = prng.random();
    const small = 8 * (a.len + b.len) + 64;
    while (true) {
        const count = cand.count(lo, hi);
        if (count <= small) break;
        const pivot = cand.nth(lo, hi, random.uintLessThan(usize, count));
        if (m.feasible(pivot)) hi = pivot else lo = pivot;
    }

    var list: std.ArrayList(f64) = .empty;
    defer list.deinit(allocator);
    try cand.collect(allocator, lo, hi, &list);
    std.mem.sortUnstable(f64, list.items, {}, std.sort.asc(f64));
    var x: usize = 0;
    var y: usize = list.items.len;
    while (x < y) {
        const mid = x + (y - x) / 2;
        if (m.feasible(list.items[mid])) y = mid else x = mid + 1;
    }
    return if (x < list.items.len) list.items[x] else hi;
}

/// The multiset of all values a bottleneck distance can take: half
/// persistences and coordinate differences `|x - y|` between a point of
/// one diagram and a point of the other (an L-infinity distance is the
/// larger of two such differences). The differences are never listed: for
/// a fixed `x` they are monotone on either side of `x` in the sorted `y`,
/// so the ones in an interval form two index ranges found by bisection.
const Candidates = struct {
    halves: []f64,
    a_birth: []f64,
    b_birth: []f64,
    a_death: []f64,
    b_death: []f64,

    fn init(allocator: Allocator, a: []const Point, b: []const Point) Allocator.Error!Candidates {
        const buf = try allocator.alloc(f64, 3 * (a.len + b.len));
        const halves = buf[0 .. a.len + b.len];
        const a_birth = buf[a.len + b.len ..][0..a.len];
        const b_birth = a_birth.ptr[a.len..][0..b.len];
        const a_death = b_birth.ptr[b.len..][0..a.len];
        const b_death = a_death.ptr[a.len..][0..b.len];
        for (a, 0..) |p, i| {
            halves[i] = p.half();
            a_birth[i] = p.b;
            a_death[i] = p.d;
        }
        for (b, 0..) |p, i| {
            halves[a.len + i] = p.half();
            b_birth[i] = p.b;
            b_death[i] = p.d;
        }
        for ([_][]f64{ halves, a_birth, b_birth, a_death, b_death }) |s| {
            std.mem.sortUnstable(f64, s, {}, std.sort.asc(f64));
        }
        return .{ .halves = halves, .a_birth = a_birth, .b_birth = b_birth, .a_death = a_death, .b_death = b_death };
    }

    fn deinit(self: *Candidates, allocator: Allocator) void {
        allocator.free(self.halves.ptr[0 .. 3 * self.halves.len]);
        self.* = undefined;
    }

    /// Index ranges of the `y` with `lo < |x - y| < hi`.
    fn row(x: f64, ys: []const f64, lo: f64, hi: f64) [2][2]usize {
        var s: usize = 0;
        var e: usize = ys.len;
        while (s < e) {
            const mid = s + (e - s) / 2;
            if (ys[mid] > x) e = mid else s = mid + 1;
        }
        // Below `s` the difference falls as the index grows, above it rises.
        const p1 = search(ys, 0, s, x, hi, lessThan);
        const p2 = search(ys, 0, s, x, lo, atMost);
        const p3 = search(ys, s, ys.len, x, lo, greaterThan);
        const p4 = search(ys, s, ys.len, x, hi, atLeast);
        return .{ .{ p1, @max(p1, p2) }, .{ p3, @max(p3, p4) } };
    }

    fn lessThan(v: f64, bound: f64) bool {
        return v < bound;
    }
    fn atMost(v: f64, bound: f64) bool {
        return v <= bound;
    }
    fn greaterThan(v: f64, bound: f64) bool {
        return v > bound;
    }
    fn atLeast(v: f64, bound: f64) bool {
        return v >= bound;
    }

    /// First index in `[from, to)` where `pred(|x - ys[j]|, bound)` holds;
    /// `pred` must go from false to true along the range.
    fn search(ys: []const f64, from: usize, to: usize, x: f64, bound: f64, comptime pred: fn (f64, f64) bool) usize {
        var s = from;
        var e = to;
        while (s < e) {
            const mid = s + (e - s) / 2;
            if (pred(@abs(x - ys[mid]), bound)) e = mid else s = mid + 1;
        }
        return s;
    }

    fn halvesRange(self: Candidates, lo: f64, hi: f64) [2]usize {
        var s: usize = 0;
        var e: usize = self.halves.len;
        while (s < e) {
            const mid = s + (e - s) / 2;
            if (self.halves[mid] > lo) e = mid else s = mid + 1;
        }
        const from = s;
        e = self.halves.len;
        while (s < e) {
            const mid = s + (e - s) / 2;
            if (self.halves[mid] >= hi) e = mid else s = mid + 1;
        }
        return .{ from, s };
    }

    fn count(self: Candidates, lo: f64, hi: f64) usize {
        const h = self.halvesRange(lo, hi);
        var total = h[1] - h[0];
        for ([_][2][]const f64{ .{ self.a_birth, self.b_birth }, .{ self.a_death, self.b_death } }) |xy| {
            for (xy[0]) |x| {
                for (row(x, xy[1], lo, hi)) |r| total += r[1] - r[0];
            }
        }
        return total;
    }

    /// The `k`-th candidate in `(lo, hi)` in an arbitrary but fixed order.
    fn nth(self: Candidates, lo: f64, hi: f64, k: usize) f64 {
        var left = k;
        const h = self.halvesRange(lo, hi);
        if (left < h[1] - h[0]) return self.halves[h[0] + left];
        left -= h[1] - h[0];
        for ([_][2][]const f64{ .{ self.a_birth, self.b_birth }, .{ self.a_death, self.b_death } }) |xy| {
            for (xy[0]) |x| {
                for (row(x, xy[1], lo, hi)) |r| {
                    if (left < r[1] - r[0]) return @abs(x - xy[1][r[0] + left]);
                    left -= r[1] - r[0];
                }
            }
        }
        unreachable;
    }

    fn collect(self: Candidates, allocator: Allocator, lo: f64, hi: f64, out: *std.ArrayList(f64)) Allocator.Error!void {
        const h = self.halvesRange(lo, hi);
        try out.appendSlice(allocator, self.halves[h[0]..h[1]]);
        for ([_][2][]const f64{ .{ self.a_birth, self.b_birth }, .{ self.a_death, self.b_death } }) |xy| {
            for (xy[0]) |x| {
                for (row(x, xy[1], lo, hi)) |r| {
                    for (xy[1][r[0]..r[1]]) |y| try out.append(allocator, @abs(x - y));
                }
            }
        }
    }
};

const none = std.math.maxInt(u32);
const none_index = std.math.maxInt(usize);

/// 2-d tree over points that supports "remove and return any point within
/// L-infinity distance t of x". A node is the median of its index range,
/// so the tree needs no pointers; a node is identified by its median index.
/// Removed points are tracked by per-subtree counts, so a search never
/// descends into an emptied subtree and the cost of removing every point
/// once is amortised over the searches that found them.
const KdTree = struct {
    const Item = struct { p: Point, id: u32 };
    const Box = struct { b0: f64, b1: f64, d0: f64, d1: f64 };

    items: []Item,
    boxes: []Box,
    size: []u32,
    alive_count: []u32,
    alive: []bool,

    fn init(allocator: Allocator, capacity: usize) Allocator.Error!KdTree {
        const items = try allocator.alloc(Item, capacity);
        errdefer allocator.free(items);
        const boxes = try allocator.alloc(Box, capacity);
        errdefer allocator.free(boxes);
        const counts = try allocator.alloc(u32, 2 * capacity);
        errdefer allocator.free(counts);
        const alive = try allocator.alloc(bool, capacity);
        return .{ .items = items, .boxes = boxes, .size = counts[0..capacity], .alive_count = counts[capacity..], .alive = alive };
    }

    fn deinit(self: *KdTree, allocator: Allocator) void {
        allocator.free(self.items);
        allocator.free(self.boxes);
        allocator.free(self.size.ptr[0 .. 2 * self.size.len]);
        allocator.free(self.alive);
        self.* = undefined;
    }

    fn byBirth(_: void, x: Item, y: Item) bool {
        return x.p.b < y.p.b;
    }
    fn byDeath(_: void, x: Item, y: Item) bool {
        return x.p.d < y.p.d;
    }

    /// Builds the subtree over `items[lo..hi]`, which the caller filled.
    fn build(self: *KdTree, lo: usize, hi: usize, by_death: bool) void {
        if (lo >= hi) return;
        const slice = self.items[lo..hi];
        if (by_death) {
            std.mem.sortUnstable(Item, slice, {}, byDeath);
        } else {
            std.mem.sortUnstable(Item, slice, {}, byBirth);
        }
        const mid = lo + (hi - lo) / 2;
        self.build(lo, mid, !by_death);
        self.build(mid + 1, hi, !by_death);
        const p = self.items[mid].p;
        var box: Box = .{ .b0 = p.b, .b1 = p.b, .d0 = p.d, .d1 = p.d };
        if (lo < mid) box = merge(box, self.boxes[lo + (mid - lo) / 2]);
        if (mid + 1 < hi) box = merge(box, self.boxes[mid + 1 + (hi - mid - 1) / 2]);
        self.boxes[mid] = box;
        self.size[mid] = @intCast(hi - lo);
    }

    fn merge(x: Box, y: Box) Box {
        return .{ .b0 = @min(x.b0, y.b0), .b1 = @max(x.b1, y.b1), .d0 = @min(x.d0, y.d0), .d1 = @max(x.d1, y.d1) };
    }

    fn reset(self: *KdTree, lo: usize, hi: usize) void {
        @memcpy(self.alive_count[lo..hi], self.size[lo..hi]);
        @memset(self.alive[lo..hi], true);
    }

    fn take(self: *KdTree, lo: usize, hi: usize, x: Point, t: f64) ?u32 {
        if (lo >= hi) return null;
        const mid = lo + (hi - lo) / 2;
        if (self.alive_count[mid] == 0) return null;
        const box = self.boxes[mid];
        // Rounding is monotone, so a box outside the window holds no point
        // that `Point.within` would accept.
        if (box.b0 - x.b > t or x.b - box.b1 > t or box.d0 - x.d > t or x.d - box.d1 > t) return null;
        if (self.alive[mid] and self.items[mid].p.within(x, t)) {
            self.alive[mid] = false;
            self.alive_count[mid] -= 1;
            return self.items[mid].id;
        }
        const found = self.take(lo, mid, x, t) orelse self.take(mid + 1, hi, x, t) orelse return null;
        self.alive_count[mid] -= 1;
        return found;
    }
};

/// Decides whether the points of two diagrams can be matched at threshold
/// `t`: every point farther than `t` from the diagonal must be matched to a
/// point of the other diagram within `t`. By the Mendelsohn-Dulmage
/// theorem, a matching that covers those points of `a` and one that covers
/// those of `b` together imply one that covers both, so the usual graph
/// with diagonal copies (whose diagonal-to-diagonal block is complete and
/// would be dense) reduces to two plain bipartite problems.
const Matcher = struct {
    a: []const Point,
    b: []const Point,
    tree_a: KdTree,
    tree_b: KdTree,
    layered: KdTree,
    left: []Point,
    mate_l: []u32,
    mate_r: []u32,
    layer_l: []u32,
    layer_r: []u32,
    queue: []u32,
    path: []u32,
    starts: []u32,

    fn init(allocator: Allocator, a: []const Point, b: []const Point) Allocator.Error!Matcher {
        const n = @max(a.len, b.len);
        var self: Matcher = undefined;
        self.a = a;
        self.b = b;
        self.tree_a = try KdTree.init(allocator, a.len);
        errdefer self.tree_a.deinit(allocator);
        self.tree_b = try KdTree.init(allocator, b.len);
        errdefer self.tree_b.deinit(allocator);
        self.layered = try KdTree.init(allocator, n);
        errdefer self.layered.deinit(allocator);
        self.left = try allocator.alloc(Point, n);
        errdefer allocator.free(self.left);
        const ints = try allocator.alloc(u32, 9 * n + 4);
        self.mate_l = ints[0..n];
        self.mate_r = ints[n..][0..n];
        self.layer_l = ints[2 * n ..][0..n];
        self.layer_r = ints[3 * n ..][0..n];
        self.queue = ints[4 * n ..][0..n];
        self.path = ints[5 * n ..][0 .. 2 * n];
        self.starts = ints[7 * n ..][0 .. 2 * n + 4];
        for (a, 0..) |p, i| self.tree_a.items[i] = .{ .p = p, .id = @intCast(i) };
        self.tree_a.build(0, a.len, false);
        for (b, 0..) |p, i| self.tree_b.items[i] = .{ .p = p, .id = @intCast(i) };
        self.tree_b.build(0, b.len, false);
        return self;
    }

    fn deinit(self: *Matcher, allocator: Allocator) void {
        self.tree_a.deinit(allocator);
        self.tree_b.deinit(allocator);
        self.layered.deinit(allocator);
        allocator.free(self.left);
        allocator.free(self.mate_l.ptr[0 .. 9 * self.mate_l.len + 4]);
        self.* = undefined;
    }

    fn feasible(self: *Matcher, t: f64) bool {
        return self.covers(self.a, self.b, &self.tree_b, t) and self.covers(self.b, self.a, &self.tree_a, t);
    }

    /// Whether the points of `from` farther than `t` from the diagonal can
    /// all be matched into `to`, whose points `tree` holds.
    fn covers(self: *Matcher, from: []const Point, to: []const Point, tree: *KdTree, t: f64) bool {
        var nl: usize = 0;
        for (from) |p| {
            if (p.half() > t) {
                self.left[nl] = p;
                nl += 1;
            }
        }
        if (nl == 0) return true;
        if (nl > to.len) return false;
        return self.maxMatching(self.left[0..nl], to.len, tree, t) == nl;
    }

    /// Hopcroft-Karp between `left` and the `nr` points of `tree`, with an
    /// edge where the L-infinity distance is at most `t`. Neighbours are
    /// found by removing them from a 2-d tree, which visits each right
    /// vertex once per search instead of scanning all edges.
    fn maxMatching(self: *Matcher, left: []const Point, nr: usize, tree: *KdTree, t: f64) usize {
        const nl = left.len;
        const mate_l = self.mate_l[0..nl];
        const mate_r = self.mate_r[0..nr];
        const layer_l = self.layer_l[0..nl];
        const layer_r = self.layer_r[0..nr];
        @memset(mate_l, none);
        @memset(mate_r, none);
        var matched: usize = 0;
        while (true) {
            // Breadth-first layers from the free left vertices, stopping at
            // the first layer that reaches a free right vertex.
            tree.reset(0, nr);
            @memset(layer_r, none);
            var tail: usize = 0;
            for (mate_l, layer_l, 0..) |m, *l, u| {
                if (m == none) {
                    l.* = 0;
                    self.queue[tail] = @intCast(u);
                    tail += 1;
                } else l.* = none;
            }
            var last: u32 = none;
            var head: usize = 0;
            while (head < tail) : (head += 1) {
                const u = self.queue[head];
                const k = layer_l[u];
                if (last != none and k > last) break;
                while (tree.take(0, nr, left[u], t)) |v| {
                    layer_r[v] = k;
                    const w = mate_r[v];
                    if (w == none) {
                        if (last == none) last = k;
                    } else {
                        layer_l[w] = k + 1;
                        self.queue[tail] = w;
                        tail += 1;
                    }
                }
            }
            if (last == none) return matched;

            // One tree per layer of right vertices, so that the depth-first
            // search below only follows edges to the next layer.
            const layers: usize = last + 1;
            const starts = self.starts[0 .. layers + 1];
            @memset(starts, 0);
            for (layer_r) |l| {
                if (l <= last) starts[l + 1] += 1;
            }
            for (1..layers + 1) |k| starts[k] += starts[k - 1];
            self.fillLayered(tree, nr, starts, layer_r, last);
            for (0..layers) |k| {
                self.layered.build(starts[k], starts[k + 1], false);
                self.layered.reset(starts[k], starts[k + 1]);
            }

            const path_u = self.path[0..nl];
            const path_v = self.path[nl..][0..nl];
            for (mate_l, 0..) |m, root| {
                if (m != none) continue;
                var depth: usize = 0;
                path_u[0] = @intCast(root);
                while (true) {
                    const u = path_u[depth];
                    const k = layer_l[u];
                    const v = self.layered.take(starts[k], starts[k + 1], left[u], t) orelse {
                        if (depth == 0) break;
                        depth -= 1;
                        continue;
                    };
                    const w = mate_r[v];
                    if (w == none) {
                        path_v[depth] = v;
                        for (path_u[0 .. depth + 1], path_v[0 .. depth + 1]) |pu, pv| {
                            mate_l[pu] = pv;
                            mate_r[pv] = pu;
                        }
                        matched += 1;
                        break;
                    }
                    if (k < last) {
                        path_v[depth] = v;
                        depth += 1;
                        path_u[depth] = w;
                    }
                }
            }
        }
    }

    fn fillLayered(self: *Matcher, tree: *const KdTree, nr: usize, starts: []const u32, layer_r: []const u32, last: u32) void {
        const layers: usize = last + 1;
        const fill = self.starts[layers + 1 ..][0..layers];
        @memcpy(fill, starts[0..layers]);
        for (tree.items[0..nr]) |it| {
            const l = layer_r[it.id];
            if (l > last) continue;
            self.layered.items[fill[l]] = it;
            fill[l] += 1;
        }
    }
};

// ===== Wasserstein =====

/// Minimum of the sum of cost^q over perfect matchings of the usual
/// augmented problem: rows are the points of `a` and the diagonal copies of
/// the points of `b`, columns the points of `b` and the diagonal copies of
/// the points of `a`. A point may only go to its own diagonal copy, and
/// diagonal copies match each other for free.
fn assignmentCost(allocator: Allocator, a: []const Point, b: []const Point, q: f64) Allocator.Error!f64 {
    const n = a.len;
    const m = b.len;
    const size = n + m;
    if (size == 0) return 0.0;

    const ab = try allocator.alloc(f64, n * m + n + m);
    defer allocator.free(ab);
    const half_a = ab[n * m ..][0..n];
    const half_b = ab[n * m + n ..][0..m];
    for (a, 0..) |p, i| {
        for (b, 0..) |o, j| ab[i * m + j] = power(p.dist(o), q);
        half_a[i] = power(p.half(), q);
    }
    for (b, half_b) |o, *h| h.* = power(o.half(), q);

    const Cost = struct {
        ab: []const f64,
        half_a: []const f64,
        half_b: []const f64,
        n: usize,
        m: usize,

        fn at(c: @This(), r: usize, col: usize) f64 {
            if (r < c.n) {
                if (col < c.m) return c.ab[r * c.m + col];
                return if (col - c.m == r) c.half_a[r] else inf;
            }
            if (col < c.m) return if (r - c.n == col) c.half_b[col] else inf;
            return 0.0;
        }
    };
    const cost: Cost = .{ .ab = ab[0 .. n * m], .half_a = half_a, .half_b = half_b, .n = n, .m = m };

    // Shortest augmenting paths with row and column potentials, one row at
    // a time (the O(size^3) form of the Hungarian method, laid out as in
    // Crouse 2016). Potentials are updated once per row from the path
    // lengths rather than after every Dijkstra step, and each step only
    // scans the columns not yet reached.
    const f = try allocator.alloc(f64, 3 * size);
    defer allocator.free(f);
    const u = f[0..size];
    const v = f[size..][0..size];
    const shortest = f[2 * size ..][0..size];
    const idx = try allocator.alloc(usize, 5 * size);
    defer allocator.free(idx);
    const row_of = idx[0..size];
    const col_of = idx[size..][0..size];
    const path = idx[2 * size ..][0..size];
    const remaining = idx[3 * size ..][0..size];
    const scanned_rows = idx[4 * size ..][0..size];
    const scanned_col = try allocator.alloc(bool, size);
    defer allocator.free(scanned_col);
    @memset(u, 0.0);
    @memset(v, 0.0);
    @memset(row_of, none_index);
    @memset(col_of, none_index);

    for (0..size) |row| {
        for (remaining, 0..) |*r, j| r.* = j;
        var left = size;
        var n_scanned: usize = 0;
        @memset(shortest, inf);
        @memset(scanned_col, false);
        var min_val: f64 = 0.0;
        var i = row;
        const sink = while (true) {
            scanned_rows[n_scanned] = i;
            n_scanned += 1;
            var lowest = inf;
            var best: usize = 0;
            for (remaining[0..left], 0..) |j, it| {
                const r = min_val + cost.at(i, j) - u[i] - v[j];
                if (r < shortest[j]) {
                    path[j] = i;
                    shortest[j] = r;
                }
                // Among ties, an unassigned column ends the search at once.
                if (shortest[j] < lowest or (shortest[j] == lowest and row_of[j] == none_index)) {
                    lowest = shortest[j];
                    best = it;
                }
            }
            // A perfect matching of finite cost always exists, so some
            // column is reachable.
            std.debug.assert(lowest < inf);
            min_val = lowest;
            const j = remaining[best];
            scanned_col[j] = true;
            left -= 1;
            remaining[best] = remaining[left];
            if (row_of[j] == none_index) break j;
            i = row_of[j];
        };

        u[row] += min_val;
        for (scanned_rows[1..n_scanned]) |r| u[r] += min_val - shortest[col_of[r]];
        for (scanned_col, v, shortest) |s, *vj, d| {
            if (s) vj.* -= min_val - d;
        }
        var j = sink;
        while (true) {
            const r = path[j];
            row_of[j] = r;
            std.mem.swap(usize, &col_of[r], &j);
            if (r == row) break;
        }
    }

    var total: f64 = 0.0;
    for (col_of, 0..) |j, r| total += cost.at(r, j);
    return total;
}

// ===== Tests =====

const testing = std.testing;

fn pair(dim: u8, birth: f64, death: f64) Pair {
    const death_simplex: u32 = if (std.math.isInf(death)) std.math.maxInt(u32) else 0;
    return .{ .dim = dim, .birth = birth, .death = death, .birth_simplex = 0, .death_simplex = death_simplex };
}

fn expectAll(a: []const Pair, b: []const Pair, dim: u8, bn: f64, w1: f64, w2: f64) !void {
    const tol = 1e-12;
    try testing.expectApproxEqAbs(bn, try bottleneck(testing.allocator, a, b, dim), tol);
    try testing.expectApproxEqAbs(w1, try wasserstein(testing.allocator, a, b, dim, 1.0), tol);
    try testing.expectApproxEqAbs(w2, try wasserstein(testing.allocator, a, b, dim, 2.0), tol);
}

test "hand-computed distances" {
    const empty = [_]Pair{};
    // Distance to the empty diagram: half the persistence.
    try expectAll(&.{pair(1, 0, 4)}, &empty, 1, 2, 2, 2);
    try expectAll(&empty, &.{pair(1, 0, 4)}, 1, 2, 2, 2);
    // Matched across, cost max(|1 - 0|, |5 - 4|).
    try expectAll(&.{pair(1, 0, 4)}, &.{pair(1, 1, 5)}, 1, 1, 1, 1);
    // A short-lived extra point goes to the diagonal at 0.5.
    try expectAll(&.{ pair(1, 0, 4), pair(1, 10, 11) }, &.{pair(1, 1, 5)}, 1, 1, 1.5, @sqrt(1.25));
    // Matching costs 8; both to the diagonal costs 1 and 5.
    try expectAll(&.{pair(1, 0, 2)}, &.{pair(1, 0, 10)}, 1, 5, 6, @sqrt(26.0));
    // Other dimensions and points on the diagonal are ignored.
    try expectAll(&.{ pair(1, 0, 4), pair(0, 0, 100), pair(1, 3, 3) }, &.{ pair(1, 1, 5), pair(2, 7, inf) }, 1, 1, 1, 1);
    try expectAll(&empty, &empty, 0, 0, 0, 0);
    // q = 3: (1 + 0.5^3)^(1/3).
    const w3 = try wasserstein(testing.allocator, &.{ pair(1, 0, 4), pair(1, 10, 11) }, &.{pair(1, 1, 5)}, 1, 3.0);
    try testing.expectApproxEqAbs(std.math.cbrt(@as(f64, 1.125)), w3, 1e-12);
}

test "essential pairs are matched by sorted birth" {
    const a = [_]Pair{ pair(0, 1, inf), pair(0, 0, inf), pair(0, 0, 2) };
    const b = [_]Pair{ pair(0, 3, inf), pair(0, 0.5, inf) };
    // Essentials 0 <-> 0.5 and 1 <-> 3; the finite point costs 1.
    try expectAll(&a, &b, 0, 2, 3.5, @sqrt(0.25 + 4.0 + 1.0));
    try testing.expectApproxEqAbs(2.5, try slicedWasserstein(testing.allocator, &a[0..2].*, &b, 0, 10), 1e-12);
    // Different numbers of essential pairs.
    const c = [_]Pair{pair(0, 0, inf)};
    try expectAll(&a, &c, 0, inf, inf, inf);
    try testing.expectEqual(inf, try slicedWasserstein(testing.allocator, &a, &c, 0, 10));
    try expectAll(&[_]Pair{}, &c, 0, inf, inf, inf);
}

test "sliced Wasserstein: one point against the empty diagram" {
    // The point (0, 2) against its projection (1, 1): |sin - cos| averaged
    // over [-pi/2, pi/2] is 2 sqrt(2) / pi.
    const sw = try slicedWasserstein(testing.allocator, &.{pair(1, 0, 2)}, &.{}, 1, 20000);
    try testing.expectApproxEqAbs(2.0 * @sqrt(2.0) / std.math.pi, sw, 1e-6);
    try testing.expectEqual(0.0, try slicedWasserstein(testing.allocator, &.{}, &.{}, 1, 5));
}

test "wasserstein: too large" {
    const pairs = try testing.allocator.alloc(Pair, max_wasserstein_points + 1);
    defer testing.allocator.free(pairs);
    for (pairs, 0..) |*p, i| p.* = pair(1, @floatFromInt(i), @floatFromInt(i + 1));
    try testing.expectError(error.TooLarge, wasserstein(testing.allocator, pairs, &.{}, 1, 1.0));
    try testing.expectError(error.TooLarge, wasserstein(testing.allocator, pairs[0 .. max_wasserstein_points / 2 + 1], pairs[0 .. max_wasserstein_points / 2], 1, 1.0));
}

/// Random finite pairs of dimension 1; `grid` rounds coordinates to halves
/// to produce many ties.
fn randomDiagram(random: std.Random, out: []Pair, grid: bool) void {
    for (out) |*p| {
        var b = random.float(f64) * 10.0;
        var l = random.float(f64) * 3.0;
        if (grid) {
            b = @round(b * 2.0) / 2.0;
            l = @round(l * 2.0) / 2.0;
        }
        p.* = pair(1, b, b + l);
    }
}

/// Minimum bottleneck and minimum sum of cost^q over all matchings.
const Brute = struct {
    a: []const Point,
    b: []const Point,
    q: f64,
    best_max: f64 = inf,
    best_sum: f64 = inf,

    fn run(self: *Brute, i: usize, used: u32, worst: f64, sum: f64) void {
        if (i == self.a.len) {
            var w = worst;
            var s = sum;
            for (self.b, 0..) |p, j| {
                if (used & (@as(u32, 1) << @intCast(j)) != 0) continue;
                w = @max(w, p.half());
                s += power(p.half(), self.q);
            }
            self.best_max = @min(self.best_max, w);
            self.best_sum = @min(self.best_sum, s);
            return;
        }
        const p = self.a[i];
        self.run(i + 1, used, @max(worst, p.half()), sum + power(p.half(), self.q));
        for (self.b, 0..) |o, j| {
            const bit = @as(u32, 1) << @intCast(j);
            if (used & bit != 0) continue;
            self.run(i + 1, used | bit, @max(worst, p.dist(o)), sum + power(p.dist(o), self.q));
        }
    }
};

fn toPoints(pairs: []const Pair, out: []Point) []Point {
    var n: usize = 0;
    for (pairs) |p| {
        if (p.death > p.birth) {
            out[n] = .{ .b = p.birth, .d = p.death };
            n += 1;
        }
    }
    return out[0..n];
}

test "brute force on small random diagrams" {
    var prng = std.Random.DefaultPrng.init(17);
    const random = prng.random();
    var a: [6]Pair = undefined;
    var b: [6]Pair = undefined;
    var pa: [6]Point = undefined;
    var pb: [6]Point = undefined;
    for (0..400) |trial| {
        const na = random.uintAtMost(usize, 6);
        const nb = random.uintAtMost(usize, 6);
        const grid = trial % 2 == 0;
        randomDiagram(random, a[0..na], grid);
        randomDiagram(random, b[0..nb], grid);
        const q: f64 = if (trial % 3 == 0) 1.0 else if (trial % 3 == 1) 2.0 else 1.5;
        var brute: Brute = .{ .a = toPoints(a[0..na], &pa), .b = toPoints(b[0..nb], &pb), .q = q };
        brute.run(0, 0, 0.0, 0.0);
        try testing.expectEqual(brute.best_max, try bottleneck(testing.allocator, a[0..na], b[0..nb], 1));
        const w = try wasserstein(testing.allocator, a[0..na], b[0..nb], 1, q);
        try testing.expectApproxEqRel(std.math.pow(f64, brute.best_sum, 1.0 / q), w, 1e-12);
    }
}

test "identity, symmetry and triangle inequality" {
    var prng = std.Random.DefaultPrng.init(29);
    const random = prng.random();
    var buf: [3][40]Pair = undefined;
    for (0..30) |trial| {
        var d: [3][]Pair = undefined;
        for (&d, &buf) |*x, *storage| {
            x.* = storage[0..random.uintAtMost(usize, 40)];
            randomDiagram(random, x.*, trial % 2 == 0);
        }
        const gpa = testing.allocator;
        for (d) |x| {
            try testing.expectEqual(0.0, try bottleneck(gpa, x, x, 1));
            try testing.expectApproxEqAbs(0.0, try wasserstein(gpa, x, x, 1, 2.0), 1e-12);
            try testing.expectEqual(0.0, try slicedWasserstein(gpa, x, x, 1, 16));
        }
        try testing.expectEqual(try bottleneck(gpa, d[0], d[1], 1), try bottleneck(gpa, d[1], d[0], 1));
        try testing.expectApproxEqRel(try wasserstein(gpa, d[0], d[1], 1, 1.0), try wasserstein(gpa, d[1], d[0], 1, 1.0), 1e-12);
        try testing.expectApproxEqRel(try slicedWasserstein(gpa, d[0], d[1], 1, 16), try slicedWasserstein(gpa, d[1], d[0], 1, 16), 1e-12);
        const eps = 1e-9;
        try testing.expect(try bottleneck(gpa, d[0], d[2], 1) <= try bottleneck(gpa, d[0], d[1], 1) + try bottleneck(gpa, d[1], d[2], 1) + eps);
        for ([_]f64{ 1.0, 2.0 }) |q| {
            try testing.expect(try wasserstein(gpa, d[0], d[2], 1, q) <= try wasserstein(gpa, d[0], d[1], 1, q) + try wasserstein(gpa, d[1], d[2], 1, q) + eps);
        }
        // The bottleneck distance is the limit q -> inf of the others.
        try testing.expect(try bottleneck(gpa, d[0], d[1], 1) <= try wasserstein(gpa, d[0], d[1], 1, 2.0) + eps);
    }
}

test "bottleneck: larger diagrams take the sampled search" {
    // Enough points that the candidate set is narrowed by sampling before
    // the final bisection; checked against the bisection over every
    // candidate.
    var prng = std.Random.DefaultPrng.init(3);
    const random = prng.random();
    var a: [150]Pair = undefined;
    var b: [120]Pair = undefined;
    var pa: [150]Point = undefined;
    var pb: [120]Point = undefined;
    for ([_]bool{ false, true }) |grid| {
        randomDiagram(random, &a, grid);
        randomDiagram(random, &b, grid);
        const got = try bottleneck(testing.allocator, &a, &b, 1);

        const x = toPoints(&a, &pa);
        const y = toPoints(&b, &pb);
        var all: std.ArrayList(f64) = .empty;
        defer all.deinit(testing.allocator);
        for (x) |p| try all.append(testing.allocator, p.half());
        for (y) |p| try all.append(testing.allocator, p.half());
        for (x) |p| for (y) |o| try all.append(testing.allocator, p.dist(o));
        std.mem.sortUnstable(f64, all.items, {}, std.sort.asc(f64));
        var m = try Matcher.init(testing.allocator, x, y);
        defer m.deinit(testing.allocator);
        var expected: f64 = inf;
        for (all.items) |t| {
            if (m.feasible(t)) {
                expected = t;
                break;
            }
        }
        try testing.expectEqual(expected, got);
    }
}
