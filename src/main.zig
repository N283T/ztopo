const std = @import("std");
const build_options = @import("build_options");
const ztopo = @import("ztopo");
const traj_io = @import("zbiokit_traj");
const table_json = @import("table_json.zig");

const usage_text =
    \\ztopo {s} — weighted alpha complexes and persistent homology for structures
    \\
    \\USAGE:
    \\  ztopo [OPTIONS] <structure.pdb|structure.cif|structure.bcif[.gz]|balls.xyzr>...
    \\
    \\Writes persistence pairs as TSV to stdout and a summary to stderr.
    \\With several inputs the files are processed in parallel, every row
    \\starts with a "file" column, rows keep the order of the inputs, and a
    \\file that fails is reported on stderr and skipped (exit status 1).
    \\With --traj the single input is the topology of a trajectory: every
    \\frame is analysed with the atoms selected from it and every row starts
    \\with "frame" (0-based) and "time" (ps) columns.
    \\Filtration values are alpha in Angstrom^2: at level alpha each atom is a
    \\ball of squared radius (r_vdw + probe)^2 + alpha, so alpha = 0 is the
    \\molecule itself. A .xyzr file is plain text with "x y z radius" per line.
    \\
    \\OPTIONS:
    \\  --probe <A>             Probe radius added to every atom [0]
    \\  --min-persistence <A2>  Drop pairs with death - birth <= this [0]
    \\  --dim <0|1|2>           Only report this homology dimension
    \\  --voids                 Report enclosed cavities at --level instead of pairs
    \\  --level <A2>            Alpha level for --voids and the summary [0]
    \\  --cycles                Report a representative cycle for every H1 and H2
    \\                          pair (use --dim and --min-persistence to narrow)
    \\  --raw-cycles            With --cycles: do not shorten the H1 loops
    \\  --betti-curve <LO:HI:N> Report Betti numbers at N levels from LO to HI
    \\                          instead of pairs
    \\  --landscape <LO:HI:N>   Report persistence landscapes at N levels: the
    \\                          k-th largest tent height min(t - birth, death - t)
    \\                          for k = 1..--layers, per dimension
    \\  --layers <K>            Landscape layers of --landscape [5]
    \\  --silhouette <LO:HI:N>  Report persistence silhouettes at N levels: the
    \\                          mean tent height weighted by persistence^--power
    \\  --power <P>             Weight exponent of --silhouette [1]
    \\  --laplacian <LO:HI:N>   Report the spectrum summary of the Hodge Laplacians
    \\                          L0, L1, L2 of the complex at N levels; above
    \\                          4000 simplices an iterative solver is used and
    \\                          the median is left out
    \\  --skip-min              With --laplacian: also leave out min (the
    \\                          smallest non-zero eigenvalue) above 4000
    \\                          simplices, which is most of the time there
    \\  --persistent            With --laplacian: persistent Laplacians between
    \\                          consecutive levels instead
    \\  --stats                 Report per-dimension summary statistics of the
    \\                          pairs (count, total, max and mean persistence,
    \\                          mean birth and death, entropy) instead of pairs
    \\  --image <BLO:BHI:PMAX:N>  Report persistence images instead of pairs: N x N
    \\                          samples over births BLO..BHI and persistence
    \\                          0..PMAX, one row per dimension
    \\  --sigma <S>             Width of the Gaussians of --image [1]
    \\  --distance <REF>        Report distances between the diagram of each input
    \\                          and that of the structure REF, per dimension:
    \\                          bottleneck, 1-Wasserstein and sliced Wasserstein
    \\                          over the pairs kept by --min-persistence
    \\  --grid-scale <alpha|radius>  Unit of the grids and --sigma: alpha (A^2) or
    \\                          the signed radius sqrt(|alpha|) in A [alpha]
    \\  --rips <LENGTH>         Use the Vietoris-Rips complex of the atom centres
    \\                          with edges up to LENGTH A (or "inf") instead of
    \\                          the alpha complex; values are edge lengths in A
    \\                          and radii are ignored
    \\  --rips-dim <1|2|3>      Largest simplices of --rips; homology is reported
    \\                          below this dimension [2]
    \\  --coeff <P>             Coefficient field Z/P of the homology, P prime [2]
    \\  --atoms <NAMES>         Keep only atoms with these names, e.g. CA or N,CA,C
    \\  --elements <SYMBOLS>    Keep only these elements, e.g. C,N
    \\  --chains <IDS>          Keep only these chains
    \\  --radius <A>            Use this radius for every atom (0 gives the
    \\                          unweighted alpha complex)
    \\  --traj <FILE>           Analyse the frames of this trajectory (.xtc, .trr,
    \\                          .dcd or .nc); the input structure must list the
    \\                          same atoms in the same order
    \\  --start <N>             First frame of --traj, 0-based [0]
    \\  --stop <N>              Frame of --traj to stop before [end]
    \\  --stride <N>            Analyse every N-th frame of --traj [1]
    \\  --list <FILE>           Read more input paths from FILE, one per line
    \\  --jobs <N>              Files or frames processed at once [number of CPUs]
    \\  --model <N>             Model number to read [1]
    \\  --hydrogens             Keep hydrogen atoms
    \\  --no-hetatm             Drop HETATM records
    \\  --water                 Keep water
    \\  --altloc <first|occupancy|all>  Alternate location policy [first]
    \\  --measure               Add union-of-balls volume and area to the summary
    \\                          (single input only)
    \\  --format <tsv|json>     Output format [tsv]. json writes one object per
    \\                          line for every input or frame, with the rows
    \\                          of the table under "rows"; "inf" is a string
    \\                          and a missing value is null
    \\  --precision <N>         Decimal places in the output [4]
    \\  --quiet                 No summary on stderr
    \\  -h, --help              Show help
    \\  -V, --version           Show version
    \\
;

const Config = struct {
    paths: std.ArrayList([]const u8) = .empty,
    list: ?[]const u8 = null,
    traj: ?[]const u8 = null,
    start: usize = 0,
    stop: ?usize = null,
    stride: usize = 1,
    jobs: ?usize = null,
    probe: f64 = 0.0,
    min_persistence: f64 = 0.0,
    dim: ?u8 = null,
    quiet: bool = false,
    voids: bool = false,
    measure: bool = false,
    level: f64 = 0.0,
    precision: u8 = 4,
    format: OutputFormat = .tsv,
    betti_curve: ?ztopo.vectorize.Grid = null,
    stats: bool = false,
    landscape: ?ztopo.vectorize.Grid = null,
    layers: usize = 5,
    silhouette: ?ztopo.vectorize.Grid = null,
    power: f64 = 1.0,
    image: ?ztopo.vectorize.ImageGrid = null,
    sigma: f64 = 1.0,
    distance: ?[]const u8 = null,
    rips: ?f64 = null,
    rips_dim: u8 = 2,
    coeff: u16 = 2,
    /// Diagram of the `distance` structure, computed once per run.
    reference: []const ztopo.persistence.Pair = &.{},
    cycles: bool = false,
    laplacian: ?ztopo.vectorize.Grid = null,
    persistent: bool = false,
    skip_min: bool = false,
    raw_cycles: bool = false,
    grid_scale: GridScale = .alpha,
    select: Selection = .{},
    radius: ?f64 = null,
    input: ztopo.input.Options = .{},
};

const GridScale = enum { alpha, radius };
const OutputFormat = enum { tsv, json };

/// Comma-separated allow-lists; `null` keeps everything.
const Selection = struct {
    atoms: ?[]const u8 = null,
    elements: ?[]const u8 = null,
    chains: ?[]const u8 = null,

    fn listed(list: ?[]const u8, field: []const u8, ignore_case: bool) bool {
        const l = list orelse return true;
        const value = std.mem.trimEnd(u8, field, " ");
        var it = std.mem.tokenizeScalar(u8, l, ',');
        while (it.next()) |item| {
            if (if (ignore_case) std.ascii.eqlIgnoreCase(item, value) else std.mem.eql(u8, item, value)) return true;
        }
        return false;
    }

    fn matches(self: Selection, a: ztopo.input.Atom) bool {
        return listed(self.atoms, &a.name, false) and
            listed(self.elements, &a.element, true) and
            listed(self.chains, &a.chain, false);
    }

    fn active(self: Selection) bool {
        return self.atoms != null or self.elements != null or self.chains != null;
    }
};

/// `LO:HI:N` with HI >= LO and N >= 1.
fn parseGrid(text: []const u8) ?ztopo.vectorize.Grid {
    var it = std.mem.splitScalar(u8, text, ':');
    const lo = std.fmt.parseFloat(f64, it.next() orelse return null) catch return null;
    const hi = std.fmt.parseFloat(f64, it.next() orelse return null) catch return null;
    const n = std.fmt.parseInt(u32, it.next() orelse return null, 10) catch return null;
    if (it.next() != null) return null;
    if (!std.math.isFinite(lo) or !std.math.isFinite(hi) or hi < lo or n == 0) return null;
    return .{ .lo = lo, .hi = hi, .n = n };
}

/// `BLO:BHI:PMAX:N` with BHI >= BLO, PMAX >= 0 and N >= 1. The width of
/// the Gaussians is filled in later.
fn parseImage(text: []const u8) ?ztopo.vectorize.ImageGrid {
    const last = std.mem.lastIndexOfScalar(u8, text, ':') orelse return null;
    const mid = std.mem.lastIndexOfScalar(u8, text[0..last], ':') orelse return null;
    const births = parseGrid3(text[0..mid], text[last + 1 ..]) orelse return null;
    const pmax = std.fmt.parseFloat(f64, text[mid + 1 .. last]) catch return null;
    if (!std.math.isFinite(pmax) or pmax < 0.0) return null;
    return .{ .birth = births, .persistence = .{ .lo = 0.0, .hi = pmax, .n = births.n }, .sigma = 1.0 };
}

/// `range` is `LO:HI`, `count` is `N`.
fn parseGrid3(range: []const u8, count: []const u8) ?ztopo.vectorize.Grid {
    var buffer: [128]u8 = undefined;
    const joined = std.fmt.bufPrint(&buffer, "{s}:{s}", .{ range, count }) catch return null;
    return parseGrid(joined);
}

fn fail(comptime format: []const u8, args: anytype) noreturn {
    std.debug.print("Error: " ++ format ++ "\n", args);
    std.process.exit(2);
}

fn nextValue(args: []const []const u8, i: *usize) []const u8 {
    if (i.* + 1 >= args.len) fail("option {s} needs a value", .{args[i.*]});
    i.* += 1;
    return args[i.*];
}

fn parseFloat(flag: []const u8, text: []const u8) f64 {
    const v = std.fmt.parseFloat(f64, text) catch fail("invalid number for {s}: {s}", .{ flag, text });
    if (!std.math.isFinite(v)) fail("invalid number for {s}: {s}", .{ flag, text });
    return v;
}

const Action = enum { run, help, version };

/// `arena` holds the list of input paths.
fn parseArgs(arena: std.mem.Allocator, args: []const []const u8, config: *Config) Action {
    const eql = std.mem.eql;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (eql(u8, a, "-h") or eql(u8, a, "--help")) return .help;
        if (eql(u8, a, "-V") or eql(u8, a, "--version")) return .version;
        if (eql(u8, a, "--probe")) {
            config.probe = parseFloat(a, nextValue(args, &i));
            if (config.probe < 0.0) fail("--probe must not be negative", .{});
        } else if (eql(u8, a, "--min-persistence")) {
            config.min_persistence = parseFloat(a, nextValue(args, &i));
        } else if (eql(u8, a, "--dim")) {
            const v = nextValue(args, &i);
            const d = std.fmt.parseInt(u8, v, 10) catch fail("invalid --dim: {s}", .{v});
            if (d > 2) fail("--dim must be 0, 1 or 2", .{});
            config.dim = d;
        } else if (eql(u8, a, "--model")) {
            const v = nextValue(args, &i);
            config.input.model = std.fmt.parseInt(u32, v, 10) catch fail("invalid --model: {s}", .{v});
            if (config.input.model == 0) fail("--model is 1-based", .{});
        } else if (eql(u8, a, "--hydrogens")) {
            config.input.include_hydrogens = true;
        } else if (eql(u8, a, "--no-hetatm")) {
            config.input.include_hetatm = false;
        } else if (eql(u8, a, "--water")) {
            config.input.include_water = true;
        } else if (eql(u8, a, "--altloc")) {
            const v = nextValue(args, &i);
            config.input.altloc = if (eql(u8, v, "first"))
                .first
            else if (eql(u8, v, "occupancy"))
                .highest_occupancy
            else if (eql(u8, v, "all"))
                .all
            else
                fail("invalid --altloc: {s}", .{v});
        } else if (eql(u8, a, "--measure")) {
            config.measure = true;
        } else if (eql(u8, a, "--voids")) {
            config.voids = true;
        } else if (eql(u8, a, "--level")) {
            config.level = parseFloat(a, nextValue(args, &i));
        } else if (eql(u8, a, "--betti-curve")) {
            const v = nextValue(args, &i);
            config.betti_curve = parseGrid(v) orelse fail("invalid --betti-curve, expected LO:HI:N: {s}", .{v});
        } else if (eql(u8, a, "--landscape")) {
            const v = nextValue(args, &i);
            config.landscape = parseGrid(v) orelse fail("invalid --landscape, expected LO:HI:N: {s}", .{v});
        } else if (eql(u8, a, "--layers")) {
            const v = nextValue(args, &i);
            config.layers = std.fmt.parseInt(usize, v, 10) catch fail("invalid --layers: {s}", .{v});
            if (config.layers == 0 or config.layers > 1000) fail("--layers must be between 1 and 1000", .{});
        } else if (eql(u8, a, "--silhouette")) {
            const v = nextValue(args, &i);
            config.silhouette = parseGrid(v) orelse fail("invalid --silhouette, expected LO:HI:N: {s}", .{v});
        } else if (eql(u8, a, "--power")) {
            config.power = parseFloat(a, nextValue(args, &i));
            if (config.power < 0.0) fail("--power must not be negative", .{});
        } else if (eql(u8, a, "--cycles")) {
            config.cycles = true;
        } else if (eql(u8, a, "--raw-cycles")) {
            config.raw_cycles = true;
        } else if (eql(u8, a, "--laplacian")) {
            const v = nextValue(args, &i);
            config.laplacian = parseGrid(v) orelse fail("invalid --laplacian, expected LO:HI:N: {s}", .{v});
        } else if (eql(u8, a, "--skip-min")) {
            config.skip_min = true;
        } else if (eql(u8, a, "--persistent")) {
            config.persistent = true;
        } else if (eql(u8, a, "--image")) {
            const v = nextValue(args, &i);
            config.image = parseImage(v) orelse fail("invalid --image, expected BLO:BHI:PMAX:N: {s}", .{v});
        } else if (eql(u8, a, "--rips")) {
            const v = nextValue(args, &i);
            const length = if (eql(u8, v, "inf")) std.math.inf(f64) else parseFloat(a, v);
            if (length < 0.0) fail("--rips must not be negative", .{});
            config.rips = length;
        } else if (eql(u8, a, "--rips-dim")) {
            const v = nextValue(args, &i);
            config.rips_dim = std.fmt.parseInt(u8, v, 10) catch fail("invalid --rips-dim: {s}", .{v});
            if (config.rips_dim < 1 or config.rips_dim > 3) fail("--rips-dim must be 1, 2 or 3", .{});
        } else if (eql(u8, a, "--coeff")) {
            const v = nextValue(args, &i);
            config.coeff = std.fmt.parseInt(u16, v, 10) catch fail("invalid --coeff: {s}", .{v});
            if (!ztopo.persistence.isValidCoefficient(config.coeff))
                fail("--coeff must be a prime below {d}", .{ztopo.persistence.max_coefficient});
        } else if (eql(u8, a, "--distance")) {
            config.distance = nextValue(args, &i);
        } else if (eql(u8, a, "--sigma")) {
            config.sigma = parseFloat(a, nextValue(args, &i));
            if (!(config.sigma > 0.0)) fail("--sigma must be positive", .{});
        } else if (eql(u8, a, "--stats")) {
            config.stats = true;
        } else if (eql(u8, a, "--grid-scale")) {
            const v = nextValue(args, &i);
            config.grid_scale = std.meta.stringToEnum(GridScale, v) orelse fail("invalid --grid-scale: {s}", .{v});
        } else if (eql(u8, a, "--atoms")) {
            config.select.atoms = nextValue(args, &i);
        } else if (eql(u8, a, "--elements")) {
            config.select.elements = nextValue(args, &i);
        } else if (eql(u8, a, "--chains")) {
            config.select.chains = nextValue(args, &i);
        } else if (eql(u8, a, "--radius")) {
            const r = parseFloat(a, nextValue(args, &i));
            if (r < 0.0) fail("--radius must not be negative", .{});
            config.radius = r;
        } else if (eql(u8, a, "--format")) {
            const v = nextValue(args, &i);
            config.format = std.meta.stringToEnum(OutputFormat, v) orelse fail("invalid --format: {s}", .{v});
        } else if (eql(u8, a, "--precision")) {
            const v = nextValue(args, &i);
            config.precision = std.fmt.parseInt(u8, v, 10) catch fail("invalid --precision: {s}", .{v});
            if (config.precision > 17) fail("--precision must be at most 17", .{});
        } else if (eql(u8, a, "--traj")) {
            config.traj = nextValue(args, &i);
        } else if (eql(u8, a, "--start")) {
            const v = nextValue(args, &i);
            config.start = std.fmt.parseInt(usize, v, 10) catch fail("invalid --start: {s}", .{v});
        } else if (eql(u8, a, "--stop")) {
            const v = nextValue(args, &i);
            config.stop = std.fmt.parseInt(usize, v, 10) catch fail("invalid --stop: {s}", .{v});
        } else if (eql(u8, a, "--stride")) {
            const v = nextValue(args, &i);
            config.stride = std.fmt.parseInt(usize, v, 10) catch fail("invalid --stride: {s}", .{v});
            if (config.stride == 0) fail("--stride must be at least 1", .{});
        } else if (eql(u8, a, "--list")) {
            config.list = nextValue(args, &i);
        } else if (eql(u8, a, "--jobs")) {
            const v = nextValue(args, &i);
            config.jobs = std.fmt.parseInt(usize, v, 10) catch fail("invalid --jobs: {s}", .{v});
            if (config.jobs == 0) fail("--jobs must be at least 1", .{});
        } else if (eql(u8, a, "--quiet")) {
            config.quiet = true;
        } else if (a.len > 1 and a[0] == '-') {
            fail("unknown option {s}", .{a});
        } else {
            config.paths.append(arena, a) catch fail("out of memory", .{});
        }
    }
    const modes = @as(u8, @intFromBool(config.voids)) + @intFromBool(config.betti_curve != null) + @intFromBool(config.stats) + @intFromBool(config.cycles) + @intFromBool(config.laplacian != null) + @intFromBool(config.image != null) + @intFromBool(config.distance != null) + @intFromBool(config.landscape != null) + @intFromBool(config.silhouette != null);
    if (modes > 1) fail("--voids, --cycles, --betti-curve, --landscape, --silhouette, --image, --distance, --laplacian and --stats are exclusive", .{});
    if (config.image) |*image| image.sigma = config.sigma;
    if (config.rips != null) {
        if (config.voids or config.measure) fail("--voids and --measure need the alpha complex, not --rips", .{});
        if (config.grid_scale == .radius) fail("--grid-scale radius does not apply to --rips", .{});
        if (config.dim) |d| {
            if (d >= config.rips_dim) fail("--dim {d} needs --rips-dim {d}", .{ d, d + 1 });
        }
    }
    if (config.traj == null and (config.start != 0 or config.stop != null or config.stride != 1))
        fail("--start, --stop and --stride need --traj", .{});
    if (config.traj != null and config.measure) fail("--measure does not apply to --traj", .{});
    if (config.skip_min and config.laplacian == null) fail("--skip-min needs --laplacian", .{});
    if (config.persistent and config.laplacian == null) fail("--persistent needs --laplacian", .{});
    if (config.cycles and config.coeff != 2) fail("--cycles needs --coeff 2", .{});
    if (config.cycles and config.dim == 0) fail("--cycles needs --dim 1 or 2", .{});
    return .run;
}

/// Whether rows of homology dimension `k` are wanted: --dim narrows them,
/// and a Rips complex has no homology at or above its top dimension.
fn reportsDim(config: Config, k: usize) bool {
    if (config.dim) |d| {
        if (k != d) return false;
    }
    return config.rips == null or k < config.rips_dim;
}

/// What the filtration values are called in the output.
fn valueName(config: Config) []const u8 {
    return if (config.rips != null) "length" else "alpha";
}

/// The ball radius that goes with a filtration value: the signed square
/// root of an alpha value, or half of a Rips edge length.
fn radiusOf(config: Config, value: f64) f64 {
    return if (config.rips != null) 0.5 * value else radiusScale(value);
}

/// The complex and its homology for one set of balls: the alpha complex,
/// or with --rips the Vietoris-Rips complex of the centres. The Rips
/// result is wrapped as an `Analysis` without a triangulation, and its
/// pairs of the top dimension, which mean nothing, are dropped.
fn computeAnalysis(
    allocator: std.mem.Allocator,
    points: []const ztopo.Vec3,
    radii: []const f64,
    config: Config,
    homology_options: ztopo.persistence.Options,
) !ztopo.Analysis {
    const length = config.rips orelse
        return ztopo.pipeline.analyzeWith(allocator, points, radii, config.probe, homology_options);
    if (!ripsNeedsComplex(config)) return ripsDiagram(allocator, points, length, config.rips_dim);
    var result = try ztopo.rips.analyzeWith(allocator, points, .{ .max_edge_length = length, .max_dim = config.rips_dim }, homology_options);
    errdefer result.deinit(allocator);
    var n: usize = 0;
    for (result.homology.pairs) |p| {
        if (p.dim >= config.rips_dim) continue;
        result.homology.pairs[n] = p;
        n += 1;
    }
    result.homology.pairs = try allocator.realloc(result.homology.pairs, n);
    return .{
        .triangulation = .{ .tets = &.{}, .redundant = &.{} },
        .filtration = result.filtration,
        .homology = result.homology,
        .report = .{},
    };
}

/// Reports that read simplices other than the birth and death simplices of
/// the pairs (cycles, Laplacians) or use another coefficient field need the
/// stored Rips complex; the others only need the diagram.
fn ripsNeedsComplex(config: Config) bool {
    return config.cycles or config.laplacian != null or config.coeff != 2;
}

/// The Rips diagram from `rips.pairs`, which never stores the complex, in
/// the shape of an `Analysis`: the filtration holds just the birth and death
/// simplices of the pairs, so only the vertex count is known.
fn ripsDiagram(allocator: std.mem.Allocator, points: []const ztopo.Vec3, length: f64, max_dim: u8) !ztopo.Analysis {
    const fast = try ztopo.rips.pairs(allocator, points, .{ .max_edge_length = length, .max_dim = max_dim });
    defer allocator.free(fast);
    const simplices = try allocator.alloc(ztopo.persistence.Simplex, fast.len * 2);
    errdefer allocator.free(simplices);
    const pairs = try allocator.alloc(ztopo.persistence.Pair, fast.len);
    for (fast, pairs, 0..) |f, *p, i| {
        const birth: u32 = @intCast(2 * i);
        simplices[birth] = f.birthSimplex();
        const death = f.deathSimplex();
        simplices[birth + 1] = death orelse simplices[birth];
        p.* = .{
            .dim = f.dim,
            .birth = f.birth,
            .death = f.death,
            .birth_simplex = birth,
            .death_simplex = if (death != null) birth + 1 else std.math.maxInt(u32),
        };
    }
    return .{
        .triangulation = .{ .tets = &.{}, .redundant = &.{} },
        .filtration = .{ .simplices = simplices, .counts = .{ .vertices = @intCast(points.len) } },
        .homology = .{ .pairs = pairs },
        .report = .{},
    };
}

/// Signed square root: the radius scale of an alpha value.
fn radiusScale(alpha_value: f64) f64 {
    return if (alpha_value < 0.0) -@sqrt(-alpha_value) else @sqrt(alpha_value);
}

fn writeAtoms(w: *std.Io.Writer, atoms: []const ztopo.input.Atom, simplex: ztopo.persistence.Simplex) !void {
    for (simplex.vertices[0 .. simplex.dim + 1], 0..) |v, k| {
        if (k > 0) try w.writeByte(',');
        const a = atoms[v];
        try w.print("{s}:{s}{d}:{s}", .{
            std.mem.trimEnd(u8, &a.chain, " "),
            std.mem.trimEnd(u8, &a.resname, " "),
            a.resseq,
            std.mem.trimEnd(u8, &a.name, " "),
        });
    }
}

const Loaded = struct {
    atoms: []ztopo.input.Atom,
    radii: []f64,
    unknown: usize,
    /// Atom records in the file before any filter: the atom count a
    /// trajectory of this topology must have.
    records: usize,

    fn deinit(self: *Loaded, allocator: std.mem.Allocator) void {
        allocator.free(self.atoms);
        allocator.free(self.radii);
    }

    /// Drop the atoms that `selection` rejects and apply the radius
    /// override. Keeps the order; the slices shrink in place.
    fn restrict(self: *Loaded, allocator: std.mem.Allocator, selection: Selection, radius: ?f64) !void {
        if (selection.active()) {
            var n: usize = 0;
            var unknown: usize = 0;
            for (self.atoms, self.radii) |a, r| {
                if (!selection.matches(a)) continue;
                // Only structure files count unknown elements.
                if (self.unknown > 0 and !ztopo.radii.vdwRadius(a.element).known) unknown += 1;
                self.atoms[n] = a;
                self.radii[n] = r;
                n += 1;
            }
            self.atoms = try allocator.realloc(self.atoms, n);
            self.radii = try allocator.realloc(self.radii, n);
            self.unknown = unknown;
        }
        if (radius) |r| {
            @memset(self.radii, r);
            self.unknown = 0;
        }
    }
};

/// Structure files get van der Waals radii by element. A `.xyzr` file is
/// plain text with `x y z radius` per line (`#` starts a comment).
fn load(allocator: std.mem.Allocator, io: std.Io, path: []const u8, options: ztopo.input.Options) !Loaded {
    if (std.mem.endsWith(u8, path, ".xyzr")) {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
        defer allocator.free(bytes);
        return parseXyzr(allocator, bytes);
    }
    var structure = try ztopo.input.readFile(allocator, io, path, options);
    errdefer structure.deinit(allocator);
    const radii = try allocator.alloc(f64, structure.atoms.len);
    var unknown: usize = 0;
    for (structure.atoms, radii) |a, *r| {
        const rad = ztopo.radii.vdwRadius(a.element);
        if (!rad.known) unknown += 1;
        r.* = rad.radius;
    }
    return .{ .atoms = structure.atoms, .radii = radii, .unknown = unknown, .records = structure.records };
}

fn parseXyzr(allocator: std.mem.Allocator, bytes: []const u8) !Loaded {
    var atoms: std.ArrayList(ztopo.input.Atom) = .empty;
    errdefer atoms.deinit(allocator);
    var radii: std.ArrayList(f64) = .empty;
    errdefer radii.deinit(allocator);
    var lines = std.mem.tokenizeAny(u8, bytes, "\r\n");
    while (lines.next()) |raw| {
        const line = if (std.mem.indexOfScalar(u8, raw, '#')) |h| raw[0..h] else raw;
        var fields = std.mem.tokenizeAny(u8, line, " \t,");
        var v: [4]f64 = undefined;
        var n: usize = 0;
        while (fields.next()) |f| : (n += 1) {
            if (n == 4) return error.InvalidXyzr;
            v[n] = std.fmt.parseFloat(f64, f) catch return error.InvalidXyzr;
        }
        if (n == 0) continue;
        if (n != 4 or v[3] < 0.0) return error.InvalidXyzr;
        const serial: u32 = @intCast(atoms.items.len + 1);
        try atoms.append(allocator, .{
            .pos = .{ v[0], v[1], v[2] },
            .element = "X ".*,
            .name = "P   ".*,
            .resname = "PT  ".*,
            .chain = "    ".*,
            .resseq = @intCast(serial),
            .icode = ' ',
            .altloc = ' ',
            .is_hetatm = true,
            .serial = serial,
            .index = serial - 1,
        });
        try radii.append(allocator, v[3]);
    }
    const atoms_owned = try atoms.toOwnedSlice(allocator);
    errdefer allocator.free(atoms_owned);
    const records = atoms_owned.len;
    return .{ .atoms = atoms_owned, .radii = try radii.toOwnedSlice(allocator), .unknown = 0, .records = records };
}

/// Returns the number of voids written.
fn writeVoids(w: *std.Io.Writer, atoms: []const ztopo.input.Atom, voids: []const ztopo.voids.Void, config: Config) !usize {
    const prec: std.fmt.Number = .{ .mode = .decimal, .precision = config.precision };
    var written: usize = 0;
    try w.writeAll("void\ttetrahedra\ttet_volume\tbirth\tdeath\tatoms\tresidues\n");
    for (voids) |v| {
        if (!(v.death - v.birth > config.min_persistence)) continue;
        written += 1;
        try w.print("{d}\t{d}\t", .{ written, v.tetrahedra });
        for ([_]f64{ v.tet_volume, v.birth, v.death }) |x| {
            try w.printFloat(x, prec);
            try w.writeByte('\t');
        }
        try w.print("{d}\t", .{v.atoms.len});
        // Lining residues in atom order, each listed once.
        var first = true;
        for (v.atoms, 0..) |ai, k| {
            const a = atoms[ai];
            var seen = false;
            for (v.atoms[0..k]) |bi| {
                const b = atoms[bi];
                if (b.resseq == a.resseq and b.icode == a.icode and std.mem.eql(u8, &b.chain, &a.chain)) {
                    seen = true;
                    break;
                }
            }
            if (seen) continue;
            if (!first) try w.writeByte(',');
            first = false;
            try w.print("{s}:{s}{d}", .{
                std.mem.trimEnd(u8, &a.chain, " "),
                std.mem.trimEnd(u8, &a.resname, " "),
                a.resseq,
            });
        }
        try w.writeByte('\n');
    }
    return written;
}

/// One row per grid level: the level in both units, then b0, b1, b2.
fn writeBettiCurve(
    allocator: std.mem.Allocator,
    w: *std.Io.Writer,
    pairs: []const ztopo.persistence.Pair,
    grid: ztopo.vectorize.Grid,
    config: Config,
) !void {
    // On the radius scale the pairs are mapped instead of the grid: the
    // signed square root is monotone, so the counts are the same.
    var mapped: ?[]ztopo.persistence.Pair = null;
    defer if (mapped) |m| allocator.free(m);
    if (config.grid_scale == .radius) {
        const m = try allocator.dupe(ztopo.persistence.Pair, pairs);
        for (m) |*p| {
            p.birth = radiusScale(p.birth);
            if (!p.isEssential()) p.death = radiusScale(p.death);
        }
        mapped = m;
    }
    const curve = try ztopo.vectorize.bettiCurve(allocator, mapped orelse pairs, grid);
    defer allocator.free(curve);

    const prec: std.fmt.Number = .{ .mode = .decimal, .precision = config.precision };
    try w.print("{s}\tradius\tb0\tb1\tb2\n", .{valueName(config)});
    for (curve, 0..) |b, i| {
        const x = grid.at(i);
        const alpha_value = if (config.grid_scale == .radius) x * @abs(x) else x;
        const radius = if (config.grid_scale == .radius) x else radiusOf(config, x);
        try w.printFloat(alpha_value, prec);
        try w.writeByte('\t');
        try w.printFloat(radius, prec);
        try w.print("\t{d}\t{d}\t{d}\n", .{ b[0], b[1], b[2] });
    }
}

/// One row per homology dimension: the image row by row, the persistence
/// sample `j` outermost (`p<j>_b<i>`).
/// The pairs on the scale of the grids: with `--grid-scale radius` births
/// and deaths become signed radii. Caller frees the result.
fn gridPairs(allocator: std.mem.Allocator, pairs: []const ztopo.persistence.Pair, config: Config) ![]ztopo.persistence.Pair {
    const mapped = try allocator.dupe(ztopo.persistence.Pair, pairs);
    if (config.grid_scale == .radius) {
        for (mapped) |*p| {
            p.birth = radiusScale(p.birth);
            if (!p.isEssential()) p.death = radiusScale(p.death);
        }
    }
    return mapped;
}

/// The first two columns of a row sampled at grid value `x`: the
/// filtration value and its radius.
fn writeLevel(w: *std.Io.Writer, x: f64, config: Config) !void {
    const prec: std.fmt.Number = .{ .mode = .decimal, .precision = config.precision };
    const value = if (config.grid_scale == .radius) x * @abs(x) else x;
    const radius = if (config.grid_scale == .radius) x else radiusOf(config, x);
    try w.printFloat(value, prec);
    try w.writeByte('\t');
    try w.printFloat(radius, prec);
}

fn writeLandscape(
    allocator: std.mem.Allocator,
    w: *std.Io.Writer,
    pairs: []const ztopo.persistence.Pair,
    grid: ztopo.vectorize.Grid,
    config: Config,
) !void {
    const mapped = try gridPairs(allocator, pairs, config);
    defer allocator.free(mapped);
    const prec: std.fmt.Number = .{ .mode = .decimal, .precision = config.precision };
    try w.print("dim\t{s}\tradius", .{valueName(config)});
    for (1..config.layers + 1) |k| try w.print("\tl{d}", .{k});
    try w.writeByte('\n');
    for (0..ztopo.vectorize.dims) |dim| {
        if (!reportsDim(config, dim)) continue;
        const values = try ztopo.vectorize.landscape(allocator, mapped, @intCast(dim), grid, config.layers);
        defer allocator.free(values);
        for (0..grid.n) |i| {
            try w.print("{d}\t", .{dim});
            try writeLevel(w, grid.at(i), config);
            for (0..config.layers) |k| {
                try w.writeByte('\t');
                try w.printFloat(values[k * grid.n + i], prec);
            }
            try w.writeByte('\n');
        }
    }
}

fn writeSilhouette(
    allocator: std.mem.Allocator,
    w: *std.Io.Writer,
    pairs: []const ztopo.persistence.Pair,
    grid: ztopo.vectorize.Grid,
    config: Config,
) !void {
    const mapped = try gridPairs(allocator, pairs, config);
    defer allocator.free(mapped);
    const values = try ztopo.vectorize.silhouette(allocator, mapped, grid, config.power);
    defer allocator.free(values);
    const prec: std.fmt.Number = .{ .mode = .decimal, .precision = config.precision };
    try w.print("{s}\tradius", .{valueName(config)});
    for (0..ztopo.vectorize.dims) |dim| {
        if (reportsDim(config, dim)) try w.print("\ts{d}", .{dim});
    }
    try w.writeByte('\n');
    for (values, 0..) |row, i| {
        try writeLevel(w, grid.at(i), config);
        for (row, 0..) |v, dim| {
            if (!reportsDim(config, dim)) continue;
            try w.writeByte('\t');
            try w.printFloat(v, prec);
        }
        try w.writeByte('\n');
    }
}

fn writeImage(
    allocator: std.mem.Allocator,
    w: *std.Io.Writer,
    pairs: []const ztopo.persistence.Pair,
    grid: ztopo.vectorize.ImageGrid,
    config: Config,
) !void {
    // Pairs are filtered in alpha units, then moved to the unit of the grid.
    var kept: std.ArrayList(ztopo.persistence.Pair) = .empty;
    defer kept.deinit(allocator);
    for (pairs) |p| {
        if (p.isEssential() or !(p.death - p.birth > config.min_persistence)) continue;
        var q = p;
        if (config.grid_scale == .radius) {
            q.birth = radiusScale(p.birth);
            q.death = radiusScale(p.death);
        }
        try kept.append(allocator, q);
    }
    const images = try ztopo.vectorize.persistenceImage(allocator, kept.items, grid);
    defer for (images) |image| allocator.free(image);

    try w.writeAll("dim");
    for (0..grid.persistence.n) |j| {
        for (0..grid.birth.n) |i| try w.print("\tp{d}_b{d}", .{ j, i });
    }
    try w.writeByte('\n');
    const prec: std.fmt.Number = .{ .mode = .decimal, .precision = config.precision };
    for (images, 0..) |image, dim| {
        if (!reportsDim(config, dim)) continue;
        try w.print("{d}", .{dim});
        for (image) |v| {
            try w.writeByte('\t');
            try w.printFloat(v, prec);
        }
        try w.writeByte('\n');
    }
}

/// The finite and essential pairs that pass --min-persistence.
fn keptPairs(allocator: std.mem.Allocator, pairs: []const ztopo.persistence.Pair, min_persistence: f64) ![]ztopo.persistence.Pair {
    var kept: std.ArrayList(ztopo.persistence.Pair) = .empty;
    errdefer kept.deinit(allocator);
    for (pairs) |p| {
        if (p.death - p.birth > min_persistence) try kept.append(allocator, p);
    }
    return kept.toOwnedSlice(allocator);
}

/// Directions of the sliced Wasserstein distance.
const sliced_directions = 64;

/// One row per dimension: distances between this diagram and the
/// reference, in alpha units. The exact Wasserstein distance is cubic and
/// is written as `-` above its size limit.
fn writeDistance(
    allocator: std.mem.Allocator,
    w: *std.Io.Writer,
    pairs: []const ztopo.persistence.Pair,
    config: Config,
) !void {
    const dist = ztopo.distance;
    const mine = try keptPairs(allocator, pairs, config.min_persistence);
    defer allocator.free(mine);
    const prec: std.fmt.Number = .{ .mode = .decimal, .precision = config.precision };
    try w.writeAll("dim\tpairs\tref_pairs\tbottleneck\twasserstein\tsliced_wasserstein\n");
    for (0..3) |k| {
        if (!reportsDim(config, k)) continue;
        const dim: u8 = @intCast(k);
        var counts: [2]usize = .{ 0, 0 };
        for (mine) |p| counts[0] += @intFromBool(p.dim == dim);
        for (config.reference) |p| counts[1] += @intFromBool(p.dim == dim);
        try w.print("{d}\t{d}\t{d}", .{ k, counts[0], counts[1] });
        const exact: ?f64 = dist.wasserstein(allocator, mine, config.reference, dim, 1.0) catch |err| switch (err) {
            error.TooLarge => null,
            else => |e| return e,
        };
        const values = [_]?f64{
            try dist.bottleneck(allocator, mine, config.reference, dim),
            exact,
            try dist.slicedWasserstein(allocator, mine, config.reference, dim, sliced_directions),
        };
        for (values) |value| {
            try w.writeByte('\t');
            if (value) |x| {
                if (std.math.isInf(x)) try w.writeAll("inf") else try w.printFloat(x, prec);
            } else try w.writeByte('-');
        }
        try w.writeByte('\n');
    }
}

fn sameResidue(a: ztopo.input.Atom, b: ztopo.input.Atom) bool {
    return a.resseq == b.resseq and a.icode == b.icode and std.mem.eql(u8, &a.chain, &b.chain);
}

/// Residues of `ids` in order of first appearance, each listed once.
fn writeResidues(w: *std.Io.Writer, atoms: []const ztopo.input.Atom, ids: []const u32) !void {
    var first = true;
    for (ids, 0..) |ai, k| {
        const a = atoms[ai];
        var seen = false;
        for (ids[0..k]) |bi| {
            if (sameResidue(a, atoms[bi])) {
                seen = true;
                break;
            }
        }
        if (seen) continue;
        if (!first) try w.writeByte(',');
        first = false;
        try w.print("{s}:{s}{d}", .{
            std.mem.trimEnd(u8, &a.chain, " "),
            std.mem.trimEnd(u8, &a.resname, " "),
            a.resseq,
        });
    }
}

/// One row per H1/H2 pair with a representative cycle. H1 cycles are
/// written as closed loops of atoms (several loops separated by `|`), H2
/// cycles as the atoms of their triangles. Returns the pairs per dimension.
fn writeCycles(
    allocator: std.mem.Allocator,
    w: *std.Io.Writer,
    atoms: []const ztopo.input.Atom,
    points: []const ztopo.Vec3,
    analysis: ztopo.Analysis,
    config: Config,
) ![3]usize {
    const cyc = ztopo.cycles;
    const simplices = analysis.filtration.simplices;
    const prec: std.fmt.Number = .{ .mode = .decimal, .precision = config.precision };
    var reported: [3]usize = .{ 0, 0, 0 };

    var index: ?cyc.EdgeIndex = null;
    defer if (index) |*ix| ix.deinit(allocator);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(allocator);

    try w.writeAll("dim\tbirth\tdeath\tpersistence\tsimplices\tloops\tlength\tatoms\tresidues\n");
    for (analysis.homology.pairs, 0..) |p, pi| {
        if (p.dim != 1 and p.dim != 2) continue;
        if (!reportsDim(config, p.dim)) continue;
        if (p.isEssential() or !(p.death - p.birth > config.min_persistence)) continue;
        var cycle = cyc.representative(allocator, analysis.homology, pi) catch |err| switch (err) {
            error.CycleNotStored => continue,
            else => |e| return e,
        };
        defer cycle.deinit(allocator);
        reported[p.dim] += 1;

        try w.print("{d}\t", .{p.dim});
        for ([_]f64{ p.birth, p.death, p.death - p.birth }) |x| {
            try w.printFloat(x, prec);
            try w.writeByte('\t');
        }
        ids.clearRetainingCapacity();
        if (p.dim == 1) {
            var shortened: ?cyc.Shortened = null;
            defer if (shortened) |*s| s.deinit(allocator);
            if (!config.raw_cycles) {
                if (index == null) index = try cyc.EdgeIndex.init(allocator, simplices);
                shortened = try cyc.shorten(allocator, &index.?, points, simplices, p, cycle);
            }
            const used = if (shortened) |s| s.cycle else cycle;
            const loops = try cyc.loops(allocator, points, simplices, used);
            defer cyc.freeLoops(allocator, loops);
            var total: f64 = 0.0;
            for (loops) |l| total += l.length;
            try w.print("{d}\t{d}\t", .{ used.simplices.len, loops.len });
            try w.printFloat(total, prec);
            try w.writeByte('\t');
            for (loops, 0..) |l, li| {
                if (li > 0) try w.writeByte('|');
                for (l.vertices, 0..) |v, k| {
                    if (k > 0) try w.writeByte(',');
                    try writeAtoms(w, atoms, .{ .dim = 0, .vertices = .{ v, 0, 0, 0 }, .value = 0.0 });
                }
                try ids.appendSlice(allocator, l.vertices);
            }
        } else {
            for (cycle.simplices) |si| try ids.appendSlice(allocator, simplices[si].vertices[0..3]);
            std.mem.sort(u32, ids.items, {}, std.sort.asc(u32));
            var n: usize = 0;
            for (ids.items) |v| {
                if (n == 0 or ids.items[n - 1] != v) {
                    ids.items[n] = v;
                    n += 1;
                }
            }
            ids.shrinkRetainingCapacity(n);
            try w.print("{d}\t-\t-\t{d}", .{ cycle.simplices.len, n });
        }
        try w.writeByte('\t');
        try writeResidues(w, atoms, ids.items);
        try w.writeByte('\n');
    }
    return reported;
}

/// Alpha value of a grid sample, which is given in the configured unit.
fn gridAlpha(grid: ztopo.vectorize.Grid, i: usize, scale: GridScale) f64 {
    const x = grid.at(i);
    return if (scale == .radius) x * @abs(x) else x;
}

/// One row per level and dimension: the size of the Laplacian, its number
/// of zero eigenvalues (the Betti number, or the persistent Betti number
/// with --persistent) and statistics of the non-zero eigenvalues.
fn writeLaplacian(
    allocator: std.mem.Allocator,
    w: *std.Io.Writer,
    log: *std.Io.Writer,
    path: []const u8,
    simplices: []const ztopo.persistence.Simplex,
    pairs: []const ztopo.persistence.Pair,
    grid: ztopo.vectorize.Grid,
    config: Config,
) !void {
    const lap = ztopo.laplacian;
    const prec: std.fmt.Number = .{ .mode = .decimal, .precision = config.precision };
    const name = valueName(config);
    if (config.persistent) try w.print("{s}\t{s}_to\t", .{ name, name }) else try w.print("{s}\tradius\t", .{name});
    try w.writeAll("dim\tsize\tzeros\tnonzero\tmin\tmax\tmean\tstd\tmedian\tsum_squares\n");
    const rows: usize = if (config.persistent) grid.n - 1 else grid.n;
    for (0..rows) |i| {
        const a = gridAlpha(grid, i, config.grid_scale);
        const b = if (config.persistent) gridAlpha(grid, i + 1, config.grid_scale) else a;
        for (0..3) |k| {
            if (!reportsDim(config, k)) continue;
            // Above the dense solver's limit a Hodge Laplacian still gets
            // the part of the summary that sparse methods give; a
            // persistent Laplacian is a dense Schur complement and does not.
            var size: usize = 0;
            const s: lap.Summary = dense: {
                var spec = (if (config.persistent)
                    lap.persistentSpectrum(allocator, simplices, @intCast(k), a, b)
                else
                    lap.spectrum(allocator, simplices, @intCast(k), a)) catch |err| switch (err) {
                    error.TooLarge => {
                        if (config.persistent) return report(
                            log,
                            "{s}: the persistent Laplacian of dimension {d} at alpha={d} is too large for the dense solver (limit {d} simplices); select fewer atoms (e.g. --atoms CA), lower the level or use --dim",
                            .{ path, k, b, lap.max_dimension },
                        );
                        const zeros = ztopo.persistence.betti(pairs, a)[k];
                        const sparse = lap.sparseSummaryWith(allocator, simplices, @intCast(k), a, zeros, .{ .min = !config.skip_min }) catch |e| switch (e) {
                            error.NoConvergence => return report(log, "{s}: the largest eigenvalue of L{d} at alpha={d} did not converge", .{ path, k, a }),
                            error.InvalidZeros => return report(log, "{s}: L{d} at alpha={d} has more zero eigenvalues than its Betti number {d}", .{ path, k, a, zeros }),
                            else => return e,
                        };
                        if (!config.skip_min and sparse.nonzero > 0 and std.math.isNan(sparse.min)) {
                            try log.print("Warning: {s}: the smallest non-zero eigenvalue of L{d} at alpha={d} did not converge\n", .{ path, k, a });
                        }
                        size = sparse.zeros + sparse.nonzero;
                        break :dense sparse;
                    },
                    else => |e| return e,
                };
                defer spec.deinit(allocator);
                size = spec.values.len;
                break :dense lap.summarize(spec.values, lap.default_zero_tol);
            };
            try w.printFloat(a, prec);
            try w.writeByte('\t');
            try w.printFloat(if (config.persistent) b else radiusOf(config, a), prec);
            try w.print("\t{d}\t{d}\t{d}\t{d}", .{ k, size, s.zeros, s.nonzero });
            for ([_]f64{ s.min, s.max, s.mean, s.std, s.median, s.sum_squares }) |x| {
                try w.writeByte('\t');
                // Left out by the sparse path: the median always, min on
                // request or when it did not converge.
                if (std.math.isNan(x)) try w.writeByte('-') else try w.printFloat(x, prec);
            }
            try w.writeByte('\n');
        }
    }
}

/// One row per homology dimension, in alpha units (A^2).
fn writeStats(w: *std.Io.Writer, pairs: []const ztopo.persistence.Pair, config: Config) !void {
    const prec: std.fmt.Number = .{ .mode = .decimal, .precision = config.precision };
    try w.writeAll("dim\tcount\tessential\ttotal_persistence\tmax_persistence\tmean_persistence\tmean_birth\tmean_death\tentropy\n");
    for (ztopo.vectorize.stats(pairs, config.min_persistence), 0..) |s, dim| {
        if (!reportsDim(config, dim)) continue;
        try w.print("{d}\t{d}\t{d}", .{ dim, s.count, s.essential });
        for ([_]f64{ s.total_persistence, s.max_persistence, s.meanPersistence(), s.mean_birth, s.mean_death, s.entropy }) |x| {
            try w.writeByte('\t');
            try w.printFloat(x, prec);
        }
        try w.writeByte('\n');
    }
}

/// Writes a message to `log`; the caller returns the error to give up on
/// the current file.
fn report(log: *std.Io.Writer, comptime format: []const u8, args: anytype) error{Reported} {
    log.print("Error: " ++ format ++ "\n", args) catch {};
    return error.Reported;
}

/// Analyses one file: the table goes to `w`, messages to `log`. With
/// `summary` the counts of the complex are logged too. `error.Reported`
/// means the reason is already in `log`.
fn analyze(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    config: Config,
    w: *std.Io.Writer,
    log: *std.Io.Writer,
    summary: bool,
) !void {
    var loaded = load(allocator, io, path, config.input) catch |err|
        return report(log, "cannot read {s}: {s}", .{ path, @errorName(err) });
    defer loaded.deinit(allocator);
    try loaded.restrict(allocator, config.select, config.radius);
    if (loaded.atoms.len == 0) return report(log, "{s}: no atoms selected", .{path});

    const points = try allocator.alloc(ztopo.Vec3, loaded.atoms.len);
    defer allocator.free(points);
    for (loaded.atoms, points) |a, *p| p.* = a.pos;
    return analyzePoints(allocator, path, loaded, points, config, w, log, summary);
}

/// Analyses the atoms of `loaded` placed at `points` (the positions stored
/// in the atoms are not used, so a trajectory frame can supply its own).
/// `path` names the input in messages.
fn analyzePoints(
    allocator: std.mem.Allocator,
    path: []const u8,
    loaded: Loaded,
    points: []const ztopo.Vec3,
    config: Config,
    w: *std.Io.Writer,
    log: *std.Io.Writer,
    summary: bool,
) !void {
    const atoms = loaded.atoms;
    const radii = loaded.radii;
    const unknown = loaded.unknown;

    const homology_options: ztopo.persistence.Options = .{
        .keep_cycles = config.cycles,
        .cycle_min_persistence = config.min_persistence,
        .coefficient = config.coeff,
    };
    var analysis = computeAnalysis(allocator, points, radii, config, homology_options) catch |err| switch (err) {
        error.TooManySimplices => return report(
            log,
            "{s}: the Rips complex is too large (the limit is {d} simplices when the complex is stored); lower --rips or --rips-dim, or select fewer atoms",
            .{ path, ztopo.rips.default_max_simplices },
        ),
        else => return report(log, "{s}: analysis failed: {s}", .{ path, @errorName(err) }),
    };
    defer analysis.deinit(allocator);

    var reported: [3]usize = .{ 0, 0, 0 };
    var n_voids: usize = 0;
    if (config.voids) {
        var found = try ztopo.voids.findVoids(allocator, points, analysis.filtration.simplices, analysis.homology.pairs, config.level);
        defer found.deinit(allocator);
        n_voids = try writeVoids(w, atoms, found.items, config);
    } else if (config.betti_curve) |grid| {
        try writeBettiCurve(allocator, w, analysis.homology.pairs, grid, config);
    } else if (config.landscape) |grid| {
        try writeLandscape(allocator, w, analysis.homology.pairs, grid, config);
    } else if (config.silhouette) |grid| {
        try writeSilhouette(allocator, w, analysis.homology.pairs, grid, config);
    } else if (config.stats) {
        try writeStats(w, analysis.homology.pairs, config);
    } else if (config.image) |grid| {
        try writeImage(allocator, w, analysis.homology.pairs, grid, config);
    } else if (config.distance != null) {
        try writeDistance(allocator, w, analysis.homology.pairs, config);
    } else if (config.laplacian) |grid| {
        try writeLaplacian(allocator, w, log, path, analysis.filtration.simplices, analysis.homology.pairs, grid, config);
    } else if (config.cycles) {
        reported = try writeCycles(allocator, w, atoms, points, analysis, config);
    } else {
        try w.writeAll("dim\tbirth\tdeath\tpersistence\tbirth_radius\tdeath_radius\tbirth_atoms\tdeath_atoms\n");
        const simplices = analysis.filtration.simplices;
        for (analysis.homology.pairs) |p| {
            if (p.dim > 2) continue;
            if (!reportsDim(config, p.dim)) continue;
            if (!(p.death - p.birth > config.min_persistence)) continue;
            reported[p.dim] += 1;
            const prec: std.fmt.Number = .{ .mode = .decimal, .precision = config.precision };
            try w.print("{d}\t", .{p.dim});
            const death_radius = if (p.isEssential()) std.math.inf(f64) else radiusOf(config, p.death);
            for ([_]f64{ p.birth, p.death, p.death - p.birth, radiusOf(config, p.birth), death_radius }) |x| {
                if (std.math.isInf(x)) try w.writeAll("inf") else try w.printFloat(x, prec);
                try w.writeByte('\t');
            }
            try writeAtoms(w, atoms, simplices[p.birth_simplex]);
            try w.writeByte('\t');
            if (p.isEssential()) {
                try w.writeByte('-');
            } else {
                try writeAtoms(w, atoms, simplices[p.death_simplex]);
            }
            try w.writeByte('\n');
        }
    }
    try w.flush();

    if (summary) {
        const c = analysis.filtration.counts;
        const b = analysis.betti(config.level);
        try log.print("atoms: {d} ({d} redundant, {d} with unknown element)\n", .{ atoms.len, analysis.triangulation.redundant.len, unknown });
        if (config.rips != null and !ripsNeedsComplex(config)) {
            try log.print("complex: {d} vertices (Rips simplices are not stored)\n", .{c.vertices});
        } else {
            try log.print("complex: {d} vertices, {d} edges, {d} triangles, {d} tetrahedra\n", .{ c.vertices, c.edges, c.triangles, c.tetrahedra });
        }
        try log.print("betti at {s}={d}: b0={d} b1={d} b2={d}\n", .{ valueName(config), config.level, b[0], b[1], b[2] });
        if (config.voids) {
            try log.print("voids reported: {d}\n", .{n_voids});
        } else if (config.betti_curve) |grid| {
            try log.print("levels reported: {d}\n", .{grid.n});
        } else if (config.landscape orelse config.silhouette) |grid| {
            try log.print("levels reported: {d}\n", .{grid.n});
        } else if (config.stats or config.laplacian != null or config.image != null or config.distance != null) {
            // The table is the report.
        } else {
            try log.print("pairs reported: H0={d} H1={d} H2={d}\n", .{ reported[0], reported[1], reported[2] });
        }
        if (config.measure) {
            const weights = try allocator.alloc(f64, radii.len);
            defer allocator.free(weights);
            for (radii, weights) |rad, *wt| wt.* = ztopo.radii.weight(rad, config.probe);
            var m = ztopo.measure.unionOfBalls(allocator, points, weights, analysis.filtration.simplices) catch |err|
                return report(log, "{s}: measure failed: {s}", .{ path, @errorName(err) });
            defer m.deinit(allocator);
            try log.print("union of balls: volume={d:.3} A^3 area={d:.3} A^2\n", .{ m.volume, m.area });
        }
    }
    const r = analysis.report;
    if (!config.quiet and !r.ok()) {
        try log.print(
            "Warning: {s}: triangulation check failed ({d} non-manifold, {d} overlapping, {d} irregular faces; worst excess {e:.2}). Results may contain spurious classes.\n",
            .{ path, r.non_manifold_faces, r.overlapping_pairs, r.irregular_faces, r.worst_excess },
        );
    }
}

/// Diagram of the --distance reference, filtered like the inputs. Lives in
/// `arena`; exits with a message when the reference cannot be analysed.
fn referencePairs(arena: std.mem.Allocator, io: std.Io, path: []const u8, config: Config) ![]const ztopo.persistence.Pair {
    var loaded = load(arena, io, path, config.input) catch |err|
        fail("cannot read {s}: {s}", .{ path, @errorName(err) });
    try loaded.restrict(arena, config.select, config.radius);
    if (loaded.atoms.len == 0) fail("{s}: no atoms selected", .{path});
    const points = try arena.alloc(ztopo.Vec3, loaded.atoms.len);
    for (loaded.atoms, points) |a, *p| p.* = a.pos;
    const analysis = computeAnalysis(arena, points, loaded.radii, config, .{ .coefficient = config.coeff }) catch |err|
        fail("{s}: analysis failed: {s}", .{ path, @errorName(err) });
    return keptPairs(arena, analysis.homology.pairs, config.min_persistence);
}

const Outcome = struct {
    out: []u8,
    log: []u8,
    failed: bool,

    fn deinit(self: Outcome, allocator: std.mem.Allocator) void {
        allocator.free(self.out);
        allocator.free(self.log);
    }

    /// Takes what the two writers hold. Running out of memory here counts
    /// as a failure of the task.
    fn take(out: *std.Io.Writer.Allocating, log: *std.Io.Writer.Allocating, failed_before: bool) Outcome {
        var failed = failed_before;
        const empty: []u8 = &.{};
        const out_bytes = out.toOwnedSlice() catch blk: {
            failed = true;
            break :blk empty;
        };
        const log_bytes = log.toOwnedSlice() catch blk: {
            failed = true;
            break :blk empty;
        };
        return .{ .out = out_bytes, .log = log_bytes, .failed = failed };
    }
};

/// `analyze` into memory, for one file of a batch. Never fails: whatever
/// goes wrong ends up in `log` with `failed` set.
fn analyzeBuffered(allocator: std.mem.Allocator, io: std.Io, path: []const u8, config: Config) Outcome {
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    var log: std.Io.Writer.Allocating = .init(allocator);
    defer log.deinit();
    var failed = false;
    analyze(allocator, io, path, config, &out.writer, &log.writer, false) catch |err| {
        failed = true;
        if (err != error.Reported) log.writer.print("Error: {s}: {s}\n", .{ path, @errorName(err) }) catch {};
    };
    return Outcome.take(&out, &log, failed);
}

/// One frame of a trajectory, analysed into memory. Owns and frees `points`.
fn analyzeFrame(allocator: std.mem.Allocator, loaded: *const Loaded, points: []ztopo.Vec3, frame: usize, config: Config) Outcome {
    defer allocator.free(points);
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    var log: std.Io.Writer.Allocating = .init(allocator);
    defer log.deinit();
    var name_buffer: [32]u8 = undefined;
    const name = std.fmt.bufPrint(&name_buffer, "frame {d}", .{frame}) catch unreachable;
    var failed = false;
    analyzePoints(allocator, name, loaded.*, points, config, &out.writer, &log.writer, false) catch |err| {
        failed = true;
        if (err != error.Reported) log.writer.print("Error: {s}: {s}\n", .{ name, @errorName(err) }) catch {};
    };
    return Outcome.take(&out, &log, failed);
}

/// The trajectory formats of `ztraj-io`, chosen by file extension.
/// Coordinates come out in Angstrom whatever the format stores.
const Trajectory = union(enum) {
    xtc: traj_io.xtc.XtcReader,
    trr: traj_io.trr.TrrReader,
    dcd: traj_io.dcd.DcdReader,
    nc: traj_io.nc.NcReader,

    const Format = std.meta.Tag(Trajectory);

    fn formatOf(path: []const u8) ?Format {
        const extensions = [_]struct { []const u8, Format }{
            .{ ".xtc", .xtc }, .{ ".trr", .trr }, .{ ".dcd", .dcd },
            .{ ".nc", .nc },   .{ ".ncdf", .nc },
        };
        for (extensions) |e| {
            if (std.ascii.endsWithIgnoreCase(path, e[0])) return e[1];
        }
        return null;
    }

    fn open(io: std.Io, allocator: std.mem.Allocator, path: []const u8, format: Format) !Trajectory {
        return switch (format) {
            .xtc => .{ .xtc = try .open(io, allocator, path) },
            .trr => .{ .trr = try .open(io, allocator, path) },
            .dcd => .{ .dcd = try .open(io, allocator, path) },
            .nc => .{ .nc = try .open(io, allocator, path) },
        };
    }

    fn deinit(self: *Trajectory) void {
        switch (self.*) {
            inline else => |*reader| reader.deinit(),
        }
    }

    fn nAtoms(self: *const Trajectory) usize {
        return switch (self.*) {
            inline else => |*reader| reader.nAtoms(),
        };
    }

    /// The frame is valid until the next call.
    fn next(self: *Trajectory) !?*const traj_io.types.Frame {
        return switch (self.*) {
            inline else => |*reader| try reader.next(),
        };
    }
};

const FrameTask = struct {
    task: Task,
    frame: usize,
    time: f32,
};

/// A trajectory: the single input gives the atoms, `--traj` their positions.
/// Frames are read in order, `jobs` of them are analysed at a time and the
/// tables are written in frame order. Returns the number of frames that
/// failed.
fn runTrajectory(init: std.process.Init, config: Config) !usize {
    const allocator = init.gpa;
    const io = init.io;
    const path = config.paths.items[0];
    const traj_path = config.traj.?;

    var loaded = load(allocator, io, path, config.input) catch |err|
        fail("cannot read {s}: {s}", .{ path, @errorName(err) });
    defer loaded.deinit(allocator);
    try loaded.restrict(allocator, config.select, config.radius);
    if (loaded.atoms.len == 0) fail("{s}: no atoms selected", .{path});

    const format = Trajectory.formatOf(traj_path) orelse
        fail("{s}: unknown trajectory format (expected .xtc, .trr, .dcd or .nc)", .{traj_path});
    var trajectory = Trajectory.open(io, allocator, traj_path, format) catch |err|
        fail("cannot read {s}: {s}", .{ traj_path, @errorName(err) });
    defer trajectory.deinit();
    if (trajectory.nAtoms() != loaded.records) fail(
        "{s} has {d} atoms but {s} has {d} atom records; the structure must list every atom of the trajectory (filters such as --hydrogens only choose what is analysed)",
        .{ traj_path, trajectory.nAtoms(), path, loaded.records },
    );

    var buffer: [64 * 1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &buffer);
    const w = &stdout.interface;

    const cpus = std.Thread.getCpuCount() catch 1;
    const jobs = @max(1, config.jobs orelse cpus);
    // A ring of the frames in flight, oldest at `head`.
    const ring = try allocator.alloc(FrameTask, jobs);
    defer allocator.free(ring);
    var head: usize = 0;
    var in_flight: usize = 0;
    // On an early exit (a closed pipe) the tasks in flight still own memory.
    defer for (0..in_flight) |k| ring[(head + k) % jobs].task.await(io).deinit(allocator);

    var analysed: usize = 0;
    var failed: usize = 0;
    var header_written = false;
    var index: usize = 0;
    var at_end = false;
    while (!at_end or in_flight > 0) {
        if (at_end or in_flight == jobs) {
            var oldest = ring[head];
            const outcome = oldest.task.await(io);
            head = (head + 1) % jobs;
            in_flight -= 1;
            defer outcome.deinit(allocator);
            analysed += 1;
            std.debug.print("{s}", .{outcome.log});
            if (outcome.failed) {
                failed += 1;
                continue;
            }
            const lead: table_json.Lead = .{ .frame = .{ .index = oldest.frame, .time = oldest.time } };
            emit(w, config, lead, outcome.out, &header_written) catch outputFailed(&stdout);
            continue;
        }
        if (config.stop) |stop| {
            if (index >= stop) {
                at_end = true;
                continue;
            }
        }
        const frame = (trajectory.next() catch |err| {
            // Frames already read are still reported.
            std.debug.print("Error: {s}: frame {d}: {s}\n", .{ traj_path, index, @errorName(err) });
            failed += 1;
            at_end = true;
            continue;
        }) orelse {
            at_end = true;
            continue;
        };
        defer index += 1;
        if (index < config.start or (index - config.start) % config.stride != 0) continue;

        const points = try allocator.alloc(ztopo.Vec3, loaded.atoms.len);
        for (loaded.atoms, points) |a, *p| p.* = .{ frame.x[a.index], frame.y[a.index], frame.z[a.index] };
        ring[(head + in_flight) % jobs] = .{
            .task = spawnFrame(allocator, io, &loaded, points, index, config),
            .frame = index,
            .time = frame.time,
        };
        in_flight += 1;
    }
    w.flush() catch outputFailed(&stdout);
    if (analysed == 0 and failed == 0) fail("{s}: no frames selected", .{traj_path});
    if (!config.quiet) std.debug.print("frames: {d} ({d} failed)\n", .{ analysed, failed });
    return failed;
}

fn spawnFrame(allocator: std.mem.Allocator, io: std.Io, loaded: *const Loaded, points: []ztopo.Vec3, frame: usize, config: Config) Task {
    // `points` is copied before either call, so only one of them frees it.
    return io.concurrent(analyzeFrame, .{ allocator, loaded, points, frame, config }) catch
        .{ .any_future = null, .result = analyzeFrame(allocator, loaded, points, frame, config) };
}

/// Copies one table to `w` with `prefix` in front of every row (the file of
/// a batch, the frame of a trajectory). The header (the first line of every
/// table) is written once per run, behind `prefix_header`.
fn writePrefixed(w: *std.Io.Writer, prefix_header: []const u8, prefix: []const u8, table: []const u8, header_written: *bool) !void {
    var lines = std.mem.splitScalar(u8, table, '\n');
    const header = lines.first();
    if (!header_written.* and header.len > 0) {
        try w.print("{s}\t{s}\n", .{ prefix_header, header });
        header_written.* = true;
    }
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        try w.print("{s}\t{s}\n", .{ prefix, line });
    }
}

/// Writes one finished table in the chosen format: a JSON record, or the
/// TSV rows with what they belong to in front.
fn emit(w: *std.Io.Writer, config: Config, lead: table_json.Lead, table: []const u8, header_written: *bool) !void {
    if (config.format == .json) {
        return table_json.writeRecord(w, lead, if (config.rips != null) "rips" else "alpha", table);
    }
    switch (lead) {
        .none => try w.writeAll(table),
        .file => |path| try writePrefixed(w, "file", path, table, header_written),
        .frame => |f| {
            var buffer: [64]u8 = undefined;
            const prefix = std.fmt.bufPrint(&buffer, "{d}\t{d}", .{ f.index, f.time }) catch unreachable;
            try writePrefixed(w, "frame\ttime", prefix, table, header_written);
        },
    }
}

/// A reader that stopped listening (`ztopo ... | head`) ends the run
/// quietly; any other write error is reported.
fn outputFailed(stdout: *const std.Io.File.Writer) noreturn {
    if (stdout.err) |err| {
        if (err == error.BrokenPipe) std.process.exit(1);
        fail("cannot write the output: {s}", .{@errorName(err)});
    }
    fail("cannot write the output", .{});
}

const Task = std.Io.Future(Outcome);

fn spawn(allocator: std.mem.Allocator, io: std.Io, path: []const u8, config: Config) Task {
    // Without a spare thread the file is simply analysed right here.
    return io.concurrent(analyzeBuffered, .{ allocator, io, path, config }) catch
        .{ .any_future = null, .result = analyzeBuffered(allocator, io, path, config) };
}

/// Several inputs: `jobs` files are in flight at a time and the tables are
/// written in input order. Returns the number of files that failed.
fn runBatch(init: std.process.Init, config: Config) !usize {
    const allocator = init.gpa;
    const io = init.io;
    const paths = config.paths.items;
    const cpus = std.Thread.getCpuCount() catch 1;
    const jobs = @max(1, @min(config.jobs orelse cpus, paths.len));

    var buffer: [64 * 1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &buffer);
    const w = &stdout.interface;

    // File i lives in slot i % jobs: the slot is refilled with file
    // i + jobs as soon as file i has been written.
    const slots = try allocator.alloc(Task, jobs);
    defer allocator.free(slots);
    var spawned: usize = 0;
    var done: usize = 0;
    // On an early exit (a closed pipe) the tasks in flight still own memory.
    defer for (done..spawned) |i| slots[i % jobs].await(io).deinit(allocator);
    while (spawned < jobs) : (spawned += 1) slots[spawned] = spawn(allocator, io, paths[spawned], config);

    var failed: usize = 0;
    var header_written = false;
    while (done < paths.len) {
        const slot = &slots[done % jobs];
        const outcome = slot.await(io);
        done += 1;
        defer outcome.deinit(allocator);
        if (spawned < paths.len) {
            slot.* = spawn(allocator, io, paths[spawned], config);
            spawned += 1;
        }
        std.debug.print("{s}", .{outcome.log});
        if (outcome.failed) {
            failed += 1;
            continue;
        }
        emit(w, config, .{ .file = paths[done - 1] }, outcome.out, &header_written) catch outputFailed(&stdout);
    }
    w.flush() catch outputFailed(&stdout);
    if (!config.quiet) std.debug.print("files: {d} ({d} failed)\n", .{ paths.len, failed });
    return failed;
}

/// One input: the table is streamed to stdout.
fn runSingle(init: std.process.Init, config: Config) !void {
    const allocator = init.gpa;
    var buffer: [64 * 1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(init.io, &buffer);
    var log: std.Io.Writer.Allocating = .init(allocator);
    defer log.deinit();
    const path = config.paths.items[0];
    // JSON needs the whole table before the record can be written.
    var table: std.Io.Writer.Allocating = .init(allocator);
    defer table.deinit();
    const w = if (config.format == .json) &table.writer else &stdout.interface;
    const result = analyze(allocator, init.io, path, config, w, &log.writer, !config.quiet);
    std.debug.print("{s}", .{log.written()});
    result catch |err| switch (err) {
        error.Reported => std.process.exit(2),
        error.WriteFailed => outputFailed(&stdout),
        else => |e| return e,
    };
    if (config.format == .json) {
        var header_written = false;
        emit(&stdout.interface, config, .{ .file = path }, table.written(), &header_written) catch outputFailed(&stdout);
        stdout.interface.flush() catch outputFailed(&stdout);
    }
}

/// Appends the non-empty lines of `list_path` to the inputs.
fn readList(arena: std.mem.Allocator, io: std.Io, list_path: []const u8, paths: *std.ArrayList([]const u8)) !void {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, list_path, arena, .unlimited);
    var lines = std.mem.tokenizeAny(u8, bytes, "\r\n");
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t");
        if (line.len > 0) try paths.append(arena, line);
    }
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args_z = try init.minimal.args.toSlice(arena);
    const args: []const []const u8 = @ptrCast(args_z);

    var config: Config = .{};
    const action = parseArgs(arena, args, &config);
    if (action == .run) {
        if (config.list) |list_path| {
            readList(arena, init.io, list_path, &config.paths) catch |err|
                fail("cannot read {s}: {s}", .{ list_path, @errorName(err) });
        }
        if (config.paths.items.len == 0) {
            std.debug.print(usage_text, .{build_options.version});
            std.process.exit(2);
        }
        if (config.distance) |reference| config.reference = try referencePairs(arena, init.io, reference, config);
    }
    switch (action) {
        .run => if (config.traj != null) {
            if (config.paths.items.len != 1) fail("--traj takes a single input structure", .{});
            if (try runTrajectory(init, config) > 0) std.process.exit(1);
        } else if (config.paths.items.len == 1) {
            try runSingle(init, config);
        } else {
            if (config.measure) fail("--measure takes a single input", .{});
            if (try runBatch(init, config) > 0) std.process.exit(1);
        },
        .help, .version => {
            var buffer: [4096]u8 = undefined;
            var stdout = std.Io.File.stdout().writerStreaming(init.io, &buffer);
            if (action == .help) {
                try stdout.interface.print(usage_text, .{build_options.version});
            } else {
                try stdout.interface.print("ztopo {s}\n", .{build_options.version});
            }
            try stdout.interface.flush();
        },
    }
}

test {
    _ = table_json;
}

test "parseArgs: landscape and silhouette options" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var config: Config = .{};
    const args = [_][]const u8{ "ztopo", "a.pdb", "--landscape", "0:4:5", "--layers", "3" };
    try std.testing.expectEqual(Action.run, parseArgs(arena.allocator(), &args, &config));
    try std.testing.expectEqual(@as(u32, 5), config.landscape.?.n);
    try std.testing.expectEqual(@as(usize, 3), config.layers);

    var other: Config = .{};
    const args2 = [_][]const u8{ "ztopo", "a.pdb", "--silhouette", "-1:1:3", "--power", "2" };
    try std.testing.expectEqual(Action.run, parseArgs(arena.allocator(), &args2, &other));
    try std.testing.expectEqual(@as(f64, 2.0), other.power);
    try std.testing.expect(other.silhouette != null);
}

test "Trajectory.formatOf: by extension" {
    try std.testing.expectEqual(Trajectory.Format.xtc, Trajectory.formatOf("run/md.XTC").?);
    try std.testing.expectEqual(Trajectory.Format.nc, Trajectory.formatOf("md.ncdf").?);
    try std.testing.expectEqual(Trajectory.Format.dcd, Trajectory.formatOf("md.dcd").?);
    try std.testing.expect(Trajectory.formatOf("md.pdb") == null);
}

test "parseArgs: trajectory and format options" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var config: Config = .{};
    const args = [_][]const u8{ "ztopo", "top.pdb", "--traj", "md.xtc", "--start", "10", "--stop", "100", "--stride", "5", "--format", "json" };
    try std.testing.expectEqual(Action.run, parseArgs(arena.allocator(), &args, &config));
    try std.testing.expectEqualStrings("md.xtc", config.traj.?);
    try std.testing.expectEqual(@as(usize, 10), config.start);
    try std.testing.expectEqual(@as(?usize, 100), config.stop);
    try std.testing.expectEqual(@as(usize, 5), config.stride);
    try std.testing.expectEqual(OutputFormat.json, config.format);
}

test "writePrefixed: one header per batch, path on every row" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var header_written = false;
    try writePrefixed(&out.writer, "file", "a.pdb", "dim\tcount\n0\t3\n1\t2\n", &header_written);
    try writePrefixed(&out.writer, "file", "b.pdb", "dim\tcount\n", &header_written);
    try writePrefixed(&out.writer, "file", "c.pdb", "dim\tcount\n2\t1\n", &header_written);
    try std.testing.expectEqualStrings(
        "file\tdim\tcount\na.pdb\t0\t3\na.pdb\t1\t2\nc.pdb\t2\t1\n",
        out.written(),
    );
}

test "parseArgs: several inputs and --jobs" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var config: Config = .{};
    _ = parseArgs(arena.allocator(), &.{ "ztopo", "a.pdb", "--jobs", "3", "b.cif", "--list", "more.txt" }, &config);
    try std.testing.expectEqual(@as(usize, 2), config.paths.items.len);
    try std.testing.expectEqualStrings("b.cif", config.paths.items[1]);
    try std.testing.expectEqual(@as(?usize, 3), config.jobs);
    try std.testing.expectEqualStrings("more.txt", config.list.?);
}

test "parseXyzr: comments, separators and blank lines" {
    const allocator = std.testing.allocator;
    var loaded = try parseXyzr(allocator, "# balls\n0 0 0 1.5\n\n1.0,2.0,3.0,2  # second\r\n\t4 5 6 0\n");
    defer loaded.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 3), loaded.atoms.len);
    try std.testing.expectEqual([3]f64{ 1.0, 2.0, 3.0 }, loaded.atoms[1].pos);
    try std.testing.expectEqual(@as(f64, 2.0), loaded.radii[1]);
    try std.testing.expectEqual(@as(u32, 3), loaded.atoms[2].serial);
}

test "parseXyzr: rejects malformed lines" {
    const allocator = std.testing.allocator;
    try std.testing.expectError(error.InvalidXyzr, parseXyzr(allocator, "0 0 0\n"));
    try std.testing.expectError(error.InvalidXyzr, parseXyzr(allocator, "0 0 0 1 2\n"));
    try std.testing.expectError(error.InvalidXyzr, parseXyzr(allocator, "0 0 x 1\n"));
    try std.testing.expectError(error.InvalidXyzr, parseXyzr(allocator, "0 0 0 -1\n"));
}

test "parseArgs: options and input path" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var config: Config = .{};
    const action = parseArgs(arena.allocator(), &.{ "ztopo", "--probe", "1.4", "--voids", "--level", "-0.5", "--altloc", "occupancy", "a.cif" }, &config);
    try std.testing.expectEqual(Action.run, action);
    try std.testing.expectEqual(@as(f64, 1.4), config.probe);
    try std.testing.expect(config.voids);
    try std.testing.expectEqual(@as(f64, -0.5), config.level);
    try std.testing.expectEqual(ztopo.input.AltlocPolicy.highest_occupancy, config.input.altloc);
    try std.testing.expectEqualStrings("a.cif", config.paths.items[0]);
    try std.testing.expectEqual(Action.version, parseArgs(arena.allocator(), &.{ "ztopo", "-V" }, &config));
}

test "radiusScale is a signed square root" {
    try std.testing.expectEqual(@as(f64, 2.0), radiusScale(4.0));
    try std.testing.expectEqual(@as(f64, -3.0), radiusScale(-9.0));
}

test "Selection: allow-lists on name, element and chain" {
    const atom: ztopo.input.Atom = .{
        .pos = .{ 0, 0, 0 },
        .element = "C ".*,
        .name = "CA  ".*,
        .resname = "ALA ".*,
        .chain = "A   ".*,
        .resseq = 1,
        .icode = ' ',
        .altloc = ' ',
        .is_hetatm = false,
        .serial = 1,
    };
    try std.testing.expect((Selection{}).matches(atom));
    try std.testing.expect(!(Selection{}).active());
    try std.testing.expect((Selection{ .atoms = "N,CA,C" }).matches(atom));
    try std.testing.expect(!(Selection{ .atoms = "C" }).matches(atom));
    try std.testing.expect((Selection{ .elements = "n,c" }).matches(atom));
    try std.testing.expect(!(Selection{ .elements = "CA" }).matches(atom));
    try std.testing.expect((Selection{ .chains = "B,A" }).matches(atom));
    try std.testing.expect(!(Selection{ .atoms = "CA", .chains = "B" }).matches(atom));
}

test "parseGrid" {
    const g = parseGrid("-2:10.5:26").?;
    try std.testing.expectEqual(@as(f64, -2.0), g.lo);
    try std.testing.expectEqual(@as(f64, 10.5), g.hi);
    try std.testing.expectEqual(@as(u32, 26), g.n);
    try std.testing.expect(parseGrid("0:1") == null);
    try std.testing.expect(parseGrid("1:0:5") == null);
    try std.testing.expect(parseGrid("0:1:0") == null);
    try std.testing.expect(parseGrid("0:1:5:6") == null);
    try std.testing.expect(parseGrid("a:1:5") == null);
}

test "parseArgs: cycle options" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var config: Config = .{};
    _ = parseArgs(arena.allocator(), &.{ "ztopo", "--cycles", "--raw-cycles", "--dim", "1", "--min-persistence", "2", "a.pdb" }, &config);
    try std.testing.expect(config.cycles and config.raw_cycles);
    try std.testing.expectEqual(@as(?u8, 1), config.dim);
}

test "gridAlpha: radius grids are signed squares" {
    const grid: ztopo.vectorize.Grid = .{ .lo = -2.0, .hi = 2.0, .n = 3 };
    try std.testing.expectEqual(@as(f64, -4.0), gridAlpha(grid, 0, .radius));
    try std.testing.expectEqual(@as(f64, 4.0), gridAlpha(grid, 2, .radius));
    try std.testing.expectEqual(@as(f64, 2.0), gridAlpha(grid, 2, .alpha));
}

test "parseImage" {
    const g = parseImage("-4:20:15.5:32").?;
    try std.testing.expectEqual(@as(f64, -4.0), g.birth.lo);
    try std.testing.expectEqual(@as(f64, 20.0), g.birth.hi);
    try std.testing.expectEqual(@as(u32, 32), g.birth.n);
    try std.testing.expectEqual(@as(f64, 0.0), g.persistence.lo);
    try std.testing.expectEqual(@as(f64, 15.5), g.persistence.hi);
    try std.testing.expectEqual(@as(u32, 32), g.persistence.n);
    try std.testing.expect(parseImage("0:1:8") == null);
    try std.testing.expect(parseImage("0:1:-2:8") == null);
    try std.testing.expect(parseImage("1:0:2:8") == null);
    try std.testing.expect(parseImage("0:1:2:0") == null);
}

test "parseArgs: Rips options" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var config: Config = .{};
    _ = parseArgs(arena.allocator(), &.{ "ztopo", "--rips", "inf", "--rips-dim", "3", "--dim", "2", "a.pdb" }, &config);
    try std.testing.expect(std.math.isInf(config.rips.?));
    try std.testing.expectEqual(@as(u8, 3), config.rips_dim);
    var other: Config = .{};
    _ = parseArgs(arena.allocator(), &.{ "ztopo", "--rips", "8.5", "a.pdb" }, &other);
    try std.testing.expectEqual(@as(?f64, 8.5), other.rips);
    try std.testing.expectEqual(@as(u8, 2), other.rips_dim);
}
