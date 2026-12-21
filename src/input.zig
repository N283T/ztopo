//! Structure input (pipeline step 1): PDB, mmCIF, and BinaryCIF atoms with
//! explicit model, altloc, hydrogen and selection policies.
//!
//! Conventions follow the sibling tools (`zsasa`, `zpocket`):
//!
//! - Hydrogens are atoms whose element is H, D or T.
//! - Waters are residues named HOH, DOD, WAT, H2O, TIP or TIP3. They are
//!   dropped unless `include_water`, independent of `include_hetatm`.
//! - `Options.model` is the ordinal of the model in file order (1-based), not
//!   the serial written in the MODEL record or `pdbx_PDB_model_num`.
//! - Altloc policies are described on `AltlocPolicy`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const radii = @import("radii.zig");
const pdb = @import("input_pdb.zig");
const cif = @import("input_cif.zig");
const bcif = @import("input_bcif.zig");

pub const Atom = struct {
    pos: [3]f64,
    /// Uppercase element symbol, space padded ("C ", "FE"). Deuterium stays
    /// "D "; atoms whose element cannot be determined get "X ".
    element: [2]u8,
    /// Atom name, trimmed, left-justified and space padded.
    name: [4]u8,
    /// Residue / component ID, space padded, truncated to four characters.
    resname: [4]u8,
    /// Chain ID (auth asym ID for mmCIF), space padded, truncated to four
    /// characters.
    chain: [4]u8,
    resseq: i32,
    /// Insertion code, ' ' if none.
    icode: u8,
    /// Alternate location ID, ' ' if none.
    altloc: u8,
    is_hetatm: bool,
    serial: u32,
    /// 0-based ordinal of the atom record within its model, counted before
    /// any filter. Set by `Collector`; it is the atom's index in a
    /// trajectory written for the same topology.
    index: u32 = 0,
};

/// Which alternates (atoms with a non-blank altloc ID) survive. Atoms without
/// an altloc ID are always kept.
///
/// `first` and `highest_occupancy` decide in two steps, like `zsasa`:
///
/// 1. One residue per residue position (chain, resseq, icode). With
///    microheterogeneity the alternates of a position carry different residue
///    names; the residue of the first alternate (`first`) or the residue
///    whose first alternate has the highest occupancy (`highest_occupancy`)
///    survives and the alternates of the others are dropped.
/// 2. One alternate per atom site (atom name within the position): the first
///    in the file, or the one with the highest occupancy (ties go to the
///    first). A site that also has an atom without an altloc ID drops all of
///    its alternates.
pub const AltlocPolicy = enum { first, highest_occupancy, all };

pub const Options = struct {
    /// 1-based ordinal of the model to read. A file without model records is
    /// a single model.
    model: u32 = 1,
    include_hydrogens: bool = false,
    include_hetatm: bool = true,
    include_water: bool = false,
    altloc: AltlocPolicy = .first,
};

pub const Structure = struct {
    atoms: []Atom,
    /// Atom records of the selected model, before filtering.
    records: usize = 0,

    pub fn deinit(self: *Structure, allocator: Allocator) void {
        allocator.free(self.atoms);
        self.* = undefined;
    }
};

pub const Format = enum { pdb, mmcif, bcif };

pub const ParseError = error{
    /// The requested model does not exist in the file.
    ModelNotFound,
    /// The model exists but no atom passed the filters (or the file has no
    /// atom records at all).
    NoAtoms,
    /// A coordinate field is missing, not a number or not finite.
    InvalidCoordinate,
    /// mmCIF: no `_atom_site` category.
    MissingAtomSite,
    /// mmCIF: `_atom_site` lacks Cartn_x/y/z or has a ragged loop.
    InvalidAtomSite,
    /// mmCIF: unterminated quoted string or text field.
    InvalidCif,
} || Allocator.Error;

/// Guess the format from the file name (a trailing `.gz` is ignored), falling
/// back to the content: a file starting with a MessagePack map header is
/// BinaryCIF, a file whose first data line starts with `data_` is mmCIF,
/// anything else is PDB.
pub fn detectFormat(path: []const u8, bytes: []const u8) Format {
    var name = path;
    if (std.ascii.endsWithIgnoreCase(name, ".gz")) name = name[0 .. name.len - 3];
    if (std.ascii.endsWithIgnoreCase(name, ".bcif")) return .bcif;
    for ([_][]const u8{ ".cif", ".mmcif" }) |ext| {
        if (std.ascii.endsWithIgnoreCase(name, ext)) return .mmcif;
    }
    for ([_][]const u8{ ".pdb", ".ent", ".pdb1" }) |ext| {
        if (std.ascii.endsWithIgnoreCase(name, ext)) return .pdb;
    }

    if (bytes.len > 0) {
        const b = bytes[0];
        if ((b >= 0x80 and b <= 0x8f) or b == 0xde or b == 0xdf) return .bcif;
    }

    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        return if (std.ascii.startsWithIgnoreCase(line, "data_")) .mmcif else .pdb;
    }
    return .pdb;
}

/// Parse a structure from memory. The caller owns the result.
pub fn parse(allocator: Allocator, bytes: []const u8, format: Format, options: Options) ParseError!Structure {
    var collector: Collector = .{ .allocator = allocator, .options = options };
    defer collector.deinit();
    switch (format) {
        .pdb => try pdb.parse(&collector, bytes),
        .mmcif => try cif.parse(&collector, bytes),
        .bcif => try bcif.parse(&collector, bytes),
    }
    return collector.finish();
}

/// Read and parse a structure file. Gzip-compressed files are recognized by
/// their magic bytes and decompressed in memory.
pub fn readFile(allocator: Allocator, io: std.Io, path: []const u8, options: Options) !Structure {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(raw);

    if (isGzip(raw)) {
        const bytes = try gunzip(allocator, raw);
        defer allocator.free(bytes);
        return parse(allocator, bytes, detectFormat(path, bytes), options);
    }
    return parse(allocator, raw, detectFormat(path, raw), options);
}

// ===== Gzip =====

const gzip_magic = [_]u8{ 0x1f, 0x8b };

fn isGzip(bytes: []const u8) bool {
    return std.mem.startsWith(u8, bytes, &gzip_magic);
}

pub const GunzipError = error{ InvalidGzip, GzipChecksumMismatch } || Allocator.Error;

/// Decompress a gzip file held in memory. A gzip file is a series of members
/// (RFC 1952 section 2.2; bgzip writes many), so every member is decoded and
/// its CRC32 / ISIZE trailer verified, which `std.compress.flate` leaves to
/// the caller. Trailing bytes that are not a member are an error.
pub fn gunzip(allocator: Allocator, compressed: []const u8) GunzipError![]u8 {
    var input: std.Io.Reader = .fixed(compressed);
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();

    while (true) {
        const member_start = out.written().len;
        var decompress: std.compress.flate.Decompress = .init(&input, .gzip, &.{});
        _ = decompress.reader.streamRemaining(&out.writer) catch |err| switch (err) {
            error.WriteFailed => return error.OutOfMemory,
            error.ReadFailed => return error.InvalidGzip,
        };

        const member = out.written()[member_start..];
        const meta = decompress.container_metadata.gzip;
        if (std.hash.Crc32.hash(member) != meta.crc) return error.GzipChecksumMismatch;
        if (@as(u32, @truncate(member.len)) != meta.count) return error.GzipChecksumMismatch;

        const rest = compressed[input.seek..];
        if (rest.len == 0) break;
        if (!isGzip(rest)) return error.InvalidGzip;
    }
    return out.toOwnedSlice();
}

// ===== Shared by the format parsers =====

pub fn isWater(resname: []const u8) bool {
    for ([_][]const u8{ "HOH", "DOD", "WAT", "H2O", "TIP", "TIP3" }) |w| {
        if (std.ascii.eqlIgnoreCase(resname, w)) return true;
    }
    return false;
}

/// Copy `s` into a space-padded fixed array, truncating if it is longer.
pub fn padded(comptime n: usize, s: []const u8) [n]u8 {
    var out: [n]u8 = @splat(' ');
    const len = @min(n, s.len);
    @memcpy(out[0..len], s[0..len]);
    return out;
}

/// Read an element symbol field ("C", " C", "FE", "Fe", "O1-", "FE2+").
/// Returns null when it is blank or not an element symbol, so the caller
/// infers the element from the atom name. "D", "T" and "X" are accepted.
pub fn elementFromSymbol(field: []const u8) ?[2]u8 {
    const s = std.mem.trim(u8, field, " \t");
    var len: usize = 0;
    while (len < s.len and std.ascii.isAlphabetic(s[len])) len += 1;
    if (len == 0 or len > 2) return null;
    // What follows the letters may only be a charge
    for (s[len..]) |c| {
        if (!std.ascii.isDigit(c) and c != '+' and c != '-') return null;
    }
    var sym: [2]u8 = "  ".*;
    for (s[0..len], 0..) |c, i| sym[i] = std.ascii.toUpper(c);
    if (radii.atomicNumber(sym) != null) return sym;
    if (len == 1 and (sym[0] == 'D' or sym[0] == 'T' or sym[0] == 'X')) return sym;
    return null;
}

/// Infer the element from an atom name when the file gives none.
///
/// `name` is the name as written: for PDB the four raw columns 13-16, where a
/// name starting in column 13 (`column_aligned`) is, by the format's rule, a
/// two-letter element symbol or a four-character name; for mmCIF the bare
/// name with `column_aligned == false`.
///
/// A two-letter symbol is taken when nothing but digits follows it and
/// - the residue is named after it ("ZN" in ZN, "CA" in CA), or
/// - it is selenium ("SE" in MSE), or
/// - its first letter is not one of H, C, N, O, P, S, whose atom names carry
///   remoteness suffixes ("FE1", "MG", "ZN"), or
/// - the name is a column-aligned HETATM name with nothing after the symbol
///   ("CA  " calcium, "HG  " mercury).
/// Otherwise the first letter decides ("CA" -> C, "HG21" -> H, "1HB" -> H).
/// Returns "X " when that is not an element.
pub fn inferElement(name: []const u8, resname: []const u8, is_hetatm: bool, column_aligned: bool) [2]u8 {
    var start: usize = 0;
    while (start < name.len and !std.ascii.isAlphabetic(name[start])) start += 1;
    if (start == name.len) return "X ".*;
    const letters = name[start..];
    const first = std.ascii.toUpper(letters[0]);

    if (letters.len >= 2 and std.ascii.isAlphabetic(letters[1]) and (start == 0 or !column_aligned)) {
        const two: [2]u8 = .{ first, std.ascii.toUpper(letters[1]) };
        const rest = std.mem.trim(u8, letters[2..], " ");
        const rest_is_digits = for (rest) |c| {
            if (!std.ascii.isDigit(c)) break false;
        } else true;
        if (rest_is_digits and radii.atomicNumber(two) != null) {
            const suffixed = switch (first) {
                'H', 'C', 'N', 'O', 'P', 'S' => true,
                else => false,
            };
            const named_after = std.ascii.eqlIgnoreCase(std.mem.trim(u8, resname, " "), &two);
            if (named_after or
                std.mem.eql(u8, &two, "SE") or
                !suffixed or
                (column_aligned and is_hetatm and rest.len == 0))
            {
                return two;
            }
        }
    }

    const one: [2]u8 = .{ first, ' ' };
    if (radii.atomicNumber(one) != null or first == 'D') return one;
    return "X ".*;
}

/// Receives the atoms of the selected model from a format parser, applies the
/// hydrogen / HETATM / water filters and resolves alternates at the end.
pub const Collector = struct {
    allocator: Allocator,
    options: Options,
    atoms: std.ArrayList(Atom) = .empty,
    /// Occupancy per atom, parallel to `atoms`.
    occupancy: std.ArrayList(f32) = .empty,
    /// Atom records seen in the selected model, before filtering.
    seen: usize = 0,
    /// Set by the parser once it has reached the selected model.
    model_found: bool = false,

    pub fn deinit(self: *Collector) void {
        self.atoms.deinit(self.allocator);
        self.occupancy.deinit(self.allocator);
    }

    /// `resname` is the untruncated residue name of `atom`.
    pub fn add(self: *Collector, atom: Atom, resname: []const u8, occupancy: f64) ParseError!void {
        const index: u32 = @intCast(self.seen);
        self.seen += 1;
        self.model_found = true;
        for (atom.pos) |v| {
            if (!std.math.isFinite(v)) return error.InvalidCoordinate;
        }
        if (!self.options.include_hydrogens and radii.isHydrogen(atom.element)) return;
        if (!self.options.include_hetatm and atom.is_hetatm) return;
        if (!self.options.include_water and isWater(resname)) return;
        var kept = atom;
        kept.index = index;
        try self.atoms.append(self.allocator, kept);
        try self.occupancy.append(self.allocator, @floatCast(occupancy));
    }

    pub fn finish(self: *Collector) ParseError!Structure {
        if (!self.model_found) {
            // No atom records at all: model 1 exists but is empty
            return if (self.options.model > 1) error.ModelNotFound else error.NoAtoms;
        }
        if (self.options.altloc != .all) try self.resolveAltlocs();
        if (self.atoms.items.len == 0) return error.NoAtoms;
        return .{ .atoms = try self.atoms.toOwnedSlice(self.allocator), .records = self.seen };
    }

    const ResidueKey = struct { chain: [4]u8, resseq: i32, icode: u8 };
    const SiteKey = struct { residue: ResidueKey, name: [4]u8 };
    const ResidueChoice = struct {
        /// Residue name whose alternates survive.
        resname: [4]u8,
        occupancy: f32,
        /// Residue name of the previous alternate at this position, to spot
        /// the first alternate of each residue.
        last_resname: [4]u8,
    };
    const SiteChoice = struct {
        has_blank: bool = false,
        best: ?u32 = null,
    };

    fn resolveAltlocs(self: *Collector) Allocator.Error!void {
        const atoms = self.atoms.items;
        const occ = self.occupancy.items;
        const by_occupancy = self.options.altloc == .highest_occupancy;

        var has_alternates = false;
        for (atoms) |a| {
            if (a.altloc != ' ') {
                has_alternates = true;
                break;
            }
        }
        if (!has_alternates) return;

        var residues: std.AutoHashMapUnmanaged(ResidueKey, ResidueChoice) = .empty;
        defer residues.deinit(self.allocator);
        var sites: std.AutoHashMapUnmanaged(SiteKey, SiteChoice) = .empty;
        defer sites.deinit(self.allocator);

        // Step 1: one residue per position; note sites with a blank altloc
        for (atoms, occ) |a, o| {
            const rkey: ResidueKey = .{ .chain = a.chain, .resseq = a.resseq, .icode = a.icode };
            if (a.altloc == ' ') {
                const site = try sites.getOrPutValue(self.allocator, .{ .residue = rkey, .name = a.name }, .{});
                site.value_ptr.has_blank = true;
                continue;
            }
            const entry = try residues.getOrPut(self.allocator, rkey);
            if (!entry.found_existing) {
                entry.value_ptr.* = .{ .resname = a.resname, .occupancy = o, .last_resname = a.resname };
                continue;
            }
            const choice = entry.value_ptr;
            const first_of_residue = !std.mem.eql(u8, &choice.last_resname, &a.resname);
            choice.last_resname = a.resname;
            if (by_occupancy and first_of_residue and
                !std.mem.eql(u8, &choice.resname, &a.resname) and o > choice.occupancy)
            {
                choice.resname = a.resname;
                choice.occupancy = o;
            }
        }

        // Step 2: one alternate per atom site of the surviving residue
        for (atoms, occ, 0..) |a, o, i| {
            if (a.altloc == ' ') continue;
            const rkey: ResidueKey = .{ .chain = a.chain, .resseq = a.resseq, .icode = a.icode };
            if (!std.mem.eql(u8, &residues.get(rkey).?.resname, &a.resname)) continue;
            const site = try sites.getOrPutValue(self.allocator, .{ .residue = rkey, .name = a.name }, .{});
            if (site.value_ptr.has_blank) continue;
            if (site.value_ptr.best) |best| {
                if (!by_occupancy or o <= occ[best]) continue;
            }
            site.value_ptr.best = @intCast(i);
        }

        // Compact in file order
        var kept: usize = 0;
        for (atoms, 0..) |a, i| {
            if (a.altloc != ' ') {
                const rkey: ResidueKey = .{ .chain = a.chain, .resseq = a.resseq, .icode = a.icode };
                const site = sites.get(.{ .residue = rkey, .name = a.name }) orelse continue;
                if (site.has_blank or site.best != @as(u32, @intCast(i))) continue;
            }
            atoms[kept] = a;
            occ[kept] = occ[i];
            kept += 1;
        }
        self.atoms.shrinkRetainingCapacity(kept);
        self.occupancy.shrinkRetainingCapacity(kept);
    }
};

// ===== Tests =====

const testing = std.testing;

test {
    _ = pdb;
    _ = cif;
    _ = bcif;
    _ = radii;
}

test "atoms keep their record index through the filters" {
    const pdb_text =
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n" ++
        "ATOM      2  H   ALA A   1       1.000   0.000   0.000  1.00  0.00           H\n" ++
        "ATOM      3  CA  ALA A   1       2.000   0.000   0.000  1.00  0.00           C\n" ++
        "HETATM    4  O   HOH A   2       3.000   0.000   0.000  1.00  0.00           O\n" ++
        "ATOM      5  C   ALA A   1       4.000   0.000   0.000  1.00  0.00           C\n";
    var structure = try parse(std.testing.allocator, pdb_text, .pdb, .{});
    defer structure.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 5), structure.records);
    try std.testing.expectEqual(@as(usize, 3), structure.atoms.len);
    for ([_]u32{ 0, 2, 4 }, structure.atoms) |index, atom| {
        try std.testing.expectEqual(index, atom.index);
    }
}

test "detectFormat: by extension" {
    try testing.expectEqual(Format.pdb, detectFormat("1abc.pdb", ""));
    try testing.expectEqual(Format.pdb, detectFormat("pdb1abc.ent.gz", "data_x"));
    try testing.expectEqual(Format.mmcif, detectFormat("1abc.cif", ""));
    try testing.expectEqual(Format.mmcif, detectFormat("AF-P12345-F1-model_v6.CIF.GZ", ""));
    try testing.expectEqual(Format.mmcif, detectFormat("x.mmcif", "ATOM  "));
    try testing.expectEqual(Format.bcif, detectFormat("1abc.bcif", ""));
    try testing.expectEqual(Format.bcif, detectFormat("1abc.BCIF.GZ", ""));
}

test "detectFormat: by content" {
    try testing.expectEqual(Format.bcif, detectFormat("model", &.{ 0x83, 0xa7 }));
    try testing.expectEqual(Format.mmcif, detectFormat("model", "# comment\n\ndata_1ABC\n#\n"));
    try testing.expectEqual(Format.pdb, detectFormat("model", "HEADER    HYDROLASE\nATOM      1\n"));
    try testing.expectEqual(Format.pdb, detectFormat("", ""));
}

test "elementFromSymbol" {
    try testing.expectEqualStrings("C ", &elementFromSymbol(" C").?);
    try testing.expectEqualStrings("FE", &elementFromSymbol("Fe").?);
    try testing.expectEqualStrings("FE", &elementFromSymbol("FE2+").?);
    try testing.expectEqualStrings("O ", &elementFromSymbol("O1-").?);
    try testing.expectEqualStrings("D ", &elementFromSymbol("D").?);
    try testing.expectEqualStrings("X ", &elementFromSymbol("X").?);
    try testing.expect(elementFromSymbol("  ") == null);
    try testing.expect(elementFromSymbol("12") == null);
    try testing.expect(elementFromSymbol("QQ") == null);
    try testing.expect(elementFromSymbol("ABC") == null);
}

test "inferElement: PDB columns" {
    try testing.expectEqualStrings("C ", &inferElement(" CA ", "ALA", false, true));
    try testing.expectEqualStrings("N ", &inferElement(" N  ", "ALA", false, true));
    try testing.expectEqualStrings("H ", &inferElement("1HB ", "ALA", false, true));
    try testing.expectEqualStrings("H ", &inferElement("HG21", "VAL", false, true));
    try testing.expectEqualStrings("H ", &inferElement("HH11", "ARG", false, true));
    try testing.expectEqualStrings("D ", &inferElement(" D  ", "ALA", false, true));
    try testing.expectEqualStrings("CA", &inferElement("CA  ", "CA", true, true));
    try testing.expectEqualStrings("CA", &inferElement("CA  ", "LIG", true, true));
    try testing.expectEqualStrings("C ", &inferElement("CA  ", "ALA", false, true));
    try testing.expectEqualStrings("FE", &inferElement("FE  ", "HEM", true, true));
    try testing.expectEqualStrings("FE", &inferElement("FE1 ", "SF4", true, true));
    try testing.expectEqualStrings("ZN", &inferElement("ZN  ", "ZN", true, true));
    try testing.expectEqualStrings("SE", &inferElement("SE  ", "MSE", false, true));
    try testing.expectEqualStrings("N ", &inferElement("ND1 ", "HIS", true, true));
    try testing.expectEqualStrings("C ", &inferElement(" CD ", "PRO", false, true));
    try testing.expectEqualStrings("X ", &inferElement("    ", "ALA", false, true));
    try testing.expectEqualStrings("X ", &inferElement(" Q  ", "ALA", false, true));
}

test "inferElement: mmCIF names" {
    try testing.expectEqualStrings("C ", &inferElement("CA", "ALA", false, false));
    try testing.expectEqualStrings("C ", &inferElement("CA", "LIG", true, false));
    try testing.expectEqualStrings("CA", &inferElement("CA", "CA", true, false));
    try testing.expectEqualStrings("MG", &inferElement("MG", "MG", true, false));
    try testing.expectEqualStrings("FE", &inferElement("FE2", "FES", true, false));
    try testing.expectEqualStrings("H ", &inferElement("HG21", "VAL", false, false));
    try testing.expectEqualStrings("O ", &inferElement("O5'", "A", false, false));
}

test "isWater" {
    try testing.expect(isWater("HOH"));
    try testing.expect(isWater("DOD"));
    try testing.expect(isWater("TIP3"));
    try testing.expect(!isWater("ALA"));
}

test "gunzip: single and concatenated members" {
    const hello = [_]u8{
        0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03,
        0x01, 0x0c, 0x00, 0xf3, 0xff, 0x48, 0x65, 0x6c, 0x6c, 0x6f,
        0x20, 0x77, 0x6f, 0x72, 0x6c, 0x64, 0x0a, 0xd5, 0xe0, 0x39,
        0xb7, 0x0c, 0x00, 0x00, 0x00,
    };
    const one = try gunzip(testing.allocator, &hello);
    defer testing.allocator.free(one);
    try testing.expectEqualStrings("Hello world\n", one);

    const two = try gunzip(testing.allocator, &(hello ++ hello));
    defer testing.allocator.free(two);
    try testing.expectEqualStrings("Hello world\nHello world\n", two);

    var bad_crc = hello;
    bad_crc[27] ^= 0xff;
    try testing.expectError(error.GzipChecksumMismatch, gunzip(testing.allocator, &bad_crc));
    try testing.expectError(error.InvalidGzip, gunzip(testing.allocator, &(hello ++ [_]u8{ 0, 0 })));
    try testing.expectError(error.InvalidGzip, gunzip(testing.allocator, hello[0..20]));
}

test "readFile: plain and gzip files" {
    const gpa = testing.allocator;
    const io = testing.io;
    const pdb_text =
        "ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00  0.00           N  \n" ++
        "ATOM      2  CA  ALA A   1      11.639   6.071  -5.147  1.00  0.00           C  \n";

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "a.pdb", .data = pdb_text });
    const plain_path = try tmp.dir.realPathFileAlloc(io, "a.pdb", gpa);
    defer gpa.free(plain_path);

    var plain = try readFile(gpa, io, plain_path, .{});
    defer plain.deinit(gpa);
    try testing.expectEqual(@as(usize, 2), plain.atoms.len);

    // Stored-block gzip of the same text
    var gz: std.Io.Writer.Allocating = .init(gpa);
    defer gz.deinit();
    try gz.writer.writeAll(&.{ 0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x01 });
    try gz.writer.writeInt(u16, @intCast(pdb_text.len), .little);
    try gz.writer.writeInt(u16, ~@as(u16, @intCast(pdb_text.len)), .little);
    try gz.writer.writeAll(pdb_text);
    try gz.writer.writeInt(u32, std.hash.Crc32.hash(pdb_text), .little);
    try gz.writer.writeInt(u32, @intCast(pdb_text.len), .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "a.pdb.gz", .data = gz.written() });
    const gz_path = try tmp.dir.realPathFileAlloc(io, "a.pdb.gz", gpa);
    defer gpa.free(gz_path);

    var unzipped = try readFile(gpa, io, gz_path, .{});
    defer unzipped.deinit(gpa);
    try testing.expectEqualSlices(Atom, plain.atoms, unzipped.atoms);
}
