//! PDB format reader: ATOM / HETATM fixed columns and MODEL / ENDMDL.
//!
//! Models are counted by their ENDMDL records, so the MODEL serial is not
//! used and atoms outside any MODEL / ENDMDL pair belong to the model that
//! would come next.

const std = @import("std");
const input = @import("input.zig");

const Atom = input.Atom;
const Collector = input.Collector;

pub fn parse(collector: *Collector, bytes: []const u8) input.ParseError!void {
    const target = collector.options.model;
    var model: u32 = 1;

    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (std.mem.startsWith(u8, line, "ENDMDL")) {
            if (model == target) return;
            model += 1;
            continue;
        }
        if (model != target) continue;

        const is_hetatm = std.mem.startsWith(u8, line, "HETATM");
        if (!is_hetatm and !std.mem.startsWith(u8, line, "ATOM  ")) continue;
        // Coordinates end in column 54
        if (line.len < 54) return error.InvalidCoordinate;

        const name_raw = line[12..16];
        const resname = std.mem.trim(u8, line[17..20], " ");
        const element = element: {
            if (line.len >= 78) {
                if (input.elementFromSymbol(line[76..78])) |e| break :element e;
            }
            break :element input.inferElement(name_raw, resname, is_hetatm, true);
        };

        const atom: Atom = .{
            .pos = .{
                try parseCoordinate(line[30..38]),
                try parseCoordinate(line[38..46]),
                try parseCoordinate(line[46..54]),
            },
            .element = element,
            .name = input.padded(4, std.mem.trim(u8, name_raw, " ")),
            .resname = input.padded(4, resname),
            .chain = input.padded(4, std.mem.trim(u8, line[21..22], " ")),
            .resseq = std.fmt.parseInt(i32, std.mem.trim(u8, line[22..26], " "), 10) catch 0,
            .icode = line[26],
            .altloc = line[16],
            .is_hetatm = is_hetatm,
            // Files with more than 99999 atoms overflow the serial columns
            .serial = std.fmt.parseInt(u32, std.mem.trim(u8, line[6..11], " "), 10) catch
                @intCast(collector.seen + 1),
        };
        const occupancy = if (line.len >= 60)
            std.fmt.parseFloat(f64, std.mem.trim(u8, line[54..60], " ")) catch 1.0
        else
            1.0;
        try collector.add(atom, resname, occupancy);
    }
}

fn parseCoordinate(field: []const u8) error{InvalidCoordinate}!f64 {
    return std.fmt.parseFloat(f64, std.mem.trim(u8, field, " ")) catch error.InvalidCoordinate;
}

// ===== Tests =====

const testing = std.testing;

fn parseText(text: []const u8, options: input.Options) !input.Structure {
    return input.parse(testing.allocator, text, .pdb, options);
}

fn expectNames(expected: []const []const u8, atoms: []const Atom) !void {
    try testing.expectEqual(expected.len, atoms.len);
    for (expected, atoms) |e, a| try testing.expectEqualStrings(e, std.mem.trimEnd(u8, &a.name, " "));
}

const basic =
    \\HEADER    TEST
    \\ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00  0.00           N
    \\ATOM      2  CA  ALA A   1      11.639   6.071  -5.147  1.00  0.00           C
    \\ATOM      3  H   ALA A   1      10.000   6.000  -6.000  1.00  0.00           H
    \\ATOM      4  D   ALA A   1      10.500   6.500  -6.500  1.00  0.00           D
    \\ATOM      5 FE   HEM B  12A    -20.000   1.500   3.250  0.50 10.00          FE
    \\HETATM    6 ZN    ZN B 201       1.000   2.000   3.000  1.00 10.00          ZN2+
    \\HETATM    7  O   HOH B 301       5.000   5.000   5.000  1.00 20.00           O
    \\END
;

test "pdb: fields" {
    var s = try parseText(basic, .{});
    defer s.deinit(testing.allocator);
    try expectNames(&.{ "N", "CA", "FE", "ZN" }, s.atoms);

    const n = s.atoms[0];
    try testing.expectEqual([3]f64{ 11.104, 6.134, -6.504 }, n.pos);
    try testing.expectEqualStrings("N ", &n.element);
    try testing.expectEqualStrings("ALA ", &n.resname);
    try testing.expectEqualStrings("A   ", &n.chain);
    try testing.expectEqual(@as(i32, 1), n.resseq);
    try testing.expectEqual(@as(u8, ' '), n.icode);
    try testing.expectEqual(@as(u8, ' '), n.altloc);
    try testing.expectEqual(@as(u32, 1), n.serial);
    try testing.expect(!n.is_hetatm);

    const fe = s.atoms[2];
    try testing.expectEqualStrings("FE", &fe.element);
    try testing.expectEqual(@as(u8, 'A'), fe.icode);
    try testing.expectEqual(@as(i32, 12), fe.resseq);
    try testing.expectEqual(@as(f64, -20.0), fe.pos[0]);

    const zn = s.atoms[3];
    try testing.expectEqualStrings("ZN", &zn.element);
    try testing.expect(zn.is_hetatm);
    try testing.expectEqual(@as(u32, 6), zn.serial);
}

test "pdb: hydrogens including deuterium" {
    var s = try parseText(basic, .{ .include_hydrogens = true });
    defer s.deinit(testing.allocator);
    try expectNames(&.{ "N", "CA", "H", "D", "FE", "ZN" }, s.atoms);
    try testing.expectEqualStrings("H ", &s.atoms[2].element);
    try testing.expectEqualStrings("D ", &s.atoms[3].element);
}

test "pdb: water and HETATM filters" {
    var with_water = try parseText(basic, .{ .include_water = true });
    defer with_water.deinit(testing.allocator);
    try expectNames(&.{ "N", "CA", "FE", "ZN", "O" }, with_water.atoms);

    var no_het = try parseText(basic, .{ .include_hetatm = false, .include_water = true });
    defer no_het.deinit(testing.allocator);
    try expectNames(&.{ "N", "CA", "FE" }, no_het.atoms);
}

test "pdb: element fallback from the atom name" {
    const text =
        \\ATOM      1  N   ALA A   1       1.000   0.000   0.000  1.00  0.00
        \\ATOM      2  CA  ALA A   1       2.000   0.000   0.000  1.00  0.00
        \\ATOM      3 HG21 VAL A   2       3.000   0.000   0.000  1.00  0.00
        \\ATOM      4 1HB  ALA A   1       4.000   0.000   0.000
        \\ATOM      5  SG  CYS A   3       5.000   0.000   0.000  1.00  0.00      A1   12
        \\HETATM    6 CA    CA A 101       6.000   0.000   0.000  1.00  0.00
        \\HETATM    7 FE   HEM A 102       7.000   0.000   0.000  1.00  0.00
        \\HETATM    8 SE   MSE A 103       8.000   0.000   0.000  1.00  0.00
        \\HETATM    9  C1  LIG A 104       9.000   0.000   0.000  1.00  0.00
    ;
    var s = try parseText(text, .{ .include_hydrogens = true });
    defer s.deinit(testing.allocator);
    const expected = [_][]const u8{ "N ", "C ", "H ", "H ", "S ", "CA", "FE", "SE", "C " };
    try testing.expectEqual(expected.len, s.atoms.len);
    for (expected, s.atoms) |e, a| try testing.expectEqualStrings(e, &a.element);
}

const models =
    \\MODEL        1
    \\ATOM      1  N   ALA A   1       1.000   0.000   0.000  1.00  0.00           N
    \\ATOM      2  CA  ALA A   1       2.000   0.000   0.000  1.00  0.00           C
    \\ENDMDL
    \\MODEL        2
    \\ATOM      1  N   ALA A   1      11.000   0.000   0.000  1.00  0.00           N
    \\ATOM      2  CA  ALA A   1      12.000   0.000   0.000  1.00  0.00           C
    \\ENDMDL
    \\END
;

test "pdb: model selection" {
    var first = try parseText(models, .{});
    defer first.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 2), first.atoms.len);
    try testing.expectEqual(@as(f64, 1.0), first.atoms[0].pos[0]);

    var second = try parseText(models, .{ .model = 2 });
    defer second.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 2), second.atoms.len);
    try testing.expectEqual(@as(f64, 11.0), second.atoms[0].pos[0]);

    try testing.expectError(error.ModelNotFound, parseText(models, .{ .model = 3 }));
    try testing.expectError(error.ModelNotFound, parseText(basic, .{ .model = 2 }));
}

test "pdb: CRLF line endings" {
    const text = "ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00  0.00           N  \r\n" ++
        "ATOM      2  CA  ALA A   1       2.000   0.000   0.000\r\n";
    var s = try parseText(text, .{});
    defer s.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 2), s.atoms.len);
    try testing.expectEqual(@as(f64, 3.0), s.atoms[0].pos[2]);
    try testing.expectEqualStrings("C ", &s.atoms[1].element);
}

test "pdb: errors" {
    try testing.expectError(error.NoAtoms, parseText("HEADER\nEND\n", .{}));
    try testing.expectError(error.NoAtoms, parseText("HETATM    7  O   HOH B 301       5.000   5.000   5.000\n", .{}));
    try testing.expectError(error.InvalidCoordinate, parseText("ATOM      1  N   ALA A   1       1.000   2.000\n", .{}));
    try testing.expectError(error.InvalidCoordinate, parseText("ATOM      1  N   ALA A   1       1.000   2.000     abc\n", .{}));
    try testing.expectError(error.InvalidCoordinate, parseText("ATOM      1  N   ALA A   1       1.000   2.000     nan\n", .{}));
}

const altlocs =
    \\ATOM      1  N   SER A   1       1.000   0.000   0.000  1.00  0.00           N
    \\ATOM      2  CA ASER A   1       2.000   0.000   0.000  0.30  0.00           C
    \\ATOM      3  CA BSER A   1       3.000   0.000   0.000  0.70  0.00           C
    \\ATOM      4  CB BSER A   1       4.000   0.000   0.000  0.70  0.00           C
    \\ATOM      5  CB CSER A   1       5.000   0.000   0.000  0.30  0.00           C
    \\ATOM      6  OG ASER A   1       6.000   0.000   0.000  0.50  0.00           O
    \\ATOM      7  OG BSER A   1       7.000   0.000   0.000  0.50  0.00           O
    \\ATOM      8  N   GLY A   2       8.000   0.000   0.000  1.00  0.00           N
;

fn expectSerials(expected: []const u32, atoms: []const Atom) !void {
    try testing.expectEqual(expected.len, atoms.len);
    for (expected, atoms) |e, a| try testing.expectEqual(e, a.serial);
}

test "pdb: altloc first" {
    var s = try parseText(altlocs, .{});
    defer s.deinit(testing.allocator);
    try expectSerials(&.{ 1, 2, 4, 6, 8 }, s.atoms);
    try testing.expectEqual(@as(u8, 'A'), s.atoms[1].altloc);
}

test "pdb: altloc highest occupancy" {
    var s = try parseText(altlocs, .{ .altloc = .highest_occupancy });
    defer s.deinit(testing.allocator);
    // Serial 6 wins the tie with 7 by coming first
    try expectSerials(&.{ 1, 3, 4, 6, 8 }, s.atoms);
}

test "pdb: altloc all" {
    var s = try parseText(altlocs, .{ .altloc = .all });
    defer s.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 8), s.atoms.len);
}

const microheterogeneity =
    \\ATOM      1  N  ASER A   5       1.000   0.000   0.000  0.40  0.00           N
    \\ATOM      2  CA ASER A   5       2.000   0.000   0.000  0.40  0.00           C
    \\ATOM      3  OG ASER A   5       3.000   0.000   0.000  0.40  0.00           O
    \\ATOM      4  N  BPRO A   5       4.000   0.000   0.000  0.60  0.00           N
    \\ATOM      5  CA BPRO A   5       5.000   0.000   0.000  0.60  0.00           C
    \\ATOM      6  CD BPRO A   5       6.000   0.000   0.000  0.60  0.00           C
    \\ATOM      7  N   GLY A   6       7.000   0.000   0.000  1.00  0.00           N
;

test "pdb: altloc policies keep one residue per position" {
    var first = try parseText(microheterogeneity, .{});
    defer first.deinit(testing.allocator);
    try expectSerials(&.{ 1, 2, 3, 7 }, first.atoms);

    var best = try parseText(microheterogeneity, .{ .altloc = .highest_occupancy });
    defer best.deinit(testing.allocator);
    try expectSerials(&.{ 4, 5, 6, 7 }, best.atoms);
}

test "pdb: an atom without altloc drops the alternates of its site" {
    const text =
        \\ATOM      1  CA  ALA A   1       1.000   0.000   0.000  1.00  0.00           C
        \\ATOM      2  CA AALA A   1       2.000   0.000   0.000  0.50  0.00           C
        \\ATOM      3  CB AALA A   1       3.000   0.000   0.000  0.50  0.00           C
    ;
    var s = try parseText(text, .{});
    defer s.deinit(testing.allocator);
    try expectSerials(&.{ 1, 3 }, s.atoms);
}

test "pdb: altloc resolution only sees atoms that pass the filters" {
    const text =
        \\ATOM      1  H  AALA A   1       1.000   0.000   0.000  0.90  0.00           H
        \\HETATM    2  O  AHOH A   2       2.000   0.000   0.000  0.50  0.00           O
        \\HETATM    3  O  BHOH A   2       3.000   0.000   0.000  0.50  0.00           O
        \\ATOM      4  CA BALA A   1       4.000   0.000   0.000  0.10  0.00           C
    ;
    var s = try parseText(text, .{});
    defer s.deinit(testing.allocator);
    try expectSerials(&.{4}, s.atoms);
}
