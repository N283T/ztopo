//! mmCIF reader: a CIF 1.1 tokenizer and the `_atom_site` category.
//!
//! Models are counted in file order by changes of `pdbx_PDB_model_num`, so
//! the model numbers themselves are not used.

const std = @import("std");
const input = @import("input.zig");

const Atom = input.Atom;
const Collector = input.Collector;

// ===== Tokenizer =====

pub const Token = union(enum) {
    /// `data_<name>`, `save_<name>`, `save_`, `global_`, `stop_`
    block,
    loop,
    /// Tag name including the leading underscore.
    tag: []const u8,
    value: Value,
    eof,
};

pub const Value = struct {
    text: []const u8,
    /// Quoted strings and text fields are never the null values `.` and `?`.
    quoted: bool,

    /// The text, or null for the CIF null values `.` (inapplicable) and `?`
    /// (unknown).
    pub fn get(self: Value) ?[]const u8 {
        if (!self.quoted and self.text.len == 1 and (self.text[0] == '.' or self.text[0] == '?')) return null;
        return self.text;
    }
};

pub const Tokenizer = struct {
    source: []const u8,
    pos: usize = 0,

    pub fn next(self: *Tokenizer) error{InvalidCif}!Token {
        const src = self.source;

        // Whitespace and comments
        while (self.pos < src.len) {
            const c = src[self.pos];
            if (isSpace(c)) {
                self.pos += 1;
            } else if (c == '#') {
                self.pos = std.mem.indexOfScalarPos(u8, src, self.pos, '\n') orelse src.len;
            } else break;
        }
        if (self.pos >= src.len) return .eof;

        const start = self.pos;
        const c = src[start];

        // Text field: a semicolon in the first column up to the next one
        if (c == ';' and (start == 0 or src[start - 1] == '\n')) {
            const end = std.mem.indexOfPos(u8, src, start + 1, "\n;") orelse return error.InvalidCif;
            self.pos = end + 2;
            return .{ .value = .{ .text = std.mem.trimEnd(u8, src[start + 1 .. end], "\r"), .quoted = true } };
        }

        // Quoted string: the closing quote is one followed by whitespace
        if (c == '\'' or c == '"') {
            var i = start + 1;
            while (i < src.len and src[i] != '\n') : (i += 1) {
                if (src[i] == c and (i + 1 == src.len or isSpace(src[i + 1]))) {
                    self.pos = i + 1;
                    return .{ .value = .{ .text = src[start + 1 .. i], .quoted = true } };
                }
            }
            return error.InvalidCif;
        }

        while (self.pos < src.len and !isSpace(src[self.pos])) self.pos += 1;
        const word = src[start..self.pos];

        if (c == '_') return .{ .tag = word };
        if (std.ascii.eqlIgnoreCase(word, "loop_")) return .loop;
        for ([_][]const u8{ "data_", "save_", "global_", "stop_" }) |keyword| {
            if (std.ascii.startsWithIgnoreCase(word, keyword)) return .block;
        }
        return .{ .value = .{ .text = word, .quoted = false } };
    }

    fn isSpace(c: u8) bool {
        return c == ' ' or c == '\t' or c == '\n' or c == '\r';
    }
};

// ===== _atom_site =====

const category = "_atom_site.";

const Column = enum {
    group_PDB,
    id,
    type_symbol,
    label_atom_id,
    auth_atom_id,
    label_alt_id,
    label_comp_id,
    auth_comp_id,
    label_asym_id,
    auth_asym_id,
    label_seq_id,
    auth_seq_id,
    pdbx_PDB_ins_code,
    Cartn_x,
    Cartn_y,
    Cartn_z,
    occupancy,
    pdbx_PDB_model_num,

    fn fromTag(tag: []const u8) ?Column {
        if (!std.ascii.startsWithIgnoreCase(tag, category)) return null;
        const item = tag[category.len..];
        for (std.enums.values(Column)) |column| {
            if (std.ascii.eqlIgnoreCase(item, @tagName(column))) return column;
        }
        return null;
    }
};

const Row = std.EnumArray(Column, ?[]const u8);

/// Turns `_atom_site` rows of the selected model into atoms.
const RowReader = struct {
    collector: *Collector,
    model: u32 = 0,
    last_model: ?[]const u8 = null,

    /// Returns false once the selected model has been passed.
    fn add(self: *RowReader, row: *const Row) input.ParseError!bool {
        const model_num = row.get(.pdbx_PDB_model_num) orelse "";
        if (self.last_model == null or !std.mem.eql(u8, self.last_model.?, model_num)) {
            self.last_model = model_num;
            self.model += 1;
        }
        const target = self.collector.options.model;
        if (self.model > target) return false;
        if (self.model < target) return true;

        const is_hetatm = if (row.get(.group_PDB)) |g| std.ascii.eqlIgnoreCase(g, "HETATM") else false;
        const name = row.get(.label_atom_id) orelse row.get(.auth_atom_id) orelse "";
        const resname = row.get(.label_comp_id) orelse row.get(.auth_comp_id) orelse "";
        const chain = row.get(.auth_asym_id) orelse row.get(.label_asym_id) orelse "";
        const seq = row.get(.auth_seq_id) orelse row.get(.label_seq_id) orelse "";
        const element = element: {
            if (row.get(.type_symbol)) |symbol| {
                if (input.elementFromSymbol(symbol)) |e| break :element e;
            }
            break :element input.inferElement(name, resname, is_hetatm, false);
        };

        const atom: Atom = .{
            .pos = .{
                try coordinate(row.get(.Cartn_x)),
                try coordinate(row.get(.Cartn_y)),
                try coordinate(row.get(.Cartn_z)),
            },
            .element = element,
            .name = input.padded(4, name),
            .resname = input.padded(4, resname),
            .chain = input.padded(4, chain),
            .resseq = std.fmt.parseInt(i32, seq, 10) catch 0,
            .icode = if (row.get(.pdbx_PDB_ins_code)) |s| (if (s.len > 0) s[0] else ' ') else ' ',
            .altloc = if (row.get(.label_alt_id)) |s| (if (s.len > 0) s[0] else ' ') else ' ',
            .is_hetatm = is_hetatm,
            .serial = serial: {
                if (row.get(.id)) |s| {
                    if (std.fmt.parseInt(u32, s, 10)) |n| break :serial n else |_| {}
                }
                break :serial @intCast(self.collector.seen + 1);
            },
        };
        const occupancy = if (row.get(.occupancy)) |s| std.fmt.parseFloat(f64, s) catch 1.0 else 1.0;
        try self.collector.add(atom, resname, occupancy);
        return true;
    }

    fn coordinate(field: ?[]const u8) error{InvalidCoordinate}!f64 {
        return std.fmt.parseFloat(f64, field orelse return error.InvalidCoordinate) catch error.InvalidCoordinate;
    }
};

/// Read the `_atom_site` category of the first data block that has one,
/// written as a loop or, for a single atom, as tag-value pairs.
pub fn parse(collector: *Collector, bytes: []const u8) input.ParseError!void {
    var tokenizer: Tokenizer = .{ .source = bytes };
    var rows: RowReader = .{ .collector = collector };

    // `_atom_site` as tag-value pairs
    var pairs: Row = .initFill(null);
    var has_pairs = false;

    var token = try tokenizer.next();
    while (true) {
        switch (token) {
            .eof => break,
            .loop => {
                // Header: map each loop column to an `_atom_site` item
                var columns: std.ArrayList(?Column) = .empty;
                defer columns.deinit(collector.allocator);
                var is_atom_site = false;
                token = try tokenizer.next();
                while (token == .tag) : (token = try tokenizer.next()) {
                    if (std.ascii.startsWithIgnoreCase(token.tag, category)) is_atom_site = true;
                    try columns.append(collector.allocator, Column.fromTag(token.tag));
                }
                if (!is_atom_site) {
                    while (token == .value) token = try tokenizer.next();
                    continue;
                }
                if (std.mem.indexOfScalar(?Column, columns.items, .Cartn_x) == null or
                    std.mem.indexOfScalar(?Column, columns.items, .Cartn_y) == null or
                    std.mem.indexOfScalar(?Column, columns.items, .Cartn_z) == null)
                {
                    return error.InvalidAtomSite;
                }

                var row: Row = .initFill(null);
                var i: usize = 0;
                while (token == .value) : (token = try tokenizer.next()) {
                    if (columns.items[i]) |column| row.set(column, token.value.get());
                    i += 1;
                    if (i == columns.items.len) {
                        i = 0;
                        if (!try rows.add(&row)) return;
                    }
                }
                if (i != 0) return error.InvalidAtomSite;
                return;
            },
            .tag => |tag| {
                const value = try tokenizer.next();
                if (value != .value) {
                    token = value;
                    continue;
                }
                if (std.ascii.startsWithIgnoreCase(tag, category)) {
                    has_pairs = true;
                    if (Column.fromTag(tag)) |column| pairs.set(column, value.value.get());
                }
            },
            .block => if (has_pairs) break,
            .value => {},
        }
        token = try tokenizer.next();
    }

    if (!has_pairs) return error.MissingAtomSite;
    _ = try rows.add(&pairs);
}

// ===== Tests =====

const testing = std.testing;

fn parseText(text: []const u8, options: input.Options) !input.Structure {
    return input.parse(testing.allocator, text, .mmcif, options);
}

fn expectSerials(expected: []const u32, atoms: []const Atom) !void {
    try testing.expectEqual(expected.len, atoms.len);
    for (expected, atoms) |e, a| try testing.expectEqual(e, a.serial);
}

test "tokenizer: values, quotes, text fields and comments" {
    const text =
        \\# comment
        \\data_TEST
        \\_a.plain  word # trailing comment
        \\_a.single 'it's quoted'
        \\_a.double "two words"
        \\_a.null   . ? '.' "?"
        \\_a.text
        \\;line one
        \\line two
        \\;
        \\loop_
        \\_b.x
        \\1 2;3 #4
    ;
    var t: Tokenizer = .{ .source = text };
    try testing.expect(try t.next() == .block);
    try testing.expectEqualStrings("_a.plain", (try t.next()).tag);
    try testing.expectEqualStrings("word", (try t.next()).value.get().?);
    try testing.expectEqualStrings("_a.single", (try t.next()).tag);
    try testing.expectEqualStrings("it's quoted", (try t.next()).value.get().?);
    try testing.expectEqualStrings("_a.double", (try t.next()).tag);
    try testing.expectEqualStrings("two words", (try t.next()).value.get().?);
    try testing.expectEqualStrings("_a.null", (try t.next()).tag);
    try testing.expect((try t.next()).value.get() == null);
    try testing.expect((try t.next()).value.get() == null);
    try testing.expectEqualStrings(".", (try t.next()).value.get().?);
    try testing.expectEqualStrings("?", (try t.next()).value.get().?);
    try testing.expectEqualStrings("_a.text", (try t.next()).tag);
    try testing.expectEqualStrings("line one\nline two", (try t.next()).value.get().?);
    try testing.expect(try t.next() == .loop);
    try testing.expectEqualStrings("_b.x", (try t.next()).tag);
    try testing.expectEqualStrings("1", (try t.next()).value.get().?);
    try testing.expectEqualStrings("2;3", (try t.next()).value.get().?);
    try testing.expect(try t.next() == .eof);
    try testing.expect(try t.next() == .eof);
}

test "tokenizer: unterminated values" {
    var quote: Tokenizer = .{ .source = "_a.b 'open\n" };
    _ = try quote.next();
    try testing.expectError(error.InvalidCif, quote.next());
    var text: Tokenizer = .{ .source = "_a.b\n;open\n" };
    _ = try text.next();
    try testing.expectError(error.InvalidCif, text.next());
}

const basic =
    \\data_TEST
    \\#
    \\loop_
    \\_entity.id
    \\_entity.pdbx_description
    \\1 'some protein'
    \\2 water
    \\#
    \\loop_
    \\_atom_site.group_PDB
    \\_atom_site.id
    \\_atom_site.type_symbol
    \\_atom_site.label_atom_id
    \\_atom_site.label_alt_id
    \\_atom_site.label_comp_id
    \\_atom_site.label_asym_id
    \\_atom_site.label_seq_id
    \\_atom_site.pdbx_PDB_ins_code
    \\_atom_site.Cartn_x
    \\_atom_site.Cartn_y
    \\_atom_site.Cartn_z
    \\_atom_site.occupancy
    \\_atom_site.B_iso_or_equiv
    \\_atom_site.auth_seq_id
    \\_atom_site.auth_asym_id
    \\_atom_site.pdbx_PDB_model_num
    \\ATOM   1 N  N     . ALA A 1 ? 11.104 6.134 -6.504 1.00 10.0 5   X 1
    \\ATOM   2 C  CA    . ALA A 1 ? 11.639 6.071 -5.147 1.00 10.0 5   X 1
    \\ATOM   3 H  H     . ALA A 1 ? 10.000 6.000 -6.000 1.00 10.0 5   X 1
    \\ATOM   4 D  D     . ALA A 1 ? 10.500 6.500 -6.500 1.00 10.0 5   X 1
    \\ATOM   5 O  "O5'" . A   B 2 A 1.0    2.0   3.0    1.00 10.0 12  Y 1
    \\HETATM 6 FE FE    . HEM C . ? -20.0  1.5   3.25   0.50 10.0 201 X 1
    \\HETATM 7 O  O     . HOH D . ? 5.0    5.0   5.0    1.00 10.0 301 X 1
    \\ATOM   8 N  N     . ALA A 1 ? 21.104 6.134 -6.504 1.00 10.0 5   X 2
    \\ATOM   9 C  CA    . ALA A 1 ? 21.639 6.071 -5.147 1.00 10.0 5   X 2
    \\#
    \\loop_
    \\_atom_site_anisotrop.id
    \\_atom_site_anisotrop.U[1][1]
    \\1 0.1
;

test "mmcif: fields" {
    var s = try parseText(basic, .{});
    defer s.deinit(testing.allocator);
    try expectSerials(&.{ 1, 2, 5, 6 }, s.atoms);

    const n = s.atoms[0];
    try testing.expectEqual([3]f64{ 11.104, 6.134, -6.504 }, n.pos);
    try testing.expectEqualStrings("N ", &n.element);
    try testing.expectEqualStrings("N   ", &n.name);
    try testing.expectEqualStrings("ALA ", &n.resname);
    try testing.expectEqualStrings("X   ", &n.chain);
    try testing.expectEqual(@as(i32, 5), n.resseq);
    try testing.expectEqual(@as(u8, ' '), n.icode);
    try testing.expectEqual(@as(u8, ' '), n.altloc);
    try testing.expect(!n.is_hetatm);

    const o5 = s.atoms[2];
    try testing.expectEqualStrings("O5' ", &o5.name);
    try testing.expectEqualStrings("A   ", &o5.resname);
    try testing.expectEqualStrings("Y   ", &o5.chain);
    try testing.expectEqual(@as(u8, 'A'), o5.icode);

    const fe = s.atoms[3];
    try testing.expectEqualStrings("FE", &fe.element);
    try testing.expectEqual(@as(i32, 201), fe.resseq);
    try testing.expect(fe.is_hetatm);
}

test "mmcif: hydrogens including deuterium" {
    var s = try parseText(basic, .{ .include_hydrogens = true });
    defer s.deinit(testing.allocator);
    try expectSerials(&.{ 1, 2, 3, 4, 5, 6 }, s.atoms);
    try testing.expectEqualStrings("D ", &s.atoms[3].element);
}

test "mmcif: water and HETATM filters" {
    var with_water = try parseText(basic, .{ .include_water = true });
    defer with_water.deinit(testing.allocator);
    try expectSerials(&.{ 1, 2, 5, 6, 7 }, with_water.atoms);

    var no_het = try parseText(basic, .{ .include_hetatm = false, .include_water = true });
    defer no_het.deinit(testing.allocator);
    try expectSerials(&.{ 1, 2, 5 }, no_het.atoms);
}

test "mmcif: model selection" {
    var second = try parseText(basic, .{ .model = 2 });
    defer second.deinit(testing.allocator);
    try expectSerials(&.{ 8, 9 }, second.atoms);
    try testing.expectEqual(@as(f64, 21.104), second.atoms[0].pos[0]);

    try testing.expectError(error.ModelNotFound, parseText(basic, .{ .model = 3 }));
}

const minimal =
    \\data_MIN
    \\loop_
    \\_atom_site.group_PDB
    \\_atom_site.type_symbol
    \\_atom_site.label_atom_id
    \\_atom_site.label_alt_id
    \\_atom_site.label_comp_id
    \\_atom_site.label_asym_id
    \\_atom_site.label_seq_id
    \\_atom_site.Cartn_x
    \\_atom_site.Cartn_y
    \\_atom_site.Cartn_z
    \\_atom_site.occupancy
    \\ATOM   ? N    . SER A 1 1.0 0.0 0.0 1.0
    \\ATOM   ? CA   A SER A 1 2.0 0.0 0.0 0.3
    \\ATOM   ? CA   B SER A 1 3.0 0.0 0.0 0.7
    \\ATOM   . HG21 . VAL A 2 4.0 0.0 0.0 1.0
    \\HETATM ? CA   . CA  B . 5.0 0.0 0.0 1.0
    \\HETATM ? FE1  . SF4 C . 6.0 0.0 0.0 1.0
    \\HETATM ? C1   . LIG D . 7.0 0.0 0.0 1.0
;

test "mmcif: element fallback and label fallbacks" {
    var s = try parseText(minimal, .{ .include_hydrogens = true, .altloc = .all });
    defer s.deinit(testing.allocator);
    const expected = [_][]const u8{ "N ", "C ", "C ", "H ", "CA", "FE", "C " };
    try testing.expectEqual(expected.len, s.atoms.len);
    for (expected, s.atoms) |e, a| try testing.expectEqualStrings(e, &a.element);

    // No id, auth_asym_id or auth_seq_id columns
    try expectSerials(&.{ 1, 2, 3, 4, 5, 6, 7 }, s.atoms);
    try testing.expectEqualStrings("A   ", &s.atoms[0].chain);
    try testing.expectEqual(@as(i32, 1), s.atoms[0].resseq);
    try testing.expectEqual(@as(i32, 0), s.atoms[4].resseq);
}

test "mmcif: altloc policies" {
    var first = try parseText(minimal, .{});
    defer first.deinit(testing.allocator);
    try expectSerials(&.{ 1, 2, 5, 6, 7 }, first.atoms);
    try testing.expectEqual(@as(u8, 'A'), first.atoms[1].altloc);

    var best = try parseText(minimal, .{ .altloc = .highest_occupancy });
    defer best.deinit(testing.allocator);
    try expectSerials(&.{ 1, 3, 5, 6, 7 }, best.atoms);

    var all = try parseText(minimal, .{ .altloc = .all });
    defer all.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 6), all.atoms.len);
}

test "mmcif: single atom as tag-value pairs" {
    const text =
        \\data_ONE
        \\_atom_site.group_PDB HETATM
        \\_atom_site.id 1
        \\_atom_site.type_symbol ZN
        \\_atom_site.label_atom_id ZN
        \\_atom_site.label_comp_id ZN
        \\_atom_site.Cartn_x 1.5
        \\_atom_site.Cartn_y 2.5
        \\_atom_site.Cartn_z 3.5
        \\_cell.length_a 10.0
    ;
    var s = try parseText(text, .{});
    defer s.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), s.atoms.len);
    try testing.expectEqualStrings("ZN", &s.atoms[0].element);
    try testing.expectEqual([3]f64{ 1.5, 2.5, 3.5 }, s.atoms[0].pos);
}

test "mmcif: errors" {
    try testing.expectError(error.MissingAtomSite, parseText("data_X\n_cell.length_a 1.0\n", .{}));
    try testing.expectError(error.InvalidAtomSite, parseText(
        \\data_X
        \\loop_
        \\_atom_site.id
        \\_atom_site.Cartn_x
        \\_atom_site.Cartn_y
        \\1 1.0 2.0
    , .{}));
    try testing.expectError(error.InvalidAtomSite, parseText(
        \\data_X
        \\loop_
        \\_atom_site.Cartn_x
        \\_atom_site.Cartn_y
        \\_atom_site.Cartn_z
        \\1.0 2.0 3.0 4.0
    , .{}));
    try testing.expectError(error.InvalidCoordinate, parseText(
        \\data_X
        \\loop_
        \\_atom_site.Cartn_x
        \\_atom_site.Cartn_y
        \\_atom_site.Cartn_z
        \\1.0 ? 3.0
    , .{}));
    try testing.expectError(error.NoAtoms, parseText(
        \\data_X
        \\loop_
        \\_atom_site.label_comp_id
        \\_atom_site.Cartn_x
        \\_atom_site.Cartn_y
        \\_atom_site.Cartn_z
        \\HOH 1.0 2.0 3.0
    , .{}));
}
