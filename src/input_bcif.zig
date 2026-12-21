//! BinaryCIF reader for `_atom_site` via `zbiokit-commons`'s lazy `bcif.column` decoder.
//!
//! Models are counted in file order by changes of `pdbx_PDB_model_num`, matching
//! `input_cif.zig` so BinaryCIF and mmCIF produce identical atoms.

const std = @import("std");
const zbiokit_bcif = @import("zbiokit_bcif");
const bcif_col = zbiokit_bcif.column;
const input = @import("input.zig");

const Atom = input.Atom;
const Collector = input.Collector;

pub fn looksLike(bytes: []const u8) bool {
    return bcif_col.looksLike(bytes);
}

fn colPresent(col: bcif_col.Column) bool {
    return col.data != .bytes;
}

fn nonNullStr(col: *const bcif_col.Column, row: usize) std.mem.Allocator.Error!?[]const u8 {
    const v = (try col.str(row)) orelse return null;
    if (v.len == 1 and (v[0] == '.' or v[0] == '?')) return null;
    return v;
}

/// Read the `_atom_site` category of the first data block of a BinaryCIF container.
pub fn parse(collector: *Collector, bytes: []const u8) input.ParseError!void {
    var arena = std.heap.ArenaAllocator.init(collector.allocator);
    defer arena.deinit();
    const scratch = arena.allocator();

    const container = bcif_col.Container.open(scratch, collector.allocator, bytes) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.BadBinaryCif => error.InvalidCif,
    };
    const block = container.firstBlock();
    const cat = (block.category("atom_site") catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.BadBinaryCif => error.InvalidCif,
    }) orelse return error.MissingAtomSite;

    const group_c = cat.column("group_PDB") catch |err| return mapErr(err);
    const id_c = cat.column("id") catch |err| return mapErr(err);
    const elem_c = cat.column("type_symbol") catch |err| return mapErr(err);
    const label_name_c = cat.column("label_atom_id") catch |err| return mapErr(err);
    const auth_name_c = cat.column("auth_atom_id") catch |err| return mapErr(err);
    const alt_c = cat.column("label_alt_id") catch |err| return mapErr(err);
    const label_comp_c = cat.column("label_comp_id") catch |err| return mapErr(err);
    const auth_comp_c = cat.column("auth_comp_id") catch |err| return mapErr(err);
    const label_asym_c = cat.column("label_asym_id") catch |err| return mapErr(err);
    const auth_asym_c = cat.column("auth_asym_id") catch |err| return mapErr(err);
    const label_seq_c = cat.column("label_seq_id") catch |err| return mapErr(err);
    const auth_seq_c = cat.column("auth_seq_id") catch |err| return mapErr(err);
    const ins_c = cat.column("pdbx_PDB_ins_code") catch |err| return mapErr(err);
    const x_c = cat.column("Cartn_x") catch |err| return mapErr(err);
    const y_c = cat.column("Cartn_y") catch |err| return mapErr(err);
    const z_c = cat.column("Cartn_z") catch |err| return mapErr(err);
    const occ_c = cat.column("occupancy") catch |err| return mapErr(err);
    const model_c = cat.column("pdbx_PDB_model_num") catch |err| return mapErr(err);

    if (!colPresent(x_c) or !colPresent(y_c) or !colPresent(z_c)) return error.InvalidAtomSite;

    var model: u32 = 0;
    var last_model: ?[]const u8 = null;
    const target = collector.options.model;

    for (0..cat.rows) |row| {
        const model_num = (try nonNullStr(&model_c, row)) orelse "";
        if (last_model == null or !std.mem.eql(u8, last_model.?, model_num)) {
            last_model = model_num;
            model += 1;
        }
        if (model > target) return;
        if (model < target) continue;

        const is_hetatm = if (try nonNullStr(&group_c, row)) |g| std.ascii.eqlIgnoreCase(g, "HETATM") else false;
        const name = (try nonNullStr(&label_name_c, row)) orelse (try nonNullStr(&auth_name_c, row)) orelse "";
        const resname = (try nonNullStr(&label_comp_c, row)) orelse (try nonNullStr(&auth_comp_c, row)) orelse "";
        const chain = (try nonNullStr(&auth_asym_c, row)) orelse (try nonNullStr(&label_asym_c, row)) orelse "";
        const resseq = auth_seq_c.int(row) orelse label_seq_c.int(row) orelse 0;

        const element = element: {
            if (try nonNullStr(&elem_c, row)) |symbol| {
                if (input.elementFromSymbol(symbol)) |e| break :element e;
            }
            break :element input.inferElement(name, resname, is_hetatm, false);
        };

        const x = x_c.float64(row) orelse return error.InvalidCoordinate;
        const y = y_c.float64(row) orelse return error.InvalidCoordinate;
        const z = z_c.float64(row) orelse return error.InvalidCoordinate;
        if (!std.math.isFinite(x) or !std.math.isFinite(y) or !std.math.isFinite(z)) return error.InvalidCoordinate;

        const ins_str = try nonNullStr(&ins_c, row);
        const alt_str = try nonNullStr(&alt_c, row);
        const serial: u32 = serial: {
            if (id_c.int(row)) |v| {
                if (v >= 0) break :serial @intCast(v);
            }
            break :serial @intCast(collector.seen + 1);
        };

        const atom: Atom = .{
            .pos = .{ x, y, z },
            .element = element,
            .name = input.padded(4, name),
            .resname = input.padded(4, resname),
            .chain = input.padded(4, chain),
            .resseq = resseq,
            .icode = if (ins_str) |s| (if (s.len > 0) s[0] else ' ') else ' ',
            .altloc = if (alt_str) |s| (if (s.len > 0) s[0] else ' ') else ' ',
            .is_hetatm = is_hetatm,
            .serial = serial,
        };
        const occupancy = occ_c.float64(row) orelse 1.0;
        try collector.add(atom, resname, occupancy);
    }
}

fn mapErr(err: bcif_col.Error) input.ParseError {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.BadBinaryCif => error.InvalidCif,
    };
}

test "BinaryCIF parsing matches mmCIF across models and altlocs" {
    const allocator = std.testing.allocator;
    const Doc = zbiokit_bcif.Document;
    const Val = zbiokit_bcif.Value;
    const Col = zbiokit_bcif.Column;
    const Cat = zbiokit_bcif.Category;
    const Block = zbiokit_bcif.DataBlock;

    const groups = [_]Val{ .{ .text = "ATOM" }, .{ .text = "ATOM" }, .{ .text = "HETATM" }, .{ .text = "ATOM" } };
    const ids = [_]Val{ .{ .text = "1" }, .{ .text = "2" }, .{ .text = "3" }, .{ .text = "4" } };
    const elems = [_]Val{ .{ .text = "C" }, .{ .text = "C" }, .{ .text = "O" }, .{ .text = "N" } };
    const names = [_]Val{ .{ .text = "CA" }, .{ .text = "CA" }, .{ .text = "O1" }, .{ .text = "N" } };
    const alts = [_]Val{ .{ .text = "A" }, .{ .text = "B" }, .{ .text = "", .kind = .not_applicable }, .{ .text = "", .kind = .not_applicable } };
    const comps = [_]Val{ .{ .text = "ALA" }, .{ .text = "ALA" }, .{ .text = "LIG" }, .{ .text = "GLY" } };
    const chains = [_]Val{ .{ .text = "A" }, .{ .text = "A" }, .{ .text = "B" }, .{ .text = "A" } };
    const seqs = [_]Val{ .{ .text = "1" }, .{ .text = "1" }, .{ .text = "101" }, .{ .text = "2" } };
    const xs = [_]Val{ .{ .text = "1.25" }, .{ .text = "2.50" }, .{ .text = "4.00" }, .{ .text = "9.00" } };
    const ys = [_]Val{ .{ .text = "-0.50" }, .{ .text = "0.00" }, .{ .text = "1.00" }, .{ .text = "2.00" } };
    const zs = [_]Val{ .{ .text = "3.00" }, .{ .text = "3.00" }, .{ .text = "3.00" }, .{ .text = "4.00" } };
    const occs = [_]Val{ .{ .text = "0.30" }, .{ .text = "0.70" }, .{ .text = "1.00" }, .{ .text = "1.00" } };
    const models = [_]Val{ .{ .text = "1" }, .{ .text = "1" }, .{ .text = "1" }, .{ .text = "2" } };

    const cols = [_]Col{
        .{ .name = "group_PDB", .values = &groups },
        .{ .name = "id", .values = &ids },
        .{ .name = "type_symbol", .values = &elems },
        .{ .name = "label_atom_id", .values = &names },
        .{ .name = "label_alt_id", .values = &alts },
        .{ .name = "label_comp_id", .values = &comps },
        .{ .name = "auth_asym_id", .values = &chains },
        .{ .name = "auth_seq_id", .values = &seqs },
        .{ .name = "Cartn_x", .values = &xs },
        .{ .name = "Cartn_y", .values = &ys },
        .{ .name = "Cartn_z", .values = &zs },
        .{ .name = "occupancy", .values = &occs },
        .{ .name = "pdbx_PDB_model_num", .values = &models },
    };
    const cats = [_]Cat{.{ .name = "atom_site", .columns = &cols }};
    const blocks = [_]Block{.{ .name = "demo", .categories = &cats }};
    var doc = Doc{
        .arena = std.heap.ArenaAllocator.init(allocator),
        .blocks = &blocks,
    };
    defer doc.deinit();

    const bcif_bytes = try zbiokit_bcif.encode(allocator, doc);
    defer allocator.free(bcif_bytes);

    try std.testing.expectEqual(input.Format.bcif, input.detectFormat("test.bcif", ""));
    try std.testing.expectEqual(input.Format.bcif, input.detectFormat("test.bcif.gz", ""));
    try std.testing.expectEqual(input.Format.bcif, input.detectFormat("unknown", bcif_bytes));

    const mmcif_src =
        \\data_demo
        \\loop_
        \\_atom_site.group_PDB
        \\_atom_site.id
        \\_atom_site.type_symbol
        \\_atom_site.label_atom_id
        \\_atom_site.label_alt_id
        \\_atom_site.label_comp_id
        \\_atom_site.auth_asym_id
        \\_atom_site.auth_seq_id
        \\_atom_site.Cartn_x
        \\_atom_site.Cartn_y
        \\_atom_site.Cartn_z
        \\_atom_site.occupancy
        \\_atom_site.pdbx_PDB_model_num
        \\ATOM 1 C CA A ALA A 1 1.25 -0.50 3.00 0.30 1
        \\ATOM 2 C CA B ALA A 1 2.50 0.00 3.00 0.70 1
        \\HETATM 3 O O1 . LIG B 101 4.00 1.00 3.00 1.00 1
        \\ATOM 4 N N . GLY A 2 9.00 2.00 4.00 1.00 2
        \\#
    ;

    for ([_]input.Options{
        .{ .model = 1, .altloc = .highest_occupancy },
        .{ .model = 2 },
    }) |opts| {
        var s_cif = try input.parse(allocator, mmcif_src, .mmcif, opts);
        defer s_cif.deinit(allocator);
        var s_bcif = try input.parse(allocator, bcif_bytes, .bcif, opts);
        defer s_bcif.deinit(allocator);

        try std.testing.expectEqual(s_cif.atoms.len, s_bcif.atoms.len);
        for (s_cif.atoms, s_bcif.atoms) |a, b| {
            try std.testing.expectEqual(a.serial, b.serial);
            try std.testing.expectEqual(a.is_hetatm, b.is_hetatm);
            try std.testing.expectEqualSlices(u8, &a.name, &b.name);
            try std.testing.expectEqualSlices(u8, &a.resname, &b.resname);
            try std.testing.expectEqualSlices(u8, &a.chain, &b.chain);
            try std.testing.expectEqual(a.resseq, b.resseq);
            try std.testing.expectEqualSlices(u8, &a.element, &b.element);
            try std.testing.expectApproxEqAbs(a.pos[0], b.pos[0], 1e-9);
            try std.testing.expectApproxEqAbs(a.pos[1], b.pos[1], 1e-9);
            try std.testing.expectApproxEqAbs(a.pos[2], b.pos[2], 1e-9);
        }
    }
}
