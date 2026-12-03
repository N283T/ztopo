//! JSON rendering of the CLI's tables (not part of the library).
//!
//! Every report of the CLI is first written as a TSV table. `writeRecord`
//! turns one such table into one JSON object on one line, so the two formats
//! always carry the same rows and the same rounding:
//!
//! ```json
//! {"file":"1abc.pdb","filtration":"alpha","rows":[{"dim":0,"birth":-2.89,...}]}
//! ```
//!
//! Cells are typed by their content:
//!
//! - a number stays a number, written with the digits of the table;
//! - `-` (not available) becomes `null`;
//! - `inf` becomes the string `"inf"`, because JSON has no infinity;
//! - atom and residue lists become arrays of strings, and the loops of a
//!   cycle (`a,b|c,d`) an array of such arrays;
//! - the pixel columns of a persistence image (`p<j>_b<i>`) are gathered
//!   into one `pixels` array in column order.

const std = @import("std");
const Writer = std.Io.Writer;

/// Columns that hold comma-separated labels whenever they are not a number.
const list_columns = [_][]const u8{ "birth_atoms", "death_atoms", "atoms", "residues" };

/// What a table belongs to; becomes the first members of its record.
pub const Lead = union(enum) {
    none,
    file: []const u8,
    /// A trajectory frame: 0-based index and time in ps.
    frame: struct { index: usize, time: f32 },
};

/// Writes `{<lead>,"filtration":"<filtration>","rows":[...]}` and a newline.
/// `table` is a TSV table whose first line is the header.
pub fn writeRecord(w: *Writer, lead: Lead, filtration: []const u8, table: []const u8) Writer.Error!void {
    try w.writeByte('{');
    switch (lead) {
        .none => {},
        .file => |path| {
            try w.writeAll("\"file\":");
            try writeString(w, path);
            try w.writeByte(',');
        },
        .frame => |f| {
            try w.print("\"frame\":{d},\"time\":", .{f.index});
            if (std.math.isFinite(f.time)) try w.print("{d}", .{f.time}) else try w.writeAll("null");
            try w.writeByte(',');
        },
    }
    try w.writeAll("\"filtration\":");
    try writeString(w, filtration);
    try w.writeAll(",\"rows\":[");

    var lines = std.mem.splitScalar(u8, table, '\n');
    const header = lines.first();
    var first_row = true;
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        if (!first_row) try w.writeByte(',');
        first_row = false;
        try writeRow(w, header, line);
    }
    try w.writeAll("]}\n");
}

fn writeRow(w: *Writer, header: []const u8, line: []const u8) Writer.Error!void {
    var names = std.mem.splitScalar(u8, header, '\t');
    var cells = std.mem.splitScalar(u8, line, '\t');
    var in_pixels = false;
    var first = true;
    try w.writeByte('{');
    while (names.next()) |name| {
        const cell = cells.next() orelse break;
        if (isPixelColumn(name)) {
            if (!in_pixels) {
                if (!first) try w.writeByte(',');
                try w.writeAll("\"pixels\":[");
                in_pixels = true;
            } else {
                try w.writeByte(',');
            }
            try writeCell(w, name, cell);
            first = false;
            continue;
        }
        if (in_pixels) {
            try w.writeByte(']');
            in_pixels = false;
        }
        if (!first) try w.writeByte(',');
        first = false;
        try writeString(w, name);
        try w.writeByte(':');
        try writeCell(w, name, cell);
    }
    if (in_pixels) try w.writeByte(']');
    try w.writeByte('}');
}

/// `p<digits>_b<digits>`, the columns of a persistence image.
fn isPixelColumn(name: []const u8) bool {
    if (name.len < 5 or name[0] != 'p') return false;
    const sep = std.mem.indexOf(u8, name, "_b") orelse return false;
    return allDigits(name[1..sep]) and allDigits(name[sep + 2 ..]);
}

fn allDigits(text: []const u8) bool {
    if (text.len == 0) return false;
    for (text) |c| {
        if (!std.ascii.isDigit(c)) return false;
    }
    return true;
}

fn writeCell(w: *Writer, name: []const u8, cell: []const u8) Writer.Error!void {
    if (std.mem.eql(u8, cell, "-")) return w.writeAll("null");
    if (isJsonNumber(cell)) return w.writeAll(cell);
    if (std.mem.eql(u8, cell, "inf") or std.mem.eql(u8, cell, "-inf")) return writeString(w, cell);
    if (std.mem.indexOfScalar(u8, cell, '|') != null) {
        try w.writeByte('[');
        var loops = std.mem.splitScalar(u8, cell, '|');
        var first = true;
        while (loops.next()) |loop| {
            if (!first) try w.writeByte(',');
            first = false;
            try writeList(w, loop);
        }
        return w.writeByte(']');
    }
    for (list_columns) |column| {
        if (std.mem.eql(u8, name, column)) return writeList(w, cell);
    }
    return writeString(w, cell);
}

fn writeList(w: *Writer, text: []const u8) Writer.Error!void {
    try w.writeByte('[');
    var items = std.mem.splitScalar(u8, text, ',');
    var first = true;
    while (items.next()) |item| {
        if (item.len == 0) continue;
        if (!first) try w.writeByte(',');
        first = false;
        try writeString(w, item);
    }
    try w.writeByte(']');
}

/// The JSON number grammar: `-? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)?`.
fn isJsonNumber(text: []const u8) bool {
    var i: usize = 0;
    if (i < text.len and text[i] == '-') i += 1;
    if (i >= text.len) return false;
    if (text[i] == '0') {
        i += 1;
    } else if (std.ascii.isDigit(text[i])) {
        while (i < text.len and std.ascii.isDigit(text[i])) i += 1;
    } else return false;
    if (i < text.len and text[i] == '.') {
        const start = i + 1;
        i = start;
        while (i < text.len and std.ascii.isDigit(text[i])) i += 1;
        if (i == start) return false;
    }
    if (i < text.len and (text[i] == 'e' or text[i] == 'E')) {
        i += 1;
        if (i < text.len and (text[i] == '+' or text[i] == '-')) i += 1;
        const start = i;
        while (i < text.len and std.ascii.isDigit(text[i])) i += 1;
        if (i == start) return false;
    }
    return i == text.len;
}

/// A JSON string literal. Bytes above 0x7f pass through, so UTF-8 stays
/// UTF-8.
pub fn writeString(w: *Writer, text: []const u8) Writer.Error!void {
    try w.writeByte('"');
    for (text) |c| switch (c) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        0...8, 11, 12, 14...0x1f => try w.print("\\u{x:0>4}", .{c}),
        else => try w.writeByte(c),
    };
    try w.writeByte('"');
}

fn expectRecord(expected: []const u8, lead: Lead, table: []const u8) !void {
    var out: Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try writeRecord(&out.writer, lead, "alpha", table);
    try std.testing.expectEqualStrings(expected, out.written());
    // Whatever was written must be valid JSON.
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, out.written(), .{});
    parsed.deinit();
}

test "writeRecord: numbers, infinity, missing values and atom lists" {
    try expectRecord(
        "{\"file\":\"a.pdb\",\"filtration\":\"alpha\",\"rows\":[" ++
            "{\"dim\":0,\"birth\":-2.8900,\"death\":\"inf\",\"birth_atoms\":[\"A:ASN1:N\"],\"death_atoms\":null}," ++
            "{\"dim\":1,\"birth\":0.5000,\"death\":1e-3,\"birth_atoms\":[\"A:ASN1:N\",\"A:LEU2:CA\"],\"death_atoms\":[\"A:TYR3:O\"]}" ++
            "]}\n",
        .{ .file = "a.pdb" },
        "dim\tbirth\tdeath\tbirth_atoms\tdeath_atoms\n" ++
            "0\t-2.8900\tinf\tA:ASN1:N\t-\n" ++
            "1\t0.5000\t1e-3\tA:ASN1:N,A:LEU2:CA\tA:TYR3:O\n",
    );
}

test "writeRecord: loops, counts in list columns and no lead" {
    try expectRecord(
        "{\"filtration\":\"alpha\",\"rows\":[" ++
            "{\"loops\":2,\"atoms\":[[\"a\",\"b\"],[\"c\"]],\"residues\":[\"A:GLY1\"]}," ++
            "{\"loops\":null,\"atoms\":4,\"residues\":[\"A:GLY1\",\"A:PRO2\"]}" ++
            "]}\n",
        .none,
        "loops\tatoms\tresidues\n2\ta,b|c\tA:GLY1\n-\t4\tA:GLY1,A:PRO2\n",
    );
}

test "writeRecord: image pixels are gathered, empty tables give no rows" {
    try expectRecord(
        "{\"filtration\":\"alpha\",\"rows\":[{\"dim\":1,\"pixels\":[0.0000,1.5000,2.0000,0.2500]}]}\n",
        .none,
        "dim\tp0_b0\tp0_b1\tp1_b0\tp1_b1\n1\t0.0000\t1.5000\t2.0000\t0.2500\n",
    );
    try expectRecord(
        "{\"frame\":3,\"time\":4.5,\"filtration\":\"alpha\",\"rows\":[]}\n",
        .{ .frame = .{ .index = 3, .time = 4.5 } },
        "dim\tbirth\n",
    );
}

test "isJsonNumber" {
    for ([_][]const u8{ "0", "-0.0000", "12", "3.25", "1e5", "1.5E-3", "-7" }) |text| {
        try std.testing.expect(isJsonNumber(text));
    }
    for ([_][]const u8{ "", "-", "inf", "nan", ".5", "5.", "01", "1e", "+1", "A:1", "0x10" }) |text| {
        try std.testing.expect(!isJsonNumber(text));
    }
}

test "writeString escapes quotes, backslashes and control characters" {
    var out: Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try writeString(&out.writer, "a\"b\\c\n\x01\xc3\xa9");
    try std.testing.expectEqualStrings("\"a\\\"b\\\\c\\n\\u0001\xc3\xa9\"", out.written());
}
