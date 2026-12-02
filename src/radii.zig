//! Element symbols and van der Waals radii (pipeline step 2).
//!
//! Radii are the Bondi-style table used by gemmi (`elem.hpp`, originally from
//! Wikipedia/cctbx) and shared with `zsasa`'s element fallback, covering
//! H through Lr. Deuterium and tritium use the hydrogen radius.

const std = @import("std");

/// Radius returned for symbols that are not in the table.
pub const default_radius: f64 = 1.80;

pub const Radius = struct { radius: f64, known: bool };

/// Symbols of elements 1..103 in atomic-number order.
const symbols = [_][]const u8{
    "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne",
    "Na", "Mg", "Al", "Si", "P",  "S",  "Cl", "Ar", "K",  "Ca",
    "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U",  "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr",
};

/// van der Waals radii in Angstrom, parallel to `symbols`.
const vdw_radii = [symbols.len]f64{
    1.20, 1.40, 1.82, 1.53, 1.92, 1.70, 1.55, 1.52, 1.47, 1.54,
    2.27, 1.73, 1.84, 2.10, 1.80, 1.80, 1.75, 1.88, 2.75, 2.31,
    2.11, 1.95, 1.06, 1.13, 1.19, 1.26, 1.13, 1.63, 1.40, 1.39,
    1.87, 2.11, 1.85, 1.90, 1.85, 2.02, 3.03, 2.49, 1.61, 1.42,
    1.33, 1.75, 2.00, 1.20, 1.22, 1.63, 1.72, 1.58, 1.93, 2.17,
    2.06, 2.06, 1.98, 2.16, 3.43, 2.68, 1.83, 1.86, 1.62, 1.79,
    1.76, 1.74, 1.96, 1.69, 1.66, 1.63, 1.61, 1.59, 1.57, 1.54,
    1.53, 1.40, 1.22, 1.26, 1.30, 1.58, 1.22, 1.75, 1.66, 1.55,
    1.96, 2.02, 2.07, 1.97, 2.02, 2.20, 3.48, 2.83, 2.12, 1.84,
    1.60, 1.86, 1.71, 1.67, 1.66, 1.65, 1.64, 1.63, 1.62, 1.61,
    1.60, 1.59, 1.58,
};

/// Lookup table indexed by the two uppercase symbol bytes (space padded);
/// 0 means "not an element", otherwise the atomic number.
const lookup: [27 * 27]u8 = blk: {
    var table: [27 * 27]u8 = @splat(0);
    for (symbols, 1..) |sym, z| {
        const second: u8 = if (sym.len > 1) std.ascii.toUpper(sym[1]) else ' ';
        table[slot(sym[0], second).?] = z;
    }
    break :blk table;
};

fn letterIndex(c: u8) ?usize {
    if (c == ' ' or c == 0) return 0;
    const u = std.ascii.toUpper(c);
    if (u < 'A' or u > 'Z') return null;
    return @as(usize, u - 'A') + 1;
}

fn slot(first: u8, second: u8) ?usize {
    const a = letterIndex(first) orelse return null;
    const b = letterIndex(second) orelse return null;
    if (a == 0) return null;
    return a * 27 + b;
}

/// Atomic number (1..103) for an element symbol, case-insensitive and space
/// padded; null if it is not an element symbol. "D" and "T" are not symbols
/// here; see `isHydrogen`.
pub fn atomicNumber(element: [2]u8) ?u8 {
    const z = lookup[slot(element[0], element[1]) orelse return null];
    return if (z == 0) null else z;
}

/// True for hydrogen and its isotopes written as their own symbols (D, T).
pub fn isHydrogen(element: [2]u8) bool {
    if (element[1] != ' ' and element[1] != 0) return false;
    return switch (std.ascii.toUpper(element[0])) {
        'H', 'D', 'T' => true,
        else => false,
    };
}

/// van der Waals radius in Angstrom for an element symbol (uppercase or
/// mixed case, space padded). Unknown symbols get `default_radius` and
/// `known == false`.
pub fn vdwRadius(element: [2]u8) Radius {
    if (atomicNumber(element)) |z| return .{ .radius = vdw_radii[z - 1], .known = true };
    if (isHydrogen(element)) return .{ .radius = vdw_radii[0], .known = true };
    return .{ .radius = default_radius, .known = false };
}

/// Weight of the regular triangulation, `(r + probe)^2`.
pub fn weight(radius: f64, probe: f64) f64 {
    const r = radius + probe;
    return r * r;
}

const testing = std.testing;

test "vdwRadius: common elements" {
    try testing.expectEqual(Radius{ .radius = 1.70, .known = true }, vdwRadius("C ".*));
    try testing.expectEqual(Radius{ .radius = 1.55, .known = true }, vdwRadius("N ".*));
    try testing.expectEqual(Radius{ .radius = 1.52, .known = true }, vdwRadius("O ".*));
    try testing.expectEqual(Radius{ .radius = 1.80, .known = true }, vdwRadius("S ".*));
    try testing.expectEqual(Radius{ .radius = 1.80, .known = true }, vdwRadius("P ".*));
    try testing.expectEqual(Radius{ .radius = 1.20, .known = true }, vdwRadius("H ".*));
}

test "vdwRadius: metals and two-letter symbols, any case" {
    try testing.expectEqual(Radius{ .radius = 1.26, .known = true }, vdwRadius("FE".*));
    try testing.expectEqual(Radius{ .radius = 1.26, .known = true }, vdwRadius("Fe".*));
    try testing.expectEqual(Radius{ .radius = 1.39, .known = true }, vdwRadius("ZN".*));
    try testing.expectEqual(Radius{ .radius = 2.31, .known = true }, vdwRadius("CA".*));
    try testing.expectEqual(Radius{ .radius = 1.73, .known = true }, vdwRadius("MG".*));
    try testing.expectEqual(Radius{ .radius = 1.90, .known = true }, vdwRadius("SE".*));
    try testing.expectEqual(Radius{ .radius = 1.58, .known = true }, vdwRadius("LR".*));
}

test "vdwRadius: deuterium uses the hydrogen radius" {
    try testing.expectEqual(Radius{ .radius = 1.20, .known = true }, vdwRadius("D ".*));
}

test "vdwRadius: unknown symbols get the default" {
    for ([_][2]u8{ "X ".*, "XX".*, "  ".*, "1H".*, " C".*, "Q ".*, .{ 0, 0 } }) |sym| {
        const r = vdwRadius(sym);
        try testing.expect(!r.known);
        try testing.expectEqual(default_radius, r.radius);
    }
}

test "atomicNumber covers the whole table" {
    for (symbols, 1..) |sym, z| {
        var padded: [2]u8 = "  ".*;
        @memcpy(padded[0..sym.len], sym);
        try testing.expectEqual(@as(?u8, @intCast(z)), atomicNumber(padded));
    }
    try testing.expectEqual(@as(?u8, null), atomicNumber("D ".*));
}

test "weight" {
    try testing.expectApproxEqAbs(@as(f64, 9.61), weight(1.7, 1.4), 1e-12);
}
