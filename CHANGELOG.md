# Changelog

## [Unreleased]

### Added

- Project scaffold: Zig 0.17 build, minimal CLI with `--help` and `--version`.
- Weighted regular triangulation (4D Quickhull on lifted points, ported from
  `zpocket`), with redundant-atom reporting and a local regularity check.
- Weighted alpha filtration with attached/unattached simplices.
- Z/2 persistent homology (H0/H1/H2) with the twist optimization.
- PDB/mmCIF input (gzip, model, altloc, hydrogen, HETATM and water policies),
  `.xyzr` input, and element van der Waals radii.
- CLI writing persistence pairs as TSV with the birth and death atoms.
- `--voids`: enclosed cavities at `--level` with lining residues.
- `scripts/compare_gudhi.py` to check pairs against GUDHI.
