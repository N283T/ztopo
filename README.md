# ztopo

Weighted alpha complexes and persistent homology for biomolecular structures,
written in Zig. Part of the [ZBioKit](https://github.com/N283T) family.

> Status: early. The pipeline runs end to end and matches GUDHI on the
> structures tried so far, but the triangulation is floating point with a
> tie-breaking perturbation, not exact. See [DESIGN.md](DESIGN.md).

## Usage

```bash
ztopo --min-persistence 2 structure.cif.gz > pairs.tsv
```

Persistence pairs go to stdout as TSV, a summary to stderr:

```text
dim  birth    death   persistence  birth_radius  death_radius  birth_atoms            death_atoms
1    -0.5543  2.6331  3.1874       -0.7445       1.6227        A:MET59:CE,A:MET73:SD  A:MET59:CB,A:VAL64:CB,A:THR69:OG1
```

Filtration values are alpha in Angstrom^2. At level alpha each atom is a ball
of squared radius `(r_vdw + probe)^2 + alpha`, so `alpha = 0` is the molecule
itself, negative values shrink the atoms and positive values grow them.
`*_radius` is the signed square root of alpha. `birth_atoms` and `death_atoms`
are the simplices that create and destroy the class.

`--voids` lists the enclosed cavities at `--level` (default 0) instead: the
empty tetrahedra of each void, their volume, the persistence pair of the void
and the lining residues. With `--probe 1.4` these are the cavities a water
probe cannot leave.

`--measure` adds the exact volume and surface area of the union of balls to
the summary; with `--probe 1.4` the area is the solvent accessible surface
area.

Input is PDB or mmCIF (optionally gzipped), or a `.xyzr` text file with
`x y z radius` per line. Run `ztopo --help` for the selection options
(model, hydrogens, HETATM, water, altloc) and `--probe`.

## Scope

Done:

- Regular (weighted Delaunay) triangulation of atoms with van der Waals or
  probe-inflated radii
- Weighted alpha complex and alpha filtration
- Persistent homology (H0/H1/H2) of the alpha filtration over Z/2
- Enclosed cavities at a level, tied to their H2 pairs, with lining residues
- Analytic volume and surface area of the union of balls

Planned:

- Tunnels/loops (H1) as features with representative cycles
- Exact predicates

## Validation

`scripts/compare_gudhi.py` compares the pairs against GUDHI's weighted
`AlphaComplex`:

```bash
uv run --with gudhi --with numpy scripts/compare_gudhi.py random:500:1 structure.pdb
```

## Build

Requires Zig 0.17.

```bash
zig build              # build zig-out/bin/ztopo
zig build test         # run unit tests
zig build run -- --help
```

## License

MIT
