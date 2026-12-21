# ztopo

Weighted alpha complexes and persistent homology for biomolecular structures,
written in Zig. Part of the [ZBioKit](https://github.com/N283T) family.

> Status: early. The pipeline runs end to end and matches GUDHI on the
> structures tried so far. The triangulation uses exact predicates with a
> small numeric weight perturbation as the tie-breaker; the alpha values
> themselves are floating point. See [DESIGN.md](DESIGN.md).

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

`--cycles` writes a representative cycle for each H1 and H2 pair: an H1 class
as closed loops of atoms with their length, an H2 class as the atoms and
residues of its enclosing surface. The loops come from the matrix reduction
and are shortened greedily within their homology class (`--raw-cycles` to
keep them as reduced); they are representatives, not the shortest ones.

```bash
ztopo --cycles --dim 1 --min-persistence 6 structure.cif.gz
```

`--laplacian LO:HI:N` summarises the spectra of the Hodge Laplacians L0, L1
and L2 of the complex at each level: the number of zero eigenvalues (the Betti
number) and the minimum, maximum, mean, standard deviation, median and sum of
squares of the others. `--persistent` gives the persistent Laplacians between
consecutive levels instead. Up to 4000 simplices per dimension (a C-alpha
trace) the whole spectrum is computed with a dense solver. Larger Hodge
Laplacians are handled sparsely: the zero count comes from the Betti number,
the mean, standard deviation and sum of squares are exact, the maximum and
the minimum (the smallest non-zero eigenvalue) come from Lanczos iteration,
and `median` is written as `-`. The minimum takes most of the time there
(seconds per level for tens of thousands of simplices); `--skip-min` leaves it
out. Persistent Laplacians are dense only.

```bash
ztopo --atoms CA --radius 0 --laplacian 2:8:4 --grid-scale radius structure.cif.gz
```

`--measure` adds the exact volume and surface area of the union of balls to
the summary; with `--probe 1.4` the area is the solvent accessible surface
area.

`--stats` and `--betti-curve LO:HI:N` write fixed-size summaries instead of
the pairs: per-dimension count, total, maximum and mean persistence, mean
birth and death and persistence entropy; or the Betti numbers on a grid of
levels (`--grid-scale radius` to give the grid in Angstrom).

`--image BLO:BHI:PMAX:N` writes persistence images: for each dimension the
finite pairs become Gaussians of width `--sigma` on the (birth, persistence)
plane, weighted by their persistence and sampled on an N x N grid over births
`BLO..BHI` and persistence `0..PMAX`. The values are those of GUDHI's
`PersistenceImage` with `weight = persistence` (`scripts/compare_image.py`).

`--landscape LO:HI:N` and `--silhouette LO:HI:N` sample persistence landscapes
(the `--layers` largest tent heights `min(t - birth, death - t)`) and
silhouettes (the mean tent height weighted by persistence to the `--power`)
on a grid. The values are GUDHI's divided by sqrt(2).

`--distance REF` compares the diagram of each input with that of the
structure `REF`, per dimension: the bottleneck distance, the 1-Wasserstein
distance and the sliced Wasserstein distance (L-infinity ground metric, alpha
units, pairs kept by `--min-persistence`). The exact Wasserstein distance is
cubic and is written as `-` above 4000 points; essential classes are matched
among themselves. The values agree with GUDHI (`scripts/compare_distance.py`).

```bash
ztopo --atoms CA --radius 0 --distance reference.pdb models/*.pdb
```

`--rips LENGTH` uses the Vietoris-Rips complex of the atom centres instead of
the alpha complex: every set of atoms within `LENGTH` Angstrom of each other
is a simplex, born at its longest edge. Values are then lengths in Angstrom
(the `radius` columns are half of them) and atomic radii are ignored.
`--rips-dim` sets the largest simplices (default 2, which gives H0 and H1; 3
adds H2). The diagram is computed Ripser-style without storing the complex,
so a C-alpha trace works at any threshold. Only `--cycles`, `--laplacian` and
`--coeff` other than 2 store the complex, which grows fast and is refused
above 10 million simplices. `--voids` and `--measure` need the alpha complex.

```bash
ztopo --atoms CA --rips 10 --cycles structure.pdb
```

`--atoms`, `--elements` and `--chains` restrict the atoms, and `--radius`
replaces the van der Waals radii. The unweighted alpha complex of the C-alpha
trace, as used by many point-cloud methods, is:

```bash
ztopo --atoms CA --radius 0 --stats structure.cif.gz
```

With radius 0 the filtration value is the squared radius of the smallest
empty circumsphere, the same convention as GUDHI's `AlphaComplex`.

Several inputs are processed in parallel (`--jobs`, default all CPUs) and
written as one table in input order with a leading `file` column; `--list
FILE` reads more paths from a file. A file that cannot be analysed is
reported on stderr and skipped, and the exit status is then 1:

```bash
ztopo --atoms CA --radius 0 --stats models/*.pdb > stats.tsv
```

With `--traj` the input structure is the topology of a trajectory (XTC, TRR,
DCD or Amber NetCDF, read with [ztraj](https://github.com/N283T/ztraj)) and
every frame is analysed, `--jobs` frames at a time. Rows start with the
0-based `frame` and its `time` in ps; `--start`, `--stop` and `--stride`
choose the frames. The structure must list every atom of the trajectory in the
same order, and the usual filters then choose what is analysed:

```bash
ztopo top.pdb --traj md.xtc --stride 10 --atoms CA --radius 0 --stats > stats.tsv
ztopo top.pdb --traj md.xtc --distance top.pdb      # drift from the start
```

`--format json` writes one JSON object per line for every input or frame
instead of the table, with the rows under `rows`:

```json
{"file":"1abc.pdb","filtration":"alpha","rows":[{"dim":0,"birth":-2.8900,"death":"inf", ...}]}
```

The members of a row are the columns of the table. Atom and residue lists are
arrays, a missing value is `null` and infinity is the string `"inf"`.

Any number of atoms works. Atoms that all lie exactly in a plane or on a line
are analysed as the alpha complex of that plane or line (no tetrahedra), which
is what the 3D complex degenerates to.

Input is PDB, mmCIF, or BinaryCIF (optionally gzipped), or a `.xyzr` text file with
`x y z radius` per line. Run `ztopo --help` for the other selection options
(model, hydrogens, HETATM, water, altloc) and `--probe`.

## Python

`python/` holds `pyztopo`, cffi bindings over the `libztopo` shared library:

```python
import pyztopo

points, radii, atoms = pyztopo.read_structure("structure.cif.gz")
pairs = pyztopo.alpha_persistence(points, radii)  # (m, 3): dim, birth, death
```

See [python/README.md](python/README.md) for building and the API.

## Scope

Done:

- Regular (weighted Delaunay) triangulation of atoms with van der Waals or
  probe-inflated radii
- Weighted alpha complex and alpha filtration
- Persistent homology (H0/H1/H2) of the alpha filtration over Z/2 or Z/p
  (`--coeff`; representative cycles need Z/2). The field rarely matters for
  proteins but it can: 7 of 4,370 E. coli AlphaFold models pair some H1
  births and deaths differently over Z/3 than over Z/2, as GUDHI does
- Enclosed cavities at a level, tied to their H2 pairs, with lining residues
- Analytic volume and surface area of the union of balls
- Representative cycles for H1 and H2 pairs
- Hodge and persistent Laplacian spectra (dense solver)
- Atom selection by name, element and chain; summary statistics, Betti
  curves, persistence landscapes, silhouettes and images of the diagram
- Trajectory input (XTC, TRR, DCD, NetCDF) and JSON output in the CLI
- C API and Python bindings (`pyztopo`)

Planned:

- Median eigenvalue and persistent Laplacians for large complexes
- Symbolic perturbation instead of the numeric tie-breaker

## Validation

`scripts/compare_gudhi.py` compares the pairs against GUDHI's weighted
`AlphaComplex`:

```bash
uv run --with gudhi --with numpy scripts/compare_gudhi.py random:500:1 structure.pdb
```

## Build

Requires Zig 0.17.1. The CLI fetches `ztraj` for its trajectory readers and the
`ztopo` library fetches `zbiokit-commons` (`bcif` module) for BinaryCIF input.

```bash
zig build              # build zig-out/bin/ztopo
zig build test         # run unit tests
zig build run -- --help
```

## License

MIT
