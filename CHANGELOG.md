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
- `--measure`: analytic union-of-balls volume and area (angle-weighted
  inclusion-exclusion over the dual complex), total and per atom in the API.
- Quickhull with per-facet outside sets (near-linear in practice).
- `scripts/compare_gudhi.py` to check pairs against GUDHI.
- `--atoms`, `--elements`, `--chains` and `--radius` to analyse atom subsets
  such as the unweighted C-alpha complex.
- `--stats` and `--betti-curve`: per-dimension summary statistics and Betti
  curves of the diagram (`vectorize` module).
- Exact orientation predicates (`predicates.zig`, filtered with an exact
  expansion fallback) for every sign decision of the 4D hull and the
  lower-facet test, so wide lattices of equal balls no longer lose points or
  fail the regularity check.
- Representative cycles of H1/H2 pairs in the library (`cycles.zig`,
  `persistence.computeWithOptions` with `keep_cycles`): ordered vertex loops
  with lengths, an optional homology-preserving shortening, and per-atom
  participation counts.
- `--cycles`: representative cycles of H1 and H2 pairs as atom loops and
  lining residues.
- `laplacian` module: spectra of Hodge Laplacians `L_k` at a level and of
  persistent Laplacians `L_k^{a,b}` (dense, k = 0..2), with a built-in
  symmetric eigenvalue solver and per-level summary statistics.
- `--laplacian` and `--persistent`: spectrum summaries of the Hodge and
  persistent Laplacians on a grid of levels.
- Several input files in one run, analysed in parallel (`--jobs`) and written
  in input order with a `file` column; `--list` reads paths from a file.
- `laplacian.sparseSummary` and a sparse fallback in `--laplacian`: Hodge
  Laplacians above the dense limit report everything but `min` and `median`.
- `--image` and `--sigma`: persistence images per dimension
  (`vectorize.persistenceImage`), matching GUDHI's `PersistenceImage`.
- `distance` module: exact bottleneck and q-Wasserstein distances and the
  sliced Wasserstein distance between persistence diagrams.
- `--distance`: distances between each input's diagram and a reference
  structure's.
- `rips` module: Vietoris-Rips filtrations up to tetrahedra with a simplex
  limit, usable with the existing persistence code.
- `--rips` and `--rips-dim`: every report on the Vietoris-Rips complex of the
  atom centres instead of the alpha complex.
- Inputs of fewer than five points and points that are exactly coplanar or
  collinear are triangulated in their affine hull (`Triangulation.dim`,
  `Triangulation.cells()`, `alpha.buildCells`) instead of being rejected.
- `--traj` with `--start`, `--stop` and `--stride`: analyse the frames of an
  XTC, TRR, DCD or NetCDF trajectory in parallel, using the input structure
  as topology (readers from `ztraj`'s `ztraj-io` module, a dependency of the
  CLI only). `input.Atom.index` and `input.Structure.records` map the
  selected atoms to trajectory atoms.
- `--format json`: one JSON object per input or frame with the rows of the
  table.
- `scripts/compare_traj.py` to check trajectory frames against mdtraj.
- `vectorize.landscape` and `vectorize.silhouette` with `--landscape`,
  `--layers`, `--silhouette` and `--power`: persistence landscapes and
  silhouettes on a grid, checked against GUDHI
  (`scripts/compare_landscape.py`).
- Persistent homology over Z/p (`persistence.Options.coefficient`, `--coeff`),
  checked against GUDHI's `homology_coeff_field` (`scripts/compare_coeff.py`).
  Representative cycles stay Z/2 only.
- C API (`src/c_api.zig`, shared library `libztopo`) and the `pyztopo` Python
  package (`python/`): alpha and Rips persistence, diagram distances,
  vectorisations, union-of-balls measures and structure reading on numpy
  arrays.
- `rips.pairs`: Rips persistence without building the complex (implicit
  simplices, persistent cohomology, clearing, apparent and emergent pairs).
  Its diagram equals that of the stored complex.
- `laplacian.sparseSummaryWith` and `laplacian.smallestNonzero`: the smallest
  non-zero eigenvalue of large sparse Hodge Laplacians by thick-restart
  Lanczos with a residual check, compared with the dense solver and scipy
  (`scripts/compare_laplacian_min.py`). `--laplacian` reports it; `--skip-min`
  leaves it out.
- `regular.delaunay` (no weights slice) and `regular.Options.sort` (skip the
  canonical order of the tetrahedra).
- `zig build bench-triangulate`: timings of the triangulation alone on
  structure files or random balls.
- `measure.unionOfBallsOf`: triangulates, filters and measures with one
  set of weights and returns `error.Unreliable` rather than a value it
  cannot vouch for; `Measure.uncertain` and `Filtration.uncertain` count
  what the lower-level calls could not decide.
- `zig build test-measure`: the full near-degenerate union-of-balls
  property tests against a quadrature reference (`zig build test` runs a
  thin slice).

### Changed
- The regular triangulation is built incrementally (spatially sorted
  insertion, walking point location, exact visibility search) with
  Quickhull as the fallback for exact ties; the tetrahedra and redundant
  points are unchanged. About 3 times faster on a 17k-atom protein and 4
  times on 238k atoms, with a fifth of the peak memory. `regular.verify`
  is about 3 times faster with the same report.
- `--rips` computes the diagram with `rips.pairs` unless the report needs the
  stored complex (`--cycles`, `--laplacian`, `--coeff` other than 2). Among
  simplices of equal length the birth and death atoms can differ from before;
  the values do not.

- The triangulation warning names the file.
- A closed output pipe ends the run quietly instead of printing an error.

### Fixed

- Orthospheres of nearly flat tetrahedra (pocket alpha spheres, whose
  centers are often coplanar to rounding) are computed with an error bound
  and, when needed, in double-double (`ortho.zig`), in the alpha filtration,
  the measure, `regular.orthoSphere` and `regular.verify`. The former
  Gram-matrix solve put such tetrahedra in the dual complex (pocket volumes
  up to 15% off) and made `verify` report or miss irregular faces.
- The union-of-balls measure lost accuracy for nearly coincident balls
  (dihedral angles and two-cap intersections), and silently used a
  complex of perturbed weights; both are fixed or flagged.

- `regular.triangulate` and `regular.delaunay` return the new
  `InputOutOfRange` error for a nonzero coordinate or lifted height outside
  2^-128..2^128 in magnitude, where the exact predicates could overflow or
  underflow: coordinates above about 1e80 gave wrong tetrahedra, about
  1e103 crashed.

- The dense Laplacian solver failed with `NoConvergence` on some graphs with
  many isolated vertices.

- Output redirected with `>>`, or into a file shared with other commands, is
  appended instead of overwriting the start of the file.
