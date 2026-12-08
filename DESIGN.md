# Design notes

## Goal

A standalone CLI and Zig module that builds the weighted alpha complex of a
biomolecular structure and computes its persistent homology. The complex is
meant to mature into a shared geometric core: pocket detection (`zpocket`) and
a future molecular-surface tool (SES / mesh) can consume it instead of each
carrying their own triangulation.

## Pipeline

1. **Input.** PDB/mmCIF atoms with explicit model, altloc, hydrogen and
   selection policies (same conventions as sibling tools).
2. **Radii.** Per-element van der Waals radii, optionally inflated by a probe
   radius. Weights are `w = r^2`.
3. **Regular triangulation.** Lift each atom to 4D as
   `(x, y, z, x^2 + y^2 + z^2 - w)` and take the lower convex hull. This is the
   same 4D Quickhull approach `zpocket` uses for unweighted Delaunay; only the
   lift changes. Atoms whose lifted point is not on the lower hull are
   redundant (fully buried in the power diagram) and are reported as such.
4. **Alpha complex.** Assign each simplex (vertex, edge, triangle,
   tetrahedron) its filtration value, handling attached vs. unattached
   simplices, and sort into a filtration.
5. **Persistent homology.** Z/2 boundary-matrix reduction with clearing/twist.
   Output persistence pairs per dimension with birth/death in Angstrom^2
   (alpha) and, for convenience, in the equivalent radius scale.
6. **Features.** Map long-lived H2 classes to cavities and H1 classes to
   tunnels/loops, with representative atoms.

## Decisions

- **Triangulation lives here.** `quickhull4d.zig` was ported from `zpocket`;
  `zpocket` can later depend on `ztopo` for it.
- **Exact predicates in the hull.** Every combinatorial decision of the
  triangulation is the exact sign of a determinant of fixed f64 values
  (`predicates.zig`): "point strictly above facet" is a 5-point orient4d of
  lifted points (the power test), the first simplex's orientation is one
  too, and "lower facet" is the exact orient3d of the tetrahedron's input
  points, which also rejects the flat projections of vertical facets. Each
  sign goes through a filter first: a facet caches its normal and a
  per-coordinate error bound derived from the permanent of the same
  cofactor expansion, so a test costs two 4-term dot products; only when
  the bound cannot decide is the 5x5 determinant evaluated exactly with
  Shewchuk-style expansions from the raw coordinates. Distances stay
  floating point and only pick the next (furthest) point. Facets are
  oriented by their vertex order, so a cone facet's orientation follows
  from its visible facet without another test.
- **What the predicates are exact for.** The lift is computed once:
  `(p, (|p - c|^2 - w + perturbation) / extent)`, with `c` the centroid.
  The xyz coordinates are the input points themselves, so tetrahedron
  orientations are exact for the input; the lifted coordinate is a rounded
  but fixed value, and shifting it by an affine function of `p` and
  scaling it does not change the lower hull, only the filter's success
  rate. All tests read this one array, so they cannot contradict each
  other.
- **Ties.** A point exactly on a facet's hyperplane is not above it. Such a
  point is never added while it lies on the current hull boundary, so a
  lifted point exactly on the lower hull without being a vertex of it is
  reported redundant, and coplanar facets may be adjacent (an arbitrary but
  valid triangulation of a non-simplicial face). Every input point that is
  a vertex of the lower hull is kept.
- **Flat inputs are triangulated in their affine hull.** When the points
  are exactly coplanar or collinear (or fewer than five), the lifted points
  span less than 4D and the hull code does not apply. Within the affine
  hull the lifted points are an affine image of `(u, v, h)` (or `(u, h)`),
  with `u, v` input coordinates on which the hull projects injectively and
  `h` the same lifted value as before, so the triangulation is the lower
  hull of those points: an incremental 3D hull or a monotone chain, with
  the same exact orient3d. Nearly flat inputs are full-dimensional and go
  through the 4D hull as usual.
- **Weight perturbation stays as the tie-breaker.** Each weight is perturbed
  by a deterministic per-index amount of at most 1e-7 A^2 before lifting, so
  that co-orthospherical points (a cubic grid of equal balls) do not make
  the triangulation depend on insertion order; filtration values are still
  computed from the original weights. With the exact hull the perturbation
  is no longer needed for robustness (unperturbed grids triangulate
  correctly) but keeps the result unique. `regular.verify` still checks
  local regularity and the CLI warns when it fails.
- **Filtration convention.** GUDHI's: a vertex is born at `-w`, an
  unattached simplex at the power of its smallest orthogonal sphere, an
  attached one with its earliest coface.
- **Output format.** TSV persistence pairs first; JSON when consumers need it.
- **Representative cycles are kept, not recomputed.** The representative of
  a finite H1/H2 pair is the reduced column of its death simplex. The
  reduction already holds every reduced column until it returns, so
  `computeWithOptions(.., .{ .keep_cycles = true })` hands that store over
  with a birth-simplex index (16 bytes per finite H1/H2 pair) instead of
  freeing it: no recomputation, and the only new allocation is that index.
  Measured on random balls (ReleaseFast): the kept store is 21 MB at 50k
  atoms and 129 MB at 300k (2M tetrahedra, about half of it the index),
  reduction time is unchanged, and process peak memory (about 190 MB and
  1 GB, set by the triangulation) is unchanged. `cycle_min_persistence` copies out only the
  longer-lived columns. Recomputing a column on demand would mean
  re-reducing its whole dimension up to the death simplex, since a reduced
  column depends on every earlier one. Twist/clearing does not change the
  kept columns (cleared columns would reduce to zero, and columns of
  different dimensions never interact); a test checks this against the plain
  reduction. Essential H1/H2 classes do not occur for an alpha complex in
  R^3 and are rejected.
- **Cycle shortening is local and labelled.** `cycles.shorten` greedily adds
  boundaries of triangles present at the birth value (and before the death
  simplex) when that shortens the loop. The result stays in the same class
  over the same interval but need not contain the birth edge and is a local
  minimum, often still several loops.

- **Laplacians are dense.** `laplacian.zig` builds `L_k(a)` and the
  persistent `L_k^{a,b}` as dense matrices (real coefficients, ascending
  vertex orientation) and takes eigenvalues with Householder
  tridiagonalisation plus implicit QL, written here to avoid a LAPACK
  dependency. The persistent up term is the generalized Schur complement of
  the up-Laplacian of `K_b` (Memoli, Wan, Wang), computed by eliminating the
  k-simplices of `K_b \ K_a`, latest first, skipping numerically zero
  pivots; only those connected to `K_a` are kept. Limits: 4000 k-simplices
  in `K_a` (about 7 s in ReleaseFast) and 8000 in the persistent working
  matrix, so this suits C-alpha complexes and local neighbourhoods, not
  all-atom proteins. An eigenvalue is zero below `1e-10 * max(1, lambda_max)`;
  zero counts match `persistence.betti` and persistent Betti numbers in the
  tests and on random complexes up to 600 balls.
- **Trajectories and JSON are CLI concerns.** The library takes points and
  radii. The CLI reads trajectories with `ztraj`'s `ztraj-io` module (its only
  dependency; the `ztopo` module has none) and uses the input structure as
  topology: `input.Atom.index` is the atom's record number before filtering,
  which is its index in a frame. Every report is written as a TSV table and
  `--format json` converts that table (`table_json.zig`), so both formats
  carry the same rows and rounding.

## Open decisions

- **Symbolic perturbation.** Ties are broken by the numeric weight
  perturbation plus the "on the plane is not above" rule, not by a
  symbolic scheme (simulation of simplicity). A symbolic perturbation would
  make the result independent of the 1e-7 A^2 amplitude; nothing has needed
  it yet. Wide exact lattices (8^3 and 12^3 at 50 A, 20^3 at 5 A, 40^3 at
  1.5 A) now keep every point and pass `verify`, and AFDB output is
  unchanged.
- **Initial simplex is heuristic.** The first four points are chosen by
  floating-point residuals; only the fifth is checked exactly (with a scan
  for any point off their hyperplane). An input that is full-dimensional
  only by a margin near rounding could be rejected as `DegenerateInput`.
- **Attachment tests are floating point.** A simplex whose opposite vertex
  lies within rounding of its orthosphere may be classified either way; the
  value then differs only by rounding, but the birth/death simplex can.
  Orthospheres (`ortho.zig`) carry a running error bound and are recomputed
  in f128 when it is too large, so nearly flat tetrahedra (coplanar Voronoi
  vertices, as in pocket alpha spheres) get their huge power instead of
  rounding noise. Membership at alpha = 0 is three-valued; a simplex whose
  membership cannot be decided is counted in `Filtration.uncertain`.
- **Union of balls is only as exact as its complex.** The triangulation
  perturbs weights by up to 1e-7 A^2 while the complex and measure use the
  given ones; for balls closer than about 1e-3 A^2 / r this moves radical
  planes enough to matter and the measure is flagged (`Measure.uncertain`), as is a
  dual complex that is not regular for the measured weights.
  `measure.unionOfBallsOf` runs the pipeline on weights perturbed by a
  relative 7.5e-9 with an unperturbed triangulation, so everything sees the
  same balls (relative error about 4e-9), and returns `error.Unreliable`
  instead of a flagged value.
- **Scaling.** The hull keeps per-facet outside sets and is no longer
  quadratic: 17k atoms take about 0.2 s and 300k random balls about 9 s,
  spread evenly over triangulation, verification, filtration and reduction.
  Peak memory at 300k is about 2 GB and has not been profiled.
- **Features.** Voids at a level are the components of empty tetrahedra
  that do not reach the hull boundary (`voids.zig`); their count equals b2
  and each maps to its H2 pair through its last tetrahedron. Reported volume
  is that of the tetrahedra, not the empty space. H1 classes (tunnels,
  loops) and H2 classes have representative cycles in the library
  (`cycles.zig`), not yet in the CLI.

## Validation

- GUDHI `AlphaComplex` (weighted) and its persistence as the oracle for the
  filtration and diagrams.
- CGAL regular triangulation for simplex counts and redundant vertices.
- Union-of-balls area/volume cross-checked against `zsasa` (analytic SASA) and
  numerical integration.
- Synthetic cases with known homology: a ring of balls (one H1), a hollow
  shell (one H2), and degenerate grids.
- AFDB structures for smoke and scale tests; experimental entries for
  altloc/ligand/multi-model edge cases.
