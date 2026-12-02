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
- **Lower-dimensional input.** Coplanar or collinear atoms (and fewer than
  five atoms) are rejected with `DegenerateInput`.
- **Attachment tests are floating point.** A simplex whose opposite vertex
  lies within rounding of its orthosphere may be classified either way; the
  value then differs only by rounding, but the birth/death simplex can.
- **Scaling.** The hull keeps per-facet outside sets and is no longer
  quadratic: 17k atoms take about 0.2 s and 300k random balls about 9 s,
  spread evenly over triangulation, verification, filtration and reduction.
  Peak memory at 300k is about 2 GB and has not been profiled.
- **Features.** Voids at a level are the components of empty tetrahedra
  that do not reach the hull boundary (`voids.zig`); their count equals b2
  and each maps to its H2 pair through its last tetrahedron. Reported volume
  is that of the tetrahedra, not the empty space. H1 classes (tunnels,
  loops) only report their birth and death simplices; representative cycles
  are not started.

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
