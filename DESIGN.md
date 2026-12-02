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
- **Tie-breaking by weight perturbation.** The hull is floating point with
  qhull-style tolerances, which drops points that sit exactly on a shared
  orthosphere (a Fibonacci shell of equal balls collapsed to four
  tetrahedra). Each weight is therefore perturbed by a deterministic
  per-index amount of at most 1e-7 A^2 before lifting. Perturbing only the
  lifted coordinate keeps the result a regular triangulation of nearby
  weights, and filtration values are still computed from the original
  weights. `regular.verify` checks local regularity afterwards and the CLI
  warns when it fails.
- **Lifted coordinate is rescaled.** The hull tolerance grows with the
  largest coordinate, which unscaled is the squared extent. On 3j9k (126k
  atoms, about 300 A across) that tolerance exceeded the perturbation and 15
  atoms were dropped, with non-manifold faces. Dividing the lifted
  coordinate by the extent keeps the tolerance below the perturbation up to
  roughly 2000 A.
- **Filtration convention.** GUDHI's: a vertex is born at `-w`, an
  unattached simplex at the power of its smallest orthogonal sphere, an
  attached one with its earliest coface.
- **Output format.** TSV persistence pairs first; JSON when consumers need it.

## Open decisions

- **Exact lattices still break the hull.** Cubic grids of equal balls are
  fine up to about 30 A across (12^3 and 20^3 at 1.5 A spacing pass), but
  wider ones fail: 20^3 at 5 A spacing loses a point and fails `verify`,
  and 8^3 at 50 A spacing loses a point without any warning. The weight
  perturbation cannot break coplanar ties on the hull boundary, and adding
  a coordinate perturbation of 1e-9 A made the grids worse. Protein
  structures have not shown this (5,870 scanned without a warning), but
  crystal-like input needs the exact predicates below.
- **Exact predicates.** The perturbation is a stopgap. An exact power test
  (orientation of lifted points) with symbolic perturbation would remove the
  tolerance and the warning path. `zpocket`'s semi-adaptive `orient3d` /
  `insphere` are not ported yet because the hull does not use them.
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
