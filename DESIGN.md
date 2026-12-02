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

## Open decisions

- **Reuse of `zpocket`.** ZBioKit tools may now import each other. Decide
  whether to depend on `zpocket`'s `quickhull4d.zig` / `predicates.zig`
  directly, or move the triangulation here and later make `zpocket` depend on
  `ztopo`. The second option fits the goal above.
- **Robustness.** AFDB and idealized geometry produce cospherical and
  coplanar configurations. Decide between exact/adaptive predicates
  (Shewchuk-style; `zpocket` already has semi-adaptive `orient3d`/`insphere`)
  plus symbolic perturbation, versus coordinate jitter. Spurious simplices
  become spurious homology, so this matters more here than for SASA.
- **Weighted predicates.** Regular triangulation needs an orientation test on
  lifted points (power test), not plain `insphere`.
- **Output format.** TSV persistence pairs first; JSON when consumers need it.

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
