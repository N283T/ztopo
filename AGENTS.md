# Project Instructions

- ZBioKit tool: weighted alpha complexes and persistent homology for
  biomolecular structures. See `DESIGN.md`.
- Structure data: `$HOME/pdb` (AFDB under `$HOME/pdb/afdb`). Do not modify it.
- `zpocket` (sibling repo) has a 4D Quickhull Delaunay and geometric
  predicates worth consulting.
- Before committing: `zig fmt --check build.zig build.zig.zon src/*.zig` and
  `zig build test`.
