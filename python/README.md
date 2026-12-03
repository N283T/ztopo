# pyztopo

Python bindings for [ztopo](https://github.com/N283T/ztopo): weighted alpha
complexes and persistent homology for biomolecular structures. The heavy
lifting runs in the ztopo Zig library (loaded with cffi, which releases the
GIL during every call).

```python
import pyztopo

points, radii, atoms = pyztopo.read_structure("1crn.cif.gz")
pairs = pyztopo.alpha_persistence(points, radii)  # (m, 3): dim, birth, death
result = pyztopo.alpha_persistence(points, radii, full=True)
result.birth_vertices, result.death_vertices  # simplices, as atom indices

rips = pyztopo.rips_persistence(points[atoms.name == "CA"], max_edge_length=10.0)
pyztopo.alpha_persistence(points, radii, coefficient=3)  # homology over Z/3
pyztopo.bottleneck(pairs, other_pairs, dim=1)
pyztopo.persistence_image(pairs, (-4.0, 10.0), (0.0, 10.0), resolution=20, sigma=0.5)
pyztopo.persistence_landscape(pairs, 1, -2.0, 8.0, 41, layers=5)  # (layers, n)
pyztopo.persistence_silhouette(pairs, -2.0, 8.0, 41, power=1.0)  # (n, 3)
pyztopo.laplacian_summary(points, radii, [0.0, 2.0])  # (L0, L1, L2) per level
pyztopo.union_of_balls(points, radii, probe=1.4).area  # SASA
```

Alpha filtration values are in Angstrom^2 (alpha = 0 is the union of the
balls, a ball of radius r appears at -r^2); Rips values are edge lengths in
Angstrom.

Notes:

- `coefficient` (both persistence functions) selects the field Z/p for a
  prime p below `pyztopo.max_coefficient()`; other values raise
  `ValueError`. Alpha complexes in R^3 have no torsion, so every prime gives
  the Z/2 diagram.
- `rips_persistence` with the default `coefficient=2` computes the diagram
  Ripser-style without storing the complex, so a `full=True` result has
  `n_edges`, `n_triangles` and `n_tetrahedra` set to `None`. Other
  coefficients build the complex and report its size. Rips results never
  contain pairs with `death == birth`, on either path.
- `persistence_landscape` and `persistence_silhouette` are GUDHI's
  `Landscape` and `Silhouette` (with `keep_endpoints=True`) divided by
  sqrt(2), and the CLI's `--landscape`/`--silhouette`.
- `laplacian_summary` reports the spectrum of the Hodge Laplacians of the
  alpha complex at each level (zeros = Betti number, and statistics of the
  non-zero eigenvalues). Above a few thousand k-simplices it falls back to
  a sparse method (`dense=False`) that leaves the statistics it cannot
  compute as NaN, like the CLI's `--laplacian`.

## Development

Requires Zig 0.17.1 on `PATH` and [uv](https://docs.astral.sh/uv/).

```sh
cd python
uv sync --extra dev        # builds libztopo (ReleaseFast) and installs pyztopo
uv run pytest
uv run --with gudhi --with scikit-learn pytest # also run the GUDHI cross-checks
ruff format . && ruff check --fix . && ty check
```

The library is copied into the package when it is installed. After changing
the Zig sources run `uv sync --reinstall-package pyztopo`; a library with
another ABI version is refused at import.
