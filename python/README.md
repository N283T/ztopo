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
pyztopo.bottleneck(pairs, other_pairs, dim=1)
pyztopo.persistence_image(pairs, (-4.0, 10.0), (0.0, 10.0), resolution=20, sigma=0.5)
pyztopo.union_of_balls(points, radii, probe=1.4).area  # SASA
```

Alpha filtration values are in Angstrom^2 (alpha = 0 is the union of the
balls, a ball of radius r appears at -r^2); Rips values are edge lengths in
Angstrom.

## Development

Requires Zig 0.17.1 on `PATH` and [uv](https://docs.astral.sh/uv/).

```sh
cd python
uv sync --extra dev        # builds libztopo (ReleaseFast) and installs pyztopo
uv run pytest
uv run --with gudhi pytest # also run the GUDHI cross-checks
ruff format . && ruff check --fix . && ty check
```
