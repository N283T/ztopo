# /// script
# dependencies = ["gudhi", "numpy", "scikit-learn"]
# ///
"""Check `ztopo --landscape` and `--silhouette` against GUDHI.

Usage: uv run --script scripts/compare_landscape.py ZTOPO STRUCTURE...

GUDHI's `Landscape` and `Silhouette` are built from ztopo's own pairs on the
same grid. GUDHI scales both by sqrt(2), which is divided out here.
"""

import subprocess
import sys

import numpy as np
from gudhi.representations import Landscape, Silhouette

LO, HI, N, LAYERS, POWER = -2.0, 8.0, 41, 4, 1.5


def run(ztopo: str, args: list[str]) -> list[list[str]]:
    command = [ztopo, *args, "--quiet", "--precision", "12"]
    out = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return [line.split("\t") for line in out.splitlines()[1:]]


def main() -> int:
    ztopo, *paths = sys.argv[1:]
    grid = f"{LO}:{HI}:{N}"
    worst = 0.0
    for path in paths:
        pairs = run(ztopo, [path])
        land = run(ztopo, [path, "--landscape", grid, "--layers", str(LAYERS)])
        sil = np.array(
            [
                [float(v) for v in row]
                for row in run(
                    ztopo, [path, "--silhouette", grid, "--power", str(POWER)]
                )
            ]
        )
        for dim in range(3):
            diagram = np.array(
                [
                    [float(r[1]), float(r[2])]
                    for r in pairs
                    if int(r[0]) == dim and r[2] != "inf"
                ]
            )
            if len(diagram) == 0:
                continue
            kwargs = {"resolution": N, "sample_range": [LO, HI], "keep_endpoints": True}
            ref_l = Landscape(num_landscapes=LAYERS, **kwargs).fit_transform([diagram])[
                0
            ] / np.sqrt(2)
            got_l = np.array(
                [[float(v) for v in r[3:]] for r in land if int(r[0]) == dim]
            ).T.ravel()
            ref_s = Silhouette(
                weight=lambda p: (p[1] - p[0]) ** POWER, **kwargs
            ).fit_transform([diagram])[0] / np.sqrt(2)
            got_s = sil[:, 2 + dim]
            dl = float(np.abs(ref_l - got_l).max())
            ds = float(np.abs(ref_s - got_s).max())
            worst = max(worst, dl, ds)
            print(
                f"{path.rsplit('/', 1)[-1]} H{dim}: {len(diagram)} pairs, landscape {dl:.2e}, silhouette {ds:.2e}"
            )
    print(f"worst difference: {worst:.2e}")
    return 0 if worst < 1e-9 else 1


if __name__ == "__main__":
    raise SystemExit(main())
