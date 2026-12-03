"""Compare ztopo's diagram distances with GUDHI on random diagrams.

usage (from the repository root):
    uv run --with gudhi --with numpy --with pot --with scikit-learn \
        scripts/compare_distance.py

Builds scripts/distance_check.zig against src/root.zig in a temporary
directory, feeds it the same diagrams as gudhi.bottleneck_distance (e=0,
exact), gudhi.wasserstein.wasserstein_distance (POT, exact) and
gudhi.representations.metrics.sliced_wasserstein_distance, and prints the
values side by side. Pass `bench` as the only argument to print the timings
of the Zig implementation instead.
"""

import os, subprocess, sys, tempfile
import numpy as np
import gudhi
import gudhi.wasserstein
from gudhi.representations.metrics import _sliced_wasserstein_distance as gudhi_sliced

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tmp = tempfile.mkdtemp()
exe = os.path.join(tmp, "distance_check")
subprocess.run(
    [
        "zig",
        "build-exe",
        "-OReleaseFast",
        "--dep",
        "ztopo",
        "-Mroot=scripts/distance_check.zig",
        "-Mztopo=src/root.zig",
        f"-femit-bin={exe}",
    ],
    cwd=root,
    check=True,
)
if sys.argv[1:] == ["bench"]:
    subprocess.run([exe, "bench"], check=True)
    sys.exit(0)

rng = np.random.default_rng(2017)


def sliced(d1, d2, m):
    # GUDHI's _sliced_wasserstein_distance with the m directions -pi/2 + k pi/m,
    # k < m. GUDHI 3.13 takes linspace(..., num=m, endpoint=False)[:-1] and so
    # averages over m - 1 of them; its value is printed for reference.
    lines = np.array([np.cos(t := -np.pi / 2 + np.pi * np.arange(m) / m), np.sin(t)])
    p1, p2 = d1 @ lines, d2 @ lines
    q1 = (d1.sum(-1, keepdims=True) / 2 * np.ones((1, 2))) @ lines
    q2 = (d2.sum(-1, keepdims=True) / 2 * np.ones((1, 2))) @ lines
    a = np.sort(np.concatenate([p1, q2]), axis=0)
    b = np.sort(np.concatenate([p2, q1]), axis=0)
    return np.abs(a - b).sum(axis=0).mean()


def diagram(n, grid=False, essential=0):
    b = rng.uniform(0, 10, n)
    life = rng.uniform(0, 3, n) * rng.uniform(0, 1, n)
    if grid:
        b, life = np.round(b * 2) / 2, np.round(life * 2) / 2
    d = np.column_stack([b, b + life])
    if essential:
        d = np.vstack(
            [
                d,
                np.column_stack(
                    [rng.uniform(0, 5, essential), np.full(essential, np.inf)]
                ),
            ]
        )
    return d


cases = [
    (0, 0, False, 0),
    (0, 5, False, 0),
    (7, 0, False, 0),
    (3, 4, False, 0),
    (6, 6, True, 0),
    (20, 25, False, 0),
    (30, 30, True, 0),
    (100, 80, False, 0),
    (100, 100, True, 0),
    (500, 500, False, 0),
    (40, 50, False, 3),
]
worst = 0.0
print(
    f"{'n_a':>4} {'n_b':>4} {'grid':>4} {'ess':>3}  {'bottleneck':>22} {'W1':>22} {'W2':>22} {'sliced(50)':>22} {'GUDHI as is':>11}"
)
for na, nb, grid, ess in cases:
    a, b = diagram(na, grid, ess), diagram(nb, grid, ess)
    path = os.path.join(tmp, "diagrams.txt")
    with open(path, "w") as f:
        for side, d in (("a", a), ("b", b)):
            for x, y in d:
                f.write(f"{side} {x:.17g} {y:.17g}\n")
    ours = [
        float(x)
        for x in subprocess.run(
            [exe, path], capture_output=True, text=True, check=True
        ).stdout.split()
    ]
    a2, b2 = a.reshape(-1, 2), b.reshape(-1, 2)
    ref = [
        gudhi.bottleneck_distance(a2, b2, 0.0),
        gudhi.wasserstein.wasserstein_distance(a2, b2, order=1, internal_p=np.inf),
        gudhi.wasserstein.wasserstein_distance(a2, b2, order=2, internal_p=np.inf),
        # GUDHI's sliced distance ignores essential pairs.
        sliced(a2, b2, 50) if ess == 0 else float("nan"),
    ]
    as_is = gudhi_sliced(a2, b2, 50) if ess == 0 else float("nan")
    cells = []
    for o, r in zip(ours, ref):
        if np.isnan(r):
            cells.append(f"{o:10.6f} /        -  ")
            continue
        err = abs(o - r) / max(1.0, abs(r))
        worst = max(worst, err)
        cells.append(f"{o:10.6f} / {r:10.6f}")
    print(f"{na:>4} {nb:>4} {str(grid)[0]:>4} {ess:>3}  " + " ".join(cells) + f" {as_is:11.6f}")
print(f"max relative difference {worst:.3g}: " + ("OK" if worst < 1e-9 else "MISMATCH"))
