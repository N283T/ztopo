# /// script
# requires-python = ">=3.10"
# dependencies = ["gudhi", "numpy"]
# ///
"""Compare ztopo's Vietoris-Rips persistence against GUDHI's RipsComplex.

Usage:
    uv run scripts/compare_rips.py [--max-edge-length L ...] [--max-dim D ...] \
        [--path matrix|fast|both] INPUT...

Each INPUT is a PDB file (C-alpha atoms of the first model), a text file of
`x y z` rows, or `random:N:SEED[:SIDE]` for N uniform points in a cube.
Every input is run for every (max_edge_length, max_dim) combination.

ztopo is driven through scripts/rips_pairs.zig, built once with
`zig build-exe` into a temporary directory. Pairs are compared by bottleneck
distance per homology dimension below max_dim (the top dimension is not
meaningful); essential classes are
compared by birth. Simplex counts are compared too.

`--path` picks the ztopo computation: `matrix` builds the filtration and
reduces its boundary matrix (`rips.build` + `persistence.compute`), `fast`
uses `rips.pairs` (no simplex count to compare), and `both` (the default)
runs the two and also requires their diagrams (dimensions below max_dim,
death > birth) to be identical, bit for bit.
"""

from __future__ import annotations

import argparse
import itertools
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import gudhi
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def load_ca(path: Path) -> np.ndarray:
    rows = []
    with open(path) as handle:
        for line in handle:
            if line.startswith("ENDMDL"):
                break
            if (
                line.startswith("ATOM  ")
                and line[12:16].strip() == "CA"
                and line[16] in " A"
            ):
                rows.append(
                    (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                )
    return np.array(rows)


def load(spec: str) -> np.ndarray:
    if spec.startswith("random:"):
        parts = spec.split(":")
        n, seed = int(parts[1]), int(parts[2])
        side = float(parts[3]) if len(parts) > 3 else 10.0
        return np.random.default_rng(seed).uniform(0, side, size=(n, 3))
    path = Path(spec)
    if path.suffix == ".pdb":
        return load_ca(path)
    return np.loadtxt(path, comments="#", ndmin=2)[:, :3]


def build_helper(workdir: Path) -> Path:
    binary = workdir / "rips_pairs"
    subprocess.run(
        [
            "zig",
            "build-exe",
            "-O",
            "ReleaseFast",
            "--dep",
            "ztopo",
            f"-Mroot={ROOT / 'scripts' / 'rips_pairs.zig'}",
            f"-Mztopo={ROOT / 'src' / 'root.zig'}",
            f"-femit-bin={binary}",
            "--cache-dir",
            str(ROOT / ".zig-cache"),
        ],
        check=True,
        cwd=workdir,
    )
    return binary


def gudhi_run(points: np.ndarray, threshold: float, max_dim: int):
    rips = gudhi.RipsComplex(points=points, max_edge_length=threshold)
    tree = rips.create_simplex_tree(max_dimension=max_dim)
    # GUDHI otherwise drops the top dimension of the complex actually built,
    # which is below max_dim when the threshold leaves no higher simplices.
    pairs = tree.persistence(
        homology_coeff_field=2, min_persistence=0.0, persistence_dim_max=True
    )
    return [(dim, birth, death) for dim, (birth, death) in pairs], tree.num_simplices()


def ztopo_run(
    binary: Path,
    workdir: Path,
    points: np.ndarray,
    threshold: float,
    max_dim: int,
    fast: bool,
):
    path = workdir / "points.xyz"
    with open(path, "w") as handle:
        for x, y, z in points:
            handle.write(f"{float(x)!r} {float(y)!r} {float(z)!r}\n")
    proc = subprocess.run(
        [str(binary)]
        + (["--fast"] if fast else [])
        + [str(path), repr(threshold), str(max_dim), str(2**32)],
        check=True,
        capture_output=True,
        text=True,
    )
    pairs = []
    for line in proc.stdout.splitlines():
        dim, birth, death = line.split("\t")
        pairs.append((int(dim), float(birth), float(death)))
    found = re.search(r"total=(\d+)", proc.stderr)
    total = int(found.group(1)) if found else None
    return pairs, total, proc.stderr.strip()


def exact_diagram(pairs, max_dim: int):
    return sorted(p for p in pairs if p[0] < max_dim and p[2] > p[1])


def compare(a, b, max_dim: int, min_persistence: float, tol: float) -> tuple[bool, str]:
    ok = True
    notes = []
    for dim in range(max_dim):
        diagrams = []
        for pairs in (a, b):
            kept = [
                (p[1], p[2])
                for p in pairs
                if p[0] == dim and p[2] - p[1] > min_persistence
            ]
            finite = np.array([p for p in kept if not np.isinf(p[1])]).reshape(-1, 2)
            essential = sorted(p[0] for p in kept if np.isinf(p[1]))
            diagrams.append((finite, essential, len(kept)))
        (fa, ea, na), (fb, eb, nb) = diagrams
        if len(ea) != len(eb):
            worst = np.inf
        else:
            worst = max([abs(x - y) for x, y in zip(ea, eb)], default=0.0)
            worst = max(worst, gudhi.bottleneck_distance(fa, fb))
        if na != nb or worst > tol:
            ok = False
        notes.append(f"H{dim}: gudhi={na} ztopo={nb} bottleneck={worst:.1e}")
    return ok, "  ".join(notes)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--max-edge-length", type=float, nargs="+", default=[10.0])
    parser.add_argument("--max-dim", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--min-persistence", type=float, default=1e-9)
    parser.add_argument("--tol", type=float, default=1e-9)
    parser.add_argument("--path", choices=["matrix", "fast", "both"], default="both")
    args = parser.parse_args()
    paths = {"matrix": [False], "fast": [True], "both": [False, True]}[args.path]

    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        binary = build_helper(workdir)
        for spec in args.inputs:
            points = load(spec)
            name = Path(spec).name if not spec.startswith("random:") else spec
            for threshold, max_dim in itertools.product(
                args.max_edge_length, args.max_dim
            ):
                g_pairs, g_total = gudhi_run(points, threshold, max_dim)
                diagrams = []
                for fast in paths:
                    z_pairs, z_total, stats = ztopo_run(
                        binary, workdir, points, threshold, max_dim, fast
                    )
                    diagrams.append(exact_diagram(z_pairs, max_dim))
                    ok, note = compare(
                        g_pairs, z_pairs, max_dim, args.min_persistence, args.tol
                    )
                    if z_total is not None and g_total != z_total:
                        ok = False
                        note += f"  simplices gudhi={g_total} ztopo={z_total}"
                    failed += not ok
                    print(
                        f"{'OK  ' if ok else 'FAIL'} {'fast  ' if fast else 'matrix'} {name} "
                        f"n={len(points)} L={threshold:g} d={max_dim} "
                        f"simplices={g_total}  {note}"
                    )
                if len(diagrams) == 2:
                    same = diagrams[0] == diagrams[1]
                    failed += not same
                    print(
                        f"{'OK  ' if same else 'FAIL'} matrix == fast: {len(diagrams[0])} pairs "
                        f"{'identical' if same else 'differ'}"
                    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
