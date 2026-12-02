"""Compare ztopo persistence pairs against GUDHI's weighted alpha complex.

Usage:
    uv run --with gudhi --with numpy scripts/compare_gudhi.py [--ztopo PATH] INPUT...

Each INPUT is a `.xyzr` file, a PDB file (heavy ATOM/HETATM records of the
first model, Bondi-like radii), or `random:N:SEED` for N random balls.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import gudhi
import numpy as np

RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "H": 1.10}


def load_pdb(path: Path) -> np.ndarray:
    rows = []
    opener = open
    if path.suffix == ".gz":
        import gzip

        opener = gzip.open
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            element = line[76:78].strip().upper()
            if element in ("H", "D") or line[16] not in " A":
                continue
            rows.append(
                (
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                    RADII.get(element, 1.80),
                )
            )
    return np.array(rows)


def load(spec: str) -> np.ndarray:
    if spec.startswith("random:"):
        _, n, seed = spec.split(":")
        rng = np.random.default_rng(int(seed))
        n = int(n)
        side = 2.2 * n ** (1 / 3)
        xyz = rng.uniform(0, side, size=(n, 3))
        r = rng.uniform(1.0, 2.0, size=(n, 1))
        return np.hstack([xyz, r])
    path = Path(spec)
    if path.suffix == ".xyzr":
        return np.loadtxt(path, comments="#", ndmin=2)
    return load_pdb(path)


def gudhi_pairs(balls: np.ndarray) -> list[tuple[int, float, float]]:
    complex_ = gudhi.AlphaComplex(points=balls[:, :3], weights=balls[:, 3] ** 2)
    tree = complex_.create_simplex_tree()
    pairs = tree.persistence(homology_coeff_field=2, min_persistence=0.0)
    return [(dim, birth, death) for dim, (birth, death) in pairs if dim <= 2]


def ztopo_pairs(binary: str, balls: np.ndarray) -> list[tuple[int, float, float]]:
    with tempfile.NamedTemporaryFile("w", suffix=".xyzr", delete=False) as handle:
        for x, y, z, r in balls:
            handle.write(f"{float(x)!r} {float(y)!r} {float(z)!r} {float(r)!r}\n")
        name = handle.name
    out = subprocess.run(
        [binary, "--quiet", "--precision", "10", name],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    Path(name).unlink()
    pairs = []
    for line in out.splitlines()[1:]:
        dim, birth, death = line.split("\t")[:3]
        pairs.append((int(dim), float(birth), float(death)))
    return pairs


def compare(a, b, min_persistence: float, tol: float) -> tuple[bool, str]:
    """Bottleneck distance per dimension; essential classes compared by birth."""
    ok = True
    notes = []
    for dim in range(3):
        worst = 0.0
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
        notes.append(f"H{dim}: gudhi={na} ztopo={nb} bottleneck={worst:.2e}")
    return ok, "  ".join(notes)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--ztopo", default="zig-out/bin/ztopo")
    parser.add_argument("--min-persistence", type=float, default=1e-3)
    parser.add_argument("--tol", type=float, default=1e-5)
    args = parser.parse_args()

    failed = 0
    for spec in args.inputs:
        balls = load(spec)
        ok, note = compare(
            gudhi_pairs(balls),
            ztopo_pairs(args.ztopo, balls),
            args.min_persistence,
            args.tol,
        )
        failed += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {spec} n={len(balls)}  {note}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
