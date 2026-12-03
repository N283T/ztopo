# /// script
# requires-python = ">=3.10"
# dependencies = ["gudhi", "numpy"]
# ///
"""Compare ztopo's Z/p persistence with GUDHI's `homology_coeff_field=p`.

Usage (from the repository root):
    uv run scripts/compare_coeff.py [--primes 3,7] INPUT...

Each INPUT is a PDB file (heavy ATOM/HETATM records of the first model,
Bondi-like radii, as in scripts/compare_gudhi.py), a `.xyzr` file,
`random:N:SEED` for N random balls, or one of the combinatorial examples
`rp2`, `klein`, `moebius`.

ztopo is driven through scripts/coeff_pairs.zig, built once with
`zig build-exe` into a temporary directory. For every input and prime:

- exact: ztopo's own filtration (alpha values and order) is inserted into a
  GUDHI SimplexTree, and the multisets of pairs with birth < death (plus
  essential classes) are compared exactly, value for value. This tests the
  reduction alone.
- alpha (ball inputs only): GUDHI's own weighted AlphaComplex against ztopo,
  per dimension by bottleneck distance on pairs with persistence above
  --min-persistence, essential classes by birth (as compare_gudhi.py).

It also reports, for both programs, whether the Z/p diagram differs from the
Z/2 one.
"""

from __future__ import annotations

import argparse
import collections
import subprocess
import sys
import tempfile
from pathlib import Path

import gudhi
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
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


def load_balls(spec: str) -> np.ndarray:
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


def closure(top: list[tuple[int, ...]]) -> list[tuple[float, tuple[int, ...]]]:
    """All faces of `top`, valued by dimension, in filtration order."""
    faces = set()
    for t in top:
        t = tuple(sorted(t))
        for k in range(1, len(t) + 1):
            for mask in range(1 << len(t)):
                if bin(mask).count("1") == k:
                    faces.add(tuple(v for i, v in enumerate(t) if mask >> i & 1))
    return sorted(((float(len(f) - 1), f) for f in faces), key=lambda x: (x[0], x[1]))


def rp2() -> list[tuple[float, tuple[int, ...]]]:
    return closure(
        [
            (0, 1, 2),
            (0, 2, 3),
            (0, 3, 4),
            (0, 4, 5),
            (0, 1, 5),
            (1, 2, 4),
            (1, 3, 4),
            (1, 3, 5),
            (2, 3, 5),
            (2, 4, 5),
        ]
    )


def klein(g: int = 4) -> list[tuple[float, tuple[int, ...]]]:
    def vertex(i: int, j: int) -> int:
        ii = i % g
        if j >= g:
            ii = (g - ii) % g
        return ii * g + j % g

    top = []
    for i in range(g):
        for j in range(g):
            top.append((vertex(i, j), vertex(i + 1, j), vertex(i + 1, j + 1)))
            top.append((vertex(i, j), vertex(i, j + 1), vertex(i + 1, j + 1)))
    return closure(top)


def moebius() -> list[tuple[float, tuple[int, ...]]]:
    """Boundary edges at 1, core edges at 2, triangles at 3."""
    out = [(0.0, (v,)) for v in range(5)]
    for i in range(5):
        out.append((1.0, tuple(sorted((i, (i + 2) % 5)))))
    for i in range(5):
        out.append((2.0, tuple(sorted((i, (i + 1) % 5)))))
    for i in range(5):
        out.append((3.0, tuple(sorted((i, (i + 1) % 5, (i + 2) % 5)))))
    return sorted(out, key=lambda x: (x[0], len(x[1]), x[1]))


EXAMPLES = {"rp2": rp2, "klein": klein, "moebius": moebius}


def build_helper(workdir: Path) -> Path:
    binary = workdir / "coeff_pairs"
    subprocess.run(
        [
            "zig",
            "build-exe",
            "-O",
            "ReleaseFast",
            "--dep",
            "ztopo",
            f"-Mroot={ROOT / 'scripts' / 'coeff_pairs.zig'}",
            f"-Mztopo={ROOT / 'src' / 'root.zig'}",
            f"-femit-bin={binary}",
            "--cache-dir",
            str(ROOT / ".zig-cache"),
        ],
        check=True,
        cwd=workdir,
    )
    return binary


def parse_simplices(text: str) -> list[tuple[float, tuple[int, ...]]]:
    out = []
    for line in text.splitlines():
        fields = line.split()
        if fields:
            out.append((float(fields[0]), tuple(int(v) for v in fields[1:])))
    return out


def ztopo_pairs(
    binary: Path, simplex_file: Path, p: int
) -> list[tuple[int, float, float]]:
    out = subprocess.run(
        [str(binary), "pairs", str(simplex_file), str(p)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    pairs = []
    for line in out.splitlines():
        dim, birth, death = line.split("\t")
        pairs.append((int(dim), float(birth), float(death)))
    return pairs


def gudhi_tree_pairs(
    simplices: list[tuple[float, tuple[int, ...]]], p: int
) -> list[tuple[int, float, float]]:
    tree = gudhi.SimplexTree()
    for value, verts in simplices:
        tree.insert(list(verts), filtration=value)
    pairs = tree.persistence(
        homology_coeff_field=p, min_persistence=-1.0, persistence_dim_max=True
    )
    return [(dim, b, d) for dim, (b, d) in pairs]


def gudhi_alpha_pairs(balls: np.ndarray, p: int) -> list[tuple[int, float, float]]:
    complex_ = gudhi.AlphaComplex(points=balls[:, :3], weights=balls[:, 3] ** 2)
    tree = complex_.create_simplex_tree()
    pairs = tree.persistence(homology_coeff_field=p, min_persistence=0.0)
    return [(dim, b, d) for dim, (b, d) in pairs if dim <= 2]


def diagram(pairs) -> collections.Counter:
    """Pairs with birth < death (zero-persistence pairs depend on tie-breaking)."""
    return collections.Counter((d, b, e) for d, b, e in pairs if b < e and d <= 2)


def exact_diff(a, b) -> str:
    da, db = diagram(a), diagram(b)
    only_a, only_b = da - db, db - da
    if not only_a and not only_b:
        return f"equal ({sum(da.values())} pairs)"
    return (
        f"DIFFER: {sum(only_a.values())} only in first, "
        f"{sum(only_b.values())} only in second, e.g. "
        f"{list(only_a.items())[:2]} / {list(only_b.items())[:2]}"
    )


def bottleneck_compare(a, b, min_persistence: float, tol: float) -> tuple[bool, str]:
    ok = True
    notes = []
    for dim in range(3):
        diagrams = []
        for pairs in (a, b):
            kept = [
                (p[1], p[2])
                for p in pairs
                if p[0] == dim and p[2] - p[1] > min_persistence
            ]
            finite = np.array([q for q in kept if not np.isinf(q[1])]).reshape(-1, 2)
            essential = sorted(q[0] for q in kept if np.isinf(q[1]))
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
    parser.add_argument(
        "--primes",
        type=lambda s: [int(x) for x in s.split(",")],
        default=[3, 7],
        help="comma-separated primes (default 3,7)",
    )
    parser.add_argument("--min-persistence", type=float, default=1e-3)
    parser.add_argument("--tol", type=float, default=1e-5)
    args = parser.parse_args()

    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        binary = build_helper(workdir)
        for spec in args.inputs:
            simplex_file = workdir / "simplices.txt"
            balls = None
            if spec in EXAMPLES:
                simplices = EXAMPLES[spec]()
                with open(simplex_file, "w") as handle:
                    for value, verts in simplices:
                        handle.write(f"{value!r} {' '.join(map(str, verts))}\n")
            else:
                balls = load_balls(spec)
                xyzr = workdir / "balls.xyzr"
                with open(xyzr, "w") as handle:
                    for x, y, z, r in balls:
                        handle.write(
                            f"{float(x)!r} {float(y)!r} {float(z)!r} {float(r)!r}\n"
                        )
                text = subprocess.run(
                    [str(binary), "alpha", str(xyzr)],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                simplex_file.write_text(text)
                simplices = parse_simplices(text)

            size = f"n={len(balls)} " if balls is not None else ""
            print(f"== {spec} {size}simplices={len(simplices)}")
            z2 = ztopo_pairs(binary, simplex_file, 2)
            g2 = gudhi_tree_pairs(simplices, 2)
            line = exact_diff(g2, z2)
            failed += not line.startswith("equal")
            print(f"   p=2 exact gudhi vs ztopo: {line}")
            for p in args.primes:
                zp = ztopo_pairs(binary, simplex_file, p)
                gp = gudhi_tree_pairs(simplices, p)
                line = exact_diff(gp, zp)
                failed += not line.startswith("equal")
                print(f"   p={p} exact gudhi vs ztopo: {line}")
                print(
                    f"   p={p} vs p=2: ztopo {exact_diff(z2, zp)}; gudhi {exact_diff(g2, gp)}"
                )
                if balls is not None:
                    ok, note = bottleneck_compare(
                        gudhi_alpha_pairs(balls, p), zp, args.min_persistence, args.tol
                    )
                    failed += not ok
                    print(f"   p={p} alpha {'OK  ' if ok else 'FAIL'} {note}")
    print("all matched" if failed == 0 else f"{failed} comparison(s) failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
