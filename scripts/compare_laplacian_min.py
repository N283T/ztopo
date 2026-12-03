# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Compare ztopo's smallest non-zero Hodge Laplacian eigenvalue with scipy.

usage (from the repository root):
    uv run scripts/compare_laplacian_min.py [STRUCTURE LEVEL ...]

Builds scripts/laplacian_min.zig against src/root.zig in a temporary
directory. For each structure and alpha level it writes the boundary
matrices B1, B2, B3 of the all-atom alpha complex (vdW radii, probe 0),
prints ztopo's `laplacian.sparseSummary` min and max of L0, L1, L2, and
recomputes them with scipy from the same boundary matrices:

    L0 = B1 B1^T,  L1 = B1^T B1 + B2 B2^T,  L2 = B2^T B2 + B3 B3^T.

The reference is `scipy.sparse.linalg.eigsh` in shift-invert mode around a
small negative shift (a sparse LU of L - sigma I), asking for `zeros + 6`
eigenvalues: all the zero eigenvalues and the smallest non-zero ones, so
the kernel is resolved explicitly rather than assumed. Matrices with at
most 3000 rows use numpy.linalg.eigvalsh instead. "Zero" is
`1e-10 * max(1, lambda_max)`, as in ztopo, and the number of zero
eigenvalues found by scipy is checked against ztopo's (the Betti number).

With no arguments, a 2757-atom and a 17125-atom AlphaFold model from
$HOME/pdb/afdb are used at a few levels (read-only).
"""

import os, subprocess, sys, tempfile, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
afdb = os.path.expanduser("~/pdb/afdb/UP000005640_9606_HUMAN_v6/pdb")
default_cases = [
    (os.path.join(afdb, "AF-Q9BWG4-F1-model_v6.pdb"), level)
    for level in ["-0.5", "0", "1", "3", "inf"]
] + [(os.path.join(afdb, "AF-O95996-F1-model_v6.pdb"), level) for level in ["0", "inf"]]

tmp = tempfile.mkdtemp()
exe = os.path.join(tmp, "laplacian_min")
subprocess.run(
    [
        "zig",
        "build-exe",
        "-OReleaseFast",
        "--dep",
        "ztopo",
        "-Mroot=scripts/laplacian_min.zig",
        "-Mztopo=src/root.zig",
        f"-femit-bin={exe}",
    ],
    cwd=root,
    check=True,
)


def load_boundary(path):
    with open(path) as f:
        rows, cols = map(int, f.readline().split())
    data = np.loadtxt(path, skiprows=1, dtype=np.int64, ndmin=2)
    if data.size == 0:
        return sp.csr_matrix((rows, cols))
    return sp.csr_matrix(
        (data[:, 2].astype(float), (data[:, 0], data[:, 1])), shape=(rows, cols)
    )


def reference(lap, zeros):
    """Smallest non-zero eigenvalue, number of zero eigenvalues, largest."""
    n = lap.shape[0]
    if n <= 3000:
        ev = np.linalg.eigvalsh(lap.toarray())
    else:
        top = sla.eigsh(lap, k=1, which="LA", return_eigenvectors=False)[0]
        k = min(zeros + 6, n - 2)
        sigma = -1e-4
        # Symmetric-mode LU with a minimum degree ordering of A + A^T: the
        # default COLAMD ordering fills in far more on these 3D complexes.
        lu = sla.splu(
            (lap - sigma * sp.identity(n)).tocsc(),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        opinv = sla.LinearOperator((n, n), matvec=lu.solve, dtype=float)
        ev = sla.eigsh(
            lap,
            k=k,
            sigma=sigma,
            which="LM",
            OPinv=opinv,
            return_eigenvectors=False,
        )
        ev = np.append(np.sort(ev), top)
    cut = 1e-10 * max(1.0, ev.max())
    nonzero = ev[ev > cut]
    return (nonzero.min() if nonzero.size else np.nan), int((ev <= cut).sum()), ev.max()


cases = default_cases
if len(sys.argv) > 1:
    args = sys.argv[1:]
    cases = list(zip(args[0::2], args[1::2]))

print("structure\tlevel\tk\tn\tzeros\tztopo_min\tscipy_min\trel_err\tztopo_s\tscipy_s")
worst = 0.0
for path, level in cases:
    prefix = os.path.join(tmp, "b")
    out = subprocess.run(
        [exe, "dump", path, level, prefix], check=True, capture_output=True, text=True
    ).stdout
    b = [None] + [load_boundary(f"{prefix}.B{j}.txt") for j in (1, 2, 3)]
    laps = [
        (b[1] @ b[1].T).tocsr(),
        (b[1].T @ b[1] + b[2] @ b[2].T).tocsr(),
        (b[2].T @ b[2] + b[3] @ b[3].T).tocsr(),
    ]
    for line in out.splitlines():
        k, n, zeros, zmin, zmax, zsec = line.split()
        k, n, zeros = int(k), int(n), int(zeros)
        zmin, zmax = float(zmin), float(zmax)
        t0 = time.perf_counter()
        smin, szeros, smax = reference(laps[k], zeros)
        sec = time.perf_counter() - t0
        if szeros != zeros:
            print(f"# zero count differs: scipy {szeros}, Betti {zeros}")
        err = abs(zmin - smin) / smin
        worst = max(worst, err)
        name = os.path.basename(path).split("-model")[0]
        print(
            f"{name}\t{level}\t{k}\t{n}\t{zeros}\t{zmin:.15e}\t{smin:.15e}\t{err:.2e}\t{float(zsec):.2f}\t{sec:.2f}"
        )
        sys.stdout.flush()
        if abs(zmax - smax) > 1e-9 * smax:
            print(f"# max differs: ztopo {zmax}, scipy {smax}")
print(f"# worst relative difference of min: {worst:.2e}")
