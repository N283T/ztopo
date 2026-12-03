"""Planar and collinear weighted points: ztopo (3D input) against GUDHI's
alpha complex of the same points in their own plane or line.

usage: uv run --with gudhi --with numpy scripts/compare_planar.py zig-out/bin/ztopo <scratch dir>
"""
import subprocess, sys, numpy as np, gudhi
ztopo, out = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(7)
def run(name, low, w, embed):
    p3 = embed(low)
    path = f"{out}/{name}.xyzr"
    np.savetxt(path, np.c_[p3, np.sqrt(w)], fmt="%.17g")
    rows = subprocess.run([ztopo, "--quiet", "--precision", "12", path], capture_output=True, text=True, check=True).stdout.splitlines()[1:]
    # Isometric coordinates of the embedded points in their own affine hull.
    c = p3 - p3[0]
    basis = np.linalg.svd(c, full_matrices=False)[2][: low.shape[1]]
    low = c @ basis.T
    st = gudhi.AlphaComplex(points=low, weights=w).create_simplex_tree()
    st.compute_persistence()
    worst = 0.0
    for d in range(low.shape[1]):
        mine = np.array([[float(r.split("\t")[1]), float(r.split("\t")[2])] for r in rows if r.split("\t")[0] == str(d)]).reshape(-1, 2)
        ref = st.persistence_intervals_in_dimension(d).reshape(-1, 2)
        fm, fr = mine[np.isfinite(mine[:, 1])], ref[np.isfinite(ref[:, 1])]
        assert len(mine) - len(fm) == len(ref) - len(fr), (name, d)
        worst = max(worst, gudhi.bottleneck_distance(fm, fr))
        print(f"  {name} H{d}: ztopo {len(mine)} gudhi {len(ref)}")
    print(f"{name}: bottleneck {worst:.3g}", "OK" if worst < 1e-7 else "MISMATCH")
# exactly coplanar embeddings: z = const, and a dyadic tilt on dyadic coordinates
pts = np.round(rng.uniform(0, 30, (400, 2)) * 1024) / 1024
w = rng.uniform(1.0, 4.0, 400)
run("plane_z", pts, w, lambda q: np.c_[q, np.full(len(q), 3.5)])
run("plane_tilt", pts, w, lambda q: np.c_[q[:, 0], 0.5 * q[:, 0] - 0.25 * q[:, 1] + 2, q[:, 1]])
g = np.array([[i, j] for i in range(15) for j in range(15)], float) * 1.5
run("plane_grid", g, np.full(len(g), 1.0), lambda q: np.c_[q, np.zeros(len(q))])
ln = np.round(rng.uniform(0, 50, (60, 1)) * 1024) / 1024
run("line", ln, rng.uniform(0.5, 3.0, 60), lambda q: np.c_[q[:, 0], 2 * q[:, 0], -q[:, 0]])
