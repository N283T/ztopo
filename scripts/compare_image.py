"""Compare `ztopo --image` with GUDHI's PersistenceImage on the same pairs.

usage: uv run --with gudhi --with numpy --with scikit-learn \\
           scripts/compare_image.py zig-out/bin/ztopo structure.pdb
"""
import subprocess, sys
import numpy as np
from gudhi.representations import PersistenceImage

ztopo, path = sys.argv[1], sys.argv[2]
blo, bhi, pmax, n, sigma = -4.0, 20.0, 12.0, 16, 0.8
pairs = subprocess.run([ztopo, "--quiet", "--precision", "12", path], capture_output=True, text=True, check=True).stdout.splitlines()[1:]
img = subprocess.run([ztopo, "--quiet", "--precision", "12", "--image", f"{blo}:{bhi}:{pmax}:{n}", "--sigma", str(sigma), path],
                     capture_output=True, text=True, check=True).stdout.splitlines()[1:]
worst = 0.0
for dim in range(3):
    d = np.array([[float(r.split("\t")[1]), float(r.split("\t")[2])] for r in pairs if r.split("\t")[0] == str(dim) and r.split("\t")[2] != "inf"])
    pi = PersistenceImage(bandwidth=sigma, weight=lambda x: x[1], resolution=[n, n], im_range=[blo, bhi, 0.0, pmax])
    ref = pi.fit_transform([d])[0]
    got = np.array([float(x) for x in img[dim].split("\t")[1:]])
    scale = max(1.0, np.abs(ref).max())
    err = np.abs(ref - got).max() / scale
    worst = max(worst, err)
    print(f"H{dim}: {len(d)} pairs, max |ref| {np.abs(ref).max():.6g}, relative error {err:.3g}")
print("OK" if worst < 1e-8 else "MISMATCH")
