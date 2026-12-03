# /// script
# dependencies = ["mdtraj", "numpy"]
# ///
"""Check `ztopo --traj` against frames extracted with mdtraj.

Usage: uv run --script scripts/compare_traj.py ZTOPO TOPOLOGY TRAJECTORY WORKDIR

The trajectory is converted to DCD, TRR and NetCDF in WORKDIR. For a few
frames the heavy atoms are written as a .xyzr file from mdtraj's coordinates
and the pairs of that file are compared with the pairs ztopo reports for the
same frame of every format (every atom gets radius 1.5 so no radius table is
involved).
"""

import subprocess
import sys

import mdtraj as md
import numpy as np


def table(ztopo: str, args: list[str]) -> list[list[str]]:
    command = [ztopo, *args, "--radius", "1.5", "--quiet", "--precision", "6"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return [line.split("\t") for line in result.stdout.splitlines()[1:]]


def finite(rows: list[list[str]], first: int) -> np.ndarray:
    values = [
        [float(v) for v in r[first : first + 3]] for r in rows if r[first + 1] != "inf"
    ]
    return np.sort(np.array(values), axis=0)


def main() -> int:
    ztopo, top, trajectory, workdir = sys.argv[1:5]
    t = md.load(trajectory, top=top)
    heavy = [a.index for a in t.topology.atoms if a.element.symbol != "H"]
    formats = [trajectory]
    for ext in ("dcd", "trr", "nc"):
        t.save(f"{workdir}/converted.{ext}")
        formats.append(f"{workdir}/converted.{ext}")

    worst = 0.0
    for frame in sorted({0, t.n_frames // 2, t.n_frames - 1}):
        xyzr = f"{workdir}/frame{frame}.xyzr"
        with open(xyzr, "w") as f:
            for i in heavy:
                x, y, z = t.xyz[frame, i].astype(np.float64) * 10.0
                f.write(f"{x:.9f} {y:.9f} {z:.9f} 1.5\n")
        reference = table(ztopo, [xyzr])
        for path in formats:
            got = table(
                ztopo,
                [top, "--traj", path, "--start", str(frame), "--stop", str(frame + 1)],
            )
            if len(got) != len(reference) or any(row[0] != str(frame) for row in got):
                print(
                    f"MISMATCH {path} frame {frame}: {len(got)} rows, expected {len(reference)}"
                )
                return 1
            # dim birth death, behind the frame and time columns
            diff = float(np.abs(finite(got, 3) - finite(reference, 1)).max())
            worst = max(worst, diff)
            print(
                f"{path.rsplit('/', 1)[-1]} frame {frame}: {len(got)} pairs, max diff {diff:.2e}"
            )
    print(f"worst difference: {worst:.2e}")
    return 0 if worst < 1e-4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
