"""Memory and thread checks.

The C API frees every handle on success and error paths; its Zig tests run
under the leak-checking testing allocator. Here repeated calls through
Python must not grow the process's peak resident set size.
"""

from __future__ import annotations

import resource
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from conftest import TRP_CAGE

import pyztopo


def peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Bytes on macOS, kilobytes on Linux.
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def exercise(points: np.ndarray, radii: np.ndarray) -> None:
    result = pyztopo.alpha_persistence(points, radii, full=True)
    pyztopo.alpha_persistence(points[:300], radii[:300], coefficient=3)
    pyztopo.rips_persistence(points[::3], 6.0, max_dim=3, full=True)
    pyztopo.rips_persistence(points[::6], 5.0, coefficient=3, full=True)
    pyztopo.laplacian_summary(points[:150], radii[:150], [-1.0, 0.0, 2.0])
    pyztopo.union_of_balls(points, radii, probe=1.4)
    long_lived = result.pairs[result.persistence > 0.3]
    pyztopo.bottleneck(result, long_lived, 1)
    pyztopo.wasserstein(long_lived, long_lived[::2], 1)
    pyztopo.sliced_wasserstein(result, long_lived, 1)
    pyztopo.betti_curve(result, -3, 5, 50)
    pyztopo.persistence_image(result, (-3, 3), (0, 3), 20)
    pyztopo.persistence_landscape(result, 1, -3, 5, 50, layers=4)
    pyztopo.persistence_silhouette(result, -3, 5, 50, power=2.0)
    pyztopo.summary_statistics(result)
    pyztopo.read_structure(TRP_CAGE, hydrogens=True)
    for call in (
        lambda: pyztopo.alpha_persistence(points, -radii),
        lambda: pyztopo.rips_persistence(points, 100.0, max_dim=3, max_simplices=1000),
        lambda: pyztopo.rips_persistence(
            points, 100.0, max_dim=3, max_simplices=1000, coefficient=3
        ),
        lambda: pyztopo.rips_persistence(points, 6.0, coefficient=4),
        lambda: pyztopo.alpha_persistence(points, radii, coefficient=9),
        lambda: pyztopo.laplacian_summary(points[:50], -radii[:50], 0.0),
        lambda: pyztopo.persistence_landscape(np.array([[1, 2, 1]]), 1, 0, 1, 3),
        lambda: pyztopo.read_structure(TRP_CAGE, model=2),
        lambda: pyztopo.bottleneck(np.array([[0, 2, 1]]), result, 0),
    ):
        with pytest.raises((ValueError, pyztopo.ZtopoError)):
            call()


@pytest.mark.skipif(sys.platform == "win32", reason="uses resource.getrusage")
def test_repeated_calls_do_not_grow_memory() -> None:
    rng = np.random.default_rng(5)
    points = rng.uniform(0, 25, size=(1500, 3))
    radii = rng.uniform(1.2, 2.0, size=1500)
    for _ in range(20):
        exercise(points, radii)
    before = peak_rss_mb()
    for _ in range(200):
        exercise(points, radii)
    growth = peak_rss_mb() - before
    # A leak of the persistence result alone would be ~1 MB per iteration.
    assert growth < 20.0, f"peak RSS grew by {growth:.1f} MB over 200 iterations"


def test_concurrent_calls_agree() -> None:
    rng = np.random.default_rng(9)
    inputs = [
        (rng.uniform(0, 20, size=(800, 3)), rng.uniform(1.0, 2.0, size=800)) for _ in range(8)
    ]
    expected = [pyztopo.alpha_persistence(p, r) for p, r in inputs]
    with ThreadPoolExecutor(max_workers=4) as pool:
        got = list(pool.map(lambda pr: pyztopo.alpha_persistence(*pr), inputs))
    for e, g in zip(expected, got, strict=True):
        np.testing.assert_array_equal(e, g)
