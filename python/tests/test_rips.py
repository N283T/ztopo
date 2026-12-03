"""Vietoris-Rips persistence."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from conftest import TRP_CAGE, parse_float, ring, run_cli

import pyztopo


def test_ring_loop_and_dimensions() -> None:
    points = ring(12, radius=5.0, wobble=0.0)
    result = pyztopo.rips_persistence(points, math.inf, full=True)
    assert set(result.dims.tolist()) == {0, 1}
    # The Z/2 path never stores the complex.
    assert result.n_vertices == 12
    assert result.n_edges is None and result.n_triangles is None and result.n_tetrahedra is None
    assert result.triangulation_ok
    assert len(result.redundant) == 0
    edge = 2 * 5.0 * math.sin(math.pi / 12)
    h0 = result.diagram(0)
    assert np.isinf(h0[:, 1]).sum() == 1
    np.testing.assert_allclose(h0[np.isfinite(h0[:, 1]), 1], edge)
    h1 = result.diagram(1)
    assert len(h1) == 1
    assert h1[0, 0] == pytest.approx(edge)

    stored = pyztopo.rips_persistence(points, math.inf, full=True, coefficient=3)
    assert (stored.n_vertices, stored.n_edges, stored.n_triangles) == (12, 66, 220)
    assert stored.n_tetrahedra == 0
    np.testing.assert_array_equal(stored.pairs, result.pairs)


def test_max_dim() -> None:
    points = ring(10)
    assert set(pyztopo.rips_persistence(points, 20.0, max_dim=1)[:, 0]) == {0.0}
    assert set(pyztopo.rips_persistence(points, 20.0, max_dim=3)[:, 0]) <= {0.0, 1.0, 2.0}


def test_threshold_leaves_classes_essential() -> None:
    points = ring(12, radius=5.0)
    for coefficient in (2, 3):
        pairs = pyztopo.rips_persistence(points, 1.0, coefficient=coefficient)
        # No edge is that short: every point is its own essential component.
        assert pairs.shape == (12, 3)
        assert np.isinf(pairs[:, 2]).all()


def diameter(points: np.ndarray, vertices: list[int]) -> float:
    v = points[[i for i in vertices if i >= 0]]
    diff = v[:, None, :] - v[None, :, :]
    return float(np.sqrt((diff * diff).sum(-1)).max())


@pytest.mark.parametrize("max_dim", [1, 2, 3])
@pytest.mark.parametrize("max_edge", [3.0, 6.0, math.inf])
def test_paths_agree(max_dim: int, max_edge: float) -> None:
    """The Z/2 path (no stored complex) and the stored Z/3 path give the same
    pairs, without zero-persistence pairs even for a negative threshold.
    (Equal diagrams over Z/2 and Z/3 hold for these inputs, which have no
    torsion; the Zig tests compare the two paths over Z/2 directly.)"""
    points = np.random.default_rng(3).uniform(0, 8, size=(40, 3))
    for min_persistence in (0.0, -1.0):
        fast = pyztopo.rips_persistence(
            points, max_edge, max_dim, min_persistence=min_persistence, full=True
        )
        stored = pyztopo.rips_persistence(
            points, max_edge, max_dim, min_persistence=min_persistence, full=True, coefficient=3
        )
        np.testing.assert_array_equal(fast.pairs, stored.pairs)
        assert (fast.persistence > 0).all()
        # Birth and death simplices have the dimension of the pair, and their
        # longest edge is the birth or death value.
        for result in (fast, stored):
            for (dim, birth, death), b, d in zip(
                result.pairs.tolist(),
                result.birth_vertices.tolist(),
                result.death_vertices.tolist(),
                strict=True,
            ):
                assert sum(v >= 0 for v in b) == int(dim) + 1
                assert diameter(points, b) == pytest.approx(birth, abs=1e-12)
                if math.isinf(death):
                    assert d == [-1, -1, -1, -1]
                else:
                    assert sum(v >= 0 for v in d) == int(dim) + 2
                    assert diameter(points, d) == pytest.approx(death, abs=1e-12)


def test_errors() -> None:
    points = ring(12)
    with pytest.raises(ValueError, match="max_dim"):
        pyztopo.rips_persistence(points, 5.0, max_dim=4)
    with pytest.raises(ValueError, match="InvalidOptions"):
        pyztopo.rips_persistence(points, -1.0)
    with pytest.raises(ValueError, match="InvalidPoint"):
        pyztopo.rips_persistence(np.array([[0, 0, math.inf]]), 1.0)
    # The Z/2 path caps the stored edges (66 here), the other the complex.
    with pytest.raises(pyztopo.ZtopoTooLargeError, match="TooManySimplices"):
        pyztopo.rips_persistence(points, math.inf, max_dim=3, max_simplices=50)
    with pytest.raises(pyztopo.ZtopoTooLargeError, match="TooManySimplices"):
        pyztopo.rips_persistence(points, math.inf, max_dim=3, max_simplices=100, coefficient=3)
    for bad in (0, 1, 4, 9, 32771, -2, 2**40):
        with pytest.raises(ValueError, match="coefficient"):
            pyztopo.rips_persistence(points, 5.0, coefficient=bad)
    with pytest.raises(ValueError, match="coefficient must be an integer"):
        pyztopo.rips_persistence(points, 5.0, coefficient=2.5)  # ty: ignore[invalid-argument-type]


@pytest.mark.cli
@pytest.mark.parametrize("coefficient", [2, 3])
def test_matches_cli(cli: Path, coefficient: int) -> None:
    points, _, atoms = pyztopo.read_structure(TRP_CAGE)
    ca = atoms.name == "CA"
    args = ["--atoms", "CA", "--rips", "12", "--rips-dim", "3", "--coeff", str(coefficient)]
    rows = run_cli(cli, *args, TRP_CAGE)
    pairs = pyztopo.rips_persistence(points[ca], 12.0, max_dim=3, coefficient=coefficient)
    assert len(rows) == len(pairs)
    for row, pair in zip(rows, pairs.tolist(), strict=True):
        assert int(row[0]) == int(pair[0])
        assert parse_float(row[1]) == pytest.approx(pair[1], abs=1e-9)
        assert parse_float(row[2]) == pytest.approx(pair[2], abs=1e-9)
