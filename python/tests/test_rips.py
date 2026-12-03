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
    assert result.n_edges == 66
    assert result.n_triangles == 220
    assert result.n_tetrahedra == 0
    assert result.triangulation_ok
    assert len(result.redundant) == 0
    edge = 2 * 5.0 * math.sin(math.pi / 12)
    h0 = result.diagram(0)
    assert np.isinf(h0[:, 1]).sum() == 1
    np.testing.assert_allclose(h0[np.isfinite(h0[:, 1]), 1], edge)
    h1 = result.diagram(1)
    assert len(h1) == 1
    assert h1[0, 0] == pytest.approx(edge)


def test_max_dim() -> None:
    points = ring(10)
    assert set(pyztopo.rips_persistence(points, 20.0, max_dim=1)[:, 0]) == {0.0}
    assert set(pyztopo.rips_persistence(points, 20.0, max_dim=3)[:, 0]) <= {0.0, 1.0, 2.0}


def test_threshold_leaves_classes_essential() -> None:
    points = ring(12, radius=5.0)
    pairs = pyztopo.rips_persistence(points, 1.0)
    # No edge is that short: every point is its own essential component.
    assert pairs.shape == (12, 3)
    assert np.isinf(pairs[:, 2]).all()


def test_errors() -> None:
    points = ring(12)
    with pytest.raises(ValueError, match="max_dim"):
        pyztopo.rips_persistence(points, 5.0, max_dim=4)
    with pytest.raises(ValueError, match="InvalidOptions"):
        pyztopo.rips_persistence(points, -1.0)
    with pytest.raises(ValueError, match="InvalidPoint"):
        pyztopo.rips_persistence(np.array([[0, 0, math.inf]]), 1.0)
    with pytest.raises(pyztopo.ZtopoTooLargeError, match="TooManySimplices"):
        pyztopo.rips_persistence(points, math.inf, max_dim=3, max_simplices=100)


@pytest.mark.cli
def test_matches_cli(cli: Path) -> None:
    points, _, atoms = pyztopo.read_structure(TRP_CAGE)
    ca = atoms.name == "CA"
    path_args = ["--atoms", "CA", "--rips", "12", "--rips-dim", "3"]
    rows = run_cli(cli, *path_args, TRP_CAGE)
    pairs = pyztopo.rips_persistence(points[ca], 12.0, max_dim=3)
    assert len(rows) == len(pairs)
    for row, pair in zip(rows, pairs.tolist(), strict=True):
        assert int(row[0]) == int(pair[0])
        assert parse_float(row[1]) == pytest.approx(pair[1], abs=1e-9)
        assert parse_float(row[2]) == pytest.approx(pair[2], abs=1e-9)
