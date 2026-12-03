"""Diagram distances and vectorisations."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from conftest import REAL_STRUCTURES, TRP_CAGE, parse_float, run_cli

import pyztopo

INF = math.inf
A = np.array([[0, 0, INF], [0, 0, 1], [1, 1, 3]])
B = np.array([[0, 0, INF], [1, 1, 4]])


def test_distances_small() -> None:
    assert pyztopo.bottleneck(A, B, 1) == pytest.approx(1.0)
    assert pyztopo.wasserstein(A, B, 1) == pytest.approx(1.0)
    assert pyztopo.wasserstein(A, B, 1, q=2) == pytest.approx(1.0)
    assert pyztopo.bottleneck(A, B, 0) == pytest.approx(0.5)
    assert pyztopo.bottleneck(A, A, 1) == 0.0
    assert pyztopo.sliced_wasserstein(A, A, 1) == pytest.approx(0.0, abs=1e-12)
    assert pyztopo.sliced_wasserstein(A, B, 1, directions=8) > 0.0
    # Different numbers of essential classes: no finite matching.
    assert pyztopo.bottleneck(A, np.empty((0, 3)), 0) == INF
    # A dimension absent from both diagrams.
    assert pyztopo.bottleneck(A, B, 2) == 0.0


def test_two_column_diagrams() -> None:
    a = np.array([[1.0, 3.0]])
    b = np.array([[1.0, 4.0]])
    assert pyztopo.bottleneck(a, b, 1) == pyztopo.bottleneck(A, B, 1)
    assert pyztopo.wasserstein(a, [], 1) == pytest.approx(1.0)


def test_persistence_result_is_accepted() -> None:
    points, radii, _ = pyztopo.read_structure(TRP_CAGE)
    result = pyztopo.alpha_persistence(points, radii, full=True)
    assert pyztopo.bottleneck(result, result.pairs, 1) == 0.0
    shifted = result.pairs.copy()
    shifted[:, 1:] += 0.25
    assert pyztopo.bottleneck(result, shifted, 0) == pytest.approx(0.25)


def test_distance_errors() -> None:
    with pytest.raises(ValueError, match="InvalidDiagram"):
        pyztopo.bottleneck(np.array([[0.5, 0, 1]]), B, 0)
    with pytest.raises(ValueError, match="InvalidDiagram"):
        pyztopo.bottleneck(np.array([[0, 2, 1]]), B, 0)
    with pytest.raises(ValueError, match="InvalidDiagram"):
        pyztopo.bottleneck(np.array([[0, -INF, 1]]), B, 0)
    with pytest.raises(ValueError, match="shape"):
        pyztopo.bottleneck(np.zeros((2, 4)), B, 0)
    with pytest.raises(ValueError, match="q must be"):
        pyztopo.wasserstein(A, B, 1, q=0.5)
    with pytest.raises(ValueError, match="directions"):
        pyztopo.sliced_wasserstein(A, B, 1, directions=0)
    with pytest.raises(ValueError, match="dim"):
        pyztopo.bottleneck(A, B, -1)


def test_wasserstein_size_limit(rng: np.random.Generator) -> None:
    n = pyztopo.max_wasserstein_points() // 2 + 1
    births = rng.uniform(0, 1, size=n)
    big = np.column_stack([np.ones(n), births, births + rng.uniform(0.1, 1, size=n)])
    with pytest.raises(pyztopo.ZtopoTooLargeError, match="TooLarge"):
        pyztopo.wasserstein(big, big, 1)
    assert pyztopo.sliced_wasserstein(big, big, 1) == pytest.approx(0.0, abs=1e-9)


def test_betti_curve_small() -> None:
    curve = pyztopo.betti_curve(A, 0.0, 2.0, 3)
    assert curve.tolist() == [[2, 0, 0], [1, 1, 0], [1, 1, 0]]
    assert pyztopo.betti_curve(A, 0.5, 0.5, 1).tolist() == [[2, 0, 0]]
    with pytest.raises(ValueError, match="InvalidGrid"):
        pyztopo.betti_curve(A, 1.0, 0.0, 3)
    with pytest.raises(ValueError, match="n must be"):
        pyztopo.betti_curve(A, 0.0, 1.0, 0)


def test_betti_curve_agrees_with_betti_numbers(rng: np.random.Generator) -> None:
    pairs = pyztopo.alpha_persistence(rng.uniform(0, 10, (100, 3)), rng.uniform(1, 2, 100))
    levels = np.linspace(-3.0, 6.0, 7)
    curve = pyztopo.betti_curve(pairs, -3.0, 6.0, 7)
    for level, row in zip(levels.tolist(), curve.tolist(), strict=True):
        assert tuple(row) == pyztopo.betti_numbers(pairs, level)


def test_persistence_image_small() -> None:
    image = pyztopo.persistence_image(A, (0.0, 1.0), (0.0, 2.0), resolution=(2, 3), sigma=1.0)
    assert image.shape == (3, 3, 2)
    assert (image[2] == 0).all()
    # One H1 pair at (birth 1, persistence 2), weighted by its persistence.
    expected = 2.0 / (2 * math.pi) * math.exp(-((1.0 - 1.0) ** 2 + (2.0 - 2.0) ** 2) / 2)
    assert image[1, 2, 1] == pytest.approx(expected)
    with pytest.raises(ValueError, match="sigma"):
        pyztopo.persistence_image(A, (0, 1), (0, 1), 2, sigma=0.0)
    with pytest.raises(ValueError, match="InvalidGrid"):
        pyztopo.persistence_image(A, (1, 0), (0, 1), 2)


def reference_tents(diagram: np.ndarray, dim: int, levels: np.ndarray) -> np.ndarray:
    """(pairs, levels) tent heights max(0, min(t - b, d - t)) of the finite
    pairs of one dimension."""
    rows = diagram[(diagram[:, 0] == dim) & np.isfinite(diagram[:, 2])]
    b, d = rows[:, 1:2], rows[:, 2:3]
    return np.maximum(0.0, np.minimum(levels[None, :] - b, d - levels[None, :]))


def reference_landscape(diagram: np.ndarray, dim: int, levels: np.ndarray, k: int) -> np.ndarray:
    tents = -np.sort(-reference_tents(diagram, dim, levels), axis=0)
    out = np.zeros((k, len(levels)))
    out[: min(k, len(tents))] = tents[:k]
    return out


def reference_silhouette(diagram: np.ndarray, levels: np.ndarray, power: float) -> np.ndarray:
    out = np.zeros((len(levels), 3))
    for dim in range(3):
        rows = diagram[(diagram[:, 0] == dim) & np.isfinite(diagram[:, 2])]
        weights = (rows[:, 2] - rows[:, 1]) ** power
        weights[rows[:, 2] == rows[:, 1]] = 0.0
        if weights.sum() > 0:
            out[:, dim] = weights @ reference_tents(diagram, dim, levels) / weights.sum()
    return out


def test_landscape_and_silhouette_small() -> None:
    land = pyztopo.persistence_landscape(A, 1, 0.0, 4.0, 5, layers=2)
    assert land.shape == (2, 5)
    assert land.tolist() == [[0, 0, 1, 0, 0], [0, 0, 0, 0, 0]]
    # (m, 2) rows are read as pairs of `dim`.
    np.testing.assert_array_equal(
        pyztopo.persistence_landscape([[1.0, 3.0]], 1, 0.0, 4.0, 5, layers=2), land
    )
    sil = pyztopo.persistence_silhouette(A, 0.0, 4.0, 5)
    assert sil.shape == (5, 3)
    assert sil[:, 1].tolist() == [0, 0, 1, 0, 0]
    assert (sil[:, 2] == 0).all()
    empty = np.empty((0, 3))
    assert (pyztopo.persistence_landscape(empty, 0, 0, 1, 3) == 0).all()
    assert (pyztopo.persistence_silhouette(empty, 0, 1, 3) == 0).all()


def test_landscape_and_silhouette_errors() -> None:
    with pytest.raises(ValueError, match="layers"):
        pyztopo.persistence_landscape(A, 1, 0, 1, 3, layers=0)
    with pytest.raises(ValueError, match="n must be"):
        pyztopo.persistence_landscape(A, 1, 0, 1, 0)
    with pytest.raises(ValueError, match="dim"):
        pyztopo.persistence_landscape(A, 256, 0, 1, 3)
    with pytest.raises(ValueError, match="InvalidGrid"):
        pyztopo.persistence_landscape(A, 1, 1, 0, 3)
    with pytest.raises(ValueError, match="InvalidDiagram"):
        pyztopo.persistence_landscape(np.array([[1, 2, 1]]), 1, 0, 1, 3)
    for power in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="power"):
            pyztopo.persistence_silhouette(A, 0, 1, 3, power=power)
    with pytest.raises(ValueError, match="InvalidGrid"):
        pyztopo.persistence_silhouette(A, 0, math.inf, 3)


@pytest.mark.parametrize("seed", range(3))
def test_landscape_and_silhouette_match_reference(seed: int) -> None:
    rng = np.random.default_rng(seed)
    points = rng.uniform(0, 12, (150, 3))
    diagram = pyztopo.alpha_persistence(points, rng.uniform(1, 2, 150))
    lo, hi, n = -4.0, 6.0, 57
    levels = np.linspace(lo, hi, n)
    for dim in range(3):
        for layers in (1, 3, 7):
            got = pyztopo.persistence_landscape(diagram, dim, lo, hi, n, layers=layers)
            ref = reference_landscape(diagram, dim, levels, layers)
            np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)
    for power in (0.0, 1.0, 2.5):
        got = pyztopo.persistence_silhouette(diagram, lo, hi, n, power=power)
        np.testing.assert_allclose(got, reference_silhouette(diagram, levels, power), atol=1e-12)


def test_summary_statistics_small() -> None:
    h0, h1, h2 = pyztopo.summary_statistics(A)
    assert (h0.count, h0.essential) == (1, 1)
    assert h1.count == 1 and h1.total_persistence == 2.0 and h1.mean_birth == 1.0
    assert h1.entropy == 0.0
    assert h2.count == 0
    assert pyztopo.summary_statistics(A, min_persistence=1.5)[0].count == 0


def test_empty_diagram() -> None:
    empty = np.empty((0, 3))
    assert pyztopo.betti_curve(empty, 0, 1, 2).tolist() == [[0, 0, 0], [0, 0, 0]]
    assert pyztopo.summary_statistics(empty)[1].count == 0
    assert (pyztopo.persistence_image(empty, (0, 1), (0, 1), 2) == 0).all()


# ----- Equality with the CLI -----


def _trp_pairs() -> np.ndarray:
    return pyztopo.alpha_persistence(*pyztopo.read_structure(TRP_CAGE)[:2])


@pytest.mark.cli
def test_betti_curve_matches_cli(cli: Path) -> None:
    rows = run_cli(cli, "--betti-curve", "-3:5:17", TRP_CAGE)
    curve = pyztopo.betti_curve(_trp_pairs(), -3.0, 5.0, 17)
    assert [[int(x) for x in row[2:]] for row in rows] == curve.tolist()


@pytest.mark.cli
def test_stats_match_cli(cli: Path) -> None:
    rows = run_cli(cli, "--stats", "--min-persistence", "0.1", TRP_CAGE)
    stats = pyztopo.summary_statistics(_trp_pairs(), min_persistence=0.1)
    for row, s in zip(rows, stats, strict=True):
        assert (int(row[1]), int(row[2])) == (s.count, s.essential)
        values = [
            s.total_persistence,
            s.max_persistence,
            s.mean_persistence,
            s.mean_birth,
            s.mean_death,
            s.entropy,
        ]
        np.testing.assert_allclose([float(x) for x in row[3:]], values, rtol=0, atol=1e-9)


@pytest.mark.cli
def test_persistence_image_matches_cli(cli: Path) -> None:
    rows = run_cli(cli, "--image", "-3:3:4:5", "--sigma", "0.5", TRP_CAGE)
    image = pyztopo.persistence_image(_trp_pairs(), (-3.0, 3.0), (0.0, 4.0), 5, sigma=0.5)
    for d, row in enumerate(rows):
        np.testing.assert_allclose([float(x) for x in row[1:]], image[d].ravel(), rtol=0, atol=1e-9)


@pytest.mark.cli
def test_landscape_matches_cli(cli: Path) -> None:
    rows = run_cli(cli, "--landscape", "-2:6:33", "--layers", "3", TRP_CAGE)
    pairs = _trp_pairs()
    for dim in range(3):
        got = pyztopo.persistence_landscape(pairs, dim, -2.0, 6.0, 33, layers=3)
        mine = [row for row in rows if int(row[0]) == dim]
        assert len(mine) == 33
        ref = np.array([[float(x) for x in row[3:]] for row in mine]).T
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-9)


@pytest.mark.cli
def test_silhouette_matches_cli(cli: Path) -> None:
    rows = run_cli(cli, "--silhouette", "-2:6:33", "--power", "1.5", TRP_CAGE)
    got = pyztopo.persistence_silhouette(_trp_pairs(), -2.0, 6.0, 33, power=1.5)
    ref = np.array([[float(x) for x in row[2:]] for row in rows])
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-9)


@pytest.mark.cli
def test_distances_match_cli(cli: Path) -> None:
    other = REAL_STRUCTURES[0]
    if not other.exists():
        pytest.skip(f"{other} not available")
    rows = run_cli(cli, "--distance", other, "--min-persistence", "0.05", TRP_CAGE)
    mine = pyztopo.alpha_persistence(*pyztopo.read_structure(TRP_CAGE)[:2], min_persistence=0.05)
    ref = pyztopo.alpha_persistence(*pyztopo.read_structure(other)[:2], min_persistence=0.05)
    for row in rows:
        dim = int(row[0])
        assert parse_float(row[3]) == pytest.approx(pyztopo.bottleneck(mine, ref, dim), abs=1e-9)
        assert parse_float(row[4]) == pytest.approx(pyztopo.wasserstein(mine, ref, dim), abs=1e-9)
        assert parse_float(row[5]) == pytest.approx(
            pyztopo.sliced_wasserstein(mine, ref, dim), abs=1e-9
        )


def reference_sliced(d1: np.ndarray, d2: np.ndarray, m: int) -> float:
    """GUDHI's sliced Wasserstein formula (representations.metrics) with the
    m directions -pi/2 + k pi / m, k < m."""
    t = -np.pi / 2 + np.pi * np.arange(m) / m
    lines = np.array([np.cos(t), np.sin(t)])
    p1, p2 = d1 @ lines, d2 @ lines
    q1 = (d1.sum(-1, keepdims=True) / 2 * np.ones((1, 2))) @ lines
    q2 = (d2.sum(-1, keepdims=True) / 2 * np.ones((1, 2))) @ lines
    a = np.sort(np.concatenate([p1, q2]), axis=0)
    b = np.sort(np.concatenate([p2, q1]), axis=0)
    return float(np.abs(a - b).sum(axis=0).mean())


@pytest.mark.parametrize("m", [1, 16, 64])
def test_sliced_wasserstein_matches_reference_formula(rng: np.random.Generator, m: int) -> None:
    births = rng.uniform(0, 10, size=(2, 40))
    a = np.column_stack([births[0], births[0] + rng.uniform(0, 3, 40)])
    b = np.column_stack([births[1], births[1] + rng.uniform(0, 3, 40)])
    expected = reference_sliced(a, b, m)
    assert pyztopo.sliced_wasserstein(a, b, 1, directions=m) == pytest.approx(expected, rel=1e-12)
