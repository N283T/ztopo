"""Cross-checks against GUDHI, skipped when it is not installed.

Run with ``uv run --with gudhi pytest tests/test_gudhi.py`` (add
``--with scikit-learn`` for the persistence image check).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import TRP_CAGE

import pyztopo

gudhi = pytest.importorskip("gudhi")

pytestmark = pytest.mark.gudhi


def gudhi_diagram(tree, dim: int, field: int = 2) -> np.ndarray:
    """GUDHI's (birth, death) pairs of one dimension with persistence > 0."""
    tree.compute_persistence(homology_coeff_field=field, min_persistence=0.0)
    pairs = tree.persistence_intervals_in_dimension(dim)
    return np.asarray(pairs, dtype=np.float64).reshape(-1, 2)


def assert_same_diagram(ours: np.ndarray, ref: np.ndarray, tol: float) -> None:
    """Same number of pairs and essential classes, and bottleneck distance ~ 0."""
    assert len(ours) == len(ref)
    assert np.isinf(ours[:, 1]).sum() == np.isinf(ref[:, 1]).sum()
    np.testing.assert_allclose(
        np.sort(ours[np.isinf(ours[:, 1]), 0]), np.sort(ref[np.isinf(ref[:, 1]), 0]), atol=tol
    )
    finite = np.isfinite(ours[:, 1])
    ref_finite = np.isfinite(ref[:, 1])
    assert gudhi.bottleneck_distance(ours[finite], ref[ref_finite], 0.0) <= tol
    assert pyztopo.bottleneck(ours, ref, 0) <= tol


def balls(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    side = 2.2 * n ** (1 / 3)
    return rng.uniform(0, side, size=(n, 3)), rng.uniform(1.0, 2.0, size=n)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_weighted_alpha_matches_gudhi(seed: int) -> None:
    points, radii = balls(np.random.default_rng(seed), 300)
    ours = pyztopo.alpha_persistence(points, radii, full=True)
    tree = gudhi.AlphaComplex(points=points, weights=radii**2).create_simplex_tree()
    counts = [0, 0, 0, 0]
    for simplex, _ in tree.get_simplices():
        counts[len(simplex) - 1] += 1
    assert counts == [ours.n_vertices, ours.n_edges, ours.n_triangles, ours.n_tetrahedra]
    for dim in range(3):
        assert_same_diagram(
            ours.diagram(dim)[ours.persistence[ours.dims == dim] > 0],
            gudhi_diagram(tree, dim),
            1e-6,
        )


def test_unweighted_alpha_matches_gudhi(rng: np.random.Generator) -> None:
    points = rng.uniform(0, 10, size=(250, 3))
    ours = pyztopo.alpha_persistence(points, full=True)
    tree = gudhi.AlphaComplex(points=points).create_simplex_tree()
    for dim in range(3):
        mask = (ours.dims == dim) & (ours.persistence > 0)
        assert_same_diagram(ours.pairs[mask, 1:], gudhi_diagram(tree, dim), 1e-6)


@pytest.mark.parametrize("field", [2, 3])
def test_protein_alpha_matches_gudhi(field: int) -> None:
    points, radii, _ = pyztopo.read_structure(TRP_CAGE)
    ours = pyztopo.alpha_persistence(points, radii, full=True, coefficient=field)
    tree = gudhi.AlphaComplex(points=points, weights=radii**2).create_simplex_tree()
    for dim in range(3):
        mask = (ours.dims == dim) & (ours.persistence > 0)
        assert_same_diagram(ours.pairs[mask, 1:], gudhi_diagram(tree, dim, field), 1e-6)


@pytest.mark.parametrize(("max_edge", "max_dim"), [(4.0, 2), (6.0, 3), (math.inf, 2)])
@pytest.mark.parametrize("field", [2, 3])
def test_rips_matches_gudhi(max_edge: float, max_dim: int, field: int) -> None:
    points = np.random.default_rng(7).uniform(0, 10, size=(60, 3))
    ours = pyztopo.rips_persistence(points, max_edge, max_dim=max_dim, full=True, coefficient=field)
    rips = gudhi.RipsComplex(points=points, max_edge_length=max_edge)
    tree = rips.create_simplex_tree(max_dimension=max_dim)
    if field == 2:
        # Computed without storing the complex: its size is unknown.
        assert ours.n_edges is None
    else:
        assert ours.n_edges is not None
        assert ours.n_triangles is not None and ours.n_tetrahedra is not None
        assert tree.num_simplices() == (
            ours.n_vertices + ours.n_edges + ours.n_triangles + ours.n_tetrahedra
        )
    for dim in range(max_dim):
        mask = ours.dims == dim
        assert_same_diagram(ours.pairs[mask, 1:], gudhi_diagram(tree, dim, field), 1e-9)


def random_diagram(rng: np.random.Generator, n: int) -> np.ndarray:
    births = rng.uniform(0, 10, n)
    deaths = births + rng.uniform(0, 3, n) * rng.uniform(0, 1, n)
    return np.column_stack([births, deaths])


@pytest.mark.parametrize("seed", range(5))
def test_bottleneck_matches_gudhi(seed: int) -> None:
    rng = np.random.default_rng(seed)
    a, b = random_diagram(rng, 80), random_diagram(rng, 60)
    ours = pyztopo.bottleneck(a, b, 1)
    assert ours == pytest.approx(gudhi.bottleneck_distance(a, b, 0.0), abs=1e-12)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("q", [1.0, 2.0])
def test_wasserstein_matches_gudhi(seed: int, q: float) -> None:
    hera = pytest.importorskip("gudhi.hera")
    rng = np.random.default_rng(seed)
    a, b = random_diagram(rng, 70), random_diagram(rng, 50)
    ref = hera.wasserstein_distance(a, b, order=q, internal_p=math.inf, delta=1e-12)
    assert pyztopo.wasserstein(a, b, 1, q=q) == pytest.approx(ref, rel=1e-8)


def test_persistence_image_matches_gudhi() -> None:
    representations = pytest.importorskip("gudhi.representations")
    points, radii, _ = pyztopo.read_structure(TRP_CAGE)
    pairs = pyztopo.alpha_persistence(points, radii)
    blo, bhi, pmax, n, sigma = -4.0, 4.0, 3.0, 12, 0.4
    image = pyztopo.persistence_image(pairs, (blo, bhi), (0.0, pmax), n, sigma=sigma)
    for dim in range(3):
        d = pairs[(pairs[:, 0] == dim) & np.isfinite(pairs[:, 2]), 1:]
        pi = representations.PersistenceImage(
            bandwidth=sigma, weight=lambda x: x[1], resolution=[n, n], im_range=[blo, bhi, 0, pmax]
        )
        ref = pi.fit_transform([d])[0]
        np.testing.assert_allclose(image[dim].ravel(), ref, rtol=1e-9, atol=1e-12)


def test_landscape_and_silhouette_match_gudhi() -> None:
    """GUDHI's ``Landscape`` and ``Silhouette`` are sqrt(2) times ours."""
    representations = pytest.importorskip("gudhi.representations")
    points, radii, _ = pyztopo.read_structure(TRP_CAGE)
    pairs = pyztopo.alpha_persistence(points, radii)
    lo, hi, n, layers, power = -2.0, 8.0, 41, 4, 1.5
    kwargs = {"resolution": n, "sample_range": [lo, hi], "keep_endpoints": True}
    silhouette = pyztopo.persistence_silhouette(pairs, lo, hi, n, power=power)
    for dim in range(3):
        d = pairs[(pairs[:, 0] == dim) & np.isfinite(pairs[:, 2]), 1:]
        if len(d) == 0:
            continue
        land = representations.Landscape(num_landscapes=layers, **kwargs)
        ref_l = land.fit_transform([d])[0] / math.sqrt(2)
        got_l = pyztopo.persistence_landscape(pairs, dim, lo, hi, n, layers=layers)
        np.testing.assert_allclose(got_l.ravel(), ref_l, rtol=0, atol=1e-9)
        sil = representations.Silhouette(weight=lambda p: (p[1] - p[0]) ** power, **kwargs)
        ref_s = sil.fit_transform([d])[0] / math.sqrt(2)
        np.testing.assert_allclose(silhouette[:, dim], ref_s, rtol=0, atol=1e-9)
