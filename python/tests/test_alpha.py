"""Alpha persistence: synthetic shapes, errors, and equality with the CLI."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from conftest import REAL_STRUCTURES, TRP_CAGE, parse_float, ring, run_cli, sphere

import pyztopo


def test_ring_has_one_loop() -> None:
    result = pyztopo.alpha_persistence(ring(), np.full(12, 1.5), full=True)
    assert result.triangulation_ok
    assert result.n_vertices == 12
    assert result.betti(0.0) == (1, 1, 0)
    assert result.betti(-1.0) == (12, 0, 0)
    assert result.betti(30.0) == (1, 0, 0)
    long_h1 = result.pairs[(result.dims == 1) & (result.persistence > 5.0)]
    assert len(long_h1) == 1
    # The essential H0 class has no death simplex.
    essential = np.isinf(result.pairs[:, 2])
    assert essential.sum() == 1
    assert (result.death_vertices[essential] == -1).all()


def test_hollow_shell_has_one_void() -> None:
    pairs = pyztopo.alpha_persistence(sphere(), np.full(120, 1.6))
    h2 = pairs[(pairs[:, 0] == 2) & (pairs[:, 2] - pairs[:, 1] > 5.0)]
    assert len(h2) == 1
    assert h2[0, 2] == pytest.approx(36.0 - 1.6**2, abs=0.5)


def test_simplex_vertices_match_dimensions() -> None:
    result = pyztopo.alpha_persistence(sphere(), np.full(120, 1.6), full=True)
    sizes_birth = (result.birth_vertices >= 0).sum(axis=1)
    sizes_death = (result.death_vertices >= 0).sum(axis=1)
    finite = np.isfinite(result.pairs[:, 2])
    # A k-class is born at a k-simplex and dies at a (k+1)-simplex.
    np.testing.assert_array_equal(sizes_birth, result.dims + 1)
    np.testing.assert_array_equal(sizes_death[finite], result.dims[finite] + 2)
    assert int(np.max(result.birth_vertices)) < 120


def test_radii_none_is_radius_zero(rng: np.random.Generator) -> None:
    points = rng.uniform(0, 10, size=(60, 3))
    a = pyztopo.alpha_persistence(points)
    b = pyztopo.alpha_persistence(points, np.zeros(60))
    np.testing.assert_array_equal(a, b)
    # Every vertex is born at alpha = 0.
    assert (a[a[:, 0] == 0, 1] == 0.0).all()


def test_probe_equals_inflated_radii(rng: np.random.Generator) -> None:
    points = rng.uniform(0, 10, size=(80, 3))
    radii = rng.uniform(1.0, 2.0, size=80)
    a = pyztopo.alpha_persistence(points, radii, probe=0.7)
    b = pyztopo.alpha_persistence(points, radii + 0.7)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def test_min_persistence_filters(rng: np.random.Generator) -> None:
    points = rng.uniform(0, 12, size=(150, 3))
    radii = rng.uniform(1.2, 2.0, size=150)
    full = pyztopo.alpha_persistence(points, radii, full=True)
    kept = pyztopo.alpha_persistence(points, radii, min_persistence=0.5, full=True)
    mask = full.persistence > 0.5
    np.testing.assert_array_equal(kept.pairs, full.pairs[mask])
    np.testing.assert_array_equal(kept.birth_vertices, full.birth_vertices[mask])
    assert kept.n_tetrahedra == full.n_tetrahedra


def test_redundant_balls_are_reported() -> None:
    # A small ball buried at the centre of a big one is not a vertex.
    points = np.array([[0.0, 0, 0], [0.1, 0, 0], [5.0, 0, 0], [0, 5.0, 0], [0, 0, 5.0]])
    radii = np.array([3.0, 0.5, 1.0, 1.0, 1.0])
    result = pyztopo.alpha_persistence(points, radii, full=True)
    assert result.redundant.tolist() == [1]
    assert result.n_vertices == 4


def test_planar_input() -> None:
    points = ring(wobble=0.0)
    result = pyztopo.alpha_persistence(points, np.full(12, 1.5), full=True)
    assert result.n_tetrahedra == 0
    assert result.betti(0.0) == (1, 1, 0)


@pytest.mark.parametrize(
    ("points", "radii", "match"),
    [
        (np.zeros((4, 2)), None, r"shape \(n, 3\)"),
        (np.zeros((0, 3)), None, "at least one point"),
        (np.ones((4, 3)), np.ones(3), r"radii must have shape \(4,\)"),
        (np.array([[0, 0, np.nan], [1, 0, 0]]), None, "NonFiniteInput"),
        (np.eye(3), np.array([1.0, -2.0, 1.0]), "InvalidInput"),
    ],
)
def test_invalid_input_raises_value_error(points, radii, match) -> None:
    with pytest.raises(ValueError, match=match):
        pyztopo.alpha_persistence(points, radii)


def test_invalid_probe_and_threshold() -> None:
    with pytest.raises(ValueError, match="InvalidProbe"):
        pyztopo.alpha_persistence(ring(), probe=math.inf)
    with pytest.raises(ValueError, match="NaN"):
        pyztopo.alpha_persistence(ring(), min_persistence=math.nan)


# ----- Coefficient fields -----


@pytest.mark.parametrize("path", [TRP_CAGE, *REAL_STRUCTURES], ids=lambda p: p.name)
def test_coefficient_fields_agree_on_proteins(path: Path) -> None:
    """Subcomplexes of a triangulation of R^3 have no torsion, so every
    field gives the Z/2 diagram, simplices included."""
    if not path.exists():
        pytest.skip(f"{path} not available")
    points, radii, _ = pyztopo.read_structure(path)
    z2 = pyztopo.alpha_persistence(points, radii, full=True)
    for p in (3, 5, 32749):
        zp = pyztopo.alpha_persistence(points, radii, full=True, coefficient=p)
        np.testing.assert_array_equal(zp.pairs, z2.pairs)
        assert (zp.n_edges, zp.n_triangles, zp.n_tetrahedra) == (
            z2.n_edges,
            z2.n_triangles,
            z2.n_tetrahedra,
        )


def test_invalid_coefficient() -> None:
    assert pyztopo.max_coefficient() == 32768
    for bad in (0, 1, 4, 15, 32768, 32771, 65537, -3, 2**40, True):
        with pytest.raises(ValueError, match="coefficient"):
            pyztopo.alpha_persistence(ring(), coefficient=bad)


# ----- Hodge Laplacians -----


def test_laplacian_of_a_ring() -> None:
    points = ring(12)
    radii = np.full(12, 1.5)
    below, at_zero, above = pyztopo.laplacian_summary(points, radii, [-10.0, 0.0, 100.0])
    assert all(s.size == 0 and s.zeros == 0 for s in below)
    pairs = pyztopo.alpha_persistence(points, radii)
    for level, summaries in ((0.0, at_zero), (100.0, above)):
        assert tuple(s.zeros for s in summaries) == pyztopo.betti_numbers(pairs, level)
        for s in summaries:
            assert s.dense
            assert s.zeros + s.nonzero == s.size
            if s.nonzero:
                assert 0 < s.min <= s.median <= s.max
                assert s.sum_squares == pytest.approx(s.nonzero * (s.std**2 + s.mean**2))
    # L0 is the graph Laplacian: its trace is twice the number of edges,
    # the size of L1.
    l0, l1, _ = at_zero
    assert l0.mean * l0.nonzero == pytest.approx(2 * l1.size)
    # A scalar level works too.
    assert pyztopo.laplacian_summary(points, radii, 0.0) == [at_zero]
    assert pyztopo.laplacian_summary(points, radii, []) == []


def test_laplacian_above_the_dense_limit(rng: np.random.Generator) -> None:
    points = rng.uniform(0, 20, size=(1000, 3))
    radii = rng.uniform(1.0, 2.0, size=1000)
    level = 4.0
    (l0, l1, l2) = pyztopo.laplacian_summary(points, radii, level)[0]
    assert l0.dense
    assert not l1.dense and l1.size > 4000
    pairs = pyztopo.alpha_persistence(points, radii)
    assert (l0.zeros, l1.zeros, l2.zeros) == pyztopo.betti_numbers(pairs, level)
    for s in (l1, l2):
        assert s.zeros + s.nonzero == s.size
        if not s.dense:
            assert math.isnan(s.median)
            assert s.max > 0 and s.mean > 0


def test_laplacian_errors() -> None:
    with pytest.raises(ValueError, match="InvalidLevels"):
        pyztopo.laplacian_summary(ring(), None, [0.0, math.nan])
    with pytest.raises(ValueError, match="InvalidInput"):
        pyztopo.laplacian_summary(np.eye(3), np.array([1.0, -2.0, 1.0]), 0.0)
    with pytest.raises(ValueError, match="1-d"):
        pyztopo.laplacian_summary(ring(), None, np.zeros((2, 2)))


# ----- Equality with the CLI -----


def assert_same_as_cli(cli: Path, path: Path, *cli_args: str, **kwargs: float | bool) -> int:
    """Pairs and birth/death atoms of the Python API equal the CLI's rows."""
    probe = float(kwargs.pop("probe", 0.0))
    min_persistence = float(kwargs.pop("min_persistence", 0.0))
    points, radii, atoms = pyztopo.read_structure(path, **kwargs)  # ty: ignore[invalid-argument-type]
    result = pyztopo.alpha_persistence(
        points, radii, probe=probe, min_persistence=min_persistence, full=True
    )
    args = [*cli_args, "--probe", str(probe), "--min-persistence", str(min_persistence)]
    rows = run_cli(cli, *args, path)
    assert len(rows) == len(result)

    labels = atoms.labels()

    def atoms_of(vertices: list[int]) -> str:
        return ",".join(labels[v] for v in vertices if v >= 0) or "-"

    for row, pair, bv, dv in zip(
        rows,
        result.pairs.tolist(),
        result.birth_vertices.tolist(),
        result.death_vertices.tolist(),
        strict=True,
    ):
        assert int(row[0]) == int(pair[0])
        assert parse_float(row[1]) == pytest.approx(pair[1], abs=1e-9)
        assert parse_float(row[2]) == pytest.approx(pair[2], abs=1e-9)
        assert row[6] == atoms_of(bv)
        assert row[7] == atoms_of(dv)
    return len(rows)


@pytest.mark.cli
def test_trp_cage_matches_cli(cli: Path) -> None:
    n = assert_same_as_cli(cli, TRP_CAGE)
    assert n == 225


@pytest.mark.cli
def test_trp_cage_with_hydrogens_probe_and_threshold_matches_cli(cli: Path) -> None:
    assert_same_as_cli(
        cli, TRP_CAGE, "--hydrogens", hydrogens=True, probe=1.4, min_persistence=0.05
    )


@pytest.mark.cli
@pytest.mark.parametrize("path", REAL_STRUCTURES, ids=lambda p: p.name)
def test_real_structure_matches_cli(cli: Path, path: Path) -> None:
    if not path.exists():
        pytest.skip(f"{path} not available")
    assert assert_same_as_cli(cli, path) > 100


@pytest.mark.cli
def test_coefficient_matches_cli(cli: Path) -> None:
    points, radii, _ = pyztopo.read_structure(TRP_CAGE)
    pairs = pyztopo.alpha_persistence(points, radii, coefficient=3)
    rows = run_cli(cli, "--coeff", "3", TRP_CAGE)
    assert len(rows) == len(pairs)
    for row, pair in zip(rows, pairs.tolist(), strict=True):
        assert int(row[0]) == int(pair[0])
        assert parse_float(row[1]) == pytest.approx(pair[1], abs=1e-9)
        assert parse_float(row[2]) == pytest.approx(pair[2], abs=1e-9)


@pytest.mark.cli
def test_laplacian_matches_cli(cli: Path) -> None:
    points, radii, _ = pyztopo.read_structure(TRP_CAGE)
    levels = np.linspace(-2.0, 4.0, 4)
    summaries = pyztopo.laplacian_summary(points, radii, levels)
    rows = run_cli(cli, "--laplacian", "-2:4:4", TRP_CAGE)
    assert len(rows) == 3 * len(levels)
    for row in rows:
        level = float(row[0])
        i = int(np.argmin(np.abs(levels - level)))
        s = summaries[i][int(row[2])]
        assert (int(row[3]), int(row[4]), int(row[5])) == (s.size, s.zeros, s.nonzero)
        values = [s.min, s.max, s.mean, s.std, s.median, s.sum_squares]
        for text, value in zip(row[6:], values, strict=True):
            if text == "-":
                assert math.isnan(value)
            else:
                assert float(text) == pytest.approx(value, abs=1e-9)


@pytest.mark.cli
def test_summary_counts_match_cli(cli: Path) -> None:
    import subprocess

    points, radii, _ = pyztopo.read_structure(TRP_CAGE)
    result = pyztopo.alpha_persistence(points, radii, full=True)
    log = subprocess.run(
        [str(cli), str(TRP_CAGE)], check=True, capture_output=True, text=True
    ).stderr
    expected = (
        f"complex: {result.n_vertices} vertices, {result.n_edges} edges, "
        f"{result.n_triangles} triangles, {result.n_tetrahedra} tetrahedra"
    )
    assert expected in log
    b = result.betti(0.0)
    assert f"b0={b[0]} b1={b[1]} b2={b[2]}" in log
