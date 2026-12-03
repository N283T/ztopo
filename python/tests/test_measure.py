"""Union-of-balls volume and area."""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import TRP_CAGE

import pyztopo


def test_one_ball() -> None:
    m = pyztopo.union_of_balls([[1.0, 2.0, 3.0]], [2.0])
    assert m.volume == pytest.approx(4 / 3 * math.pi * 8)
    assert m.area == pytest.approx(4 * math.pi * 4)


def test_two_overlapping_balls() -> None:
    # Two unit balls at distance d: each loses a cap of height h = 1 - d/2.
    d = 1.2
    h = 1 - d / 2
    m = pyztopo.union_of_balls([[0, 0, 0], [d, 0, 0]], [1.0, 1.0], probe=0.0)
    cap_volume = math.pi * h * h * (3 - h) / 3
    assert m.volume == pytest.approx(2 * (4 / 3 * math.pi - cap_volume))
    assert m.area == pytest.approx(2 * (4 * math.pi - 2 * math.pi * h))
    np.testing.assert_allclose(m.atom_area, m.area / 2)


def test_contributions_sum_to_totals(rng: np.random.Generator) -> None:
    points = rng.uniform(0, 10, size=(120, 3))
    radii = rng.uniform(1.0, 2.0, size=120)
    m = pyztopo.union_of_balls(points, radii, probe=0.5)
    assert m.atom_area.sum() == pytest.approx(m.area)
    assert m.atom_volume.sum() == pytest.approx(m.volume)


def test_errors() -> None:
    with pytest.raises(ValueError, match="InvalidInput"):
        pyztopo.union_of_balls([[0, 0, 0]], [-1.0])
    with pytest.raises(ValueError, match="radii"):
        pyztopo.union_of_balls([[0, 0, 0]], [1.0, 2.0])


@pytest.mark.cli
def test_matches_cli(cli: Path) -> None:
    log = subprocess.run(
        [str(cli), "--measure", "--probe", "1.4", str(TRP_CAGE)],
        check=True,
        capture_output=True,
        text=True,
    ).stderr
    match = re.search(r"volume=([\d.]+) A\^3 area=([\d.]+)", log)
    assert match is not None
    points, radii, _ = pyztopo.read_structure(TRP_CAGE)
    m = pyztopo.union_of_balls(points, radii, probe=1.4)
    assert m.volume == pytest.approx(float(match[1]), abs=1e-3)
    assert m.area == pytest.approx(float(match[2]), abs=1e-3)
