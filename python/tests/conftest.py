"""Shared fixtures for the pyztopo tests."""

from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

DATA_DIR = Path(__file__).parent / "data"
REPO_ROOT = Path(__file__).resolve().parents[2]
PDB_ROOT = Path.home() / "pdb"

#: Trp-cage (PDB 1L2Y), model 1, residues 1-10, with hydrogens: 176 atoms,
#: 88 of them heavy.
TRP_CAGE = DATA_DIR / "1l2y_res1-10.pdb"

#: Real structures from the local mirror, used when present.
REAL_STRUCTURES = [
    PDB_ROOT / "data" / "structures" / "divided" / "mmCIF" / "cr" / "1crn.cif.gz",
    PDB_ROOT / "afdb" / "UP000000625_83333_ECOLI_v6" / "pdb" / "AF-A0A385XJ53-F1-model_v6.pdb",
]


def cli_path() -> Path | None:
    """The ztopo CLI built from this checkout (or $ZTOPO_CLI), if present."""
    env = os.environ.get("ZTOPO_CLI")
    path = Path(env) if env else REPO_ROOT / "zig-out" / "bin" / "ztopo"
    return path if path.exists() else None


@pytest.fixture()
def cli() -> Path:
    path = cli_path()
    if path is None:
        pytest.skip("ztopo CLI not built (run 'zig build' in the repository root)")
    return path


def run_cli(cli: Path, *args: str | os.PathLike[str]) -> list[list[str]]:
    """Run the CLI quietly with 10 decimals and return the TSV rows after the header."""
    out = subprocess.run(
        [str(cli), "--quiet", "--precision", "10", *map(str, args)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    lines = out.strip("\n").split("\n")
    return [line.split("\t") for line in lines[1:] if line]


def parse_float(text: str) -> float:
    return math.inf if text == "inf" else float(text)


def ring(n: int = 12, radius: float = 5.0, wobble: float = 0.1) -> np.ndarray:
    """Points on a circle, alternately nudged off the plane."""
    t = 2 * np.pi * np.arange(n) / n
    z = np.where(np.arange(n) % 2 == 0, wobble, -wobble)
    return np.column_stack([radius * np.cos(t), radius * np.sin(t), z])


def sphere(n: int = 120, radius: float = 6.0) -> np.ndarray:
    """Fibonacci points on a sphere."""
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    rho = np.sqrt(1 - z * z)
    th = np.pi * (3 - np.sqrt(5)) * np.arange(n)
    return radius * np.column_stack([rho * np.cos(th), rho * np.sin(th), z])


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(2026)
