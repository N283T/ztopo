"""read_structure: parsing options, formats and errors."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest
from conftest import REAL_STRUCTURES, TRP_CAGE

import pyztopo

PDB_TEXT = """\
MODEL        1
ATOM      1  N   GLY A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  GLY A   1       1.450   0.000   0.000  1.00  0.00           C
ATOM      3  H   GLY A   1      -0.500   0.800   0.000  1.00  0.00           H
ATOM      4  CB AALA A   2       3.000   0.000   0.000  0.40  0.00           C
ATOM      5  CB BALA A   2       3.100   0.100   0.000  0.60  0.00           C
HETATM    6 FE   HEM B 201       4.000   4.000   4.000  1.00  0.00          FE
HETATM    7  O   HOH A 301       5.000   5.000   5.000  1.00  0.00           O
HETATM    8  XX  UNK A 401       6.000   6.000   6.000  1.00  0.00          QQ
ENDMDL
MODEL        2
ATOM      1  N   GLY A   1       9.000   0.000   0.000  1.00  0.00           N
ENDMDL
END
"""


@pytest.fixture()
def pdb_file(tmp_path: Path) -> Path:
    path = tmp_path / "small.pdb"
    path.write_text(PDB_TEXT)
    return path


def test_defaults(pdb_file: Path) -> None:
    points, radii, atoms = pyztopo.read_structure(pdb_file)
    assert len(atoms) == 5  # no hydrogen, one altloc, no water
    assert atoms.n_records == 8
    assert atoms.name.tolist() == ["N", "CA", "CB", "FE", "XX"]
    assert atoms.element.tolist() == ["N", "C", "C", "FE", "X"]
    assert atoms.altloc.tolist() == ["", "", "A", "", ""]
    assert atoms.chain.tolist() == ["A", "A", "A", "B", "A"]
    assert atoms.resseq.tolist() == [1, 1, 2, 201, 401]
    assert atoms.is_hetatm.tolist() == [False, False, False, True, True]
    assert atoms.serial.tolist() == [1, 2, 4, 6, 8]
    assert atoms.index.tolist() == [0, 1, 3, 5, 7]
    assert atoms.radius_known.tolist() == [True, True, True, True, False]
    np.testing.assert_allclose(radii, [1.55, 1.70, 1.70, 1.26, 1.80])
    np.testing.assert_allclose(points[1], [1.45, 0.0, 0.0])
    assert points.dtype == np.float64 and points.flags.c_contiguous


def test_options(pdb_file: Path) -> None:
    def names(**kwargs) -> list[str]:
        return pyztopo.read_structure(pdb_file, **kwargs).atoms.name.tolist()

    assert names(hydrogens=True) == ["N", "CA", "H", "CB", "FE", "XX"]
    assert names(water=True) == ["N", "CA", "CB", "FE", "O", "XX"]
    assert names(hetatm=False) == ["N", "CA", "CB"]
    # Waters written as HETATM need both.
    assert names(hetatm=False, water=True) == ["N", "CA", "CB"]
    assert names(altloc="all") == ["N", "CA", "CB", "CB", "FE", "XX"]
    occupancy = pyztopo.read_structure(pdb_file, altloc="occupancy").atoms
    assert occupancy.altloc.tolist()[2] == "B"
    second = pyztopo.read_structure(pdb_file, model=2)
    assert second.points.tolist() == [[9.0, 0.0, 0.0]]


def test_gzip_and_mmcif_match_pdb(tmp_path: Path) -> None:
    gz = tmp_path / "trp.pdb.gz"
    gz.write_bytes(gzip.compress(TRP_CAGE.read_bytes()))
    a = pyztopo.read_structure(TRP_CAGE)
    b = pyztopo.read_structure(gz)
    np.testing.assert_array_equal(a.points, b.points)
    assert a.atoms.labels() == b.atoms.labels()


def test_real_mmcif_with_models() -> None:
    path = REAL_STRUCTURES[0].parent.parent / "l2" / "1l2y.cif.gz"
    if not path.exists():
        pytest.skip(f"{path} not available")
    heavy = pyztopo.read_structure(path)
    with_h = pyztopo.read_structure(path, hydrogens=True)
    model2 = pyztopo.read_structure(path, model=2, hydrogens=True)
    assert len(heavy.atoms) < len(with_h.atoms) == len(model2.atoms)
    assert not np.array_equal(with_h.points, model2.points)
    # The test file is model 1, residues 1-10, of the same entry.
    sub = pyztopo.read_structure(TRP_CAGE, hydrogens=True)
    n = len(sub.atoms)
    np.testing.assert_allclose(with_h.points[:n], sub.points)
    assert with_h.atoms.name[:n].tolist() == sub.atoms.name.tolist()


def test_errors(tmp_path: Path, pdb_file: Path) -> None:
    with pytest.raises(FileNotFoundError):
        pyztopo.read_structure(tmp_path / "missing.pdb")
    with pytest.raises(pyztopo.ZtopoParseError, match="ModelNotFound"):
        pyztopo.read_structure(pdb_file, model=3)
    empty = tmp_path / "empty.pdb"
    empty.write_text("END\n")
    with pytest.raises(pyztopo.ZtopoParseError, match="NoAtoms") as info:
        pyztopo.read_structure(empty)
    assert info.value.reason == "NoAtoms"
    bad_gz = tmp_path / "bad.pdb.gz"
    bad_gz.write_bytes(gzip.compress(PDB_TEXT.encode())[:-6])
    with pytest.raises(pyztopo.ZtopoParseError):
        pyztopo.read_structure(bad_gz)
    cif = tmp_path / "bad.cif"
    cif.write_text("data_x\n_cell.length_a 1.0\n")
    with pytest.raises(pyztopo.ZtopoParseError, match="MissingAtomSite"):
        pyztopo.read_structure(cif)
    with pytest.raises(ValueError, match="altloc"):
        pyztopo.read_structure(pdb_file, altloc="best")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="model"):
        pyztopo.read_structure(pdb_file, model=0)


def test_feeds_alpha_persistence() -> None:
    pairs = pyztopo.alpha_persistence(*pyztopo.read_structure(TRP_CAGE)[:2])
    assert pairs.shape == (225, 3)
