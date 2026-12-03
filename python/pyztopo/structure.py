"""Reading PDB and mmCIF structures with ztopo's own parser."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np

from pyztopo._ffi import get_ffi, get_lib
from pyztopo._helpers import check, ptr

if TYPE_CHECKING:
    from numpy.typing import NDArray

_ALTLOC = {"first": 0, "occupancy": 1, "all": 2}


@dataclass(frozen=True)
class AtomInfo:
    """Per-atom annotations, parallel to the points of a :class:`Structure`.

    String fields are stripped of padding (``altloc`` and ``icode`` are ``""``
    when blank).
    """

    #: Uppercase element symbol ("C", "FE"; "X" when it cannot be determined).
    element: NDArray[np.str_]
    #: Atom name.
    name: NDArray[np.str_]
    #: Residue name (at most four characters).
    resname: NDArray[np.str_]
    #: Chain ID (auth asym ID for mmCIF, at most four characters).
    chain: NDArray[np.str_]
    resseq: NDArray[np.int32]
    icode: NDArray[np.str_]
    altloc: NDArray[np.str_]
    is_hetatm: NDArray[np.bool_]
    serial: NDArray[np.uint32]
    #: 0-based ordinal of the atom record within its model, counted before
    #: any filter (its index in a trajectory frame of the same topology).
    index: NDArray[np.uint32]
    #: False where the element is not in the radius table and the default
    #: radius (1.8 A) was used.
    radius_known: NDArray[np.bool_]
    #: Atom records in the selected model before filtering.
    n_records: int

    def __len__(self) -> int:
        return int(self.element.shape[0])

    def labels(self) -> list[str]:
        """``chain:RESseq:name`` labels, as the CLI writes atoms."""
        return [
            f"{c}:{r}{s}:{n}"
            for c, r, s, n in zip(self.chain, self.resname, self.resseq, self.name, strict=True)
        ]


class Structure(NamedTuple):
    """Atoms of a structure: ``points, radii, atoms = read_structure(path)``."""

    #: (n, 3) float64 coordinates in Angstrom.
    points: NDArray[np.float64]
    #: (n,) float64 van der Waals radii by element.
    radii: NDArray[np.float64]
    atoms: AtomInfo


def _strings(raw: NDArray[np.uint8], width: int) -> NDArray[np.str_]:
    """Decode fixed-width space-padded ASCII fields into stripped strings."""
    n = raw.shape[0] // width if width else 0
    fields = raw.reshape(n, width).view(f"S{width}").reshape(n)
    return np.char.strip(np.char.decode(fields, "ascii", "replace"))


def read_structure(
    path: str | os.PathLike[str],
    *,
    hydrogens: bool = False,
    hetatm: bool = True,
    water: bool = False,
    model: int = 1,
    altloc: Literal["first", "occupancy", "all"] = "first",
) -> Structure:
    """Read the atoms of a PDB or mmCIF file (optionally gzip-compressed).

    The format comes from the file name (``.pdb``, ``.ent``, ``.cif``,
    ``.mmcif``, each optionally ``.gz``) or else from the content. Radii are
    ztopo's van der Waals radii by element, so
    ``alpha_persistence(*read_structure(path)[:2])`` reproduces the CLI's
    default analysis.

    Args:
        path: Structure file.
        hydrogens: Keep hydrogen (H, D, T) atoms.
        hetatm: Keep HETATM records.
        water: Keep waters (HOH, DOD, WAT, H2O, TIP, TIP3). Waters written
            as HETATM records are only kept when ``hetatm`` is also True.
        model: 1-based ordinal of the model in the file.
        altloc: Alternate locations to keep: the first, the highest occupancy,
            or all.

    Raises:
        FileNotFoundError: The file does not exist.
        ZtopoParseError: The file cannot be parsed, the model does not exist,
            or no atom passes the filters.
    """
    if altloc not in _ALTLOC:
        msg = f"altloc must be one of {sorted(_ALTLOC)}, got {altloc!r}"
        raise ValueError(msg)
    if model < 1:
        msg = f"model must be >= 1, got {model}"
        raise ValueError(msg)
    file = Path(path)
    data = file.read_bytes()

    ffi = get_ffi()
    lib = get_lib()
    buf = ffi.from_buffer("uint8_t[]", data)
    out = ffi.new("void**")
    operation = f"read_structure({str(file)!r})"
    check(
        lib.ztopo_parse_structure(
            buf,
            len(data),
            file.name.encode("utf-8"),
            int(model),
            int(hydrogens),
            int(hetatm),
            int(water),
            _ALTLOC[altloc],
            out,
        ),
        operation,
    )
    handle = out[0]
    try:
        n_atoms = ffi.new("size_t*")
        n_records = ffi.new("size_t*")
        check(lib.ztopo_structure_size(handle, n_atoms, n_records), operation)
        n = int(n_atoms[0])
        xyz = np.empty((n, 3), dtype=np.float64)
        radii = np.empty(n, dtype=np.float64)
        known = np.empty(n, dtype=np.uint8)
        element = np.empty(2 * n, dtype=np.uint8)
        name = np.empty(4 * n, dtype=np.uint8)
        resname = np.empty(4 * n, dtype=np.uint8)
        chain = np.empty(4 * n, dtype=np.uint8)
        resseq = np.empty(n, dtype=np.int32)
        icode = np.empty(n, dtype=np.uint8)
        alt = np.empty(n, dtype=np.uint8)
        het = np.empty(n, dtype=np.uint8)
        serial = np.empty(n, dtype=np.uint32)
        index = np.empty(n, dtype=np.uint32)
        check(
            lib.ztopo_structure_atoms(
                handle,
                ptr("double*", xyz),
                ptr("double*", radii),
                ptr("uint8_t*", known),
                ptr("char*", element),
                ptr("char*", name),
                ptr("char*", resname),
                ptr("char*", chain),
                ptr("int32_t*", resseq),
                ptr("char*", icode),
                ptr("char*", alt),
                ptr("uint8_t*", het),
                ptr("uint32_t*", serial),
                ptr("uint32_t*", index),
            ),
            operation,
        )
        records = int(n_records[0])
    finally:
        lib.ztopo_structure_free(handle)

    atoms = AtomInfo(
        element=_strings(element, 2),
        name=_strings(name, 4),
        resname=_strings(resname, 4),
        chain=_strings(chain, 4),
        resseq=resseq,
        icode=_strings(icode, 1),
        altloc=_strings(alt, 1),
        is_hetatm=het.astype(bool),
        serial=serial,
        index=index,
        radius_known=known.astype(bool),
        n_records=records,
    )
    return Structure(points=xyz, radii=radii, atoms=atoms)
