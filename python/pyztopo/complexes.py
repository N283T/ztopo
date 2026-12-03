"""Alpha and Vietoris-Rips persistence, and union-of-balls measures."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from pyztopo._ffi import get_ffi, get_lib
from pyztopo._helpers import as_points, as_vector, check, ptr

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

_NO_VERTEX = 0xFFFFFFFF


@dataclass(frozen=True)
class PersistenceResult:
    """Persistence pairs of a filtration with the simplices that create and
    destroy every class.

    Pairs are sorted by dimension, then birth, then death.
    """

    #: (m, 3) float64 rows ``(dim, birth, death)``; ``death`` is ``inf`` for
    #: essential classes.
    pairs: NDArray[np.float64]
    #: (m, 4) int64 vertex (point) indices of the simplex that creates each
    #: class, ascending and padded with -1 (a vertex for H0, an edge for H1,
    #: a triangle for H2).
    birth_vertices: NDArray[np.int64]
    #: (m, 4) int64 vertex indices of the simplex that destroys each class,
    #: padded with -1; all -1 for essential classes.
    death_vertices: NDArray[np.int64]
    #: Simplices in the whole filtration, by dimension.
    n_vertices: int
    n_edges: int
    n_triangles: int
    n_tetrahedra: int
    #: Indices of input points that are not vertices of the regular
    #: triangulation (buried balls). Always empty for Rips complexes.
    redundant: NDArray[np.int64]
    #: Whether the regular triangulation passed its local regularity check
    #: (always True for Rips complexes).
    triangulation_ok: bool

    def __len__(self) -> int:
        return int(self.pairs.shape[0])

    @property
    def dims(self) -> NDArray[np.int64]:
        """Homology dimension of every pair."""
        return self.pairs[:, 0].astype(np.int64)

    @property
    def persistence(self) -> NDArray[np.float64]:
        """``death - birth`` of every pair (``inf`` for essential classes)."""
        return self.pairs[:, 2] - self.pairs[:, 1]

    def diagram(self, dim: int) -> NDArray[np.float64]:
        """(k, 2) array of ``(birth, death)`` for the pairs of dimension ``dim``."""
        return self.pairs[self.pairs[:, 0] == dim, 1:3]

    def betti(self, level: float) -> tuple[int, int, int]:
        """Betti numbers (b0, b1, b2) of the complex at filtration value ``level``."""
        return betti_numbers(self.pairs, level)


def betti_numbers(pairs: ArrayLike, level: float) -> tuple[int, int, int]:
    """Betti numbers (b0, b1, b2) at ``level`` from ``(dim, birth, death)`` rows:
    the classes with ``birth <= level < death``."""
    arr = np.asarray(pairs, dtype=np.float64).reshape(-1, 3)
    alive = (arr[:, 1] <= level) & (arr[:, 2] > level)
    counts = [int(np.count_nonzero(alive & (arr[:, 0] == d))) for d in range(3)]
    return counts[0], counts[1], counts[2]


def _vertices(raw: NDArray[np.uint32]) -> NDArray[np.int64]:
    out = raw.astype(np.int64)
    out[raw == _NO_VERTEX] = -1
    return out


def _collect(handle: Any, operation: str, min_persistence: float) -> PersistenceResult:
    """Copy a result handle into numpy arrays. The caller frees the handle."""
    ffi = get_ffi()
    lib = get_lib()
    summary = ffi.new("ZtopoSummary*")
    check(lib.ztopo_result_summary(handle, summary), operation)
    n = int(summary.n_pairs)
    dims = np.empty(n, dtype=np.uint8)
    births = np.empty(n, dtype=np.float64)
    deaths = np.empty(n, dtype=np.float64)
    birth_v = np.empty((n, 4), dtype=np.uint32)
    death_v = np.empty((n, 4), dtype=np.uint32)
    check(
        lib.ztopo_result_pairs(
            handle,
            ptr("uint8_t*", dims),
            ptr("double*", births),
            ptr("double*", deaths),
            ptr("uint32_t*", birth_v),
            ptr("uint32_t*", death_v),
        ),
        operation,
    )
    redundant = np.empty(int(summary.n_redundant), dtype=np.uint32)
    check(lib.ztopo_result_redundant(handle, ptr("uint32_t*", redundant)), operation)

    keep = (deaths - births) > min_persistence
    pairs = np.column_stack([dims.astype(np.float64), births, deaths])[keep]
    return PersistenceResult(
        pairs=np.ascontiguousarray(pairs),
        birth_vertices=_vertices(birth_v[keep]),
        death_vertices=_vertices(death_v[keep]),
        n_vertices=int(summary.n_vertices),
        n_edges=int(summary.n_edges),
        n_triangles=int(summary.n_triangles),
        n_tetrahedra=int(summary.n_tetrahedra),
        redundant=redundant.astype(np.int64),
        triangulation_ok=bool(summary.regular),
    )


def _check_threshold(min_persistence: float) -> float:
    value = float(min_persistence)
    if math.isnan(value):
        msg = "min_persistence must not be NaN"
        raise ValueError(msg)
    return value


@overload
def alpha_persistence(
    points: ArrayLike,
    radii: ArrayLike | None = ...,
    *,
    probe: float = ...,
    min_persistence: float = ...,
    full: Literal[False] = ...,
) -> NDArray[np.float64]: ...


@overload
def alpha_persistence(
    points: ArrayLike,
    radii: ArrayLike | None = ...,
    *,
    probe: float = ...,
    min_persistence: float = ...,
    full: Literal[True],
) -> PersistenceResult: ...


def alpha_persistence(
    points: ArrayLike,
    radii: ArrayLike | None = None,
    *,
    probe: float = 0.0,
    min_persistence: float = 0.0,
    full: bool = False,
) -> NDArray[np.float64] | PersistenceResult:
    """Persistent homology (Z/2) of the weighted alpha complex of balls.

    Ball ``i`` is centred at ``points[i]`` with radius ``radii[i] + probe``;
    ``radii=None`` means radius 0 (the ordinary alpha complex of the points).
    Filtration values are alpha in Angstrom^2: at level alpha ball ``i`` has
    squared radius ``(radii[i] + probe)**2 + alpha``, so alpha = 0 is the union
    of the balls and a ball appears at ``-(radii[i] + probe)**2``. This is the
    convention of GUDHI's weighted ``AlphaComplex`` with weights ``r**2``.

    Args:
        points: (n, 3) ball centres.
        radii: (n,) ball radii, or None.
        probe: Added to every radius.
        min_persistence: Keep only pairs with ``death - birth > min_persistence``
            (the CLI's ``--min-persistence``).
        full: Return a :class:`PersistenceResult` with birth and death simplices
            and complex sizes instead of just the pairs.

    Returns:
        (m, 3) array of ``(dim, birth, death)`` rows for dimensions 0..2
        (``death = inf`` for the one essential H0 class), or a
        :class:`PersistenceResult` with ``full=True``.

    A :class:`RuntimeWarning` is issued when the regular triangulation fails
    its local regularity check (results may then contain spurious classes).
    """
    xyz = as_points(points)
    n = xyz.shape[0]
    if n == 0:
        msg = "points must contain at least one point"
        raise ValueError(msg)
    r = None if radii is None else as_vector(radii, n, "radii")
    threshold = _check_threshold(min_persistence)

    ffi = get_ffi()
    lib = get_lib()
    out = ffi.new("void**")
    check(
        lib.ztopo_alpha(ptr("double*", xyz), ptr("double*", r), n, float(probe), out),
        "alpha_persistence",
    )
    try:
        result = _collect(out[0], "alpha_persistence", threshold)
    finally:
        lib.ztopo_result_free(out[0])
    if not result.triangulation_ok:
        warnings.warn(
            "alpha_persistence: the regular triangulation failed its local regularity "
            "check; results may contain spurious classes",
            RuntimeWarning,
            stacklevel=2,
        )
    return result if full else result.pairs


@overload
def rips_persistence(
    points: ArrayLike,
    max_edge_length: float,
    max_dim: int = ...,
    *,
    min_persistence: float = ...,
    max_simplices: int | None = ...,
    full: Literal[False] = ...,
) -> NDArray[np.float64]: ...


@overload
def rips_persistence(
    points: ArrayLike,
    max_edge_length: float,
    max_dim: int = ...,
    *,
    min_persistence: float = ...,
    max_simplices: int | None = ...,
    full: Literal[True],
) -> PersistenceResult: ...


def rips_persistence(
    points: ArrayLike,
    max_edge_length: float,
    max_dim: int = 2,
    *,
    min_persistence: float = 0.0,
    max_simplices: int | None = None,
    full: bool = False,
) -> NDArray[np.float64] | PersistenceResult:
    """Persistent homology (Z/2) of the Vietoris-Rips complex of the points.

    A simplex enters at its longest edge (plain Euclidean length, not squared),
    as in Ripser and GUDHI's ``RipsComplex``. Edges longer than
    ``max_edge_length`` (``math.inf`` for no limit) and simplices of dimension
    above ``max_dim`` are left out. Only homology dimensions below ``max_dim``
    are meaningful and returned: ``max_dim=2`` gives H0 and H1, ``max_dim=3``
    also H2. Classes still alive at ``max_edge_length`` are reported as
    essential (``death = inf``).

    Args:
        points: (n, 3) points.
        max_edge_length: Longest edge in the complex.
        max_dim: Largest simplex dimension, 1..3.
        min_persistence: Keep only pairs with ``death - birth > min_persistence``.
        max_simplices: Cap on the number of simplices (library default, 10
            million, when None); exceeding it raises :class:`ZtopoTooLargeError`.
        full: Return a :class:`PersistenceResult` instead of just the pairs.
    """
    xyz = as_points(points)
    n = xyz.shape[0]
    if n == 0:
        msg = "points must contain at least one point"
        raise ValueError(msg)
    if max_dim not in (1, 2, 3):
        msg = f"max_dim must be 1, 2 or 3, got {max_dim}"
        raise ValueError(msg)
    if max_simplices is not None and max_simplices < 1:
        msg = f"max_simplices must be positive, got {max_simplices}"
        raise ValueError(msg)
    threshold = _check_threshold(min_persistence)

    ffi = get_ffi()
    lib = get_lib()
    out = ffi.new("void**")
    check(
        lib.ztopo_rips(
            ptr("double*", xyz),
            n,
            float(max_edge_length),
            int(max_dim),
            0 if max_simplices is None else int(max_simplices),
            out,
        ),
        "rips_persistence",
    )
    try:
        result = _collect(out[0], "rips_persistence", threshold)
    finally:
        lib.ztopo_result_free(out[0])
    return result if full else result.pairs


@dataclass(frozen=True)
class UnionOfBalls:
    """Volume and boundary area of a union of balls."""

    #: Total volume (Angstrom^3).
    volume: float
    #: Total boundary area (Angstrom^2).
    area: float
    #: (n,) exposed area of every ball; sums to ``area``.
    atom_area: NDArray[np.float64]
    #: (n,) volume of every ball inside its power cell; sums to ``volume``.
    atom_volume: NDArray[np.float64]


def union_of_balls(points: ArrayLike, radii: ArrayLike, *, probe: float = 0.0) -> UnionOfBalls:
    """Exact volume and surface area of the union of balls with radii
    ``radii + probe``, from the dual (alpha = 0) complex.

    With van der Waals radii and a probe of 1.4 A, ``area`` is the
    solvent-accessible surface area.
    """
    xyz = as_points(points)
    n = xyz.shape[0]
    if n == 0:
        msg = "points must contain at least one point"
        raise ValueError(msg)
    r = as_vector(radii, n, "radii")
    ffi = get_ffi()
    lib = get_lib()
    volume = ffi.new("double*")
    area = ffi.new("double*")
    atom_area = np.empty(n, dtype=np.float64)
    atom_volume = np.empty(n, dtype=np.float64)
    check(
        lib.ztopo_union_of_balls(
            ptr("double*", xyz),
            ptr("double*", r),
            n,
            float(probe),
            volume,
            area,
            ptr("double*", atom_area),
            ptr("double*", atom_volume),
        ),
        "union_of_balls",
    )
    return UnionOfBalls(
        volume=float(volume[0]),
        area=float(area[0]),
        atom_area=atom_area,
        atom_volume=atom_volume,
    )
