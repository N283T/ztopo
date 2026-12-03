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
    #: Simplices in the whole filtration, by dimension. The edge, triangle
    #: and tetrahedron counts are None when the complex was never stored
    #: (:func:`rips_persistence` with ``coefficient=2``).
    n_vertices: int
    n_edges: int | None
    n_triangles: int | None
    n_tetrahedra: int | None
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
    known = bool(summary.counts_known)
    return PersistenceResult(
        pairs=np.ascontiguousarray(pairs),
        birth_vertices=_vertices(birth_v[keep]),
        death_vertices=_vertices(death_v[keep]),
        n_vertices=int(summary.n_vertices),
        n_edges=int(summary.n_edges) if known else None,
        n_triangles=int(summary.n_triangles) if known else None,
        n_tetrahedra=int(summary.n_tetrahedra) if known else None,
        redundant=redundant.astype(np.int64),
        triangulation_ok=bool(summary.regular),
    )


def _check_threshold(min_persistence: float) -> float:
    value = float(min_persistence)
    if math.isnan(value):
        msg = "min_persistence must not be NaN"
        raise ValueError(msg)
    return value


def max_coefficient() -> int:
    """Exclusive upper bound of the primes accepted as ``coefficient``."""
    return int(get_lib().ztopo_max_coefficient())


def _check_coefficient(coefficient: int) -> int:
    """An int in the C API's range; the library checks that it is a prime
    below :func:`max_coefficient`."""
    if isinstance(coefficient, bool) or int(coefficient) != coefficient:
        msg = f"coefficient must be an integer, got {coefficient!r}"
        raise ValueError(msg)
    value = int(coefficient)
    if not 0 <= value < 2**32:
        msg = f"coefficient must be a prime below {max_coefficient()}, got {value}"
        raise ValueError(msg)
    return value


@overload
def alpha_persistence(
    points: ArrayLike,
    radii: ArrayLike | None = ...,
    *,
    probe: float = ...,
    min_persistence: float = ...,
    coefficient: int = ...,
    full: Literal[False] = ...,
) -> NDArray[np.float64]: ...


@overload
def alpha_persistence(
    points: ArrayLike,
    radii: ArrayLike | None = ...,
    *,
    probe: float = ...,
    min_persistence: float = ...,
    coefficient: int = ...,
    full: Literal[True],
) -> PersistenceResult: ...


def alpha_persistence(
    points: ArrayLike,
    radii: ArrayLike | None = None,
    *,
    probe: float = 0.0,
    min_persistence: float = 0.0,
    coefficient: int = 2,
    full: bool = False,
) -> NDArray[np.float64] | PersistenceResult:
    """Persistent homology (Z/2 or Z/p) of the weighted alpha complex of balls.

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
        coefficient: Coefficient field Z/p, a prime below
            :func:`max_coefficient` (the CLI's ``--coeff``); a ``ValueError``
            otherwise. A subcomplex of a triangulation of R^3 has no torsion,
            so the diagram is the same for every prime; other fields are
            there to check that.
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
    field = _check_coefficient(coefficient)

    ffi = get_ffi()
    lib = get_lib()
    out = ffi.new("void**")
    check(
        lib.ztopo_alpha(ptr("double*", xyz), ptr("double*", r), n, float(probe), field, out),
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
    coefficient: int = ...,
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
    coefficient: int = ...,
    max_simplices: int | None = ...,
    full: Literal[True],
) -> PersistenceResult: ...


def rips_persistence(
    points: ArrayLike,
    max_edge_length: float,
    max_dim: int = 2,
    *,
    min_persistence: float = 0.0,
    coefficient: int = 2,
    max_simplices: int | None = None,
    full: bool = False,
) -> NDArray[np.float64] | PersistenceResult:
    """Persistent homology (Z/2 or Z/p) of the Vietoris-Rips complex of the points.

    A simplex enters at its longest edge (plain Euclidean length, not squared),
    as in Ripser and GUDHI's ``RipsComplex``. Edges longer than
    ``max_edge_length`` (``math.inf`` for no limit) and simplices of dimension
    above ``max_dim`` are left out. Only homology dimensions below ``max_dim``
    are meaningful and returned: ``max_dim=2`` gives H0 and H1, ``max_dim=3``
    also H2. Classes still alive at ``max_edge_length`` are reported as
    essential (``death = inf``). Pairs with ``death == birth`` are never
    returned, whatever ``min_persistence`` is.

    With ``coefficient=2`` (the default) the pairs are computed Ripser-style
    without storing the complex, which is much faster and leaner; the
    simplex counts of a ``full=True`` result are then None (only
    ``n_vertices`` is known). Other coefficients build the complex. Both
    give the same pairs over Z/2; birth and death simplices may differ among
    simplices of equal value.

    Args:
        points: (n, 3) points.
        max_edge_length: Longest edge in the complex.
        max_dim: Largest simplex dimension, 1..3.
        min_persistence: Keep only pairs with ``death - birth > min_persistence``.
        coefficient: Coefficient field Z/p, a prime below
            :func:`max_coefficient` (the CLI's ``--coeff``); a ``ValueError``
            otherwise.
        max_simplices: Memory cap; exceeding it raises
            :class:`ZtopoTooLargeError`. With ``coefficient=2`` it caps the
            stored edges and, separately, the stored columns of one
            dimension (library default 50 million); otherwise the number of
            simplices in the complex (library default 10 million). None
            selects the default.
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
    field = _check_coefficient(coefficient)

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
            field,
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


@dataclass(frozen=True)
class LaplacianSummary:
    """Spectrum summary of the Hodge Laplacian ``L_k`` at one level."""

    #: Number of k-simplices in the complex at the level (the size of ``L_k``).
    size: int
    #: Zero eigenvalues: the Betti number ``b_k`` at the level.
    zeros: int
    #: Non-zero eigenvalues; the statistics below describe them and are 0
    #: when there are none.
    nonzero: int
    #: True if the whole spectrum was computed. False when ``L_k`` was too
    #: large for the dense solver and the summary came from the sparse
    #: method, which leaves the statistics it does not compute as NaN.
    dense: bool
    min: float
    max: float
    mean: float
    #: Population standard deviation.
    std: float
    median: float
    sum_squares: float


def laplacian_summary(
    points: ArrayLike,
    radii: ArrayLike | None,
    levels: float | ArrayLike,
    *,
    probe: float = 0.0,
) -> list[tuple[LaplacianSummary, LaplacianSummary, LaplacianSummary]]:
    """Spectrum summaries of the Hodge Laplacians ``L_0``, ``L_1`` and ``L_2``
    (real coefficients) of the weighted alpha complex of
    :func:`alpha_persistence` at each alpha value in ``levels``.

    ``L_k = B_k^T B_k + B_{k+1} B_{k+1}^T`` on the k-simplices with value
    ``<= level``; its kernel dimension is the Betti number ``b_k``. As with
    the CLI's ``--laplacian``, the spectrum is computed densely up to a few
    thousand k-simplices; above that ``min``/``median`` may be NaN (see
    :class:`LaplacianSummary`). Meant for C-alpha complexes and local
    neighbourhoods rather than all-atom proteins at high levels.

    Returns:
        One ``(L_0, L_1, L_2)`` tuple per level.
    """
    xyz = as_points(points)
    n = xyz.shape[0]
    if n == 0:
        msg = "points must contain at least one point"
        raise ValueError(msg)
    r = None if radii is None else as_vector(radii, n, "radii")
    lv = np.ascontiguousarray(np.atleast_1d(np.asarray(levels, dtype=np.float64)))
    if lv.ndim != 1:
        msg = f"levels must be a number or a 1-d array, got shape {lv.shape}"
        raise ValueError(msg)
    m = lv.shape[0]
    ffi = get_ffi()
    out = ffi.new("ZtopoLaplacianSummary[]", max(3 * m, 1))
    check(
        get_lib().ztopo_alpha_laplacian(
            ptr("double*", xyz), ptr("double*", r), n, float(probe), ptr("double*", lv), m, out
        ),
        "laplacian_summary",
    )
    summaries = [
        LaplacianSummary(
            size=int(s.size),
            zeros=int(s.zeros),
            nonzero=int(s.nonzero),
            dense=bool(s.dense),
            min=float(s.min),
            max=float(s.max),
            mean=float(s.mean),
            std=float(s.std),
            median=float(s.median),
            sum_squares=float(s.sum_squares),
        )
        for s in out[0 : 3 * m]
    ]
    return [(summaries[3 * i], summaries[3 * i + 1], summaries[3 * i + 2]) for i in range(m)]
