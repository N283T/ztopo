"""Distances between persistence diagrams and fixed-size vectorisations.

A diagram is an (m, 3) array of ``(dim, birth, death)`` rows (``death = inf``
for essential classes), as returned by :func:`~pyztopo.alpha_persistence`
and :func:`~pyztopo.rips_persistence`, or a
:class:`~pyztopo.PersistenceResult`. The distance functions also take an
(m, 2) array of ``(birth, death)`` rows, read as pairs of dimension ``dim``
(the layout of GUDHI's per-dimension diagrams).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

import numpy as np

from pyztopo._ffi import get_ffi, get_lib
from pyztopo._helpers import check, ptr
from pyztopo.complexes import PersistenceResult

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

Diagram: TypeAlias = "ArrayLike | PersistenceResult"


def max_wasserstein_points() -> int:
    """Largest number of finite off-diagonal points (both diagrams together)
    that :func:`wasserstein` accepts."""
    return int(get_lib().ztopo_max_wasserstein_points())


def _rows(diagram: Diagram, dim: int | None, name: str) -> NDArray[np.float64]:
    """Contiguous (m, 3) float64 rows of a diagram."""
    if isinstance(diagram, PersistenceResult):
        return diagram.pairs
    arr = np.asarray(diagram, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 2 and dim is not None:
        arr = np.column_stack([np.full(arr.shape[0], float(dim)), arr])
    if arr.ndim != 2 or arr.shape[1] != 3:
        expected = "(m, 3) or (m, 2)" if dim is not None else "(m, 3)"
        msg = f"{name} must have shape {expected}, got {arr.shape}"
        raise ValueError(msg)
    return np.ascontiguousarray(arr)


def _check_dim(dim: int) -> int:
    if not 0 <= int(dim) <= 255:
        msg = f"dim must be in 0..255, got {dim}"
        raise ValueError(msg)
    return int(dim)


def bottleneck(a: Diagram, b: Diagram, dim: int) -> float:
    """Exact bottleneck distance between the ``dim`` pairs of two diagrams.

    L-infinity ground metric; any point may be matched to the diagonal.
    Essential classes are matched among themselves by sorted birth, and the
    distance is ``inf`` when their counts differ (as in GUDHI and Hera).
    """
    dim = _check_dim(dim)
    ra = _rows(a, dim, "a")
    rb = _rows(b, dim, "b")
    out = get_ffi().new("double*")
    check(
        get_lib().ztopo_bottleneck(
            ptr("double*", ra), ra.shape[0], ptr("double*", rb), rb.shape[0], dim, out
        ),
        "bottleneck",
    )
    return float(out[0])


def wasserstein(a: Diagram, b: Diagram, dim: int, q: float = 1.0) -> float:
    """Exact q-Wasserstein distance (``q >= 1``) between the ``dim`` pairs of
    two diagrams, with the L-infinity ground metric.

    Solved as a dense assignment problem; raises
    :class:`~pyztopo.ZtopoTooLargeError` when both diagrams together have
    more than :func:`max_wasserstein_points` finite off-diagonal points (use
    :func:`sliced_wasserstein` for those).
    """
    dim = _check_dim(dim)
    if not q >= 1.0:
        msg = f"q must be >= 1, got {q}"
        raise ValueError(msg)
    ra = _rows(a, dim, "a")
    rb = _rows(b, dim, "b")
    out = get_ffi().new("double*")
    check(
        get_lib().ztopo_wasserstein(
            ptr("double*", ra),
            ra.shape[0],
            ptr("double*", rb),
            rb.shape[0],
            dim,
            float(q),
            out,
        ),
        "wasserstein",
    )
    return float(out[0])


def sliced_wasserstein(a: Diagram, b: Diagram, dim: int, directions: int = 64) -> float:
    """Sliced Wasserstein distance (Carriere, Cuturi and Oudot 2017) between
    the ``dim`` pairs of two diagrams, with ``directions`` equally spaced
    directions in [-pi/2, pi/2); GUDHI's ``SlicedWassersteinDistance``.

    Essential classes add the sum of ``|birth - birth'|`` over sorted births.
    """
    dim = _check_dim(dim)
    if directions < 1:
        msg = f"directions must be >= 1, got {directions}"
        raise ValueError(msg)
    ra = _rows(a, dim, "a")
    rb = _rows(b, dim, "b")
    out = get_ffi().new("double*")
    check(
        get_lib().ztopo_sliced_wasserstein(
            ptr("double*", ra),
            ra.shape[0],
            ptr("double*", rb),
            rb.shape[0],
            dim,
            int(directions),
            out,
        ),
        "sliced_wasserstein",
    )
    return float(out[0])


def betti_curve(diagram: Diagram, lo: float, hi: float, n: int) -> NDArray[np.int64]:
    """Betti numbers at ``n`` equally spaced levels from ``lo`` to ``hi``.

    Returns an (n, 3) array whose row ``i`` is (b0, b1, b2) at level
    ``lo + (hi - lo) * i / (n - 1)`` (``lo`` when ``n == 1``), counting the
    pairs with ``birth <= level < death``.
    """
    if n < 1:
        msg = f"n must be >= 1, got {n}"
        raise ValueError(msg)
    rows = _rows(diagram, None, "diagram")
    out = np.empty((n, 3), dtype=np.uint32)
    check(
        get_lib().ztopo_betti_curve(
            ptr("double*", rows),
            rows.shape[0],
            float(lo),
            float(hi),
            int(n),
            ptr("uint32_t*", out),
        ),
        "betti_curve",
    )
    return out.astype(np.int64)


def persistence_image(
    diagram: Diagram,
    birth_range: tuple[float, float],
    persistence_range: tuple[float, float],
    resolution: int | tuple[int, int],
    sigma: float = 1.0,
) -> NDArray[np.float64]:
    """Persistence images (Adams et al. 2017) of H0, H1 and H2.

    Every finite pair becomes a Gaussian of width ``sigma`` centred on
    ``(birth, death - birth)`` and weighted by its persistence; the sum is
    sampled at ``resolution`` points (an int, or ``(n_birth,
    n_persistence)``) spanning ``birth_range`` and ``persistence_range``
    inclusively. This reproduces GUDHI's ``PersistenceImage`` with
    ``weight = persistence``.

    Returns:
        (3, n_persistence, n_birth) array: ``image[d, j, i]`` is the value of
        dimension ``d`` at persistence sample ``j`` and birth sample ``i``.
    """
    nb, np_ = (resolution, resolution) if isinstance(resolution, int) else resolution
    if nb < 1 or np_ < 1:
        msg = f"resolution must be positive, got {resolution}"
        raise ValueError(msg)
    if not sigma > 0.0:
        msg = f"sigma must be positive, got {sigma}"
        raise ValueError(msg)
    rows = _rows(diagram, None, "diagram")
    out = np.empty((3, np_, nb), dtype=np.float64)
    check(
        get_lib().ztopo_persistence_image(
            ptr("double*", rows),
            rows.shape[0],
            float(birth_range[0]),
            float(birth_range[1]),
            int(nb),
            float(persistence_range[0]),
            float(persistence_range[1]),
            int(np_),
            float(sigma),
            ptr("double*", out),
        ),
        "persistence_image",
    )
    return out


def persistence_landscape(
    diagram: Diagram, dim: int, lo: float, hi: float, n: int, layers: int = 5
) -> NDArray[np.float64]:
    """Persistence landscapes (Bubenik 2015) of the finite ``dim`` pairs.

    Every finite pair is a tent ``max(0, min(t - birth, death - t))``;
    landscape ``k`` at ``t`` is the ``(k + 1)``-th largest tent height there,
    0 where fewer tents are alive. Essential classes have no tent. Sampled at
    the ``n`` levels of :func:`betti_curve`. GUDHI's ``Landscape`` with
    ``sample_range=[lo, hi]``, ``resolution=n`` and ``keep_endpoints=True``
    returns these values times sqrt(2). This is the CLI's ``--landscape
    LO:HI:N --layers K``.

    Args:
        diagram: (m, 3) rows, or (m, 2) rows of dimension ``dim``.
        dim: Homology dimension.
        lo, hi: First and last level.
        n: Number of levels.
        layers: Number of landscapes.

    Returns:
        (layers, n) array: ``out[k, i]`` is landscape ``k`` at level ``i``.
    """
    dim = _check_dim(dim)
    if n < 1:
        msg = f"n must be >= 1, got {n}"
        raise ValueError(msg)
    if layers < 1:
        msg = f"layers must be >= 1, got {layers}"
        raise ValueError(msg)
    rows = _rows(diagram, dim, "diagram")
    out = np.empty((layers, n), dtype=np.float64)
    check(
        get_lib().ztopo_landscape(
            ptr("double*", rows),
            rows.shape[0],
            dim,
            float(lo),
            float(hi),
            int(n),
            int(layers),
            ptr("double*", out),
        ),
        "persistence_landscape",
    )
    return out


def persistence_silhouette(
    diagram: Diagram, lo: float, hi: float, n: int, power: float = 1.0
) -> NDArray[np.float64]:
    """Persistence silhouettes (Chazal et al. 2014) of H0, H1 and H2.

    Per dimension, the average of the tents of the finite pairs (see
    :func:`persistence_landscape`) weighted by ``(death - birth) ** power``;
    0 everywhere for a dimension without finite pairs. ``power = 0`` weights
    all pairs alike, large powers approach the first landscape. Sampled at
    the ``n`` levels of :func:`betti_curve`. GUDHI's ``Silhouette`` with
    that weight and ``keep_endpoints=True`` returns these values times
    sqrt(2). This is the CLI's ``--silhouette LO:HI:N --power P``.

    Returns:
        (n, 3) array: ``out[i, d]`` is the silhouette of dimension ``d`` at
        level ``i``.
    """
    if n < 1:
        msg = f"n must be >= 1, got {n}"
        raise ValueError(msg)
    if not (power >= 0.0 and np.isfinite(power)):
        msg = f"power must be finite and >= 0, got {power}"
        raise ValueError(msg)
    rows = _rows(diagram, None, "diagram")
    out = np.empty((n, 3), dtype=np.float64)
    check(
        get_lib().ztopo_silhouette(
            ptr("double*", rows),
            rows.shape[0],
            float(lo),
            float(hi),
            int(n),
            float(power),
            ptr("double*", out),
        ),
        "persistence_silhouette",
    )
    return out


@dataclass(frozen=True)
class SummaryStatistics:
    """Summary of the pairs of one homology dimension."""

    #: Finite pairs with persistence above the threshold.
    count: int
    #: Essential classes (never die).
    essential: int
    total_persistence: float
    max_persistence: float
    mean_persistence: float
    mean_birth: float
    mean_death: float
    #: Shannon entropy (natural log) of the normalised persistence values.
    entropy: float


def summary_statistics(
    diagram: Diagram, min_persistence: float = 0.0
) -> tuple[SummaryStatistics, SummaryStatistics, SummaryStatistics]:
    """Per-dimension statistics (H0, H1, H2) of the finite pairs with
    ``death - birth > min_persistence``; essential classes are only counted."""
    rows = _rows(diagram, None, "diagram")
    ffi = get_ffi()
    out = ffi.new("ZtopoStats[3]")
    check(
        get_lib().ztopo_stats(ptr("double*", rows), rows.shape[0], float(min_persistence), out),
        "summary_statistics",
    )
    stats = [
        SummaryStatistics(
            count=int(s.count),
            essential=int(s.essential),
            total_persistence=float(s.total_persistence),
            max_persistence=float(s.max_persistence),
            mean_persistence=float(s.mean_persistence),
            mean_birth=float(s.mean_birth),
            mean_death=float(s.mean_death),
            entropy=float(s.entropy),
        )
        for s in out
    ]
    return stats[0], stats[1], stats[2]
