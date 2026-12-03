"""pyztopo: weighted alpha complexes and persistent homology for biomolecular
structures, powered by the ztopo Zig library.

Diagrams are (m, 3) float64 arrays of ``(dim, birth, death)`` rows with
``death = inf`` for essential classes. Alpha filtration values are in
Angstrom^2 (alpha = 0 is the union of the balls); Rips values are edge
lengths in Angstrom.
"""

from pyztopo._ffi import get_ffi, get_lib
from pyztopo._helpers import ZtopoError, ZtopoParseError, ZtopoTooLargeError
from pyztopo.complexes import (
    LaplacianSummary,
    PersistenceResult,
    UnionOfBalls,
    alpha_persistence,
    betti_numbers,
    laplacian_summary,
    max_coefficient,
    rips_persistence,
    union_of_balls,
)
from pyztopo.diagrams import (
    SummaryStatistics,
    betti_curve,
    bottleneck,
    max_wasserstein_points,
    persistence_image,
    persistence_landscape,
    persistence_silhouette,
    sliced_wasserstein,
    summary_statistics,
    wasserstein,
)
from pyztopo.structure import AtomInfo, Structure, read_structure

__version__ = "0.0.1"


def get_version() -> str:
    """Version of the loaded ztopo library."""
    return get_ffi().string(get_lib().ztopo_version()).decode("utf-8")


__all__ = [
    "AtomInfo",
    "LaplacianSummary",
    "PersistenceResult",
    "Structure",
    "SummaryStatistics",
    "UnionOfBalls",
    "ZtopoError",
    "ZtopoParseError",
    "ZtopoTooLargeError",
    "__version__",
    "alpha_persistence",
    "betti_curve",
    "betti_numbers",
    "bottleneck",
    "get_version",
    "laplacian_summary",
    "max_coefficient",
    "max_wasserstein_points",
    "persistence_image",
    "persistence_landscape",
    "persistence_silhouette",
    "read_structure",
    "rips_persistence",
    "sliced_wasserstein",
    "summary_statistics",
    "union_of_balls",
    "wasserstein",
]
