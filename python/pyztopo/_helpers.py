"""Shared helpers: error translation and array conversion."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pyztopo._ffi import get_ffi, get_lib

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray


class ZtopoError(Exception):
    """A computation in the ztopo library failed."""

    def __init__(self, message: str, code: int, reason: str) -> None:
        super().__init__(message)
        #: Status code returned by the C API (a negative ``ZTOPO_ERROR_*``).
        self.code = code
        #: Name of the underlying Zig error, e.g. ``"DegenerateInput"``.
        self.reason = reason


class ZtopoParseError(ZtopoError, ValueError):
    """A structure file could not be parsed or has no atoms after filtering."""


class ZtopoTooLargeError(ZtopoError):
    """The input exceeds a size limit of the library."""


_CODE_NAMES = {
    -1: "invalid input",
    -2: "out of memory",
    -3: "parse error",
    -4: "input too large",
    -5: "computation failed",
}

_REASONS = {
    "InsufficientPoints": "no points, or points and radii of different lengths",
    "NonFiniteInput": "a coordinate or radius is NaN or infinite",
    "InputOutOfRange": (
        "a coordinate or lifted weight is nonzero and outside the magnitude range "
        "2^-128..2^128 where the triangulation is exact"
    ),
    "InvalidInput": "a radius plus probe is negative or not finite",
    "DegenerateInput": "the points are degenerate (the triangulation could not be started)",
    "InvalidOptions": "invalid options (max_dim must be 1..3, max_edge_length >= 0)",
    "InvalidPoint": "a coordinate is NaN or infinite",
    "TooManySimplices": "the complex has more simplices than allowed",
    "TooLarge": "the diagrams have too many points for the exact Wasserstein distance",
    "InvalidDiagram": (
        "a diagram row is not (dim, birth, death) with an integer dim in 0..255, "
        "a finite birth and death >= birth (death may be +inf)"
    ),
    "ModelNotFound": "the requested model does not exist in the file",
    "NoAtoms": "no atom passed the filters",
    "InvalidCoordinate": "an atom coordinate is missing or not a finite number",
    "MissingAtomSite": "mmCIF file without an _atom_site category",
    "InvalidAtomSite": "mmCIF _atom_site lacks coordinates or has a ragged loop",
    "InvalidCif": "malformed mmCIF (unterminated quoted string or text field)",
    "InvalidGzip": "corrupt gzip data",
    "GzipChecksumMismatch": "gzip checksum mismatch",
    "OutOfMemory": "out of memory",
    "NullPointer": "a required buffer is missing",
    "NoPoints": "no points",
    "InvalidProbe": "the probe radius is not finite",
    "InvalidThreshold": "the threshold is NaN",
    "InvalidDimension": "the homology dimension is out of range",
    "InvalidExponent": "the Wasserstein exponent q must be finite and >= 1",
    "InvalidDirections": "at least one direction is needed",
    "InvalidGrid": "a grid needs finite bounds with hi >= lo and at least one sample",
    "InvalidSigma": "sigma must be positive and finite",
    "InvalidLayers": "at least one landscape layer is needed",
    "InvalidPower": "the silhouette power must be finite and >= 0",
    "InvalidCoefficient": "the coefficient must be a prime below 32768",
    "InvalidLevels": "a level is NaN",
    "TooManyPoints": "too many points for the Rips simplex numbering",
    "NoConvergence": "the eigenvalue iteration did not converge",
    "InvalidModel": "the model number must be >= 1",
    "InvalidAltlocPolicy": "unknown altloc policy",
}


def check(rc: int, operation: str) -> None:
    """Raise the exception matching a C API status code."""
    if rc == 0:
        return
    reason = get_ffi().string(get_lib().ztopo_last_error()).decode("utf-8", "replace")
    detail = _REASONS.get(reason, reason or _CODE_NAMES.get(rc, f"error code {rc}"))
    message = f"{operation}: {detail} ({reason})" if reason else f"{operation}: {detail}"
    if rc == -2:
        raise MemoryError(message)
    if rc == -1:
        raise ValueError(message)
    if rc == -3:
        raise ZtopoParseError(message, rc, reason)
    if rc == -4:
        raise ZtopoTooLargeError(message, rc, reason)
    raise ZtopoError(message, rc, reason)


def as_points(points: ArrayLike, name: str = "points") -> NDArray[np.float64]:
    """Contiguous float64 array of shape (n, 3)."""
    arr = np.ascontiguousarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        msg = f"{name} must have shape (n, 3), got {arr.shape}"
        raise ValueError(msg)
    return arr


def as_vector(values: ArrayLike, n: int, name: str) -> NDArray[np.float64]:
    """Contiguous float64 array of shape (n,)."""
    arr = np.ascontiguousarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != n:
        msg = f"{name} must have shape ({n},), got {arr.shape}"
        raise ValueError(msg)
    return arr


def ptr(ctype: str, arr: NDArray[Any] | None) -> Any:
    """CFFI pointer to the data of a contiguous array (NULL for None)."""
    ffi = get_ffi()
    if arr is None or arr.size == 0:
        return ffi.NULL
    return ffi.cast(ctype, arr.ctypes.data)
