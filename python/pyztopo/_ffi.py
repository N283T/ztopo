"""CFFI bindings for the libztopo shared library (src/c_api.zig).

The library is loaded in ABI mode, so cffi releases the GIL for the duration
of every call into it.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import cffi

_CDEF = """
    #define ZTOPO_OK 0
    #define ZTOPO_ERROR_INVALID_INPUT -1
    #define ZTOPO_ERROR_OUT_OF_MEMORY -2
    #define ZTOPO_ERROR_PARSE -3
    #define ZTOPO_ERROR_TOO_LARGE -4
    #define ZTOPO_ERROR_FAILED -5

    const char* ztopo_version(void);
    uint32_t ztopo_abi_version(void);
    const char* ztopo_last_error(void);

    typedef struct {
        size_t n_pairs;
        size_t n_redundant;
        uint32_t n_vertices;
        uint32_t n_edges;
        uint32_t n_triangles;
        uint32_t n_tetrahedra;
        uint32_t dim;
        uint32_t regular;
        uint32_t non_manifold_faces;
        uint32_t overlapping_pairs;
        uint32_t irregular_faces;
        double worst_excess;
        uint32_t counts_known;
    } ZtopoSummary;

    int ztopo_alpha(const double* xyz, const double* radii, size_t n, double probe,
                    uint32_t coefficient, void** out);
    int ztopo_rips(const double* xyz, size_t n, double max_edge_length, uint32_t max_dim,
                   size_t max_simplices, uint32_t coefficient, void** out);
    uint32_t ztopo_max_coefficient(void);
    int ztopo_result_summary(void* handle, ZtopoSummary* out);
    int ztopo_result_pairs(void* handle, uint8_t* dims, double* births, double* deaths,
                           uint32_t* birth_vertices, uint32_t* death_vertices);
    int ztopo_result_redundant(void* handle, uint32_t* out);
    void ztopo_result_free(void* handle);

    typedef struct {
        size_t size;
        uint32_t zeros;
        uint32_t nonzero;
        uint32_t dense;
        double min;
        double max;
        double mean;
        double std;
        double median;
        double sum_squares;
    } ZtopoLaplacianSummary;
    int ztopo_alpha_laplacian(const double* xyz, const double* radii, size_t n, double probe,
                              const double* levels, size_t n_levels,
                              ZtopoLaplacianSummary* out);

    int ztopo_union_of_balls(const double* xyz, const double* radii, size_t n, double probe,
                             double* volume, double* area,
                             double* atom_area, double* atom_volume);

    int ztopo_bottleneck(const double* a, size_t na, const double* b, size_t nb,
                         uint32_t dim, double* out);
    int ztopo_wasserstein(const double* a, size_t na, const double* b, size_t nb,
                          uint32_t dim, double q, double* out);
    int ztopo_sliced_wasserstein(const double* a, size_t na, const double* b, size_t nb,
                                 uint32_t dim, uint32_t directions, double* out);
    size_t ztopo_max_wasserstein_points(void);

    int ztopo_betti_curve(const double* rows, size_t n, double lo, double hi,
                          uint32_t n_samples, uint32_t* out);

    typedef struct {
        uint32_t count;
        uint32_t essential;
        double total_persistence;
        double max_persistence;
        double mean_persistence;
        double mean_birth;
        double mean_death;
        double entropy;
    } ZtopoStats;
    int ztopo_stats(const double* rows, size_t n, double min_persistence, ZtopoStats* out);

    int ztopo_persistence_image(const double* rows, size_t n,
                                double b_lo, double b_hi, uint32_t nb,
                                double p_lo, double p_hi, uint32_t np,
                                double sigma, double* out);
    int ztopo_landscape(const double* rows, size_t n, uint32_t dim, double lo, double hi,
                        uint32_t n_samples, uint32_t layers, double* out);
    int ztopo_silhouette(const double* rows, size_t n, double lo, double hi,
                         uint32_t n_samples, double power, double* out);

    int ztopo_parse_structure(const uint8_t* bytes, size_t len, const char* name,
                              uint32_t model, uint8_t hydrogens, uint8_t hetatm,
                              uint8_t water, uint8_t altloc, void** out);
    int ztopo_structure_size(void* handle, size_t* n_atoms, size_t* n_records);
    int ztopo_structure_atoms(void* handle, double* xyz, double* radii, uint8_t* radius_known,
                              char* element, char* name, char* resname, char* chain,
                              int32_t* resseq, char* icode, char* altloc,
                              uint8_t* is_hetatm, uint32_t* serial, uint32_t* index);
    void ztopo_structure_free(void* handle);
"""

_ffi = cffi.FFI()
_ffi.cdef(_CDEF)

_lib: Any = None

# Must equal `abi_version` in src/c_api.zig.
_ABI_VERSION = 2


def _library_name() -> str:
    if sys.platform == "darwin":
        return "libztopo.dylib"
    if sys.platform == "win32":
        return "ztopo.dll"
    return "libztopo.so"


def _load_library() -> Any:
    """Load the libztopo shared library from the package directory."""
    global _lib  # noqa: PLW0603
    if _lib is not None:
        return _lib

    lib_path = Path(__file__).parent / _library_name()
    if not lib_path.exists():
        msg = (
            f"Shared library not found at {lib_path}. "
            "Install the package from the python/ directory (for example "
            "'uv sync'), or build it with 'zig build -Doptimize=ReleaseFast' "
            "and copy the library from zig-out/ into the pyztopo package directory."
        )
        raise FileNotFoundError(msg)

    try:
        lib = _ffi.dlopen(str(lib_path))
    except OSError as e:
        msg = (
            f"Failed to load shared library at {lib_path}: {e}. "
            "This may indicate an architecture mismatch; try rebuilding with "
            "'zig build -Doptimize=ReleaseFast'."
        )
        raise OSError(msg) from e

    # A library built from other sources has other signatures, and calling
    # through the wrong ones crashes the interpreter.
    try:
        found = int(lib.ztopo_abi_version())
    except AttributeError:
        found = None
    if found != _ABI_VERSION:
        msg = (
            f"{lib_path} has ABI version {found}, but this pyztopo needs {_ABI_VERSION}. "
            "Rebuild it, for example with 'uv sync --reinstall-package pyztopo'."
        )
        raise ImportError(msg)
    _lib = lib
    return _lib


def get_lib() -> Any:
    """Get the loaded C library."""
    return _load_library()


def get_ffi() -> cffi.FFI:
    """Get the FFI instance."""
    return _ffi
