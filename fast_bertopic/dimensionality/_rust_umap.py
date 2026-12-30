"""Rust-backed UMAP cosine pairwise distances."""

from __future__ import annotations

import atexit
import os
import tempfile
import weakref

import numpy as np

_original_pairwise_distances = None
_original_numba_aware_pairwise_distances = None
_installed = False
_patched_api = ""
_float32_fast_path = False
_temp_paths: set[str] = set()


def _remove_temp_file(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass
    finally:
        _temp_paths.discard(path)


def _cleanup_temp_files() -> None:
    for path in list(_temp_paths):
        _remove_temp_file(path)


atexit.register(_cleanup_temp_files)


def _positive_int_env(name: str):
    value = os.environ.get(name)
    if not value:
        return None
    try:
        parsed = int(value)
    except ValueError:
        return None
    return parsed if parsed > 0 else None


def _available_memory_bytes():
    try:
        from fast_bertopic.cluster._rust_probability import _available_memory_bytes as available

        return available()
    except Exception:
        return None


def umap_memory_limit_bytes() -> int:
    configured = _positive_int_env("BERTOPIC_UMAP_MEMORY_LIMIT")
    if configured:
        return configured
    available = _available_memory_bytes()
    if available:
        return max(64 * 1024 * 1024, int(available * 0.5))
    return 1024 * 1024 * 1024


def _stream_pairwise(array, core, kind, itemsize, limit):
    n = int(array.shape[0])
    if n == 0:
        return np.empty((0, 0), dtype=array.dtype)
    chunk_limit = _positive_int_env("BERTOPIC_UMAP_CHUNK_BYTES")
    if chunk_limit is None:
        chunk_limit = max(itemsize * n, min(64 * 1024 * 1024, max(1, limit // 4)))
    row_bytes = max(1, n * itemsize)
    chunk_rows = max(1, min(n, chunk_limit // row_bytes))
    row_kernel = (
        core.umap_pairwise_cosine_rows_f32
        if kind == "f32"
        else core.umap_pairwise_cosine_rows_f64
    )
    fd, path = tempfile.mkstemp(prefix="bertopic_umap_", suffix=".npy")
    os.close(fd)
    _temp_paths.add(path)
    try:
        with open(path, "wb") as handle:
            np.lib.format.write_array_header_1_0(
                handle,
                {
                    "descr": np.dtype(array.dtype).str,
                    "fortran_order": False,
                    "shape": (n, n),
                },
            )
            for start in range(0, n, chunk_rows):
                end = min(n, start + chunk_rows)
                block = row_kernel(array, start, end)
                block.tofile(handle)
        matrix = np.lib.format.open_memmap(path, mode="r+")
        weakref.finalize(matrix, _remove_temp_file, path)
        return matrix
    except Exception:
        _remove_temp_file(path)
        raise


def _cosine_matrix(array, core, kind):
    limit = umap_memory_limit_bytes()
    n = int(array.shape[0])
    itemsize = array.dtype.itemsize
    output_bytes = n * n * itemsize
    needs_copy = not array.flags.c_contiguous
    input_bytes = n * int(array.shape[1]) * itemsize if needs_copy else 0
    if output_bytes > limit or output_bytes + input_bytes > limit:
        contiguous = np.ascontiguousarray(array, dtype=array.dtype)
        return _stream_pairwise(contiguous, core, kind, itemsize, limit)
    contiguous = np.ascontiguousarray(array, dtype=array.dtype)
    if kind == "f32":
        return core.umap_pairwise_cosine_f32(contiguous)
    return core.umap_pairwise_cosine_f64(contiguous)


def _fast_cosine_result(X, Y, metric, kwds, core, cosine, float32_fast_path):
    if (
        Y is None
        and metric is cosine
        and isinstance(X, np.ndarray)
        and X.ndim == 2
        and X.dtype in (np.float32, np.float64)
    ):
        finite_keys = {"ensure_all_finite", "force_all_finite"}
        extra = {key: value for key, value in kwds.items() if key not in finite_keys}
        finite_value = kwds.get("ensure_all_finite", kwds.get("force_all_finite", True))
        dtype_supported = X.dtype == np.float64 or float32_fast_path
        if dtype_supported and not extra:
            if finite_value is False or np.isfinite(X).all():
                if X.dtype == np.float32:
                    return _cosine_matrix(X, core, "f32")
                return _cosine_matrix(X, core, "f64")
    return None


def _make_legacy_wrapper(original, core, cosine, float32_fast_path):
    def _pairwise_distances(
        X,
        Y=None,
        metric="euclidean",
        *,
        n_jobs=None,
        **kwds,
    ):
        result = _fast_cosine_result(
            X, Y, metric, kwds, core, cosine, float32_fast_path
        )
        if result is not None:
            return result
        return original(
            X,
            Y,
            metric=metric,
            n_jobs=n_jobs,
            **kwds,
        )

    return _pairwise_distances


def _make_numba_aware_wrapper(original, core, cosine, float32_fast_path):
    def _numba_aware_pairwise_distances(X, metric, Y=None, **kwds):
        result = _fast_cosine_result(
            X, Y, metric, kwds, core, cosine, float32_fast_path
        )
        if result is not None:
            return result
        return original(X, metric, Y=Y, **kwds)

    return _numba_aware_pairwise_distances


def install() -> bool:
    global _original_pairwise_distances
    global _original_numba_aware_pairwise_distances
    global _installed, _patched_api, _float32_fast_path
    if os.environ.get("BERTOPIC_DISABLE_RUST_UMAP") == "1":
        return False
    if _installed:
        return True
    try:
        import umap.distances as distances
        import umap.umap_ as umap_module
    except Exception:
        return False
    core = _core_module()
    if core is None:
        return False

    legacy_original = getattr(umap_module, "pairwise_distances", None)
    numba_original = getattr(distances, "numba_aware_pairwise_distances", None)
    if legacy_original is None and numba_original is None:
        return False

    cosine = distances.cosine

    def _probe(original):
        try:
            probe = original(np.ones((2, 3), dtype=np.float32), metric=cosine)
            return probe.dtype == np.float32
        except Exception:
            return False

    legacy_fast_path = _probe(legacy_original) if legacy_original is not None else True
    numba_fast_path = _probe(numba_original) if numba_original is not None else True
    _float32_fast_path = legacy_fast_path and numba_fast_path

    patched = []
    if legacy_original is not None:
        _original_pairwise_distances = legacy_original
        umap_module.pairwise_distances = _make_legacy_wrapper(
            legacy_original, core, cosine, legacy_fast_path
        )
        umap_module._bertopic_rust_umap_installed = True
        patched.append("legacy")
    if numba_original is not None:
        _original_numba_aware_pairwise_distances = numba_original
        distances.numba_aware_pairwise_distances = _make_numba_aware_wrapper(
            numba_original, core, cosine, numba_fast_path
        )
        distances._bertopic_rust_umap_installed = True
        patched.append("numba_aware")

    _patched_api = "+".join(patched)
    _installed = True
    return True


def is_installed() -> bool:
    return _installed


def _core_module():
    try:
        from fast_bertopic import _core

        if (
            hasattr(_core, "umap_pairwise_cosine_f32")
            and hasattr(_core, "umap_pairwise_cosine_f64")
            and hasattr(_core, "umap_pairwise_cosine_rows_f32")
            and hasattr(_core, "umap_pairwise_cosine_rows_f64")
        ):
            return _core
    except Exception:
        return None
    return None
