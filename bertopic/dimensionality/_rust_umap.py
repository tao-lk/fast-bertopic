"""Rust-backed UMAP cosine pairwise distances."""

from __future__ import annotations

import os

import numpy as np

_original_pairwise_distances = None


def _core_module():
    try:
        from bertopic import _core

        if hasattr(_core, "umap_pairwise_cosine_f32") and hasattr(
            _core, "umap_pairwise_cosine_f64"
        ):
            return _core
    except Exception:
        return None
    return None


def install() -> bool:
    global _original_pairwise_distances
    if os.environ.get("BERTOPIC_DISABLE_RUST_UMAP") == "1":
        return False
    if _original_pairwise_distances is not None:
        return True
    try:
        import umap.distances as distances
        import umap.umap_ as umap_module
    except Exception:
        return False
    core = _core_module()
    if core is None:
        return False

    original = umap_module.pairwise_distances
    cosine = distances.cosine

    def _pairwise_distances(
        X,
        Y=None,
        metric="euclidean",
        *,
        n_jobs=None,
        ensure_all_finite=True,
        **kwds,
    ):
        if Y is None and metric is cosine and not kwds:
            array = X
            if isinstance(array, np.ndarray) and array.ndim == 2:
                if ensure_all_finite and not np.isfinite(array).all():
                    return original(
                        X,
                        Y,
                        metric=metric,
                        n_jobs=n_jobs,
                        ensure_all_finite=ensure_all_finite,
                        **kwds,
                    )
                if array.dtype == np.float32:
                    return core.umap_pairwise_cosine_f32(
                        np.ascontiguousarray(array, dtype=np.float32)
                    )
                if array.dtype == np.float64:
                    return core.umap_pairwise_cosine_f64(
                        np.ascontiguousarray(array, dtype=np.float64)
                    )
        return original(
            X,
            Y,
            metric=metric,
            n_jobs=n_jobs,
            ensure_all_finite=ensure_all_finite,
            **kwds,
        )

    umap_module.pairwise_distances = _pairwise_distances
    _original_pairwise_distances = original
    return True