"""Rust-backed HDBSCAN membership probability calculation."""

from __future__ import annotations

import ctypes
import os
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np


def _available_memory_bytes() -> Optional[int]:
    """Return available physical memory in bytes when the OS exposes it."""
    try:
        if os.name == "nt":
            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullAvailPhys)
            return None
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        return None
    return None


def probability_memory_limit_bytes() -> int:
    """Return the in-memory byte budget for a probability matrix."""
    configured = os.environ.get("BERTOPIC_PROBABILITY_MEMORY_LIMIT")
    if configured:
        try:
            value = int(configured)
            if value > 0:
                return value
        except ValueError:
            pass
    available = _available_memory_bytes()
    if available:
        return max(64 * 1024 * 1024, int(available * 0.25))
    return 1024 * 1024 * 1024


def _build_arrays(model):
    import hdbscan.prediction as prediction

    if not hasattr(model, "prediction_data_") or model.prediction_data_ is None:
        if hasattr(model, "generate_prediction_data"):
            model.generate_prediction_data()
        else:
            prediction.generate_prediction_data(model)
    pd_ = model.prediction_data_
    clusters = np.asarray(
        sorted(list(model.condensed_tree_._select_clusters())), dtype=np.int64
    )
    raw = np.ascontiguousarray(pd_.raw_data, dtype=np.float64)
    n_points, _ = raw.shape
    if clusters.size == 0:
        return {"raw": raw, "empty": True}

    exemplars_list = pd_.exemplars
    dim = raw.shape[1]
    offsets = [0]
    pieces = []
    for exemplar in exemplars_list:
        arr = np.ascontiguousarray(np.asarray(exemplar, dtype=np.float64))
        if arr.size == 0:
            arr = arr.reshape(0, dim)
        pieces.append(arr)
        offsets.append(offsets[-1] + arr.shape[0])
    if pieces:
        exemplars = np.ascontiguousarray(np.concatenate(pieces, axis=0), dtype=np.float64)
    else:
        exemplars = np.empty((0, dim), dtype=np.float64)
    exemplar_offsets = np.asarray(offsets, dtype=np.int64)

    tree = model.condensed_tree_._raw_tree
    cluster_tree = pd_.cluster_tree
    ct_child = np.asarray(cluster_tree["child"], dtype=np.int64)
    ct_parent = np.asarray(cluster_tree["parent"], dtype=np.int64)
    ct_lambda = np.asarray(cluster_tree["lambda_val"], dtype=np.float64)
    order = np.argsort(ct_child, kind="stable")
    cs = ct_child[order]
    ps = ct_parent[order]
    ls = ct_lambda[order]
    uniq, first = np.unique(cs, return_index=True)
    child_lk = np.ascontiguousarray(uniq, dtype=np.int64)
    parent_lk = np.ascontiguousarray(ps[first], dtype=np.int64)
    lambda_lk = np.ascontiguousarray(ls[first], dtype=np.float64)

    pr = tree[tree["child_size"] == 1]
    point_child = np.asarray(pr["child"], dtype=np.int64)
    point_parent_raw = np.asarray(pr["parent"], dtype=np.int64)
    point_lambda_raw = np.asarray(pr["lambda_val"], dtype=np.float64)
    point_order = np.argsort(point_child, kind="stable")
    point_child_sorted = point_child[point_order]
    if n_points == point_child_sorted.shape[0] and np.array_equal(
        point_child_sorted, np.arange(n_points, dtype=np.int64)
    ):
        point_parent = np.ascontiguousarray(point_parent_raw[point_order], dtype=np.int64)
        point_lambda = np.ascontiguousarray(point_lambda_raw[point_order], dtype=np.float64)
    else:
        point_parent = np.full(n_points, -1, dtype=np.int64)
        point_lambda = np.zeros(n_points, dtype=np.float64)
        valid = (point_child >= 0) & (point_child < n_points)
        point_parent[point_child[valid]] = point_parent_raw[valid]
        point_lambda[point_child[valid]] = point_lambda_raw[valid]

    leaf_max = pd_.leaf_max_lambdas
    if leaf_max:
        max_key = max(int(k) for k in leaf_max.keys())
    else:
        max_key = -1
    if uniq.size:
        max_key = max(max_key, int(uniq.max()))
    if clusters.size:
        max_key = max(max_key, int(clusters.max()))
    if point_parent.max(initial=-1) > max_key:
        max_key = int(point_parent.max())
    lut = np.full(max_key + 1, np.nan, dtype=np.float64)
    for key, value in leaf_max.items():
        idx = int(key)
        if idx >= 0:
            lut[idx] = float(value)
    if (point_parent < 0).any() or (point_parent >= lut.shape[0]).any():
        raise RuntimeError("invalid point parent cluster id in HDBSCAN condensed tree")
    if (clusters < 0).any() or (clusters >= lut.shape[0]).any():
        raise RuntimeError("invalid selected cluster id in HDBSCAN condensed tree")
    point_max_lambda = np.ascontiguousarray(lut[point_parent] + 1e-8, dtype=np.float64)
    cluster_max_lambda = np.ascontiguousarray(lut[clusters], dtype=np.float64)

    return {
        "raw": raw,
        "exemplars": exemplars,
        "exemplar_offsets": exemplar_offsets,
        "clusters": np.ascontiguousarray(clusters, dtype=np.int64),
        "child_lk": child_lk,
        "parent_lk": parent_lk,
        "lambda_lk": lambda_lk,
        "point_parent": point_parent,
        "point_lambda": point_lambda,
        "point_max_lambda": point_max_lambda,
        "cluster_max_lambda": cluster_max_lambda,
    }


def all_points_membership_vectors(
    model,
    use_memmap: Optional[bool] = None,
    memmap_path: Optional[str] = None,
    chunk_size: Optional[int] = None,
) -> np.ndarray:
    """Compute HDBSCAN all-points membership vectors with the Rust core."""
    import hdbscan
    from fast_bertopic import _core

    metric = str(getattr(model, "metric", "euclidean")).lower()
    if metric != "euclidean":
        return hdbscan.all_points_membership_vectors(model)

    arrays = _build_arrays(model)
    raw = arrays["raw"]
    n_points = raw.shape[0]
    if arrays.get("empty"):
        return np.zeros(n_points, dtype=np.float64)

    k = int(arrays["clusters"].shape[0])
    if use_memmap is None:
        estimated = int(n_points) * k * 8
        use_memmap = estimated > probability_memory_limit_bytes()

    args = [
        arrays["raw"],
        arrays["exemplars"],
        arrays["exemplar_offsets"],
        arrays["clusters"],
        arrays["child_lk"],
        arrays["parent_lk"],
        arrays["lambda_lk"],
        arrays["point_parent"],
        arrays["point_lambda"],
        arrays["point_max_lambda"],
        arrays["cluster_max_lambda"],
    ]

    if not use_memmap:
        result = _core.membership_vectors_range(*args, 0, n_points)
        return np.asarray(result, dtype=np.float64)

    if memmap_path is None:
        fd, memmap_path = tempfile.mkstemp(prefix="bertopic_prob_", suffix=".npy")
        os.close(fd)
    target = Path(memmap_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.lib.format.open_memmap(
        str(target), mode="w+", dtype=np.float32, shape=(n_points, k)
    )
    if chunk_size is None:
        try:
            chunk_size = int(os.environ.get("BERTOPIC_PROBABILITY_CHUNK", "5000"))
        except ValueError:
            chunk_size = 5000
    chunk_size = max(1, int(chunk_size))
    for start in range(0, n_points, chunk_size):
        end = min(start + chunk_size, n_points)
        block = _core.membership_vectors_range(*args, start, end)
        matrix[start:end] = np.asarray(block, dtype=np.float32)
    matrix.flush()
    try:
        model._bertopic_probability_memmap_path = str(target)
    except Exception:
        pass
    return matrix