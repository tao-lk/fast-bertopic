"""Rust-backed HDBSCAN tree processing."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

_original_tree_to_labels = None
_original_outlier_scores = None


def _core_module():
    try:
        from bertopic import _core

        if hasattr(_core, "hdbscan_tree"):
            return _core
    except Exception:
        return None
    return None


def _tree_to_labels(
    X,
    single_linkage_tree,
    min_cluster_size=10,
    cluster_selection_method="eom",
    allow_single_cluster=False,
    match_reference_implementation=False,
    cluster_selection_epsilon=0.0,
    cluster_selection_persistence=0.0,
    max_cluster_size=0,
    cluster_selection_epsilon_max=float("inf"),
):
    core = _core_module()
    if core is None or _original_tree_to_labels is None:
        return _original_tree_to_labels(
            X,
            single_linkage_tree,
            min_cluster_size=min_cluster_size,
            cluster_selection_method=cluster_selection_method,
            allow_single_cluster=allow_single_cluster,
            match_reference_implementation=match_reference_implementation,
            cluster_selection_epsilon=cluster_selection_epsilon,
            cluster_selection_persistence=cluster_selection_persistence,
            max_cluster_size=max_cluster_size,
            cluster_selection_epsilon_max=cluster_selection_epsilon_max,
        )
    if cluster_selection_persistence > 0.0 and single_linkage_tree.shape[0] > 0:
        return _original_tree_to_labels(
            X,
            single_linkage_tree,
            min_cluster_size=min_cluster_size,
            cluster_selection_method=cluster_selection_method,
            allow_single_cluster=allow_single_cluster,
            match_reference_implementation=match_reference_implementation,
            cluster_selection_epsilon=cluster_selection_epsilon,
            cluster_selection_persistence=cluster_selection_persistence,
            max_cluster_size=max_cluster_size,
            cluster_selection_epsilon_max=cluster_selection_epsilon_max,
        )
    linkage = np.ascontiguousarray(single_linkage_tree, dtype=np.float64)
    max_cluster_size_value = 0
    if max_cluster_size is not None and np.isfinite(max_cluster_size) and max_cluster_size > 0:
        max_cluster_size_value = int(max_cluster_size)
    (
        labels,
        probabilities,
        stabilities,
        parents,
        children,
        lambdas,
        child_sizes,
    ) = core.hdbscan_tree(
        linkage,
        int(min_cluster_size),
        str(cluster_selection_method),
        bool(allow_single_cluster),
        bool(match_reference_implementation),
        float(cluster_selection_epsilon),
        max_cluster_size_value,
        float(cluster_selection_epsilon_max),
    )
    labels = np.asarray(labels, dtype=np.intp)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    stabilities = np.asarray(stabilities, dtype=np.float64)
    count = parents.shape[0]
    condensed_tree = np.empty(
        count,
        dtype=[
            ("parent", np.intp),
            ("child", np.intp),
            ("lambda_val", np.float64),
            ("child_size", np.intp),
        ],
    )
    if count:
        condensed_tree["parent"] = parents
        condensed_tree["child"] = children
        condensed_tree["lambda_val"] = lambdas
        condensed_tree["child_size"] = child_sizes
    return labels, probabilities, stabilities, condensed_tree, single_linkage_tree


def _outlier_scores(tree):
    core = _core_module()
    if core is None or _original_outlier_scores is None:
        return _original_outlier_scores(tree)
    if not isinstance(tree, np.ndarray) or tree.dtype.names is None:
        return _original_outlier_scores(tree)
    names = set(tree.dtype.names)
    if not {"parent", "child", "lambda_val"}.issubset(names):
        return _original_outlier_scores(tree)
    parent = np.ascontiguousarray(tree["parent"], dtype=np.int64)
    child = np.ascontiguousarray(tree["child"], dtype=np.int64)
    lambda_val = np.ascontiguousarray(tree["lambda_val"], dtype=np.float64)
    scores = core.hdbscan_outlier_scores(parent, child, lambda_val)
    return np.asarray(scores, dtype=np.float64)


def install() -> bool:
    global _original_tree_to_labels, _original_outlier_scores
    disabled = os.environ.get("BERTOPIC_DISABLE_RUST_HDBSCAN", "").strip().lower()
    if disabled in {"1", "true", "yes", "on"}:
        return False
    core = _core_module()
    if core is None:
        return False
    try:
        import hdbscan.hdbscan_ as hdbscan_module
    except Exception:
        return False
    if getattr(hdbscan_module, "_bertopic_rust_hdbscan_installed", False):
        return True
    if not hasattr(hdbscan_module, "_tree_to_labels"):
        return False
    _original_tree_to_labels = hdbscan_module._tree_to_labels
    _original_outlier_scores = getattr(hdbscan_module, "outlier_scores", None)
    hdbscan_module._tree_to_labels = _tree_to_labels
    if _original_outlier_scores is not None:
        hdbscan_module.outlier_scores = _outlier_scores
    hdbscan_module._bertopic_rust_hdbscan_installed = True
    return True


def is_installed() -> bool:
    try:
        import hdbscan.hdbscan_ as hdbscan_module

        return bool(getattr(hdbscan_module, "_bertopic_rust_hdbscan_installed", False))
    except Exception:
        return False