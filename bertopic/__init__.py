from __future__ import annotations
from importlib.metadata import PackageNotFoundError, version

from bertopic._bertopic import BERTopic
from bertopic.cluster._rust_hdbscan import install as _install_rust_hdbscan
from bertopic.dimensionality._rust_umap import install as _install_rust_umap

try:
    __version__ = version("fast-bertopic")
except PackageNotFoundError:
    __version__ = "0.0.1"

_install_rust_hdbscan()
_install_rust_umap()

__all__ = [
    "BERTopic",
]