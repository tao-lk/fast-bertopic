from __future__ import annotations
from importlib.metadata import PackageNotFoundError, version

from fast_bertopic._bertopic import BERTopic
from fast_bertopic.cluster._rust_hdbscan import install as _install_rust_hdbscan
from fast_bertopic.dimensionality._rust_umap import install as _install_rust_umap

try:
    __version__ = version("fast-bertopic")
except PackageNotFoundError:
    __version__ = "0.0.2"

_install_rust_hdbscan()
_install_rust_umap()

__all__ = [
    "BERTopic",
]