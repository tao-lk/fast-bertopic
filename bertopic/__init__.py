from importlib.metadata import version

from bertopic._bertopic import BERTopic
from bertopic.cluster._rust_hdbscan import install as _install_rust_hdbscan
from bertopic.dimensionality._rust_umap import install as _install_rust_umap

__version__ = version("bertopic")

_install_rust_hdbscan()
_install_rust_umap()

__all__ = [
    "BERTopic",
]
