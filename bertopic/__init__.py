from importlib.metadata import version

from bertopic._bertopic import BERTopic
from bertopic.cluster._rust_hdbscan import install as _install_rust_hdbscan

__version__ = version("bertopic")

_install_rust_hdbscan()

__all__ = [
    "BERTopic",
]
