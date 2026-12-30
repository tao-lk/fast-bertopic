from __future__ import annotations
from importlib.metadata import PackageNotFoundError, version

from fast_bertopic._bertopic import BERTopic
from fast_bertopic.cluster._rust_hdbscan import install as _install_rust_hdbscan
from fast_bertopic.dimensionality._rust_umap import install as _install_rust_umap

try:
    __version__ = version("fast-bertopic")
except PackageNotFoundError:
    __version__ = "0.0.4"

_install_rust_hdbscan()
_install_rust_umap()

# 随包分发的 skill 在导入时按版本同步到用户目录，写盘失败不能影响建模
try:
    from fast_bertopic._skill_install import install as _install_skill

    _install_skill(__version__)
except Exception:
    pass

__all__ = [
    "BERTopic",
]