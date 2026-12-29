try:
    import tomllib
except ImportError:
    import tomli as tomllib
from pathlib import Path

import fast_bertopic


ROOT = Path(__file__).resolve().parents[1]


def test_distribution_metadata_matches_project():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = metadata["project"]
    assert project["name"] == "fast-bertopic"
    assert project["version"] == "0.0.2"
    assert project["authors"][0]["name"] == "洛卡"
    assert "github.com/tao-lk/fast-bertopic" in project["urls"]["Homepage"]


def test_package_version_matches_project():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert fast_bertopic.__version__ == metadata["project"]["version"]


def test_optional_dependencies_are_not_base_requirements():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = metadata["project"]
    base_dependencies = " ".join(project["dependencies"])
    extras = project["optional-dependencies"]
    assert "llvmlite" not in base_dependencies
    assert "sentence-transformers" not in base_dependencies
    assert "plotly" not in base_dependencies
    assert any("sentence-transformers" in item for item in extras["embedding"])
    assert any("plotly" in item for item in extras["plotting"])
    assert any("transformers" in item for item in extras["transformers"])
    assert not any("accelerate" in item for item in extras["vision"])


def test_brand_assets_exist():
    for relative in ["images/logo.png", "docs/logo.png", "images/icon.png", "docs/img/icon.png"]:
        path = ROOT / relative
        assert path.exists()
        assert path.stat().st_size > 0


def test_readme_uses_new_project_name():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "# fast-bertopic" in readme
    assert "pip install fast-bertopic" in readme
    assert "from fast_bertopic import BERTopic" in readme