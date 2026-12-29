try:
    import tomllib
except ImportError:
    import tomli as tomllib
from pathlib import Path

import bertopic


ROOT = Path(__file__).resolve().parents[1]


def test_distribution_metadata_matches_project():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = metadata["project"]
    assert project["name"] == "fast-bertopic"
    assert project["version"] == "0.0.1"
    assert project["authors"][0]["name"] == "Kathy"
    assert "github.com/tao-lk/fast-bertopic" in project["urls"]["Homepage"]


def test_package_version_is_initial_release():
    assert bertopic.__version__ == "0.0.1"


def test_brand_assets_exist():
    for relative in ["images/logo.png", "docs/logo.png", "images/icon.png", "docs/img/icon.png"]:
        path = ROOT / relative
        assert path.exists()
        assert path.stat().st_size > 0


def test_readme_uses_new_project_name():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "# fast-bertopic" in readme
    assert "pip install fast-bertopic" in readme
    assert "from bertopic import BERTopic" in readme