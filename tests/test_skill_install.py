"""随包skill安装与版本同步检查。"""

from pathlib import Path

import pytest

import fast_bertopic
from fast_bertopic import _skill_install


@pytest.fixture(autouse=True)
def _clear_opt_out(monkeypatch):
    monkeypatch.delenv("FAST_BERTOPIC_NO_SKILL", raising=False)


def test_skill_source_contains_entry_and_references():
    src = Path(_skill_install.skill_source())
    assert (src / "SKILL.md").is_file()
    refs = src / "references"
    for name in ["api.md", "submodels.md", "variants.md", "pitfalls.md"]:
        assert (refs / name).is_file()


def test_install_writes_skill_and_version_stamp(tmp_path):
    dest = _skill_install.install("9.9.9", dest_root=str(tmp_path))
    assert dest is not None
    dest_path = Path(dest)
    assert (dest_path / "SKILL.md").is_file()
    assert (dest_path / ".fast-bertopic-version").read_text(encoding="utf-8") == "9.9.9"
    assert (dest_path / "references" / "api.md").is_file()


def test_same_version_skips_without_overwriting_user_file(tmp_path):
    _skill_install.install("9.9.9", dest_root=str(tmp_path))
    marker = tmp_path / "fast-bertopic" / "user-note.md"
    marker.write_text("keep", encoding="utf-8")
    assert _skill_install.install("9.9.9", dest_root=str(tmp_path)) is None
    assert marker.read_text(encoding="utf-8") == "keep"


def test_version_change_updates_skill_and_preserves_user_file(tmp_path):
    _skill_install.install("1.0.0", dest_root=str(tmp_path))
    marker = tmp_path / "fast-bertopic" / "user-note.md"
    marker.write_text("keep", encoding="utf-8")
    dest = _skill_install.install("1.0.1", dest_root=str(tmp_path))
    assert dest is not None
    assert (Path(dest) / ".fast-bertopic-version").read_text(encoding="utf-8") == "1.0.1"
    assert marker.read_text(encoding="utf-8") == "keep"


def test_env_opt_out_and_force(tmp_path, monkeypatch):
    monkeypatch.setenv("FAST_BERTOPIC_NO_SKILL", "1")
    assert _skill_install.install("2.0.0", dest_root=str(tmp_path)) is None
    monkeypatch.delenv("FAST_BERTOPIC_NO_SKILL")
    first = _skill_install.install("2.0.0", dest_root=str(tmp_path))
    assert first is not None
    assert _skill_install.install("2.0.0", dest_root=str(tmp_path)) is None
    forced = _skill_install.install("2.0.0", dest_root=str(tmp_path), force=True)
    assert forced is not None


def test_skill_frontmatter_is_complete():
    import re

    text = (Path(_skill_install.skill_source()) / "SKILL.md").read_text(encoding="utf-8")
    assert text.startswith("---\n")
    assert "\nname: fast-bertopic\n" in text
    assert f"\nversion: {fast_bertopic.__version__}\n" in text
    assert re.search(r"\ndescription: .+\n", text)


def test_package_data_includes_skill():
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib

    root = Path(__file__).resolve().parents[1]
    metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = metadata["tool"]["setuptools"]["package-data"]["fast_bertopic"]
    assert any("skills/fast-bertopic" in item for item in package_data)
    assert any("references" in item for item in package_data)