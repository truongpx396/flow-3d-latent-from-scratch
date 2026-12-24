"""The project installs, and its licenses and settings are in place."""

import tomllib
from pathlib import Path

import flow3d

ROOT = Path(__file__).resolve().parents[2]


def test_package_version_matches_the_project_file():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert flow3d.__version__ == project["version"]


def test_code_and_text_licenses_are_present():
    assert "Apache License" in (ROOT / "LICENSE").read_text(encoding="utf-8")
    text = (ROOT / "LICENSE-TEXT").read_text(encoding="utf-8")
    assert "Attribution 4.0 International" in text
    assert "Omni-from-Scratch" in (ROOT / "NOTICE").read_text(encoding="utf-8")


def test_readme_has_a_block_for_the_generated_contents():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert readme.count("<!-- contents:start -->") == 1
    assert readme.count("<!-- contents:end -->") == 1
