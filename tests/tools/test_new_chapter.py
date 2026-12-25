"""A new chapter has all files, and only the open TODOs are left to do."""

import shutil
import tomllib
from pathlib import Path

import check_chapters
import new_chapter
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def project(tmp_path):
    """A copy with only what the tool needs."""
    shutil.copytree(ROOT / "templates", tmp_path / "templates")
    shutil.copytree(ROOT / "curriculum", tmp_path / "curriculum")
    return tmp_path


def test_a_chapter_gets_every_field_and_file(project):
    target = new_chapter.create("ch08", "efficient_training", root=project)
    facts = tomllib.loads((target / "chapter.toml").read_text(encoding="utf-8"))
    assert facts["id"] == "ch08" and facts["part"] == "III"
    assert facts["title"] == "Efficient training on one GPU"
    left = "".join(p.read_text(encoding="utf-8") for p in target.rglob("*") if p.is_file())
    assert "@" not in left.replace("@pytest", "")
    made = {"main.ipynb", "README.md", "script.py", "expected/outputs.md"}
    missing = [m for m in check_chapters.check_files(target) if not any(f in m for f in made)]
    assert missing == []
    assert check_chapters.check_unfilled(target)
    assert "TODO(fill): the first concept" in (target / "main.py").read_text(encoding="utf-8")


def test_an_appendix_is_only_a_lesson(project):
    target = new_chapter.create("appC", "cameras", "Cameras", root=project)
    assert sorted(p.name for p in target.iterdir()) == ["chapter.toml", "main.py"]


def test_wrong_input_is_explained(project):
    for name, slug in (("8", "x"), ("ch08", "Big Name"), ("ch77", "x"), ("appC", "x")):
        with pytest.raises(SystemExit, match="error"):
            new_chapter.create(name, slug, root=project)
    new_chapter.create("ch08", "one", root=project)
    with pytest.raises(SystemExit, match="exists already"):
        new_chapter.create("ch08", "two", root=project)
