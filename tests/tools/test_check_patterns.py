"""The habits page points to code that exists, also after the code has moved (FR-053)."""

import shutil
from pathlib import Path

import check_patterns as patterns
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def project(tmp_path):
    """The page and the code it links to."""
    page = ROOT / "docs" / "patterns.md"
    files = {f for _, f, _ in patterns.LINK.findall(page.read_text(encoding="utf-8"))}
    lessons = [p.relative_to(ROOT).as_posix() for p in ROOT.glob("chapters/ch*_*/main.py")]
    for name in [*files, *lessons, "docs/patterns.md"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, tmp_path / name)
    assert patterns.problems(tmp_path) == []
    return tmp_path


def test_moved_code_is_found_and_corrected(project):
    path = project / "flow3d" / "core" / "fit.py"
    path.write_text("# a new line\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    assert any("check_it_can_learn is in line" in p for p in patterns.problems(project))
    patterns.write(project)
    assert patterns.problems(project) == []


def test_removed_code_is_found(project):
    (project / "flow3d" / "core" / "estimate.py").unlink()
    assert any("does not contain from_steps" in p for p in patterns.problems(project))


def test_planned_chapters_are_marked(project):
    page = project / "docs" / "patterns.md"
    text = page.read_text(encoding="utf-8")
    page.write_text(text.replace("chapter 20 (planned)", "chapter 20"), encoding="utf-8")
    assert any("is not written yet, so add" in p for p in patterns.problems(project))
    page.write_text(text.replace("chapter 02", "chapter 02 (planned)"), encoding="utf-8")
    assert any("exists now, so remove" in p for p in patterns.problems(project))


def test_a_missing_habit_is_found(project):
    page = project / "docs" / "patterns.md"
    page.write_text(page.read_text(encoding="utf-8").split("## 10.")[0], encoding="utf-8")
    assert "describe 10 habits, not 9" in patterns.problems(project)
