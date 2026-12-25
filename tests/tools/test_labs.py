"""Every lab fails before the repair and passes after it. Its page follows the rules (FR-023)."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from labs import common

ROOT = Path(__file__).resolve().parents[2]
LABS = common.folders(ROOT)


def names(folder):
    return folder.name


def test_there_is_a_lab_for_every_part_that_has_chapters():
    assert {common.load(f).part for f in LABS} >= {"0", "I", "II"}
    assert common.problems(ROOT) == []


@pytest.mark.parametrize("folder", LABS, ids=names)
def test_the_check_fails_before_the_repair_and_passes_after_it(folder, tmp_path):
    lab = common.load(folder)
    # A learner may have repaired broken.py in this copy. The saved picture shows the broken state.
    right, message, result = lab.check(lab.code("broken.py"), tmp_path)
    assert not right and message.endswith(".")
    assert result["picture"].width > 200
    right, message, result = lab.check(lab.code("fixed.py"), tmp_path)
    assert right, message


def test_turning_the_faces_is_not_enough_in_lab_1(tmp_path):
    """The tempting quick repair hides the symptom. The check must see through it."""
    lab = common.load(ROOT / "labs" / "lab1_speaking_3d")
    code = lab.code("broken.py")
    read = code.read_stl
    code.read_stl = lambda path: read(path).flipped()
    right, message, _ = lab.check(code, tmp_path)
    assert not right and "arms are in the wrong place" in message


@pytest.fixture
def project(tmp_path):
    """A small project with one chapter and lab 0, which a test may damage."""
    shutil.copytree(
        ROOT / "labs" / "lab0_first_win",
        tmp_path / "labs" / "lab0_first_win",
        ignore=shutil.ignore_patterns("output", "__pycache__"),
    )
    for name in ("ch01_training_loop",):
        (tmp_path / "chapters" / name).mkdir(parents=True)
        shutil.copy(ROOT / "chapters" / name / "chapter.toml", tmp_path / "chapters" / name)
    assert common.problems(tmp_path) == []
    return tmp_path


@pytest.mark.parametrize(
    "file, old, new, expected",
    [
        ("lab.toml", 'part = "0"', 'part = "VII"', "part must be one of"),
        ("lab.toml", 'part = "0"', 'part = "I"', "part 0 has a chapter"),
        ("lab.toml", 'part = "0"\n', "", "missing or unknown entry"),
        ("lab.toml", '["ch01"]', '["ch44"]', "there is no chapter ch44"),
        ("lab.toml", "Does the loss fall from the start?", "It rises.", "must ask a question"),
        ("lab.toml", "the first 20 steps", "the first steps", "README.md is out of date"),
        ("broken.py", "STEPS = 500", "STEPS = 5", "differ in 2 places"),
    ],
)
def test_each_mistake_is_found(project, file, old, new, expected):
    path = project / "labs" / "lab0_first_win" / file
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")
    found = common.problems(project)
    assert any(expected in f for f in found), found


def test_a_missing_file_is_named(project):
    (project / "labs" / "lab0_first_win" / "images" / "symptom.png").unlink()
    assert "labs/lab0_first_win: add images/symptom.png" in common.problems(project)


@pytest.mark.parametrize("folder", LABS, ids=names)
def test_the_page_hides_the_fault_until_the_end(folder):
    lab = common.load(folder)
    page = (folder / "README.md").read_text(encoding="utf-8")
    before, answer = page.split("## The answer")
    assert "<details>" in answer and lab.fault.strip() in answer
    for sentence in lab.fault.strip().split(". "):
        assert sentence not in before
    assert page.count("<summary>Hint</summary>") == len(lab.steps)


def test_the_command_tells_a_learner_what_to_do(monkeypatch):
    """Lab 1 is the fastest, so it stands for all of them. The terminal knows only plain signs."""
    monkeypatch.setenv("PYTHONIOENCODING", "ascii")
    script = ROOT / "labs" / "lab1_speaking_3d" / "run.py"
    broken = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=ROOT)
    assert broken.returncode == 3, broken.stderr
    assert "CHECK FAILED" in broken.stdout and "README.md" in broken.stdout
    assert "swapped" not in broken.stdout  # the answer stays secret
    fixed = subprocess.run(
        [sys.executable, script, "--answer"], capture_output=True, text=True, cwd=ROOT
    )
    assert fixed.returncode == 0, fixed.stderr
    assert "CHECK PASSED" in fixed.stdout and "swapped" in fixed.stdout
