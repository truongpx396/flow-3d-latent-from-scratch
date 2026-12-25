"""Quizzes and exercises follow the data model, section 9, and the messages say what to do."""

import shutil
from pathlib import Path

import build_chapters
import check_practice
import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "chapters" / "ch01_training_loop"
PARTS = ("main.py", "quiz.toml", "exercises.py", "solutions.py")


@pytest.fixture
def chapter(tmp_path):
    """A copy of chapter 01 that a test may damage."""
    folder = tmp_path / "chapters" / SOURCE.name
    folder.mkdir(parents=True)
    for name in PARTS:
        shutil.copy(SOURCE / name, folder / name)
    return folder


def damage(chapter, name, old, new, times=1):
    path = chapter / name
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{old!r} is not in {name}"
    path.write_text(text.replace(old, new, times), encoding="utf-8")
    return check_practice.problems(chapter.parents[1])


def test_the_real_chapters_are_fine():
    assert check_practice.problems(ROOT) == []


def test_a_copy_is_fine(chapter):
    assert check_practice.problems(chapter.parents[1]) == []


@pytest.mark.parametrize(
    "name, old, new, expected",
    [
        ("quiz.toml", "[[question]]\nask", "[[question]]\nask_", "add ask"),
        ("quiz.toml", "answer = 0", "answer = 7", "answer 7"),
        ("quiz.toml", 'section = "Tensors: boxes of numbers"', 'section = "Nowhere"', "Nowhere"),
        ("exercises.py", "(warm-up): one step", "(easy): one step", "easy"),
        ("exercises.py", "<summary>Hint</summary>", "<summary>Help</summary>", "e1: add a hint"),
        ("exercises.py", "ch01.e2 (", "ch01.e9 (", "number"),
        ("exercises.py", '"ch01.e3": lambda', '"ch01.x3": lambda', "ch01.e3"),
        ("solutions.py", "## ch01.e4:", "## ch01.f4:", "ch01.e4: add the worked solution"),
        ("main.py", "| ch01.e2 | warm-up", "| ch01.e2 | core", "ch01.e2"),
    ],
)  # fmt: skip
def test_each_mistake_is_found(chapter, name, old, new, expected):
    found = damage(chapter, name, old, new)
    assert any(expected in f for f in found), found
    assert all(f.startswith("chapters/ch01_training_loop") for f in found)


def test_every_answer_needs_a_reason(chapter):
    text = (chapter / "quiz.toml").read_text(encoding="utf-8")
    start = text.index("why = [") + len("why = [\n")
    end = text.index("\n", start) + 1
    (chapter / "quiz.toml").write_text(text[:start] + text[end:], encoding="utf-8")
    found = check_practice.problems(chapter.parents[1])
    assert any("one reason for each answer" in f for f in found), found


def test_the_right_answers_are_not_always_in_the_same_place(chapter):
    import re

    path = chapter / "quiz.toml"
    path.write_text(re.sub(r"answer = \d", "answer = 1", path.read_text(encoding="utf-8")))
    found = check_practice.problems(chapter.parents[1])
    assert any("always B" in f for f in found), found


def test_the_page_folds_answers_and_links_to_the_section():
    quiz = build_chapters.quiz_markdown(SOURCE)
    assert quiz.count("<details><summary>Show the answer</summary>") == 5
    assert "[Tensors: boxes of numbers](#tensors-boxes-of-numbers)" in quiz
    # A wrong choice says why it is wrong, and only after opening the answer (US2.4).
    first = quiz.split("**Question 2.**")[0]
    assert first.index("<details>") < first.index("is wrong.")
    for line in first.splitlines():
        if "is right." in line:
            assert first.index(line) > first.index("<details>")


@pytest.mark.parametrize(
    "heading, anchor",
    [
        ("Creating or copying?", "creating-or-copying"),
        ("Turned faces, and may you?", "turned-faces-and-may-you"),
        ("A network that knows a chair", "a-network-that-knows-a-chair"),
    ],
)
def test_anchor(heading, anchor):
    assert build_chapters.anchor(heading) == anchor
