"""Every notebook shows the way to the other notebooks, and all of its links lead somewhere."""

import json
import re
from pathlib import Path

import notebook_menu as menu

ROOT = Path(__file__).resolve().parents[2]
LESSONS = menu.find_lessons(ROOT)
BOOKS = [p for d in ("chapters", "appendix") for p in sorted(ROOT.glob(f"{d}/*/*.ipynb"))]


def texts(path):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "markdown"]


def steps(folder, in_exercises=False):
    here = next(x for x in LESSONS if x.folder.split("/")[-1].startswith(folder))
    return re.sub(r"\]\(\S+?\)", "]", menu.steps(LESSONS, here, in_exercises))


def test_the_line_of_steps_knows_its_neighbors():
    here = "**Ch 04: Flow Matching from Scratch**"
    assert steps("ch04") == (
        f"← [Ch 03] ([Kaggle]) · {here} · [Exercises] ([Kaggle]) · [Ch 05] ([Kaggle]) →"
    )
    assert steps("ch04", in_exercises=True) == (
        "← Back to [Ch 04: Flow Matching from Scratch] ([Kaggle]) · **Exercises** "
        "· [Ch 05] ([Kaggle]) →"
    )


def test_the_first_and_the_last_lesson_have_only_one_neighbor():
    assert "←" not in steps("ch00") and "[Ch 01]" in steps("ch00")
    last = [x for x in LESSONS if x.folder.startswith("chapters/")][-1]
    assert "→" not in steps(last.folder.split("/")[-1])
    assert steps("A_") == "**Appendix A: Tensor Primer** · [Appendix B] ([Kaggle]) →"


def test_every_notebook_has_the_menu_and_its_links_exist():
    assert len(BOOKS) == 2 * len(LESSONS) - 2  # the two appendices have no exercises
    for path in BOOKS:
        first, *_, last = texts(path)
        assert first.startswith("# ") and last in first, "the same line is at both ends"
        assert all(f"{x.number} {x.title}" in first for x in LESSONS), path
        assert first.count("(you are here)") == (path.stem == "main"), path
        for start in (menu.COLAB, menu.KAGGLE, menu.GITHUB):
            for target in re.findall(rf"\({re.escape(start)}/([^)]+)\)", first):
                assert (ROOT / target).exists(), target


def test_exercise_notebooks_speak_of_cells_and_not_of_files():
    books = [p for p in BOOKS if p.stem == "exercises"]
    assert len(books) == len(list(ROOT.glob("chapters/*/exercises.py")))
    for path in books:
        text = "\n".join(texts(path))
        assert "python exercises.py" not in text and "Run this file" not in text, path
        assert "last code cell" in text and "Save a copy in Drive" in text, path


def test_a_new_chapter_without_facts_gets_no_menu(tmp_path):
    cells = [{"kind": "markdown", "source": "# New", "tags": []}]
    assert menu.with_menu(cells, tmp_path, "chapters/ch01_new") == cells
