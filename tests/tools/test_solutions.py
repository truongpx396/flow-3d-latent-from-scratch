"""Every worked solution passes the checks that learners run, and the open tasks do not."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHAPTERS = sorted(p.parent for p in ROOT.glob("chapters/*/solutions.py"))


def run(chapter, *words, typed=None):
    return subprocess.run(
        [sys.executable, *words], cwd=chapter, capture_output=True, text=True, timeout=300,
        input=typed,
    )  # fmt: skip


@pytest.mark.parametrize("chapter", CHAPTERS, ids=lambda p: p.name)
def test_solutions_are_correct(chapter):
    done = run(chapter, "solutions.py")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "not " not in done.stdout, done.stdout


@pytest.mark.parametrize("chapter", CHAPTERS, ids=lambda p: p.name)
def test_open_exercises_run_and_say_what_is_left(chapter):
    done = run(chapter, "exercises.py")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "not done yet" in done.stdout and "Traceback" not in done.stderr


@pytest.mark.parametrize("chapter", CHAPTERS, ids=lambda p: p.name)
def test_the_exercise_notebook_runs_too(chapter):
    """A notebook has no file name of its own, and neither has a program from the command line."""
    book = json.loads((chapter / "exercises.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]
    start = "import json, sys; exec(json.loads(sys.stdin.read()), globals())"
    done = run(chapter, "-c", start, typed=json.dumps("\n\n".join(code)))
    assert done.returncode == 0, done.stdout + done.stderr
    assert "not done yet" in done.stdout and "Traceback" not in done.stderr
