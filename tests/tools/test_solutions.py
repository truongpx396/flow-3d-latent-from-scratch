"""Every worked solution passes the checks that learners run, and the open tasks do not."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHAPTERS = sorted(p.parent for p in ROOT.glob("chapters/*/solutions.py"))


def run(chapter, name):
    return subprocess.run(
        [sys.executable, name], cwd=chapter, capture_output=True, text=True, timeout=300
    )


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
