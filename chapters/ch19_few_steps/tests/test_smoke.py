"""The whole lesson runs inside its time limit, and its main claims hold."""

import time
from pathlib import Path

import pytest
import run_chapter

CHAPTER = Path(__file__).resolve().parents[1]


@pytest.mark.smoke
def test_lesson(tmp_path):
    start = time.time()
    lesson, _ = run_chapter.run_lesson(CHAPTER, tmp_path)
    assert time.time() - start < 30 * 60  # hosted machines are slower than a laptop
    dots, results = lesson["dot_scores"], lesson["results"]
    for _, off, on_chair_student, off_student in dots.values():
        assert on_chair_student > 0.85 and off_student < off / 3
    slow, hasty, student = (results[k] for k in (("teacher", 24), ("teacher", 4), ("student", 4)))
    assert student[0] < slow[0] / 2, "the student must be much faster, also with the decoder"
    assert student[1] > hasty[1] + 0.03, "the student must stay closer to the slow teacher"
    assert student[2] > slow[2] - 0.15, "and its shapes must stay good"
