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
    stored = lesson["stored"]
    assert stored["chairs"].mean() > stored["solids"].mean() + 0.2, "chairs can be stored"
    closest, results = lesson["closest"], lesson["results"]
    assert closest[1.0] > closest[0.0] + 0.25, "the additions must teach the model chairs"
    assert closest[0.0] < closest[0.5] < closest[1.0]
    assert lesson["share"] < 0.05, "with only a small part of the weights"
    assert results["4 chairs"][1] > results["150 chairs"][1] + 0.1, "few objects lead to copies"
    assert abs(results["150 chairs"][1]) < 0.15
    assert lesson["difference"] < 1e-4, "our TripoSG network equals the original"
