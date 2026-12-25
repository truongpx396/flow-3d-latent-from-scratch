"""The whole lesson runs inside its time limit, and the paint follows the photo."""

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
    errors = {name: sum(e.values()) / 3 for name, e in lesson["results"].items()}
    assert errors["rebuilt by the autoencoder"] < 6
    assert errors["painted from the photo"] < 0.85 * errors["painted from a wrong photo"]
    copied = lesson["results"]["copied from an evening photo"]
    assert copied["noon"] > lesson["results"]["rebuilt by the autoencoder"]["noon"] + 5
