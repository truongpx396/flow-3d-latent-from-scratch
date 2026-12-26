"""The whole lesson runs inside its time limit, and its files are clean and colored."""

import time
from pathlib import Path

import pytest
import run_chapter

CHAPTER = Path(__file__).resolve().parents[1]


@pytest.mark.smoke
def test_lesson(tmp_path):
    start = time.time()
    lesson, _ = run_chapter.run_lesson(CHAPTER, tmp_path)
    assert time.time() - start < 20 * 60  # hosted machines are slower than a laptop
    assert lesson["closed"] >= 11
    assert lesson["off"] < 0.05
    assert lesson["share"] > 0.9
    assert lesson["error"] < 2
    assert (tmp_path / "chair.glb").read_bytes()[:4] == b"glTF"
