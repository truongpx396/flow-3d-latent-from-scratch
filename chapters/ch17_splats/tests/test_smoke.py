"""The whole lesson runs inside its time limit, and the splats look like the objects."""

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
    assert lesson["apart"] < 0.02
    assert lesson["one_object"] < 0.01
    assert lesson["decoded"] < 0.025, "an empty picture would be wrong by about 0.1"
    assert lesson["change"] < 0.02
    assert b"f_dc_0" in (tmp_path / "splats.ply").read_bytes()[:600]
