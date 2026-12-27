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
    assert time.time() - start < 20 * 60  # hosted machines are slower than a laptop
    assert lesson["difference"] < 1e-5, "a team must train the same model"
    found, expected = lesson["found"], lesson["expected"]
    assert found[32] > found[48] > found[64] > found[96], "larger models must learn more"
    assert 0.6 < found[96] / expected[96] < 1.5, "the small tests must predict the next one"
    tiny, *others = lesson["timing"].values()
    assert tiny > 2 * max(others), "a tiny model must mislead"
    assert lesson["reading"]["shards"] < lesson["reading"]["single files"]
