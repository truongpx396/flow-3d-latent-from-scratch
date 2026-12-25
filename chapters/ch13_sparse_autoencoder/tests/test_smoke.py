"""The whole lesson runs inside its time limit, and few tokens are enough."""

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
    overlap, fscore, _ = lesson["sparse_scores"]
    assert overlap > 0.8 and fscore > 0.93, "unseen furniture must come back"
    assert lesson["right"] > 0.94, "the decoder must choose the right children"
    assert lesson["latent"].mask.sum(1).float().mean() < 200, "that is few tokens"
    for name in ("flat board", "wavy sheet"):
        by_distance, by_dual = lesson["agree"][name]
        assert by_dual > 0.95 and by_dual > by_distance + 0.1
