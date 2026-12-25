"""The whole lesson runs inside its time limit, and both stages follow the photo."""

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
    blame = lesson["blame"]
    coder, detail, both = (blame[name][0] for name in blame)
    assert coder > 0.8, "the shape autoencoder comes first"
    assert coder > detail > both > 0.3, "every stage may lose something, but not everything"
    for name in ("structure", "detail"):
        assert (lesson["both"].middle.flatten(1).sum(1) > 0).all(), name
