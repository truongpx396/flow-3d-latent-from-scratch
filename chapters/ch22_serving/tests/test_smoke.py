"""The whole lesson runs inside its time limit, and its main claims hold."""

import base64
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
    assert lesson["difference"] == 0
    together, good = lesson["found"][2], lesson["good"][2]
    assert (together > 0.5).sum() >= 5, "most strange objects need a warning"
    assert good.mean() < 0.35, "most good photos must pass"
    assert lesson["result"]["seconds"] < 30
    answers = lesson["answers"]
    assert base64.b64decode(answers["chair"]["file"])[:4] == b"glTF"
    assert answers["dog"]["warning"] and "not a picture" in answers["text"]["problem"]
