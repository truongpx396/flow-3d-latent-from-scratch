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
    # Which objects are noticed differs from one training to the next. The gap between both groups
    # does not: it was 0.63 on one computer and 0.58 on another.
    assert together.mean() > good.mean() + 0.3, "strange objects need far more warnings"
    assert good.mean() < 0.35, "most good photos must pass"
    assert lesson["result"]["seconds"] < 30
    answers = lesson["answers"]
    assert base64.b64decode(answers["chair"]["file"])[:4] == b"glTF"
    assert answers["dog"]["warning"] and "not a picture" in answers["text"]["problem"]
