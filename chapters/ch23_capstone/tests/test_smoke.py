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
    assert time.time() - start < 25 * 60  # hosted machines are slower than a laptop
    assert lesson["largest"] == 0, "a continued run must be the same as an unbroken one"
    assert lesson["again"].state == "done"
    assert lesson["tokens"]["packed"] < lesson["tokens"]["plain"] / 3
    assert lesson["speed"]["packed"] < lesson["speed"]["plain"]
    assert lesson["report"]["size"] == "smoke" and lesson["report"]["model"] == "custom"
