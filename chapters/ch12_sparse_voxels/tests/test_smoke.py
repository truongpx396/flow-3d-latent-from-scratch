"""The whole lesson runs inside its time limit, and the list really saves memory."""

import importlib.util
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
    assert lesson["gap"] < 1e-5
    cube, short = lesson["cost"][128][:2]
    assert cube > 5 * short, "a fine grid must save much memory"
    assert 3 < lesson["active"][64] / lesson["active"][32] < 5, "active cells grow by about four"
    assert all(0.7 < e < 1.4 for e in lesson["errors"]), "the area predicts the memory"


@pytest.mark.smoke
def test_script():
    spec = importlib.util.spec_from_file_location("ch12_script", CHAPTER / "script.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    saved = script.main(["--objects", "2"])
    assert saved[64] > saved[32]
