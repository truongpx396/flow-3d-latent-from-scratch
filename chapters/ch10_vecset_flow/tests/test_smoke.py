"""The whole lesson runs inside its time limit, and the growing set makes good furniture."""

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
    good, whole = lesson["results"]["16, 32, then 64"]
    assert good > 0.6 and whole > 0.6
    assert good > lesson["results"]["64 from the start"][0] - 0.15, "the cheaper way is as good"
    assert lesson["saved"] > 0.1, "a growing set must save time"
    assert lesson["close"].mean() < lesson["test_close"].mean() + 0.03, "no sign of copying"


@pytest.mark.smoke
def test_script(tmp_path):
    spec = importlib.util.spec_from_file_location("ch10_script", CHAPTER / "script.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    config = str(CHAPTER / "configs" / "smoke.toml")
    few = ["train.steps=10", "train.autoencoder_steps=10", "train.overfit_first=false"]
    script.main(["--config", config, "--runs", str(tmp_path), *few])
    assert list(tmp_path.glob("*/report.json"))
