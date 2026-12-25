"""The whole lesson runs inside its time limit, and the comparisons come out as described."""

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
    good = lesson["results"]
    assert good["clean, middle"][0] > 0.45
    assert good["clean, middle"][0] > good["velocity, middle"][0] - 0.05  # one run can be unlucky
    assert good["no positions"][0] < 0.2


@pytest.mark.smoke
def test_script(tmp_path):
    spec = importlib.util.spec_from_file_location("ch05_script", CHAPTER / "script.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    config = str(CHAPTER / "configs" / "smoke.toml")
    script.main(["--config", config, "--runs", str(tmp_path), "train.steps=20"])
    assert list(tmp_path.glob("*/checkpoints/*.safetensors"))
