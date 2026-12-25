"""The whole lesson runs inside its time limit, and the network has stored the chair."""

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
    assert lesson["match"] > 0.85
    assert len(list(tmp_path.glob("*.png"))) >= 3


@pytest.mark.smoke
def test_script(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("ch01_script", CHAPTER / "script.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    config = str(CHAPTER / "configs" / "smoke.toml")
    script.main(["--config", config, "--runs", str(tmp_path), "train.steps=20"])
    assert list(tmp_path.glob("*/checkpoints/*.safetensors"))
