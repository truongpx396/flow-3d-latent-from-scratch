"""The whole lesson runs inside its time limit, and unseen shapes come back well."""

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
    assert lesson["rebuilt_overlap"] > 0.88, "the set floor for shapes the model has never seen"
    assert lesson["rebuilt_overlap"] > lesson["simple_overlap"][8] + 0.03, "same size, better shapes"


@pytest.mark.smoke
def test_script(tmp_path):
    spec = importlib.util.spec_from_file_location("ch06_script", CHAPTER / "script.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    config = str(CHAPTER / "configs" / "smoke.toml")
    script.main(["--config", config, "--runs", str(tmp_path), "train.autoencoder_steps=10"])
    assert list(tmp_path.glob("*/checkpoints/autoencoder.safetensors"))
