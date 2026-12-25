"""The whole lesson runs inside its time limit, and milestone M2 makes good shapes."""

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
    assert lesson["after"]["good"] > 0.5 and lesson["after"]["one piece"] > 0.6
    assert lesson["copies"] < 0.5, "the model must not only repeat its training shapes"


@pytest.mark.smoke
def test_script(tmp_path):
    spec = importlib.util.spec_from_file_location("ch07_script", CHAPTER / "script.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    config = str(CHAPTER / "configs" / "smoke.toml")
    few = ["train.steps=10", "train.autoencoder_steps=10", "train.overfit_first=false"]
    script.main(["--config", config, "--runs", str(tmp_path), *few])
    assert list(tmp_path.glob("*/report.json"))
