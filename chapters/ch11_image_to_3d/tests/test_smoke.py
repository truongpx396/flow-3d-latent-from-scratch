"""The whole lesson runs inside its time limit, and the model follows photos that it has never seen."""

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
    assert lesson["right"] > 0.4 and lesson["right"] > lesson["wrong"] + 0.2, "it must look"
    dial = lesson["dial"]
    assert dial[2][0] > dial[0][0] + 0.2, "guidance brings a better match"
    assert dial[8][1] < dial[1][1], "and less variety"
    assert lesson["agree"]["front"] > lesson["agree"]["side"], "the hidden side is a guess"
    assert lesson["steps"]["all steps"] > max(list(lesson["steps"].values())[1:]) + 0.1


@pytest.mark.smoke
def test_script(tmp_path):
    spec = importlib.util.spec_from_file_location("ch11_script", CHAPTER / "script.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    config = str(CHAPTER / "configs" / "smoke.toml")
    few = ["train.steps=10", "train.autoencoder_steps=10", "train.overfit_first=false", "data.train_shapes=40"]
    script.main(["--config", config, "--runs", str(tmp_path), *few])
    assert list(tmp_path.glob("*/report.json"))
