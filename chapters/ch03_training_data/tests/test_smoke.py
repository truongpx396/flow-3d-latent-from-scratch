"""The whole lesson and the script run inside the time limit."""

import importlib.util
import json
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
    assert lesson["after"] > 0.97 and lesson["after"] > lesson["before"] + 0.1


@pytest.mark.smoke
def test_script(tmp_path):
    spec = importlib.util.spec_from_file_location("ch03_script", CHAPTER / "script.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    config = str(CHAPTER / "configs" / "smoke.toml")
    samples = CHAPTER.parents[1] / "data" / "samples"
    script.main(["--config", config, "--out", str(tmp_path), f"data.folder={samples}"])
    assert len(json.loads((tmp_path / "report.json").read_text())["shapes"]) == 11
