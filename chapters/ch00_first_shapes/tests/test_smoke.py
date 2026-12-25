"""The whole first lesson runs inside its time limit and makes good shapes."""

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
    assert lesson["report"]["mesh"]["clean_closed_rate"] >= 0.9
    assert lesson["overlap"].mean() > 0.75
    assert len(list(tmp_path.glob("*.glb"))) == 1


def test_milestone_command(tmp_path, capsys):
    from flow3d.cli.main import main

    small = ["train.steps=3", "data.train_shapes=16", "train.batch_size=4", "sample.count=2"]
    small += ["data.test_shapes=8", "train.overfit_first=false"]
    assert main(["milestone", "m1", "--runs", str(tmp_path), *small]) == 0
    assert (tmp_path / "m1-first-shapes" / "gallery").is_dir()
    assert main(["milestone", "m9"]) == 2
    assert "m3" in capsys.readouterr().err, "the message lists the names that exist"
