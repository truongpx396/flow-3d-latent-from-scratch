"""The whole lesson runs inside its time limit, and the tools really help."""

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
    assert all(row.same_loss for row in lesson["rows"]), "a tool changed the result"
    assert lesson["start_time"] > 1.3 * lesson["end_time"]  # busy machines measure badly
    assert lesson["thrifty"][1] < lesson["plain"][1] / 5
    adamw, muon = (sum(lesson["results"][n][0][-20:]) / 20 for n in ("AdamW", "Muon"))
    assert muon < adamw


@pytest.mark.smoke
def test_script(tmp_path):
    spec = importlib.util.spec_from_file_location("ch08_script", CHAPTER / "script.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    script.main(["--size", "tiny", "--out", str(tmp_path / "bench.json")])
    assert (tmp_path / "bench.json").exists()


@pytest.mark.gpu
def test_three_times_faster_on_a_graphics_card():
    """SC-010: at least 3 times faster, with the same loss, at the size that fits on the card."""
    import torch

    from flow3d.cli.bench import fitting_size, measure, print_table

    rows = measure("cuda", fitting_size(torch.device("cuda")))
    print_table(rows)
    assert all(row.same_loss for row in rows)
    assert rows[0].seconds > 3 * rows[-1].seconds
