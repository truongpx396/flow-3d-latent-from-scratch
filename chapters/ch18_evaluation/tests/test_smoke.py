"""The whole lesson runs inside its time limit, and its main claims hold."""

import time
from pathlib import Path

import pytest
import run_chapter

CHAPTER = Path(__file__).resolve().parents[1]


@pytest.mark.smoke
def test_lesson(tmp_path):
    start = time.time()
    lesson, _ = run_chapter.run_lesson(CHAPTER, tmp_path)
    assert time.time() - start < 30 * 60  # hosted machines are slower than a laptop
    table, sets = lesson["table"], lesson["sets"]
    # A missing leg hides behind a good F-score, and "worst" sees it.
    assert table["a leg is missing"]["fscore_2pct"] > 0.9
    assert table["a leg is missing"]["worst"] > 0.2
    assert table["bumpy"]["normal_error_deg"] > 3 * table["the same chair"]["normal_error_deg"]
    assert table["round edges"]["edges"] > 2 * table["the same chair"]["edges"]
    # Copies and holes do not change the variety.
    assert abs(sets["hands out copies"][1] - sets["a perfect model"][1]) < 0.2
    assert sets["hands out copies"][2] == 1 and sets["breaks everything"][3] < 0.7
    assert lesson["right"] > lesson["wrong"] + 0.2
    # One model compared with itself shows no real difference, and more training helps.
    assert all(row["verdict"] == "no real difference" for row in lesson["same"])
    assert any(row["verdict"] == "better" for row in lesson["rows"])
