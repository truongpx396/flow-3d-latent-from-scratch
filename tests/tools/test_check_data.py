"""Dataset cards and credits."""

import shutil

import check_data


def copy_of_data(tmp_path):
    shutil.copytree(check_data.ROOT / "data", tmp_path / "data")
    return tmp_path


def test_the_project_data_is_fine():
    assert check_data.problems() == []


def test_a_card_without_a_known_problem_is_reported(tmp_path):
    root = copy_of_data(tmp_path)
    card = root / "data/cards/formula-shapes.md"
    text = card.read_text(encoding="utf-8")
    card.write_text(text.replace("known_problems", "other").replace("CC0-1.0", "CC-BY-NC-4.0"))
    found = " ".join(check_data.problems(root))
    assert "add known_problems" in found and "CC-BY-NC-4.0" in found


def test_a_sample_without_credit_is_reported(tmp_path):
    root = copy_of_data(tmp_path)
    shutil.copy(root / "data/samples/chair.glb", root / "data/samples/stolen.glb")
    (root / "data/samples/table.glb").unlink()
    found = " ".join(check_data.problems(root))
    assert "stolen: no license" in found and "table: is in CREDITS.csv" in found
