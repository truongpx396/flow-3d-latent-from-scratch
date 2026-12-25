"""The four-photo test: fair questions, no leaked answers, and scores checked by hand."""

import csv
import json
import re

import pytest
from PIL import Image

from flow3d.core import human_test
from flow3d.core.human_test import Item, make_page, make_questions, read_items, score


def items(tmp_path=None, groups=("chair", "table"), each=8, colors=2):
    """Objects in two groups. Every shape exists in two colors, and the first color has a render."""
    out = []
    for g, group in enumerate(groups):
        for shape in range(each):
            for color in range(colors):
                name = f"{group}{shape}{'ab'[color]}"
                photo = render = "unused.png"
                if tmp_path:
                    photo, render = tmp_path / f"{name}.png", tmp_path / f"{name}-render.png"
                    Image.new("RGB", (8, 8), (g * 90, shape * 20, color * 90)).save(photo)
                    Image.new("RGB", (8, 8), (9, 9, shape)).save(render)
                out.append(Item(name, group, f"{group}{shape}", photo, None if color else render))
    return out


def test_wrong_photos_come_from_the_same_group_and_show_other_shapes():
    all_items = items()
    by_id = {item.id: item for item in all_items}
    questions = make_questions(all_items, 16)
    assert len({q.item for q in questions}) == 16
    for q in questions:
        shown = [by_id[c] for c in q.choices]
        assert len(shown) == 4 and q.choices[q.right] == q.item
        assert {i.group for i in shown} == {q.group}
        assert len({i.shape for i in shown}) == 4  # so no color variant of the right answer


def test_questions_repeat_with_the_seed_and_ignore_the_order_of_the_list():
    assert make_questions(items(), 10, seed=1) == make_questions(items()[::-1], 10, seed=1)
    assert make_questions(items(), 10, seed=1) != make_questions(items(), 10, seed=2)


def test_the_right_answer_has_no_favorite_place_and_groups_are_even():
    questions = make_questions(items(each=100), 200)
    places = [sum(q.right == i for q in questions) for i in range(4)]
    assert sum(places) == 200 and min(places) > 30  # 50 each on average
    assert sum(q.group == "chair" for q in questions) == 100


def test_too_few_shapes_are_an_error_not_an_easier_test():
    with pytest.raises(ValueError, match="needs 3 other shapes"):
        make_questions(items(each=3), 2)
    with pytest.raises(ValueError, match="only 16 generated shapes"):
        make_questions(items(), 17)


def test_the_page_does_not_give_the_answers_away(tmp_path):
    page = make_page(items(tmp_path), tmp_path / "out", 6).read_text(encoding="utf-8")
    assert "chair" not in page and "right" not in page.split("const questions")[0].split("<h1>")[1]
    shown = json.loads(re.search(r"questions = (\[.*\]);", page).group(1))
    assert len(shown) == 6
    assert all(set(q) == {"render", "photos"} and len(q["photos"]) == 4 for q in shown)
    assert "http" not in page  # it works offline


def answer(folder, path, person, right_count):
    """An answer file with the first `right_count` answers right."""
    key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    chosen = [
        q["right"] if i < right_count else (q["right"] + 1) % 4
        for i, q in enumerate(key["questions"])
    ]
    path.write_text(json.dumps({"test": key["test"], "person": person, "answers": chosen}))
    return path


def test_scores_match_a_count_by_hand(tmp_path):
    make_page(items(tmp_path), tmp_path / "out", 10)
    files = [answer(tmp_path / "out", tmp_path / f"{n}.json", str(n), n) for n in (5, 7, 9)]
    out = score(tmp_path / "out", files)
    assert out["human_match_rate"] == pytest.approx(21 / 30)
    assert 0.3 < out["low"] < 0.7 < out["high"] <= 1
    assert (out["human_raters"], out["outputs"]) == (3, 10)
    everything = [answer(tmp_path / "out", tmp_path / "all.json", "all", 10)]
    perfect = score(tmp_path / "out", everything)
    assert (perfect["low"], perfect["high"]) == (1, 1)


def test_answers_that_cannot_be_counted_are_refused(tmp_path):
    make_page(items(tmp_path), tmp_path / "out", 4)
    good = answer(tmp_path / "out", tmp_path / "a.json", "a", 4)
    with pytest.raises(ValueError, match="already counted"):
        score(tmp_path / "out", [good, good])
    facts = json.loads(good.read_text())
    good.write_text(json.dumps(facts | {"answers": [0, 1, None, 2]}))
    with pytest.raises(ValueError, match="not complete"):
        score(tmp_path / "out", [good])
    good.write_text(json.dumps(facts | {"test": "old"}))
    with pytest.raises(ValueError, match="another test"):
        score(tmp_path / "out", [good])
    with pytest.raises(ValueError, match="no answers"):
        score(tmp_path / "out", [])


def test_from_the_command_line(tmp_path, capsys):
    with open(tmp_path / "items.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "group", "shape", "photo", "render"])
        for i in items(tmp_path):
            writer.writerow(
                [i.id, i.group, i.shape, i.photo.name, i.render.name if i.render else ""]
            )
    assert len(read_items(tmp_path / "items.csv")) == 32
    out = tmp_path / "out"
    assert (
        human_test.main(["make", str(tmp_path / "items.csv"), "--out", str(out), "--count", "10"])
        == 0
    )
    good, bad = (answer(out, tmp_path / f"{n}.json", str(n), n) for n in (6, 5))
    assert human_test.main(["score", str(out), str(good)]) == 0
    assert "goal 60%: reached" in capsys.readouterr().out
    assert human_test.main(["score", str(out), str(bad)]) == 1
    assert human_test.main(["make", str(tmp_path / "none.csv"), "--out", str(out)]) == 2
