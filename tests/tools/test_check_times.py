"""The pages about time: one number has one home, and the pages follow it."""

import build_chapters
import check_times
import pytest

CHAPTER = """id = "{id}"
title = "{title}"
part = "0"
needs_chapters = []
goals = ["Go"]
reading_minutes = 20
study_hours = {{ small = {small}, full = {full} }}
[tracks]
[smoke]
minutes = {minutes}
memory_gb = 1
disk_gb = 1
"""
RUN = '[[small_run]]\nname = "{}"\nlaptop = {}\n'
TRACK = '[[track]]\nid = "{}"\nstudy_hours = {}\n'


@pytest.fixture
def project(tmp_path):
    """Two chapters. The second one has a full-size run, and no time in Colab."""

    def write(name, text):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    one = CHAPTER.format(id="ch00", title="One", small=1.5, full=1.5, minutes=1)
    two = CHAPTER.format(id="ch01", title="Two", small=3, full=6, minutes=3)
    write("chapters/ch00_one/chapter.toml", one)
    write("chapters/ch01_two/chapter.toml", two + "[full]\nhours = 12\n")
    write(
        "docs/targets.toml", RUN.format("ch00", 0.4) + 't4 = "up to 5"\n' + RUN.format("ch01", 2.3)
    )
    write("curriculum/chapters.toml", '[[part]]\nid = "0"\ntitle = "Start"\n')
    write("curriculum/tracks.toml", TRACK.format("laptop", 4.5) + TRACK.format("single_gpu", 7.5))
    block = "before\n<!-- time:start -->\n<!-- time:end -->\nafter\n"
    for page in check_times.PAGES:
        write(page, block)
        write(page, check_times.updated(tmp_path, page))
    return tmp_path


def change(root, name, old, new):
    path = root / name
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")


def test_pages_show_every_time(project):
    assert check_times.problems(project) == []
    table = (project / "docs/roadmap.md").read_text(encoding="utf-8")
    assert "| **0. Start** | **4.5 h** | **7.5 h** | **3 min** |" in table
    assert "README.md) | 1.5 h | 1.5 h | under 1 min | up to 5 min | – |" in table
    assert "README.md) | 3 h | 6 h | 3 min | not measured yet | 12 h |" in table
    assert table.startswith("before") and table.endswith("after\n")
    front = (project / "README.md").read_text(encoding="utf-8")
    assert "about 4.5 hours" in front and "12 more hours" in front


@pytest.mark.parametrize(
    ("name", "old", "new", "text"),
    [
        ("curriculum/tracks.toml", "4.5", "9", "chapters add up to 4.5"),
        ("chapters/ch01_two/chapter.toml", "minutes = 3\n", "minutes = 5\n", "must be 3"),
        ("docs/targets.toml", "up to 5", "quick", "write t4 like"),
        ("docs/targets.toml", "up to 5", "7", "docs/roadmap.md is out of date"),
        (
            "docs/roadmap.md",
            "before",
            "| **0. Start** | 00–01 | Gain | 9 | x |",
            "for part 0, not 7.5",
        ),
    ],
)
def test_numbers_that_do_not_fit_are_named(project, name, old, new, text):
    change(project, name, old, new)
    assert text in " ".join(check_times.problems(project))


def test_a_lesson_shows_its_own_times(project):
    one, two = (
        build_chapters.facts_table(project / "chapters" / n) for n in ("ch00_one", "ch01_two")
    )
    assert "up to 5 minutes, measured with a T4" in one and "about 1.5 hours (estimate)" in one
    assert "not measured yet" in two and "or 6 hours with the full-size work" in two
