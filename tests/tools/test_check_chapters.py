"""The chapter check says what is missing, and the real project passes it."""

from pathlib import Path

import check_chapters as check

ROOT = Path(__file__).resolve().parents[2]


def lesson(order):
    top = "# # T\n#\n# **In one sentence:** S.\n#\n# **Everyday analogy:** A.\n#\n"
    body = "\n".join(
        f"# ## {name}\n#\n" + ("# - a\n" * 5 if name == "Recap" else "# Text.\n") for name in order
    )
    return f"# %% [markdown]\n{top}{body}"


def make(tmp_path, order, stage="none"):
    chapter = tmp_path / "chapters" / "ch01_x"
    chapter.mkdir(parents=True)
    (tmp_path / "flow3d").mkdir()
    (chapter / "main.py").write_text(lesson(order), encoding="utf-8")
    (chapter / "chapter.toml").write_text(f'changes_stage = "{stage}"\n', encoding="utf-8")
    return chapter


GOOD = [*check.SECTIONS[:2], "An idea", *check.SECTIONS[3:]]


def test_sections_in_order_pass(tmp_path):
    assert check.check_sections(make(tmp_path, GOOD)) == []


def test_missing_and_swapped_sections_are_named(tmp_path):
    order = [s for s in GOOD if s != "Pitfalls"]
    order[-1], order[-2] = order[-2], order[-1]
    text = " ".join(check.check_sections(make(tmp_path, order)))
    assert "'## Pitfalls'" in text and "out of order" in text


def test_before_and_after_is_needed_when_a_stage_changes(tmp_path):
    text = " ".join(check.check_sections(make(tmp_path, GOOD, "generator")))
    assert "'## Before and after'" in text


def test_missing_files_unfilled_text_and_undescribed_pictures(tmp_path):
    chapter = make(tmp_path, GOOD)
    path = chapter / "main.py"
    extra = "#\n# ![x](images/a.png) TODO(fill)\n"
    path.write_text(path.read_text(encoding="utf-8") + extra, encoding="utf-8")
    text = "\n".join(check.problems(tmp_path, ["ch01"]))
    for part in ("add quiz.toml", "TODO(fill)", "does not exist", "describe picture"):
        assert part in text


def test_other_checks_are_found_and_run(tmp_path):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/check_extra.py").write_text(
        "def problems(root):\n    return ['broken']\n", encoding="utf-8"
    )
    (tmp_path / "docs").mkdir()
    (tmp_path / "flow3d").mkdir()
    assert check.problems(tmp_path) == ["check_extra: broken"]


def test_the_project_passes():
    assert check.problems(ROOT) == []


def test_a_lesson_outside_the_website_menu_is_named(tmp_path):
    make(tmp_path, GOOD)
    (tmp_path / "zensical.toml").write_text('nav = ["index.md"]\n', encoding="utf-8")
    assert "chapters/ch01_x.md" in check.check_menu(tmp_path)[0]
    (tmp_path / "zensical.toml").write_text('nav = ["chapters/ch01_x.md"]\n', encoding="utf-8")
    assert check.check_menu(tmp_path) == []


def test_two_prices_in_one_text_are_found(tmp_path):
    page = tmp_path / "docs/a.md"
    page.parent.mkdir()
    good = (
        "US\\$1 to US\\$2.\n\n| US$1 | US$2 |\n\nOne US$3. `US$1 US$2`\n\n```text\nUS$1 US$2\n```\n"
    )
    page.write_text(good, encoding="utf-8")
    assert check.check_prices(tmp_path) == []
    page.write_text(good + "Between US$1 and US$2.\n", encoding="utf-8")
    assert len(check.check_prices(tmp_path)) == 1


def test_a_lesson_that_starts_its_own_script_is_named(tmp_path):
    chapter = make(tmp_path, GOOD)
    path = chapter / "main.py"
    text = path.read_text(encoding="utf-8") + '\n\n# %% tags=["script"]\ndef main():\n    pass\n'
    path.write_text(text, encoding="utf-8")
    assert check.check_start(chapter) == []
    path.write_text(text + '\n\nif __name__ == "__main__":\n    main()\n', encoding="utf-8")
    assert "remove the lines" in check.check_start(chapter)[0]
