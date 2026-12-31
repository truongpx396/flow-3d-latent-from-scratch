"""Each reading rule finds its problem, and leaves good text alone."""

import pytest
import readability as r


def rules(text, name="x.md"):
    return {p.rule for p in r.check_text(name, text.splitlines())}


def cells(text):
    return r.parse_cells(text)


def test_good_text_passes():
    text = "A signed distance field (SDF) stores distances. An SDF is negative inside.\n\n- One.\n"
    assert rules(text) == set()


@pytest.mark.parametrize(
    ("text", "rule"),
    [
        (" ".join(["word"] * 36) + ".", "sentences"),
        ("\n\n".join([" ".join(["word"] * 24) + "."] * 3), "sentences"),
        ("You simply add them.", "words"),
        ("Now just run the cell.", "words"),
        ("The SDF is negative inside.", "abbreviation"),
    ],
)
def test_bad_text_is_found(text, rule):
    assert rules(text) == {rule}


def test_code_tables_formulas_and_links_do_not_count():
    long = " ".join(["WORD"] * 60)
    text = f"```\n{long}\n```\n\n| {long} |\n\n$$\n{long}\n$$\n\nSee [this](http://x/SDF) `SDF`."
    assert rules(text) == set()


def test_just_is_fine_when_it_is_not_an_order():
    assert rules("The point lies just outside the ball.") == set()


def test_code_needs_text_first_small_cells_short_lines_and_docstrings():
    big = "\n".join(["x = 1"] * 41 + ["y = '" + "a" * 100 + "'"])
    found = r.check_code("m.py", cells(f"# %%\n{big}\n\ndef f():\n    return 1\n"))
    assert {p.rule for p in found} == {"text-first", "cell-size", "line-width", "docstring"}


def test_opening_and_recap():
    good = (
        "**In one sentence:** Short.\n\n**Everyday analogy:** One. Two.\n\n## Recap\n\n"
        + "- a\n" * 5
    )
    assert r.check_opening_and_recap("m.py", good) == []
    found = r.check_opening_and_recap("m.py", "# Title\n\n## Recap\n\n- a\n")
    assert len(found) == 3


def test_new_terms_are_bold_and_in_the_glossary(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/glossary.md").write_text(
        "| Term | Meaning | First used |\n|---|---|---|\n"
        "| signed distance field (SDF) | x | [ch02] |\n| vertex | x | [ch02] |\n"
        "| flow | x | [ch04] |\n\n[ch02]: https://a.org/2\n[ch04]: https://a.org/4\n",
        encoding="utf-8",
    )
    assert r.check_file(tmp_path / "docs/glossary.md", tmp_path) == []
    glossary = r.read_glossary(tmp_path)
    assert glossary["flow"] == "ch04"
    good = "A **signed distance field (SDF)** and its **vertices**.\n\n**Try it.** Go."
    assert r.check_terms("m.py", good, "ch02", glossary) == []
    messages = [p.message for p in r.check_terms("m.py", "**splat**", "ch02", glossary)]
    assert len(messages) == 3 and "'splat'" in messages[0]
