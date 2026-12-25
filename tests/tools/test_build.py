"""One source file makes every view of a chapter, and outdated views are found."""

import json

import build_chapters as build
import pytest

MAIN = """# %% [markdown]
# # Tiny lesson
#
# See [the list](../../docs/resources.md) and [the next one](../ch02_next/README.md#start).

# %% tags=["export=flow3d/nn/tiny.py"]
import torch


def double(x: torch.Tensor) -> torch.Tensor:
    \"\"\"Twice x.\"\"\"
    return 2 * x

# %% [markdown]
# Now a program.

# %% tags=["script"]
def main():
    \"\"\"Run it.\"\"\"
    print("hello")

# %% [markdown]
# ## Quiz
#
# <!-- quiz -->
"""
QUIZ = """[[question]]
ask = "What is twice two?"
choices = ["Three", "Four"]
answer = 1
why = ["That is one more.", "Two and two."]
section = "Tiny lesson"
"""


@pytest.fixture
def project(tmp_path):
    chapter = tmp_path / "chapters" / "ch01_tiny"
    chapter.mkdir(parents=True)
    (tmp_path / "flow3d").mkdir()
    (chapter / "main.py").write_text(MAIN, encoding="utf-8")
    (chapter / "quiz.toml").write_text(QUIZ, encoding="utf-8")
    facts = 'status = "drafted"\nlast_verified = 2026-12-25\n'
    (chapter / "chapter.toml").write_text(facts, encoding="utf-8")
    return tmp_path


def run(project, *more):
    return build.main(["--root", str(project), *more])


def test_every_view_is_written(project):
    assert run(project) == 0
    chapter = project / "chapters" / "ch01_tiny"
    book = json.loads((chapter / "main.ipynb").read_text(encoding="utf-8"))
    assert [c["cell_type"] for c in book["cells"]] == ["markdown", "code"] * 2 + ["markdown"]
    library = (project / "flow3d/nn/tiny.py").read_text(encoding="utf-8")
    assert library.startswith("# GENERATED") and "def double" in library
    space: dict = {}
    exec(compile((chapter / "script.py").read_text(encoding="utf-8"), "s", "exec"), space)
    assert "double" not in space and callable(space["main"])


def test_page_shows_date_draft_note_and_folded_quiz(project):
    run(project)
    page = (project / "chapters/ch01_tiny/README.md").read_text(encoding="utf-8")
    assert "Last verified: 2026-12-25" in page and "draft" in page
    assert page.index("What is twice two?") < page.index("<details>") < page.index("B is right")
    assert "A is wrong. That is one more." in page


def test_website_links_point_to_the_right_place(project):
    run(project)
    page = (project / "docs/chapters/ch01_tiny.md").read_text(encoding="utf-8")
    assert "(../resources.md)" in page and "(ch02_next.md#start)" in page


def test_check_finds_a_changed_view_and_a_leftover_file(project, capsys):
    run(project)
    assert run(project, "--check") == 0
    library = project / "flow3d/nn/tiny.py"
    library.write_text(library.read_text(encoding="utf-8") + "x = 1\n", encoding="utf-8")
    (project / "flow3d/nn/old.py").write_text("# GENERATED from chapters/x\n", encoding="utf-8")
    assert run(project, "--check") == 3
    text = capsys.readouterr().out
    assert "out of date: flow3d/nn/tiny.py" in text and "flow3d/nn/old.py: delete it" in text


def test_building_twice_changes_nothing(project):
    run(project)
    files = {p: p.read_bytes() for p in project.rglob("*") if p.is_file()}
    run(project)
    assert files == {p: p.read_bytes() for p in project.rglob("*") if p.is_file()}


def test_two_chapters_cannot_write_the_same_file(project):
    second = project / "chapters" / "ch02_next"
    second.mkdir()
    (second / "main.py").write_text(MAIN, encoding="utf-8")
    with pytest.raises(SystemExit, match="written by both"):
        run(project)


def test_wrong_export_path_is_refused(project):
    main = project / "chapters/ch01_tiny/main.py"
    text = MAIN.replace("export=flow3d/nn/tiny.py", "export=../outside.py")
    main.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit, match="wrong export tag"):
        run(project)
