"""One source file makes every view of a chapter, and outdated views are found."""

import json
import tempfile

import build_chapters as build
import pytest
from run_chapter import tidy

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
    facts = 'title = "Tiny"\npart = "0"\nstatus = "drafted"\nlast_verified = 2026-12-25\n'
    (chapter / "chapter.toml").write_text(facts, encoding="utf-8")
    return tmp_path


def run(project, *more):
    return build.main(["--root", str(project), *more])


def test_every_view_is_written(project):
    assert run(project) == 0
    chapter = project / "chapters" / "ch01_tiny"
    book = json.loads((chapter / "main.ipynb").read_text(encoding="utf-8"))
    kinds = [c["cell_type"][0] for c in book["cells"]]
    # The second cell is for cloud computers, and the last one leads to the next chapter.
    assert "".join(kinds) == "mccmcmm"
    library = (project / "flow3d/nn/tiny.py").read_text(encoding="utf-8")
    assert library.startswith("# GENERATED") and "def double" in library
    space: dict = {}
    exec(compile((chapter / "script.py").read_text(encoding="utf-8"), "s", "exec"), space)
    assert "double" not in space and callable(space["main"])


def test_the_first_cell_gets_the_project_only_on_a_cloud_computer(project, monkeypatch):
    run(project)
    chapter = project / "chapters/ch01_tiny"
    book = json.loads((chapter / "main.ipynb").read_text(encoding="utf-8"))
    cell = next(c for c in book["cells"] if c["cell_type"] == "code")
    source = "".join(cell["source"])
    assert cell["id"] == "cloud" and 'os.chdir(f"{project}/chapters/ch01_tiny")' in source
    asked = []
    monkeypatch.setattr("subprocess.run", lambda words, **_: asked.append(words))
    for name in ("COLAB_RELEASE_TAG", "KAGGLE_KERNEL_RUN_TYPE"):
        monkeypatch.delenv(name, raising=False)
    exec(source, {})
    assert asked == [], "on your own computer it must do nothing"
    page = (chapter / "README.md").read_text(encoding="utf-8")
    assert "blob/main/chapters/ch01_tiny/main.ipynb), or on your own" in page


def test_page_shows_date_draft_note_and_folded_quiz(project):
    run(project)
    page = (project / "chapters/ch01_tiny/README.md").read_text(encoding="utf-8")
    assert "Last verified: 2026-12-25" in page and "draft" in page
    assert page.index("What is twice two?") < page.index("<details>") < page.index("B is right")
    assert "A is wrong. That is one more." in page


def test_website_links_point_to_the_right_place(project):
    run(project, "--site")
    page = (project / "docs/chapters/ch01_tiny.md").read_text(encoding="utf-8")
    assert "(../resources.md)" in page and "(ch02_next.md#start)" in page


def test_recorded_output_appears_until_the_code_changes(project):
    chapter = project / "chapters/ch01_tiny"
    keys = build.cell_keys(build.read_cells(chapter / "main.py"))
    text = f"<!-- cell {keys[1]} -->\n\n```text\nhello\n[picture] a.png: A red ball\n```\n"
    text += f"\n<!-- cell {keys[0]} -->\n\nNo output.\n"
    (chapter / "expected").mkdir()
    (chapter / "expected/outputs.md").write_text(text, encoding="utf-8")
    run(project)
    page = (chapter / "README.md").read_text(encoding="utf-8")
    assert "Expected output:\n\n```text\nhello\n```" in page
    assert "![A red ball](expected/images/a.png)" in page
    main = chapter / "main.py"
    main.write_text(MAIN.replace("2 * x", "x + x"), encoding="utf-8")
    run(project)
    assert "Expected output" not in (chapter / "README.md").read_text(encoding="utf-8")


def test_website_shows_a_shape_that_can_be_turned():
    text = "[![A ring](expected/images/r.png)](expected/images/r.glb)"
    page = build.website_page(text, "chapters/ch01_tiny")
    assert '<model-viewer src="ch01_tiny/r.glb" poster="ch01_tiny/r.png"' in page


def test_website_formats_the_text_of_folded_answers():
    page = build.website_page("<details><summary>Answer</summary>\n\n- A\n", "chapters/ch01_tiny")
    assert page.startswith('<details markdown="1"><summary>Answer</summary>')


@pytest.mark.parametrize(
    "folder, link, expected",
    [
        ("chapters/ch07_x", "../ch06_auto/README.md#scale", "ch06_auto.md#scale"),
        ("chapters/ch07_x", "../../gallery/README.md#blob", "gallery.md#blob"),
        ("chapters/ch07_x", "../../labs/lab2_core/README.md", "lab2_core.md"),
        ("chapters/ch07_x", "../../appendix/A_tensors/README.md", "A_tensors.md"),
        ("labs/lab2_core", "../../chapters/ch07_x/README.md", "ch07_x.md"),
        ("labs/lab2_core", "broken.py", f"{build.REPOSITORY}/labs/lab2_core/broken.py"),
        ("labs", "lab2_core/README.md", "lab2_core.md"),
        ("gallery", "../chapters/ch07_x/README.md", "ch07_x.md"),
        ("gallery", "images/blob.png", "gallery/blob.png"),
        ("gallery", "scripts", f"{build.REPOSITORY}/gallery/scripts"),
        ("gallery", "#blob", "#blob"),
    ],
)
def test_links_between_pages_work_on_the_website(folder, link, expected):
    assert build.website_page(f"[words]({link})", folder) == f"[words]({expected})"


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


def test_recordings_do_not_name_temporary_folders():
    """These names differ on every computer, and they mean nothing to a reader."""
    folder = f"{tempfile.gettempdir()}/tmpar5f_4f8"
    assert tidy(f"taken from {folder}/ch19, done") == "taken from TEMP/ch19, done"
    assert tidy("runs/ch19 stays") == "runs/ch19 stays"


def test_the_first_cell_says_when_a_graphics_card_would_be_wasted():
    def cells(source, *tags):
        return [{"kind": "code", "source": source, "tags": list(tags)}]

    for source in ("run = Pipeline(folder)", "x = 1\nPipeline(a, say=quiet).run()"):
        first = build.with_cloud_cell(cells(source), "chapters/ch01_tiny")[0]["source"]
        assert "Training uses" in first and "needs no graphics card" not in first
    plain = (cells("model(x)"), cells('Pipeline(a, "cpu")'), cells("Pipeline(a)", "script"))
    for lesson in plain:
        first = build.with_cloud_cell(lesson, "chapters/ch01_tiny")[0]["source"]
        assert "needs no graphics card" in first and "Training uses" not in first
        compile(first, "cloud", "exec")
