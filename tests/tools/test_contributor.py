"""What a contributor sees: each mistake gives a message that says how to repair it (US9)."""

import re
import shutil
from pathlib import Path

import check_chapters
import new_chapter
import pytest
import readability

ROOT = Path(__file__).resolve().parents[2]
CHAPTER = "chapters/ch00_first_shapes"


@pytest.fixture
def project(tmp_path):
    """A copy of the project with one good chapter."""
    skipped = shutil.ignore_patterns("__pycache__", "chapters", "images", "*.js")
    for name in ("curriculum", "templates", "flow3d", "docs"):
        shutil.copytree(ROOT / name, tmp_path / name, ignore=skipped)
    shutil.copytree(ROOT / CHAPTER, tmp_path / CHAPTER, ignore=shutil.ignore_patterns("runs"))
    assert messages(tmp_path) == []
    return tmp_path


def messages(root):
    return check_chapters.problems(root, ["ch00"])


@pytest.mark.parametrize(
    ("file", "hint"),
    [
        ("quiz.toml", "start from templates/chapter/quiz.toml"),
        ("tests/test_smoke.py", "start from templates/chapter/tests/test_smoke.py"),
        ("configs/smoke.toml", "start from templates/chapter/configs/smoke.toml"),
        ("expected/outputs.md", "run python tools/run_chapter.py ch00"),
    ],
)
def test_a_missing_part_is_named_with_its_repair(project, file, hint, capsys):
    (project / CHAPTER / file).unlink()
    assert check_chapters.main(["ch00", "--root", str(project)]) == 3
    said = capsys.readouterr().out
    assert f"{CHAPTER}: add {file}: {hint}" in said


def test_every_hint_names_a_template_that_exists():
    for name in check_chapters.FILES:
        assert name == "expected/outputs.md" or (ROOT / "templates/chapter" / name).exists()


def test_an_outdated_view_says_which_command_to_run(project):
    page = project / CHAPTER / "README.md"
    before = check_chapters.check_views(project)
    main = project / CHAPTER / "main.py"
    text = main.read_text(encoding="utf-8")
    main.write_text(text.replace("# ## Pitfalls", "# A new line.\n#\n# ## Pitfalls"), "utf-8")
    new = [m for m in check_chapters.check_views(project) if m not in before]
    mine = [m for m in new if page.relative_to(project).as_posix() in m]
    assert mine and all("Run: python tools/build_chapters.py" in m for m in mine)


def test_changed_code_must_be_recorded_again(project):
    main = project / CHAPTER / "main.py"
    text = main.read_text(encoding="utf-8")
    start = re.search(r"^# %%(?! \[markdown\]).*\n", text, re.M).end()
    main.write_text(text[:start] + "changed = 1\n" + text[start:], encoding="utf-8")
    assert "Run: python tools/run_chapter.py ch00" in "\n".join(messages(project))


def test_a_fresh_chapter_lists_its_open_places(project):
    new_chapter.create("ch08", "my_topic", root=project)
    said = "\n".join(check_chapters.problems(project, ["ch08"]))
    assert "fill in quiz.toml" in said and "fill in main.py" in said


def test_a_bonus_topic_stays_outside_the_lesson(project):
    chapter = project / CHAPTER
    (chapter / "bonus").mkdir()
    page = chapter / "bonus/more.md"
    page.write_text("# More\n\nThis is a bonus topic. No later chapter needs it.\n", "utf-8")
    assert messages(project) == []
    page.write_text("# More\n\nText.\n", encoding="utf-8")
    assert "begin bonus/more.md with" in "\n".join(messages(project))
    main = chapter / "main.py"
    main.write_text(main.read_text("utf-8") + '\n# %%\nprint(open("bonus/x.py"))\n', "utf-8")
    assert "uses a file from bonus/" in "\n".join(messages(project))


def test_the_guide_is_readable_and_names_only_real_commands():
    guide = ROOT / "CONTRIBUTING.md"
    assert readability.check_file(guide, ROOT) == []
    text = guide.read_text(encoding="utf-8")
    tools = set(re.findall(r"tools/\w+\.py", text))
    assert len(tools) >= 5 and all((ROOT / t).exists() for t in tools)
    for sentence in re.findall(r'"(This is a bonus[^"]+)"', text):
        assert sentence in (ROOT / "tools/check_chapters.py").read_text(encoding="utf-8")
