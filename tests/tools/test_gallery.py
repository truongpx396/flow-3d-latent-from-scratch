"""The gallery shows real failures, and each entry leads to a fix (FR-022, US2.2)."""

import shutil
from pathlib import Path

import build_gallery as gallery
import pytest

ROOT = Path(__file__).resolve().parents[2]
ENTRIES = gallery.read(ROOT)
FIRST_EIGHT = {
    "blob",
    "pure_noise",
    "mirrored",
    "holes",
    "inside_out",
    "floating_pieces",
    "all_alike",
    "copied",
}


def test_the_first_eight_failures_are_there():
    assert {e.id for e in ENTRIES} >= FIRST_EIGHT
    assert gallery.problems(ROOT) == []


def test_every_script_really_causes_its_failure():
    """Each make() proves the failure with its own asserts. One test, so models are shared."""
    for entry in ENTRIES:
        picture = gallery.make_picture(entry, ROOT)
        assert picture.width >= 300 and picture.height >= 200, entry.id


@pytest.fixture
def project(tmp_path):
    """The gallery and the lessons it names, which a test may damage."""
    shutil.copytree(ROOT / "gallery", tmp_path / "gallery")
    (tmp_path / "labs").mkdir()
    for lab in (ROOT / "labs").glob("lab*_*/"):
        (tmp_path / "labs" / lab.name).mkdir()
    for lesson in (ROOT / "chapters").glob("ch*_*/main.py"):
        folder = tmp_path / "chapters" / lesson.parent.name
        folder.mkdir(parents=True)
        shutil.copy(lesson, folder)
    assert gallery.problems(tmp_path) == []
    return tmp_path


@pytest.mark.parametrize(
    "file, old, new, expected",
    [
        ("gallery/entries.toml", 'id = "blob"', 'id = "holes"', "two entries have the id 'holes'"),
        ("gallery/entries.toml", 'cause = "The weight', 'because = "The weight', "unknown field"),
        ("gallery/entries.toml", "looks hollow or black", "looks odd", "out of date"),
        ("gallery/entries.toml", 'fix = "Use a finer', 'fix = "A. B. C. Use a finer', "sentences"),
        ("gallery/entries.toml", 'chapters = ["ch06"]', 'chapters = ["ch99"]', "there is no ch99"),
        ("gallery/entries.toml", 'chapters = ["ch06"]', 'chapters = ["ch01"]', "from 'Pitfalls'"),
        ("chapters/ch07_latent_generator/main.py", "#copied)", "#copies)", "links to 'copies'"),
    ],
)
def test_each_mistake_is_found(project, file, old, new, expected):
    path = project / file
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    found = gallery.problems(project)
    assert any(expected in f for f in found), found


def test_a_missing_picture_is_named(project):
    (project / "gallery" / "images" / "blob.png").unlink()
    assert any("make image images/blob.png" in f for f in gallery.problems(project))
