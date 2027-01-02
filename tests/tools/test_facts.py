"""One failing example for every rule about chapters, targets, tracks, parts and licenses."""

import datetime

import build_contents
import chapter_facts
import check_components
import check_licenses
import check_targets
import check_tracks
import pytest

GOOD = {
    "id": "ch05",
    "title": "A title",
    "part": "II",
    "story": [1],
    "goals": ["Build one", "Test one", "Use one"],
    "needs_chapters": ["ch04", "appA"],
    "needs_artifacts": [],
    "makes_artifacts": [],
    "changes_stage": "none",
    "tracks": dict.fromkeys(check_tracks.IDS, "required"),
    "reading_minutes": 30,
    "study_hours": {"small": 3, "full": 6},
    "smoke": {"minutes": 3, "memory_gb": 1, "disk_gb": 0.1},
    "reused_parts": [],
    "status": "drafted",
    "last_verified": datetime.date(2026, 12, 25),
}


def check(tmp_path, **changes):
    chapter = tmp_path / "chapters" / "ch05_x"
    chapter.mkdir(parents=True, exist_ok=True)
    facts = {k: v for k, v in {**GOOD, **changes}.items() if v is not None}
    return " ".join(chapter_facts.check_facts(chapter, facts, tmp_path))


def test_good_facts_pass(tmp_path):
    assert check(tmp_path) == ""


@pytest.mark.parametrize("field", chapter_facts.FIELDS)
def test_every_field_is_required(tmp_path, field):
    assert f"add {field}" in check(tmp_path, **{field: None})


@pytest.mark.parametrize(
    ("changes", "text"),
    [
        ({"id": "ch06"}, "id must be 'ch05'"),
        ({"title": "x" * 61}, "61 characters"),
        ({"part": "VII"}, "part must be"),
        ({"story": [12]}, "story must"),
        ({"goals": ["Build one"]}, "3 to 6"),
        ({"goals": ["Build one", "Test one", "The basics"]}, "start with a verb"),
        ({"needs_chapters": ["ch07"]}, "earlier chapter"),
        ({"needs_artifacts": ["x"]}, "artifacts/manifest.toml"),
        ({"makes_artifacts": ["x"]}, "artifacts/manifest.toml"),
        ({"changes_stage": "magic"}, "changes_stage"),
        ({"tracks": {"laptop": "required"}}, "tracks must set"),
        ({"reading_minutes": 0}, "reading_minutes"),
        ({"study_hours": None}, "study_hours"),
        ({"study_hours": {"small": 7, "full": 6}}, "small not above full"),
        ({"smoke": {"minutes": 12, "memory_gb": 1, "disk_gb": 1}}, "below 10"),
        ({"smoke": {"minutes": 2}}, "add memory_gb"),
        ({"full": {"hours": 3}}, "full: add hardware"),
        ({"reused_parts": ["x"]}, "components.toml"),
        ({"status": "done"}, "status must"),
        ({"last_verified": "2026-12-25"}, "without quotes"),
        ({"gpu_verified": "yesterday"}, "without quotes"),
        ({"status": "finished"}, "outside_reader"),
        ({"status": "finished"}, "measured target"),
    ],
)
def test_wrong_facts_are_named(tmp_path, changes, text):
    assert text in check(tmp_path, **changes)


def test_finished_chapter_with_estimates_or_gpu_cells(tmp_path):
    reader = {"name": "A reader", "date": datetime.date(2026, 12, 25)}
    chapter = tmp_path / "chapters" / "ch05_x"
    chapter.mkdir(parents=True)
    (chapter / "main.py").write_text('# %% tags=["gpu"]\nx = 1\n', encoding="utf-8")
    (tmp_path / "docs").mkdir()
    target = '[[target]]\nid = "ch05.a"\nowner = "ch05"\nlabel = "{}"\n'
    path = tmp_path / "docs/targets.toml"
    path.write_text(target.format("estimate"), encoding="utf-8")
    text = check(tmp_path, status="finished", outside_reader=reader)
    assert "ch05.a is still an estimate" in text and "gpu_verified" in text
    path.write_text(target.format("measured"), encoding="utf-8")
    done = {"status": "finished", "outside_reader": reader, "gpu_verified": GOOD["last_verified"]}
    assert check(tmp_path, **done) == ""


def test_overdue_after_six_months():
    facts = {**GOOD, "status": "finished"}
    assert not chapter_facts.overdue(facts, datetime.date(2027, 5, 1))
    assert chapter_facts.overdue(facts, datetime.date(2027, 8, 1))


def test_library_files_belong_to_one_chapter_and_look_only_back(tmp_path):
    texts = {
        "ch04_a": '# %% tags=["export=flow3d/nn/a.py"]\nfrom flow3d.nn.b import y\nx = 1\n',
        "ch05_b": '# %% tags=["export=flow3d/nn/b.py"]\nfrom flow3d.nn.a import x\ny = 1\n'
        "# %%\nimport flow3d.nn.lost\nfrom flow3d.core import metrics\n",
    }
    chapters = []
    for name, text in texts.items():
        chapters.append(tmp_path / "chapters" / name)
        chapters[-1].mkdir(parents=True)
        (chapters[-1] / "main.py").write_text(text, encoding="utf-8")
    found = chapter_facts.check_ownership(chapters, tmp_path)
    assert "later chapter" in " ".join(found[chapters[0]]) and len(found[chapters[0]]) == 1
    assert "no chapter writes" in " ".join(found[chapters[1]]) and len(found[chapters[1]]) == 1


TARGET = {
    "id": "ch07.good",
    "owner": "ch07",
    "source": "US1.4",
    "what": "Good shapes",
    "low": 0.5,
    "high": 0.9,
    "unit": "share",
    "label": "measured",
    "run": "m2",
    "hardware": "laptop",
    "date": datetime.date(2026, 12, 25),
}


@pytest.mark.parametrize(
    ("changes", "text"),
    [
        ({"id": "good"}, "ch07.good_samples"),
        ({"owner": "ch08"}, "start with its owner"),
        ({"source": "a friend"}, "SC-007"),
        ({"low": 2}, "low must not"),
        ({"unit": None}, "add unit"),
        ({"high": None}, "add high"),
        ({"label": "sure"}, "estimate or measured"),
        ({"run": None}, "needs run"),
        ({"hardware": None}, "needs hardware"),
        ({"date": None}, "needs date"),
        ({"date": "today"}, "without quotes"),
    ],
)
def test_target_rules(changes, text):
    assert check_targets.check(TARGET) == []
    target = {k: v for k, v in {**TARGET, **changes}.items() if v is not None}
    assert text in " ".join(check_targets.check(target))


def test_target_page_shows_label_and_range():
    text = check_targets.page([TARGET, {**TARGET, "id": "ch07.b", "label": "estimate"}])
    assert "| Good shapes | 50% to 90% | measured | laptop, 2026-12-25 |" in text
    assert "| estimate | not yet |" in text


def test_track_rules(tmp_path):
    folder = tmp_path / "curriculum"
    folder.mkdir()
    text = '[[track]]\nid = "laptop"\nhardware = "x"\nstudy_hours = 0\ncapstone_size = "huge"\n'
    (folder / "tracks.toml").write_text(text, encoding="utf-8")
    found = " ".join(check_tracks.problems(tmp_path))
    for part in ("add audience", "capstone_size", "above 0", "exactly these tracks"):
        assert part in found


def test_component_rules(tmp_path):
    (tmp_path / "flow3d").mkdir()
    text = '[[component]]\nid = "x"\nname = "Net"\nrevision = "main"\nurl = "u"\nlicense = "l"\n'
    text += 'commercial_use = false\nscope = "core"\nreplacement = "r"\n'
    (tmp_path / "flow3d/components.toml").write_text(text, encoding="utf-8")
    found = " ".join(check_components.problems(tmp_path))
    for part in ("add notes", "allow commercial use", "can only be", "exact revision"):
        assert part in found


@pytest.mark.parametrize(
    ("name", "text", "bad"),
    [
        ("diso", "MIT", True),
        ("NVDiffRast", "", True),
        ("x", "CC-BY-NC-4.0", True),
        ("x", "For non-commercial use", True),
        ("x", "License :: OSI Approved :: GNU General Public License v3 (GPLv3)", True),
        ("x", "GNU Affero General Public License", True),
        ("x", "GNU Lesser General Public License v3 (LGPLv3)", False),
        ("x", "MIT", False),
        ("x", "Mozilla Public License 2.0 (MPL 2.0)", False),
    ],
)
def test_license_rules(name, text, bad):
    assert (check_licenses.check_package(name, text) is not None) == bad


def test_contents_link_only_to_finished_chapters(tmp_path):
    (tmp_path / "curriculum").mkdir()
    (tmp_path / "curriculum/chapters.toml").write_text(
        '[release]\nname = "R1"\npreview = true\n[[part]]\nid = "0"\ntitle = "Start"\ngain = "g"\n'
        '[[chapter]]\nid = "ch00"\npart = "0"\ntitle = "One"\nable = "Go"\n'
        '[[chapter]]\nid = "ch01"\npart = "0"\ntitle = "Two"\nable = "Run"\n',
        encoding="utf-8",
    )
    for name, status in (("ch00_one", "finished"), ("ch01_two", "drafted")):
        folder = tmp_path / "chapters" / name
        folder.mkdir(parents=True)
        facts = f'id = "{name[:4]}"\nstatus = "{status}"\nlast_verified = 2026-12-25\n'
        (folder / "chapter.toml").write_text(facts, encoding="utf-8")
    text = build_contents.contents(tmp_path)
    assert "[00 One](chapters/ch00_one/README.md)" in text and "Preview" in text
    assert "| 01 Two | run |  | planned |" in text and "ch01_two" not in text


def test_every_chapter_has_the_times_of_its_small_run(tmp_path):
    test = tmp_path / "chapters/ch01_x/tests/test_smoke.py"
    test.parent.mkdir(parents=True)
    test.write_text("", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    targets = tmp_path / "docs/targets.toml"
    (tmp_path / "docs/hardware-and-cost.md").write_text("| [01 X](x) | 3 |\n", encoding="utf-8")
    targets.write_text("", encoding="utf-8")
    assert "add the minutes of ch01" in check_targets.check_small_runs(tmp_path)[0]
    run = '[[small_run]]\nname = "ch01"\nlaptop = {}\nlinux = 4.5\n'
    targets.write_text(run.format(3), encoding="utf-8")
    assert check_targets.check_small_runs(tmp_path) == []
    table = check_targets.small_run_table(check_targets.small_runs(tmp_path))
    assert "| Chapter 01 | 3 | 4.5 | not yet | not yet |" in table
    targets.write_text(run.format(12), encoding="utf-8")
    slow, different = check_targets.check_small_runs(tmp_path)
    assert "below 10 minutes" in slow and "says 3 minutes for ch01, not 12" in different
