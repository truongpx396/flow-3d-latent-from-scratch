"""The monthly report names what is out of date (US9.3, SC-015). No internet."""

import datetime
from pathlib import Path

import maintenance as m

ROOT = Path(__file__).resolve().parents[2]
TODAY = datetime.date(2027, 9, 1)


def chapter(root, name, status, date):
    path = root / "chapters" / name / "chapter.toml"
    path.parent.mkdir(parents=True)
    path.write_text(f'status = "{status}"\nlast_verified = {date}\n', encoding="utf-8")


def test_only_old_finished_chapters_are_listed(tmp_path):
    chapter(tmp_path, "ch01_old", "finished", "2027-01-01")
    chapter(tmp_path, "ch02_new", "finished", "2027-08-01")
    chapter(tmp_path, "ch03_draft", "drafted", "2027-01-01")
    found = m.late_chapters(tmp_path, TODAY)
    assert len(found) == 1 and "ch01_old" in found[0] and "2027-01-01" in found[0]


def test_old_pages_and_pages_without_a_date_are_listed(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/frontier.md").write_text("Last checked: 1 January 2027. x", encoding="utf-8")
    (tmp_path / "docs/resources.md").write_text("# R\n", encoding="utf-8")
    old, undated = m.late_pages(tmp_path, TODAY)
    assert "was last checked on 2027-01-01" in old and "needs a line" in undated


def test_the_watched_pages_have_a_date():
    for name in m.WATCHED:
        assert m.checked_on((ROOT / name).read_text(encoding="utf-8")), name


def test_repositories_models_and_datasets_are_recognized():
    urls = ["https://github.com/a/b/blob/main/x.py", "https://github.com/a/b", "https://a.org/b/c"]
    urls += ["https://huggingface.co/datasets/c/d", "https://huggingface.co/e/f"]
    urls += ["https://huggingface.co/blog/x", "https://huggingface.co/e", "https://github.com/a"]
    names = ["github.com/a/b", "huggingface.co/datasets/c/d", "huggingface.co/e/f"]
    assert m.sources(urls) == names


def test_license_changes_and_new_sources_are_reported():
    known = {"github.com/a/b": "MIT", "github.com/c/d": "MIT", "github.com/s/t": "MIT"}
    now = {"github.com/a/b": "MIT", "github.com/c/d": "custom 12", "github.com/e/f": "none"}
    now["github.com/s/t"] = None  # no answer is not a change
    changed, new = m.changed_licenses(known, {"github.com/a/b": "mit"}, now)
    assert "changed from MIT to custom 12" in changed and "is new, with the license none" in new
    wrong = m.changed_licenses(known, {"github.com/a/b": "Apache-2.0"}, {"github.com/a/b": "MIT"})
    assert len(wrong) == 1 and "says Apache-2.0, its page says MIT" in wrong[0]


def test_accepted_licenses_can_be_read_back_and_survive_silence(tmp_path):
    (tmp_path / "tools").mkdir()
    now = {"github.com/a/b": "MIT", "github.com/c/d": None, "github.com/e/f": None}
    m.write_licenses(tmp_path / m.RECORD, now, {"github.com/c/d": "BSD-3-Clause"})
    assert m.known_licenses(tmp_path) == {"github.com/a/b": "MIT", "github.com/c/d": "BSD-3-Clause"}


def test_every_pretrained_part_has_an_accepted_license():
    known = m.known_licenses(ROOT)
    for source, stated in m.components(ROOT).items():
        assert known[source].lower() == stated.lower()


def test_the_report_and_its_exit_code(tmp_path, monkeypatch):
    chapter(tmp_path, "ch01_old", "finished", "2020-01-01")
    (tmp_path / "docs").mkdir()
    for name in m.WATCHED:
        (tmp_path / name).write_text(f"Last checked: {datetime.date.today()}", encoding="utf-8")
    out = tmp_path / "report.md"
    command = ["--root", str(tmp_path), "--offline", "--output", str(out)]
    assert m.main(command) == 3
    text = out.read_text(encoding="utf-8")
    assert "**1 thing(s) need work.**" in text and "- [ ] `ch01_old`" in text
    (tmp_path / "chapters/ch01_old/chapter.toml").unlink()
    assert m.main(command) == 0 and "Nothing needs work" in out.read_text(encoding="utf-8")
    parts = {"Licenses that changed": ["x"]}
    monkeypatch.setattr(m, "online_parts", lambda root: (parts, {"No clear answer": ["y"]}))
    assert m.main(["--root", str(tmp_path), "--output", str(out)]) == 3
    assert "- [ ] x" in out.read_text(encoding="utf-8")
