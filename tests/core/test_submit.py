"""flow3d submit: only finished capstone runs, no private folder names, and an honest page."""

import json
import shutil
import tomllib
from pathlib import Path

import pytest

from flow3d.cli import submit
from flow3d.cli.main import main
from flow3d.core.settings import SettingsError

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """A tiny capstone run."""
    runs = tmp_path_factory.mktemp("runs")
    small = ["train.steps=2", "train.autoencoder_steps=2", "train.batch_size=4", "sample.count=2"]
    small += ["data.train_shapes=8", "data.test_shapes=8", "train.overfit_first=false"]
    small += ["decoder.name=simple", "sample.steps=2"]
    assert main(["speedrun", "--size", "smoke", "--runs", str(runs), *small]) == 0
    return runs / "speedrun-smoke"


@pytest.fixture
def project(tmp_path, monkeypatch):
    """An empty project folder with a leaderboard."""
    (tmp_path / "leaderboard").mkdir()
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_an_entry_has_everything(finished, project, capsys):
    assert main(["submit", str(finished / "report.json"), "--name", "mine"]) == 0
    assert "Nothing was sent" in capsys.readouterr().out
    entry = project / "leaderboard/entries/mine"
    report = json.loads((entry / "report.json").read_text(encoding="utf-8"))
    assert report == json.loads((finished / "report.json").read_text(encoding="utf-8"))
    assert all((entry / name).stat().st_size > 0 for name in report["images"])
    assert (
        tomllib.loads((entry / "settings.toml").read_text(encoding="utf-8"))["train"]["steps"] == 2
    )
    page = (project / "LEADERBOARD.md").read_text(encoding="utf-8")
    assert "leaderboard/entries/mine/report.json" in page and page.count("No entry yet.") == 2


def test_the_same_run_replaces_its_entry_and_another_run_does_not(finished, project, capsys):
    assert main(["submit", str(finished), "--name", "mine"]) == 0
    assert main(["submit", str(finished), "--name", "mine"]) == 0
    path = project / "leaderboard/entries/mine/report.json"
    other = json.loads(path.read_text(encoding="utf-8")) | {"settings_sha256": "0" * 64}
    path.write_text(json.dumps(other), encoding="utf-8")
    assert main(["submit", str(finished), "--name", "mine"]) == 2
    assert "another entry" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("change", "text"),
    [
        ({"model": "m1"}, "for the capstone"),
        ({"size": "custom"}, "for the capstone"),
        ({"seed": "one"}, "not a complete report card"),
        ({"settings_sha256": "0" * 64}, "changed after the run"),
        ({"images": ["../secret.png"]}, "not pictures"),
        ({"images": ["settings.toml"]}, "not pictures"),
    ],
)
def test_bad_reports_are_refused(change, text, finished, project, capsys):
    copy = project / "copy"
    shutil.copytree(finished, copy)
    report = json.loads((copy / "report.json").read_text(encoding="utf-8")) | change
    (copy / "report.json").write_text(json.dumps(report), encoding="utf-8")
    assert main(["submit", str(copy)]) == 2
    assert text in capsys.readouterr().err
    assert not (project / "LEADERBOARD.md").exists()


def test_unfinished_runs_and_strange_names_are_refused(finished, project):
    copy = project / "copy"
    shutil.copytree(finished, copy)
    state = json.loads((copy / "state.json").read_text(encoding="utf-8")) | {"state": "stopped"}
    (copy / "state.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(SettingsError, match="not finished"):
        submit.read_run(copy / "report.json")
    for name in ("../up", "My Name", "a"):
        assert main(["submit", str(finished), "--name", name]) == 2


def test_folder_names_lose_the_part_that_shows_a_person():
    settings = {"data": {"pack": "/Users/someone/packs/furniture", "folder": "C:\\Users\\me\\x"},
                "run": {"name": "a/b"}, "train": {"steps": 5}}  # fmt: skip
    assert submit.without_paths(settings) == {
        "data": {"pack": "furniture", "folder": "x"}, "run": {"name": "a/b"}, "train": {"steps": 5}
    }  # fmt: skip


def test_the_page_in_the_repository_is_up_to_date():
    page = (ROOT / "LEADERBOARD.md").read_text(encoding="utf-8")
    assert page == submit.board(ROOT / "leaderboard" / "entries")
