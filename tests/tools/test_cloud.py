"""The cloud notebook: safe places for runs, clear failures, and saving when it is stopped."""

import ast
import signal
import sys
import types
from pathlib import Path

import build_chapters
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def lesson(tmp_path, monkeypatch):
    """The functions of the notebook, without running any of its steps."""
    monkeypatch.chdir(tmp_path)
    tree = ast.parse((ROOT / "cloud/run.py").read_text(encoding="utf-8"))
    kept = (ast.FunctionDef, ast.Import, ast.ImportFrom)
    tree.body = [node for node in tree.body if isinstance(node, kept)]
    names = {"CODE": tmp_path, "CHAPTER": "ch04", "TASK": "train"}
    exec(compile(tree, "cloud/run.py", "exec"), names)
    return names


def test_every_service_keeps_runs_outside_the_code(lesson, monkeypatch):
    for name in ("COLAB_RELEASE_TAG", "KAGGLE_KERNEL_RUN_TYPE"):
        monkeypatch.delenv(name, raising=False)
    assert lesson["find_places"]()[0] == "this computer"
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    service, code, runs = lesson["find_places"]()
    assert service == "Kaggle" and runs.as_posix().startswith("/kaggle/working")
    assert not code.as_posix().startswith("/kaggle/working"), "the output would hold the code"


def test_only_training_asks_for_google_drive(lesson, monkeypatch):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release")
    lesson["TASK"] = "lesson"
    service, _, runs = lesson["find_places"]()  # without the package google.colab
    assert service == "Colab" and "drive" not in runs.as_posix()
    for task in ("train", "prepare"):  # both keep something for the next session
        lesson["TASK"] = task
        with pytest.raises(ImportError):
            lesson["find_places"]()


def test_a_failed_connection_to_google_drive_says_what_to_do(lesson, monkeypatch):
    def mount(_):
        raise ValueError("mount failed")

    monkeypatch.setenv("COLAB_RELEASE_TAG", "release")
    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(mount=mount)
    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    with pytest.raises(SystemExit, match="mount failed. Run this cell again"):
        lesson["find_places"]()


def test_the_pictures_of_a_lesson_are_displayed(lesson, tmp_path, monkeypatch):
    folder = tmp_path / "chapters/ch04_flow/output"
    folder.mkdir(parents=True)
    (folder / "noise.png").write_bytes(b"x")
    shown = []
    tools = types.SimpleNamespace(Image=lambda filename: filename, display=shown.append)
    monkeypatch.setitem(sys.modules, "IPython", types.ModuleType("IPython"))
    monkeypatch.setitem(sys.modules, "IPython.display", tools)
    for line in ("[picture] noise.png: Words\n", "[picture] missing.png: Words\n", "step 3\n"):
        lesson["show_picture"](line)
    lesson["show_picture"]("[3D shape] noise.glb: Words\n")
    assert shown == [str(folder / "noise.png")] * 2


def test_earlier_runs_come_back_but_replace_nothing(lesson, tmp_path):
    for name, text in (("old", "from before"), ("same", "from before")):
        (tmp_path / "input/x/flow3d-runs" / name).mkdir(parents=True)
        (tmp_path / "input/x/flow3d-runs" / name / "state.json").write_text(text)
    (tmp_path / "runs/same").mkdir(parents=True)
    (tmp_path / "runs/same/state.json").write_text("newer")
    lesson["bring_back"](tmp_path / "input", tmp_path / "runs")
    assert (tmp_path / "runs/old/state.json").read_text() == "from before"
    assert (tmp_path / "runs/same/state.json").read_text() == "newer"


def test_call_shows_output_and_reports_failure(lesson, capsys):
    assert lesson["call"](sys.executable, "-c", "print('hello')") == 0
    assert "hello" in capsys.readouterr().out
    assert lesson["call"](sys.executable, "-c", "raise SystemExit(4)", check=False) == 4
    with pytest.raises(SystemExit, match="failed"):
        lesson["call"](sys.executable, "-c", "raise SystemExit(4)")


@pytest.mark.skipif(sys.platform == "win32", reason="the notebook runs on Linux machines")
def test_the_stop_button_lets_the_program_save(lesson, monkeypatch, capsys):
    program = (
        "import signal, sys, time\n"
        "def save(*_): print('saved', flush=True); sys.exit(1)\n"
        "signal.signal(signal.SIGTERM, save)\n"
        "print('working')\n"  # without flush: the notebook must show it at once
        "time.sleep(30)\n"
    )
    shown = []

    def press_stop(text="", **_):
        shown.append(text)
        if "working" in text:
            signal.raise_signal(signal.SIGINT)

    lesson["print"] = press_stop
    # A program started in the background of a shell ignores Ctrl+C. A notebook never does.
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            lesson["call"](sys.executable, "-c", program)
    finally:
        signal.signal(signal.SIGINT, before)
    assert "saved" in "".join(shown)


def test_the_notebook_is_up_to_date():
    outputs = build_chapters.render_all(ROOT)
    path = ROOT / "cloud/run.ipynb"
    assert outputs[path] == path.read_text(encoding="utf-8")
