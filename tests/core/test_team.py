"""Several workers: the same model as with one, and all of them stop together."""

import os
import signal
import subprocess
import sys
import time

import pytest
import torch

from flow3d.cli.main import main
from flow3d.core.runs import RunFolder
from flow3d.core.settings import SettingsError, from_dict
from flow3d.core.team import check_team, run_together

STEPS = 24
CONFIG = f"""
[run]
name = "t"
seed = 0
[data]
train_shapes = 64
test_shapes = 8
[generator]
width = 48
layers = 1
heads = 4
[train]
steps = {STEPS}
autoencoder_steps = {STEPS}
batch_size = 8
accumulate = 2
overfit_first = false
[sample]
steps = 4
count = 4
"""


def command(tmp_path, *more):
    """The arguments of a small training on the CPU."""
    config = tmp_path / "small.toml"
    config.write_text(CONFIG, encoding="utf-8")
    base = ["train", "generator", "--config", str(config), "--runs", str(tmp_path / "runs")]
    return [*base, "--device", "cpu", "--yes", *more]


def weights(folder):
    """All averaged weights of a run, in one row."""
    tensors, facts = RunFolder(folder).load("generator")
    assert facts["step"] == str(STEPS)
    return torch.cat([v.flatten() for k, v in sorted(tensors.items()) if k.startswith("average")])


def test_a_team_learns_the_same_as_one_worker(tmp_path):
    """Also when a run changes from a team to one worker in the middle."""
    assert main(command(tmp_path, "run.name=one")) == 0
    assert main(command(tmp_path, "run.name=two", "--workers", "2")) == 0
    cut = command(tmp_path, "run.name=cut", "--workers", "2", "--stop-after", "0.000001")
    assert main(cut) == 1, "the time is over after the first step"
    folder = tmp_path / "runs" / "cut"
    assert RunFolder(folder).state == "stopped"
    assert RunFolder(folder).steps_done("generator") == 1
    assert main(["train", "generator", "--resume", str(folder), "--device", "cpu", "--yes"]) == 0
    one = weights(tmp_path / "runs" / "one")
    for name in ("two", "cut"):
        assert torch.allclose(one, weights(tmp_path / "runs" / name), atol=1e-4)
    steps = [x["step"] for x in RunFolder(tmp_path / "runs" / "two").read_log("generator")]
    assert steps == sorted(set(steps)), "only one worker may write the log"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot send this signal")
def test_a_team_saves_when_it_is_told_to_stop(tmp_path):
    """A cloud machine that shuts down sends the signal to the first program only."""
    often = "train.save_every_minutes=0.01"
    arguments = command(tmp_path, "--workers", "2", "train.steps=1000000", often)
    program = subprocess.Popen([sys.executable, "-m", "flow3d.cli.main", *arguments])
    path, end, seen = tmp_path / "runs" / "t", time.time() + 300, 0
    while time.time() < end and not seen and program.poll() is None:
        time.sleep(0.2)
        if (path / "state.json").exists():
            seen = RunFolder(path).steps_done("generator")
    assert seen, "the generator never started"
    os.kill(program.pid, signal.SIGTERM)
    assert program.wait(60) == 1
    folder = RunFolder(path)
    assert folder.state == "stopped" and folder.steps_done("generator") >= seen


def test_a_crash_is_reported_as_a_failure(tmp_path):
    """One worker breaks. The other must not wait forever, and the run must not look alive."""
    folder = RunFolder.create(from_dict({"run": {"seed": 0}}), tmp_path)
    (folder.path / "settings.toml").write_text("broken", encoding="utf-8")
    with pytest.raises(Exception, match="not valid TOML"):
        run_together(folder.path, "cpu", "t", None, 2)


def test_uneven_teams_are_refused():
    """The message says which settings would work."""
    settings = from_dict({"run": {"seed": 0}, "train": {"batch_size": 64}})
    with pytest.raises(SettingsError, match="train.batch_size=32 train.accumulate=2"):
        check_team(settings, 2, "cpu")
    settings.train.accumulate = 4
    check_team(settings, 2, "cpu")
    with pytest.raises(SettingsError, match="graphics chip"):
        check_team(settings, 2, "mps")
    with pytest.raises(SettingsError):
        check_team(settings, 0, "cpu")
