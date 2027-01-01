"""Run folders: allowed states, safe files, and an interrupted run that repeats exactly."""

import os
import signal
import time

import pytest
import torch
import torch.nn as nn

from flow3d.core.fit import CannotLearn, TimeIsUp, check_it_can_learn, fit, learning_rate
from flow3d.core.runs import RunFolder, load_checkpoint
from flow3d.core.settings import from_dict

STEPS = 30


def settings(**train):
    return from_dict(
        {
            "run": {"seed": 3, "name": "t"},
            "train": {"steps": STEPS, "overfit_first": False, **train},
            "optim": {"lr": 0.01, "warmup_steps": 5},
        }
    )


def small_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 1))


def fit_a_sum(model, step):
    """Learn to add four numbers. The batch comes from the step's own seed."""
    x = torch.randn(32, 4)
    return ((model(x)[:, 0] - x.sum(1)) ** 2).mean()


def train(folder, loss=fit_a_sum):
    model = small_model()
    fit(folder, "generator", model, loss, folder.settings, STEPS, "card", lambda _: None)
    return model


def test_interrupted_run_ends_with_the_same_weights(tmp_path):
    whole = train(RunFolder.create(settings(), tmp_path / "a"))

    folder = RunFolder.create(settings(), tmp_path / "b")

    def stop_at_17(model, step):
        if step == 17:
            raise KeyboardInterrupt
        return fit_a_sum(model, step)

    with pytest.raises(KeyboardInterrupt):
        train(folder, stop_at_17)
    again = RunFolder(folder.path)  # a new program opens the same folder
    assert load_checkpoint(again.checkpoint("generator"))[1]["step"] == "17"
    resumed = train(again)

    for a, b in zip(whole.parameters(), resumed.parameters(), strict=True):
        assert torch.equal(a, b)
    steps = [line["step"] for line in again.read_log("generator")]
    assert steps == sorted(set(steps)) and steps[-1] == STEPS


def test_an_fp16_run_survives_infinite_gradients_and_a_break(tmp_path):
    def sometimes_too_large(model, step):
        return fit_a_sum(model, step) * (1000 if step in (4, 20) else 1)  # infinite in fp16

    half = settings()
    half.speed.precision = "fp16"
    whole = train(RunFolder.create(half, tmp_path / "a"), sometimes_too_large)
    folder = RunFolder.create(half, tmp_path / "b")

    def stop_at_17(model, step):
        if step == 17:
            raise KeyboardInterrupt
        return sometimes_too_large(model, step)

    with pytest.raises(KeyboardInterrupt):
        train(folder, stop_at_17)
    factor, good = load_checkpoint(folder.checkpoint("generator"))[0]["scale.both"].tolist()
    assert factor < 65536 and good == 13  # smaller since step 4
    resumed = train(RunFolder(folder.path), sometimes_too_large)
    for a, b in zip(whole.parameters(), resumed.parameters(), strict=True):
        assert torch.equal(a, b) and a.isfinite().all()


def test_finished_stage_is_skipped(tmp_path):
    folder = RunFolder.create(settings(), tmp_path)
    first = train(folder)

    def never(model, step):
        raise AssertionError("a finished stage must not train again")

    second = train(RunFolder(folder.path), never)
    for a, b in zip(first.parameters(), second.parameters(), strict=True):
        assert torch.equal(a, b)


def test_time_limit_saves_before_it_stops(tmp_path):
    folder = RunFolder.create(settings(max_minutes=1e-9), tmp_path)
    with pytest.raises(TimeIsUp, match="Resume"):
        train(folder)
    assert folder.checkpoint("generator").exists() and not folder.finished("generator")


def test_a_shutdown_signal_saves_the_whole_step(tmp_path):
    """A cloud machine that shuts down sends a signal. No step may be lost or done twice."""
    whole = train(RunFolder.create(settings(), tmp_path / "a"))
    folder = RunFolder.create(settings(), tmp_path / "b")

    def signal_at_12(model, step):
        if step == 12:
            signal.raise_signal(signal.SIGTERM)
        return fit_a_sum(model, step)

    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(KeyboardInterrupt):
        train(folder, signal_at_12)
    assert signal.getsignal(signal.SIGTERM) == before, "the old behavior must come back"
    assert folder.steps_done("generator") == 13
    for a, b in zip(whole.parameters(), train(folder).parameters(), strict=True):
        assert torch.equal(a, b)


def test_a_signal_in_the_last_step_still_stops_the_run(tmp_path):
    folder = RunFolder.create(settings(), tmp_path)

    def signal_at_the_end(model, step):
        if step == STEPS - 1:
            signal.raise_signal(signal.SIGTERM)
        return fit_a_sum(model, step)

    with pytest.raises(KeyboardInterrupt):
        train(folder, signal_at_the_end)
    assert folder.finished("generator") and folder.steps_done("generator") == STEPS


def test_a_broken_checkpoint_falls_back_to_the_one_before(tmp_path):
    """A cloud disk may hold only half of the newest file."""
    whole = train(RunFolder.create(settings(), tmp_path / "a"))
    folder = RunFolder.create(settings(save_every_minutes=1e-9), tmp_path / "b")
    path = folder.checkpoint("generator")

    def stop_at_20(model, step):
        if step == 20:
            raise KeyboardInterrupt
        return fit_a_sum(model, step)

    with pytest.raises(KeyboardInterrupt):
        train(folder, stop_at_20)  # it saves after every step, and once more at the end
    path.with_name("generator.previous.safetensors").write_bytes(path.read_bytes())
    os.truncate(path, path.stat().st_size // 2)
    assert folder.steps_done("generator") == 20
    for a, b in zip(whole.parameters(), train(folder).parameters(), strict=True):
        assert torch.equal(a, b)
    folder.drop_older()
    assert [p.name for p in path.parent.iterdir()] == ["generator.safetensors"]


def test_half_a_log_line_is_forgotten(tmp_path):
    folder = RunFolder.create(settings(), tmp_path)
    folder.log("generator", 1, loss=0.5)
    with open(folder.path / "log.jsonl", "a", encoding="utf-8") as f:
        f.write('{"stage": "gen')
    folder.cut_log("generator", 1)
    folder.log("generator", 2, loss=0.4)
    assert [x["step"] for x in folder.read_log()] == [1, 2]


def test_a_session_ends_on_time_and_the_next_one_goes_on(tmp_path):
    folder = RunFolder.create(settings(), tmp_path)
    model, quiet = small_model(), lambda _: None
    now = time.perf_counter()
    with pytest.raises(TimeIsUp, match="--continue"):
        fit(folder, "generator", model, fit_a_sum, folder.settings, STEPS, "card", quiet, now)
    assert folder.steps_done("generator") == 1
    train(folder)
    assert folder.finished("generator")


def test_only_sensible_state_changes(tmp_path):
    folder = RunFolder.create(settings(), tmp_path)
    assert folder.state == "created"
    with pytest.raises(ValueError, match="created"):
        folder.set_state("done")
    for state in ("running", "stopped", "running", "failed", "running", "done"):
        folder.set_state(state)
    assert RunFolder(folder.path).state == "done"
    with pytest.raises(ValueError):
        folder.set_state("running")


def test_a_second_run_with_the_same_name_gets_its_own_folder(tmp_path):
    a, b = (RunFolder.create(settings(), tmp_path) for _ in range(2))
    assert (a.path.name, b.path.name) == ("t", "t-2")


def test_checkpoint_keeps_its_facts(tmp_path):
    folder = RunFolder.create(settings(), tmp_path)
    shared = torch.arange(6.0)
    path = folder.save("x", 5, {"a": shared, "b": shared.view(2, 3)}, "formula-shapes")
    tensors, facts = load_checkpoint(path)
    assert torch.equal(tensors["b"], shared.view(2, 3))
    assert facts["step"] == "5" and facts["data_card"] == "formula-shapes"
    assert facts["settings_sha256"] == folder.settings.sha256()


def test_folder_without_a_run_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="not a run folder"):
        RunFolder(tmp_path)


def test_one_batch_check_catches_a_model_that_cannot_learn():
    assert check_it_can_learn(small_model(), fit_a_sum, 0.01) < 0.8
    with pytest.raises(CannotLearn, match="one batch"):
        check_it_can_learn(small_model(), lambda m, s: 0 * m(torch.ones(1, 4)).sum() + 1, 0.01)


def test_learning_rate_rises_then_falls():
    rates = [learning_rate(s, 100, 1.0, 10) for s in range(100)]
    assert rates[0] < rates[5] < max(rates) and rates[-1] < 0.1
    assert 0.9 < max(rates) <= 1.0
