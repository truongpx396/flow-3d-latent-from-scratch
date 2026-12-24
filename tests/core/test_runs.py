"""Run folders: allowed states, safe files, and an interrupted run that repeats exactly."""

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
