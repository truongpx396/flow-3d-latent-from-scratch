"""What all trial stages share: run folders, a time budget, and stopping and resuming."""

import copy
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from flow3d.core.fit import TimeIsUp, averaged_weights, fit
from flow3d.core.runs import RunFolder
from flow3d.core.settings import from_dict

RUNS = Path("runs")
CARD = "abo-furniture-trial"


def autocast(device: torch.device):
    """Smaller numbers on NVIDIA cards, which is about twice as fast."""
    return torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")


def seconds_each(model: nn.Module, loss, lr: float, tries: int = 12) -> float:
    """Real time of one training step, optimizer and data included."""
    trial = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(trial.parameters(), lr=lr)

    def step(number: int) -> None:
        optimizer.zero_grad()
        loss(trial, number).backward()
        optimizer.step()

    def finished() -> float:
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # the card works on after Python has moved on
        return time.perf_counter()

    for number in range(3):  # the first steps are slower, so they do not count
        step(number)
    start = finished()
    for number in range(tries):
        step(number)
    return (finished() - start) / tries


def started(name: str) -> bool:
    """True when this run exists, finished or not."""
    return (RUNS / name / "state.json").exists()


def train(name: str, model: nn.Module, loss, hours: float, lr: float, check: bool) -> RunFolder:
    """Train for about this many hours, or continue a stopped run. Same command for both.

    `check` first asks whether the loss can fall quickly on one batch. The flow models have their
    own, stronger check, because their loss falls slowly even when all is well.
    """
    if started(name):
        run = RunFolder(RUNS / name)
    else:
        each = seconds_each(model, loss, lr)
        steps = max(1, int(hours * 3600 * 0.95 / each))  # a little time is left for saving
        print(f"{name}: {each:.3f} s per step, so {steps} steps in {hours:g} hours")
        settings = {
            "run": {"name": name, "size": "custom", "seed": 0},
            "train": {"steps": steps, "max_minutes": hours * 60 * 1.1, "overfit_first": check},
            "optim": {"lr": lr, "warmup_steps": min(1000, steps // 10 + 1)},
        }
        run = RunFolder.create(from_dict(settings), RUNS)
    if run.state == "done":
        model.load_state_dict(averaged_weights(run.load("model")[0]))
        return run
    run.set_state("running")
    try:
        fit(run, "model", model, loss, run.settings, run.settings.train.steps, CARD)
    except (KeyboardInterrupt, TimeIsUp):
        run.set_state("stopped")
        raise
    except Exception:
        run.set_state("failed")
        raise
    run.set_state("done")
    if torch.cuda.is_available():
        print(f"{name}: most memory used {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    return run


def load_trained(name: str, model: nn.Module) -> nn.Module:
    """The averaged weights of a finished run."""
    run = RunFolder(RUNS / name)
    if run.state != "done":
        raise SystemExit(f"{name} is not finished yet. Start its command again to continue it.")
    model.load_state_dict(averaged_weights(run.load("model")[0]))
    return model.eval()


def save_scores(name: str, scores: dict, passed: bool) -> None:
    """Write the scores of a stage, and whether it met its target."""
    text = json.dumps({"passed": passed, **scores}, indent=2)
    (RUNS / name / "scores.json").write_text(text + "\n", encoding="utf-8")
    print(f"{name}: {'target met' if passed else 'TARGET MISSED'}\n{text}")


def must_have_passed(name: str) -> None:
    """Constitution V: no generator is trained on an autoencoder that missed its target."""
    path = RUNS / name / "scores.json"
    if not path.exists() or not json.loads(path.read_text(encoding="utf-8"))["passed"]:
        raise SystemExit(f"{name} has not met its target, so nothing may be trained on it.")
