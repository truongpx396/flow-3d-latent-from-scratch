"""The plain training loop behind the simple pipeline.

Chapter 01 teaches this loop step by step. Here it also saves, resumes and keeps a time limit.
Every step gets its own seed, so a resumed run repeats exactly what an unbroken run would do.
"""

import copy
import math
import time
from collections.abc import Callable

import torch
import torch.nn as nn

from flow3d.core.device import set_seed
from flow3d.core.runs import RunFolder, Stopwatch
from flow3d.core.settings import Settings


class TimeIsUp(RuntimeError):
    """The run reached train.max_minutes. It is saved and can be resumed with a higher limit."""


class CannotLearn(RuntimeError):
    """The model could not even learn one tiny batch, so a full run would be a waste."""


def learning_rate(step: int, steps: int, peak: float, warmup: int) -> float:
    """Rise in a straight line, then fall along a cosine to 5% of the peak."""
    progress = step / max(steps, 1)
    return (
        peak
        * min(1.0, (step + 1) / max(warmup, 1))
        * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))
    )


def check_it_can_learn(model: nn.Module, loss: Callable, lr: float, tries: int = 60) -> float:
    """Train a copy on one fixed batch. Returns last loss / first loss."""
    trial = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(trial.parameters(), lr=lr)
    first = last = None
    for _ in range(tries):
        set_seed(0)  # the same batch and the same noise every time
        value = loss(trial, 0)
        optimizer.zero_grad()
        value.backward()
        nn.utils.clip_grad_norm_(trial.parameters(), 1.0)
        optimizer.step()
        first = value.item() if first is None else first
        last = value.item()
    ratio = last / max(first, 1e-12)
    if not ratio < 0.8:
        raise CannotLearn(
            f"after {tries} steps on one batch, the loss only went from {first:.4f} to "
            f"{last:.4f}. Look for a bug before a full run."
        )
    return ratio


def seconds_per_step(model: nn.Module, loss: Callable, tries: int = 3) -> float:
    """Time a few steps on a copy, to estimate the whole run."""
    trial = copy.deepcopy(model)
    loss(trial, 0).backward()  # the first step is always slower, so it does not count
    start = time.perf_counter()
    for step in range(tries):
        loss(trial, step).backward()
    return (time.perf_counter() - start) / tries * 1.1  # 10% for the optimizer


def _pack(model: nn.Module, average: nn.Module, optimizer: torch.optim.Optimizer) -> dict:
    out = {f"model.{k}": v for k, v in model.state_dict().items()}
    out |= {f"average.{k}": v for k, v in average.state_dict().items()}
    for i, state in optimizer.state_dict()["state"].items():
        out |= {f"optimizer.{i}.{k}": torch.as_tensor(v) for k, v in state.items()}
    return out


def _part(tensors: dict, name: str) -> dict:
    return {k[len(name) + 1 :]: v for k, v in tensors.items() if k.startswith(name + ".")}


def averaged_weights(tensors: dict) -> dict:
    """The averaged weights inside a checkpoint. These are the ones to use."""
    return _part(tensors, "average")


def fit(
    run: RunFolder,
    stage: str,
    model: nn.Module,
    loss: Callable[[nn.Module, int], torch.Tensor],
    settings: Settings,
    steps: int,
    card: str,
    say: Callable[[str], None] = print,
) -> nn.Module:
    """Train `model` in place and return it with averaged weights.

    `loss(model, step)` picks a batch and returns one number to make smaller.
    """
    if run.finished(stage):
        tensors, _ = run.load(stage)
        model.load_state_dict(averaged_weights(tensors))
        say(f"  {stage}: already trained, skipping")
        return model
    o, average = settings.optim, copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=o.lr, weight_decay=o.weight_decay)
    start = 0
    if run.checkpoint(stage).exists():
        tensors, facts = run.load(stage)
        start = int(facts["step"])
        model.load_state_dict(_part(tensors, "model"))
        average.load_state_dict(_part(tensors, "average"))
        state: dict[int, dict] = {}
        for key, value in _part(tensors, "optimizer").items():
            index, name = key.split(".", 1)
            state.setdefault(int(index), {})[name] = value
        optimizer.load_state_dict({**optimizer.state_dict(), "state": state})
        run.cut_log(stage, start)
        say(f"  {stage}: continuing from step {start} of {steps}")
    elif settings.train.overfit_first:
        ratio = check_it_can_learn(model, loss, o.lr)
        say(f"  {stage}: one-batch check passed (loss fell to {ratio:.0%})")

    watch, last_save, recent = Stopwatch(run, stage), time.perf_counter(), []

    def save(step: int) -> None:
        run.save(stage, step, _pack(model, average, optimizer), card)
        watch.bank()

    step = start
    try:
        for step in range(start, steps):
            set_seed(settings.run.seed * 1_000_003 + step)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, steps, o.lr, o.warmup_steps)
            value = loss(model, step)
            optimizer.zero_grad()
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                keep = min(0.99, (step + 1) / (step + 10))  # follow quickly at first
                for a, b in zip(average.parameters(), model.parameters(), strict=True):
                    a.lerp_(b, 1 - keep)
            recent.append(value.item())
            if (step + 1) % max(1, steps // 20) == 0 or step + 1 == steps:
                shown = sum(recent) / len(recent)
                run.log(stage, step + 1, loss=round(shown, 6), minutes=round(watch.minutes(), 3))
                say(f"  {stage}: step {step + 1}/{steps}, loss {shown:.4f}")
                recent = []
            if watch.minutes() > settings.train.max_minutes and step + 1 < steps:
                save(step + 1)
                raise TimeIsUp(
                    f"{stage} reached the limit of {settings.train.max_minutes:g} minutes at "
                    f"step {step + 1} of {steps}. It is saved. Resume with a higher "
                    "train.max_minutes, or use fewer steps."
                )
            if time.perf_counter() - last_save > settings.train.save_every_minutes * 60:
                save(step + 1)
                last_save = time.perf_counter()
    except KeyboardInterrupt:
        save(step)
        raise
    save(steps)
    run.finish(stage)
    model.load_state_dict(average.state_dict())
    return model
