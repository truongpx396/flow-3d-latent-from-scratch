"""The plain training loop behind the simple pipeline.

Chapter 01 teaches this loop step by step. Here it also saves, resumes and keeps a time limit.
Every step gets its own seed, so a resumed run repeats exactly what an unbroken run would do.
"""

import copy
import math
import signal
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch
import torch.nn as nn

from flow3d.core.device import set_seed
from flow3d.core.runs import RunFolder, Stopwatch
from flow3d.core.settings import Settings


class TimeIsUp(RuntimeError):
    """The run reached a time limit. It is saved and can be continued."""


class CannotLearn(RuntimeError):
    """The model could not even learn one tiny batch, so a full run would be a waste."""


@contextmanager
def stop_politely() -> Iterator[Callable[[], bool]]:
    """Turn a stop signal into a question that the loop asks after each step.

    Ctrl+C, a closed terminal and a cloud machine that shuts down all send a signal. The current
    step is finished first, so the saved state is exact. A second Ctrl+C stops at once.
    """
    asked = []

    def remember(number: int, _frame) -> None:
        if asked and number == signal.SIGINT:
            raise KeyboardInterrupt
        asked.append(number)

    before = {}
    if threading.current_thread() is threading.main_thread():  # others cannot receive signals
        for name in ("SIGINT", "SIGTERM", "SIGHUP"):
            number = getattr(signal, name, None)  # Windows has no SIGHUP
            # A signal that is ignored on purpose, as with nohup, stays ignored.
            if number is not None and signal.getsignal(number) not in (signal.SIG_IGN, None):
                before[number] = signal.signal(number, remember)
    try:
        yield lambda: bool(asked)
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


def learning_rate(step: int, steps: int, peak: float, warmup: int) -> float:
    """Rise in a straight line, then fall along a cosine to 5% of the peak."""
    progress = step / max(steps, 1)
    return (
        peak
        * min(1.0, (step + 1) / max(warmup, 1))
        * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))
    )


def check_it_can_learn(
    model: nn.Module, loss: Callable, lr: float, tries: int = 60, precision: str = "fp32"
) -> float:
    """Train a copy on one fixed batch. Returns last loss / first loss."""
    trial = copy.deepcopy(model)
    # This check always uses AdamW. A rate chosen for Muon would be too high for it.
    optimizer = torch.optim.AdamW(trial.parameters(), lr=min(lr, 2e-3))
    first = last = None
    scale = loss_scale(precision)
    for _ in range(tries):
        value = safe_gradients(trial, loss, 0, 1, 0, scale)  # the same batch and noise every time
        nn.utils.clip_grad_norm_(trial.parameters(), 1.0)
        optimizer.step()
        first = value if first is None else first
        last = value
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


def make_optimizer(model: nn.Module, settings: Settings) -> torch.optim.Optimizer:
    """AdamW, or the faster Muon from chapter 08."""
    o = settings.optim
    if o.name == "muon":
        from flow3d.train.optim import Muon

        return Muon(model.parameters(), lr=o.lr, weight_decay=o.weight_decay)
    return torch.optim.AdamW(model.parameters(), lr=o.lr, weight_decay=o.weight_decay)


def speed_up(loss: Callable, settings: Settings) -> Callable:
    """The same loss with the speed-ups that the settings ask for. Chapter 08 explains them."""
    speed = settings.speed
    if speed.precision == "fp32" and not speed.compile and not speed.grad_checkpointing:
        return loss  # nothing to do, and nothing to import
    from flow3d.train.precision import with_speed

    return with_speed(loss, speed)


def loss_scale(precision: str):
    """What keeps fp16 safe. For the other formats, it changes nothing."""
    from flow3d.train.precision import LossScale

    return LossScale(precision)


def add_gradients(
    model: nn.Module, loss: Callable, step: int, parts: int, seed: int = 0, factor: float = 1.0
) -> float:
    """The gradients of one step, worked out in one or more smaller batches. Returns the loss.

    Several workers share the parts, and add up their gradients. Every part has its own random
    numbers, so it does not matter who works it out: the result is the same (chapter 20).
    The gradients are `factor` times too large. Only fp16 needs that (chapter 08).
    """
    from flow3d.train.distributed import sum_gradients, team

    total, (me, workers) = 0.0, team()
    for part in range(me, parts, workers):
        if part > 0:
            set_seed(seed + part * 10**12)
        value = loss(model, step * parts + part) / parts
        (value if factor == 1.0 else value * factor).backward()
        total += value.item()
    return sum_gradients(model, total)


def safe_gradients(model, loss: Callable, step: int, parts: int, seed: int, scale) -> float:
    """The gradients of one step. In fp16, a step with an infinite gradient is done again."""
    while True:
        set_seed(seed)
        model.zero_grad()
        value = add_gradients(model, loss, step, parts, seed, scale.value)
        if scale.restore(model):
            return value


def _pack(model: nn.Module, average: nn.Module, optimizer: torch.optim.Optimizer, scale) -> dict:
    out = {f"model.{k}": v for k, v in model.state_dict().items()}
    out |= {f"average.{k}": v for k, v in average.state_dict().items()}
    for i, state in optimizer.state_dict()["state"].items():
        out |= {f"optimizer.{i}.{k}": torch.as_tensor(v) for k, v in state.items()}
    if scale.on:
        out["scale.both"] = torch.tensor([scale.value, scale.good], dtype=torch.float64)
    return out


def _part(tensors: dict, name: str) -> dict:
    return {k[len(name) + 1 :]: v for k, v in tensors.items() if k.startswith(name + ".")}


def _same_order(optimizer: torch.optim.Optimizer) -> None:
    """Store the notes of the optimizer in the same memory order as their weights.

    A 3D convolution keeps its weights in a special order, and a file does not. The numbers are
    the same, but some computers round the last digit differently when two orders meet.
    """
    for weight, notes in optimizer.state.items():
        for name, value in notes.items():
            if torch.is_tensor(value) and value.shape == weight.shape:
                notes[name] = torch.zeros_like(weight, dtype=value.dtype).copy_(value)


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
    stop_at: float | None = None,
) -> nn.Module:
    """Train `model` in place and return it with averaged weights.

    `loss(model, step)` picks a batch and returns one number to make smaller. `stop_at` is a moment
    of time.perf_counter() at which this session saves and stops, whatever is left to do.
    """
    from flow3d.train.distributed import anybody, team

    saved = run.newest(stage)
    if run.finished(stage) and saved and int(saved[1]["step"]) >= steps:
        model.load_state_dict(averaged_weights(saved[0]))
        say(f"  {stage}: already trained, skipping")
        return model
    o, average = settings.optim, copy.deepcopy(model)
    optimizer = make_optimizer(model, settings)
    precision, device = settings.speed.precision, next(model.parameters()).device
    loss, parts = speed_up(loss, settings), settings.train.accumulate
    scale, start = loss_scale(precision), 0
    if precision == "bf16" and device.type == "cuda":
        from flow3d.train.precision import fast_format

        if fast_format(device) == "fp16":
            say("  this card only imitates bf16, which is slow. Use speed.precision=fp16 here")
    if saved:
        tensors, facts = saved
        start = int(facts["step"])
        model.load_state_dict(_part(tensors, "model"))
        average.load_state_dict(_part(tensors, "average"))
        state: dict[int, dict] = {}
        for key, value in _part(tensors, "optimizer").items():
            index, name = key.split(".", 1)
            state.setdefault(int(index), {})[name] = value
        optimizer.load_state_dict({**optimizer.state_dict(), "state": state})
        _same_order(optimizer)
        if "scale.both" in tensors:
            scale.value, scale.good = tensors["scale.both"].tolist()
        say(f"  {stage}: continuing from step {start} of {steps}")
    elif settings.train.overfit_first:
        ratio = check_it_can_learn(model, loss, o.lr, precision=precision)
        say(f"  {stage}: one-batch check passed (loss fell to {ratio:.0%})")
    run.cut_log(stage, start)  # a killed run may have logged steps that it did not save

    watch, last_save, recent = Stopwatch(run, stage), time.perf_counter(), []

    def save(step: int) -> None:
        run.save(stage, step, _pack(model, average, optimizer, scale), card)
        watch.bank()

    with stop_politely() as asked_to_stop:
        for step in range(start, steps):
            seed = settings.run.seed * 1_000_003 + step
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, steps, o.lr, o.warmup_steps)
            try:
                value = safe_gradients(model, loss, step, parts, seed, scale)
            except KeyboardInterrupt:  # nothing has changed in this step yet
                if team()[1] == 1:  # in a team, the others may be gone already
                    save(step)
                raise
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                keep = min(0.99, (step + 1) / (step + 10))  # follow quickly at first
                for a, b in zip(average.parameters(), model.parameters(), strict=True):
                    a.lerp_(b, 1 - keep)
            recent.append(value)
            if (step + 1) % max(1, steps // 20) == 0 or step + 1 == steps:
                shown = sum(recent) / len(recent)
                run.log(stage, step + 1, loss=round(shown, 6), minutes=round(watch.minutes(), 3))
                say(f"  {stage}: step {step + 1}/{steps}, loss {shown:.4f}")
                recent = []
            left, now = step + 1 < steps, time.perf_counter()
            stop, over, limit, due = anybody(  # several workers must all decide the same
                asked_to_stop(),
                stop_at is not None and now > stop_at,
                watch.minutes() > settings.train.max_minutes,
                now - last_save > settings.train.save_every_minutes * 60,
                device=device,
            )
            if left and stop:
                save(step + 1)
                say(f"  {stage}: saved at step {step + 1} of {steps}")
                raise KeyboardInterrupt
            if left and over:
                save(step + 1)
                raise TimeIsUp(
                    f"this session is over. {stage} is saved at step {step + 1} of {steps}. "
                    "Start the same command again with --continue."
                )
            if left and limit:
                save(step + 1)
                raise TimeIsUp(
                    f"{stage} reached the limit of {settings.train.max_minutes:g} minutes at "
                    f"step {step + 1} of {steps}. It is saved. Resume with a higher "
                    "train.max_minutes, or use fewer steps."
                )
            if due:
                save(step + 1)
                last_save = time.perf_counter()
    save(steps)
    run.finish(stage)
    if asked_to_stop():  # the signal came during the last step
        raise KeyboardInterrupt
    model.load_state_dict(average.state_dict())
    return model
