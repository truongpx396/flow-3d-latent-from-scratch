"""Tell learners what a run needs before it starts, and let them stop."""

import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch.nn as nn


class Declined(RuntimeError):
    """The learner chose not to start."""


class NotEnoughDisk(RuntimeError):
    """The disk has too little free space."""


ASK_ABOVE_MINUTES = 10


@dataclass
class Estimate:
    """What a run is expected to need."""

    minutes: float
    memory_gb: float
    disk_gb: float
    usd: float = 0.0
    stages: dict[str, float] = field(default_factory=dict)  # minutes of each stage

    def lines(self) -> list[str]:
        """Plain text for the screen."""
        if self.minutes < 90:
            time = f"about {max(1, round(self.minutes))} min"
        else:
            time = f"about {self.minutes / 60:.1f} h"
        cost = f"about US${self.usd:.2f}" if self.usd else "nothing (your own computer)"
        return [
            f"  time:   {time}",
            f"  memory: about {self.memory_gb:.1f} GB",
            f"  disk:   about {self.disk_gb:.2f} GB",
            f"  cost:   {cost}",
        ]


def from_steps(
    seconds_per_step: float, steps: int, model: nn.Module, data_bytes: int, usd_per_hour: float = 0
) -> Estimate:
    """Estimate a run from a few timed steps."""
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    minutes = seconds_per_step * steps / 60
    # Weights, gradients, two optimizer values, the average, plus Python and PyTorch themselves.
    memory = (5 * weights + 2 * data_bytes) / 1e9 + 0.7
    # A checkpoint holds four copies of the weights, and the one before it is kept as well.
    return Estimate(minutes, memory, 8 * weights / 1e9 + 0.01, minutes / 60 * usd_per_hour)


def confirm(
    estimate: Estimate,
    folder: Path,
    yes: bool = False,
    say: Callable[[str], None] = print,
    ask: Callable[[str], str] | None = None,
) -> None:
    """Show the estimate. Ask first when the run is long or costs money."""
    say("This run needs (estimate):")
    for line in estimate.lines():
        say(line)
    free = shutil.disk_usage(next(p for p in [folder, *folder.resolve().parents] if p.exists()))
    if free.free < estimate.disk_gb * 1e9:
        raise NotEnoughDisk(
            f"the run needs {estimate.disk_gb:.1f} GB of disk, but only {free.free / 1e9:.1f} GB "
            "is free. Delete old folders in runs/, or choose another disk with --runs."
        )
    if yes or (estimate.minutes < ASK_ABOVE_MINUTES and not estimate.usd):
        return
    if ask is None:
        if not sys.stdin.isatty():
            raise Declined("this run is long, and there is no one to ask. Add --yes to start it.")
        ask = input
    if ask("Start? [y/N] ").strip().lower() not in ("y", "yes"):
        raise Declined("stopped before the run started. Nothing was changed.")
