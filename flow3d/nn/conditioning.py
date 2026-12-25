# GENERATED from chapters/ch05_transformer/main.py: edit the chapter, not this file.
"""Library code from chapters/ch05_transformer. Its page explains every line."""

import math

import torch
import torch.nn as nn


def time_waves(t: torch.Tensor, count: int) -> torch.Tensor:
    """Turn times (batch,) into waves of many speeds (batch, count)."""
    speeds = torch.exp(torch.linspace(0, math.log(1000), count // 2, device=t.device))
    angle = t[:, None] * speeds
    return torch.cat([angle.sin(), angle.cos()], dim=-1)


class Clock(nn.Module):
    """Turns a time into one row of numbers."""

    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: (batch,). Returns (batch, width)."""
        return self.net(time_waves(t, 64))


class LabelTable(nn.Module):
    """One learned row for each label, and one more for "no label"."""

    def __init__(self, labels: int, width: int):
        super().__init__()
        self.nothing = labels
        self.rows = nn.Embedding(labels + 1, width)

    def forward(self, label: torch.Tensor) -> torch.Tensor:
        """label: (batch,) whole numbers. Returns (batch, width)."""
        return self.rows(label)
