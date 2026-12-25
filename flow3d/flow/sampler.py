# GENERATED from chapters/ch04_flow_matching/main.py: edit the chapter, not this file.
"""Library code from chapters/ch04_flow_matching. Its page explains every line."""

import torch


@torch.no_grad()
def euler(model, noise: torch.Tensor, steps: int, condition=None) -> torch.Tensor:
    """Walk from noise to data in equal steps. One look at the model per step."""
    x = noise
    for i in range(steps):
        t = torch.full((len(x),), i / steps, dtype=x.dtype, device=x.device)
        x = x + model(x, t, condition) / steps
    return x


@torch.no_grad()
def heun(model, noise: torch.Tensor, steps: int, condition=None) -> torch.Tensor:
    """Like `euler`, but average the arrows at both ends of each step. Two looks per step."""
    x = noise
    for i in range(steps):
        t = torch.full((len(x),), i / steps, dtype=x.dtype, device=x.device)
        here = model(x, t, condition)
        trial = x + here / steps
        if i + 1 == steps:  # nothing lies beyond t = 1, so finish with a plain step
            return trial
        there = model(trial, t + 1 / steps, condition)
        x = x + (here + there) / 2 / steps
    return x
