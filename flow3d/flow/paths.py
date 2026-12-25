# GENERATED from chapters/ch04_flow_matching/main.py: edit the chapter, not this file.
"""Library code from chapters/ch04_flow_matching. Its page explains every line."""

import torch
import torch.nn.functional as F


def _spread(t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Give t, shape (batch,), extra dimensions of size 1, so that it multiplies `like`."""
    return t.view(-1, *[1] * (like.ndim - 1))


def mix(noise: torch.Tensor, data: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """The point at time t on the straight path. t = 0 is noise, t = 1 is data."""
    t = _spread(t, data)
    return (1 - t) * noise + t * data


def velocity_target(noise: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
    """The arrow that leads from the noise to the data."""
    return data - noise


def flow_loss(model, data: torch.Tensor, condition=None, t: torch.Tensor | None = None):
    """How wrong the arrows of `model` are, as one number.

    model(x, t, condition) must return an arrow for every number in x.
    """
    noise = torch.randn_like(data)
    if t is None:
        t = torch.rand(len(data), device=data.device)
    guess = model(mix(noise, data, t), t, condition)
    return F.mse_loss(guess, velocity_target(noise, data))


def noise_from(x: torch.Tensor, velocity: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Where the path started."""
    return x - _spread(t, x) * velocity


def clean_from(x: torch.Tensor, velocity: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Where the path ends."""
    return x + (1 - _spread(t, x)) * velocity


def velocity_from_clean(x, clean, t, least: float = 0.05) -> torch.Tensor:
    """The arrow from x to a guess of the clean data."""
    return (clean - x) / (1 - _spread(t, x)).clamp(min=least)
