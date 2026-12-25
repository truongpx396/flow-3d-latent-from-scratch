# GENERATED from chapters/ch04_flow_matching/main.py: edit the chapter, not this file.
"""Library code from chapters/ch04_flow_matching. Its page explains every line."""

import torch


def uniform_times(count: int, device=None) -> torch.Tensor:
    """Every time is equally likely."""
    return torch.rand(count, device=device)


def middle_times(count: int, device=None) -> torch.Tensor:
    """Times near 0.5 come up more often. Often called logit-normal sampling."""
    return torch.sigmoid(torch.randn(count, device=device))
