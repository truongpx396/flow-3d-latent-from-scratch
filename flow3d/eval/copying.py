# GENERATED from chapters/ch18_evaluation/main.py: edit the chapter, not this file.
"""Library code from chapters/ch18_evaluation. Its page explains every line."""

import torch

from flow3d.core.metrics import overlap_matrix

COPY = 0.95  # two shapes with a higher overlap count as the same shape


def copying(new: torch.Tensor, training: torch.Tensor, real: torch.Tensor) -> dict:
    """How close new shapes come to the training set. Unseen real shapes show what is normal."""
    best = overlap_matrix(new, training).max(dim=1)
    normal = overlap_matrix(real, training).amax(dim=1)
    return {
        "closest": best.values,  # (new,) the overlap with the most similar training shape
        "which": best.indices,  # (new,) the number of that shape
        "copies": (best.values > COPY).float().mean().item(),
        "copies_of_real": (normal > COPY).float().mean().item(),
    }
