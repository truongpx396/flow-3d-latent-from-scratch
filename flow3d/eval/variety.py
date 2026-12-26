# GENERATED from chapters/ch18_evaluation/main.py: edit the chapter, not this file.
"""Library code from chapters/ch18_evaluation. Its page explains every line."""

import torch

from flow3d.core.metrics import overlap_matrix


def variety(new: torch.Tensor, real: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compare two sets of distance grids. Both answers hold only zeros and ones.

    covered: (real,) 1 when a real shape is the most similar one for some new shape.
    same_set: (new + real,) 1 when the nearest neighbor of a shape comes from its own set.
    """
    pile = torch.cat([new, real])
    alike = overlap_matrix(pile, pile).fill_diagonal_(-1)  # nobody is a neighbor of itself
    covered = torch.zeros(len(real))
    covered[alike[: len(new), len(new) :].argmax(dim=1)] = 1
    is_new = torch.arange(len(pile)) < len(new)
    return covered, (is_new[alike.argmax(dim=1)] == is_new).float()
