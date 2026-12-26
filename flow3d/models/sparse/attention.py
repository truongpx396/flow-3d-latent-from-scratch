# GENERATED from chapters/ch12_sparse_voxels/main.py: edit the chapter, not this file.
"""Library code from chapters/ch12_sparse_voxels. Its page explains every line."""

import torch
import torch.nn as nn

from flow3d.models.sparse.tensor import Sparse
from flow3d.nn.set_transformer import SetAttention


def to_rows(x: Sparse) -> tuple[torch.Tensor, torch.Tensor]:
    """One row for each object: values (batch, longest, channels), and a mask of real cells."""
    count = x.counts()
    real = torch.arange(int(count.max()), device=count.device) < count[:, None]
    rows = x.values.new_zeros(*real.shape, x.values.shape[-1])
    rows[real] = x.values  # True places are filled in order, and the list is sorted by object
    return rows, real


def from_rows(rows: torch.Tensor, real: torch.Tensor, like: Sparse) -> Sparse:
    """Back to one long list with the cells of `like`."""
    return like.put(rows[real])


class SparseAttention(nn.Module):
    """Every cell looks at all cells of its own object."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.look = SetAttention(width, heads)

    def forward(self, x: Sparse) -> Sparse:
        """The same cells with new values."""
        rows, real = to_rows(x)
        return from_rows(self.look(rows, real=real), real, x)
