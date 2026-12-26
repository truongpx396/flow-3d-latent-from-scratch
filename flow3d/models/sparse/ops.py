# GENERATED from chapters/ch12_sparse_voxels/main.py: edit the chapter, not this file.
"""Library code from chapters/ch12_sparse_voxels. Its page explains every line."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.models.sparse.tensor import Sparse

AROUND = torch.cartesian_prod(*[torch.arange(-1, 2)] * 3)  # the 27 steps, from (-1,-1,-1) on


def neighbors(x: Sparse, steps: torch.Tensor = AROUND) -> torch.Tensor:
    """For each cell, the rows of its neighbors: (count, steps). len(x) means "not there"."""
    move = F.pad(steps.to(x.cells.device), (1, 0))  # a step never changes the object
    return x.find(x.cells[:, None] + move)


class SparseConv(nn.Module):
    """A 3 x 3 x 3 convolution that visits only the cells in the list."""

    def __init__(self, channels: int, out: int):
        super().__init__()
        # Same start as nn.Conv3d. Same order as FlexGEMM: out, x, y, z, in.
        start = torch.empty(out, channels, 27)
        nn.init.kaiming_uniform_(start, a=5**0.5)
        self.weight = nn.Parameter(start.transpose(1, 2).reshape(out, 3, 3, 3, channels))
        self.bias = nn.Parameter(torch.zeros(out))

    def forward(self, x: Sparse, near: torch.Tensor | None = None) -> Sparse:
        """near: the answer of `neighbors(x)`, when several layers share it."""
        near = neighbors(x) if near is None else near
        padded = F.pad(x.values, (0, 0, 0, 1))  # one row of zeros for all missing cells
        weight = self.weight.flatten(1, 3)
        out = sum(padded[near[:, k]] @ weight[:, k].T for k in range(27))
        return x.put(out + self.bias)


CORNERS = torch.cartesian_prod(*[torch.arange(2)] * 3)  # the 8 children inside a parent


def down(x: Sparse) -> Sparse:
    """Join 2 x 2 x 2 cells into one. Its values are the average of the cells that exist."""
    halved = torch.cat([x.cells[:, :1], x.cells[:, 1:] // 2], dim=1)
    parents, owner, count = halved.unique(dim=0, return_inverse=True, return_counts=True)
    total = x.values.new_zeros(len(parents), x.values.shape[-1]).index_add(0, owner, x.values)
    return Sparse(parents, total / count[:, None], x.size // 2, x.batch)


def up(x: Sparse, keep: torch.Tensor) -> Sparse:
    """Split each cell into its 8 children. keep: (count, 8), True for children that exist."""
    corners = CORNERS.to(x.cells.device)
    places = 2 * x.cells[:, None, 1:] + corners
    owners = x.cells[:, None, :1].expand(-1, 8, -1)
    values = x.values[:, None].expand(-1, 8, -1)
    return Sparse.of(torch.cat([owners, places], -1)[keep], values[keep], 2 * x.size, x.batch)


def children(coarse: Sparse, fine: Sparse) -> torch.Tensor:
    """Which children of `coarse` exist in `fine`: the `keep` for `up`, (count, 8)."""
    corners = CORNERS.to(coarse.cells.device)
    places = 2 * coarse.cells[:, None, 1:] + corners
    owners = coarse.cells[:, None, :1].expand(-1, 8, -1)
    return fine.find(torch.cat([owners, places], dim=-1)) < len(fine)
