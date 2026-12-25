# GENERATED from chapters/ch12_sparse_voxels/main.py: edit the chapter, not this file.
"""Library code from chapters/ch12_sparse_voxels. Its page explains every line."""

from dataclasses import dataclass, replace

import torch


def keys_of(cells: torch.Tensor, size: int) -> torch.Tensor:
    """One number for each cell (object, x, y, z). An empty border keeps the rows apart."""
    wide = size + 2
    b, x, y, z = cells.unbind(-1)
    return ((b * wide + x + 1) * wide + y + 1) * wide + z + 1


@dataclass
class Sparse:
    """Cells with content, for a batch of objects. Sorted, and without duplicates."""

    cells: torch.Tensor  # (count, 4) whole numbers: object, x, y, z
    values: torch.Tensor  # (count, channels)
    size: int  # cells per side of the cube
    batch: int  # number of objects

    def __post_init__(self):
        self.keys = keys_of(self.cells, self.size).contiguous()
        if not (self.keys[1:] > self.keys[:-1]).all():
            raise ValueError("cells must be sorted and must not repeat: use Sparse.of")

    @classmethod
    def of(cls, cells: torch.Tensor, values: torch.Tensor, size: int, batch: int) -> "Sparse":
        """Sort cells that come in any order."""
        order = keys_of(cells, size).argsort()
        return cls(cells[order], values[order], size, batch)

    def put(self, values: torch.Tensor) -> "Sparse":
        """The same cells with new values."""
        return replace(self, values=values)

    def find(self, cells: torch.Tensor) -> torch.Tensor:
        """The row of each wanted cell. Missing cells get the number `len(self)`."""
        wanted = keys_of(cells, self.size).contiguous()
        row = torch.searchsorted(self.keys, wanted).clamp(max=len(self) - 1)
        return torch.where(self.keys[row] == wanted, row, len(self))

    def counts(self) -> torch.Tensor:
        """How many cells each object has."""
        return torch.bincount(self.cells[:, 0], minlength=self.batch)

    def __len__(self) -> int:
        return len(self.cells)


def from_dense(cube: torch.Tensor, keep: torch.Tensor) -> Sparse:
    """Take the cells of a cube (batch, channels, n, n, n) where `keep` (batch, n, n, n) is True."""
    values = cube.movedim(1, -1)[keep]  # True cells are read in order, so the list is sorted
    return Sparse(keep.nonzero(), values, cube.shape[-1], len(cube))


def to_dense(x: Sparse, empty: float = 0.0) -> torch.Tensor:
    """The cube (batch, channels, n, n, n) again. Missing cells get the value `empty`."""
    cube = x.values.new_full((x.batch, *(x.size,) * 3, x.values.shape[-1]), empty)
    cube[tuple(x.cells.T)] = x.values
    return cube.movedim(-1, 1)
