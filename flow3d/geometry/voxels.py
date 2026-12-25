# GENERATED from chapters/ch02_storing_shapes/main.py: edit the chapter, not this file.
"""Library code from chapters/ch02_storing_shapes. Its page explains every line."""

import numpy as np
import torch

from flow3d.core.conventions import Mesh, cell_centers
from flow3d.geometry.inside import signed_distance


def mesh_to_grid(mesh: Mesh, n: int) -> torch.Tensor:
    """Signed distance at every cell center of an n x n x n grid."""
    return signed_distance(cell_centers(n).reshape(-1, 3), mesh).view(n, n, n)


def voxels_to_mesh(full: torch.Tensor) -> Mesh:
    """The outer walls of all full cells, as a mesh made of squares."""
    n, corners = full.shape[0], []
    padded = torch.nn.functional.pad(full, (1,) * 6)  # empty cells all around
    for axis in range(3):
        for side in (0, 1):
            neighbor = torch.roll(padded, 1 - 2 * side, dims=axis)
            wall = torch.nonzero(padded & ~neighbor) - 1  # full here, empty next door
            u, v = (axis + 1) % 3, (axis + 2) % 3
            ring = torch.zeros(4, 3, dtype=torch.long)
            ring[:, axis] = side
            ring[:, u], ring[:, v] = torch.tensor([0, 1, 1, 0]), torch.tensor([0, 0, 1, 1])
            ring = ring if side else ring.flip(0)  # counter-clockwise from outside
            corners.append((wall[:, None] + ring).reshape(-1, 3))
    every = torch.cat(corners)
    points, number = torch.unique(every, dim=0, return_inverse=True)  # share equal corners
    squares = number.view(-1, 4)
    faces = torch.cat([squares[:, [0, 1, 2]], squares[:, [0, 2, 3]]])
    return Mesh(points.numpy().astype(np.float64) / n - 0.5, faces.numpy())
