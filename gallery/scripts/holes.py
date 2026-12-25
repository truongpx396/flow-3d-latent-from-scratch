"""The surface has holes: a wall is thinner than one cell of the grid."""

import numpy as np
import torch

from flow3d.core.conventions import cell_centers
from flow3d.core.pictures import BLUE, GREY, draw_mesh, make_sheet
from flow3d.core.surface import grid_to_mesh

WALL = 0.03


def bowl(cells: int) -> torch.Tensor:
    """A thin bowl: the lower half of a hollow ball."""
    points = cell_centers(cells)
    shell = (points.norm(dim=-1) - 0.45).abs() - WALL / 2
    return torch.maximum(shell, points[..., 1] - 0.05)


def make():
    """The same bowl on a coarse and on a fine grid."""
    pictures, faces = [], []
    for cells, color in ((24, BLUE), (96, GREY)):
        mesh = grid_to_mesh(bowl(cells))
        faces.append(mesh)
        views = [np.asarray(draw_mesh(mesh, 200, a, t, color)) for a, t in ((35, 35), (35, -20))]
        pictures.append(np.stack(views))
    # Euler's rule: corners - edges + faces is 2 for a closed bowl. Every hole takes away 2.
    coarse, fine = (len(m.vertices) - len(m.faces) // 2 for m in faces)
    assert fine == 2 and coarse < 0, "only the coarse bowl may have holes"
    return make_sheet([
        ("24 cells per side: the wall is thinner than a cell", pictures[0]),
        ("96 cells per side", pictures[1]),
    ])  # fmt: skip
