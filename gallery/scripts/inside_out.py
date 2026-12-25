"""The shape looks hollow: all its faces point inward."""

import numpy as np
import torch

from flow3d.core.conventions import signed_volume
from flow3d.core.pictures import BLUE, GREY, draw_mesh, make_sheet
from flow3d.core.surface import grid_to_mesh
from flow3d.simple.shapes import distance_grids, random_shapes


def make():
    """Three shapes with their faces turned around, and as they should be."""
    kinds = random_shapes(3, 0)
    kinds.family = torch.tensor([1, 2, 3])  # a box, a cylinder and a ring
    kinds.axis = torch.tensor([1, 1, 1])  # all of them upright
    rows, chosen = [], [grid_to_mesh(g) for g in distance_grids(kinds, 48)]
    for words, meshes, color in (
        ("faces point inward", [m.flipped() for m in chosen], BLUE),
        ("faces point outward", chosen, GREY),
    ):
        sign = -1 if color == BLUE else 1
        assert all(sign * signed_volume(m) > 0 for m in meshes)
        rows.append((words, np.stack([np.asarray(draw_mesh(m, 190, color=color)) for m in meshes])))
    return make_sheet(rows)
