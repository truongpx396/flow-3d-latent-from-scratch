"""The surface looks like stairs: the grid stores only yes and no instead of distances."""

import torch
from fine_shapes import SIZE

from flow3d.core.conventions import cell_centers
from flow3d.core.pictures import BLUE, GREY, make_sheet, shade


def make():
    """Round shapes from a grid of yes and no, and from a grid of distances."""
    points = cell_centers(32)
    flat = points[..., 0::2].norm(dim=-1)  # the distance from the y axis
    ball = points.norm(dim=-1) - 0.45
    ring = torch.stack([flat - 0.33, points[..., 1]]).norm(dim=0) - 0.13
    egg = (points * torch.tensor([1.5, 1.0, 1.5])).norm(dim=-1) - 0.47
    turned = (0.8 * points[..., 0] + 0.6 * points[..., 1]).abs() - 0.07
    board = torch.maximum(turned, points.abs().amax(dim=-1) - 0.42)
    pole = torch.maximum(flat - 0.16, points[..., 1].abs() - 0.47)
    distances = torch.stack([ball, ring, egg, board, pole])
    yes_or_no = distances.sign() / 64
    # On a yes-or-no grid, the slope of a cell has only a few directions.
    assert yes_or_no.unique().numel() <= 3 < distances.unique().numel()
    return make_sheet([
        ("each cell knows only: inside or outside", shade(yes_or_no, SIZE, color=BLUE)),
        ("each cell knows its distance to the surface", shade(distances, SIZE, color=GREY)),
    ])  # fmt: skip
