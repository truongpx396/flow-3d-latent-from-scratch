"""Toy furniture as bricks near the surface. Several gallery pictures share it."""

from functools import cache

import torch

from flow3d.core.pictures import BLUE, shade
from flow3d.models.sparse.band import band_of, fill
from flow3d.models.sparse.tensor import Sparse
from flow3d.simple.toy_furniture import furniture_grids, random_furniture

SIZE = 130  # pixels per shape
KINDS = ("chair", "lamp", "table", "stool", "shelf")


@cache
def furniture(cells: int = 64) -> torch.Tensor:
    """One distance grid of each kind."""
    each = [furniture_grids(random_furniture(1, 5, (kind,)), cells) for kind in KINDS]
    return torch.cat(each)


def keep_blocks(grids: torch.Tensor, choose) -> torch.Tensor:
    """Keep only some blocks of 8³ cells near the surface. The forgotten ones become empty.

    `choose` gets two cubes for each object: which blocks are used, and how much of each is solid.
    """
    band, side = band_of(grids), grids.shape[-1] // 8
    cut = grids.view(len(grids), side, 8, side, 8, side, 8)
    solid = (cut < 0).float().mean(dim=(2, 4, 6))
    owner, place = band.cells[:, 0], band.cells[:, 1:] // 2
    used = torch.zeros_like(solid, dtype=torch.bool)
    used[owner, *place.T] = True
    forgotten = used & ~choose(used, solid)
    empty = torch.where(forgotten[owner, *place.T][:, None], 1.0, band.values)
    return fill(Sparse(band.cells, empty, band.size, band.batch))


def pictures(grids: torch.Tensor, color: tuple = BLUE):
    """One picture of each shape."""
    return shade(grids, SIZE, color=color)
