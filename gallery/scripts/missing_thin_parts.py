"""Legs and poles are gone: the rough structure has forgotten blocks with little material."""

import torch
import torch.nn.functional as F
from fine_shapes import furniture, keep_blocks, pictures

from flow3d.core.metrics import overlap
from flow3d.core.pictures import GREY, make_sheet


def surely(used: torch.Tensor, solid: torch.Tensor) -> torch.Tensor:
    """The used blocks that lie beside a block with much material."""
    heavy = F.max_pool3d(solid[:, None], 3, stride=1, padding=1)[:, 0]
    return used & (heavy > 0.5)


def make():
    """The same objects without the blocks that hold very little, and with all of them."""
    grids = furniture()
    inside = keep_blocks(grids, surely)
    complete = keep_blocks(grids, lambda used, solid: used)
    lost = ((grids < 0) & (inside > 0)).sum() / (grids < 0).sum()
    assert 0.02 < lost < 0.4, "only small parts may be lost"
    assert overlap(complete, grids).min() > 0.99, "with all blocks, nothing may be lost"
    return make_sheet([
        ("blocks of thin parts are forgotten", pictures(inside)),
        ("all blocks that touch the surface", pictures(complete, GREY)),
    ])  # fmt: skip
