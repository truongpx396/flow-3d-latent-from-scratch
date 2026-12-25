"""Pieces hang in empty space: the structure has blocks that do not belong to the object."""

import torch
from fine_shapes import furniture, pictures

from flow3d.core.metrics import pieces
from flow3d.core.pictures import GREY, make_sheet
from flow3d.models.sparse.band import band_of, fill
from flow3d.models.sparse.tensor import Sparse


def make():
    """Add wrong blocks to the structure. The detail stage fills them like all others."""
    grids = furniture()
    band, random = band_of(grids), torch.Generator().manual_seed(4)
    taken = torch.zeros(len(grids), 8, 8, 8, dtype=torch.bool)
    taken[band.cells[:, 0], *(band.cells[:, 1:] // 2).T] = True
    cells, values = [band.cells], [band.values]
    for i in range(len(grids)):
        free = (~taken[i]).nonzero()
        free = free[(free.float() - 3.5).abs().amax(dim=1) < 3]  # not at the border of the cube
        for block in free[torch.randperm(len(free), generator=random)[:4]]:
            corner = torch.cartesian_prod(*[torch.arange(2)] * 3)
            place = 2 * block + corner
            cells.append(torch.cat([torch.full((8, 1), i), place], dim=1))
            inner = torch.cartesian_prod(*[torch.arange(4)] * 3) + 4 * corner[:, None] - 3.5
            lump = inner.float() * (0.8 + 0.8 * torch.rand(3, generator=random))
            values.append(((lump.norm(dim=-1) - 3) / 4).clamp(-1, 1))
    wrong = fill(Sparse.of(torch.cat(cells), torch.cat(values), band.size, band.batch))
    before, after = ([pieces(g) for g in some] for some in (grids, wrong))
    assert max(before) == 1 and min(after) > 1, "only the wrong structure makes loose pieces"
    return make_sheet([
        ("the structure has four wrong blocks", pictures(wrong)),
        ("the right structure", pictures(grids, GREY)),
    ])  # fmt: skip
