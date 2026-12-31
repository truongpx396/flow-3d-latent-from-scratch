# GENERATED from chapters/ch23_capstone/main.py: edit the chapter, not this file.
"""Library code from chapters/ch23_capstone. Its page explains every line."""

import torch
import torch.nn as nn

from flow3d.nn.positions import grid_positions
from flow3d.nn.set_transformer import SetTransformer


def packing_plan(cells: torch.Tensor, real: torch.Tensor, side: int) -> tuple:
    """Where each small token goes: (object, wide token, seat), and how many wide tokens we need.

    cells: (batch, tokens, 3). Neighbors in a cube of 2 x 2 x 2 share a wide token with 8 seats.
    """
    owner, small, half = real.nonzero()[:, 0], cells[real].long(), side // 2
    a, b, c = (small // 2).unbind(-1)
    cube = ((owner * half + a) * half + b) * half + c  # one number for each cube, objects in order
    cubes, which = cube.unique(return_inverse=True)  # sorted, so one object follows the other
    counts = torch.bincount(cubes // half**3, minlength=len(cells))
    first = counts.cumsum(0) - counts
    seat = (small % 2 * torch.tensor([4, 2, 1], device=cells.device)).sum(-1)
    return owner, which - first[owner], seat, int(counts.max())


class PackedTransformer(nn.Module):
    """A transformer that sees wide tokens. From outside, it looks like one for small tokens."""

    def __init__(self, channels: int, size, side: int, other: int = 0):
        """size: the settings section with width, layers and heads. side: small places per side."""
        super().__init__()
        self.side, self.channels = side, channels
        numbers = 8 * (channels + 1)  # each seat holds a token, and says whether it is taken
        self.net = SetTransformer(numbers, size.width, size.layers, size.heads, other)
        self.register_buffer("places", grid_positions(side // 2, size.width), persistent=False)

    def forward(self, x, t, other=None, real=None, cells=None) -> torch.Tensor:
        """x: (batch, tokens, channels). cells: their places, (batch, tokens, 3)."""
        cells = cells.round().long()
        owner, wide, seat, count = packing_plan(cells, real, self.side)
        packed = x.new_zeros(len(x), count, 8, self.channels + 1)
        packed[owner, wide, seat] = torch.cat([x[real], x.new_ones(len(owner), 1)], dim=-1)
        half = self.side // 2
        middle = torch.zeros(len(x), count, 3, dtype=torch.long, device=x.device)
        middle[owner, wide] = cells[real] // 2
        a, b, c = middle.unbind(-1)
        place = self.places[(a * half + b) * half + c].to(x.dtype)
        used = packed[..., -1].any(-1)
        out = self.net(packed.flatten(2), t, other, used, place).unflatten(-1, (8, -1))
        answer = out.new_zeros(*x.shape[:2], self.channels)
        answer[real] = out[owner, wide, seat, :-1]
        return answer


def pack_models(generator: nn.Module, settings) -> None:
    """Give the detail and the material stage a transformer with wide tokens."""
    size, side = settings.generator, settings.structure.grid
    spots = torch.arange(side)
    for name in ("detail", "paint"):  # not the structure: see the lesson of chapter 23
        flow = getattr(generator, name, None)
        if flow is None:
            continue
        other = 0 if flow.eye is None else flow.eye.width
        flow.net = PackedTransformer(flow.net.enter.in_features, size, side, other)
        # The packed network wants the place itself, not its waves.
        flow.places = torch.cartesian_prod(spots, spots, spots).float()
