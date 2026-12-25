# GENERATED from chapters/ch05_transformer/main.py: edit the chapter, not this file.
"""Library code from chapters/ch05_transformer. Its page explains every line."""

import torch


def grid_positions(side: int, width: int) -> torch.Tensor:
    """One row of numbers for each cell of a side x side x side grid: (side^3, width)."""
    speeds = 100.0 ** -torch.linspace(0, 1, width // 6)
    angle = torch.arange(side)[:, None] * speeds
    line = torch.cat([angle.sin(), angle.cos()], dim=-1)  # (side, width // 3)
    x, y, z = torch.meshgrid(*[torch.arange(side)] * 3, indexing="ij")
    place = torch.cat([line[x], line[y], line[z]], dim=-1).flatten(0, 2)
    return torch.nn.functional.pad(place, (0, width - place.shape[1]))  # fill up with zeros
