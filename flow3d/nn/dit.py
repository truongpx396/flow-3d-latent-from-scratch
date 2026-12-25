# GENERATED from chapters/ch05_transformer/main.py: edit the chapter, not this file.
"""Library code from chapters/ch05_transformer. Its page explains every line."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.nn.attention import Attention
from flow3d.nn.conditioning import Clock, LabelTable
from flow3d.nn.positions import grid_positions


class Block(nn.Module):
    """Look around, maybe look at other tokens, then think. Time and label steer each step."""

    def __init__(self, width: int, heads: int, other: int = 0):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False)
        self.look = Attention(width, heads)
        self.think = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.steer = nn.Linear(width, 6 * width)
        nn.init.zeros_(self.steer.weight)  # so all gates are zero at the start
        nn.init.zeros_(self.steer.bias)
        self.look_at_other = None
        if other:  # the slot for a photo, used from chapter 11 on
            self.norm3 = nn.LayerNorm(width)
            self.look_at_other = Attention(width, heads, other)
            nn.init.zeros_(self.look_at_other.join.weight)
            nn.init.zeros_(self.look_at_other.join.bias)

    def forward(self, x, steer: torch.Tensor, other: torch.Tensor | None = None) -> torch.Tensor:
        """x: (batch, tokens, width). steer: (batch, width)."""
        numbers = self.steer(F.silu(steer))[:, None].chunk(6, dim=-1)
        scale1, shift1, gate1, scale2, shift2, gate2 = numbers
        x = x + gate1 * self.look(self.norm1(x) * (1 + scale1) + shift1)
        if self.look_at_other is not None:
            x = x + self.look_at_other(self.norm3(x), other)
        return x + gate2 * self.think(self.norm2(x) * (1 + scale2) + shift2)


class DiffusionTransformer(nn.Module):
    """Noisy tokens, a time and a condition go in. A guess for every token comes out.

    side: set it for tokens from a side x side x side grid, to add positions. 0 means none.
    labels: how many labels there are. other: the width of other tokens to look at.
    """

    def __init__(self, channels, width, layers, heads, side=0, labels=0, other=0):
        super().__init__()
        self.enter, self.clock = nn.Linear(channels, width), Clock(width)
        self.label = LabelTable(labels, width) if labels else None
        self.blocks = nn.ModuleList(Block(width, heads, other) for _ in range(layers))
        self.norm, self.leave = nn.LayerNorm(width), nn.Linear(width, channels)
        nn.init.zeros_(self.leave.weight)
        nn.init.zeros_(self.leave.bias)
        self.register_buffer("place", grid_positions(side, width) if side else torch.zeros(1))

    def forward(self, x, t: torch.Tensor, condition: torch.Tensor | None = None) -> torch.Tensor:
        """x: (batch, tokens, channels). t: (batch,). condition: labels, or other tokens."""
        steer = self.clock(t)
        if self.label is not None:
            if condition is None:
                condition = torch.full((len(x),), self.label.nothing, device=x.device)
            steer, condition = steer + self.label(condition), None
        x = self.enter(x) + self.place
        for block in self.blocks:
            x = block(x, steer, condition)
        return self.leave(self.norm(x))
