# GENERATED from chapters/ch10_vecset_flow/main.py: edit the chapter, not this file.
"""Library code from chapters/ch10_vecset_flow. Its page explains every line."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.nn.attention import Attention
from flow3d.nn.conditioning import Clock


class SetAttention(Attention):
    """Attention that can hide padding."""

    def forward(self, x: torch.Tensor, other=None, real: torch.Tensor | None = None):
        """real: (batch, count), True for the tokens that may be looked at. None means all."""
        q = self.split(self.ask(x))
        k, v = (self.split(part) for part in self.tell(x if other is None else other).chunk(2, -1))
        mask = None if real is None else real[:, None, None]
        answer = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.join(answer.transpose(1, 2).flatten(2))


class SetFlowBlock(nn.Module):
    """One round of looking and thinking for a set of tokens, steered by the time."""

    def __init__(self, width: int, heads: int, other: int = 0):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False)
        self.look = SetAttention(width, heads)
        self.think = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.steer = nn.Linear(width, 6 * width)
        starts_at_zero = [self.steer]
        self.look_at_other = None
        if other:  # the slot for a photo, used in chapter 11
            self.norm3, self.look_at_other = nn.LayerNorm(width), SetAttention(width, heads, other)
            starts_at_zero.append(self.look_at_other.join)
        for layer in starts_at_zero:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, steer: torch.Tensor, other=None, real=None) -> torch.Tensor:
        """x: (batch, tokens, width). steer: (batch, width). real hides padding in x."""
        numbers = self.steer(F.silu(steer))[:, None].chunk(6, dim=-1)
        scale1, shift1, gate1, scale2, shift2, gate2 = numbers
        x = x + gate1 * self.look(self.norm1(x) * (1 + scale1) + shift1, real=real)
        if self.look_at_other is not None:
            x = x + self.look_at_other(self.norm3(x), other)
        return x + gate2 * self.think(self.norm2(x) * (1 + scale2) + shift2)


class SetTransformer(nn.Module):
    """Noisy tokens and a time go in, a guess for every token comes out. The order is ignored."""

    def __init__(self, channels: int, width: int, layers: int, heads: int, other: int = 0):
        super().__init__()
        self.enter, self.clock = nn.Linear(channels, width), Clock(width)
        self.blocks = nn.ModuleList(SetFlowBlock(width, heads, other) for _ in range(layers))
        self.norm, self.leave = nn.LayerNorm(width), nn.Linear(width, channels)
        nn.init.zeros_(self.leave.weight)
        nn.init.zeros_(self.leave.bias)

    def forward(self, x, t, other=None, real=None, place=None) -> torch.Tensor:
        """x: (batch, tokens, channels). t: (batch,). other: tokens of a photo, for example."""
        steer, x = self.clock(t), self.enter(x)
        if place is not None:
            x = x + place
        for block in self.blocks:
            x = block(x, steer, other, real)
        return self.leave(self.norm(x))
