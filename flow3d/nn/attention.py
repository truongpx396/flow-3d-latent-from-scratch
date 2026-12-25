# GENERATED from chapters/ch05_transformer/main.py: edit the chapter, not this file.
"""Library code from chapters/ch05_transformer. Its page explains every line."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple:
    """Mix the values v by how well each query matches each key. Also returns the shares."""
    match = q @ k.transpose(-1, -2) / math.sqrt(k.shape[-1])
    shares = match.softmax(dim=-1)
    return shares @ v, shares


class Attention(nn.Module):
    """Attention with several heads, between x and itself or between x and other tokens."""

    def __init__(self, width: int, heads: int, other: int | None = None):
        super().__init__()
        self.heads = heads
        self.ask = nn.Linear(width, width)  # makes the queries
        self.tell = nn.Linear(other or width, 2 * width)  # makes the keys and values
        self.join = nn.Linear(width, width)  # mixes the answers of all heads

    def split(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, tokens, width) to (batch, heads, tokens, width / heads)."""
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, x: torch.Tensor, other: torch.Tensor | None = None) -> torch.Tensor:
        """x: (batch, tokens, width). other: (batch, any count, other width)."""
        q = self.split(self.ask(x))
        k, v = (self.split(part) for part in self.tell(x if other is None else other).chunk(2, -1))
        # The same result as our `attention`, from a faster built-in version.
        answer = F.scaled_dot_product_attention(q, k, v)
        return self.join(answer.transpose(1, 2).flatten(2))
