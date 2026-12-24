"""A small transformer that turns noise into shape tokens. Chapter 05 builds it step by step.

Time 0 is noise and time 1 is data. In between: x = (1 - t) * noise + t * data.
The network predicts the clean data. That works better here than predicting the velocity,
because each token covers a large part of the shape (research R4).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.core.device import seeded
from flow3d.core.stages import Generator, Latent, register


class Block(nn.Module):
    """Tokens look at each other, then think alone. The time steers both parts."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False)
        self.qkv = nn.Linear(width, 3 * width)
        self.join = nn.Linear(width, width)
        self.think = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.steer = nn.Linear(width, 6 * width)
        nn.init.zeros_(self.steer.weight)
        nn.init.zeros_(self.steer.bias)

    def forward(self, x: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """x: (batch, tokens, width). time: (batch, width)."""
        scale1, shift1, gate1, scale2, shift2, gate2 = self.steer(F.silu(time))[:, None].chunk(
            6, dim=-1
        )
        b, count, width = x.shape
        y = self.norm1(x) * (1 + scale1) + shift1
        q, k, v = self.qkv(y).view(b, count, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, count, width)
        x = x + gate1 * self.join(y)
        return x + gate2 * self.think(self.norm2(x) * (1 + scale2) + shift2)


class TokenTransformer(nn.Module):
    """Noisy tokens and a time go in. A guess of the clean tokens comes out."""

    def __init__(self, channels: int, count: int, width: int, layers: int, heads: int):
        super().__init__()
        self.enter = nn.Linear(channels, width)
        self.place = nn.Parameter(torch.randn(1, count, width) * 0.02)
        self.clock = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.leave = nn.Linear(width, channels)
        nn.init.zeros_(self.leave.weight)
        nn.init.zeros_(self.leave.bias)
        self.register_buffer("waves", torch.exp(torch.linspace(0, math.log(1000), 32)))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """x: (batch, tokens, channels). t: (batch,)."""
        angle = t[:, None] * self.waves
        time = self.clock(torch.cat([angle.sin(), angle.cos()], dim=-1))
        x = self.enter(x) + self.place
        for block in self.blocks:
            x = block(x, time)
        return self.leave(self.norm(x))


@register("generator", "simple")
class TinyGridModel(Generator):
    """Flow matching on the 16 x 16 x 16 grid, cut into 64 tokens."""

    def __init__(self, settings):
        super().__init__()
        g, a = settings.generator, settings.autoencoder
        self.shape = (a.latent_tokens, a.latent_channels)
        self.predict, self.time_sampling = g.predict, g.time_sampling
        self.steps = settings.sample.steps
        self.net = TokenTransformer(a.latent_channels, a.latent_tokens, g.width, g.layers, g.heads)

    def velocity(self, x: torch.Tensor, t: torch.Tensor, least: float = 1e-4) -> torch.Tensor:
        """Which way, and how fast, the noisy tokens should move."""
        out = self.net(x, t)
        if self.predict == "velocity":
            return out
        # From x = (1 - t) * noise + t * clean follows velocity = (clean - x) / (1 - t).
        return (out - x) / (1 - t)[:, None, None].clamp(min=least)

    def loss(self, latent: Latent, condition: torch.Tensor | None = None) -> torch.Tensor:
        """How far the predicted velocity is from the true one, data - noise."""
        x1 = latent.tokens
        x0, t = torch.randn_like(x1), torch.rand(len(x1), device=x1.device)
        if self.time_sampling == "middle":
            t = torch.sigmoid(torch.randn(len(x1), device=x1.device))
        way = t[:, None, None]
        xt = (1 - way) * x0 + way * x1
        # Close to time 1 the division makes tiny errors huge. A limit keeps training calm.
        return F.mse_loss(self.velocity(xt, t, least=0.05), x1 - x0)

    @torch.no_grad()
    def sample(self, condition: torch.Tensor | None, seed: int, count: int = 1) -> Latent:
        """Start from noise and follow the velocity in small, equal steps."""
        device = next(self.parameters()).device
        x = torch.randn(count, *self.shape, generator=seeded(seed, 3)).to(device)
        for i in range(self.steps):
            t = torch.full((count,), i / self.steps, device=device)
            x = x + self.velocity(x, t) / self.steps
        return Latent(x)
