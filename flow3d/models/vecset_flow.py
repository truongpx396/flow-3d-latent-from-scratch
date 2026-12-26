# GENERATED from chapters/ch10_vecset_flow/main.py: edit the chapter, not this file.
"""Library code from chapters/ch10_vecset_flow. Its page explains every line."""

import math

import torch
import torch.nn.functional as F

from flow3d.core.device import seeded
from flow3d.core.stages import Generator, Latent, register
from flow3d.flow.paths import mix, velocity_from_clean, velocity_target
from flow3d.flow.sampler import euler
from flow3d.flow.time_sampling import middle_times, uniform_times
from flow3d.nn.set_transformer import SetTransformer


def vectors_now(progress: float, few: int, many: int) -> int:
    """How many vectors to train with. progress: from 0 to 1. few = 0 means always all."""
    if few <= 0 or few >= many:
        return many
    doublings = math.ceil(math.log2(many / few))
    done = 0 if progress < 0.5 else 1 + int((progress - 0.5) * 2 * doublings)
    return min(many, few * 2**done)


@register("generator", "vecset_flow")
class VecSetFlow(Generator):
    """Flow matching on sets of vectors that have no order."""

    def __init__(self, settings, other: int = 0):
        super().__init__()
        a, g = settings.autoencoder, settings.generator
        self.count, self.channels = a.latent_tokens, a.latent_channels
        self.grow_from = g.grow_from
        self.predict, self.steps = g.predict, settings.sample.steps
        self.times = middle_times if g.time_sampling == "middle" else uniform_times
        self.net = SetTransformer(a.latent_channels, g.width, g.layers, g.heads, other)

    def velocity(self, x: torch.Tensor, t: torch.Tensor, condition=None, real=None):
        """The arrow from noise to data, whatever the network predicts inside."""
        out = self.net(x, t, condition, real)
        if self.predict == "velocity":
            return out
        return velocity_from_clean(x, out, t, least=0.05 if self.training else 1e-4)

    def loss(self, latent: Latent, condition: torch.Tensor | None = None) -> torch.Tensor:
        """How wrong the arrows of the real tokens are at random times."""
        now = vectors_now(self.progress, self.grow_from, latent.tokens.shape[1])
        data = latent.tokens[:, :now]
        real = None if latent.mask is None else latent.mask[:, :now]
        noise, t = torch.randn_like(data), self.times(len(data), data.device)
        guess = self.velocity(mix(noise, data, t), t, condition, real)
        wanted = velocity_target(noise, data)
        if real is None:
            return F.mse_loss(guess, wanted)
        return F.mse_loss(guess[real], wanted[real])

    def sample(self, condition: torch.Tensor | None, seed: int, count: int = 1) -> Latent:
        """New sets from noise. The same seed gives the same shapes."""
        noise = torch.randn(count, self.count, self.channels, generator=seeded(seed, 3))
        start = noise.to(next(self.parameters()).device)
        return Latent(euler(self.velocity, start, self.steps, condition))
