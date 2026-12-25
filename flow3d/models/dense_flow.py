# GENERATED from chapters/ch07_latent_generator/main.py: edit the chapter, not this file.
"""Library code from chapters/ch07_latent_generator. Its page explains every line."""

import torch

from flow3d.core.device import seeded
from flow3d.core.settings import SettingsError
from flow3d.core.stages import Generator, Latent, register
from flow3d.flow.paths import flow_loss, velocity_from_clean
from flow3d.flow.sampler import euler
from flow3d.flow.time_sampling import middle_times, uniform_times
from flow3d.nn.dit import DiffusionTransformer


@register("generator", "dense_flow")
class DenseFlow(Generator):
    """Flow matching on the latents of the dense autoencoder."""

    def __init__(self, settings):
        super().__init__()
        a, g = settings.autoencoder, settings.generator
        side = round(a.latent_tokens ** (1 / 3))
        if side**3 != a.latent_tokens:
            raise SettingsError(f"the tokens must fill a cube, and {a.latent_tokens} do not")
        self.shape = (a.latent_tokens, a.latent_channels)
        self.predict, self.steps = g.predict, settings.sample.steps
        self.times = middle_times if g.time_sampling == "middle" else uniform_times
        self.net = DiffusionTransformer(a.latent_channels, g.width, g.layers, g.heads, side=side)

    def velocity(self, x: torch.Tensor, t: torch.Tensor, condition=None) -> torch.Tensor:
        """The arrow from noise to data, whatever the network predicts inside."""
        out = self.net(x, t, condition)
        if self.predict == "velocity":
            return out
        return velocity_from_clean(x, out, t, least=0.05 if self.training else 1e-4)

    def loss(self, latent: Latent, condition: torch.Tensor | None = None) -> torch.Tensor:
        """How wrong the arrows are at random times."""
        times = self.times(len(latent), latent.tokens.device)
        return flow_loss(self.velocity, latent.tokens, condition, t=times)

    def sample(self, condition: torch.Tensor | None, seed: int, count: int = 1) -> Latent:
        """New latents from noise. The same seed gives the same shapes."""
        noise = torch.randn(count, *self.shape, generator=seeded(seed, 3))
        start = noise.to(next(self.parameters()).device)
        return Latent(euler(self.velocity, start, self.steps, condition))
