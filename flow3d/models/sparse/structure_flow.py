# GENERATED from chapters/ch14_two_stage/main.py: edit the chapter, not this file.
"""Library code from chapters/ch14_two_stage. Its page explains every line."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.flow.paths import mix, velocity_target
from flow3d.flow.sampler import euler
from flow3d.flow.time_sampling import middle_times, uniform_times
from flow3d.models.image_guidance import follow
from flow3d.nn.image_encoder import WIDTHS, Features, TinyImageEncoder
from flow3d.nn.positions import grid_positions
from flow3d.nn.set_transformer import SetTransformer


class PlacedFlow(nn.Module):
    """Flow matching for tokens with a place in a cube, guided by a photo if there is one."""

    def __init__(self, settings, size, side: int):
        """size: the settings section with width, layers and heads. side: places per side."""
        super().__init__()
        name, self.eye, other = settings.condition.image_encoder, None, 0
        if name != "none":
            tiny = name.startswith("scratch:")
            self.eye = TinyImageEncoder(size.width) if tiny else Features(width=WIDTHS[name])
            other = self.eye.width
            self.nothing = nn.Parameter(torch.zeros(1, self.eye.count, other))  # "no photo"
        channels = settings.autoencoder.latent_channels
        self.net = SetTransformer(channels, size.width, size.layers, size.heads, other)
        self.register_buffer("places", grid_positions(side, size.width), persistent=False)
        self.side, self.steps = side, settings.sample.steps
        self.drop_rate, self.strength = settings.condition.drop_rate, settings.sample.guidance
        middle = settings.generator.time_sampling == "middle"
        self.times = middle_times if middle else uniform_times

    def arrow(self, x, t, cells, real, seen) -> torch.Tensor:
        """The arrow from noise to data for each token. cells: (batch, tokens, 3)."""
        a, b, c = cells.long().unbind(-1)
        place = self.places[(a * self.side + b) * self.side + c]
        return self.net(x, t, seen, real, place.to(x.dtype))


class PhotoGuided(PlacedFlow):
    """Training and sampling for `PlacedFlow`."""

    def loss_of(self, data, cells, real, photo=None) -> torch.Tensor:
        """How wrong the arrows of the real tokens are at random times."""
        seen = None
        if self.eye is not None:
            seen = self.nothing.expand(len(data), -1, -1)
            if photo is not None:
                hide = torch.rand(len(data), device=data.device) < self.drop_rate
                seen = torch.where(hide[:, None, None], seen, self.eye(photo))
        noise, t = torch.randn_like(data), self.times(len(data), data.device)
        guess = self.arrow(mix(noise, data, t), t, cells, real, seen)
        return F.mse_loss(guess[real].float(), velocity_target(noise, data)[real])

    @torch.no_grad()
    def make(self, noise, cells, real, photo=None) -> torch.Tensor:
        """Walk from noise to new tokens. With a photo, ask twice in every step."""
        nothing = None if self.eye is None else self.nothing.expand(len(noise), -1, -1)
        if photo is None or self.eye is None:
            return euler(lambda x, t, _: self.arrow(x, t, cells, real, nothing), noise, self.steps)
        seen = torch.cat([self.eye(photo).expand(len(noise), -1, -1), nothing])
        cells, real = torch.cat([cells, cells]), torch.cat([real, real])

        def guided(x: torch.Tensor, t: torch.Tensor, _=None) -> torch.Tensor:
            """The arrow with the photo, pushed further away from the one without it."""
            both = self.arrow(torch.cat([x, x]), torch.cat([t, t]), cells, real, seen)
            with_photo, without = both.chunk(2)
            return follow(without, with_photo, self.strength)

        return euler(guided, noise, self.steps)


class StructureFlow(PhotoGuided):
    """Stage 1: invents the tokens of a rough structure."""

    def __init__(self, settings):
        s = settings.structure
        super().__init__(settings, s, s.latent_grid)
        self.count, self.channels = s.latent_grid**3, settings.autoencoder.latent_channels
        every = torch.cartesian_prod(*[torch.arange(s.latent_grid)] * 3)
        self.register_buffer("every", every, persistent=False)

    def full(self, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The places of a full small cube, and a mask that says: all of them are real."""
        cells = self.every.expand(batch, -1, -1)
        return cells, torch.ones(batch, self.count, dtype=torch.bool, device=cells.device)

    def loss(self, tokens: torch.Tensor, photo=None) -> torch.Tensor:
        """tokens: from the structure autoencoder."""
        return self.loss_of(tokens, *self.full(len(tokens)), photo)

    def sample(self, noise: torch.Tensor, photo=None) -> torch.Tensor:
        """Noise (batch, count, channels) to structure tokens."""
        return self.make(noise, *self.full(len(noise)), photo)


def yes_or_no(scores: torch.Tensor) -> torch.Tensor:
    """Cells with a score above 0. Every object keeps at least its best cell."""
    keep = scores > 0
    best = scores.flatten(1).argmax(dim=1)
    keep.flatten(1)[torch.arange(len(keep), device=keep.device), best] = True
    return keep
