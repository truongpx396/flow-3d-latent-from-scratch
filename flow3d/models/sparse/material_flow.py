# GENERATED from chapters/ch15_materials/main.py: edit the chapter, not this file.
"""Library code from chapters/ch15_materials. Its page explains every line."""

import torch

from flow3d.core.device import seeded
from flow3d.core.stages import Latent
from flow3d.models.sparse.structure_flow import PhotoGuided
from flow3d.nn.set_transformer import SetTransformer


class MaterialFlow(PhotoGuided):
    """Stage 3: invents material tokens for a finished shape."""

    def __init__(self, settings):
        size = settings.generator
        super().__init__(settings, size, settings.data.grid // 8)
        self.channels = settings.autoencoder.latent_channels
        other = 0 if self.eye is None else self.eye.width
        numbers = 2 * self.channels  # the shape token and the noisy material token
        self.net = SetTransformer(numbers, size.width, size.layers, size.heads, other)

    def arrow(self, x, t, known, real, seen) -> torch.Tensor:
        """known: the place (3 numbers) and the shape token of each block, side by side."""
        both = torch.cat([known[..., 3:], x], dim=-1)
        return super().arrow(both, t, known[..., :3], real, seen)[..., self.channels :]

    def known(self, latent: Latent) -> torch.Tensor:
        """What this stage knows about each block before it starts."""
        return torch.cat([latent.coords.to(latent.tokens), latent.tokens[..., : self.channels]], -1)

    def loss(self, latent: Latent, photo=None) -> torch.Tensor:
        """latent: tokens with shape and materials, as the `materials` autoencoder makes them."""
        some = slice(int(latent.mask.sum(1).max()))  # without needless filling
        known, real = self.known(latent)[:, some], latent.mask[:, some]
        return self.loss_of(latent.tokens[:, some, self.channels :], known, real, photo)

    def sample(self, latent: Latent, seed: int, photo=None) -> Latent:
        """The same latent with new materials."""
        shape = latent.tokens[..., : self.channels]
        noise = torch.randn(shape.shape, generator=seeded(seed, 7)).to(shape)
        colors = self.make(noise, self.known(latent), latent.mask, photo)
        return latent.with_tokens(torch.cat([shape, colors], dim=-1))
