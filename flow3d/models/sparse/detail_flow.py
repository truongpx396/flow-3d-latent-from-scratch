# GENERATED from chapters/ch14_two_stage/main.py: edit the chapter, not this file.
"""Library code from chapters/ch14_two_stage. Its page explains every line."""

import torch
from flow3d.models.sparse.structure_flow import PhotoGuided

from flow3d.core.device import seeded
from flow3d.core.stages import Latent
from flow3d.models.sparse.shape_autoencoder import to_latent
from flow3d.models.sparse.tensor import Sparse


class DetailFlow(PhotoGuided):
    """Stage 2: invents the tokens for the blocks of a given structure."""

    def __init__(self, settings):
        super().__init__(settings, settings.generator, settings.structure.grid)
        self.channels = settings.autoencoder.latent_channels

    def loss(self, latent: Latent, photo=None) -> torch.Tensor:
        """latent: tokens with their places. We cut off columns that are only filling."""
        longest = int(latent.mask.sum(1).max())
        data, cells, real = (p[:, :longest] for p in (latent.tokens, latent.coords, latent.mask))
        return self.loss_of(data, cells, real, photo)

    def sample(self, structure: torch.Tensor, seed: int, photo=None) -> Latent:
        """Tokens for a structure (batch, side, side, side) of yes and no."""
        cells = structure.nonzero()
        noise = torch.randn(len(cells), self.channels, generator=seeded(seed, 3)).to(cells.device)
        start = to_latent(Sparse(cells, noise, structure.shape[-1], len(structure)))
        return start.with_tokens(self.make(start.tokens, start.coords, start.mask, photo))
