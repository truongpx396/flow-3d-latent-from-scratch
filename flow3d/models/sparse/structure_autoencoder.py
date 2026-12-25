# GENERATED from chapters/ch14_two_stage/main.py: edit the chapter, not this file.
"""Library code from chapters/ch14_two_stage. Its page explains every line."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.core.settings import SettingsError
from flow3d.core.stages import Latent
from flow3d.models.dense_autoencoder import Refine


def cube_of(latent: Latent, side: int) -> torch.Tensor:
    """The places of the tokens as a cube of yes and no: (batch, side, side, side)."""
    cube = torch.zeros(len(latent), side, side, side, dtype=torch.bool, device=latent.mask.device)
    owner = latent.mask.nonzero()[:, 0]
    cube[(owner, *latent.coords[latent.mask].long().T)] = True
    return cube


class StructureAutoencoder(nn.Module):
    """Squeezes a cube of yes and no into a few tokens. Dense, because the cube is small."""

    noise = 0.2  # makes the decoder forgive small errors of the flow model

    def __init__(self, side: int, small: int, channels: int, width: int = 64):
        super().__init__()
        halvings = int(math.log2(side / small)) if side > small else 0
        if halvings < 1 or small * 2**halvings != side:
            raise SettingsError(
                f"structure.grid ({side}) must be 2, 4, 8 ... times latent_grid ({small})"
            )
        self.side, self.small = side, small
        encoder, decoder = [nn.Conv3d(1, width, 3, padding=1)], [nn.Conv3d(channels, width, 1)]
        for _ in range(halvings):
            encoder += [nn.Conv3d(width, width, 2, stride=2), Refine(width)]
            decoder += [Refine(width), nn.ConvTranspose3d(width, width, 2, stride=2)]
        self.encoder = nn.Sequential(*encoder, nn.Conv3d(width, channels, 1))
        self.decoder = nn.Sequential(*decoder, Refine(width), nn.Conv3d(width, 1, 1))
        self.scale = nn.LayerNorm(channels, elementwise_affine=False)

    def encode(self, cube: torch.Tensor) -> torch.Tensor:
        """Yes and no (batch, side, side, side) to tokens (batch, small ** 3, channels)."""
        out = self.encoder(cube[:, None].float() * 2 - 1)
        return self.scale(out.flatten(2).transpose(1, 2))

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        """Tokens to a score for each cell. Above 0 means yes."""
        cube = tokens.transpose(1, 2).unflatten(2, (self.small,) * 3)
        return self.decoder(cube)[:, 0]

    def loss(self, cube: torch.Tensor) -> torch.Tensor:
        """One yes-or-no question for each cell."""
        tokens = self.encode(cube)
        scores = self.decode(tokens + self.noise * torch.randn_like(tokens))
        return F.binary_cross_entropy_with_logits(scores.float(), cube.float())
