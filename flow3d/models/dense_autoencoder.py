# GENERATED from chapters/ch06_autoencoder/main.py: edit the chapter, not this file.
"""Library code from chapters/ch06_autoencoder. Its page explains every line."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.core.settings import SettingsError
from flow3d.core.stages import Autoencoder, GridField, Latent, register
from flow3d.simple.autoencoder import BAND

CUBE = 8  # cells per side of the cube behind one token


class Refine(nn.Module):
    """Two convolutions whose result is added to the input."""

    def __init__(self, width: int):
        super().__init__()
        self.change = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv3d(width, width, 3, padding=1),
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv3d(width, width, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, width, n, n, n)."""
        return x + self.change(x)


def make_encoder(width: int, channels: int) -> nn.Sequential:
    """(batch, 1, n, n, n) to (batch, 2 * channels, n/8, n/8, n/8): a middle and a spread."""
    return nn.Sequential(
        nn.Conv3d(1, width, 4, stride=4), Refine(width),
        nn.Conv3d(width, 2 * width, 2, stride=2), Refine(2 * width),
        nn.Conv3d(2 * width, 2 * channels, 1),
    )


def make_decoder(width: int, channels: int) -> nn.Sequential:
    """The way back: (batch, channels, n/8, n/8, n/8) to (batch, 1, n, n, n)."""
    return nn.Sequential(
        nn.Conv3d(channels, 2 * width, 1), Refine(2 * width), Refine(2 * width),
        nn.ConvTranspose3d(2 * width, width, 2, stride=2), Refine(width), Refine(width),
        nn.ConvTranspose3d(width, 1, 4, stride=4),
    )


def pull_to_center(mean: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """How far codes are from the standard bell curve. Zero when mean = 0 and spread = 1."""
    return (mean**2 + log_var.exp() - 1 - log_var).mean() / 2


def channel_scale(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and spread of each channel over all shapes and places. We need this at the end."""
    return tokens.mean((0, 1)), tokens.std((0, 1)).clamp(min=1e-6)


@register("autoencoder", "dense")
class DenseAutoencoder(Autoencoder):
    """Squeezes a distance grid into one small code for each 8 x 8 x 8 cube."""

    kl_weight = 1e-3

    def __init__(self, settings):
        super().__init__()
        a, n = settings.autoencoder, settings.data.grid
        if n % CUBE or a.latent_tokens != (n // CUBE) ** 3:
            raise SettingsError(
                f"autoencoder.latent_tokens must be {(n // CUBE) ** 3} for data.grid={n}, "
                f"one for each cube of {CUBE} cells, not {a.latent_tokens}"
            )
        self.encoder = make_encoder(a.width, a.latent_channels)
        self.decoder = make_decoder(a.width, a.latent_channels)

    def codes(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Middle and spread of the codes for grids (batch, n, n, n)."""
        mean, log_var = self.encoder(values.clamp(-BAND, BAND)[:, None] / BAND).chunk(2, dim=1)
        return mean, log_var.clamp(-10, 5)

    def encode(self, shape: GridField) -> Latent:
        """The middle of each code, as (batch, tokens, channels). Nothing random here."""
        return Latent(self.codes(shape.values)[0].flatten(2).transpose(1, 2))

    def decode(self, latent: Latent) -> GridField:
        """Rebuild the distance grids."""
        tokens = latent.raw().transpose(1, 2)
        side = round(tokens.shape[2] ** (1 / 3))
        return GridField(self.decoder(tokens.unflatten(2, (side,) * 3))[:, 0] * BAND)

    def loss(self, shape: GridField) -> torch.Tensor:
        """Rebuilding error, plus a little KL to keep the codes tidy."""
        mean, log_var = self.codes(shape.values)
        rebuilt = self.decoder(mean + torch.randn_like(mean) * (log_var / 2).exp())  # the wobble
        error = F.l1_loss(rebuilt, shape.values.clamp(-BAND, BAND)[:, None] / BAND)
        return error + self.kl_weight * pull_to_center(mean, log_var)
