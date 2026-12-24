"""The simplest way to squeeze a shape: average blocks of cells. Nothing is learned."""

import torch
import torch.nn.functional as F

from flow3d.core.settings import SettingsError
from flow3d.core.stages import Autoencoder, GridField, Latent, register

SMALL = 16  # cells per side after averaging
PATCH = 4  # cells per side that go into one token
BAND = 0.125  # distances beyond this are cut off: far from the surface they carry no detail


def to_tokens(grid: torch.Tensor, patch: int = PATCH) -> torch.Tensor:
    """Cut (batch, n, n, n) into cubes: (batch, (n/patch)^3 tokens, patch^3 numbers)."""
    b, n = len(grid), grid.shape[-1] // patch
    cut = grid.reshape(b, n, patch, n, patch, n, patch)
    return cut.permute(0, 1, 3, 5, 2, 4, 6).reshape(b, n**3, patch**3)


def from_tokens(tokens: torch.Tensor, patch: int = PATCH) -> torch.Tensor:
    """The reverse of `to_tokens`."""
    b, n = len(tokens), round(tokens.shape[1] ** (1 / 3))
    cut = tokens.reshape(b, n, n, n, patch, patch, patch)
    return cut.permute(0, 1, 4, 2, 5, 3, 6).reshape(b, *(n * patch,) * 3)


@register("autoencoder", "simple")
class BlockAverage(Autoencoder):
    """Shrinks the grid to 16 cells per side, and scales distances to about [-1, 1]."""

    trainable = False
    normalize_latents = False

    def __init__(self, settings):
        super().__init__()
        self.grid = settings.data.grid
        if self.grid % SMALL:
            raise SettingsError(f"data.grid must be a multiple of {SMALL}, not {self.grid}")

    def encode(self, shape: GridField) -> Latent:
        """Average blocks of cells, then cut the small grid into tokens."""
        small = F.avg_pool3d(shape.values[:, None], self.grid // SMALL)[:, 0]
        return Latent(to_tokens(small.clamp(-BAND, BAND) / BAND))

    def decode(self, latent: Latent) -> GridField:
        """Put the small grid back together and enlarge it smoothly."""
        small = from_tokens(latent.raw()) * BAND
        size = (self.grid,) * 3
        big = F.interpolate(small[:, None], size, mode="trilinear", align_corners=False)
        return GridField(big[:, 0])
