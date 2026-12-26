# GENERATED from chapters/ch13_sparse_autoencoder/main.py: edit the chapter, not this file.
"""Library code from chapters/ch13_sparse_autoencoder. Its page explains every line."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.core.settings import SettingsError
from flow3d.core.stages import Autoencoder, Latent, register
from flow3d.models.dense_autoencoder import pull_to_center
from flow3d.models.sparse.attention import to_rows
from flow3d.models.sparse.band import BRICK, BandField, band_of
from flow3d.models.sparse.ops import SparseConv, children, down, neighbors, up
from flow3d.models.sparse.tensor import Sparse


class SparseBlock(nn.Module):
    """Look at the 26 neighbors, then think. Both results are added to the input."""

    def __init__(self, width: int):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.look = SparseConv(width, width)
        wide = 2 * width
        self.think = nn.Sequential(nn.Linear(width, wide), nn.GELU(), nn.Linear(wide, width))

    def forward(self, x: Sparse, near: torch.Tensor) -> Sparse:
        """near: the rows of all neighbors, from `neighbors(x)`."""
        x = x.put(x.values + self.look(x.put(self.norm1(x.values)), near).values)
        return x.put(x.values + self.think(self.norm2(x.values)))


class BandEncoder(nn.Module):
    """Bricks with some numbers each, to one middle and one spread for each 2 x 2 x 2 bricks."""

    def __init__(self, numbers: int, width: int, channels: int):
        super().__init__()
        self.enter, self.fine = nn.Linear(numbers, width // 2), SparseBlock(width // 2)
        self.widen, self.coarse = nn.Linear(width // 2, width), SparseBlock(width)
        self.squeeze = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * channels))

    def forward(self, band: Sparse) -> tuple[Sparse, torch.Tensor]:
        """The middle of each code as a list, and the spread (as a logarithm)."""
        x = band.put(self.enter(band.values))
        x = down(self.fine(x, neighbors(x)))
        x = x.put(self.widen(x.values))
        mean, log_var = self.squeeze(self.coarse(x, neighbors(x)).values).chunk(2, dim=-1)
        return x.put(mean), log_var.clamp(-10, 5)


class BandDecoder(nn.Module):
    """Codes to bricks. It also says which of the 8 bricks behind each code exist."""

    def __init__(self, numbers: int, width: int, channels: int, layers: int = 2):
        super().__init__()
        self.open = nn.Linear(channels, width)
        self.coarse = nn.ModuleList(SparseBlock(width) for _ in range(layers))
        self.exists = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 8))
        self.split = nn.Linear(width, 8 * (width // 2))  # another part for each child
        self.fine = nn.ModuleList(SparseBlock(width // 2) for _ in range(layers))
        self.leave = nn.Sequential(nn.LayerNorm(width // 2), nn.Linear(width // 2, numbers))

    def forward(self, codes: Sparse, keep: torch.Tensor | None = None) -> tuple:
        """keep: the true children (count, 8) in training. Without it, the guess decides."""
        x = codes.put(self.open(codes.values))
        near = neighbors(x)
        for block in self.coarse:
            x = block(x, near)
        exists = self.exists(x.values)
        keep = exists > 0 if keep is None else keep
        if not keep.any():  # an untrained model may drop everything: keep one brick
            keep = F.one_hot(exists.flatten().argmax(), exists.numel()).view_as(exists).bool()
        x = up(x.put(self.split(x.values)), keep)  # each child gets all 8 parts ...
        parts = x.values.unflatten(-1, (8, -1))
        row = torch.arange(len(x), device=keep.device)
        x = x.put(parts[row, child_numbers(x)])  # ... and keeps its own
        near = neighbors(x)
        for block in self.fine:
            x = block(x, near)
        return x.put(self.leave(x.values)), exists


def child_numbers(x: Sparse) -> torch.Tensor:
    """Which of its 8 brothers a cell is, from 0 to 7, in the order of `up`."""
    odd = x.cells[:, 1:] % 2
    return odd[:, 0] * 4 + odd[:, 1] * 2 + odd[:, 2]


def to_latent(codes: Sparse) -> Latent:
    """One row of tokens for each object, with the cell of each token and a mask."""
    tokens, real = to_rows(codes)
    places = to_rows(codes.put(codes.cells[:, 1:]))[0]
    return Latent(tokens, coords=places, mask=real)


def from_latent(latent: Latent, size: int) -> Sparse:
    """The list of codes again, without the filling."""
    real, tokens = latent.mask, latent.raw()
    cells = torch.cat([real.nonzero()[:, :1], latent.coords[real].long()], dim=1)
    return Sparse.of(cells, tokens[real], size, len(real))


def band_error(guess: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """The average error of distances. Within one cell of the surface it counts five times."""
    weight = 1 + 4 * (truth.abs() < 0.25)
    return (weight * (guess - truth).abs()).sum() / weight.sum()


@register("autoencoder", "sparse")
class SparseAutoencoder(Autoencoder):
    """Squeezes the band around a surface into one code for each active cube of 8 x 8 x 8 cells."""

    kl_weight = 1e-3

    def __init__(self, settings):
        super().__init__()
        a, n = settings.autoencoder, settings.data.grid
        if n % (2 * BRICK):
            raise SettingsError(f"data.grid must be a multiple of {2 * BRICK}, not {n}")
        self.size = n // (2 * BRICK)  # cubes per side
        self.encoder = BandEncoder(BRICK**3, a.width, a.latent_channels)
        self.decoder = BandDecoder(BRICK**3, a.width, a.latent_channels)

    def band(self, shape) -> Sparse:
        """The bricks of a shape, whether it comes as a full grid or as a band."""
        return shape.band if isinstance(shape, BandField) else band_of(shape.values)

    def encode(self, shape) -> Latent:
        """The middle of each code, with its cell."""
        return to_latent(self.encoder(self.band(shape))[0])

    def decode(self, latent: Latent) -> BandField:
        """Bricks again. The decoder chooses which ones exist."""
        return BandField(self.decoder(from_latent(latent, self.size))[0])

    def loss(self, shape) -> torch.Tensor:
        """Distances, existence of the children, and a little KL."""
        band = self.band(shape)
        codes, log_var = self.encoder(band)
        keep = children(codes, band)
        noisy = codes.put(codes.values + torch.randn_like(log_var) * (log_var / 2).exp())
        rebuilt, exists = self.decoder(noisy, keep)
        lost = F.binary_cross_entropy_with_logits(exists.float(), keep.float())
        tidy = pull_to_center(codes.values.float(), log_var.float())
        return band_error(rebuilt.values.float(), band.values) + 0.1 * lost + self.kl_weight * tidy
