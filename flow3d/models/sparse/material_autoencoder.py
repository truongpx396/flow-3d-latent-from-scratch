# GENERATED from chapters/ch15_materials/main.py: edit the chapter, not this file.
"""Library code from chapters/ch15_materials. Its page explains every line."""

import torch

from flow3d.core.stages import Autoencoder, Latent, register
from flow3d.models.sparse.attention import to_rows
from flow3d.models.sparse.band import BandField, pick
from flow3d.models.sparse.ops import CORNERS, children
from flow3d.models.sparse.shape_autoencoder import (
    BandDecoder,
    BandEncoder,
    SparseAutoencoder,
    from_latent,
    to_latent,
)
from flow3d.models.sparse.tensor import Sparse

SPOTS = 8  # places with their own material in each brick: 2 x 2 x 2
NUMBERS = 5  # linear color, roughness, metalness


def paint_of(shape, band: Sparse) -> Sparse:
    """The materials at the spots of every brick, (bricks, 40)."""
    if isinstance(shape, PaintedBand):  # it knows them already
        return shape.paint
    corners = CORNERS.to(band.cells.device)
    spots = 2 * band.cells[:, None, 1:] + corners
    places = (spots + 0.5) / (2 * band.size) - 0.5
    rows, real = to_rows(band.put(places.flatten(1)))
    asked = shape.materials(rows.view(len(rows), -1, 3))
    return band.put(asked.view(*real.shape, SPOTS * NUMBERS)[real])


def squeeze_colors(paint: torch.Tensor) -> torch.Tensor:
    """Square roots of the colors. Roughness and metalness stay as they are."""
    spots = paint.unflatten(-1, (SPOTS, NUMBERS))
    return torch.cat([spots[..., :3].clamp(min=1e-6).sqrt(), spots[..., 3:]], dim=-1).flatten(-2)


def stretch_colors(paint: torch.Tensor) -> torch.Tensor:
    """The reverse, with every number kept between 0 and 1."""
    spots = paint.unflatten(-1, (SPOTS, NUMBERS)).clamp(0, 1)
    return torch.cat([spots[..., :3] ** 2, spots[..., 3:]], dim=-1).flatten(-2)


def look_up(paint: Sparse, points: torch.Tensor) -> torch.Tensor:
    """The material of the spot around each point: (batch, count, 3) to (batch, count, 5)."""
    fine = 2 * paint.size
    spot = ((points + 0.5) * fine).floor().long().clamp(0, fine - 1)
    owner = torch.arange(len(points), device=points.device)[:, None, None]
    brick = torch.cat([owner.expand(-1, points.shape[1], 1), spot // 2], dim=-1)
    row = paint.find(brick)
    corner = (spot % 2 * torch.tensor([4, 2, 1], device=points.device)).sum(-1)
    for i in (row == len(paint)).any(dim=1).nonzero()[:, 0].tolist():
        lost = row[i] == len(paint)  # these points lie outside of all bricks
        mine = (paint.cells[:, 0] == i).nonzero()[:, 0]
        if len(mine):
            gap = torch.cdist(brick[i, lost, 1:].float(), paint.cells[mine, 1:].float())
            row[i, lost] = mine[gap.argmin(dim=1)]
    return paint.values.view(-1, SPOTS, NUMBERS)[row.clamp(max=len(paint) - 1), corner]


class PaintedBand(BandField):
    """Narrow bands with a material at every spot."""

    def __init__(self, band: Sparse, paint: Sparse, extra=None):
        super().__init__(band, extra)
        self.kept_paint = paint

    @property
    def paint(self) -> Sparse:
        """The materials as normal numbers. Data packs keep them as bytes, to save space."""
        whole = self.kept_paint.values
        if whole.dtype != torch.uint8:
            return self.kept_paint
        return self.kept_paint.put(stretch_colors(whole / 255))

    def materials(self, points: torch.Tensor) -> torch.Tensor:
        """Linear color, roughness and metalness (batch, count, 5) at any points."""
        return look_up(self.paint, points)

    def __getitem__(self, index) -> "PaintedBand":
        """Some of the objects."""
        index = slice(index, index + 1 or None) if isinstance(index, int) else index
        extra = {name: v[index] for name, v in self.extra.items()}
        return PaintedBand(pick(self.kept, index), pick(self.kept_paint, index), extra)

    def to(self, device) -> "PaintedBand":
        """The same objects on another device."""
        plain, p = super().to(device), self.kept_paint
        paint = Sparse(p.cells.to(device), p.values.to(device), p.size, p.batch)
        return PaintedBand(plain.kept, paint, plain.extra)


@register("autoencoder", "materials")
class MaterialAutoencoder(Autoencoder):
    """Shape and materials. The first channels of each token are the shape, the others the paint."""

    def __init__(self, settings):
        super().__init__()
        a = settings.autoencoder
        self.shape, self.channels = SparseAutoencoder(settings), a.latent_channels
        self.encoder = BandEncoder(SPOTS * NUMBERS, a.width, self.channels)
        self.decoder = BandDecoder(SPOTS * NUMBERS, a.width, 2 * self.channels, layers=1)

    def encode(self, shape) -> Latent:
        """Tokens with 2 * latent_channels numbers: first the shape, then the materials."""
        band = self.shape.band(shape)
        codes, paint = self.shape.encoder(band)[0], paint_of(shape, band)
        colors = self.encoder(paint.put(squeeze_colors(paint.values)))[0]
        return to_latent(codes.put(torch.cat([codes.values, colors.values], dim=-1)))

    def decode(self, latent: Latent) -> PaintedBand:
        """Bricks with distances and materials. The shape decides which bricks exist."""
        codes = from_latent(latent, self.shape.size)
        band = self.shape.decoder(codes.put(codes.values[:, : self.channels]))[0]
        paint = self.decoder(codes, children(codes, band))[0]
        return PaintedBand(band, paint.put(stretch_colors(paint.values)))

    def loss(self, shape) -> torch.Tensor:
        """The loss of the shape, plus how wrong the materials are."""
        band = self.shape.band(shape)
        paint = paint_of(shape, band)
        wanted = squeeze_colors(paint.values)
        with torch.no_grad():  # the paint must not change the shape tokens
            codes = self.shape.encoder(band)[0]
        colors = self.encoder(paint.put(wanted))[0].values
        noisy = colors + 0.05 * torch.randn_like(colors)
        both = codes.put(torch.cat([codes.values, noisy], dim=-1))
        rebuilt = self.decoder(both, children(codes, band))[0].values.float()
        tidy = 1e-3 * colors.float().square().mean()
        return self.shape.loss(shape) + (rebuilt - wanted).abs().mean() + tidy
