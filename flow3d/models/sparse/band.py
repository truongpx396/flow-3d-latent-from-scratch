# GENERATED from chapters/ch13_sparse_autoencoder/main.py: edit the chapter, not this file.
"""Library code from chapters/ch13_sparse_autoencoder. Its page explains every line."""

import torch
import torch.nn.functional as F

from flow3d.core.stages import Field, GridField
from flow3d.models.sparse.tensor import Sparse

BRICK = 4  # cells along each side of a brick
REACH = 4.0  # distances are cut off this many cells away from the surface


def to_bricks(grids: torch.Tensor) -> torch.Tensor:
    """Grids (batch, n, n, n) as bricks (batch, m, m, m, 64), where m = n / 4."""
    b, m, s = len(grids), grids.shape[-1] // BRICK, BRICK
    cut = grids.reshape(b, m, s, m, s, m, s).permute(0, 1, 3, 5, 2, 4, 6)
    return cut.reshape(b, m, m, m, s**3)


def from_bricks(bricks: torch.Tensor) -> torch.Tensor:
    """The reverse of `to_bricks`."""
    b, m, s = len(bricks), bricks.shape[1], BRICK
    cut = bricks.reshape(b, m, m, m, s, s, s).permute(0, 1, 4, 2, 5, 3, 6)
    return cut.reshape(b, m * s, m * s, m * s)


def band_of(grids: torch.Tensor) -> Sparse:
    """The bricks that touch the surface. Their 64 values are distances, scaled to -1 ... 1."""
    n = grids.shape[-1]
    bricks = to_bricks(grids * n)  # now a distance of 1 means one cell
    keep = (bricks.abs() < 1).any(dim=-1)
    return Sparse(keep.nonzero(), (bricks[keep] / REACH).clamp(-1, 1), n // BRICK, len(grids))


def sides_of_missing_bricks(band: Sparse) -> torch.Tensor:
    """-1 for inside and 1 for outside, for bricks that are not in the band. 0 for the others."""
    m, device = band.size, band.values.device
    signs = torch.zeros(band.batch, m + 2, m + 2, m + 2, device=device)  # with a border
    owner, *place = band.cells.T
    cubes = band.values.detach().float().view(-1, BRICK, BRICK, BRICK)
    for axis in range(3):
        for end, step in ((0, -1), (-1, 1)):  # the two outer layers along this axis
            beside = [p + 1 for p in place]
            beside[axis] = beside[axis] + step
            wall = cubes.select(axis + 1, end).flatten(1).mean(dim=1).sign()
            signs.index_put_((owner, *beside), wall, accumulate=True)
    known = torch.ones_like(signs, dtype=torch.bool)  # the border is always outside
    known[:, 1:-1, 1:-1, 1:-1] = False
    here = (owner, *(p + 1 for p in place))
    signs = torch.where(known, 1.0, signs.sign())
    signs[here], known[here] = 0.0, True
    for _ in range(3 * m):
        todo = (signs == 0) & ~known
        if not todo.any():
            break
        near = sum(signs.roll(step, axis) for axis in (1, 2, 3) for step in (1, -1))
        signs = torch.where(todo, near.sign(), signs)
    return signs[:, 1:-1, 1:-1, 1:-1]


def fill(band: Sparse) -> torch.Tensor:
    """Full distance grids from a band: distances near the surface, and the cut-off elsewhere."""
    bricks = sides_of_missing_bricks(band)[..., None].repeat(1, 1, 1, 1, BRICK**3)
    bricks = bricks.to(band.values.dtype)
    bricks[tuple(band.cells.T)] = band.values
    return from_bricks(bricks) * REACH / (band.size * BRICK)


def pick(band: Sparse, index) -> Sparse:
    """Some objects of a batch, in any order. An object may appear more than once."""
    chosen = torch.arange(band.batch, device=band.cells.device)[index]
    counts = band.counts()
    first, many = (counts.cumsum(0) - counts)[chosen], counts[chosen]
    owner = torch.repeat_interleave(torch.arange(len(chosen), device=many.device), many)
    step = torch.arange(len(owner), device=many.device) - (many.cumsum(0) - many)[owner]
    rows = first[owner] + step
    cells = torch.cat([owner[:, None], band.cells[rows, 1:]], dim=1)
    return Sparse(cells, band.values[rows], band.size, len(chosen))


class StoredBand(Field):
    """A batch of shapes as narrow bands, and what we can do without the full grids."""

    def __init__(self, band: Sparse, extra: dict[str, torch.Tensor] | None = None):
        self.kept, self.extra, self.grid_size = band, extra or {}, band.size * BRICK
        self._values = None

    @property
    def band(self) -> Sparse:
        """The bricks with normal numbers. Data packs keep them as int8, to save space."""
        whole = self.kept.values
        return self.kept.put(whole / 127) if whole.dtype == torch.int8 else self.kept

    def small(self, side: int = 64, device=None) -> torch.Tensor:
        """Coarse grids with one number for each brick. The full grids are never made."""
        if self.grid_size < BRICK * side:
            return super().small(side, device)
        parts = []
        for start in range(0, len(self), 32):
            band = self[start : start + 32].to(device).band
            coarse = sides_of_missing_bricks(band)
            coarse[tuple(band.cells.T)] = band.values.mean(dim=1)
            parts.append(F.avg_pool3d(coarse[:, None], band.size // side)[:, 0].cpu())
        return torch.cat(parts) * REACH / self.grid_size

    def memory(self) -> int:
        """How many bytes the bricks need."""
        kept = (self.kept.cells, self.kept.values)
        return sum(x.numel() * x.element_size() for x in kept)

    def __len__(self) -> int:
        return self.kept.batch


class BandField(StoredBand):
    """Narrow bands that can be used like full grids."""

    @property
    def values(self) -> torch.Tensor:
        """The full grids (batch, n, n, n), made when somebody asks for them."""
        if self._values is None:
            self._values = fill(self.band)
        return self._values

    def distance(self, points: torch.Tensor) -> torch.Tensor:
        """Distances at any points (batch, count, 3)."""
        return GridField(self.values).distance(points)

    def __getitem__(self, index) -> "BandField":
        """Some of the shapes, in any order. A shape may appear more than once."""
        if isinstance(index, int):
            index = slice(index, index + 1 or None)
        band = pick(self.kept, index)
        return BandField(band, {n: v[index] for n, v in self.extra.items()})

    def to(self, device) -> "BandField":
        """The same shapes on another device."""
        b = self.kept
        moved = Sparse(b.cells.to(device), b.values.to(device), b.size, b.batch)
        return BandField(moved, {n: v.to(device) for n, v in self.extra.items()})
