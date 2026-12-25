"""Shapes made from formulas: sphere, box, cylinder, ring and capsule.

They need no download and no license, and their distances are exact.
"""

from dataclasses import dataclass

import torch

from flow3d.core.conventions import cell_centers
from flow3d.core.device import seeded
from flow3d.core.settings import SettingsError
from flow3d.core.stages import GridField, ShapeSource, register

FAMILIES = ("sphere", "box", "cylinder", "ring", "capsule")


@dataclass
class ShapeList:
    """A batch of shapes: a family number, two sizes in [0, 1], and the axis they point along."""

    family: torch.Tensor
    sizes: torch.Tensor
    axis: torch.Tensor

    def __len__(self) -> int:
        return len(self.family)

    def names(self) -> list[str]:
        """The family name of every shape."""
        return [FAMILIES[i] for i in self.family.tolist()]


def random_shapes(count: int, seed: int, families: tuple[str, ...] = FAMILIES) -> ShapeList:
    """Random shapes. The same seed gives the same shapes."""
    g = seeded(seed, 7)
    allowed = torch.tensor([FAMILIES.index(f) for f in families])
    return ShapeList(
        allowed[torch.randint(0, len(allowed), (count,), generator=g)],
        torch.rand(count, 2, generator=g),
        torch.randint(0, 3, (count,), generator=g),
    )


def _capped(side: torch.Tensor, along: torch.Tensor) -> torch.Tensor:
    """Distance to a solid from its distance to the side wall and to the flat ends."""
    q = torch.stack([side, along], dim=-1)
    return q.clamp(min=0).norm(dim=-1) + q.amax(dim=-1).clamp(max=0)


def distance(shapes: ShapeList, points: torch.Tensor) -> torch.Tensor:
    """Exact signed distance. `points` is (..., 3), the result is (batch, ...).

    Every shape is centered, and its longest side is exactly 1.
    """
    # Turn the points instead of the shapes, so that each formula can point along z.
    turned = torch.stack([torch.roll(points, -int(a) - 1, dims=-1) for a in shapes.axis])
    view = (-1,) + (1,) * (points.ndim - 1)
    u, v = (shapes.sizes[:, i].view(view) for i in (0, 1))
    across, along = turned[..., :2].norm(dim=-1), turned[..., 2]

    sphere = turned.norm(dim=-1) - 0.5

    half = torch.stack([0.15 + 0.35 * u, 0.15 + 0.35 * v, torch.full_like(u, 0.5)], dim=-1)
    q = turned.abs() - half
    box = q.clamp(min=0).norm(dim=-1) + q.amax(dim=-1).clamp(max=0)

    # Tall when u is large, flat when it is small. One of the two sizes is always 1.
    radius = torch.where(u > 0.5, 0.15 + 0.35 * v, torch.full_like(v, 0.5))
    height = torch.where(u > 0.5, torch.full_like(v, 0.5), 0.15 + 0.35 * v)
    cylinder = _capped(across - radius, along.abs() - height)

    tube = 0.08 + 0.12 * u
    ring = torch.stack([across - (0.5 - tube), along], dim=-1).norm(dim=-1) - tube

    round_end = 0.15 + 0.25 * u
    beyond = (along.abs() - (0.5 - round_end)).clamp(min=0)
    capsule = torch.stack([across, beyond], dim=-1).norm(dim=-1) - round_end

    every = torch.stack([sphere, box, cylinder, ring, capsule], dim=1)
    return every[torch.arange(len(shapes)), shapes.family]


def distance_grids(shapes: ShapeList, n: int) -> torch.Tensor:
    """Distances at the cell centers of an n x n x n grid, shape (batch, n, n, n)."""
    centers = cell_centers(n)
    parts = []
    for start in range(0, len(shapes), 250):  # small parts keep memory low
        chosen = slice(start, start + 250)
        part = ShapeList(shapes.family[chosen], shapes.sizes[chosen], shapes.axis[chosen])
        parts.append(distance(part, centers))
    return torch.cat(parts)


@register("shape_source", "formula")
class FormulaShapes(ShapeSource):
    """Random formula shapes. Training and test shapes come from different seeds."""

    card = "formula-shapes"

    def __init__(self, settings):
        self.data, self.seed = settings.data, settings.run.seed
        unknown = set(self.data.categories) - set(FAMILIES)
        if unknown:
            raise SettingsError(
                f"unknown shapes {sorted(unknown)}: choose from {', '.join(FAMILIES)}"
            )

    def shapes(self, split: str) -> ShapeList:
        """The formulas behind a split."""
        count = {"train": self.data.train_shapes, "test": self.data.test_shapes}[split]
        families = tuple(self.data.categories) or FAMILIES
        return random_shapes(count, self.seed * 2 + (split == "test"), families)

    def items(self, split: str) -> GridField:
        """All shapes of a split as distance grids."""
        return GridField(distance_grids(self.shapes(split), self.data.grid))
