"""Needles stick out: the splats were free to grow, and the training showed only one side."""

import numpy as np
import torch
from fine_shapes import SIZE, furniture

from flow3d.core.conventions import linear_to_srgb
from flow3d.core.device import seeded
from flow3d.core.pictures import make_sheet
from flow3d.core.surface import grid_to_mesh, mesh_points
from flow3d.geometry.lighting import take_photo
from flow3d.models.splats.render import Splats, on_white, render_splats

FEW = [(30.0, 20.0), (40.0, 28.0)]
MANY = [(30.0 * i, -30 + 90 * (i * 0.618 % 1)) for i in range(12)]
BLUE = torch.tensor([0.09, 0.27, 0.67, 0.8, 0.0])


def fitted(mesh, sides: list, limit: bool, steps: int = 150) -> Splats:
    """Splats that were moved until they match the pictures from some sides."""
    photos = []
    for side in sides:
        raw = take_photo(mesh, lambda p: BLUE.expand(len(p), 5), "studio", *side, 96)
        photos.append(torch.cat([linear_to_srgb(raw[..., :3]) * raw[..., 3:], raw[..., 3:]], -1))
    points = mesh_points(mesh, 1200, seeded(0))[0].float()
    raw = {"center": points, "scale": torch.zeros(1200, 3), "opacity": torch.ones(1200),
           "rotation": torch.tensor([1.0, 0, 0, 0]).repeat(1200, 1),
           "color": BLUE[:3].repeat(1200, 1)}  # fmt: skip
    rates = {"center": 1e-3, "scale": 6e-2, "opacity": 5e-2, "rotation": 3e-2, "color": 1e-2}
    raw = {name: value.clone().requires_grad_() for name, value in raw.items()}
    optimizer = torch.optim.Adam([{"params": [raw[n]], "lr": rates[n]} for n in raw])

    def splats() -> Splats:
        """With a limit, the size stays between a third and twice of the start."""
        free = raw["scale"].clamp(-1.1, 0.7) if limit else raw["scale"]
        return Splats(raw["center"], 0.015 * free.exp(), raw["rotation"],
                      raw["opacity"].sigmoid(), raw["color"].clamp(0, 1))  # fmt: skip

    for step in range(steps):
        i = step % len(sides)
        loss = (render_splats(splats(), *sides[i], 96) - photos[i]).abs().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return splats()


def make():
    """The same objects from a side that the first training never showed."""
    rows = [[], []]
    for grid in furniture():
        mesh = grid_to_mesh(grid)
        for row, sides, limit in ((rows[0], FEW, False), (rows[1], MANY, True)):
            made = fitted(mesh, sides, limit)
            row.append((made, on_white(render_splats(made, -60.0, 15.0, SIZE))))
    needles = [max(s.scale.max().item() for s, _ in row) for row in rows]
    assert needles[0] > 2 * needles[1], needles
    names = ("two similar views, no limit of size", "twelve views from all around, and a limit")
    return make_sheet([(n, np.stack([p for _, p in r])) for n, r in zip(names, rows, strict=True)])
