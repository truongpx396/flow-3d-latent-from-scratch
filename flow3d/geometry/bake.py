# GENERATED from chapters/ch16_clean_mesh/main.py: edit the chapter, not this file.
"""Library code from chapters/ch16_clean_mesh. Its page explains every line."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from flow3d.core.conventions import Mesh
from flow3d.core.pictures import view_axes
from flow3d.geometry.lighting import AWAY, ZOOM, light_up
from flow3d.geometry.render import cover


def bleed(picture: torch.Tensor, known: torch.Tensor, steps: int = 8) -> torch.Tensor:
    """Let the colors (size, size, channels) run over the border of the known pixels."""
    values = (picture * known[..., None]).permute(2, 0, 1)[:, None]
    mask, window = known[None, None].float(), torch.ones(1, 1, 3, 3)
    for _ in range(steps):
        total, count = F.conv2d(values, window, padding=1), F.conv2d(mask, window, padding=1)
        values = torch.where(mask > 0, values, total / count.clamp(min=1))
        mask = (count > 0).float()
    middle = picture[known].mean(dim=0)[:, None, None, None]  # far away: any calm color
    return torch.where(mask > 0, values, middle)[:, 0].permute(1, 2, 0)


def bake(mesh: Mesh, places: np.ndarray, paint_at, size: int = 1024) -> tuple[torch.Tensor, float]:
    """The materials as a picture (size, size, 5), and the share of pixels claimed twice.

    `paint_at(points)` gives (count, 5): linear color, roughness and metalness.
    """
    flat = torch.as_tensor(places, dtype=torch.float32) * size
    corners = torch.as_tensor(mesh.vertices[mesh.faces], dtype=torch.float32)
    face, row, column, weight = cover(flat, size)
    points = (corners[face] * weight[..., None]).sum(1)
    picture, claims = torch.zeros(size, size, 5), torch.zeros(size, size)
    picture[row, column] = paint_at(points).float()
    inside = (weight > 1e-3).all(dim=-1)  # the border between two triangles belongs to both
    claims.index_put_((row[inside], column[inside]), torch.ones(()), accumulate=True)
    known = torch.zeros(size, size, dtype=torch.bool)
    known[row, column] = True
    twice = (claims > 1).sum() / known.sum()
    return bleed(picture, known), twice.item()


def textured_photo(mesh: Mesh, places, normals, texture, light="noon", turn=35.0, tilt=25.0,
                   size=128) -> torch.Tensor:  # fmt: skip
    """A linear photo with a mask, (size, size, 4). It knows only what the file contains.

    places: (triangles, 3, 2). normals: (triangles, 3, 3). texture: (pixels, pixels, 5).
    """
    axes = view_axes(turn, tilt)
    corners = torch.as_tensor(mesh.vertices[mesh.faces], dtype=torch.float32)
    seen = corners @ axes.T
    deep = AWAY - seen[..., 2]
    flat = torch.stack([seen[..., 0], -seen[..., 1]], dim=-1) / deep[..., None] * ZOOM + 0.5
    face, row, column, weight = cover(flat * size, size)
    near = 1 / (weight / deep[face]).sum(-1)
    pixel = row * size + column
    front = torch.full((size * size,), math.inf).scatter_reduce(0, pixel, near, "amin")
    first = near == front[pixel]
    face, pixel = face[first], pixel[first]
    share = (weight[first] / deep[face] * near[first][:, None])[..., None]  # weights in the world

    def blend(values) -> torch.Tensor:
        """The value of each pixel from the three corners of its triangle."""
        return (torch.as_tensor(values, dtype=torch.float32)[face] * share).sum(1)

    points, spot = blend(corners), (blend(places) * len(texture)).long().clamp(0, len(texture) - 1)
    eye = F.normalize(AWAY * axes[2] - points, dim=-1)
    paint = texture[spot[:, 1], spot[:, 0]]
    color = light_up(paint, F.normalize(blend(normals), dim=-1), eye, light)
    photo = torch.zeros(size * size, 4)
    photo[pixel] = torch.cat([color, torch.ones(len(color), 1)], dim=-1)
    return photo.view(size, size, 4)
