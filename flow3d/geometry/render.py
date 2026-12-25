# GENERATED from chapters/ch02_storing_shapes/main.py: edit the chapter, not this file.
"""Library code from chapters/ch02_storing_shapes. Its page explains every line."""

import math

import torch
import torch.nn.functional as F

from flow3d.core.conventions import Mesh
from flow3d.core.pictures import BLUE, view_axes


def candidates(low: torch.Tensor, high: torch.Tensor) -> tuple:
    """Every (triangle, row, column) inside the boxes low..high, each (F, 2)."""
    wide = (high - low + 1).clamp(min=0)
    count = wide[:, 0] * wide[:, 1]
    face = torch.repeat_interleave(torch.arange(len(low)), count)
    step = torch.arange(len(face)) - (count.cumsum(0) - count)[face]
    column = low[face, 0] + step % wide[face, 0]
    return face, low[face, 1] + step // wide[face, 0], column


def cover(flat: torch.Tensor, size: int) -> tuple:
    """Which pixels each flat triangle (F, 3, 2) covers, and the weight of its corners."""
    low = flat.amin(dim=1).floor().long().clamp(0, size)
    high = flat.amax(dim=1).ceil().long().clamp(-1, size - 1)
    face, row, column = candidates(low, high)
    pixel = torch.stack([column + 0.5, row + 0.5], dim=-1)
    a, b, c = flat[face].unbind(dim=1)

    def area(p, q, r):
        """Twice the area of flat triangles, with a sign."""
        return (q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0])

    parts = torch.stack([area(pixel, b, c), area(a, pixel, c), area(a, b, pixel)], dim=-1)
    weight = parts / area(a, b, c)[:, None]
    hit = (weight >= 0).all(dim=-1)  # also False for triangles without any area
    return face[hit], row[hit], column[hit], weight[hit]


def render(
    mesh: Mesh,
    size: int = 256,
    turn: float = 35.0,
    tilt: float = 25.0,
    distance: float = 2.0,
    view: float = 40.0,
    color: tuple = BLUE,
) -> dict[str, torch.Tensor]:
    """Draw a mesh. Returns "color" and "normal" (size, size, 3), "depth" and "mask"."""
    axes = view_axes(turn, tilt)  # right, up, toward the camera
    corners = torch.as_tensor(mesh.vertices[mesh.faces], dtype=torch.float32)
    seen = corners @ axes.T
    deep = distance - seen[..., 2]  # how far each corner is in front of the camera
    zoom = 0.5 / math.tan(math.radians(view) / 2)
    flat = torch.stack([seen[..., 0], -seen[..., 1]], dim=-1) / deep[..., None] * zoom + 0.5
    face, row, column, weight = cover(flat * size, size)
    near = 1 / (weight / deep[face]).sum(-1)  # 1 / depth is straight in the picture
    place = row * size + column
    depth = torch.full((size * size,), math.inf).scatter_reduce(0, place, near, "amin")
    first = near == depth[place]
    owner = torch.full((size * size,), -1).scatter_(0, place[first], face[first])
    edge1, edge2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    normals = F.normalize(torch.linalg.cross(edge1, edge2), dim=-1)
    light = F.normalize(0.5 * axes[0] + 0.8 * axes[1] + axes[2], dim=0)
    mask, normal = owner >= 0, normals[owner]
    bright = 0.35 + 0.65 * (normal @ light).clamp(min=0)
    paint = torch.tensor(color) / 255 * bright[:, None]
    return {
        "color": torch.where(mask[:, None], paint, 0.965).view(size, size, 3),
        "normal": torch.where(mask[:, None], normal, 0.0).view(size, size, 3),
        "depth": torch.where(mask, depth, 0.0).view(size, size),
        "mask": mask.view(size, size),
    }
