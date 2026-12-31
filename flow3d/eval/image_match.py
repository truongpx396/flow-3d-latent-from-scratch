# GENERATED from chapters/ch18_evaluation/main.py: edit the chapter, not this file.
"""Library code from chapters/ch18_evaluation. Its page explains every line."""

import torch
import torch.nn.functional as F

from flow3d.core.conventions import cell_centers
from flow3d.core.metrics import shrink
from flow3d.core.pictures import view_axes
from flow3d.data.background import GREY, frame
from flow3d.models.image_guidance import photos_of

SIZE = 32  # pixels per side of an outline
VIEWS = [(turn, tilt) for turn in range(-180, 180, 15) for tilt in (10, 20, 30)]


def photo_outline(photo: torch.Tensor) -> torch.Tensor:
    """The outline (SIZE, SIZE) of an object on an even grey background, from (3, h, w) bytes."""
    seen = (photo.float() / 255 - GREY).abs().amax(dim=0) > 0.03
    rows, columns = torch.where(seen)
    out = torch.zeros(SIZE, SIZE, dtype=torch.bool)
    if len(rows) == 0:
        return out
    part = seen[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1].float()
    high, wide = (max(1, round(SIZE * n / max(part.shape))) for n in part.shape)
    top, left = (SIZE - high) // 2, (SIZE - wide) // 2
    small = F.interpolate(part[None, None], (high, wide), mode="area")[0, 0] > 0.5
    out[top : top + high, left : left + wide] = small
    return out


def outlines(grid: torch.Tensor, views: list[tuple]) -> torch.Tensor:
    """The outlines (views, SIZE, SIZE) of one distance grid from several sides."""
    grid = shrink(grid)  # 64 cells per side are enough for 32 pixels
    n, inside = grid.shape[-1], cell_centers(grid.shape[-1])[grid < 0]
    out = torch.zeros(len(views), SIZE, SIZE, dtype=torch.bool)
    if len(inside) == 0:
        return out
    axes = torch.stack([view_axes(*view) for view in views])  # right, up, toward the camera
    seen = torch.einsum("vij,pj->vpi", axes, inside)
    flat = seen[..., :2] * torch.tensor([1.0, -1.0]) / (2 - seen[..., 2:])
    half = 0.25 / n  # half of a cell, 2 units away
    low, high = flat.amin(1, keepdim=True) - half, flat.amax(1, keepdim=True) + half
    zoom = SIZE / (high - low).amax(dim=-1, keepdim=True)
    place = (flat - (low + high) / 2) * zoom + SIZE / 2
    view = torch.arange(len(views))[:, None].expand(place.shape[:2])
    for x in (-1, 0, 1):  # a cell is wider than its center: also mark its sides
        for y in (-1, 0, 1):
            pixel = place + 0.99 * half * zoom * torch.tensor([x, y])
            column, row = pixel.floor().long().clamp(0, SIZE - 1).unbind(-1)
            out[view, row, column] = True
    return out


def outline_match(grid: torch.Tensor, photo: torch.Tensor) -> tuple[float, torch.Tensor]:
    """How well the best view of a shape fits the photo, from 0 to 1, and the outline there."""
    wanted, ours = photo_outline(photo), outlines(grid, VIEWS)
    shared = (ours & wanted).flatten(1).sum(1)
    score = shared / (ours | wanted).flatten(1).sum(1).clamp(min=1)
    return score.max().item(), ours[score.argmax()]


def photos_shown(run, count: int) -> torch.Tensor | None:
    """The photos of the first test objects, (count, 3, 64, 64) bytes. None without photos."""
    if run.settings.condition.image_encoder == "none":
        return None
    shapes = run.items("test")[slice(0, count)]
    if "views" in shapes.extra:  # a data pack brings its own photos
        first = shapes.extra["views"][:, 0].float() / 255
        return torch.stack([(frame(v, 64) * 255).round().byte() for v in first])
    meshes = run.source.meshes("test")[:count]
    return photos_of(meshes, 2, 64, run.settings.run.seed + len("test"))[:, 0]
