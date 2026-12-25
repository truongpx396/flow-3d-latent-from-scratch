"""Still pictures of distance grids, drawn on the CPU without any 3D tool."""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from flow3d.core.conventions import Mesh, with_border

BACKGROUND = (246, 246, 248)
BLUE = (86, 142, 214)  # generated or rebuilt shapes
GREY = (150, 152, 160)  # real shapes


def view_axes(turn: float = 35.0, tilt: float = 25.0) -> torch.Tensor:
    """Right, up and toward-the-viewer directions (3 x 3) for a camera angle in degrees."""
    a, b = math.radians(turn), math.radians(tilt)
    toward = torch.tensor([math.sin(a) * math.cos(b), math.sin(b), math.cos(a) * math.cos(b)])
    right = F.normalize(torch.linalg.cross(torch.tensor([0.0, 1.0, 0.0]), toward), dim=0)
    return torch.stack([right, torch.linalg.cross(toward, right), toward])


@torch.no_grad()
def shade(
    grids: torch.Tensor,
    size: int = 128,
    turn: float = 35.0,
    tilt: float = 25.0,
    color: tuple[int, int, int] = BLUE,
) -> np.ndarray:
    """Draw distance grids (batch, n, n, n). Returns pictures (batch, size, size, 3)."""
    grids = grids.detach().float().cpu()
    n, solid = grids.shape[-1], with_border(grids)
    shrink = n / (n + 2)  # the border makes the cube a little larger
    right, up, toward = view_axes(turn, tilt)
    line = (torch.arange(size) + 0.5) / size * 1.5 - 0.75
    y, x = torch.meshgrid(-line, line, indexing="ij")
    start = x[..., None] * right + y[..., None] * up + 0.9 * toward
    depth = torch.linspace(0, 1.8, 2 * n + 32)
    points = start[None] - depth[:, None, None, None] * toward  # (steps, size, size, 3)
    outside = (points.abs() > 0.5 * (n + 2) / n).any(dim=-1)
    where = (points * 2 * shrink).flip(-1)[None]
    pictures = []
    for grid in solid:
        values = F.grid_sample(grid[None, None], where, align_corners=False)[0, 0]
        values = torch.where(outside, torch.ones_like(values), values)
        hit = values < 0
        first = hit.float().argmax(dim=0)
        seen = hit.any(dim=0)
        before = (first - 1).clamp(min=0)
        v1 = values.gather(0, first[None])[0]
        v0 = values.gather(0, before[None])[0]
        blend = (v0 / (v0 - v1).clamp(min=1e-6)).clamp(0, 1)
        distance = depth[before] + blend * (depth[first] - depth[before])
        surface = start - distance[..., None] * toward
        normal = _normals(grid, surface, n)
        light = F.normalize(0.5 * right + 0.8 * up + toward, dim=0)
        bright = 0.35 + 0.65 * (normal @ light).clamp(min=0)
        base = torch.tensor(color, dtype=torch.float32)
        picture = torch.where(
            seen[..., None], base * bright[..., None], torch.tensor(BACKGROUND).float()
        )
        pictures.append(picture.clamp(0, 255).round().to(torch.uint8).numpy())
    return np.stack(pictures)


def _normals(grid: torch.Tensor, surface: torch.Tensor, n: int) -> torch.Tensor:
    ways = []
    for axis in range(3):
        step = torch.zeros(3)
        step[axis] = 0.75 / n
        pair = []
        for sign in (1, -1):
            where = ((surface + sign * step) * 2 * n / (n + 2)).flip(-1)[None, None]
            pair.append(
                F.grid_sample(grid[None, None], where, align_corners=False, padding_mode="border")[
                    0, 0, 0
                ]
            )
        ways.append(pair[0] - pair[1])
    return F.normalize(torch.stack(ways, dim=-1), dim=-1)


def make_sheet(rows: list[tuple[str, np.ndarray]]) -> Image.Image:
    """Labelled rows of pictures in one image."""
    size = rows[0][1].shape[1]
    width = max(len(pictures) for _, pictures in rows) * size
    label = 18
    sheet = Image.new("RGB", (width, len(rows) * (size + label)), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    for r, (text, pictures) in enumerate(rows):
        top = r * (size + label)
        draw.text((6, top + 3), text, fill=(40, 40, 48))
        for c, picture in enumerate(pictures):
            sheet.paste(Image.fromarray(picture), (c * size, top + label))
    return sheet


def image_sheet(rows: list[tuple[str, np.ndarray]], path: Path | str) -> Path:
    """Save labelled rows of pictures as one PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    make_sheet(rows).save(path)
    return path


def draw_mesh(
    mesh: Mesh,
    size: int = 256,
    turn: float = 35.0,
    tilt: float = 25.0,
    color: tuple[int, int, int] = BLUE,
) -> Image.Image:
    """Draw a mesh by painting its triangles from back to front."""
    if len(mesh.faces) == 0:
        return Image.new("RGB", (size, size), BACKGROUND)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    low, high = vertices.min(0), vertices.max(0)
    vertices = (vertices - (low + high) / 2) / max((high - low).max(), 1e-9)
    right, up, toward = view_axes(turn, tilt).double().numpy()
    corners = vertices[mesh.faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True).clip(min=1e-12)
    light = 0.5 * right + 0.8 * up + toward
    light /= np.linalg.norm(light)
    bright = 0.35 + 0.65 * (normal @ light).clip(min=0)
    big = 2 * size  # draw at double size, then shrink, for smooth edges
    flat = np.stack([corners @ right, -(corners @ up)], axis=-1) / 1.5 * big + big / 2
    order = np.argsort((corners @ toward).mean(axis=1))
    order = order[(normal @ toward)[order] > 0]  # faces that look away are hidden
    picture = Image.new("RGB", (big, big), BACKGROUND)
    draw = ImageDraw.Draw(picture)
    for i in order:
        shade_of = tuple(int(c * bright[i]) for c in color)
        draw.polygon([tuple(p) for p in flat[i]], fill=shade_of, outline=shade_of)
    return picture.resize((size, size), Image.Resampling.LANCZOS)


def mesh_views(mesh: Mesh, size: int = 256) -> Image.Image:
    """One mesh from four sides, in a row."""
    sheet = Image.new("RGB", (4 * size, size), BACKGROUND)
    for i, turn in enumerate((35, 125, 215, 305)):
        sheet.paste(draw_mesh(mesh, size, turn), (i * size, 0))
    return sheet
