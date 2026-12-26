# GENERATED from chapters/ch17_splats/main.py: edit the chapter, not this file.
"""Library code from chapters/ch17_splats. Its page explains every line."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from flow3d.core.conventions import linear_to_srgb
from flow3d.core.pictures import view_axes
from flow3d.geometry.lighting import AWAY, ZOOM  # the camera of chapter 15
from flow3d.geometry.render import candidates

BLUR = 0.3  # in pixels². No splat gets smaller than this, or it would flicker between two pixels


@dataclass
class Splats:
    """The splats of one object. The first number of every shape is their count."""

    center: torch.Tensor  # (count, 3)
    scale: torch.Tensor  # (count, 3) along the axes of the splat, more than 0
    rotation: torch.Tensor  # (count, 4) w, x, y, z of any length
    opacity: torch.Tensor  # (count,) from 0 to 1
    color: torch.Tensor  # (count, 3) linear, with the light in it

    def __len__(self) -> int:
        return len(self.center)

    def __getitem__(self, rows) -> "Splats":
        """Some of the splats."""
        return Splats(*(getattr(self, name)[rows] for name in self.__annotations__))


def turn_matrix(rotation: torch.Tensor) -> torch.Tensor:
    """Four numbers w, x, y, z as a 3 x 3 table. Its columns are the axes of the splat."""
    w, x, y, z = F.normalize(rotation, dim=-1).unbind(-1)
    rows = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]  # fmt: skip
    return torch.stack(rows, dim=-1).unflatten(-1, (3, 3))


def flatten(splats: Splats, turn: float, tilt: float, size: int) -> tuple:
    """Each splat in the picture: middle (count, 2), covariance (count, 2, 2) and depth."""
    axes, focus = view_axes(turn, tilt), ZOOM * size
    x, y, near = (splats.center @ axes.T).unbind(-1)
    deep, zero = AWAY - near, torch.zeros_like(x)
    middle = torch.stack([size / 2 + focus * x / deep, size / 2 - focus * y / deep], dim=-1)
    # How the middle moves when the center moves a little to the right, up, or toward the camera.
    moves = torch.stack([focus / deep, zero, focus * x / deep**2,
                         zero, -focus / deep, -focus * y / deep**2], -1)  # fmt: skip
    arms = moves.unflatten(-1, (2, 3)) @ axes @ (turn_matrix(splats.rotation)
                                                 * splats.scale[:, None])  # fmt: skip
    return middle, arms @ arms.transpose(1, 2) + BLUR * torch.eye(2), deep


def render_splats(splats: Splats, turn=35.0, tilt=25.0, size=128) -> torch.Tensor:
    """An sRGB picture (size, size, 4): color times cover, and the cover from 0 to 1."""
    middle, spread, deep = flatten(splats, turn, tilt, size)
    order = deep.argsort()  # the nearest splat first
    middle, spread = middle[order], spread[order]
    with torch.no_grad():  # which splat touches which pixel, up to 3 times its width
        reach = 3 * spread.diagonal(dim1=1, dim2=2).sqrt()
        low = (middle - reach - 0.5).ceil().long().clamp(min=0)
        high = (middle + reach - 0.5).floor().long().clamp(max=size - 1)
        who, row, column = candidates(low, high)
        by_pixel = (row * size + column).argsort(stable=True)  # stable: the depth order stays
        who, row, column = who[by_pixel], row[by_pixel], column[by_pixel]
        pixel = row * size + column
        first = torch.ones_like(pixel, dtype=torch.bool)
        first[1:] = pixel[1:] != pixel[:-1]
    x, y = (torch.stack([column + 0.5, row + 0.5], dim=-1) - middle[who]).unbind(-1)
    a, b, c = spread[:, 0, 0], spread[:, 0, 1], spread[:, 1, 1]
    far = (c[who] * x**2 - 2 * b[who] * x * y + a[who] * y**2) / (a * c - b * b)[who]
    alpha = (splats.opacity[order][who] * torch.exp(-far / 2)).clamp(max=0.9999)
    blocked = torch.log1p(-alpha.double())  # a long sum needs more digits
    before = blocked.cumsum(0) - blocked
    share = alpha * (before - before[first][first.cumsum(0) - 1]).exp().to(alpha)
    paint = F.pad(linear_to_srgb(splats.color), (0, 1), value=1.0)[order][who]
    picture = torch.zeros(size * size, 4).index_add(0, pixel, paint * share[:, None])
    return picture.view(size, size, 4)


def on_white(picture: torch.Tensor) -> np.ndarray:
    """A picture of `render_splats` on our white background, as bytes for a file."""
    full = picture[..., :3] + 0.965 * (1 - picture[..., 3:])
    return (full.detach().clamp(0, 1) * 255).round().byte().numpy()


def splat_views(splats: Splats, size: int = 256) -> Image.Image:
    """One object from four sides, in a row."""
    sides = [on_white(render_splats(splats, turn, 25.0, size)) for turn in (35, 125, 215, 305)]
    return Image.fromarray(np.concatenate(sides, axis=1))


def numbers_for_viewer(splats: Splats) -> bytes:
    """13 decimals for each splat: center, covariance, sRGB color and opacity."""
    arms = turn_matrix(splats.rotation) * splats.scale[:, None]
    spread = (arms @ arms.transpose(1, 2)).flatten(1)[:, [0, 1, 2, 4, 5, 8]]
    table = [splats.center, spread, linear_to_srgb(splats.color), splats.opacity[:, None]]
    return torch.cat(table, dim=1).detach().cpu().numpy().astype("<f4").tobytes()


def render_on_gpu(splats: Splats, turn=35.0, tilt=25.0, size=128) -> torch.Tensor:
    """The same picture as `render_splats`, made by gsplat on an NVIDIA card."""
    from gsplat import rasterization

    device, focus = splats.center.device, ZOOM * size
    view = torch.eye(4)
    view[:3, :3] = view_axes(turn, tilt) * torch.tensor([[1.0], [-1.0], [-1.0]])  # y down, z away
    view[2, 3] = AWAY
    lens = torch.tensor([[focus, 0, size / 2], [0, focus, size / 2], [0, 0, 1.0]])
    color, cover, _ = rasterization(
        splats.center, F.normalize(splats.rotation, dim=-1), splats.scale, splats.opacity,
        linear_to_srgb(splats.color), view[None].to(device), lens[None].to(device), size, size,
        eps2d=BLUR)  # fmt: skip
    return torch.cat([color[0], cover[0]], dim=-1)
