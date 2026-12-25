# GENERATED from chapters/ch15_materials/main.py: edit the chapter, not this file.
"""Library code from chapters/ch15_materials. Its page explains every line."""

import math

import torch
import torch.nn.functional as F

from flow3d.core.conventions import Mesh, linear_to_srgb
from flow3d.core.pictures import view_axes
from flow3d.geometry.render import render


def dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """How much two directions agree. Below zero counts as almost nothing."""
    return (a * b).sum(-1, keepdim=True).clamp(min=1e-4)


def matte_and_shine(paint, normal, view, light) -> tuple[torch.Tensor, torch.Tensor]:
    """The two parts of what a surface sends back, for a lamp with the strength 1.

    paint: (count, 5) linear color, roughness, metalness. The three others are directions (count, 3)
    away from the surface.
    """
    color, rough, metal = paint[:, :3], paint[:, 3:4].clamp(min=0.05), paint[:, 4:]
    half = F.normalize(view + light, dim=-1)  # a mirror needs its normal exactly here
    to_light, to_eye, tilt = dot(normal, light), dot(normal, view), dot(normal, half)
    a = rough**4  # the standard squares the roughness twice
    spread = a / (math.pi * (tilt**2 * (a - 1) + 1) ** 2)
    hidden = 0.5 / (to_light * (to_eye**2 * (1 - a) + a).sqrt()
                    + to_eye * (to_light**2 * (1 - a) + a).sqrt())  # fmt: skip
    mirror = 0.04 * (1 - metal) + color * metal  # non-metals reflect 4% without any color
    mirror = mirror + (1 - mirror) * (1 - dot(view, half)) ** 5
    arrives = (normal * light).sum(-1, keepdim=True).clamp(min=0)
    matte = color * (1 - metal) * (1 - mirror) * arrives
    return matte, math.pi * spread * hidden * mirror * arrives


# name: (turn and tilt of the lamp in degrees, its color, the color of the soft light)
LIGHTS = {
    "noon": ((30.0, 60.0), (1.0, 1.0, 0.95), (0.25, 0.27, 0.30)),
    "evening": ((-70.0, 15.0), (1.2, 0.7, 0.35), (0.12, 0.14, 0.22)),
    "studio": ((60.0, 35.0), (0.5, 0.5, 0.55), (0.55, 0.55, 0.55)),
}


def light_up(paint: torch.Tensor, normal: torch.Tensor, view: torch.Tensor, light) -> torch.Tensor:
    """The linear color that we see, (count, 3). light: a name, or three entries as in `LIGHTS`."""
    (turn, tilt), lamp, soft = LIGHTS[light] if isinstance(light, str) else light
    to_lamp = view_axes(turn, tilt)[2].expand_as(normal)
    matte, shine = matte_and_shine(paint, normal, view.expand_as(normal), to_lamp)
    everywhere = paint[:, :3] * torch.tensor(soft)  # a simple stand-in for sky and walls
    return (matte + shine) * torch.tensor(lamp) + everywhere


AWAY = 2.6  # the camera is so far from the center that no part of any object is cut off
ZOOM = 0.5 / math.tan(math.radians(40) / 2)  # the angle of view of `render`: 40 degrees


def take_photo(mesh: Mesh, paint_at, light="noon", turn=35.0, tilt=25.0, size=128) -> torch.Tensor:
    """A linear photo with a mask, (size, size, 4). `paint_at(points)` gives (count, 5)."""
    drawn, axes = render(mesh, size, turn, tilt, AWAY), view_axes(turn, tilt)
    row, column = drawn["mask"].nonzero().unbind(1)
    deep = drawn["depth"][row, column]
    across = ((column + 0.5) / size - 0.5) * deep / ZOOM
    up = (0.5 - (row + 0.5) / size) * deep / ZOOM
    points = torch.stack([across, up, AWAY - deep], dim=-1) @ axes  # back into the world
    eye = F.normalize(AWAY * axes[2] - points, dim=-1)
    photo = torch.zeros(size, size, 4)
    seen = light_up(paint_at(points), drawn["normal"][row, column], eye, light)
    photo[row, column] = torch.cat([seen, torch.ones(len(seen), 1)], dim=-1)
    return photo


def develop(photo: torch.Tensor) -> torch.Tensor:
    """A linear photo on a white background as sRGB bytes, (size, size, 3), ready for a file."""
    mask = photo[..., 3:]
    return (linear_to_srgb(photo[..., :3]) * mask + 0.965 * (1 - mask)).mul(255).round().byte()


def color_error(a: torch.Tensor, b: torch.Tensor) -> float:
    """The average Delta E between two linear photos (size, size, 4), where both show the object."""
    from skimage.color import deltaE_ciede2000, rgb2lab

    both = (a[..., 3] > 0) & (b[..., 3] > 0)
    x, y = (rgb2lab(linear_to_srgb(p[..., :3][both]).numpy()) for p in (a, b))
    return float(deltaE_ciede2000(x, y).mean())
