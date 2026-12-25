# GENERATED from chapters/ch15_materials/main.py: edit the chapter, not this file.
"""Library code from chapters/ch15_materials. Its page explains every line."""

import torch

from flow3d.core.conventions import linear_to_srgb
from flow3d.core.device import seeded
from flow3d.core.stages import GridField, register
from flow3d.geometry.lighting import take_photo
from flow3d.simple.toy_furniture import Furniture, ToyFurniture, furniture_mesh, materials

PARTS_OF_TOYS = ("kind", "form", "center", "half", "paint")


class PaintedGrid(GridField):
    """Distance grids of toy furniture that also know the material at every place."""

    def materials(self, points: torch.Tensor) -> torch.Tensor:
        """Linear color, roughness and metalness (batch, count, 5) of the nearest part."""
        return materials(Furniture(*(self.extra[name] for name in PARTS_OF_TOYS)), points)


def random_light(random: torch.Generator) -> tuple:
    """A lamp from anywhere in front, white or a little colored, and some soft light."""
    turn, tilt, power, soft, *tint = torch.rand(7, generator=random).tolist()
    lamp = tuple((0.5 + 0.7 * power) * (0.7 + 0.3 * c) for c in tint)
    return (160 * turn - 80, 10 + 60 * tilt), lamp, (0.15 + 0.4 * soft,) * 3


def painted_photos(objects: Furniture, count: int, size: int, seed: int) -> torch.Tensor:
    """sRGB photos with masks as bytes: (objects, count, size, size, 4)."""
    random, photos = seeded(seed, 43), []
    for i in range(len(objects)):
        mesh, one = furniture_mesh(objects, i), objects[i]
        for _ in range(count):
            turn, tilt = torch.rand(2, generator=random).tolist()
            view = {"turn": 75 * (2 * turn - 1), "tilt": 5 + 30 * tilt, "size": size}
            photo = take_photo(mesh, lambda p, one=one: materials(one, p[None])[0],
                               random_light(random), **view)  # fmt: skip
            photo = torch.cat([linear_to_srgb(photo[..., :3]), photo[..., 3:]], dim=-1)
            photos.append((photo * 255).round().byte())
    return torch.stack(photos).unflatten(0, (-1, count))


@register("shape_source", "painted_furniture")
class PaintedFurniture(ToyFurniture):
    """Toy furniture with materials and photos."""

    def items(self, split: str) -> PaintedGrid:
        """Grids, the parts behind them, and two photos of each object."""
        plain, objects = super().items(split), self.objects(split)
        extra = plain.extra | {name: getattr(objects, name) for name in PARTS_OF_TOYS}
        extra["views"] = painted_photos(objects, 2, 80, self.seed + len(split))
        return PaintedGrid(plain.values, extra)
