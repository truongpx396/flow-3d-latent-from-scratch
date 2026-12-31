# GENERATED from chapters/ch11_image_to_3d/main.py: edit the chapter, not this file.
"""Library code from chapters/ch11_image_to_3d. Its page explains every line."""

from pathlib import Path

import torch
import torch.nn as nn

from flow3d.core.device import seeded
from flow3d.core.settings import Settings, SettingsError
from flow3d.core.stages import GridField, Latent, register
from flow3d.data.background import cut_out, frame, open_photo
from flow3d.flow.sampler import euler
from flow3d.geometry.render import render
from flow3d.models.vecset_flow import VecSetFlow
from flow3d.nn.image_encoder import (
    SIZES,
    WIDTHS,
    Features,
    TinyImageEncoder,
    encode_photos,
    load_dino,
)
from flow3d.train.precompute import fingerprint, remember

WIDE = 75.0  # the camera moves up to this many degrees to the left and to the right


def photos_of(meshes: list, count: int, size: int, seed: int) -> torch.Tensor:
    """Photos with random views, colors and light: bytes (shapes, count, 3, size, size)."""
    random, photos = seeded(seed, 41), []
    for mesh in meshes:
        for _ in range(count):
            turn, tilt, light, *color = torch.rand(6, generator=random).tolist()
            paint = tuple(int(40 + 200 * c) for c in color)
            view = {"turn": WIDE * (2 * turn - 1), "tilt": 5 + 30 * tilt, "color": paint}
            drawn = render(mesh, size + size // 4, **view)
            picture = (drawn["color"] * (0.7 + 0.6 * light)).clamp(0, 1)
            mask = drawn["mask"][..., None].float()
            photos.append(frame(torch.cat([picture, mask], dim=-1), size))
    return (torch.stack(photos).unflatten(0, (-1, count)) * 255).round().byte()


def follow(without: torch.Tensor, with_photo: torch.Tensor, strength: float) -> torch.Tensor:
    """The arrow without a photo, plus `strength` times what the photo adds."""
    return without + strength * (with_photo - without)


@register("generator", "photo_flow")
class PhotoFlow(VecSetFlow):
    """Flow matching on sets of vectors, guided by a photo."""

    def __init__(self, settings: Settings):
        name, width = settings.condition.image_encoder, settings.generator.width
        if name == "none":
            raise SettingsError("generator 'photo_flow' needs condition.image_encoder")
        tiny = name.startswith("scratch:")
        eye = TinyImageEncoder(width) if tiny else Features(width=WIDTHS[name])
        super().__init__(settings, other=eye.width)
        self.eye = eye
        self.nothing = nn.Parameter(torch.zeros(1, eye.count, eye.width))  # means "no photo"
        self.drop_rate, self.strength = settings.condition.drop_rate, settings.sample.guidance

    def loss(self, latent: Latent, condition: torch.Tensor | None = None) -> torch.Tensor:
        """The usual loss. A share of the photos is hidden."""
        seen = self.nothing.expand(len(latent), -1, -1)
        if condition is not None:
            hide = torch.rand(len(latent), device=seen.device) < self.drop_rate
            seen = torch.where(hide[:, None, None], seen, self.eye(condition))
        return super().loss(latent, seen)

    def sample(self, condition: torch.Tensor | None, seed: int, count: int = 1) -> Latent:
        """New sets for one photo, or for one photo each. None means without any photo."""
        noise = torch.randn(count, self.count, self.channels, generator=seeded(seed, 3))
        noise = noise.to(self.nothing.device)
        nothing = self.nothing.expand(count, -1, -1)
        if condition is None:
            return Latent(euler(self.velocity, noise, self.steps, nothing))
        photo = self.eye(condition.to(noise.device)).expand(count, -1, -1)

        def arrow(x: torch.Tensor, t: torch.Tensor, _=None) -> torch.Tensor:
            """Ask twice at once, with and without the photo."""
            both = self.velocity(torch.cat([x, x]), torch.cat([t, t]), torch.cat([photo, nothing]))
            with_photo, without = both.chunk(2)
            return follow(without, with_photo, self.strength)

        return Latent(euler(arrow, noise, self.steps))


def conditions(source, shapes: GridField, split: str, settings: Settings, device) -> torch.Tensor:
    """Photos of all shapes, ready for the generator: (shapes, photos of each, ...)."""
    name, size = settings.condition.image_encoder, SIZES[settings.condition.image_encoder]
    count = 4 if split == "train" else 2
    if "views" in shapes.extra:  # a data pack brings its own photos, with masks
        views = shapes.extra["views"][:, :count]
        count = views.shape[1]  # a pack may have fewer
        views = views.flatten(0, 1)
        photos = [(frame(v.float() / 255, size) * 255).round().byte() for v in views]
        photos = torch.stack(photos).unflatten(0, (-1, count))
    else:
        photos = photos_of(source.meshes(split), count, size, settings.run.seed + len(split))
    if name.startswith("scratch:"):
        return photos.to(device)
    encoder = load_dino(device, name)
    key, flat = fingerprint(encoder, photos), photos.flatten(0, 1)
    path = Path(f"output/features/{split}-{key}.safetensors")
    saved = remember(path, key, lambda: {"tokens": encode_photos(encoder, flat)})["tokens"]
    return saved.unflatten(0, (-1, count)).to(device)


def condition_from_file(path, settings: Settings, device, tool: str = "auto") -> torch.Tensor:
    """One photo of your own, cleaned and framed like the training photos."""
    name = settings.condition.image_encoder
    photo = (frame(cut_out(open_photo(path), tool), SIZES[name]) * 255).round().byte()[None]
    if name.startswith("scratch:"):
        return photo.to(device)
    return encode_photos(load_dino(device, name), photo).to(device)
