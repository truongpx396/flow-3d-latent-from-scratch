<!-- GENERATED from main.py: edit main.py, not this file -->
# Color, Roughness and Metal

*Last verified: 2026-12-26.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch15_materials/main.ipynb), or on your own computer.

**In one sentence:** We give every spot of a surface a color, a roughness and a metalness, so that the object looks right under any light.

**Everyday analogy:** A photo of a red sofa at sunset looks orange. If you paint a new sofa in this orange, it looks wrong at noon. A good painter asks for the color of the cloth, not for the color in the photo.

## What you will build

A third stage for the generator of chapter 14. It looks at a photo and a finished shape, and paints the shape. You also write a small lighting function, and you compare your result with the true object in three kinds of light.

![A photo and a shape go in, and three numbers for every spot come out](images/overview.svg)

## At a glance

After this chapter you can:

- Explain the difference between a color in a photo and a material
- Calculate how a surface looks under a lamp, with linear colors
- Store and squeeze materials on the same sparse cells as the shape
- Train a flow model that paints a finished shape from a photo
- Judge materials in several kinds of light, and spot baked-in light

| | |
|---|---|
| Read first | chapter 11, chapter 13, chapter 14 |
| Reading time | about 45 minutes |
| Computing time | about 4 minutes on a laptop without a GPU |
| In Google Colab | not measured yet |
| With the exercises | about 3 hours, or 5.5 hours with the full-size work on a graphics card (estimate) |
| Memory and disk | 3 GB and 0.2 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (optional), Scale-up (required), Practitioner (optional) |

## A color is not a material

What we see is a mix of two things: the *material* of the object and the *light* around it. A picture stores the mix. A 3D object must store only the material, because the light will change.

### Work it out on paper

A lamp shines on a red cloth. The cloth sends back 50% of the red light, 4% of the green and 4% of the blue: (0.50, 0.04, 0.04).

How much light arrives depends on the angle. When the lamp is straight above the cloth, all of it arrives. When the light comes in at an angle of 60 degrees, it is spread over twice the area. The share is cos 60° = 0.5.

- What we see: 0.5 · (0.50, 0.04, 0.04) = (0.25, 0.02, 0.02), a dark red.
- A second cloth has the color (0.25, 0.02, 0.02), and the lamp is straight above it. We see the same dark red!

So one picture alone cannot tell us which cloth it is. The model has to learn what is likely. It has seen many objects in many kinds of light.

One more step happens when a picture is saved. The numbers above are **linear**: twice the light, twice the number. Files use other numbers, called sRGB, because our eyes see small steps in dark colors better. 0.25 becomes 0.54 in the file. In this project all calculations are linear, and only saving converts.

```python
import math

import torch

from flow3d.core.conventions import linear_to_srgb

cloth = torch.tensor([0.50, 0.04, 0.04])
seen = cloth * math.cos(math.radians(60))
print("what we see:   ", [round(v, 2) for v in seen.tolist()])
print("in a file:     ", [round(v, 2) for v in linear_to_srgb(seen).tolist()])
```

Expected output:

```text
what we see:    [0.25, 0.02, 0.02]
in a file:      [0.54, 0.15, 0.15]
```

## Three things to know about a spot

Nearly all 3D programs describe a material in the same way. It is called **physically based rendering** (PBR). Each spot of the surface has five numbers:

- **Base color**, three numbers: how much red, green and blue light the material sends back.
- **Roughness**, one number: 0 is a mirror, 1 is chalk. A rough surface spreads its shine over a wide area.
- **Metalness**, one number: 1 is metal, 0 is everything else. Metal has no color of its own under the shine. Its shine itself is colored, as with gold.

Now we need a function that turns these numbers and a light into what we see. It has two parts. The *matte* part is the one from the paper example. The *shine* is new: a bright spot where the surface works like a mirror for the lamp.

The formulas for the shine come from the [glTF standard](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#appendix-b-brdf-implementation), the format of our files. You do not have to remember them. `spread` says how wide the shine is, `hidden` how much the bumps of the surface cover each other, and `mirror` how strong the shine is at this angle.

```python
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
```

Three kinds of light are enough for a good test. Each has one lamp with a direction and a color, and a soft light from everywhere. In real life, the soft light comes from the sky and the walls.

```python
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
```

A ball shows it best. We go from smooth to rough, once for red plastic and once for brass.

```python
import numpy as np

from flow3d.core.conventions import cell_centers
from flow3d.core.pictures import make_sheet
from flow3d.core.show import show
from flow3d.core.surface import grid_to_mesh

ball = grid_to_mesh(cell_centers(96).norm(dim=-1) - 0.45)
things = {"red plastic": (0.5, 0.04, 0.04, 0.0), "brass": (0.7, 0.45, 0.12, 1.0)}
rows = []
for name, (*color, metal) in things.items():
    row = []
    for rough in (0.15, 0.3, 0.5, 0.75, 1.0):
        paint = torch.tensor([*color, rough, metal])
        photo = take_photo(ball, lambda p, paint=paint: paint.expand(len(p), -1))
        row.append(develop(photo).numpy())
    rows.append((f"{name}, roughness 0.15 to 1", np.stack(row)))
words = "Two rows of balls: red plastic and brass, from smooth on the left to rough on the right"
show(make_sheet(rows), "balls", words, exact=True)
```

![Two rows of balls: red plastic and brass, from smooth on the left to rough on the right](expected/images/balls.png)

## Painted furniture

Our toy furniture has had materials all the time: each part is made of wood, cloth, plastic or metal. So we know the truth for every spot. The shape source below gives the usual distance grids. In addition, it answers the question "which material is at this place?", and it brings photos.

The photos matter. Each one has its own camera angle and its own light, with a random lamp. So the model cannot learn "what I see is the material".

```python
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
```

For the photos, we need random lamps. The camera angles are random too, but mostly from the front.

```python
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
```

We make 1,000 toys for training and 32 for the test. The second line below cuts out the objects and frames them, as in chapter 11.

```python
import time

from flow3d.core.settings import load
from flow3d.core.stages import build
from flow3d.models.image_guidance import conditions

settings = load("configs/smoke.toml")
source, start = build("shape_source", "painted_furniture", settings), time.perf_counter()
train, test = source.items("train"), source.items("test")
photos = conditions(source, train, "train", settings, "cpu")
test_photos = conditions(source, test, "test", settings, "cpu")
seconds = time.perf_counter() - start
print(f"{len(train)} objects with photos {tuple(photos.shape[1:])} in {seconds:.0f} s")
shown = photos[:7, 0].permute(0, 2, 3, 1).numpy().repeat(2, 1).repeat(2, 2)
rows = [("photos in random light", shown)]
show(make_sheet(rows), "photos", "Seven painted pieces, each in its own light", exact=True)
```

Expected output:

```text
1000 objects with photos (2, 3, 64, 64) in 20 s
```

![Seven painted pieces, each in its own light](expected/images/photos.png)

## Paint on the same cells

Where do we store the five numbers? In the same places as the shape! Chapter 13 made a list of bricks near the surface, with 4 × 4 × 4 cells each. We cut each brick into 2 × 2 × 2 spots, and each spot gets one material. So a brick has 8 · 5 = 40 more numbers.

Why not one material per cell? Because we do not need it. Most parts have one even color. And our eyes forgive a soft border between two colors more than a crooked edge.

One detail: the network works with the square roots of the colors. Then an error in a dark color counts more, as it does for our eyes.

```python
import torch

from flow3d.core.stages import Autoencoder, Latent, register
from flow3d.models.sparse.attention import to_rows
from flow3d.models.sparse.band import BandField, pick
from flow3d.models.sparse.ops import CORNERS, children
from flow3d.models.sparse.shape_autoencoder import (
    BandDecoder,
    BandEncoder,
    SparseAutoencoder,
    from_latent,
    to_latent,
)
from flow3d.models.sparse.tensor import Sparse

SPOTS = 8  # places with their own material in each brick: 2 x 2 x 2
NUMBERS = 5  # linear color, roughness, metalness


def paint_of(shape, band: Sparse) -> Sparse:
    """The materials at the spots of every brick, (bricks, 40)."""
    if isinstance(shape, PaintedBand):  # it knows them already
        return shape.paint
    corners = CORNERS.to(band.cells.device)
    spots = 2 * band.cells[:, None, 1:] + corners
    places = (spots + 0.5) / (2 * band.size) - 0.5
    rows, real = to_rows(band.put(places.flatten(1)))
    asked = shape.materials(rows.view(len(rows), -1, 3))
    return band.put(asked.view(*real.shape, SPOTS * NUMBERS)[real])
```

These two small functions change between the numbers of the network and the real ones.

```python
def squeeze_colors(paint: torch.Tensor) -> torch.Tensor:
    """Square roots of the colors. Roughness and metalness stay as they are."""
    spots = paint.unflatten(-1, (SPOTS, NUMBERS))
    return torch.cat([spots[..., :3].clamp(min=1e-6).sqrt(), spots[..., 3:]], dim=-1).flatten(-2)


def stretch_colors(paint: torch.Tensor) -> torch.Tensor:
    """The reverse, with every number kept between 0 and 1."""
    spots = paint.unflatten(-1, (SPOTS, NUMBERS)).clamp(0, 1)
    return torch.cat([spots[..., :3] ** 2, spots[..., 3:]], dim=-1).flatten(-2)
```

To draw the result, we ask the other way around: which material is at this point? We compute the brick and the spot of the point, and look it up. If the point lies just outside of all bricks, we take the nearest spot.

```python
def look_up(paint: Sparse, points: torch.Tensor) -> torch.Tensor:
    """The material of the spot around each point: (batch, count, 3) to (batch, count, 5)."""
    fine = 2 * paint.size
    spot = ((points + 0.5) * fine).floor().long().clamp(0, fine - 1)
    owner = torch.arange(len(points), device=points.device)[:, None, None]
    brick = torch.cat([owner.expand(-1, points.shape[1], 1), spot // 2], dim=-1)
    row = paint.find(brick)
    corner = (spot % 2 * torch.tensor([4, 2, 1], device=points.device)).sum(-1)
    for i in (row == len(paint)).any(dim=1).nonzero()[:, 0].tolist():
        lost = row[i] == len(paint)  # these points lie outside of all bricks
        mine = (paint.cells[:, 0] == i).nonzero()[:, 0]
        if len(mine):
            gap = torch.cdist(brick[i, lost, 1:].float(), paint.cells[mine, 1:].float())
            row[i, lost] = mine[gap.argmin(dim=1)]
    return paint.values.view(-1, SPOTS, NUMBERS)[row.clamp(max=len(paint) - 1), corner]
```

With this function, we can write the finished shape. It is the `BandField` of chapter 13, plus paint.

```python
class PaintedBand(BandField):
    """Narrow bands with a material at every spot."""

    def __init__(self, band: Sparse, paint: Sparse, extra=None):
        super().__init__(band, extra)
        self.kept_paint = paint

    @property
    def paint(self) -> Sparse:
        """The materials as normal numbers. Data packs keep them as bytes, to save space."""
        whole = self.kept_paint.values
        if whole.dtype != torch.uint8:
            return self.kept_paint
        return self.kept_paint.put(stretch_colors(whole / 255))

    def materials(self, points: torch.Tensor) -> torch.Tensor:
        """Linear color, roughness and metalness (batch, count, 5) at any points."""
        return look_up(self.paint, points)

    def __getitem__(self, index) -> "PaintedBand":
        """Some of the objects."""
        index = slice(index, index + 1 or None) if isinstance(index, int) else index
        extra = {name: v[index] for name, v in self.extra.items()}
        return PaintedBand(pick(self.kept, index), pick(self.kept_paint, index), extra)

    def to(self, device) -> "PaintedBand":
        """The same objects on another device."""
        plain, p = super().to(device), self.kept_paint
        paint = Sparse(p.cells.to(device), p.values.to(device), p.size, p.batch)
        return PaintedBand(plain.kept, paint, plain.extra)
```

Real furniture comes from a data pack. There, the paint of each object lies in its own file, in the same order as the bricks of its band. The tool `tools/packs/add_bands.py --materials` makes these files. We do not use this source in the lesson.

```python
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from flow3d.core.settings import SettingsError
from flow3d.core.stages import register
from flow3d.data.bands import BandPack
from flow3d.models.sparse.material_autoencoder import PaintedBand, squeeze_colors


def save_paint(path: Path, paint: torch.Tensor) -> None:
    """The materials of one object (bricks, 40) as bytes, with the square roots of the colors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"paint": (squeeze_colors(paint) * 255).round().byte()}, str(path))


@register("shape_source", "painted_bands")
class PaintedPack(BandPack):
    """A data pack with fine bands and with materials on the same bricks."""

    def items(self, split: str) -> PaintedBand:
        """The bands of one split together with their paint."""
        plain = super().items(split)
        rows = [r["id"] for r in self.report["shapes"] if r["kept"] and r["split"] == split]
        files = [self.folder / f"paint-{self.grid}" / f"{name}.safetensors" for name in rows]
        if not all(file.exists() for file in files):
            tool = f"python tools/packs/add_bands.py {self.folder} --grid {self.grid}"
            raise SettingsError(f"{self.folder} needs materials: {tool} --materials")
        paint = [load_file(str(file))["paint"] for file in files]
        if [len(p) for p in paint] != plain.kept.counts().tolist():
            raise SettingsError(f"the materials in {self.folder} do not fit its bands")
        return PaintedBand(plain.kept, plain.kept.put(torch.cat(paint)), plain.extra)
```

Now the autoencoder. The shape part is the one of chapter 13, without any change. Beside it stands a second one for the materials, with its own tokens on the same cells. Its decoder also sees the shape tokens. So it does not have to store where the parts are, only what they are made of.

```python
@register("autoencoder", "materials")
class MaterialAutoencoder(Autoencoder):
    """Shape and materials. The first channels of each token are the shape, the others the paint."""

    def __init__(self, settings):
        super().__init__()
        a = settings.autoencoder
        self.shape, self.channels = SparseAutoencoder(settings), a.latent_channels
        self.encoder = BandEncoder(SPOTS * NUMBERS, a.width, self.channels)
        self.decoder = BandDecoder(SPOTS * NUMBERS, a.width, 2 * self.channels, layers=1)

    def encode(self, shape) -> Latent:
        """Tokens with 2 * latent_channels numbers: first the shape, then the materials."""
        band = self.shape.band(shape)
        codes, paint = self.shape.encoder(band)[0], paint_of(shape, band)
        colors = self.encoder(paint.put(squeeze_colors(paint.values)))[0]
        return to_latent(codes.put(torch.cat([codes.values, colors.values], dim=-1)))

    def decode(self, latent: Latent) -> PaintedBand:
        """Bricks with distances and materials. The shape decides which bricks exist."""
        codes = from_latent(latent, self.shape.size)
        band = self.shape.decoder(codes.put(codes.values[:, : self.channels]))[0]
        paint = self.decoder(codes, children(codes, band))[0]
        return PaintedBand(band, paint.put(stretch_colors(paint.values)))

    def loss(self, shape) -> torch.Tensor:
        """The loss of the shape, plus how wrong the materials are."""
        band = self.shape.band(shape)
        paint = paint_of(shape, band)
        wanted = squeeze_colors(paint.values)
        with torch.no_grad():  # the paint must not change the shape tokens
            codes = self.shape.encoder(band)[0]
        colors = self.encoder(paint.put(wanted))[0].values
        noisy = colors + 0.05 * torch.randn_like(colors)
        both = codes.put(torch.cat([codes.values, noisy], dim=-1))
        rebuilt = self.decoder(both, children(codes, band))[0].values.float()
        tidy = 1e-3 * colors.float().square().mean()
        return self.shape.loss(shape) + (rebuilt - wanted).abs().mean() + tidy
```

The shape and the paint train together, in one run.

```python
from flow3d.models.sparse.material_autoencoder import MaterialAutoencoder
from flow3d.train.optim import Muon


def fit(model, steps: int, peak: float, loss) -> float:
    """A short training. Returns the seconds."""
    optimizer, start = Muon(model.parameters(), lr=peak), time.perf_counter()
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = peak * min(1, (step + 1) / 50) * (1 - 0.95 * step / steps)
        value = loss()
        optimizer.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    return time.perf_counter() - start


many, steps, peak = len(train), settings.train.autoencoder_steps, settings.optim.lr
torch.manual_seed(0)
coder = MaterialAutoencoder(settings)
seconds = fit(coder, steps, peak, lambda: coder.loss(train[torch.randint(0, many, (8,))]))
print(f"autoencoder for shape and materials: {seconds:.0f} s")
```

Expected output:

```text
autoencoder for shape and materials: 204 s
```

## How wrong is a color?

We need one number for "these two pictures have different colors". The usual one is called *Delta E*. It is made so that equal steps look equal to our eyes:

- Below 2: hardly anybody sees a difference.
- About 10: you see it at once when both lie side by side.
- Above 30: another color.

We draw the object with the true materials and with ours, in all three lights, and compare the pixels. Both pictures use the *true shape*. So this score is only about the paint.

```python
def color_error(a: torch.Tensor, b: torch.Tensor) -> float:
    """The average Delta E between two linear photos (size, size, 4), where both show the object."""
    from skimage.color import deltaE_ciede2000, rgb2lab

    both = (a[..., 3] > 0) & (b[..., 3] > 0)
    x, y = (rgb2lab(linear_to_srgb(p[..., :3][both]).numpy()) for p in (a, b))
    return float(deltaE_ciede2000(x, y).mean())
```

First question: how much does the autoencoder lose? This is the best that the flow model can reach.

```python
from flow3d.geometry.lighting import color_error

meshes = [grid_to_mesh(grid) for grid in test.values[:16]]


def compare(painted, some: int = 16) -> dict[str, float]:
    """The color error of materials on the true shapes, for each light."""
    errors = dict.fromkeys(LIGHTS, 0.0)
    for i in range(some):
        for light in errors:
            true, ours = (take_photo(meshes[i], lambda p, f=f: f[i].materials(p[None])[0], light)
                          for f in (test, painted))  # fmt: skip
            errors[light] += color_error(true, ours) / some
    return errors


def table(results: dict[str, dict[str, float]]) -> None:
    """One line for each result."""
    print(f"{'':32}" + "".join(f"{light:>10}" for light in LIGHTS))
    for name, errors in results.items():
        print(f"{name:32}" + "".join(f"{e:10.1f}" for e in errors.values()))


with torch.no_grad():
    known = coder.encode(test)
    rebuilt = coder.decode(known)
results = {"rebuilt by the autoencoder": compare(rebuilt)}
table(results)
```

Expected output:

```text
                                      noon   evening    studio
rebuilt by the autoencoder             2.9       2.2       2.9
```

## A flow model that paints

The third stage is a close relative of the detail stage. It starts from noise at every used block, and walks to material tokens. It sees two things: the photo, and the finished shape.

How does it see the shape? In the simplest way: the shape token of a block lies right beside the noisy material token, and the network reads both.

```python
import torch

from flow3d.core.device import seeded
from flow3d.core.stages import Latent
from flow3d.models.sparse.structure_flow import PhotoGuided
from flow3d.nn.set_transformer import SetTransformer


class MaterialFlow(PhotoGuided):
    """Stage 3: invents material tokens for a finished shape."""

    def __init__(self, settings):
        size = settings.generator
        super().__init__(settings, size, settings.data.grid // 8)
        self.channels = settings.autoencoder.latent_channels
        other = 0 if self.eye is None else self.eye.width
        numbers = 2 * self.channels  # the shape token and the noisy material token
        self.net = SetTransformer(numbers, size.width, size.layers, size.heads, other)

    def arrow(self, x, t, known, real, seen) -> torch.Tensor:
        """known: the place (3 numbers) and the shape token of each block, side by side."""
        both = torch.cat([known[..., 3:], x], dim=-1)
        return super().arrow(both, t, known[..., :3], real, seen)[..., self.channels :]

    def known(self, latent: Latent) -> torch.Tensor:
        """What this stage knows about each block before it starts."""
        return torch.cat([latent.coords.to(latent.tokens), latent.tokens[..., : self.channels]], -1)

    def loss(self, latent: Latent, photo=None) -> torch.Tensor:
        """latent: tokens with shape and materials, as the `materials` autoencoder makes them."""
        some = slice(int(latent.mask.sum(1).max()))  # without needless filling
        known, real = self.known(latent)[:, some], latent.mask[:, some]
        return self.loss_of(latent.tokens[:, some, self.channels :], known, real, photo)

    def sample(self, latent: Latent, seed: int, photo=None) -> Latent:
        """The same latent with new materials."""
        shape = latent.tokens[..., : self.channels]
        noise = torch.randn(shape.shape, generator=seeded(seed, 7)).to(shape)
        colors = self.make(noise, self.known(latent), latent.mask, photo)
        return latent.with_tokens(torch.cat([shape, colors], dim=-1))
```

The training looks like the one of the detail stage. The test uses the *true* shapes, so all errors come from the paint. As in chapter 14, we also give the model wrong photos. If the errors stayed the same, it would ignore the photo.

```python
from dataclasses import replace

from flow3d.core.pipeline import join
from flow3d.models.sparse.material_flow import MaterialFlow

with torch.no_grad():
    codes = join([coder.encode(train[slice(i, i + 32)]) for i in range(0, many, 32)])
mean, std = codes.tokens[codes.mask].mean(0), codes.tokens[codes.mask].std(0)


def scaled(latent):
    """Every channel with the average 0 and the spread 1. The pipeline does the same."""
    return replace(latent, tokens=(latent.tokens - mean) / std, mean=mean, std=std)


ready = scaled(codes)
torch.manual_seed(0)
painter = MaterialFlow(settings)


def loss() -> torch.Tensor:
    """One batch, with one of the two photos for each object."""
    picked = torch.randint(0, many, (settings.train.batch_size,))
    return painter.loss(ready[picked], photos[picked, torch.randint(0, 2, (len(picked),))])


def paint(seen: torch.Tensor):
    """Paint the true test shapes from photos."""
    with torch.no_grad():
        return coder.decode(painter.sample(scaled(known), 0, seen))


seconds = fit(painter, settings.train.steps, peak, loss)
print(f"material stage: {seconds:.0f} s")
made = paint(test_photos[:, 0])
results["painted from the photo"] = compare(made)
results["painted from a wrong photo"] = compare(paint(test_photos[:, 0].roll(1, 0)))
table(results)
```

Expected output:

```text
material stage: 266 s
                                      noon   evening    studio
rebuilt by the autoencoder             2.9       2.2       2.9
painted from the photo                 7.2       5.5       6.9
painted from a wrong photo            25.3      20.8      25.4
```

And now with our own eyes. Each object stands next to the true one, in all three lights.

```python
def look(paint_at, i: int, light: str) -> np.ndarray:
    """One picture of a test object with some paint."""
    return develop(take_photo(meshes[i], paint_at, light)).numpy()


def of(painted, i: int):
    """The paint of one object as a function of points."""
    return lambda points: painted[i].materials(points[None])[0]


rows = [("the photo", test_photos[:6, 0].permute(0, 2, 3, 1).numpy().repeat(2, 1).repeat(2, 2))]
for light in ("noon", "evening"):
    for name, painted in (("true material", test), ("our paint", made)):
        row = np.stack([look(of(painted, i), i, light) for i in range(6)])
        rows.append((f"{name}, {light}", row))
words = "Six photos, and the painted objects next to the true ones at noon and in the evening"
show(make_sheet(rows), "painted", words, exact=True)
```

![Six photos, and the painted objects next to the true ones at noon and in the evening](expected/images/painted.png)

The model takes most of the light out of the photo. It works from any side, so it must also guess what the photo does not show.

Look for its mistakes, too. Some parts get the color of their neighbor, or a color that runs out in the middle of a board. The training was short, and each part of an object has its own paint.

## The other way: paint with pictures

There is a second family of methods, called *multi-view painting*. A picture model makes photos of the shape from several sides, and a program copies the pixels onto the surface. It has a big advantage: picture models have seen billions of photos, so they know more than any 3D model.

It has two typical problems:

- **Seams:** two pictures disagree a little, and a line stays where they meet. Places that no picture shows stay empty.
- **Light in the color:** the pictures contain light and shadow. If you copy the pixels, both are painted onto the object forever. This is called **baked-in light**.

Let us make the second mistake on purpose. We take one evening photo and copy its pixels onto the shape. The camera stays where it is, so there are no seams and no empty places. Only the light is wrong.

```python
def copy_pixels(photo: torch.Tensor, turn: float = 35.0, tilt: float = 25.0):
    """Paint that takes its color from a linear photo, with all light and shade in it."""
    size = len(photo)

    def paint_at(points: torch.Tensor) -> torch.Tensor:
        """Find the pixel that shows each point."""
        across, up, near = (points @ view_axes(turn, tilt).T).unbind(-1)
        column = ((across * ZOOM / (AWAY - near) + 0.5) * size).long().clamp(0, size - 1)
        row = ((0.5 - up * ZOOM / (AWAY - near)) * size).long().clamp(0, size - 1)
        chalk = torch.tensor([1.0, 0.0]).expand(len(points), 2)  # rough, and no metal
        return torch.cat([photo[row, column, :3], chalk], dim=-1)

    return paint_at
```

Now we look at these copies in all three lights, and compare them with our paint.

```python
copies = [copy_pixels(take_photo(meshes[i], of(test, i), "evening")) for i in range(16)]
errors = {}
for light in LIGHTS:
    pairs = [
        (take_photo(meshes[i], of(test, i), light), take_photo(meshes[i], copies[i], light))
        for i in range(16)
    ]
    errors[light] = sum(color_error(a, b) for a, b in pairs) / 16
results["copied from an evening photo"] = errors
table(results)
rows = []
for name, paint_for in (
    ("true material: noon, evening, studio", lambda i: of(test, i)),
    ("our paint", lambda i: of(made, i)),
    ("copied from an evening photo", lambda i: copies[i]),
):
    row = [look(paint_for(i), i, light) for i in (0, 1) for light in LIGHTS]
    rows.append((name, np.stack(row)))
words = "Two objects in three lights: true material, our paint, and copies of an evening photo"
show(make_sheet(rows), "baked", words, exact=True)
```

Expected output:

```text
                                      noon   evening    studio
rebuilt by the autoencoder             2.9       2.2       2.9
painted from the photo                 7.2       5.5       6.9
painted from a wrong photo            25.3      20.8      25.4
copied from an evening photo          19.7      13.9      22.8
```

![Two objects in three lights: true material, our paint, and copies of an evening photo](expected/images/baked.png)

In the last row, both chairs are too dark at noon, and one side looks as if it were in the shade. Even in the evening the copy is wrong. The evening light falls on it twice: once from the lamp, and once from its own color.

So a picture in one light proves nothing. Always look at a material in at least three lights.

Good multi-view methods know this problem. They train the picture model to make pictures of the *material* instead of photos. Then nothing is baked in. Many strong systems use both ways: pictures for the fine patterns, and a 3D model for the hidden places.

| | Paint in 3D, as here | Paint with pictures |
|---|---|---|
| Hidden places | Get paint like all others | Need extra pictures or a repair step |
| Seams | None | Must be blended |
| Fine patterns and text | Limited by the size of the spots | Very good |
| Light in the color | Learned from clean materials | Must be avoided on purpose |
| Needs | 3D objects with materials | A large picture model |

## Three stages as one generator

The last step is the wrapper. It is the generator of chapter 14 with one more part. The detail stage learns only the shape half of each token, and the material stage the other half.

```python
import torch

from flow3d.core.settings import SettingsError
from flow3d.core.stages import Latent, register
from flow3d.models.sparse.material_flow import MaterialFlow
from flow3d.models.sparse.two_stage import TwoStage


@register("generator", "three_stage")
class ThreeStage(TwoStage):
    """Structure, then detail, then materials."""

    def __init__(self, settings):
        if settings.autoencoder.name != "materials":
            raise SettingsError("generator 'three_stage' needs autoencoder.name = \"materials\"")
        super().__init__(settings)
        self.paint = MaterialFlow(settings)

    def parts(self) -> list:
        """The plan of the two-stage generator, with the materials before the last part."""
        *structure, (name, detail, detail_loss) = super().parts()
        channels = self.paint.channels

        def shape_loss(model, latent, seen):
            """The detail stage sees the first half of each token."""
            return detail_loss(model, latent.with_tokens(latent.tokens[..., :channels]), seen)

        def paint_loss(model, latent, seen):
            """The true shape is known, and the paint is asked for."""
            return model.loss(latent, seen)

        paint = ("material_generator", self.paint, paint_loss)
        return [*structure, paint, (name, detail, shape_loss)]

    def sample(self, condition, seed: int, count: int = 1) -> Latent:
        """A new shape first, and then the paint for it."""
        shape = super().sample(condition, seed, count)
        empty = torch.zeros_like(shape.tokens)
        both = shape.with_tokens(torch.cat([shape.tokens, empty], dim=-1))
        return self.paint.sample(both, seed, condition)
```

These four models train one after another, after the autoencoder.

```python
model = build("generator", "three_stage", settings)
for name, part, _ in model.parts():
    print(f"{name:24}{sum(p.numel() for p in part.parameters()) / 1e6:5.1f} million weights")
```

Expected output:

```text
structure_autoencoder     0.2 million weights
structure_generator       1.0 million weights
material_generator        1.7 million weights
generator                 1.7 million weights
```

## Before and after

This table compares the generator before and after this chapter. The color errors are from our recorded run, as an average over the three lights.

| | Chapter 14 | Now |
|---|---|---|
| The result | A shape | A shape with color, roughness and metalness |
| Numbers for each token | 8 | 16 |
| Models after the autoencoder | 3 | 4 |
| Color error with the right photo | No color at all | About 6 |
| Color error with a wrong photo | No color at all | About 24 |
| Limit set by the autoencoder | No color at all | About 3 |

Is the paint good enough? There is no single number for all uses. The goals of this project are in [the list of targets](../../docs/targets.md). Always look at the pictures in more than one light.

## The script

`script.py` trains all models with the pipeline, one after another: the autoencoder, both structure models, the material stage and the detail stage. This takes longer than the lesson, about 9 minutes on our laptop. Then `flow3d sample` draws new painted shapes into the file `painted.png`. The 3D files themselves get their colors in chapter 16.

```python
import argparse
from pathlib import Path

from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load


def main(argv: list[str] | None = None) -> Path:
    """Train a generator for painted shapes from a settings file. Returns the run folder."""
    parser = argparse.ArgumentParser(description="Train a generator with materials")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("--resume", type=Path, help="continue this run folder")
    parser.add_argument("changes", nargs="*", help="such as train.steps=300")
    args = parser.parse_args(argv)
    folder = RunFolder(args.resume) if args.resume else None
    folder = folder or RunFolder.create(load(args.config, args.changes), args.runs)
    Pipeline(folder, model_id="three-stage").run()
    print(f"everything is in {folder.path}")
    return folder.path
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| The colors are [right in one light only](../../gallery/README.md#baked_light) | Light is baked into the color | Train on materials, not on photos. Test with three lights |
| All colors are too dark or too pale | sRGB numbers were used as linear ones, or converted twice | Convert once when loading, and once when saving |
| Metal looks like grey plastic | Metalness has a value in the middle | Metal is nearly always 0 or 1. Look at the values, and check the data |
| Colors run over the edges of parts | The spots are larger than the parts | Use smaller spots, or more of them for each brick |
| The paint ignores the photo | The photo is dropped too often, or guidance is too low | Compare with the paint from a wrong photo, as above |

## Going bigger

| | This chapter | Baseline (optional) | Pro size |
|---|---|---|---|
| Spots per side of the cube | 32 | 128 | 256 to 512 |
| Numbers for each token | 8 for the shape, 8 for the paint | 16 and 16 | 32 and 32 |
| Weights of the material stage | 2 million | 100 million | 300 million and more |
| Objects with materials | 1,000 toys | Those of our furniture pack with textures | Hundreds of thousands |

The settings for the baseline are in [configs/full.toml](configs/full.toml). Nobody has run them yet. Our capstone at baseline size makes shapes only, so this stage has its own budget.

## Recap

- A photo mixes material and light. A 3D object stores only the material.
- Color, roughness and metalness for each spot are enough for most objects.
- Calculate with linear colors. Convert to sRGB only when you save.
- Paint lies on the same cells as the shape, with its own tokens and its own flow model.
- Judge materials in several lights, or you will not see baked-in light.

## Quiz

Answer first, then open the explanation.

**Question 1.** Two photos show the same red. Do both objects have the same material?

- A. Yes, the same color means the same material
- B. Not always: a pale cloth in weak light can look like a dark cloth in strong light
- C. Only if both photos have the same size

<details><summary>Show the answer</summary>

- A is wrong. A photo shows the material and the light together.
- B is right. That is the example with the two cloths.
- C is wrong. The size of a photo changes nothing about its colors.

Read again: [A color is not a material](#a-color-is-not-a-material).

</details>

**Question 2.** When do we convert colors to sRGB?

- A. Before we calculate with light
- B. After every calculation
- C. Only when we save a picture

<details><summary>Show the answer</summary>

- A is wrong. Then twice the light would no longer be twice the number.
- B is wrong. Converting again and again makes all colors wrong.
- C is right. Files and screens want sRGB. All calculations are linear.

Read again: [A color is not a material](#a-color-is-not-a-material).

</details>

**Question 3.** Which numbers describe a brass door handle that many hands have polished?

- A. Low roughness, metalness 1
- B. High roughness, metalness 1
- C. Low roughness, metalness 0

<details><summary>Show the answer</summary>

- A is right. It is metal, and its shine is small and sharp.
- B is wrong. That would be old brass with a dull surface.
- C is wrong. Then the shine would be white, as on plastic.

Read again: [Three things to know about a spot](#three-things-to-know-about-a-spot).

</details>

**Question 4.** Why does the decoder for the materials also see the shape tokens?

- A. So that it can change the shape
- B. So that its own tokens need not store where the parts are
- C. Because the photo is missing there

<details><summary>Show the answer</summary>

- A is wrong. The shape is finished. The material part cannot change it.
- B is right. The border between a leg and a seat is already in the shape.
- C is wrong. That is true, but it is not the reason.

Read again: [Paint on the same cells](#paint-on-the-same-cells).

</details>

**Question 5.** An object looks perfect in the evening light of its photo, and far too orange at noon. What happened?

- A. The roughness is too high
- B. The shape is wrong
- C. The evening light was baked into the color

<details><summary>Show the answer</summary>

- A is wrong. Roughness changes the shine. It does not make things orange.
- B is wrong. Then it would look wrong in the evening too.
- C is right. The color holds the material and the light of one evening.

Read again: [The other way: paint with pictures](#the-other-way-paint-with-pictures).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch15.e1 | warm-up | Calculate what we see at another angle |
| ch15.e2 | warm-up | Choose the three numbers for real things |
| ch15.e3 | core | Average colors in the right way |
| ch15.e4 | core | Spot baked-in light |
| ch15.e5 | stretch | Take the light out of a photo |

## Further reading

- [The glTF 2.0 standard, appendix B](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#appendix-b-brdf-implementation): the formulas for matte and shine.
- [Physically Based Rendering](https://pbr-book.org/): a complete book about light, free to read.
- [Native and Compact Structured Latents for 3D Generation](https://arxiv.org/abs/2512.14692): shape and materials on the same sparse cells, at a large size.
- [Hunyuan3D 2.0](https://arxiv.org/abs/2501.12202): a system that paints with pictures from several sides.

**Next:** chapter 16 turns our shapes into clean files for real tools.
