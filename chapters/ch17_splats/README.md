<!-- GENERATED from main.py: edit main.py, not this file -->
# From Latent to Gaussian Splats

*Last verified: 2026-12-26.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch17_splats/main.ipynb), or on your own computer.

**In one sentence:** We turn the same latent into thousands of soft, colored blobs that a computer can draw very quickly.

**Everyday analogy:** A painter can draw a chair with clean lines, or dab thousands of soft spots of paint onto the canvas. From close up you see the spots. From a step away you see a chair.

## What you will build

A second decoder for the end of our pipeline. It makes splats instead of triangles, and it learns only from pictures. For this you write a small splat renderer, a network that places the splats, and a file that ordinary splat viewers can open.

![One latent, two ways out: a mesh with materials, or splats that hold the finished light](images/overview.svg)

## At a glance

After this chapter you can:

- Explain what the 14 numbers of a splat mean
- Blend overlapping splats by hand, and write a small renderer that sorts them
- Train a decoder that turns a latent into splats, using only pictures
- Save splats in a file that ordinary viewers can open
- Choose between a mesh and splats for a real job

| | |
|---|---|
| Read first | chapter 02, chapter 13, chapter 15, chapter 16 |
| Reading time | about 40 minutes |
| Computing time | about 4 minutes on a laptop without a GPU |
| In Google Colab | not measured yet |
| With the exercises | about 5 hours (estimate) |
| Memory and disk | 2 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (optional), Scale-up (required), Practitioner (optional) |

## Fourteen numbers for one blob

Chapter 02 drew round blobs of one size. A real splat can be long, flat and turned. It needs 14 numbers:

| What | Numbers | Meaning |
|---|---|---|
| Center | 3 | Where the blob is |
| Scale | 3 | How far it reaches along its own three axes |
| Rotation | 4 | How these axes are turned. Four numbers are easier to learn than three angles. |
| Opacity | 1 | How much light it blocks in its middle, from 0 to 1 |
| Color | 3 | The color that we see |

The blob is strongest in its middle and fades out softly. The fading follows the bell curve of Gauss. That is why people say *Gaussian splats*.

There is one big difference to chapter 15. There, a spot stores its material, and the light comes later. A splat stores the finished color, with all light and shade in it.

### Work it out on paper

How do we draw blobs that overlap? Look at one pixel. A red splat covers it with an opacity of 0.6. Behind it lies a blue splat with an opacity of 0.5. The paper behind both is white.

- Red takes a share of 0.6. A share of 0.4 passes through.
- Blue takes half of what is left: 0.4 · 0.5 = 0.2. The other 0.2 passes through.
- White gets this last 0.2.

The pixel is 0.6 · red + 0.2 · blue + 0.2 · white = (0.8, 0.2, 0.4).

Now swap the two splats. Blue is in front and takes 0.5. Red gets 0.5 · 0.6 = 0.3, and white gets 0.2. The pixel is (0.5, 0.2, 0.7): purple instead of pink. So the order matters, and we must sort all splats by their depth.

```python
import torch


def shares(opacity: torch.Tensor) -> torch.Tensor:
    """How much each splat of one pixel counts. They are sorted from front to back."""
    passes = torch.cumprod(1 - opacity, dim=0)
    return opacity * torch.cat([torch.ones(1), passes[:-1]])


red, blue, white = torch.tensor([1.0, 0, 0]), torch.tensor([0, 0, 1.0]), torch.ones(3)
for name, colors, opacity in (("red in front ", (red, blue), (0.6, 0.5)),
                              ("blue in front", (blue, red), (0.5, 0.6))):  # fmt: skip
    share = shares(torch.tensor(opacity))
    pixel = share @ torch.stack(colors) + (1 - share.sum()) * white
    print(name, [round(v, 2) for v in pixel.tolist()])
```

Expected output:

```text
red in front  [0.8, 0.2, 0.4]
blue in front [0.5, 0.2, 0.7]
```

## Draw splats

A renderer for splats has three steps: flatten, sort and blend. We write a small one. It is fast enough for this lesson, and it can send gradients back to all 14 numbers.

**Step 1: flatten.** Seen from a camera, a blob in space is a soft ellipse in the picture. We describe its form with a small table of numbers, the **covariance**. It says how wide the blob is in every direction. Three things change this table: the scale and the rotation of the blob, the turn of the camera, and the distance. Things far away look smaller.

```python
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
```

The first function builds the axes of a splat from its four numbers. The second one brings each splat into the picture.

```python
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
```

**Step 2: sort.** Most splats touch only a few pixels. So we make a list of all pairs of a splat and a pixel. `candidates` from chapter 02 gives us the pixels inside a box around each ellipse. We sort the list by pixel, and inside each pixel by depth.

**Step 3: blend.** Now we need the light that passes through all splats in front. On paper we multiplied numbers. For a long list, there is a trick: the logarithm of a product is a sum. So one running sum over the whole list does the work for all pixels at once. We subtract the value at the start of each pixel.

One more detail. Our colors are linear, as always. But splat viewers blend the sRGB numbers of the screen, because the first splat programs did so. We do what they do. Otherwise our file would look different in their windows.

```python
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
```

Is it right? We compare it with a second version that is short, slow and hard to get wrong. It looks at every splat for every pixel, without any list and without any trick.

```python
from flow3d.core.conventions import linear_to_srgb
from flow3d.core.device import seeded
from flow3d.models.splats.render import Splats, flatten, on_white, render_splats


def slow_render(splats: Splats, turn: float, tilt: float, size: int) -> torch.Tensor:
    """Every pixel looks at every splat."""
    middle, spread, deep = flatten(splats, turn, tilt, size)
    line = torch.arange(size) + 0.5
    pixels = torch.stack(torch.meshgrid(line, line, indexing="xy"), dim=-1).view(-1, 1, 2)
    gap = pixels - middle
    far = torch.einsum("pni,nij,pnj->pn", gap, spread.inverse(), gap)
    order = deep.argsort()
    opacity = (splats.opacity * torch.exp(-far / 2))[:, order]
    share = torch.stack([shares(row) for row in opacity])
    color = share @ linear_to_srgb(splats.color)[order]
    return torch.cat([color, share.sum(1, keepdim=True)], dim=1).view(size, size, 4)


random = seeded(0)
some = Splats(torch.rand(60, 3, generator=random) - 0.5,
              torch.rand(60, 3, generator=random) * 0.08 + 0.005,
              torch.randn(60, 4, generator=random), torch.rand(60, generator=random),
              torch.rand(60, 3, generator=random))  # fmt: skip
apart = (render_splats(some, size=48) - slow_render(some, 35.0, 25.0, 48)).abs().max().item()
print(f"largest difference between both renderers: {apart:.3f} (0 to 1)")
```

Expected output:

```text
largest difference between both renderers: 0.015 (0 to 1)
```

The small rest comes from the edge: the quick version stops at three times the width of a splat. There, a blob has only 1% of its strength left.

On an NVIDIA card, use [gsplat](https://github.com/nerfstudio-project/gsplat). It does the same three steps, many times faster. The function `render_on_gpu` at the end of our module calls it.

## Fit one object first

Before we train a network, we test the renderer with one object. This is also how splats became famous: many photos of one place, and a computer that moves splats until all photos fit.

We take pictures of a toy chair from 24 sides. The light is always the same: the "studio" light of chapter 15. Then 3,000 splats start as small balls on the surface. In each step we draw them from one side, compare, and improve all 14 numbers of each splat.

```python
import math
import time

from flow3d.core.conventions import srgb_to_linear
from flow3d.core.pictures import make_sheet
from flow3d.core.show import show
from flow3d.core.surface import grid_to_mesh, mesh_points
from flow3d.geometry.lighting import take_photo
from flow3d.simple.toy_furniture import furniture_grids, materials, random_furniture

chair = random_furniture(1, 4, ("chair",))
chair_mesh = grid_to_mesh(furniture_grids(chair, 64)[0])


def photo(turn: float, tilt: float, size: int) -> torch.Tensor:
    """The chair in studio light, in the form of `render_splats`: sRGB times mask, and the mask."""
    raw = take_photo(chair_mesh, lambda p: materials(chair, p[None])[0], "studio", turn, tilt, size)
    return torch.cat([linear_to_srgb(raw[..., :3]) * raw[..., 3:], raw[..., 3:]], dim=-1)


sides = [(15.0 * i, -30 + 90 * (i * 0.618 % 1)) for i in range(24)]
photos = [photo(*side, 96) for side in sides]
start = torch.as_tensor(mesh_points(chair_mesh, 3000, seeded(1))[0], dtype=torch.float32)
free = {
    "center": (start.clone(), 5e-4),  # the start, and how fast it may change
    "scale": (torch.full((3000, 3), math.log(0.012)), 2e-2),
    "rotation": (torch.tensor([1.0, 0, 0, 0]).repeat(3000, 1), 1e-2),
    "opacity": (torch.zeros(3000), 5e-2),
    "color": (torch.zeros(3000, 3), 5e-2),
}
```

Some numbers have limits: a size is never negative, and an opacity lies between 0 and 1. The optimizer knows nothing about limits. So it works with free numbers, and we bend them into the allowed range: `exp` for the size, `sigmoid` for opacity and color.

```python
def bend(raw: dict) -> Splats:
    """Free numbers to real splats."""
    return Splats(raw["center"], raw["scale"].exp(), raw["rotation"], raw["opacity"].sigmoid(),
                  srgb_to_linear(raw["color"].sigmoid()))  # fmt: skip


raw = {name: value.requires_grad_() for name, (value, _) in free.items()}
optimizer = torch.optim.Adam([{"params": [raw[n]], "lr": lr} for n, (_, lr) in free.items()])
begin = time.perf_counter()
for _ in range(300):
    i = int(torch.randint(len(sides), (1,), generator=random))
    loss = (render_splats(bend(raw), *sides[i], 96) - photos[i]).abs().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
fitted = Splats(*(getattr(bend(raw), name).detach() for name in Splats.__annotations__))
new_sides = ((35.0, 25.0), (215.0, 25.0), (100.0, 55.0), (20.0, -25.0))  # not in the training
wrong = [(render_splats(fitted, *s, 96) - photo(*s, 96)).abs().mean().item() for s in new_sides]
one_object = sum(wrong) / len(wrong)
print(f"{len(fitted):,} splats, {time.perf_counter() - begin:.0f} s")
print(f"average error from four new sides: {one_object:.4f}")
true = np.stack([on_white(photo(*s, 200)) for s in new_sides])
ours = np.stack([on_white(render_splats(fitted, *s, 200)) for s in new_sides])
rows = [("the true chair", true), ("3,000 splats", ours)]
show(make_sheet(rows), "fitted", "The true chair and its splats from four new sides", exact=True)
```

Expected output:

```text
3,000 splats, 4 s
average error from four new sides: 0.0074
```

![The true chair and its splats from four new sides](expected/images/fitted.png)

From sides that no picture showed, the splats still make a chair. The renderer works, and its gradients do too.

Real programs for photos also add splats where details are missing, and remove those that nobody sees. We do not need this here, because we know the shape.

## From a latent to splats

Fitting takes seconds or minutes for each object. A decoder does it in one go. It has seen many objects, and it turns a latent directly into splats.

Which latent? The one that we have: the sparse tokens of chapter 13, or those with materials of chapter 15. The mesh decoder and the splat decoder share it. So the generator needs no change at all.

Where do the splats go? The shape is already known at this point. So we list all small cells that the surface passes through, and each cell gets a few splats. A splat may move only a little way out of its cell. This is also the plan of the open model [Trellis](https://github.com/microsoft/TRELLIS): first the active cells, then some splats for each of them.

1. The tokens look at their neighbors, as in chapter 13.
2. Each token hands a part of its knowledge to each of its 4 × 4 × 4 small cells.
3. The small cells look at their neighbors, too.
4. Each small cell writes 3 · 14 numbers: three splats.

```python
from pathlib import Path

import torch
import torch.nn as nn

from flow3d.core.conventions import cell_centers, linear_to_srgb, srgb_to_linear
from flow3d.core.settings import SettingsError
from flow3d.core.stages import Decoder, Field, Latent, register
from flow3d.core.surface import grid_to_mesh
from flow3d.geometry.lighting import take_photo
from flow3d.models.sparse.ops import neighbors
from flow3d.models.sparse.shape_autoencoder import SparseBlock, from_latent
from flow3d.models.sparse.tensor import Sparse
from flow3d.models.splats.export_ply import write_splats
from flow3d.models.splats.render import Splats, render_on_gpu, render_splats

EACH = 3  # splats for each small cell
SPLIT = 4  # small cells along each side of a token's cube
SMALL, LARGE = 0.3, 1.2  # the size of a splat stays between these, measured in small cells
SIDES = [(360 * 0.618 * i % 360, -25 + 80 * (i + 0.5) / 12) for i in range(12)]  # turn, tilt
CLAY = (0.55, 0.52, 0.48, 0.8, 0.0)  # the look of shapes without materials


def surface_cells(field: Field, size: int) -> torch.Tensor:
    """The cells (object, x, y, z) of a grid that the surface passes through, or almost."""
    points = cell_centers(size).view(1, -1, 3).to(field.values.device)
    distance = field.distance(points.expand(len(field), -1, -1))
    half = 0.87 / size  # from the middle of a cell to its corner
    return (distance.abs() < half).view(len(field), size, size, size).nonzero()
```

The last step bends the free numbers, as we did by hand. The size has a lower *and* an upper limit. Without the lower one, the splats get so small that you can look through the gaps. Without the upper one, some become long needles. They hide in the training pictures and stick out from all other sides.

```python
def bend(cells: torch.Tensor, free: torch.Tensor, places, size: int, count: int) -> list[Splats]:
    """Free numbers (cells, EACH, 14) to real splats, cut into one part for each object."""
    move, scale, rotation, opacity, color = free.split((3, 3, 4, 1, 3), dim=-1)
    middle = (cells[:, None, 1:] + 0.5) / size - 0.5
    all_of_them = Splats(
        middle + torch.tanh(places + move) / size,
        (SMALL + (LARGE - SMALL) * torch.sigmoid(scale - 1)) / size,
        rotation + torch.tensor([1.0, 0, 0, 0], device=free.device),  # 1, 0, 0, 0: not turned
        torch.sigmoid(opacity[..., 0] + 1),
        srgb_to_linear(torch.sigmoid(color)),
    )
    parts = [all_of_them[cells[:, 0] == i] for i in range(count)]
    return [Splats(*(getattr(p, n).flatten(0, 1) for n in p.__annotations__)) for p in parts]
```

And this is the network with its four steps.

```python
class SplatNet(nn.Module):
    """Tokens and the known shape to the splats of each object."""

    def __init__(self, channels: int, width: int, size: int):
        super().__init__()
        self.size, half = size, width // 2  # size: tokens per side of the cube
        self.enter = nn.Linear(channels, width)
        self.coarse = nn.ModuleList(SparseBlock(width) for _ in range(2))
        self.split = nn.Linear(width, SPLIT**3 * half)  # another part for each small cell
        self.fine = nn.ModuleList(SparseBlock(half) for _ in range(2))
        self.leave = nn.Sequential(nn.LayerNorm(half), nn.Linear(half, EACH * 14))
        self.leave[1].weight.data.mul_(0.1)  # all splats start almost alike ...
        nn.init.zeros_(self.leave[1].bias)
        self.places = nn.Parameter(0.5 * torch.randn(EACH, 3))  # ... but not in one place

    def forward(self, latent: Latent, field: Field) -> list[Splats]:
        """One `Splats` for each object of the batch."""
        x = from_latent(latent, self.size)
        cells = surface_cells(field, SPLIT * self.size)
        row = x.find(torch.cat([cells[:, :1], cells[:, 1:] // SPLIT], dim=1))
        cells, row = cells[row < len(x)], row[row < len(x)]  # small cells without a token: skip
        x, near = x.put(self.enter(x.values)), neighbors(x)
        for block in self.coarse:
            x = block(x, near)
        inside = cells[:, 1:] % SPLIT
        child = (inside[:, 0] * SPLIT + inside[:, 1]) * SPLIT + inside[:, 2]
        parts = self.split(x.values).unflatten(-1, (SPLIT**3, -1))[row, child]
        y = Sparse(cells, parts, SPLIT * self.size, len(field))
        near = neighbors(y)
        for block in self.fine:
            y = block(y, near)
        free = self.leave(y.values).float().unflatten(-1, (EACH, 14))
        return bend(cells, free, self.places, SPLIT * self.size, len(field))
```

### Learn from pictures

Now the lesson for the network. We have no "true" splats, and we do not need them. We have the true objects, so we take pictures of each one from 12 sides. In each step, the decoder makes splats, we draw them from one of these sides, and compare the two pictures.

The light must be the same in all pictures. The splats store it, so it belongs to what they learn.

```python
def true_picture(shape: Field, mesh, turn: float, tilt: float, size: int) -> torch.Tensor:
    """One object in studio light, in the form of `render_splats`."""

    def paint_at(points: torch.Tensor) -> torch.Tensor:
        """The material of the shape, or plain clay."""
        found = shape.materials(points[None])
        return torch.tensor(CLAY).expand(len(points), 5) if found is None else found[0]

    raw = take_photo(mesh, paint_at, "studio", turn, tilt, size)
    return torch.cat([linear_to_srgb(raw[..., :3]) * raw[..., 3:], raw[..., 3:]], dim=-1)


def true_pictures(shapes: Field, size: int) -> torch.Tensor:
    """All shapes from all sides: (shapes, sides, size, size, 4) as bytes."""
    taken = []
    for i in range(len(shapes)):
        one = shapes[i].to("cpu")
        mesh = grid_to_mesh(one.values[0])
        taken += [true_picture(one, mesh, *side, size) for side in SIDES]
    return (torch.stack(taken) * 255).round().byte().unflatten(0, (-1, len(SIDES)))


def latent_of(field: Field) -> Latent:
    """The latent of the first shape. The pipeline sends it along in `field.extra`."""
    if "tokens" not in field.extra:
        raise ValueError("this shape comes without its latent, so it cannot become splats")
    names = ("tokens", "coords", "mask")
    return Latent(*(field.extra[name][:1] for name in names)).to("cpu")
```

Two small helpers compare splats with a true picture. On an NVIDIA card, the fast renderer from later in this chapter draws.

```python
def draw(splats: Splats, turn: float, tilt: float, size: int) -> torch.Tensor:
    """With gsplat on an NVIDIA card, otherwise with our own renderer on the processor."""
    if splats.center.device.type == "cuda":
        return render_on_gpu(splats, turn, tilt, size)
    here = Splats(*(getattr(splats, n).cpu() for n in splats.__annotations__))
    return render_splats(here, turn, tilt, size)


def gap(splats: Splats, side: int, true: torch.Tensor) -> torch.Tensor:
    """The average difference between the drawn and the true picture of one side."""
    drawn = draw(splats, *SIDES[side], true.shape[1])
    return (drawn - true[side].to(drawn.device) / 255).abs().mean()
```

The class around the network is a decoder like `clean_mesh`, so the pipeline can use it by name. It has two more functions, because it must learn: `pictures` and `loss`.

```python
@register("decoder", "splats")
class SplatDecoder(nn.Module, Decoder):
    """Splats from sparse tokens. Learns from pictures of the training shapes."""

    trainable = True
    suffix = ".ply"
    pixels = 96  # per side of a training picture

    def __init__(self, settings):
        super().__init__()
        self.facts = {}
        a = settings.autoencoder
        if a.name not in ("sparse", "materials"):
            raise SettingsError("splats need autoencoder.name = 'sparse' or 'materials'")
        numbers = a.latent_channels * (2 if a.name == "materials" else 1)
        self.net = SplatNet(numbers, a.width, settings.data.grid // 8)

    def pictures(self, shapes: Field) -> torch.Tensor:
        """What the decoder learns from: (shapes, sides, size, size, 4) as bytes."""
        return true_pictures(shapes, self.pixels)

    def loss(self, latent: Latent, shape: Field, pictures: torch.Tensor) -> torch.Tensor:
        """The average difference between drawn and true pictures, from one side of each object."""
        side = torch.randint(0, len(SIDES), (len(latent),)).tolist()
        found = self.net(latent, shape)
        return sum(map(gap, found, side, pictures)) / len(found)

    @torch.no_grad()
    def splats(self, field: Field) -> Splats:
        """The splats of the first shape."""
        found = self.net.cpu()(latent_of(field), field[0].to("cpu"))[0]
        if len(found) == 0:
            raise ValueError("this shape is empty: no cell lies on its surface")
        return found[found.opacity > 0.02]  # nobody would see the others

    def export(self, field: Field, path: Path) -> Path:
        """Save the first shape of a field."""
        found = self.splats(field)
        self.facts = {"splats": len(found)}
        return write_splats(path, found)
```

Now the training. First, we need an autoencoder. We train the one of chapter 15 for a short time. It never sees the splats, and the splat decoder never changes it.

```python
from flow3d.core.settings import load
from flow3d.core.stages import build
from flow3d.train.optim import Muon

settings = load("configs/smoke.toml")
source = build("shape_source", settings.data.source, settings)
train, test = source.items("train"), source.items("test")


def fit(model, steps: int, peak: float, loss) -> float:
    """The training loop of the earlier chapters. Returns the time in seconds."""
    optimizer, begin = Muon(model.parameters(), lr=peak), time.perf_counter()
    for step in range(steps):
        rate = min(1.0, (step + 1) / 20) * (0.5 + 0.5 * math.cos(math.pi * step / steps))
        for group in optimizer.param_groups:
            group["lr"] = rate * peak + 1e-5
        optimizer.zero_grad()
        value = loss()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % 100 == 0:
            print(f"  step {step + 1}: loss {value.item():.4f}")
    return time.perf_counter() - begin


torch.manual_seed(0)
coder = build("autoencoder", settings.autoencoder.name, settings)
steps, batch = settings.train.autoencoder_steps, settings.train.batch_size
seconds = fit(coder, steps, settings.optim.lr,
              lambda: coder.loss(train[torch.randint(0, len(train), (batch,))]))  # fmt: skip
print(f"autoencoder: {seconds:.0f} s")
```

Expected output:

```text
  step 100: loss 0.2767
  step 200: loss 0.1667
  step 300: loss 0.2204
autoencoder: 48 s
```

Then the pictures and the splat decoder. The tokens are computed once, because the autoencoder is finished.

```python
from flow3d.core.pipeline import join
from flow3d.models.splats.decoder import SIDES, SplatDecoder, true_picture

begin = time.perf_counter()
with torch.no_grad():
    tokens = join([coder.encode(train[slice(i, i + 32)]) for i in range(0, len(train), 32)])
torch.manual_seed(0)
decoder = SplatDecoder(settings)
pictures = decoder.pictures(train)
print(f"{pictures.shape[0] * pictures.shape[1]:,} pictures: {time.perf_counter() - begin:.0f} s")


def loss() -> torch.Tensor:
    """A few objects, each from one side."""
    picked = torch.randint(0, len(train), (settings.train.batch_size,))
    return decoder.loss(tokens[picked], train[picked], pictures[picked])


seconds = fit(decoder, steps, settings.optim.lr, loss)
print(f"splat decoder: {seconds:.0f} s")
```

Expected output:

```text
2,400 pictures: 18 s
  step 100: loss 0.0163
  step 200: loss 0.0140
  step 300: loss 0.0086
splat decoder: 104 s
```

We test it with objects that it has never seen, drawn at a higher resolution than in the training.

```python
with torch.no_grad():
    hidden = coder.encode(test)
    made = decoder.net(hidden, coder.decode(hidden))
test_meshes = [grid_to_mesh(test[i].values[0]) for i in range(6)]
rows, errors = [], []
for turn, tilt in ((35.0, 25.0), (215.0, 25.0)):
    true = [true_picture(test[i], test_meshes[i], turn, tilt, 160) for i in range(6)]
    ours = [render_splats(made[i], turn, tilt, 160).detach() for i in range(6)]
    errors += [(a - b).abs().mean().item() for a, b in zip(true, ours, strict=True)]
    side = "front" if turn < 90 else "back"
    rows += [(f"true objects, {side}", np.stack([on_white(p) for p in true])),
             (f"splats from their latents, {side}",
              np.stack([on_white(p) for p in ours]))]  # fmt: skip
decoded = sum(errors) / len(errors)
print(f"{np.mean([len(s) for s in made]):,.0f} splats for each object on average")
print(f"average error: {decoded:.4f} (one object by itself: {one_object:.4f})")
show(make_sheet(rows), "decoded", "Six new objects and their splats, from the front and the back",
     exact=True)  # fmt: skip
```

Expected output:

```text
15,105 splats for each object on average
average error: 0.0140 (one object by itself: 0.0074)
```

![Six new objects and their splats, from the front and the back](expected/images/decoded.png)

The network needs a moment for what took seconds before, and it works for objects that it has never seen. The price is a softer picture. With a longer training and finer cells, the edges get sharper.

## Write a file that viewers can open

Most splat tools read one kind of file: a list of points in the Polygon File Format (PLY), with special names for the columns. The first splat program defined these names, and everybody kept them. Four details are easy to get wrong:

- *Color* is stored as a strange number, `f_dc`. The viewer computes sRGB = 0.5 + 0.28209 · `f_dc`. The factor comes from the formulas for colors that change with the direction.
- *Opacity* and *scale* are stored as free numbers, before `sigmoid` and `exp`.
- *Rotation* starts with w.
- *The axes* follow the habit of cameras: y points *down*, and z points away from the viewer. So we turn everything by 180 degrees around x.

```python
from pathlib import Path

import numpy as np
import torch

from flow3d.core.conventions import linear_to_srgb, srgb_to_linear
from flow3d.models.splats.render import Splats

COLUMNS = ("x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
           "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")  # fmt: skip
SHARE = 0.28209479177387814  # 1 / sqrt(4 pi)
FLIP = torch.tensor([1.0, -1.0, -1.0])  # half a turn around x: y down, z away from us


def half_turn(rotation: torch.Tensor) -> torch.Tensor:
    """The rotation (w, x, y, z), followed by half a turn around x."""
    w, x, y, z = rotation.unbind(-1)
    return torch.stack([-x, w, -z, y], dim=-1)


def write_splats(path: Path | str, splats: Splats) -> Path:
    """Save splats in the usual layout of 3D Gaussian Splatting."""
    s, path = splats, Path(path)
    solid = s.opacity.clamp(1e-4, 1 - 1e-4)
    table = torch.cat([
        s.center * FLIP, torch.zeros_like(s.center), (linear_to_srgb(s.color) - 0.5) / SHARE,
        torch.log(solid / (1 - solid))[:, None], s.scale.log(),
        half_turn(torch.nn.functional.normalize(s.rotation, dim=-1)),
    ], dim=1)  # fmt: skip
    lines = ["ply", "format binary_little_endian 1.0", "comment generated by a model (flow3d)",
             f"element vertex {len(s)}", *(f"property float {name}" for name in COLUMNS),
             "end_header"]  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    content = table.detach().cpu().numpy().astype("<f4").tobytes()
    path.write_bytes("\n".join(lines).encode() + b"\n" + content)
    return path
```

Reading is the way back. We also accept files of other programs, as long as all columns are plain decimals. They may have more columns, and we skip those that we do not know.

```python
def read_splats(path: Path | str) -> Splats:
    """Read a splat file into our axes. Colors that change with the direction are ignored."""
    head, mark, body = Path(path).read_bytes().partition(b"end_header\n")
    lines = head.decode("ascii", "replace").splitlines()
    names = [line.split()[-1] for line in lines if line.startswith("property float ")]
    count = [int(line.split()[-1]) for line in lines if line.startswith("element vertex ")]
    missing = [n for n in COLUMNS if n not in names and n not in ("nx", "ny", "nz")]
    plain = len(names) == sum(line.startswith("property") for line in lines)
    if not mark or missing or not plain or "format binary_little_endian 1.0" not in lines:
        raise ValueError(f"{Path(path).name} is not a splat file that we can read")
    table = np.frombuffer(body, "<f4", count[0] * len(names)).reshape(count[0], -1).copy()
    column = {name: torch.from_numpy(table[:, i]) for i, name in enumerate(names)}

    def take(*wanted: str) -> torch.Tensor:
        """Some columns side by side."""
        return torch.stack([column[name] for name in wanted], dim=-1)

    return Splats(
        take("x", "y", "z") * FLIP,
        take("scale_0", "scale_1", "scale_2").exp(),
        -half_turn(take("rot_0", "rot_1", "rot_2", "rot_3")),  # two half turns: back again
        take("opacity")[:, 0].sigmoid(),
        srgb_to_linear(0.5 + SHARE * take("f_dc_0", "f_dc_1", "f_dc_2")),
    )
```

A test: write an object, read it back, and draw both. A picture finds every mistake with axes, colors and sizes at once.

```python
from flow3d.core.show import folder
from flow3d.models.splats.export_ply import read_splats, write_splats

path = write_splats(folder() / "splats.ply", made[0])
again = read_splats(path)
change = (render_splats(again) - render_splats(made[0])).abs().max().item()
print(f"{path.stat().st_size / 1e6:.2f} MB, largest change in the picture: {change:.4f}")
```

Expected output:

```text
0.69 MB, largest change in the picture: 0.0000
```

Open it in the browser. Our viewer is small, and you can read [its code](../../flow3d/cli/assets/splat-viewer.js): it does the same three steps on your graphics chip.

```bash
uv run flow3d view chapters/ch17_splats/output/splats.ply
```

You can also drop the file into [SuperSplat](https://superspl.at/editor), a free editor in the browser.

The viewer needs two small helpers, and the graphics card gets its own function. They complete our module.

```python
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
```

## Mesh or splats?

Now we have two decoders for one latent. We compare them with the same object. The mesh comes from chapter 16.

```python
from flow3d.geometry.export_glb import CleanMesh

mesh_file = CleanMesh(settings)
shape = coder.decode(hidden[slice(0, 1)])
mesh_path = mesh_file.export(shape, folder() / "mesh.glb")


def clock(work, times: int = 5) -> float:
    """The average time of a piece of work in milliseconds."""
    work()
    begin = time.perf_counter()
    for _ in range(times):
        work()
    return (time.perf_counter() - begin) / times * 1000


with torch.no_grad():
    speed = clock(lambda: decoder.net(hidden[slice(0, 1)], shape))
print(f"make:  mesh {clock(lambda: mesh_file.export(shape, mesh_path), 1):,.0f} ms, "
      f"splats {speed:,.0f} ms")  # fmt: skip
print(f"parts: {mesh_file.facts['triangles']:,} triangles, {len(made[0]):,} splats")
print(f"file:  mesh {mesh_path.stat().st_size / 1e6:.2f} MB, "
      f"splats {path.stat().st_size / 1e6:.2f} MB")  # fmt: skip
```

Expected output:

```text
make:  mesh 1,187 ms, splats 10 ms
parts: 1,000 triangles, 10,086 splats
file:  mesh 0.13 MB, splats 0.69 MB
```

And the most important difference. We carry both objects into the evening. The mesh knows its material, so we can light it again. The splats know only the light of the studio.

```python
surface = grid_to_mesh(shape.values[0])


def develop_mesh(light: str) -> np.ndarray:
    """The mesh in some light, on white."""
    raw = take_photo(surface, lambda p: shape.materials(p[None])[0], light, size=200)
    return on_white(torch.cat([linear_to_srgb(raw[..., :3]) * raw[..., 3:], raw[..., 3:]], -1))


lights = ("studio", "noon", "evening")
rows = [("the mesh in studio light, at noon and in the evening",
         np.stack([develop_mesh(light) for light in lights])),
        ("the splats: always the same light",
         np.stack([on_white(render_splats(made[0], size=200))] * 3))]  # fmt: skip
show(make_sheet(rows), "lights", "The mesh changes with the light, and the splats do not",
     exact=True)  # fmt: skip
```

![The mesh changes with the light, and the splats do not](expected/images/lights.png)

| | Mesh with materials | Splats |
|---|---|---|
| Look | Sharp edges, clean surfaces | Soft. Very good at hair, leaves and glass |
| New light | Works | The old light stays |
| Edit, bend, animate | Every 3D program can do it | Hard. You can cut, move and recolor |
| 3D print, collisions in games | Works when the mesh is closed | Not possible: there is no surface |
| Learns from | Distances and materials | Pictures. A true shape is not even needed |
| Opens in | Almost every 3D program | Splat viewers, and more programs each year |

Choose a mesh when the object must be changed, lit, printed or used in a game. Choose splats when it only has to look good from all sides, right now. The [decision guide](../../docs/decision-guides.md#mesh-or-splats) has the short version.

## Before and after

This table compares the end of our pipeline before and after this chapter. The numbers are from our recorded run.

| | Before | Now |
|---|---|---|
| Kinds of files | A mesh | A mesh or splats, from the same latent |
| The decoder learns from | Nothing, it has only rules | Pictures of the training objects |
| Average error in a picture of new objects | – | 0.014 |
| Splats for each object | – | about 15,000 |
| Changes in the generator | – | None |

## The script

`script.py` trains the autoencoder and the splat decoder from a settings file, and writes one test object as splats.

Do you have a finished run already, for example from chapter 15? Then add the splats to it. This took 9 minutes on our laptop, because that run uses larger batches than this lesson. Nothing else in the run changes:

```bash
uv run flow3d train splats --resume runs/ch15
uv run flow3d export --run runs/ch15 --format ply --count 4
```

```python
import argparse
from pathlib import Path

from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load


def main(argv: list[str] | None = None) -> Path:
    """Train an autoencoder and its splat decoder. Returns the file with one test object."""
    parser = argparse.ArgumentParser(description="Train a splat decoder")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("--resume", type=Path, help="continue this run folder")
    parser.add_argument("changes", nargs="*", help="such as train.steps=300")
    args = parser.parse_args(argv)
    folder = RunFolder(args.resume) if args.resume else None
    folder = folder or RunFolder.create(load(args.config, args.changes), args.runs)
    pipeline = Pipeline(folder, model_id="splats")
    pipeline.run()  # train.stage = "splats" in the settings: stop after the splat decoder
    shape = pipeline.rebuild(pipeline.items("test")[0])
    path = pipeline.decoder.export(shape, folder.path / "exports" / "test-00.ply")
    print(path, pipeline.decoder.facts)
    return path
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| [Needles stick out of the object from some sides](../../gallery/README.md#spiky_splats) | The splats may grow without a limit, and too few sides were shown in the training | Limit the scale, and take pictures from all around |
| The object gets holes when you move closer | The splats are smaller than the gaps between them. At a low resolution the blur hides it | Set a lower limit for the scale, and train with larger pictures |
| The object stands on its head in a viewer | The file kept +Y up | Turn everything by 180 degrees around x before saving |
| All colors are too dark or too pale in the viewer | Linear numbers went into `f_dc` | Convert to sRGB first |
| The bottom looks torn | No training picture showed it from below | Add sides with a negative tilt |

## Going bigger

| | This chapter | Baseline |
|---|---|---|
| Tokens per side of the cube | 8 | 32 |
| Small cells per side | 32 | 64 to 128 |
| Splats for each object | About 7,000 | 100,000 to 500,000 |
| Training pictures | 96 pixels, 12 sides | 512 pixels, 100 or more sides |
| Comparison of pictures | The average difference | Plus a comparison of edges and patterns by a trained network |
| Renderer | Our own, on the processor | gsplat, on the graphics card |

The full training on a graphics card has not run yet, so we give no cost for it. Splats are an optional stage: the course and the final project work without them.

## Recap

- A splat has a center, a scale, a rotation, an opacity and a color: 14 numbers.
- A renderer flattens the splats, sorts them by depth, and blends them from front to back.
- The splat decoder shares its latent with the mesh decoder, and learns from pictures only.
- Splats store the finished light. A mesh with materials can be lit again.
- Limit the size of the splats, and show the object from all sides, also from below.

## Quiz

Answer first, then open the explanation.

**Question 1.** Two splats cover a pixel. The front one has an opacity of 0.9, the back one 0.9 too. How much does the back one count?

- A. 0.9
- B. 0.09
- C. 0.45

<details><summary>Show the answer</summary>

- A is wrong. Then both together would count more than 1.
- B is right. The front one lets 0.1 pass, and the back one takes 0.9 of that.
- C is wrong. They do not share the pixel evenly. The front one comes first.

Read again: [Work it out on paper](#work-it-out-on-paper).

</details>

**Question 2.** Why do we sort the splats by their depth?

- A. Because the front ones block the light of those behind them
- B. Because the file format asks for it
- C. Because small splats must be drawn first

<details><summary>Show the answer</summary>

- A is right. Swap two of them, and the pixel gets another color.
- B is wrong. A file may hold them in any order. The viewer sorts them again for each view.
- C is wrong. The size does not matter for the order.

Read again: [Draw splats](#draw-splats).

</details>

**Question 3.** What does the splat decoder compare itself with during training?

- A. The true position of every splat
- B. The triangles of the mesh decoder
- C. Pictures of the true objects from many sides

<details><summary>Show the answer</summary>

- A is wrong. There are no true splats. Many different sets of splats look the same.
- B is wrong. Both decoders share a latent, but they never see each other's results.
- C is right. It draws its splats from the same side, and compares the pixels.

Read again: [Learn from pictures](#learn-from-pictures).

</details>

**Question 4.** Your object looks fine in the training pictures. In a large picture, you can look through its walls. What happened?

- A. The splats are smaller than the gaps between them
- B. The colors were not converted to sRGB
- C. The splats were sorted in the wrong order

<details><summary>Show the answer</summary>

- A is right. In small pictures, the blur hides the gaps. A lower limit for the size prevents them.
- B is wrong. That changes the colors, but it makes no holes.
- C is wrong. Then the back would shine through in small pictures, too.

Read again: [From a latent to splats](#from-a-latent-to-splats).

</details>

**Question 5.** A customer wants to place your chair in a game with day and night. Mesh or splats?

- A. Splats, because they are drawn quickly
- B. A mesh with materials, because its light can change
- C. Both work equally well

<details><summary>Show the answer</summary>

- A is wrong. They are quick, but they keep the light of the training pictures.
- B is right. The game lights the material again in every moment. The mesh also gives it a surface for collisions.
- C is wrong. Splats would look like noon in the middle of the night.

Read again: [Mesh or splats?](#mesh-or-splats).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch17.e1 | warm-up | Blend three splats on paper |
| ch17.e2 | warm-up | Choose between a mesh and splats for real jobs |
| ch17.e3 | core | Look at splats from below, and find what the training missed |
| ch17.e4 | core | Turn an object, with its splats |
| ch17.e5 | stretch | Make a splat file smaller without a visible change |

## Further reading

- [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079): the paper that started it all. Its pictures explain a lot. The original code does not allow commercial use, so this course does not use it.
- [Trellis](https://arxiv.org/abs/2412.01506): one latent, three decoders. Section 3 is close to this chapter.
- [gsplat](https://github.com/nerfstudio-project/gsplat): an open and fast renderer for training on a graphics card.
- [Spark](https://github.com/sparkjsdev/spark): an open viewer for your own website.

**Next:** chapter 18 asks how good our models really are, and how to compare two of them fairly.
