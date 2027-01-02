<!-- GENERATED from main.py: edit main.py, not this file -->
# Shapes as Sets of Vectors

*Last verified: 2026-12-25.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch09_vecset_autoencoder/main.ipynb), or on your own computer.

**In one sentence:** We squeeze points from the surface of a shape into a small set of vectors, and then ask this set for the distance at any place we like.

**Everyday analogy:** Ten witnesses have seen the same building, each from another corner. You can ask them about any spot, and together they answer. It does not matter in which order they stand.

## What you will build

An autoencoder that has no grid inside. Points go in, 64 short vectors come out, and the decoder answers questions about single places. It is the design behind [3DShape2VecSet](https://arxiv.org/abs/2301.11445), and many large open models use it.

![Surface points become a set of vectors, and the decoder gives the distance at any place](images/overview.svg)

## At a glance

After this chapter you can:

- Work out by hand how vectors collect facts from surface points
- Build an encoder that ignores the order of the points
- Read a shape at any place and on any grid
- Choose good places for training, and avoid ripples between them
- Weigh the number of vectors against the cost of a generator

| | |
|---|---|
| Read first | chapter 02, chapter 03, chapter 05, chapter 06, chapter 08 |
| Reading time | about 45 minutes |
| Computing time | about 3 minutes on a laptop without a GPU |
| In Google Colab | 6 to 20 minutes, measured with a T4 |
| With the exercises | about 3 hours, or 6 hours with the full-size work on a graphics card (estimate) |
| Memory and disk | 3 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (required) |

## The problem with grids

Our autoencoder from chapter 06 has one code for each cube of 8 × 8 × 8 cells. With 32 cells per side, that makes 64 codes. With 256 cells per side, it makes 32,768.

Most of these cubes are empty air, and empty air needs no code. A chair with 256 cells per side needs hardly more information than a chair with 128. But the grid grows by a factor of eight.

So we change the question. Instead of "what is in this cube?", we ask "what is worth remembering about this shape?". The answer is a set of vectors, a **vector set (VecSet)**. No vector belongs to a fixed place. The network decides itself what each of them stores.

## From points to vectors

The input is a list of points from the surface, with their normals. This is easy to get from any mesh, as in chapter 02.

Attention does the squeezing. In chapter 05, a photo could be the *other* list of tokens. Here the other list is the surface. A few vectors ask, and all points answer. Every vector then holds a mix of what it found.

### Work it out on paper

Three points answer two vectors. To keep it short, queries and keys have only one number.

- The keys of the points are 0, 0 and 1. Their values are (12, 0), (0, 12) and (12, 0).
- The first vector asks with 0. All matches are 0, so all shares are equal: ⅓, ⅓, ⅓. It gets (8, 4).
- The second vector asks with 0.693, which is the logarithm of 2. The matches are 0, 0 and 0.693. The softmax makes 1, 1 and 2 out of them, so the shares are ¼, ¼ and ½. It gets (9, 3).

Now swap the points. The sum has the same parts in another order, so the result is the same. This is what we want, because points on a surface have no order.

```python
import math

import torch

from flow3d.nn.attention import attention

ask = torch.tensor([[0.0], [math.log(2)]])
keys = torch.tensor([[0.0], [0.0], [1.0]])
values = torch.tensor([[12.0, 0], [0, 12], [12, 0]])
mixed, shares = attention(ask, keys, values)
print("shares:", [[round(v, 2) for v in row] for row in shares.tolist()])
print("vectors:", [[round(v, 2) for v in row] for row in mixed.tolist()])
swapped = attention(ask, keys[[2, 0, 1]], values[[2, 0, 1]])[0]
print("same after swapping the points:", torch.allclose(mixed, swapped))
```

Expected output:

```text
shares: [[0.33, 0.33, 0.33], [0.25, 0.25, 0.5]]
vectors: [[8.0, 4.0], [9.0, 3.0]]
same after swapping the points: True
```

### Who asks?

The vectors need something to ask with. We take some of the points themselves, spread far apart. So the first vector asks from the tip of a lamp, and the next one from its foot. The method is farthest point sampling from chapter 02. This version handles a whole batch at once.

It starts with the point that is farthest from the center. This choice does not depend on the order of the points either. Only an exact tie does: when two corners are equally far away, the first one in the list wins.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.core.conventions import cell_centers, cell_to_world
from flow3d.core.device import seeded
from flow3d.core.settings import SettingsError
from flow3d.core.stages import Autoencoder, Field, GridField, Latent, register
from flow3d.models.dense_autoencoder import pull_to_center
from flow3d.nn.attention import Attention
from flow3d.simple.autoencoder import BAND


def far_points(points: torch.Tensor, count: int) -> torch.Tensor:
    """Numbers of points that lie far apart, (batch, count), for points (batch, many, 3)."""
    rows = torch.arange(len(points), device=points.device)
    newest = points.norm(dim=-1).argmax(dim=1)
    chosen, gap = [newest], torch.full(points.shape[:2], torch.inf, device=points.device)
    for _ in range(count - 1):
        gap = torch.minimum(gap, (points - points[rows, newest][:, None]).norm(dim=-1))
        newest = gap.argmax(dim=1)
        chosen.append(newest)
    return torch.stack(chosen, dim=1)


def point_waves(points: torch.Tensor, speeds: int = 6) -> torch.Tensor:
    """Positions (..., 3) as waves of many speeds, so that close points look different."""
    angle = points[..., None] * math.pi * 2.0 ** torch.arange(speeds, device=points.device)
    return torch.cat([points, angle.sin().flatten(-2), angle.cos().flatten(-2)], dim=-1)
```

The second function solves a problem that we know from the clock in chapter 05. A network hardly notices the difference between 0.10 and 0.11. Waves of different speeds make it visible.

Let us look at the points of one object. Toy furniture knows its exact surface, so each object comes with 1,024 points.

```python
import numpy as np
from PIL import Image

from flow3d.core.pictures import BACKGROUND, GREY, make_sheet, shade, view_axes
from flow3d.core.settings import load
from flow3d.core.show import show
from flow3d.simple.toy_furniture import ToyFurniture

settings = load("configs/smoke.toml")
source = ToyFurniture(settings)
train, test = source.items("train"), source.items("test")


def dots(points: torch.Tensor, size: int = 220, radius: int = 1) -> np.ndarray:
    """A picture of points, seen like all our shapes."""
    seen = points @ view_axes().T
    place = ((seen[:, :2] * torch.tensor([1.0, -1.0]) / 1.5 + 0.5) * size).long()
    picture = np.full((size, size, 3), BACKGROUND, dtype=np.uint8)
    for x, y in place.clamp(radius, size - radius - 1).tolist():
        picture[y - radius : y + radius + 1, x - radius : x + radius + 1] = (37, 99, 200)
    return picture


chair = source.objects("test").names().index("chair")
points = test.extra["surface_points"][chair]
chosen = points[far_points(points[None], 64)[0]]
row = [shade(test.values[chair][None], 220, color=GREY)[0], dots(points, radius=1)]
row += [dots(chosen[:16], radius=3), dots(chosen, radius=3)]
sheet = Image.fromarray(np.concatenate(row, axis=1))
show(sheet, "points", "A chair, its 1,024 surface points, and the 16 and 64 points that ask")
```

![A chair, its 1,024 surface points, and the 16 and 64 points that ask](expected/images/points.png)

With 16 points, each part of the chair has at least one. With 64 points, each part has several.

## The encoder

We need one kind of block for everything. Tokens look at a list, which may be their own, and then think alone. It is the block of chapter 05 without time and label.

```python
class SetBlock(nn.Module):
    """Look at a list of tokens, their own or another one, and then think."""

    def __init__(self, width: int, heads: int, cross: bool = False):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.norm3 = nn.LayerNorm(width) if cross else None
        self.look = Attention(width, heads)
        self.think = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x: torch.Tensor, other: torch.Tensor | None = None) -> torch.Tensor:
        """x: (batch, tokens, width). other: (batch, any count, width)."""
        other = None if self.norm3 is None else self.norm3(other)
        x = x + self.look(self.norm1(x), other)
        return x + self.think(self.norm2(x))
```

The encoder is one such block. The chosen points ask, and all points answer. The result is a mean and a spread for each vector, as in chapter 06.

One detail will save us a lot of work later: the vectors *do not talk to each other* in the encoder. So a vector depends only on its own question and on the surface. If we ask for 16 vectors instead of 64, we get exactly the first 16. In chapter 10 we use this to train with few vectors first, without encoding anything again.


```python
class SetEncoder(nn.Module):
    """Chosen surface points ask all surface points. Each question makes one vector."""

    def __init__(self, width: int, heads: int, channels: int):
        super().__init__()
        waves = point_waves(torch.zeros(1, 3)).shape[-1]
        self.enter = nn.Linear(waves + 3, width)
        self.block = SetBlock(width, heads, cross=True)
        self.squeeze = nn.Linear(width, 2 * channels)

    def forward(self, points: torch.Tensor, normals: torch.Tensor, count: int) -> tuple:
        """Middle and spread of `count` vectors, each (batch, count, channels)."""
        x = self.enter(torch.cat([point_waves(points), normals], dim=-1))
        chosen = far_points(points, count)[..., None].expand(-1, -1, x.shape[-1])
        mean, log_var = self.squeeze(self.block(x.gather(1, chosen), x)).chunk(2, dim=-1)
        return mean, log_var.clamp(-10, 5)
```

## Asking for a distance

In the decoder, the vectors do talk to each other, in a few blocks. Then a place in space asks, and the vectors answer. A last layer turns the answer into one number, the distance.

A place never looks at other places. So we can ask for 10 places or for 10 million, on a grid or anywhere else. The result is a function of space, and there is a name for it: a **neural field**.

```python
class SetDecoder(nn.Module):
    """The vectors talk to each other once. Then any place can ask them for its distance."""

    def __init__(self, width: int, heads: int, channels: int, layers: int):
        super().__init__()
        self.unpack = nn.Linear(channels, width)
        self.blocks = nn.ModuleList(SetBlock(width, heads) for _ in range(layers))
        self.enter = nn.Linear(point_waves(torch.zeros(1, 3)).shape[-1], width)
        self.ask = SetBlock(width, heads, cross=True)
        self.leave = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def talk(self, tokens: torch.Tensor) -> torch.Tensor:
        """Let the vectors exchange what they know. Needed only once for each shape."""
        x = self.unpack(tokens)
        for block in self.blocks:
            x = block(x)
        return x

    def answer(self, known: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
        """Distances (batch, count) at places (batch, count, 3)."""
        return self.leave(self.ask(self.enter(point_waves(places)), known))[..., 0] * BAND
```

A field joins the answers with the vectors of a shape. It works out every distance only when somebody asks.

```python
class VecSetField(Field):
    """Shapes that are stored as vectors. Every distance is worked out when it is asked for."""

    def __init__(self, answer, tokens: torch.Tensor, grid_size: int):
        self.answer, self.tokens, self.grid_size = answer, tokens, grid_size

    def distance(self, points: torch.Tensor) -> torch.Tensor:
        """Signed distance at points (batch, count, 3), in parts to save memory."""
        return torch.cat([self.answer(self.tokens, p) for p in points.split(16384, dim=1)], dim=1)

    def on_grid(self, n: int) -> torch.Tensor:
        """Distances at the cell centers of any grid, (batch, n, n, n)."""
        centers = cell_centers(n, self.tokens.device).view(1, -1, 3)
        return self.distance(centers.expand(len(self), -1, -1)).view(-1, n, n, n)

    @property
    def values(self) -> torch.Tensor:
        """Distances on the usual grid of this run."""
        return self.on_grid(self.grid_size)

    def __len__(self) -> int:
        return len(self.tokens)
```

## Points for training

Training needs two lists for each shape: surface points for the encoder, and places with known distances for the decoder.

Where should the places lie? Near the surface, a small error moves the wall of the shape. Far away, it does not matter much. So half of the places lie near the surface, and the other half lies anywhere. This is the same mix as in chapter 03. Without the far half, the model would invent walls in empty air.

There is a trap here. It is tempting to use only the cell centers, because we know the distance there. Our first version did this. Its shapes were fine on the training grid, and covered with ripples on any finer grid. Nobody had ever asked the model about the space between the centers. So our places must lie anywhere, also between the centers.

```python
def training_places(shape: GridField, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Places (batch, count, 3) with their true distance: half near the surface, half anywhere."""
    if "query_points" in shape.extra:  # the source knows exact distances
        some = torch.randint(0, shape.extra["query_points"].shape[1], (count,))
        return shape.extra["query_points"][:, some], shape.extra["query_distance"][:, some]
    flat, n = shape.values.flatten(1), shape.grid_size
    near = torch.multinomial((flat.abs() < 2 / n).float(), count // 2, replacement=True)
    anywhere = torch.randint(0, n**3, (len(flat), count - count // 2), device=flat.device)
    cell = torch.cat([near, anywhere], dim=1)
    index = torch.stack([cell // n**2, cell // n % n, cell % n], dim=-1)
    # Move away from the cell centers: a field must be right in between, too.
    places = cell_to_world(index, n) + (torch.rand(index.shape, device=flat.device) - 0.5) / n
    return places, shape.distance(places)
```

Some shape sources have only a distance grid. Then we read the distances between the centers from the grid, as above. We also have to find surface points ourselves. We start near the surface and follow the distance: if a point is 0.02 outside, we move it 0.02 inward. The direction is the slope of the distance, and the slope is also the normal.

```python
def surface_from_grid(grids: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Points on the surface of distance grids, and their normals, both (batch, count, 3)."""
    n, field = grids.shape[-1], GridField(grids)
    # Private random numbers on the processor: the same grid must always give the same points.
    random, near = seeded(n, 31), (grids.abs() < 1 / n).flatten(1).float().cpu()
    near = near + (near.sum(1, keepdim=True) == 0)  # a shape without surface must not crash
    cell = torch.multinomial(near, count, replacement=True, generator=random)
    index = torch.stack([cell // n**2, cell // n % n, cell % n], dim=-1)
    points = (index + torch.rand(index.shape, generator=random)) / n - 0.5
    points, step = points.to(grids.device), torch.eye(3, device=grids.device) * 0.5 / n

    def slope(p: torch.Tensor) -> torch.Tensor:
        """The direction in which the distance grows fastest."""
        p = p.clamp(1 / n - 0.5, 0.5 - 1 / n)  # the grid knows nothing beyond its last centers
        both = [field.distance(p + s) - field.distance(p - s) for s in step]
        return F.normalize(torch.stack(both, dim=-1), dim=-1)

    for _ in range(3):
        points = (points - field.distance(points)[..., None] * slope(points)).clamp(-0.5, 0.5)
    return points, slope(points)
```

### Sharp edges need extra points

Points that are spread evenly rarely hit an edge. But edges are what we see first: the rim of a table, the corner of a shelf. The [Dora](https://arxiv.org/abs/2412.17808) project showed that extra points on sharp edges keep much more detail.

So a quarter of our points comes from sharp edges, if the source knows them. An edge has no clear normal, because two sides meet there. We write zeros instead. That also tells the network: this point lies on an edge.

This function picks what the encoder sees.

```python
def seen_points(shape: GridField, count: int, sharp: int, shuffle: bool) -> tuple:
    """`count` surface points with normals. `sharp` of them lie on edges, with normal zero."""
    x = shape.extra
    if "surface_points" not in x:
        return surface_from_grid(shape.values, count)
    sharp = sharp if "sharp_points" in x else 0

    def some(name: str, wanted: int) -> torch.Tensor:
        """Numbers of the points to use: random ones, or always the first ones."""
        many = x[name].shape[1]
        return (torch.randperm(many) if shuffle else torch.arange(many))[:wanted]

    chosen = some("surface_points", count - sharp)
    points, normals = x["surface_points"][:, chosen], x["surface_normals"][:, chosen]
    if sharp:
        edge = x["sharp_points"][:, some("sharp_points", sharp)]
        points = torch.cat([points, edge], dim=1)
        normals = torch.cat([normals, torch.zeros_like(edge)], dim=1)
    return points, normals
```

## The model

Now all parts come together. Two choices deserve a word:

- During training, the number of vectors changes from step to step: 64, 32, 16, 8, 4 or 2. So the decoder learns to work with any of them.
- During training, the encoder sees a random part of the points. So it cannot rely on single points.

```python
@register("autoencoder", "vecset")
class VecSetAutoencoder(Autoencoder):
    """Squeezes surface points into a set of vectors, and answers with distances."""

    kl_weight = 1e-3

    def __init__(self, settings):
        super().__init__()
        a, self.grid_size = settings.autoencoder, settings.data.grid
        self.count = a.latent_tokens
        if self.count < 1:
            raise SettingsError("autoencoder.latent_tokens must be at least 1")
        self.points, self.sharp, self.places = a.points, a.points // 4, 2 * a.points
        heads = max(4, a.width // 64)
        self.encoder = SetEncoder(a.width, heads, a.latent_channels)
        self.decoder = SetDecoder(a.width, heads, a.latent_channels, a.layers)

    def codes(self, shape: GridField, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Middle and spread of `count` vectors."""
        seen = seen_points(shape, self.points, self.sharp, shuffle=self.training)
        return self.encoder(*seen, count)

    def encode(self, shape: GridField) -> Latent:
        """The middle of each vector. Nothing random here."""
        return Latent(self.codes(shape, self.count)[0])

    def decode(self, latent: Latent) -> VecSetField:
        """Shapes that can be read anywhere."""
        return VecSetField(self.decoder.answer, self.decoder.talk(latent.raw()), self.grid_size)

    def loss(self, shape: GridField) -> torch.Tensor:
        """Error of the distances at some places, plus a little KL to keep the codes tidy."""
        count = max(1, self.count >> int(torch.randint(0, 6, ())))  # all, a half, a quarter, ...
        mean, log_var = self.codes(shape, count)
        known = self.decoder.talk(mean + torch.randn_like(mean) * (log_var / 2).exp())
        places, truth = training_places(shape, self.places)
        guess, truth = self.decoder.answer(known, places), truth.clamp(-BAND, BAND)
        error = (guess - truth).abs().mean() / BAND
        return error + self.kl_weight * pull_to_center(mean, log_var)
```

## Train it

We use the tools of chapter 08: the points are worked out once, and Muon is the optimizer. This matters here. In our test, AdamW reached an overlap of only 0.68 in the same number of steps.

```python
import time

from flow3d.train.optim import Muon


def fit(model, data: GridField, steps: int, peak: float, batch: int = 16) -> list[float]:
    """A short training. Returns the loss of every step."""
    optimizer, losses = Muon(model.parameters(), lr=peak), []
    model.train()
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = peak * min(1, (step + 1) / 50) * (1 - 0.95 * step / steps)
        value = model.loss(data[torch.randint(0, len(data), (batch,))])
        optimizer.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(value.item())
    model.eval()
    return losses


torch.manual_seed(0)
model = VecSetAutoencoder(settings)
start = time.perf_counter()
losses = fit(model, train, settings.train.autoencoder_steps, settings.optim.lr)
print(f"{sum(p.numel() for p in model.parameters()):,} weights")
print(f"{len(losses)} steps in {time.perf_counter() - start:.0f} s")
print(f"loss: {sum(losses[:20]) / 20:.2f} -> {sum(losses[-20:]) / 20:.3f}")
```

Expected output:

```text
570,257 weights
1200 steps in 79 s
loss: 0.47 -> 0.038
```

Now the test that counts: objects that the model has never seen. We rebuild them, and measure the overlap.

```python
from flow3d.core.metrics import overlap
from flow3d.core.pictures import BLUE

with torch.no_grad():
    field = model.decode(model.encode(test))
    rebuilt = field.values
scores = overlap(rebuilt, test.values)
print(f"overlap with unseen objects: {scores.mean():.2f}, worst {scores.min():.2f}")
rows = [("unseen objects", shade(test.values[:8], 110, color=GREY)),
        ("rebuilt from 64 vectors", shade(rebuilt[:8], 110, color=BLUE))]
show(make_sheet(rows), "rebuilt", "Eight unseen pieces of furniture, and the rebuilt versions")
```

Expected output:

```text
overlap with unseen objects: 0.85, worst 0.53
```

![Eight unseen pieces of furniture, and the rebuilt versions](expected/images/rebuilt.png)

## The same vectors, any grid

The model has learned from grids with 32 cells per side. But it stores a field, not a grid. So we can ask more often and get a finer grid, without any new training.

```python
from flow3d.core.show import show_mesh
from flow3d.core.surface import grid_to_mesh

rows = []
with torch.no_grad():
    for n in (16, 32, 64):
        grids = model.decode(model.encode(test[slice(0, 8)])).on_grid(n)
        rows.append((f"{n} cells per side", shade(grids, 110, color=BLUE)))
show(make_sheet(rows), "any_grid", "The same eight objects, read with 16, 32 and 64 cells per side")
mesh = grid_to_mesh(grids[int(scores[:8].argmax())])
show_mesh(mesh, "fine", "One rebuilt object, read with 64 cells per side")
```

![The same eight objects, read with 16, 32 and 64 cells per side](expected/images/any_grid.png)

[![One rebuilt object, read with 64 cells per side](expected/images/fine.png)](expected/images/fine.glb)

The surface gets smoother with more cells. But no new detail appears. The vectors can only tell what they have learned, and our training data had 32 cells per side. More cells show a stored shape better. They do not add knowledge.

## How many vectors?

More vectors can store more detail. They also cost more, because the flow model has to invent all of them. Its attention compares each vector with every other one, so twice as many vectors mean four times as many comparisons.

We trained with changing counts, so we can compare them in a fair way.

```python
from flow3d.core.metrics import shape_scores


def judge(count: int) -> tuple[float, float]:
    """Overlap, and the angle between true and rebuilt surfaces, for unseen objects."""
    with torch.no_grad():
        latent = Latent(model.codes(test, count)[0])
        grids = model.decode(latent).values
    pairs = zip(grids[:24], test.values[:24], strict=True)
    angles = [shape_scores(a, b)["normal_error_deg"] for a, b in pairs]
    return overlap(grids, test.values).mean().item(), sum(angles) / len(angles)


from flow3d.core.stages import Latent

print("vectors  numbers  overlap  angle error  comparisons")
table = {}
for count in (2, 8, 32, 64):
    table[count] = judge(count)
    numbers = count * settings.autoencoder.latent_channels
    print(f"{count:7} {numbers:8} {table[count][0]:8.3f} {table[count][1]:11.1f}° {count**2:12,}")
```

Expected output:

```text
vectors  numbers  overlap  angle error  comparisons
      2       16    0.834        13.0°            4
      8       64    0.849        12.6°           64
     32      256    0.848        12.5°        1,024
     64      512    0.848        12.5°        4,096
```

Look at the first and the last line. For our toys, more vectors bring almost nothing, and the comparisons grow a thousandfold.

This is no mistake. A toy is a kind of furniture with a few sizes, so 16 numbers nearly describe it. The decoder knows the rest from training. What limits us here is the short training, not the storage. Real objects have carvings, screws and bent legs. For them, large models use 512 to 4,096 vectors.

So never copy a count from a paper. Make this table for your own data, and stop where the score stops growing.

There is a middle way, too. Train the flow model with few vectors first, where every step is cheap. Add the others at the end, for the fine detail. Chapter 10 does this.

## Before and after

How does the grid autoencoder of chapter 06 do on the same furniture? We give it the same 512 numbers and let it train for a similar time.

```python
from flow3d.core.stages import build

dense_settings = load("configs/smoke.toml", ["autoencoder.name=dense", "autoencoder.width=16"])
torch.manual_seed(0)
dense = build("autoencoder", "dense", dense_settings)
start = time.perf_counter()
fit(dense, GridField(train.values), 600, 0.005)
print(f"grid autoencoder: 600 steps in {time.perf_counter() - start:.0f} s")
with torch.no_grad():
    dense_rebuilt = dense.decode(dense.encode(GridField(test.values))).values
dense_score = overlap(dense_rebuilt, test.values).mean().item()
print(f"overlap with unseen objects: grid {dense_score:.2f}, vectors {scores.mean():.2f}")
print("\ncells per side   codes of the grid model   vectors")
for n in (32, 64, 128, 256):
    print(f"{n:14} {(n // 8) ** 3:25,} {64:9}")
```

Expected output:

```text
grid autoencoder: 600 steps in 39 s
overlap with unseen objects: grid 0.82, vectors 0.85

cells per side   codes of the grid model   vectors
            32                        64        64
            64                       512        64
           128                     4,096        64
           256                    32,768        64
```

At this small size the two are close, and other settings could change the winner. So do not choose vectors because of these scores.

Choose them because of the second table. The codes of the grid model grow with the third power of the detail. The set of vectors grows only as much as you decide. For fine detail, you will want more vectors than 64, but not 32,768.

The vectors also have a weak side. A code of the grid model knows its place, and a vector does not. So we cannot say "change only the left armrest". Chapter 12 starts with the other great design, which keeps places and still skips the empty air.

## The script

`script.py` trains the autoencoder in the pipeline and stops before the flow model. So you can resume it later with chapter 10.

```python
import argparse
from pathlib import Path

import torch

from flow3d.core.metrics import overlap
from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load


def main(argv: list[str] | None = None) -> float:
    """Train the autoencoder from a settings file. Returns the overlap with unseen shapes."""
    parser = argparse.ArgumentParser(description="Train the VecSet autoencoder")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("changes", nargs="*", help="such as autoencoder.latent_tokens=128")
    args = parser.parse_args(argv)
    torch.manual_seed(0)
    run = RunFolder.create(load(args.config, args.changes), args.runs)
    pipeline = Pipeline(run)
    pipeline.train_autoencoder()
    test = pipeline.items("test")
    score = overlap(pipeline.rebuild(test).values, test.values).mean().item()
    print(f"overlap with unseen shapes: {score:.3f}")
    print(f"checkpoint: {run.checkpoint('autoencoder')}")
    return score
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| Rebuilt shapes are round and soft | Too few places near the surface, or too little training | Keep half of the places near the surface, and train longer |
| Thin legs are missing | The points missed them, or the grid is too coarse | Use more points, and a finer grid for the true distances |
| Walls appear in empty air | All training places lie near the surface | Keep the other half anywhere |
| Ripples on a finer grid | The training places were all cell centers | Move them by a random part of a cell |
| The result changes when the points are shuffled | A position code was added to the points or vectors | Remove it: a set has no order |
| All rebuilt shapes are [the same blob](../../gallery/README.md#blob) | The KL weight is too large | Divide it by 10 |

## Going bigger

| | This chapter | Pro size |
|---|---|---|
| Surface points | 512 | 16,000 to 80,000, half of them on sharp edges |
| Vectors | 64 with 8 numbers | 2,048 to 4,096 with 64 numbers |
| Blocks in the decoder | 3 | 16 to 24 |
| Reading the shape | Every cell of a small grid | Coarse cells first, then only cells near the surface |
| Recipe | Points ask points, places ask vectors | The same |

## Recap

- A shape can be stored as a set of vectors that belong to no fixed place.
- Chosen surface points ask all surface points, and this makes the vectors.
- The decoder is a field: it gives the distance at any place, on any grid.
- Extra points on sharp edges, and training places near the surface, bring detail.
- More vectors store more detail, and make the flow model more expensive.

## Quiz

Answer first, then open the explanation.

**Question 1.** You shuffle the surface points of a chair and encode them again. What changes?

- A. The vectors come in another order
- B. Nothing
- C. The rebuilt chair gets slightly worse

<details><summary>Show the answer</summary>

- A is wrong. The points that ask are chosen by their place in space, not by their place in the list.
- B is right. Attention adds up its answers, and a sum does not depend on the order.
- C is wrong. The decoder gets exactly the same vectors, so it gives the same chair.

Read again: [From points to vectors](#from-points-to-vectors).

</details>

**Question 2.** You read a shape with 256 cells per side. The model was trained with distances from 64 cells per side. What do you get?

- A. All the detail of a model that was trained with 256
- B. An error, because the grid sizes differ
- C. A smoother surface, but no new detail

<details><summary>Show the answer</summary>

- A is wrong. Detail that was never in the training data cannot appear.
- B is wrong. The decoder answers for single places. It knows no grid.
- C is right. You ask more often, but the vectors tell only what they have learned.

Read again: [The same vectors, any grid](#the-same-vectors-any-grid).

</details>

**Question 3.** Your rebuilt shapes look good on the training grid and have ripples on a finer one. What is the most likely cause?

- A. The training places were always the cell centers
- B. There are too few vectors
- C. The finer grid needs a longer training

<details><summary>Show the answer</summary>

- A is right. Nobody ever asked the model about the space in between, so it may do anything there.
- B is wrong. Then the shape would be too simple on every grid, not only on the finer one.
- C is wrong. More steps at the same places do not teach anything about other places.

Read again: [Points for training](#points-for-training).

</details>

**Question 4.** A set grows from 512 to 1,024 vectors. What happens to the comparisons in the attention of the flow model?

- A. They double
- B. They grow by a factor of four
- C. They stay the same

<details><summary>Show the answer</summary>

- A is wrong. Each vector looks at twice as many others, and there are also twice as many vectors.
- B is right. 1,024 × 1,024 is four times 512 × 512.
- C is wrong. Only the encoder of this chapter looks at a fixed list, the points. The flow model compares all vectors.

Read again: [How many vectors?](#how-many-vectors).

</details>

**Question 5.** Why do the vectors not talk to each other in the encoder?

- A. So that the first 16 of 64 vectors are the same as a set of 16
- B. So that the encoder ignores the order of the points
- C. Because attention between them is impossible

<details><summary>Show the answer</summary>

- A is right. Each vector depends only on its own question and the points. This allows few vectors first, more later.
- B is wrong. It would ignore the order in both cases.
- C is wrong. It is possible, and the decoder does it. Many large models do it in the encoder, too.

Read again: [The encoder](#the-encoder).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch09.e1 | warm-up | Work out one vector by hand |
| ch09.e2 | warm-up | Compare the size of grids and vector sets |
| ch09.e3 | core | Mix edge points into the surface points |
| ch09.e4 | core | Test whether a function ignores the order |
| ch09.e5 | stretch | Read a fine grid with far fewer questions |

## Further reading

- [The two main latent designs](../../docs/resources.md#the-two-main-latent-designs) compares vector sets with sparse voxels.
- [3D autoencoders](../../docs/resources.md#stage-3-3d-vaes) lists the papers behind this chapter.
- [Open-source models](../../docs/resources.md#3-open-source-models-what-you-can-train) shows which large models use vector sets.
