<!-- GENERATED from main.py: edit main.py, not this file -->
# Rough Shape First, Fine Detail Second

*Last verified: 2026-12-26.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch14_two_stage/main.ipynb), or on your own computer.

**In one sentence:** One model decides which blocks of space the object touches, and a second model fills these blocks with fine detail.

**Everyday analogy:** A builder first puts up the frame of a house. Then other workers fill in walls and windows. If the frame has no second floor, nobody can put windows there.

## What you will build

A generator in two stages, with a photo as input. You see the result after each stage. This is the design behind many of the best open 3D models, and the capstone of this course uses it too.

![A photo and noise become a rough structure, and then fine detail inside it](images/overview.svg)

## At a glance

After this chapter you can:

- Split a sparse generator into structure and detail
- Give every token its place, so that the network can use it
- Look at the result after each stage, and find the stage that makes the errors
- Train several models one after another in one run, and reuse a finished structure
- Compare two designs with the same objects and a similar training time

| | |
|---|---|
| Read first | chapter 10, chapter 11, chapter 13 |
| Reading time | about 50 minutes |
| Computing time | about 5 minutes on a laptop without a GPU |
| In Google Colab | about 42 minutes, measured with a T4 |
| With the exercises | about 3 hours, or 6.5 hours with the full-size work on a graphics card (estimate) |
| Memory and disk | 3 GB and 0.2 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (optional) |

## The missing half

Chapter 13 squeezed a shape into a list. Each entry has two parts: a *place* in the cube and a *token* with the detail there. A flow model can invent tokens. But who invents the places?

We could give the flow model all places, also the empty ones. Then we lose what we have won: most tokens would describe air. So we split the work:

1. The **structure stage** answers one yes-or-no question for each block: does the surface touch it?
2. The **detail stage** makes one token for each "yes".

### Work it out on paper

We draw a flat shape on 8 × 8 pixels. One block has 2 × 2 pixels, so there are 4 × 4 blocks. The structure says which blocks are used:

| | | | |
|---|---|---|---|
| no | yes | yes | no |
| no | yes | no | no |
| no | yes | no | no |
| no | yes | yes | no |

This is a rough letter "C". Now the detail: each of the 6 used blocks gets its own 4 pixels.

- All at once, we need 8 · 8 = 64 numbers.
- In two stages, we need 4 · 4 = 16 answers, and then 6 · 4 = 24 numbers. That is 40.

The gain grows with the size. In the baseline model, a block has 8 × 8 × 8 cells, and there are 32 × 32 × 32 blocks. About 3,000 of them are used. The structure needs 32,768 answers, and we squeeze these into 512 tokens.

There is also a risk. Suppose that the structure forgets the block in the lower row on the right. Then the "C" loses its end. The detail stage cannot repair this, because it never works outside the structure.

```python
import torch

structure = torch.tensor([[0, 1, 1, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 1, 0]]).bool()
detail = torch.ones(6, 4, dtype=torch.long)
detail[1], detail[5] = torch.tensor([1, 1, 0, 1]), torch.tensor([0, 1, 1, 1])


def paint(structure: torch.Tensor, detail: torch.Tensor) -> torch.Tensor:
    """Put 2 x 2 pixels into every used block of a flat picture."""
    blocks = torch.zeros(4, 4, 4, dtype=torch.long)
    blocks[structure] = detail
    return blocks.view(4, 4, 2, 2).transpose(1, 2).reshape(8, 8)


for row in paint(structure, detail).tolist():
    print("".join("#" if pixel else "." for pixel in row))
print(f"{structure.numel()} answers and {detail.numel()} numbers, instead of 64 numbers")
```

Expected output:

```text
..####..
..##.#..
..##....
..##....
..##....
..##....
..##.#..
..####..
16 answers and 24 numbers, instead of 64 numbers
```

## The shapes and the photos

We use the toy furniture with 64 cells per side, as in chapter 13, and photos of it, as in chapter 11. Then we train the autoencoder of chapter 13 for the shape. This takes about a minute.

```python
import time

from flow3d.core.pipeline import join
from flow3d.core.settings import load
from flow3d.core.show import show
from flow3d.core.stages import GridField, build
from flow3d.models.image_guidance import photos_of
from flow3d.simple.toy_furniture import furniture_grids, furniture_mesh, random_furniture
from flow3d.train.optim import Muon

settings = load("configs/smoke.toml")
many, few = settings.data.train_shapes, settings.data.test_shapes
toys, unseen = random_furniture(many, 0), random_furniture(few, 1)
train = GridField(furniture_grids(toys, settings.data.grid))
test = GridField(furniture_grids(unseen, settings.data.grid))
photos = photos_of([furniture_mesh(toys, i) for i in range(many)], 2, 64, seed=0)
test_photos = photos_of([furniture_mesh(unseen, i) for i in range(few)], 1, 64, seed=1)[:, 0]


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
```

Now the autoencoder. `encode` returns the lists of places and tokens for many shapes.

```python
from flow3d.core.metrics import overlap

torch.manual_seed(0)
coder = build("autoencoder", "sparse", settings)
steps = settings.train.autoencoder_steps
seconds = fit(
    coder, steps, settings.optim.lr, lambda: coder.loss(train[torch.randint(0, many, (8,))])
)


@torch.no_grad()
def encode(shapes: GridField):
    """All shapes as lists of places and tokens."""
    return join([coder.encode(shapes[slice(i, i + 32)]) for i in range(0, len(shapes), 32)])


codes, test_codes = encode(train), encode(test)
with torch.no_grad():
    rebuilt = coder.decode(test_codes).values
print(f"shape autoencoder: {seconds:.0f} s, overlap {overlap(rebuilt, test.values).mean():.2f}")
print(f"tokens for each object: {codes.mask.sum(1).float().mean():.0f} on average")
```

Expected output:

```text
shape autoencoder: 70 s, overlap 0.89
tokens for each object: 136 on average
```

## Stage 1: squeeze the structure

The structure is a small cube of yes and no. For our toys it has 8 × 8 × 8 = 512 answers. We could make one token for each. But neighbors nearly always agree, so this cube can be squeezed too. A small dense autoencoder turns it into 4 × 4 × 4 = 64 tokens.

Why is a dense model fine here? Because the cube is tiny. Even at full size it has only 32 cells per side.

One trick saves us work later. A flow model wants numbers around 0 with a spread of 1. So the encoder ends with a layer normalization, which gives every token exactly this. Then nothing has to be measured afterwards.

In training, we add a little noise to the tokens. The decoder learns to live with small errors, and the flow model will make some.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.core.settings import SettingsError
from flow3d.core.stages import Latent
from flow3d.models.dense_autoencoder import Refine


def cube_of(latent: Latent, side: int) -> torch.Tensor:
    """The places of the tokens as a cube of yes and no: (batch, side, side, side)."""
    cube = torch.zeros(len(latent), side, side, side, dtype=torch.bool, device=latent.mask.device)
    owner = latent.mask.nonzero()[:, 0]
    cube[(owner, *latent.coords[latent.mask].long().T)] = True
    return cube
```

The model itself has only 2 × 2 × 2 steps down and up, with the refining layers of chapter 06 between them.

```python
class StructureAutoencoder(nn.Module):
    """Squeezes a cube of yes and no into a few tokens. Dense, because the cube is small."""

    noise = 0.2  # makes the decoder forgive small errors of the flow model

    def __init__(self, side: int, small: int, channels: int, width: int = 32):
        super().__init__()
        halvings = int(math.log2(side / small)) if side > small else 0
        if halvings < 1 or small * 2**halvings != side:
            raise SettingsError(
                f"structure.grid ({side}) must be 2, 4, 8 ... times latent_grid ({small})"
            )
        self.side, self.small = side, small
        encoder, decoder = [nn.Conv3d(1, width, 3, padding=1)], [nn.Conv3d(channels, width, 1)]
        for _ in range(halvings):
            encoder += [nn.Conv3d(width, width, 2, stride=2), Refine(width)]
            decoder += [Refine(width), nn.ConvTranspose3d(width, width, 2, stride=2)]
        self.encoder = nn.Sequential(*encoder, nn.Conv3d(width, channels, 1))
        self.decoder = nn.Sequential(*decoder, Refine(width), nn.Conv3d(width, 1, 1))
        self.scale = nn.LayerNorm(channels, elementwise_affine=False)

    def encode(self, cube: torch.Tensor) -> torch.Tensor:
        """Yes and no (batch, side, side, side) to tokens (batch, small ** 3, channels)."""
        out = self.encoder(cube[:, None].float() * 2 - 1)
        return self.scale(out.flatten(2).transpose(1, 2))

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        """Tokens to a score for each cell. Above 0 means yes."""
        cube = tokens.transpose(1, 2).unflatten(2, (self.small,) * 3)
        return self.decoder(cube)[:, 0]

    def loss(self, cube: torch.Tensor) -> torch.Tensor:
        """One yes-or-no question for each cell."""
        tokens = self.encode(cube)
        scores = self.decode(tokens + self.noise * torch.randn_like(tokens))
        return F.binary_cross_entropy_with_logits(scores.float(), cube.float())
```

Before we train a flow model on these tokens, we check the autoencoder. This order is a rule of this course. If the autoencoder loses blocks, no flow model can bring them back. Our goal is that at least 95% of the blocks agree. We count the blocks that both cubes have, and divide by the blocks that at least one of them has.

```python
from flow3d.models.sparse.structure_autoencoder import StructureAutoencoder, cube_of


def agree(a: torch.Tensor, b: torch.Tensor) -> float:
    """Blocks in both cubes, divided by blocks in at least one. The average of all objects."""
    both, any_of_them = (a & b).flatten(1).sum(1), (a | b).flatten(1).sum(1)
    return (both / any_of_them.clamp(min=1)).mean().item()


side, small = settings.structure.grid, settings.structure.latent_grid
cubes, test_cubes = cube_of(codes, side), cube_of(test_codes, side)
torch.manual_seed(0)
rough = StructureAutoencoder(side, small, settings.autoencoder.latent_channels)
seconds = fit(
    rough, steps, settings.optim.lr, lambda: rough.loss(cubes[torch.randint(0, many, (32,))])
)
with torch.no_grad():
    rough_score = agree(rough.decode(rough.encode(test_cubes)) > 0, test_cubes)
print(f"structure autoencoder: {seconds:.0f} s, unseen structures agree by {rough_score:.1%}")
```

Expected output:

```text
structure autoencoder: 15 s, unseen structures agree by 100.0%
```

## Tokens that know their place

Both stages now need a flow model. In chapter 10, the vectors had no order and no place. Here, each token belongs to a block. The network must know which one, or it could not tell a leg from a lampshade.

So we add the place to each token at the entrance, with the wave patterns of chapter 05. Everything else is what you know from chapters 10 and 11: a transformer, a photo that every block looks at, a share of hidden photos, and guidance.

We write this once, for both stages. Only the places differ: all 64 places of the small cube in stage 1, and the used blocks in stage 2.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.flow.paths import mix, velocity_target
from flow3d.flow.sampler import euler
from flow3d.flow.time_sampling import middle_times, uniform_times
from flow3d.models.image_guidance import follow
from flow3d.nn.image_encoder import WIDTHS, Features, TinyImageEncoder
from flow3d.nn.positions import grid_positions
from flow3d.nn.set_transformer import SetTransformer


class PlacedFlow(nn.Module):
    """Flow matching for tokens with a place in a cube, guided by a photo if there is one."""

    def __init__(self, settings, size, side: int):
        """size: the settings section with width, layers and heads. side: places per side."""
        super().__init__()
        name, self.eye, other = settings.condition.image_encoder, None, 0
        if name != "none":
            tiny = name.startswith("scratch:")
            self.eye = TinyImageEncoder(size.width) if tiny else Features(width=WIDTHS[name])
            other = self.eye.width
            self.nothing = nn.Parameter(torch.zeros(1, self.eye.count, other))  # "no photo"
        channels = settings.autoencoder.latent_channels
        self.net = SetTransformer(channels, size.width, size.layers, size.heads, other)
        self.register_buffer("places", grid_positions(side, size.width), persistent=False)
        self.side, self.steps = side, settings.sample.steps
        self.drop_rate, self.strength = settings.condition.drop_rate, settings.sample.guidance
        middle = settings.generator.time_sampling == "middle"
        self.times = middle_times if middle else uniform_times

    def arrow(self, x, t, cells, real, seen) -> torch.Tensor:
        """The arrow from noise to data for each token. cells: (batch, tokens, 3)."""
        a, b, c = cells.long().unbind(-1)
        place = self.places[(a * self.side + b) * self.side + c]
        return self.net(x, t, seen, real, place.to(x.dtype))
```

Training and sampling follow. The only new thing is `real`. Objects have different numbers of used blocks, so short rows are filled up. The filling must not count in the loss.

```python
class PhotoGuided(PlacedFlow):
    """Training and sampling for `PlacedFlow`."""

    def loss_of(self, data, cells, real, photo=None) -> torch.Tensor:
        """How wrong the arrows of the real tokens are at random times."""
        seen = None
        if self.eye is not None:
            seen = self.nothing.expand(len(data), -1, -1)
            if photo is not None:
                hide = torch.rand(len(data), device=data.device) < self.drop_rate
                seen = torch.where(hide[:, None, None], seen, self.eye(photo))
        noise, t = torch.randn_like(data), self.times(len(data), data.device)
        guess = self.arrow(mix(noise, data, t), t, cells, real, seen)
        return F.mse_loss(guess[real].float(), velocity_target(noise, data)[real])

    @torch.no_grad()
    def make(self, noise, cells, real, photo=None) -> torch.Tensor:
        """Walk from noise to new tokens. With a photo, ask twice in every step."""
        nothing = None if self.eye is None else self.nothing.expand(len(noise), -1, -1)
        if photo is None or self.eye is None:
            return euler(lambda x, t, _: self.arrow(x, t, cells, real, nothing), noise, self.steps)
        seen = torch.cat([self.eye(photo).expand(len(noise), -1, -1), nothing])
        cells, real = torch.cat([cells, cells]), torch.cat([real, real])

        def guided(x: torch.Tensor, t: torch.Tensor, _=None) -> torch.Tensor:
            """The arrow with the photo, pushed further away from the one without it."""
            both = self.arrow(torch.cat([x, x]), torch.cat([t, t]), cells, real, seen)
            with_photo, without = both.chunk(2)
            return follow(without, with_photo, self.strength)

        return euler(guided, noise, self.steps)
```

## Stage 1: invent a structure

The first stage is now short. Its places are all cells of the small cube. It makes tokens, the structure decoder turns them into scores, and every score above 0 is a "yes".

What if a bad model says "no" everywhere? Then the second stage would have nothing to do and crash. So we keep at least the block with the highest score.

```python
class StructureFlow(PhotoGuided):
    """Stage 1: invents the tokens of a rough structure."""

    def __init__(self, settings):
        s = settings.structure
        super().__init__(settings, s, s.latent_grid)
        self.count, self.channels = s.latent_grid**3, settings.autoencoder.latent_channels
        every = torch.cartesian_prod(*[torch.arange(s.latent_grid)] * 3)
        self.register_buffer("every", every, persistent=False)

    def full(self, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The places of a full small cube, and a mask that says: all of them are real."""
        cells = self.every.expand(batch, -1, -1)
        return cells, torch.ones(batch, self.count, dtype=torch.bool, device=cells.device)

    def loss(self, tokens: torch.Tensor, photo=None) -> torch.Tensor:
        """tokens: from the structure autoencoder."""
        return self.loss_of(tokens, *self.full(len(tokens)), photo)

    def sample(self, noise: torch.Tensor, photo=None) -> torch.Tensor:
        """Noise (batch, count, channels) to structure tokens."""
        return self.make(noise, *self.full(len(noise)), photo)


def yes_or_no(scores: torch.Tensor) -> torch.Tensor:
    """Cells with a score above 0. Every object keeps at least its best cell."""
    keep = scores > 0
    best = scores.flatten(1).argmax(dim=1)
    keep.flatten(1)[torch.arange(len(keep), device=keep.device), best] = True
    return keep
```

Now we train stage 1, and then let it work from photos of unseen furniture.

```python
from flow3d.core.device import seeded
from flow3d.models.sparse.structure_flow import StructureFlow, yes_or_no

torch.manual_seed(0)
stage1 = StructureFlow(settings)
with torch.no_grad():
    small_codes = rough.encode(cubes)


def photos_for(picked: torch.Tensor) -> torch.Tensor:
    """One of the two photos of each chosen object."""
    return photos[picked, torch.randint(0, 2, (len(picked),))]


def loss1() -> torch.Tensor:
    """One batch for stage 1."""
    picked = torch.randint(0, many, (32,))
    return stage1.loss(small_codes[picked], photos_for(picked))


seconds = fit(stage1, settings.train.steps, settings.optim.lr, loss1)
noise = torch.randn(few, stage1.count, stage1.channels, generator=seeded(0, 1))
made = yes_or_no(rough.decode(stage1.sample(noise, test_photos)).detach())
print(f"stage 1: {seconds:.0f} s")
print(f"new structures agree with the object in the photo by {agree(made, test_cubes):.0%}")
print(f"with another object: {agree(made, test_cubes.roll(1, 0)):.0%}")
```

Expected output:

```text
stage 1: 103 s
new structures agree with the object in the photo by 73%
with another object: 30%
```

Let us look at the first result. Each blue block has 8 × 8 × 8 cells.

```python
import numpy as np

from flow3d.core.pictures import BLUE, GREY, make_sheet, shade


def blocks(cubes: torch.Tensor) -> torch.Tensor:
    """Yes and no as a distance grid, so that we can draw the blocks."""
    big = (1 - 2 * cubes.float()) / 64
    for axis in (1, 2, 3):
        big = big.repeat_interleave(8, dim=axis)
    return big


pictures = [np.asarray(p.permute(1, 2, 0)) for p in test_photos[:7]]
rows = [
    ("the photo", np.stack(pictures).repeat(2, 1).repeat(2, 2)),
    ("after stage 1", shade(blocks(made[:7]), 128, color=BLUE)),
    ("true structure", shade(blocks(test_cubes[:7]), 128, color=GREY)),
]
show(
    make_sheet(rows),
    "stage1",
    "Seven photos, the structures that stage 1 made from them, and the true ones",
)
```

![Seven photos, the structures that stage 1 made from them, and the true ones](expected/images/stage1.png)

## Stage 2: fill in the detail

The second stage gets the places, and makes the tokens for them. In training, it sees the true places. The tokens come from the autoencoder of chapter 13.

```python
import torch

from flow3d.core.device import seeded
from flow3d.core.stages import Latent
from flow3d.models.sparse.shape_autoencoder import to_latent
from flow3d.models.sparse.structure_flow import PhotoGuided
from flow3d.models.sparse.tensor import Sparse


class DetailFlow(PhotoGuided):
    """Stage 2: invents the tokens for the blocks of a given structure."""

    def __init__(self, settings):
        super().__init__(settings, settings.generator, settings.structure.grid)
        self.channels = settings.autoencoder.latent_channels

    def loss(self, latent: Latent, photo=None) -> torch.Tensor:
        """latent: tokens with their places. We cut off columns that are only filling."""
        longest = int(latent.mask.sum(1).max())
        data, cells, real = (p[:, :longest] for p in (latent.tokens, latent.coords, latent.mask))
        return self.loss_of(data, cells, real, photo)

    def sample(self, structure: torch.Tensor, seed: int, photo=None) -> Latent:
        """Tokens for a structure (batch, side, side, side) of yes and no."""
        cells = structure.nonzero()
        noise = torch.randn(len(cells), self.channels, generator=seeded(seed, 3)).to(cells.device)
        start = to_latent(Sparse(cells, noise, structure.shape[-1], len(structure)))
        return start.with_tokens(self.make(start.tokens, start.coords, start.mask, photo))
```

The tokens of the shape autoencoder need the usual scaling to a spread of 1. In the pipeline, this happens automatically.

```python
from dataclasses import replace

from flow3d.models.sparse.detail_flow import DetailFlow

real = codes.tokens[codes.mask]
mean, std = real.mean(0), real.std(0)
scaled = codes.with_tokens((codes.tokens - mean) / std)
torch.manual_seed(0)
stage2 = DetailFlow(settings)


def loss2() -> torch.Tensor:
    """One batch for stage 2."""
    picked = torch.randint(0, many, (settings.train.batch_size,))
    return stage2.loss(scaled[picked], photos_for(picked))


def finish(structure: torch.Tensor) -> torch.Tensor:
    """Stage 2 and the decoder: from a structure to distance grids."""
    latent = stage2.sample(structure, 0, test_photos)
    with torch.no_grad():
        return coder.decode(replace(latent, mean=mean, std=std)).values


seconds = fit(stage2, settings.train.steps, settings.optim.lr, loss2)
shapes = finish(made)
print(f"stage 2: {seconds:.0f} s")
rows = [
    ("the photo", np.stack(pictures).repeat(2, 1).repeat(2, 2)),
    ("after stage 1", shade(blocks(made[:7]), 128, color=BLUE)),
    ("after stage 2", shade(shapes[:7], 128, color=BLUE)),
    ("true object", shade(test.values[:7], 128, color=GREY)),
]
show(make_sheet(rows), "stage2", "Seven photos, the result after each stage, and the true objects")
```

Expected output:

```text
stage 2: 111 s
```

![Seven photos, the result after each stage, and the true objects](expected/images/stage2.png)

## Which stage makes the errors?

With two stages, there is a good question to ask: who is to blame? We can find out, because we can replace each stage with the truth.

```python
def score(result: torch.Tensor, some: int = 16) -> tuple[float, float]:
    """Overlap with the true object, and the share of its surface that is right."""
    pairs = zip(result[:some], test.values[:some], strict=True)
    fscore = sum(shape_scores(a, b)["fscore"] for a, b in pairs) / some
    return overlap(result, test.values).mean().item(), fscore


from flow3d.core.metrics import shape_scores

blame = {
    "only the autoencoder": score(rebuilt),
    "true structure, then stage 2": score(finish(test_cubes)),
    "stage 1, then stage 2": score(shapes),
}
print("                               overlap   F-score at 2%")
for name, (a, b) in blame.items():
    print(f"{name:30} {a:7.2f} {b:12.2f}")
```

Expected output:

```text
                               overlap   F-score at 2%
only the autoencoder              0.89         0.99
true structure, then stage 2      0.60         0.66
stage 1, then stage 2             0.45         0.50
```

Read the table from top to bottom. Each line replaces one more truth by a model, so each step down belongs to one part.

In our recorded run, the largest step down belongs to stage 2. Stage 1 takes a smaller part. The pictures show the reason. A shelf and a box have nearly the same rough structure, so stage 2 has to see the difference in the photo. When it gets this wrong, a shelf turns into something else.

So here we would first improve stage 2: more training, a larger network, or more shapes.

## Both stages as one generator

The rest of our project expects one generator with the methods `loss` and `sample`. So we wrap both stages. The method `parts` tells the training program what to train, and in which order: first the structure autoencoder, then stage 1, then stage 2.

After sampling, `middle` holds the rough structure. The command `flow3d sample` draws it into the file `rough.png`.

```python
import torch

from flow3d.core.device import seeded
from flow3d.core.settings import SettingsError
from flow3d.core.stages import Generator, Latent, register
from flow3d.models.sparse.detail_flow import DetailFlow
from flow3d.models.sparse.structure_autoencoder import StructureAutoencoder, cube_of
from flow3d.models.sparse.structure_flow import StructureFlow, yes_or_no

BLOCK = 8  # cells along each side of the block behind one token, as in chapter 13


def training_plan(
    rough: StructureAutoencoder, structure: StructureFlow, detail: DetailFlow
) -> list:
    """What to train, one after another: the name of the stage, the model and its loss."""

    def rough_loss(model, latent, seen):
        """Learn to rebuild the structures. The photo is not needed."""
        return model.loss(cube_of(latent, model.side))

    def structure_loss(model, latent, seen):
        """Learn to invent structure tokens. `rough` is finished by now, and stays as it is."""
        with torch.no_grad():
            tokens = rough.encode(cube_of(latent, rough.side))
        return model.loss(tokens, seen)

    def detail_loss(model, latent, seen):
        """Learn to invent shape tokens inside the true structure."""
        return model.loss(latent, seen)

    plan = [("structure_autoencoder", rough, rough_loss)]
    return [
        *plan,
        ("structure_generator", structure, structure_loss),
        ("generator", detail, detail_loss),
    ]
```

The class itself is short. Both stages get the same photo.

```python
@register("generator", "two_stage")
class TwoStage(Generator):
    """First a rough structure, then the detail inside it."""

    def __init__(self, settings):
        super().__init__()
        s, a = settings.structure, settings.autoencoder
        if s.grid * BLOCK != settings.data.grid:
            raise SettingsError(f"structure.grid must be data.grid / {BLOCK}, not {s.grid}")
        self.rough = StructureAutoencoder(s.grid, s.latent_grid, a.latent_channels)
        self.structure, self.detail = StructureFlow(settings), DetailFlow(settings)

    def parts(self) -> list:
        """The pipeline trains these models one after another."""
        return training_plan(self.rough, self.structure, self.detail)

    def loss(self, latent: Latent, condition: torch.Tensor | None = None) -> torch.Tensor:
        """The sum of all three losses, for a quick test. Real training uses `parts`."""
        return sum(measure(model, latent, condition) for _, model, measure in self.parts())

    @torch.no_grad()
    def sample_structure(self, condition, seed: int, count: int = 1) -> torch.Tensor:
        """Stage 1: which blocks are used, (count, side, side, side), True or False."""
        flow = self.structure
        noise = torch.randn(count, flow.count, flow.channels, generator=seeded(seed, 1))
        tokens = flow.sample(noise.to(flow.every.device), condition)
        return yes_or_no(self.rough.decode(tokens))

    def sample(self, condition, seed: int, count: int = 1) -> Latent:
        """Both stages. The structure stays in `middle`, so that you can look at it."""
        self.middle = self.sample_structure(condition, seed, count)
        return self.detail.sample(self.middle, seed, condition)
```

Do the trained stages of this lesson fit into the class? We put them in, and ask for four shapes from four photos.

```python
from flow3d.core.stages import Latent
from flow3d.models.sparse.two_stage import TwoStage

both = TwoStage(settings).eval()
both.rough, both.structure, both.detail = rough, stage1, stage2
latent = both.sample(test_photos[:4], seed=5, count=4)
print(f"rough structure: {tuple(both.middle.shape)}, {both.middle.sum() / 4:.0f} blocks on average")
print(f"tokens: {tuple(latent.tokens.shape)}, filled up to the longest list")
print("trained in this order:", ", ".join(name for name, *_ in both.parts()))
```

Expected output:

```text
rough structure: (4, 8, 8, 8), 155 blocks on average
tokens: (4, 240, 8), filled up to the longest list
trained in this order: structure_autoencoder, structure_generator, generator
```

## Before and after

Milestone M3 from chapter 11 solves the same task in another way. It uses 64 vectors without places. Which one is better? A fair answer needs the same objects, the same photos and about the same training time. You can train both with these two commands:

```bash
uv run flow3d milestone m3
uv run flow3d train generator --config chapters/ch14_two_stage/configs/smoke.toml
```

This cell compares the two finished runs. Before you have trained them, it only says so.

```python
from pathlib import Path

from flow3d.core.pipeline import open_run

for folder in ("runs/m3-image-to-3d", "runs/ch14"):
    if not Path(f"../../{folder}").exists():
        print(f"{folder}: not trained yet")
        continue
    run = open_run(f"../../{folder}")
    result, seconds = run.sample(seed=0, count=48)
    pairs = zip(result.values, test.values[:48], strict=True)
    each = [shape_scores(a, b) for a, b in pairs]
    fscore, angle = (sum(e[k] for e in each) / 48 for k in ("fscore", "normal_error_deg"))
    print(
        f"{folder}: {run.folder.seconds() / 60:.1f} min, F-score {fscore:.2f}, angle {angle:.0f}°"
    )
```

We ran it on 2026-12-26. The third column is a second run with nearly twice the steps for both flow models (`train.steps=1800`).

| 48 unseen objects | M3: vector set | Two stages | Two stages, longer |
|---|---|---|---|
| Training on our laptop | 8.0 min | 5.3 min | 6.2 min |
| Numbers that the generator invents | 512 | about 1,600 | about 1,600 |
| F-score of the autoencoder alone | 0.97 | 0.99 | 0.99 |
| F-score with the photo | 0.54 | 0.46 | 0.44 |
| Angle between the surfaces | 31° | 42° | 44° |

The older design wins! The scores are uncertain by about 0.04, so the last two columns are equal, but the first one is better. This is an important lesson. A design that works for large models is not automatically better for small ones.

- The two-stage model must invent three times as many numbers, and one wrong block already hurts.
- More steps did not help. With only 2,000 toys, more *shapes* are the next thing to try.
- Its autoencoder is better. So it has the higher ceiling, and it has not reached it.

The pictures show something that the score hides. The two-stage model makes straight shelves and even tries armrests. M3 rounds the boards and leaves the armrests out, but its objects are complete more often.

So why do we go on with sparse voxels? They have places. This allows sharp detail with a large model, and materials on the surface in the next chapter. The page [decision guides](../../docs/decision-guides.md) helps you choose for your own project.

## The script

`script.py` trains all models with the pipeline, one after another. You can also start with the structure models of another run, and train only stage 2. For this, write `structure.from_run=FOLDER` at the end of the command.

```python
import argparse
from pathlib import Path

from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load


def main(argv: list[str] | None = None) -> Path:
    """Train the two-stage generator from a settings file. Returns the run folder."""
    parser = argparse.ArgumentParser(description="Train a generator in two stages")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("--resume", type=Path, help="continue this run folder")
    parser.add_argument("changes", nargs="*", help="such as train.stage=structure_generator")
    args = parser.parse_args(argv)
    folder = RunFolder(args.resume) if args.resume else None
    folder = folder or RunFolder.create(load(args.config, args.changes), args.runs)
    Pipeline(folder, model_id="two-stage").run()
    print(f"everything is in {folder.path}")
    return folder.path
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| [Thin parts are missing](../../gallery/README.md#missing_thin_parts) | The structure has forgotten blocks | Look at the structure first. Train stage 1 longer, or say "yes" already at a lower score |
| [Lumps hang in empty space](../../gallery/README.md#detail_in_the_air) | The structure has blocks too many, and stage 2 fills them | Look at `rough.png`. The error is in stage 1, not in stage 2 |
| Stage 2 alone is good, both together are bad | It has only seen perfect structures in training | Train it with some wrong blocks, or improve stage 1 |
| Detail is right, but shifted by a block | Places in training and sampling are counted in different ways | Use one function for both, and test it with a round trip |
| One object of a batch gets worse when others are longer | The filling takes part in the loss or in the attention | Pass the mask everywhere |

## Going bigger

| | This chapter | Baseline | Pro size |
|---|---|---|---|
| Blocks per side | 8 | 32 | 32 to 64 |
| Structure tokens | 64 | 512 | 512 to 4,096 |
| Detail tokens for each object | About 130 | About 3,000 | 3,000 to 10,000 |
| Weights, stage 1 and stage 2 | 1 million and 2 million | 60 million and 100 million | 300 million and more |
| Photo encoder | Our own small one | DINOv2, small | DINOv2 or DINOv3, large |

The settings for the baseline are in [configs/full.toml](configs/full.toml). Nobody has run them yet. At this size, stage 1 trains in 6 hours and stage 2 in 8 hours, if our estimate is right.

## Recap

- A sparse generator must invent places and tokens. Two stages split this work.
- Stage 1 makes a small cube of yes and no. Stage 2 fills only the blocks that are used.
- Check the structure autoencoder before you train a flow model on its tokens.
- Stage 2 cannot repair a forgotten block. So look at the result after each stage.
- Replace one stage by the truth to find out which one makes the errors.

## Quiz

Answer first, then open the explanation.

**Question 1.** Why does the detail stage need the structure first?

- A. Because it makes one token for each used block, and it must know which blocks are used
- B. Because the photo is only shown to the structure stage
- C. Because the detail stage has no noise

<details><summary>Show the answer</summary>

- A is right. Without places, there would be nothing to fill.
- B is wrong. Both stages see the photo.
- C is wrong. It starts from noise too, one token of noise for each used block.

Read again: [The missing half](#the-missing-half).

</details>

**Question 2.** The structure forgot the block with the tip of a chair leg. What can the detail stage do?

- A. It adds the block again
- B. Nothing: it never works outside the structure
- C. It moves another block there

<details><summary>Show the answer</summary>

- A is wrong. It only makes tokens for the places that it gets.
- B is right. That is why you should look at the structure first.
- C is wrong. Places are fixed in the second stage.

Read again: [The missing half](#the-missing-half).

</details>

**Question 3.** Why do we check the structure autoencoder before we train a flow model on its tokens?

- A. Because the flow model would change the autoencoder
- B. Because its tokens must be secret
- C. Because blocks that it loses can never come back, however good the flow model is

<details><summary>Show the answer</summary>

- A is wrong. It is finished, and it stays as it is.
- B is wrong. Nothing is secret here.
- C is right. So its score is a ceiling for everything that follows.

Read again: [Stage 1: squeeze the structure](#stage-1-squeeze-the-structure).

</details>

**Question 4.** Why does every token get its place as an extra input?

- A. Attention ignores the order, so the network could not tell the top from the bottom
- B. To make the tokens longer
- C. Because the photo has places too

<details><summary>Show the answer</summary>

- A is right. In chapter 10 the vectors had no place. Here the place carries half of the information.
- B is wrong. The place is added. The length stays the same.
- C is wrong. That is true, but it is not the reason.

Read again: [Tokens that know their place](#tokens-that-know-their-place).

</details>

**Question 5.** With the true structure, stage 2 is good. With the structure of stage 1, the result is bad. What do you improve first?

- A. The shape autoencoder
- B. Stage 1
- C. Stage 2

<details><summary>Show the answer</summary>

- A is wrong. It is used in both cases, so it cannot explain the difference.
- B is right. Only the structure has changed between the two tests.
- C is wrong. It has shown that it can do its work.

Read again: [Which stage makes the errors?](#which-stage-makes-the-errors).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch14.e1 | warm-up | Count numbers for one stage and for two |
| ch14.e2 | warm-up | Find the guilty stage in a table |
| ch14.e3 | core | Damage a structure, and measure what stage 2 can save |
| ch14.e4 | core | Give thin parts a second chance |
| ch14.e5 | stretch | Remove floating blocks from a structure |

## Further reading

- [Structured 3D Latents for Scalable and Versatile 3D Generation](https://arxiv.org/abs/2412.01506): the paper that made two stages popular.
- [XCube](https://arxiv.org/abs/2312.03806): the same idea with even more stages, one for each grid size.
- [Direct3D-S2](https://arxiv.org/abs/2505.17412): how to make attention cheap for many places.

**Next:** chapter 15 gives these shapes color, roughness and metalness.
