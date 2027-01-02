<!-- GENERATED from main.py: edit main.py, not this file -->
# Fine Shapes in Few Tokens

*Last verified: 2026-12-25.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch13_sparse_autoencoder/main.ipynb), or on your own computer.

**In one sentence:** We keep the distances in a thin layer around the surface, squeeze each small cube of it into one token, and let the decoder say which cubes exist.

**Everyday analogy:** To copy a statue, a workshop does not fill a hall with plaster. It makes a thin mold around the statue, in small pieces. Each piece carries a note that says where it belongs.

## What you will build

An autoencoder for grids with 64 cells per side, twice as fine as before. A toy needs about 150 tokens, where the dense model from chapter 06 needs 512. You also build a second way to store a surface, for things that have no inside, such as a sheet of paper.

![A shape becomes bricks around the surface, then tokens, and comes back brick by brick](images/overview.svg)

## At a glance

After this chapter you can:

- Keep only a thin layer of distances, and get the full grid back from it
- Squeeze each block of 8 × 8 × 8 cells into one token
- Let a decoder decide which bricks exist
- Compare a sparse autoencoder with a dense one at equal training time
- Store open sheets, which have no inside, in a dual grid

| | |
|---|---|
| Read first | chapter 02, chapter 03, chapter 06, chapter 12 |
| Reading time | about 55 minutes |
| Computing time | about 3 minutes on a laptop without a GPU |
| In Google Colab | 6 to 20 minutes, measured with a T4 |
| With the exercises | about 3 hours, or 6 hours with the full-size work on a graphics card (estimate) |
| Memory and disk | 3 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (optional) |

## A thin layer is enough

A distance grid knows the distance everywhere. But to draw the surface, we need only the cells around it. Far away, one fact is enough: is this place inside or outside?

So we cut the grid into small cubes of 4 × 4 × 4 cells, called **bricks**, and keep those that touch the surface. What we keep is called a *narrow band*. The distances in it are cut off at four cells and scaled to −1 … 1, so a network likes them.

```python
import torch
import torch.nn.functional as F

from flow3d.core.stages import Field, GridField
from flow3d.models.sparse.tensor import Sparse

BRICK = 4  # cells along each side of a brick
REACH = 4.0  # distances are cut off this many cells away from the surface


def to_bricks(grids: torch.Tensor) -> torch.Tensor:
    """Grids (batch, n, n, n) as bricks (batch, m, m, m, 64), where m = n / 4."""
    b, m, s = len(grids), grids.shape[-1] // BRICK, BRICK
    cut = grids.reshape(b, m, s, m, s, m, s).permute(0, 1, 3, 5, 2, 4, 6)
    return cut.reshape(b, m, m, m, s**3)


def from_bricks(bricks: torch.Tensor) -> torch.Tensor:
    """The reverse of `to_bricks`."""
    b, m, s = len(bricks), bricks.shape[1], BRICK
    cut = bricks.reshape(b, m, m, m, s, s, s).permute(0, 1, 4, 2, 5, 3, 6)
    return cut.reshape(b, m * s, m * s, m * s)


def band_of(grids: torch.Tensor) -> Sparse:
    """The bricks that touch the surface. Their 64 values are distances, scaled to -1 ... 1."""
    n = grids.shape[-1]
    bricks = to_bricks(grids * n)  # now a distance of 1 means one cell
    keep = (bricks.abs() < 1).any(dim=-1)
    return Sparse(keep.nonzero(), (bricks[keep] / REACH).clamp(-1, 1), n // BRICK, len(grids))
```

How much do we save? We count the numbers for 16 toys on three grids.

```python
from flow3d.core.show import show
from flow3d.simple.toy_furniture import furniture_grids, random_furniture

toys = random_furniture(16, seed=0)
print("cells per side   numbers in the cube   numbers in the band   share")
for n in (32, 64, 128):
    band = band_of(furniture_grids(toys, n))
    kept = band.values.numel() / 16
    print(f"{n:14} {n**3:21,} {kept:21,.0f} {kept / n**3:7.1%}")
```

Expected output:

```text
cells per side   numbers in the cube   numbers in the band   share
            32                32,768                 9,600   29.3%
            64               262,144                47,448   18.1%
           128             2,097,152               211,712   10.1%
```

## Back to a full grid

To draw the shape, we want a full grid again. The bricks give us the distances near the surface. All other bricks are completely inside or completely outside, but which?

Their neighbors know. If the outer layer of a kept brick is negative on one side, the missing brick on that side is inside. It then tells its own neighbors, and so on, until every brick has an answer.

```python
def sides_of_missing_bricks(band: Sparse) -> torch.Tensor:
    """-1 for inside and 1 for outside, for bricks that are not in the band. 0 for the others."""
    m, device = band.size, band.values.device
    signs = torch.zeros(band.batch, m + 2, m + 2, m + 2, device=device)  # with a border
    owner, *place = band.cells.T
    cubes = band.values.detach().float().view(-1, BRICK, BRICK, BRICK)
    for axis in range(3):
        for end, step in ((0, -1), (-1, 1)):  # the two outer layers along this axis
            beside = [p + 1 for p in place]
            beside[axis] = beside[axis] + step
            wall = cubes.select(axis + 1, end).flatten(1).mean(dim=1).sign()
            signs.index_put_((owner, *beside), wall, accumulate=True)
    known = torch.ones_like(signs, dtype=torch.bool)  # the border is always outside
    known[:, 1:-1, 1:-1, 1:-1] = False
    here = (owner, *(p + 1 for p in place))
    signs = torch.where(known, 1.0, signs.sign())
    signs[here], known[here] = 0.0, True
    for _ in range(3 * m):
        todo = (signs == 0) & ~known
        if not todo.any():
            break
        near = sum(signs.roll(step, axis) for axis in (1, 2, 3) for step in (1, -1))
        signs = torch.where(todo, near.sign(), signs)
    return signs[:, 1:-1, 1:-1, 1:-1]


def fill(band: Sparse) -> torch.Tensor:
    """Full distance grids from a band: distances near the surface, and the cut-off elsewhere."""
    bricks = sides_of_missing_bricks(band)[..., None].repeat(1, 1, 1, 1, BRICK**3)
    bricks = bricks.to(band.values.dtype)
    bricks[tuple(band.cells.T)] = band.values
    return from_bricks(bricks) * REACH / (band.size * BRICK)
```

`fill` puts everything together. We send the toys into the band and back, and compare them with the original.

```python
grids = furniture_grids(toys, 64)
again = fill(band_of(grids))
print("every cell is on the right side:", torch.equal(again < 0, grids < 0))
near = grids.abs() < 1 / 64
print(f"largest error near the surface: {(again - grids)[near].abs().max():.1e}")
```

Expected output:

```text
every cell is on the right side: True
largest error near the surface: 0.0e+00
```

The pipeline of our project passes shapes along as fields. So we wrap the band in a small class. It stays a short list until somebody asks for the full grid. With 256 cells per side this matters: a full grid needs 67 MB for each object, and a band only a few.

Training picks random objects for every batch. In a cube, that is one line. In a list, we have to collect the rows of each object.

```python
def pick(band: Sparse, index) -> Sparse:
    """Some objects of a batch, in any order. An object may appear more than once."""
    chosen = torch.arange(band.batch, device=band.cells.device)[index]
    counts = band.counts()
    first, many = (counts.cumsum(0) - counts)[chosen], counts[chosen]
    owner = torch.repeat_interleave(torch.arange(len(chosen), device=many.device), many)
    step = torch.arange(len(owner), device=many.device) - (many.cumsum(0) - many)[owner]
    rows = first[owner] + step
    cells = torch.cat([owner[:, None], band.cells[rows, 1:]], dim=1)
    return Sparse(cells, band.values[rows], band.size, len(chosen))
```

Now the class itself, in two halves. The first half works with the short list alone. One method is worth a look: `small` makes coarse grids without the full ones. A report compares each new shape with thousands of training shapes, and their full grids would not fit into any memory.

```python
class StoredBand(Field):
    """A batch of shapes as narrow bands, and what we can do without the full grids."""

    def __init__(self, band: Sparse, extra: dict[str, torch.Tensor] | None = None):
        self.kept, self.extra, self.grid_size = band, extra or {}, band.size * BRICK
        self._values = None

    @property
    def band(self) -> Sparse:
        """The bricks with normal numbers. Data packs keep them as int8, to save space."""
        whole = self.kept.values
        return self.kept.put(whole / 127) if whole.dtype == torch.int8 else self.kept

    def small(self, side: int = 64, device=None) -> torch.Tensor:
        """Coarse grids with one number for each brick. The full grids are never made."""
        if self.grid_size < BRICK * side:
            return super().small(side, device)
        parts = []
        for start in range(0, len(self), 32):
            band = self[start : start + 32].to(device).band
            coarse = sides_of_missing_bricks(band)
            coarse[tuple(band.cells.T)] = band.values.mean(dim=1)
            parts.append(F.avg_pool3d(coarse[:, None], band.size // side)[:, 0].cpu())
        return torch.cat(parts) * REACH / self.grid_size

    def memory(self) -> int:
        """How many bytes the bricks need."""
        kept = (self.kept.cells, self.kept.values)
        return sum(x.numel() * x.element_size() for x in kept)

    def __len__(self) -> int:
        return self.kept.batch
```

The second half does the same as a grid. Here, `values` makes the full grids when somebody really needs them, for example to draw a shape.

One limit is good to know. A point between the cells takes its distance from its eight neighbor cells. Some of them can lie in a brick that the band left out. We measured it on 16 toys. For about 5 percent of the points within one cell of the surface, the distance came out too large. The side was right for every point, so the surface itself does not move.

```python
class BandField(StoredBand):
    """Narrow bands that can be used like full grids."""

    @property
    def values(self) -> torch.Tensor:
        """The full grids (batch, n, n, n), made when somebody asks for them."""
        if self._values is None:
            self._values = fill(self.band)
        return self._values

    def distance(self, points: torch.Tensor) -> torch.Tensor:
        """Distances at any points (batch, count, 3)."""
        return GridField(self.values).distance(points)

    def __getitem__(self, index) -> "BandField":
        """Some of the shapes, in any order. A shape may appear more than once."""
        if isinstance(index, int):
            index = slice(index, index + 1 or None)
        band = pick(self.kept, index)
        return BandField(band, {n: v[index] for n, v in self.extra.items()})

    def to(self, device) -> "BandField":
        """The same shapes on another device."""
        b = self.kept
        moved = Sparse(b.cells.to(device), b.values.to(device), b.size, b.batch)
        return BandField(moved, {n: v.to(device) for n, v in self.extra.items()})
```

## From a brick to a few numbers

Now the squeezing. Why should 64 distances fit into fewer numbers? Because a surface is flat when you look closely enough. Near a flat surface, the distance changes evenly. Such a pattern needs only an average and a slope for each direction.

### Work it out on paper

We take a tiny brick with 2 × 2 cells and these distances:

| | y = 0 | y = 1 |
|---|---|---|
| x = 0 | −1 | 1 |
| x = 1 | 1 | 3 |

The encoder keeps three numbers:

- the average: (−1 + 1 + 1 + 3) / 4 = 1
- the slope along x: the average of the lower row minus that of the upper row, 2 − 0 = 2
- the slope along y: the average of the right column minus that of the left column, 2 − 0 = 2

The decoder starts with the average. It adds or takes away half of each slope: the first cell gets 1 − 1 − 1 = −1, and the last one gets 1 + 1 + 1 = 3. All four numbers come back. Four became three, and nothing is lost.

Now a corner: −1, 1, 1, 1. The average is 0.5, and both slopes are 1. The decoder answers −0.5, 0.5, 0.5, 1.5. Every number is off by 0.5. A corner is not flat, so three numbers are not enough.

```python
ENCODE = torch.tensor([[1, 1, 1, 1], [-2, -2, 2, 2], [-2, 2, -2, 2]]) / 4
DECODE = torch.tensor([[2, -1, -1], [2, -1, 1], [2, 1, -1], [2, 1, 1]]) / 2
for name, brick in (("flat", [-1.0, 1.0, 1.0, 3.0]), ("corner", [-1.0, 1.0, 1.0, 1.0])):
    token = ENCODE @ torch.tensor(brick)
    print(f"{name:6} {brick} -> {token.tolist()} -> {(DECODE @ token).tolist()}")
```

Expected output:

```text
flat   [-1.0, 1.0, 1.0, 3.0] -> [1.0, 2.0, 2.0] -> [-1.0, 1.0, 1.0, 3.0]
corner [-1.0, 1.0, 1.0, 1.0] -> [0.5, 1.0, 1.0] -> [-0.5, 0.5, 0.5, 1.5]
```

Our network does the same, with two improvements. It learns which patterns are common in furniture, corners included. And bricks may ask their neighbors, so a token does not have to explain everything alone.

## The encoder

It has two levels. On the fine level, each brick of 4 × 4 × 4 cells becomes one row in the list. Then `down` joins 2 × 2 × 2 bricks. So each token stands for a cube of 8 × 8 × 8 cells, as in chapter 06.

All parts come from chapter 12. A block lets each row look at its neighbors, and then think.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.core.settings import SettingsError
from flow3d.core.stages import Autoencoder, Latent, register
from flow3d.models.dense_autoencoder import pull_to_center
from flow3d.models.sparse.attention import to_rows
from flow3d.models.sparse.band import BRICK, BandField, band_of
from flow3d.models.sparse.ops import SparseConv, children, down, neighbors, up
from flow3d.models.sparse.tensor import Sparse


class SparseBlock(nn.Module):
    """Look at the 26 neighbors, then think. Both results are added to the input."""

    def __init__(self, width: int):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.look = SparseConv(width, width)
        wide = 2 * width
        self.think = nn.Sequential(nn.Linear(width, wide), nn.GELU(), nn.Linear(wide, width))

    def forward(self, x: Sparse, near: torch.Tensor) -> Sparse:
        """near: the rows of all neighbors, from `neighbors(x)`."""
        x = x.put(x.values + self.look(x.put(self.norm1(x.values)), near).values)
        return x.put(x.values + self.think(self.norm2(x.values)))
```

The encoder puts these blocks together. For each token it gives a middle and a spread, as the encoder of chapter 06 did.

```python
class BandEncoder(nn.Module):
    """Bricks with some numbers each, to one middle and one spread for each 2 x 2 x 2 bricks."""

    def __init__(self, numbers: int, width: int, channels: int):
        super().__init__()
        self.enter, self.fine = nn.Linear(numbers, width // 2), SparseBlock(width // 2)
        self.widen, self.coarse = nn.Linear(width // 2, width), SparseBlock(width)
        self.squeeze = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * channels))

    def forward(self, band: Sparse) -> tuple[Sparse, torch.Tensor]:
        """The middle of each code as a list, and the spread (as a logarithm)."""
        x = band.put(self.enter(band.values))
        x = down(self.fine(x, neighbors(x)))
        x = x.put(self.widen(x.values))
        mean, log_var = self.squeeze(self.coarse(x, neighbors(x)).values).chunk(2, dim=-1)
        return x.put(mean), log_var.clamp(-10, 5)
```

## The decoder decides what exists

The way back has a new problem. A token stands for 8 bricks, but usually only some of them touch the surface. Which ones? In the encoder we knew it. The decoder has to find out.

So it makes a guess for each of the 8 children: does it exist? Children with "no" are dropped before the fine level. This is called **pruning**. It keeps the list short, and all work on the fine level goes to bricks that matter.

During training, we use the true answer to choose the bricks, and teach the guess separately. Otherwise, early bad guesses would remove the bricks that the fine level should learn from.

```python
class BandDecoder(nn.Module):
    """Codes to bricks. It also says which of the 8 bricks behind each code exist."""

    def __init__(self, numbers: int, width: int, channels: int, layers: int = 2):
        super().__init__()
        self.open = nn.Linear(channels, width)
        self.coarse = nn.ModuleList(SparseBlock(width) for _ in range(layers))
        self.exists = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 8))
        self.split = nn.Linear(width, 8 * (width // 2))  # another part for each child
        self.fine = nn.ModuleList(SparseBlock(width // 2) for _ in range(layers))
        self.leave = nn.Sequential(nn.LayerNorm(width // 2), nn.Linear(width // 2, numbers))

    def forward(self, codes: Sparse, keep: torch.Tensor | None = None) -> tuple:
        """keep: the true children (count, 8) in training. Without it, the guess decides."""
        x = codes.put(self.open(codes.values))
        near = neighbors(x)
        for block in self.coarse:
            x = block(x, near)
        exists = self.exists(x.values)
        keep = exists > 0 if keep is None else keep
        if not keep.any():  # an untrained model may drop everything: keep one brick
            keep = F.one_hot(exists.flatten().argmax(), exists.numel()).view_as(exists).bool()
        x = up(x.put(self.split(x.values)), keep)  # each child gets all 8 parts ...
        parts = x.values.unflatten(-1, (8, -1))
        row = torch.arange(len(x), device=keep.device)
        x = x.put(parts[row, child_numbers(x)])  # ... and keeps its own
        near = neighbors(x)
        for block in self.fine:
            x = block(x, near)
        return x.put(self.leave(x.values)), exists


def child_numbers(x: Sparse) -> torch.Tensor:
    """Which of its 8 brothers a cell is, from 0 to 7, in the order of `up`."""
    odd = x.cells[:, 1:] % 2
    return odd[:, 0] * 4 + odd[:, 1] * 2 + odd[:, 2]
```

## The complete model

The loss has three parts:

1. **Distances.** Errors next to the surface count five times, because only they move the surface.
2. **Existence.** A yes-or-no question for each child, with the usual loss for such questions.
3. **Tidy codes.** A little pull toward the bell curve, as in chapter 06.

The result is a `Latent` with cells. Objects have different numbers of tokens, so short ones are filled up, and the mask says so.

```python
def to_latent(codes: Sparse) -> Latent:
    """One row of tokens for each object, with the cell of each token and a mask."""
    tokens, real = to_rows(codes)
    places = to_rows(codes.put(codes.cells[:, 1:]))[0]
    return Latent(tokens, coords=places, mask=real)


def from_latent(latent: Latent, size: int) -> Sparse:
    """The list of codes again, without the filling."""
    real, tokens = latent.mask, latent.raw()
    cells = torch.cat([real.nonzero()[:, :1], latent.coords[real].long()], dim=1)
    return Sparse.of(cells, tokens[real], size, len(real))


def band_error(guess: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """The average error of distances. Within one cell of the surface it counts five times."""
    weight = 1 + 4 * (truth.abs() < 0.25)
    return (weight * (guess - truth).abs()).sum() / weight.sum()
```

Now everything comes together in one stage of our pipeline. It takes full grids and bands.

```python
@register("autoencoder", "sparse")
class SparseAutoencoder(Autoencoder):
    """Squeezes the band around a surface into one code for each active cube of 8 x 8 x 8 cells."""

    kl_weight = 1e-3

    def __init__(self, settings):
        super().__init__()
        a, n = settings.autoencoder, settings.data.grid
        if n % (2 * BRICK):
            raise SettingsError(f"data.grid must be a multiple of {2 * BRICK}, not {n}")
        self.size = n // (2 * BRICK)  # cubes per side
        self.encoder = BandEncoder(BRICK**3, a.width, a.latent_channels)
        self.decoder = BandDecoder(BRICK**3, a.width, a.latent_channels)

    def band(self, shape) -> Sparse:
        """The bricks of a shape, whether it comes as a full grid or as a band."""
        return shape.band if isinstance(shape, BandField) else band_of(shape.values)

    def encode(self, shape) -> Latent:
        """The middle of each code, with its cell."""
        return to_latent(self.encoder(self.band(shape))[0])

    def decode(self, latent: Latent) -> BandField:
        """Bricks again. The decoder chooses which ones exist."""
        return BandField(self.decoder(from_latent(latent, self.size))[0])

    def loss(self, shape) -> torch.Tensor:
        """Distances, existence of the children, and a little KL."""
        band = self.band(shape)
        codes, log_var = self.encoder(band)
        keep = children(codes, band)
        noisy = codes.put(codes.values + torch.randn_like(log_var) * (log_var / 2).exp())
        rebuilt, exists = self.decoder(noisy, keep)
        lost = F.binary_cross_entropy_with_logits(exists.float(), keep.float())
        tidy = pull_to_center(codes.values.float(), log_var.float())
        return band_error(rebuilt.values.float(), band.values) + 0.1 * lost + self.kl_weight * tidy
```

## Train it

500 toys with 64 cells per side are enough here. The model never sees a full grid: each batch goes through `band_of` first.

```python
import time

from flow3d.core.settings import load
from flow3d.core.stages import GridField
from flow3d.models.sparse.shape_autoencoder import SparseAutoencoder
from flow3d.train.optim import Muon

settings = load("configs/smoke.toml")
n = settings.data.grid
train = GridField(furniture_grids(random_furniture(settings.data.train_shapes, 0), n))
test = GridField(furniture_grids(random_furniture(settings.data.test_shapes, 1), n))


def fit(model, steps: int, peak: float, batch: int = 8) -> list[float]:
    """A short training. Returns the loss of every step."""
    optimizer, losses = Muon(model.parameters(), lr=peak), []
    model.train()
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = peak * min(1, (step + 1) / 50) * (1 - 0.95 * step / steps)
        value = model.loss(train[torch.randint(0, len(train), (batch,))])
        optimizer.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(value.item())
    model.eval()
    return losses


torch.manual_seed(0)
model, start = SparseAutoencoder(settings), time.perf_counter()
losses = fit(model, settings.train.autoencoder_steps, settings.optim.lr)
used = time.perf_counter() - start
weights = sum(p.numel() for p in model.parameters())
print(f"{weights:,} weights, {len(losses)} steps in {used:.0f} s")
print(f"loss: {sum(losses[:20]) / 20:.2f} -> {sum(losses[-20:]) / 20:.3f}")
```

Expected output:

```text
1,126,696 weights, 300 steps in 96 s
loss: 0.38 -> 0.069
```

How good is it with toys that it has never seen? We ask three questions. How well do the volumes overlap? How much of the surface is closer than 2% of the object's size to the true one (the F-score)? And does the decoder choose the right bricks?

```python
from flow3d.core.metrics import overlap, shape_scores
from flow3d.core.pictures import BLUE, GREY, make_sheet, shade


def judge(rebuilt: torch.Tensor, truth: torch.Tensor, some: int = 12) -> tuple[float, float, float]:
    """Overlap, F-score at 2%, and the angle between the surfaces."""
    each = [shape_scores(a, b) for a, b in zip(rebuilt[:some], truth[:some], strict=True)]
    fscore, angle = (sum(e[k] for e in each) / some for k in ("fscore", "normal_error_deg"))
    return overlap(rebuilt, truth).mean().item(), fscore, angle


with torch.no_grad():
    latent = model.encode(test)
    codes, band = model.encoder(band_of(test.values))[0], band_of(test.values)
    exists, true_children = model.decoder(codes)[1] > 0, children(codes, band)
    rebuilt = model.decode(latent).values
sparse_scores = judge(rebuilt, test.values)
right = (exists == true_children).float().mean().item()
tokens = latent.mask.sum(1).float()
print(f"tokens: {tokens.mean():.0f} on average, {tokens.max():.0f} at most")
print("overlap {:.2f}, F-score {:.3f}, angle {:.0f}°".format(*sparse_scores))
print(f"children chosen rightly: {right:.1%}")
rows = [("unseen objects", shade(test.values[:7], 130, color=GREY)),
        ("rebuilt", shade(rebuilt[:7], 130, color=BLUE))]
show(make_sheet(rows), "rebuilt", "Seven unseen pieces of furniture, and the rebuilt versions")
```

Expected output:

```text
tokens: 153 on average, 264 at most
overlap 0.91, F-score 0.987, angle 14°
children chosen rightly: 98.6%
```

![Seven unseen pieces of furniture, and the rebuilt versions](expected/images/rebuilt.png)

## Before and after

The dense autoencoder of chapter 06 can also work with 64 cells per side. We give it the same time to learn, and compare.

```python
from flow3d.core.stages import build

changes = ["autoencoder.name=dense", "autoencoder.latent_tokens=512", "autoencoder.width=16"]
torch.manual_seed(0)
dense = build("autoencoder", "dense", load("configs/smoke.toml", changes))
start = time.perf_counter()
fit(dense, 5, 1e-3)
each = (time.perf_counter() - start) / 5
steps = max(20, int(used / each))
fit(dense, steps, settings.optim.lr)
with torch.no_grad():
    dense_scores = judge(dense.decode(dense.encode(test)).values, test.values)
print("model    steps   tokens   overlap   F-score   angle")
results = {"dense": (steps, 512, dense_scores)}
results["sparse"] = (len(losses), tokens.mean(), sparse_scores)
for name, (count, many, s) in results.items():
    print(f"{name:6} {count:7} {many:8.0f} {s[0]:9.2f} {s[1]:9.3f} {s[2]:6.0f}°")
```

Expected output:

```text
model    steps   tokens   overlap   F-score   angle
dense      888      512      0.91     0.995     15°
sparse     300      153      0.91     0.987     14°
```

In the same time, both models become about equally good. So on this small grid, the gain is not a better shape. The gain is a shorter code: the list says the same with less than a third of the tokens. And this gap grows. With 256 cells per side, the dense model would need 32,768 tokens for each object, and the list needs about 3,000.

The number of tokens matters most for what comes next. A flow model has to invent all of them, and its attention compares every pair. 512 tokens make 262,144 pairs, and 150 tokens make 22,500.

One price remains. The dense model always has the same 512 places. Here, the *places* differ from object to object. So somebody has to invent the places, too, before the tokens can be made. Chapter 14 does that.

## Fine bands for real objects

Real objects come from a data pack, as in chapter 03. It has grids with 64 cells per side, but no fine ones. So a small tool adds them, as one file with bricks for each object:

```bash
uv run python tools/packs/add_bands.py YOUR_PACK --grid 256
```

The tool stores every distance as a whole number from −127 to 127. That is exact to 1/30 of a cell. This shape source reads the files. Then `data.source = "bands"` is all that a settings file needs.

```python
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from flow3d.core.settings import SettingsError
from flow3d.core.stages import register
from flow3d.data.pack import PackShapes, complete
from flow3d.models.sparse.band import BRICK, BandField
from flow3d.models.sparse.tensor import Sparse


def save_band(path: Path, band: Sparse) -> None:
    """One object in one file: the places of its bricks, and distances as small whole numbers."""
    whole = (band.values * 127).round().to(torch.int8)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"cells": band.cells[:, 1:].to(torch.int16).contiguous(), "values": whole}, str(path))


@register("shape_source", "bands")
class BandPack(PackShapes):
    """The shapes of a data pack with fine bands from `tools/packs/add_bands.py`."""

    def items(self, split: str) -> BandField:
        """The bands of one split, with photos if the pack has them."""
        rows = [r["id"] for r in self.report["shapes"] if r["kept"] and r["split"] == split]
        folder = self.folder / f"bands-{self.grid}"
        if not rows or not all((folder / f"{name}.safetensors").exists() for name in rows):
            tool = f"python tools/packs/add_bands.py {self.folder} --grid {self.grid}"
            raise SettingsError(f"{folder} does not have all shapes. Make them with: {tool}")
        cells, values, views = [], [], []
        for i, name in enumerate(rows):
            part = load_file(str(folder / f"{name}.safetensors"))
            cells.append(torch.nn.functional.pad(part["cells"].long(), (1, 0), value=i))
            values.append(part["values"])
            whole = load_file(str(self.folder / f"shapes/{name}.safetensors"))
            views.append(complete(whole).get("views"))
        band = Sparse(torch.cat(cells), torch.cat(values), self.grid // BRICK, len(rows))
        return BandField(band, {} if views[0] is None else {"views": torch.stack(views)})
```

## Things without an inside

A distance field needs an inside. A sheet of paper has none, and neither has a curtain, a leaf or a lamp shade that is open at both ends. Such an **open surface** breaks our method in a quiet way. Let us see how, with a wavy sheet.

```python
from flow3d.core.conventions import Mesh, cell_centers


def wavy_sheet(count: int = 40) -> Mesh:
    """A square sheet with a wave. It has an edge all around, and no thickness."""
    line = torch.linspace(-0.45, 0.45, count)
    x, z = torch.meshgrid(line, line, indexing="ij")
    y = 0.12 * torch.sin(7 * x) + 0.06 * torch.cos(9 * z)
    vertices = torch.stack([x, y, z], dim=-1).reshape(-1, 3)
    i = (torch.arange(count - 1)[:, None] * count + torch.arange(count - 1)).flatten()
    square = torch.stack([i, i + 1, i + count, i + 1, i + count + 1, i + count], dim=1)
    return Mesh(vertices.numpy(), square.reshape(-1, 3).numpy())


sheet = wavy_sheet()
places = torch.as_tensor(sheet.vertices).float()
print("cells per side   cells inside, if the sheet is 0.02 thick   thickness in cells")
for size in (16, 32, 64, 128):
    centers = cell_centers(size).reshape(-1, 3)
    far = torch.cat([torch.cdist(part, places).amin(1) for part in centers.split(20000)])
    print(f"{size:14} {(far < 0.01).sum():42,} {0.02 * size:20.2f}")
```

Expected output:

```text
cells per side   cells inside, if the sheet is 0.02 thick   thickness in cells
            16                                         34                 0.32
            32                                        246                 0.64
            64                                      1,676                 1.28
           128                                     13,948                 2.56
```

There are two ways out, and neither is good:

- We measure distances without a sign. Then no value is negative, marching cubes finds no change of side, and the sheet is gone.
- We make the sheet a little thick, so that it gets an inside. Then a coarse grid misses it, because the inside falls between the cell centers. With 16 cells per side, hardly any cell notices the sheet. A thick sheet also has two surfaces now, so it needs twice as many triangles.

## The dual grid

There is another way to store a surface. We do not ask "how far away is it?" but "where does it cross the grid?". Look at the thin lines between neighboring grid corners. The surface crosses some of them. For each cell we store:

- one point, in the middle of all crossings around the cell,
- three flags, one for each line that starts at the lower corner of the cell: crossed or not, and in which direction.

To get a mesh back, we go through the flags. Every crossed line has four cells around it. We join their four points, and get one small square of the surface.

This is the **dual grid**. It does not ask what is inside. So it can store open sheets, and walls that are thinner than a cell. A [large open model](https://arxiv.org/abs/2512.14692) from 2025 stores its shapes in a richer version of it.

First we find the crossings. The triangle test comes from the renderer of chapter 02. There, it told us which pixels a triangle covers. Here, the "pixels" are the lines of the grid, seen from their end.

```python
import torch

from flow3d.core.conventions import Mesh
from flow3d.geometry.render import cover
from flow3d.models.sparse.tensor import Sparse


def crossings(mesh: Mesh, n: int) -> tuple[torch.Tensor, ...]:
    """Where triangles cross the lines of the grid: axis, cell, point and direction (1 or -1)."""
    corners = (torch.as_tensor(mesh.vertices[mesh.faces]).double() + 0.5) * n  # in cells
    corners = corners + torch.tensor([1.0, 1.7, 2.3]).double() * 1e-5  # no line may hit an edge
    found = []
    for axis in range(3):
        a, b = [i for i in range(3) if i != axis]
        flat = corners[..., [a, b]]
        # `cover` looks at the middle of pixels. Our lines run through whole numbers.
        face, row, column, weight = cover(flat + 0.5, n + 1)
        point = torch.zeros(len(face), 3, dtype=torch.double)
        point[:, a], point[:, b] = column.double(), row.double()
        point[:, axis] = (weight * corners[face][..., axis]).sum(-1)
        p, q, r = flat[face].unbind(1)
        turn = (q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0])
        side = turn.sign() * (-1 if axis == 1 else 1)  # x and z are in the other order for y
        found.append((torch.full((len(face),), axis), point.floor().long(), point, side))
    return tuple(torch.cat(part) for part in zip(*found, strict=True))
```

Now we collect them. Each crossing belongs to the four cells around its line. All of them use it for their point. The flag goes only to the cell whose lower corner starts the line.

```python
def around(axis: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """The four cells around each line, in a circle: (count, 4, 3)."""
    circle = torch.zeros(3, 4, 3, dtype=torch.long)
    for i in range(3):
        a, b = (i + 1) % 3, (i + 2) % 3
        circle[i, 1, a] = circle[i, 2, a] = circle[i, 2, b] = circle[i, 3, b] = -1
    return cell[:, None] + circle[axis]


def to_dual_grid(mesh: Mesh, n: int) -> Sparse:
    """Cells near the surface, each with 6 numbers: a point (0 to 1 inside the cell) and 3 flags."""
    axis, cell, point, side = crossings(mesh, n)
    owners = around(axis, cell).reshape(-1, 3)
    cells, row = owners.unique(dim=0, return_inverse=True)
    total = torch.zeros(len(cells), 3).double().index_add(0, row, point.repeat_interleave(4, 0))
    count = row.bincount()
    flags = torch.zeros(len(cells), 3, dtype=torch.double)
    flags[row[::4], axis] = side  # the first of the four is the cell that starts the line
    values = torch.cat([total / count[:, None] - cells, flags], dim=1).float()
    # A surface at the edge of the cube also touches cells just outside. So the list is wider.
    cells = torch.nn.functional.pad(cells + 1, (1, 0))
    return Sparse.of(cells, values, n + 3, 1)


def from_dual_grid(x: Sparse) -> Mesh:
    """One square, made of two triangles, for every line that is crossed."""
    n = x.size - 3
    points = (x.cells[:, 1:] - 1 + x.values[:, :3]) / n - 0.5
    row, axis = x.values[:, 3:].abs().gt(0.5).nonzero().unbind(1)
    four = around(axis, x.cells[row, 1:])
    corner = x.find(torch.nn.functional.pad(four, (1, 0)))
    whole = (corner < len(x)).all(dim=1)  # a network may forget a cell: skip that square
    corner, side = corner[whole], x.values[row, 3 + axis][whole]
    corner = torch.where(side[:, None] > 0, corner, corner.flip(1))
    faces = torch.cat([corner[:, [0, 1, 2]], corner[:, [0, 2, 3]]])
    return Mesh(points.numpy(), faces.numpy())
```

We send three objects through both methods, with only 16 cells per side: a closed shape, a thin board and the open sheet. The distance grid gets the best chance we can give it: exact distances, and the sheet is made 0.02 thick.

```python
from flow3d.core.conventions import l_shape_distance, l_shape_mesh
from flow3d.core.surface import grid_to_mesh
from flow3d.geometry.points import sample_surface
from flow3d.models.sparse.dual_grid import from_dual_grid, to_dual_grid

SMALL = 16
centers = cell_centers(SMALL).reshape(-1, 3)
board = Mesh(sheet.vertices * [1, 0, 1] + [0, 0.01, 0], sheet.faces)
draw = torch.Generator().manual_seed(0)


def thick(mesh: Mesh) -> torch.Tensor:
    """Distances to an open surface that was made 0.02 thick."""
    points = sample_surface(mesh, 40000, draw)[0]
    return torch.cat([torch.cdist(part, points).amin(1) for part in centers.split(1000)]) - 0.01


def share_found(result: Mesh, truth: Mesh) -> float:
    """The share of the true surface that is closer than 0.03 to the result."""
    if len(result.faces) == 0:
        return 0.0
    p, q = (sample_surface(m, 4000, draw)[0] for m in (result, truth))
    return (torch.cdist(q, p).amin(1) < 0.03).float().mean().item()


objects = {"closed L": (l_shape_mesh(), l_shape_distance(centers)),
           "flat board": (board, thick(board)), "wavy sheet": (sheet, thick(sheet))}
meshes, agree = {}, {}
print("share of the true surface that is found, and triangles")
print("object       distance grid   dual grid   triangles")
for name, (mesh, distances) in objects.items():
    by_distance = grid_to_mesh(distances.view(SMALL, SMALL, SMALL))
    by_dual = from_dual_grid(to_dual_grid(mesh, SMALL))
    meshes[name] = (mesh, by_distance, by_dual)
    agree[name] = [share_found(m, mesh) for m in (by_distance, by_dual)]
    size = f"{len(by_distance.faces):5} {len(by_dual.faces):5}"
    print(f"{name:12} {agree[name][0]:13.0%} {agree[name][1]:11.0%}   {size}")
```

Expected output:

```text
share of the true surface that is found, and triangles
object       distance grid   dual grid   triangles
closed L               96%         97%     656   736
flat board              0%        100%       0   450
wavy sheet             45%        100%     672   802
```

Let us look at them.

```python
import numpy as np

from flow3d.core.pictures import draw_mesh


def both_sides(mesh: Mesh) -> Mesh:
    """Our simple drawing hides triangles that look away. So we add each one a second time."""
    return Mesh(mesh.vertices, np.concatenate([mesh.faces, mesh.faces[:, ::-1]]))


rows = []
for k, title in enumerate(("true surface", "distance grid", "dual grid")):
    color = GREY if k == 0 else BLUE
    row = [np.asarray(draw_mesh(both_sides(m[k]), 220, color=color)) for m in meshes.values()]
    rows.append((title, np.stack(row)))
words = "Three objects: the true surface, and what two grids with 16 cells per side keep of it"
show(make_sheet(rows), "open", words)
```

![Three objects: the true surface, and what two grids with 16 cells per side keep of it](expected/images/open.png)

The closed shape works both ways. The board is gone from the distance grid, because its thin inside lies between two rows of cell centers. Of the wavy sheet, only crumbs are left. The dual grid finds all three.

So why do we stay with distances? Because they are easier to learn. A distance changes smoothly from cell to cell, and a small error moves the surface only a little. A flag is a yes or a no. One wrong flag tears a hole into the surface. And a closed surface is what a 3D printer or a physics engine needs.

| | Distance band | Dual grid |
|---|---|---|
| Closed objects | Yes | Yes |
| Open sheets, thin walls | No | Yes |
| Watertight result | Always | Only if all flags are right |
| A small error in the network | Moves the surface a little | May make a hole |
| We use it for | The whole course | Your own project, if you need clothes or plants |

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| Whole blocks are missing from the surface | Pruning drops bricks that should exist | Give the existence loss more weight, or keep a child already at a lower score |
| Blocks of the inside turn into empty space | The outer layer of a brick has wrong signs | Train longer, and check `fill` alone on true bands |
| The training loss is fine, but results are bad | Training uses the true children, and decoding uses the guess | Always test with `decode`, never with the training loss |
| Thin legs disappear before training starts | They are thinner than a cell | Use more cells per side |
| The surface [looks like stairs](../../gallery/README.md#stair_steps) | The bricks hold only inside or outside, or the distances were cut off too early | Keep at least one full cell of distances on both sides |
| Blocks that [do not fit together](../../labs/lab4_detail_and_materials/README.md) | The place inside a block is measured from its corner, not its center | Test both directions with a round trip |
| Fuzzy steps at the borders of bricks | The bricks cannot see each other | Keep convolutions on the fine level |

## Going bigger

| | This chapter | Baseline | Pro size |
|---|---|---|---|
| Grid | 64 cells per side | 256 | 512 |
| One token stands for | 8 × 8 × 8 cells | 8 × 8 × 8 cells | 16 × 16 × 16 cells |
| Tokens for each object | About 150 | About 3,000 | About 3,000 |
| Weights | 1 million | 30 million | 100 million or more |
| Target | See above | F-score of 0.95 at 2% | F-score of 0.95 at 1% |

The settings for the baseline are in [configs/full.toml](configs/full.toml). Nobody has run them yet, so its numbers are plans.

## Recap

- A narrow band keeps distances near the surface, and the sign of everything else follows from it.
- One token can stand for 512 cells, because surfaces are simple when you look closely.
- The decoder guesses which children exist and drops the others. This is pruning.
- Train with the true children, but always test with the guessed ones.
- Distances need an inside. For open sheets, store crossings in a dual grid.

## Quiz

Answer first, then open the explanation.

**Question 1.** The band keeps only bricks near the surface. How do we know whether a far brick is inside or outside?

- A. The band stores one number for every far brick
- B. The kept bricks show the side at their border, and it spreads from brick to brick
- C. We measure the distance again when we need it

<details><summary>Show the answer</summary>

- A is wrong. Then the list would be as long as the cube.
- B is right. Between two kept bricks, the side cannot change without crossing a surface.
- C is wrong. The original object is not there anymore after decoding.

Read again: [Back to a full grid](#back-to-a-full-grid).

</details>

**Question 2.** Why can three or four numbers describe many bricks well?

- A. Because most surfaces are nearly flat inside a small brick
- B. Because the network remembers all training objects
- C. Because most distances are zero

<details><summary>Show the answer</summary>

- A is right. Near a flat surface, an average and one slope for each direction say it all.
- B is wrong. It also works on objects that it has never seen.
- C is wrong. Only cells right on the surface have a distance near zero.

Read again: [From a brick to a few numbers](#from-a-brick-to-a-few-numbers).

</details>

**Question 3.** In training, the decoder gets the true children. What happens after training?

- A. It gets them from the encoder
- B. It keeps all 8 children of every token
- C. It keeps the children that it believes in, and drops the others

<details><summary>Show the answer</summary>

- A is wrong. The encoder passes on only tokens and their cells.
- B is wrong. Then the fine level would be several times longer, and mostly air.
- C is right. This is pruning. So always test the model with its own guesses.

Read again: [The decoder decides what exists](#the-decoder-decides-what-exists).

</details>

**Question 4.** On our small grid, the dense model rebuilds about as well as the sparse one. Why use the sparse one?

- A. It trains with fewer steps in every case
- B. It needs fewer tokens, and the difference grows with a finer grid
- C. It does not need a loss

<details><summary>Show the answer</summary>

- A is wrong. The number of steps is not the point. We gave both the same time.
- B is right. At 256 cells per side, it is about 3,000 tokens against 32,768.
- C is wrong. It even has three parts in its loss.

Read again: [Before and after](#before-and-after).

</details>

**Question 5.** You want to store a curtain. Which form fits?

- A. A distance grid without signs, read with marching cubes
- B. A distance grid with 16 cells per side, and a thickness of 0.02
- C. A dual grid

<details><summary>Show the answer</summary>

- A is wrong. Marching cubes looks for a change of sign, and there is none.
- B is wrong. The curtain is then thinner than half a cell, so most of it falls between the cell centers.
- C is right. It stores where the surface crosses the grid, and needs no inside.

Read again: [The dual grid](#the-dual-grid).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch13.e1 | warm-up | Squeeze a tiny brick by hand |
| ch13.e2 | warm-up | Find the side of a missing brick |
| ch13.e3 | core | Keep more children than the guess allows |
| ch13.e4 | core | Find out how thin a sheet may be |
| ch13.e5 | stretch | Count the holes that wrong flags make |

## Further reading

- [Native and Compact Structured Latents for 3D Generation](https://arxiv.org/abs/2512.14692): an open model that stores open surfaces and materials in sparse cells.
- [Dual Contouring of Hermite Data](https://www.cs.rice.edu/~jwarren/papers/dualcontour.pdf): the classic paper behind the dual grid.
- [SparseFlex](https://arxiv.org/abs/2503.21732): another way to open surfaces, with cells only where they are needed.

**Next:** chapter 14 invents the places first and the tokens second.
