<!-- GENERATED from main.py: edit main.py, not this file -->
# Working Only Where the Surface Is

*Last verified: 2026-12-25.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch12_sparse_voxels/main.ipynb), or on your own computer.

**In one sentence:** We keep only the small cubes that touch the surface of a shape, and teach convolution and attention to work on this short list.

**Everyday analogy:** A map of a country shows every road, but a postman's list holds only the houses on the route. The list is short, and each line says where the house stands. To find the house next door, the postman looks it up in the list.

## What you will build

A small toolbox for **sparse** data, which means data that is mostly empty. It stores cells in a list, finds neighbors, and runs the usual operations: convolution, making coarser, making finer, and attention. Every tool gives the same numbers as its slow and simple version. Chapters 13 to 15 are built from these tools.

![A cube with a few full cells becomes a short list, and the operations work on the list](images/overview.svg)

## At a glance

After this chapter you can:

- Store a mostly empty cube as a short, sorted list
- Find the neighbors of a cell without falling off the grid
- Run convolution, scaling and attention on the list
- Test every sparse tool against its simple dense version
- Predict the memory of a sparse model from the area of a surface

| | |
|---|---|
| Read first | chapter 02, chapter 05, chapter 06, chapter 08, chapter 10 |
| Reading time | about 45 minutes |
| Computing time | about 1 minute on a laptop without a GPU |
| In Google Colab | up to 5 minutes, measured with a T4 |
| With the exercises | about 3 hours, or 4 hours with the full-size work on a graphics card (estimate) |
| Memory and disk | 3 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (optional) |

## Most of the cube is air

Chapter 09 left the grid, and also lost the places. [Some large models](https://arxiv.org/abs/2412.01506) go another way. They keep the grid, and throw away the empty part.

How much is empty? We take toy furniture and cut the cube into cells. An **active cell** is one that the surface runs through.

```python
import torch

from flow3d.core.show import show
from flow3d.simple.toy_furniture import furniture_grids, random_furniture

toys = random_furniture(24, seed=0)


def touched(grids: torch.Tensor) -> torch.Tensor:
    """True for cells whose center is less than one cell away from the surface."""
    return grids.abs() < 1 / grids.shape[-1]


print("cells per side      all cells    active   share")
active = {}
for n in (16, 32, 64, 128):
    some = toys[slice(0, 24 if n < 128 else 6)]  # fewer objects are enough for the finest grid
    active[n] = touched(furniture_grids(some, n)).sum().item() / len(some)
    print(f"{n:14} {n**3:14,} {active[n]:9,.0f} {active[n] / n**3:7.1%}")
```

Expected output:

```text
cells per side      all cells    active   share
            16          4,096       989   24.1%
            32         32,768     4,566   13.9%
            64        262,144    19,004    7.2%
           128      2,097,152    72,516    3.5%
```

Look at two neighboring lines. Twice as many cells per side make eight times as many cells. But the active ones grow only about four times, because a surface is flat. It has two directions, not three.

So the share of active cells halves with each step. At 256 cells per side, about 98 of 100 cells are empty. An ordinary network would still work through all of them.

## A list instead of a cube

We store two tables with one row for each active cell:

- `cells` says where it is: number of the object, then x, y and z.
- `values` says what it holds: a few numbers, which we call channels.

One rule makes everything later easy: **the list is always sorted, and no cell appears twice.** Sorted lists can be searched quickly.

To sort, each cell gets one number, its key. We count through the cube as through the pages of a book: key = x · width · width + y · width + z.

### Work it out on paper

We use a flat grid of 4 × 4 cells, so there is no z. Four cells are active: (0, 3), (1, 0), (1, 1) and (3, 2). With a width of 4, their keys are 4x + y:

| Cell | (0, 3) | (1, 0) | (1, 1) | (3, 2) |
|---|---|---|---|---|
| Key | 3 | 4 | 5 | 14 |

Which neighbors does (1, 0) have? The neighbor (1, 1) has the key 5, and 5 is in the list. The neighbor (2, 0) has the key 8, which is missing. Good.

Now the trap. The neighbor below is (1, −1), and its key is 4 · 1 − 1 = 3. That is in the list, but it belongs to (0, 3), on the other side of the grid. The step has left the grid and entered the row before.

The cure is an empty border around the grid. The width becomes 6, and every place moves by one: key = 6(x + 1) + (y + 1). Now (0, 3) gets 10, (1, 0) gets 13, and (1, −1) gets 12. Nobody has 12, so the answer is right: no neighbor.

```python
places = torch.tensor([[0, 3], [1, 0], [1, 1], [3, 2]])


def flat_keys(places: torch.Tensor, width: int, border: int) -> list[int]:
    """One number for each place on a flat grid."""
    return ((places[:, 0] + border) * width + places[:, 1] + border).tolist()


below = torch.tensor([[1, -1]])
for width, border in ((4, 0), (6, 1)):
    keys, wanted = flat_keys(places, width, border), flat_keys(below, width, border)[0]
    print(f"width {width}: keys {keys}. The cell below (1, 0) has {wanted}: {wanted in keys}")
```

Expected output:

```text
width 4: keys [3, 4, 5, 14]. The cell below (1, 0) has 3: True
width 6: keys [10, 13, 14, 27]. The cell below (1, 0) has 12: False
```

In 3D it works the same way, with one more digit for z and one for the object. A whole batch then fits into one list, and cells of different objects can never be neighbors.

```python
from dataclasses import dataclass, replace

import torch


def keys_of(cells: torch.Tensor, size: int) -> torch.Tensor:
    """One number for each cell (object, x, y, z). An empty border keeps the rows apart."""
    wide = size + 2
    b, x, y, z = cells.unbind(-1)
    return ((b * wide + x + 1) * wide + y + 1) * wide + z + 1
```

The class holds the list. `find` is its most important method: it looks many cells up at once.

```python
@dataclass
class Sparse:
    """Cells with content, for a batch of objects. Sorted, and without duplicates."""

    cells: torch.Tensor  # (count, 4) whole numbers: object, x, y, z
    values: torch.Tensor  # (count, channels)
    size: int  # cells per side of the cube
    batch: int  # number of objects

    def __post_init__(self):
        self.keys = keys_of(self.cells, self.size).contiguous()
        if not (self.keys[1:] > self.keys[:-1]).all():
            raise ValueError("cells must be sorted and must not repeat: use Sparse.of")

    @classmethod
    def of(cls, cells: torch.Tensor, values: torch.Tensor, size: int, batch: int) -> "Sparse":
        """Sort cells that come in any order."""
        order = keys_of(cells, size).argsort()
        return cls(cells[order], values[order], size, batch)

    def put(self, values: torch.Tensor) -> "Sparse":
        """The same cells with new values."""
        return replace(self, values=values)

    def find(self, cells: torch.Tensor) -> torch.Tensor:
        """The row of each wanted cell. Missing cells get the number `len(self)`."""
        wanted = keys_of(cells, self.size).contiguous()
        row = torch.searchsorted(self.keys, wanted).clamp(max=len(self) - 1)
        return torch.where(self.keys[row] == wanted, row, len(self))

    def counts(self) -> torch.Tensor:
        """How many cells each object has."""
        return torch.bincount(self.cells[:, 0], minlength=self.batch)

    def __len__(self) -> int:
        return len(self.cells)
```

`find` is the postman. `torch.searchsorted` opens the list in the middle, asks "before or after?", and repeats that with the right half. A list of one million cells needs only 20 such questions.

A missing cell gets the number after the last row. That looks odd, but it is handy: we will add one row of zeros at the end, and all missing cells point to it.

Two helpers move data between the cube and the list.

```python
def from_dense(cube: torch.Tensor, keep: torch.Tensor) -> Sparse:
    """Take the cells of a cube (batch, channels, n, n, n) where `keep` (batch, n, n, n) is True."""
    values = cube.movedim(1, -1)[keep]  # True cells are read in order, so the list is sorted
    return Sparse(keep.nonzero(), values, cube.shape[-1], len(cube))


def to_dense(x: Sparse, empty: float = 0.0) -> torch.Tensor:
    """The cube (batch, channels, n, n, n) again. Missing cells get the value `empty`."""
    cube = x.values.new_full((x.batch, *(x.size,) * 3, x.values.shape[-1]), empty)
    cube[tuple(x.cells.T)] = x.values
    return cube.movedim(-1, 1)
```

We test it with our toys: to the list, and back to the cube.

```python
grids = furniture_grids(toys, 32)
keep = touched(grids)
x = from_dense(grids[:, None], keep)
print(f"{len(toys)} objects with {len(x):,} cells, {x.counts().tolist()[:6]} ... in each")
print("first rows:", x.cells[:3].tolist())
back = to_dense(x)[:, 0]
print("the same after a round trip:", torch.equal(back[keep], grids[keep]))
```

Expected output:

```text
24 objects with 109,576 cells, [6818, 3704, 3744, 4962, 5280, 1644] ... in each
first rows: [[0, 2, 8, 0], [0, 2, 8, 1], [0, 2, 8, 2]]
the same after a round trip: True
```

## Convolution on a list

A convolution updates each cell with a weighted sum of its neighborhood. With a neighborhood of 3 × 3 × 3 cells, that makes 27 places. Every place has its own weights, and these are the same everywhere in the cube.

On a list we need only one more thing: which rows are my 27 neighbors? We ask `find` once and keep the answer. All layers that work on the same cells can share it.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.models.sparse.tensor import Sparse

AROUND = torch.cartesian_prod(*[torch.arange(-1, 2)] * 3)  # the 27 steps, from (-1,-1,-1) on


def neighbors(x: Sparse, steps: torch.Tensor = AROUND) -> torch.Tensor:
    """For each cell, the rows of its neighbors: (count, steps). len(x) means "not there"."""
    move = F.pad(steps.to(x.cells.device), (1, 0))  # a step never changes the object
    return x.find(x.cells[:, None] + move)


class SparseConv(nn.Module):
    """A 3 x 3 x 3 convolution that visits only the cells in the list."""

    def __init__(self, channels: int, out: int):
        super().__init__()
        # Same start as nn.Conv3d. Same order as FlexGEMM: out, x, y, z, in.
        start = torch.empty(out, channels, 27)
        nn.init.kaiming_uniform_(start, a=5**0.5)
        self.weight = nn.Parameter(start.transpose(1, 2).reshape(out, 3, 3, 3, channels))
        self.bias = nn.Parameter(torch.zeros(out))

    def forward(self, x: Sparse, near: torch.Tensor | None = None) -> Sparse:
        """near: the answer of `neighbors(x)`, when several layers share it."""
        near = neighbors(x) if near is None else near
        padded = F.pad(x.values, (0, 0, 0, 1))  # one row of zeros for all missing cells
        weight = self.weight.flatten(1, 3)
        out = sum(padded[near[:, k]] @ weight[:, k].T for k in range(27))
        return x.put(out + self.bias)
```

Is it right? An ordinary convolution can tell us. We give it the cube, with zeros in the empty cells, and the same weights. At the active cells, both must agree.

```python
def as_dense(layer: SparseConv) -> torch.nn.Conv3d:
    """An ordinary convolution with the same weights."""
    out, *_, channels = layer.weight.shape
    dense = torch.nn.Conv3d(channels, out, 3, padding=1)
    dense.weight.data, dense.bias.data = layer.weight.data.movedim(-1, 1), layer.bias.data
    return dense


torch.manual_seed(0)
x = x.put(torch.randn(len(x), 8))
layer = SparseConv(8, 8)
with torch.no_grad():
    ours, theirs = layer(x), as_dense(layer)(to_dense(x))
gap = (ours.values - theirs.movedim(1, -1)[keep]).abs().max().item()
print(f"largest difference at active cells: {gap:.1e}")
print(f"the dense result also has numbers in {(theirs.abs().sum(1) > 1e-6).sum():,} cells")
print(f"our list still has {len(ours):,} cells")
```

Expected output:

```text
largest difference at active cells: 1.4e-06
the dense result also has numbers in 197,648 cells
our list still has 109,576 cells
```

The numbers agree. But look at the last two lines. The ordinary convolution has spread into empty cells next to the surface. Ours has not: cells that were empty stay empty.

That is a choice, and its name is **submanifold convolution**. If the list grew with every layer, it would soon fill the cube, and all savings would be gone.

## Coarser and finer

Networks look at shapes at several scales. To go coarser, 2 × 2 × 2 cells become one parent. A parent exists when at least one of its eight children does. It gets the average of the children that exist.

To go finer, a parent hands its values to its children. But which children should exist? The list cannot know that. Somebody must say it: the original list, or a network that has learned it. Chapter 13 trains such a network.

```python
CORNERS = torch.cartesian_prod(*[torch.arange(2)] * 3)  # the 8 children inside a parent


def down(x: Sparse) -> Sparse:
    """Join 2 x 2 x 2 cells into one. Its values are the average of the cells that exist."""
    halved = torch.cat([x.cells[:, :1], x.cells[:, 1:] // 2], dim=1)
    parents, owner, count = halved.unique(dim=0, return_inverse=True, return_counts=True)
    total = x.values.new_zeros(len(parents), x.values.shape[-1]).index_add(0, owner, x.values)
    return Sparse(parents, total / count[:, None], x.size // 2, x.batch)


def up(x: Sparse, keep: torch.Tensor) -> Sparse:
    """Split each cell into its 8 children. keep: (count, 8), True for children that exist."""
    corners = CORNERS.to(x.cells.device)
    places = 2 * x.cells[:, None, 1:] + corners
    owners = x.cells[:, None, :1].expand(-1, 8, -1)
    values = x.values[:, None].expand(-1, 8, -1)
    return Sparse.of(torch.cat([owners, places], -1)[keep], values[keep], 2 * x.size, x.batch)


def children(coarse: Sparse, fine: Sparse) -> torch.Tensor:
    """Which children of `coarse` exist in `fine`: the `keep` for `up`, (count, 8)."""
    corners = CORNERS.to(coarse.cells.device)
    places = 2 * coarse.cells[:, None, 1:] + corners
    owners = coarse.cells[:, None, :1].expand(-1, 8, -1)
    return fine.find(torch.cat([owners, places], dim=-1)) < len(fine)
```

`unique` sorts the parents and removes duplicates in one step. So the rule of the list still holds.

Here is one toy at three scales. The finer pictures come from the coarser ones, with the original list as a guide.

```python
from flow3d.core.pictures import BLUE, GREY, make_sheet, shade


def blocks(x: Sparse, count: int, fine: int = 64) -> torch.Tensor:
    """The cells of the first objects as solid blocks, to look at: distance grids."""
    full = to_dense(x.put(torch.ones(len(x), 1)))[:count, 0] > 0
    solid = full
    for axis in (1, 2, 3):
        solid = solid.repeat_interleave(fine // x.size, axis)
    return torch.where(solid, -0.5, 0.5) / fine


half = down(x)
quarter = down(half)
again = up(quarter, children(quarter, half))
print(f"cells: {len(x):,} -> {len(half):,} -> {len(quarter):,}")
print("the finer list came back:", torch.equal(again.cells, half.cells))
rows = [("the shapes", shade(grids[:6], 110, color=GREY))]
for name, level in (("32 cells per side", x), ("16 cells", half), ("8 cells", quarter)):
    rows.append((name, shade(blocks(level, 6), 110, color=BLUE)))
show(make_sheet(rows), "scales", "Six toys, and their active cells at three scales")
```

Expected output:

```text
cells: 109,576 -> 19,346 -> 3,630
the finer list came back: True
```

![Six toys, and their active cells at three scales](expected/images/scales.png)

## Attention on a list

A convolution sees only its direct neighbors. A signal needs many layers to travel from one chair leg to another. And it cannot jump: where cells are missing, there is no road.

Attention has no such limit. Every token can look at every other token of the same object. Our list has the tokens already: each cell is one.

There is one small problem. Objects have different numbers of cells, and a tensor needs equal rows. So we fill short rows up with zeros, and a mask tells attention to ignore them. We built this kind of attention in chapter 10.

```python
import torch
import torch.nn as nn

from flow3d.models.sparse.tensor import Sparse
from flow3d.nn.set_transformer import SetAttention


def to_rows(x: Sparse) -> tuple[torch.Tensor, torch.Tensor]:
    """One row for each object: values (batch, longest, channels), and a mask of real cells."""
    count = x.counts()
    real = torch.arange(int(count.max()), device=count.device) < count[:, None]
    rows = x.values.new_zeros(*real.shape, x.values.shape[-1])
    rows[real] = x.values  # True places are filled in order, and the list is sorted by object
    return rows, real


def from_rows(rows: torch.Tensor, real: torch.Tensor, like: Sparse) -> Sparse:
    """Back to one long list with the cells of `like`."""
    return like.put(rows[real])


class SparseAttention(nn.Module):
    """Every cell looks at all cells of its own object."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.look = SetAttention(width, heads)

    def forward(self, x: Sparse) -> Sparse:
        """The same cells with new values."""
        rows, real = to_rows(x)
        return from_rows(self.look(rows, real=real), real, x)
```

Again we test against a simple version: each object alone, without any filling.

```python
torch.manual_seed(0)
attention, small = SparseAttention(8, 2), quarter
with torch.no_grad():
    together = attention(small)
    alone = [attention.look(small.values[small.cells[:, 0] == b][None])[0] for b in range(24)]
gap = (together.values - torch.cat(alone)).abs().max().item()
rows, real = to_rows(small)
print(f"largest difference: {gap:.1e}")
print(f"rows of {rows.shape[1]} tokens, {1 - real.float().mean():.0%} of them are filling")
```

Expected output:

```text
largest difference: 8.9e-08
rows of 320 tokens, 53% of them are filling
```

The filling costs time and gives nothing. The buckets from chapter 08 help: they put objects of similar size into one batch.

Attention also has a price of its own. 700 tokens mean 490,000 pairs, and 7,000 tokens mean 49 million. So nobody runs it on the finest cells. The usual plan is this: convolution where cells are fine and many, attention where they are coarse and few.

## What does it save?

Now we measure. The same convolution with 32 channels runs on one toy, once on the cube and once on the list. We count the numbers that it has to keep in memory, and take the time.

```python
import time


def seconds(work, tries: int = 5) -> float:
    """The fastest of several runs, because other programs can only slow us down."""
    best = float("inf")
    for _ in range(tries):
        start = time.perf_counter()
        work()
        best = min(best, time.perf_counter() - start)
    return best


torch.manual_seed(0)
layer = SparseConv(32, 32)
dense_layer = as_dense(layer)
print("cells per side   memory: cube     list      time: cube     list")
cost = {}
with torch.no_grad():
    for n in (32, 64, 128):
        chair = furniture_grids(toys[0], n)
        some = from_dense(chair[:, None], touched(chair))
        some = some.put(torch.randn(len(some), 32))
        cube = to_dense(some)
        near = neighbors(some)
        # 4 bytes for each number, and 8 for each neighbor row.
        short = 2 * some.values.numel() * 4 + near.numel() * 8
        memory = [2 * cube.numel() * 4 / 1e6, short / 1e6]
        times = [seconds(lambda: dense_layer(cube)), seconds(lambda: layer(some, near))]
        cost[n] = (*memory, *times)
        print(f"{n:14} {memory[0]:9.1f} MB {memory[1]:5.1f} MB", end=" ")
        print(f"{times[0] * 1e3:10.1f} ms {times[1] * 1e3:5.1f} ms")
```

Expected output:

```text
cells per side   memory: cube     list      time: cube     list
            32       8.4 MB   3.2 MB        4.2 ms   3.5 ms
            64      67.1 MB  12.8 MB       34.5 ms   7.8 ms
           128     536.9 MB  51.5 MB     1755.4 ms  25.3 ms
```

On the coarse grid the list saves little, and it is not even faster. Looking up neighbors has its price. With each step the gap grows, because the cube grows by eight and the list by four.

Do not expect such factors for the time on every computer. Ordinary convolutions are among the best-tuned programs in the world, and graphics cards love regular cubes. Our loop over 27 neighbors is made for reading, not for speed.

For big runs there is a fast version of the same operation, [FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM). It has an open license and needs an NVIDIA card. Our weights have the same order as theirs, so you can swap it in. One of our tests compares the two when FlexGEMM is installed.

## Predict before you run

You can now guess the memory of a sparse model without running it. One layer of cells covers an area of 1/n² for each cell. So a surface with area A touches about A · n² cells. Our rule keeps cells on both sides of the surface, up to one cell away, so it finds about twice as many.

```python
from flow3d.core.surface import grid_to_mesh


def surface_area(mesh) -> float:
    """The area of all triangles together."""
    a, b, c = torch.as_tensor(mesh.vertices[mesh.faces]).unbind(1)
    return torch.linalg.cross(b - a, c - a).norm(dim=-1).sum().item() / 2


print("object       area   guess at 64   counted")
errors = []
for i in range(6):
    fine = furniture_grids(toys[i], 64)
    area = surface_area(grid_to_mesh(fine[0]))
    guess, counted = 2 * area * 64**2, touched(fine).sum().item()
    errors.append(guess / counted)
    print(f"{toys[i].names()[0]:8} {area:8.2f} {guess:13,.0f} {counted:9,}")
```

Expected output:

```text
object       area   guess at 64   counted
bed          2.91        23,810    27,168
sofa         1.97        16,152    15,586
stool        2.09        17,097    16,896
bed          2.11        17,279    19,926
bed          2.33        19,121    21,280
lamp         0.93         7,589     7,072
```

The guess misses by some percent, because cells at an edge or inside a thin board belong to two sides at once. For planning, this is good enough. In the exercises, you turn it into gigabytes.

## The script

`script.py` prints the memory table for your own settings.

```python
import argparse

from flow3d.models.sparse.ops import neighbors
from flow3d.models.sparse.tensor import from_dense
from flow3d.simple.toy_furniture import furniture_grids, random_furniture


def main(argv: list[str] | None = None) -> dict[int, float]:
    """Compare the memory of cubes and lists. Returns how many times smaller the list is."""
    parser = argparse.ArgumentParser(description="Memory of a cube and of a list of active cells")
    parser.add_argument("--grids", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--objects", type=int, default=4)
    args = parser.parse_args(argv)
    toys, saved = random_furniture(args.objects, 0), {}
    for n in args.grids:
        grids = furniture_grids(toys, n)
        x = from_dense(grids[:, None], grids.abs() < 1 / n)
        cube = 4 * args.channels * args.objects * n**3
        short = 4 * args.channels * len(x) + 8 * neighbors(x).numel()
        saved[n] = cube / short
        print(f"{n} cells per side: {cube / 1e6:.1f} MB against {short / 1e6:.1f} MB", end=", ")
        print(f"{saved[n]:.1f} times less")
    return saved
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| Cells at the edge react to the opposite side of the cube | A step has left the grid and entered the next row | Add an empty border before you number the cells |
| `find` misses cells that are there | The list is not sorted | Build it with `Sparse.of`, and never change `cells` afterwards |
| Memory grows from layer to layer | The convolution also writes into empty neighbors | Keep the list of cells fixed |
| Two parts of an object do not fit together | A convolution cannot cross empty space | Add attention on the coarse cells |
| A batch needs far more memory than its cells explain | One very large object, so all rows are filled up | Group objects by size, as in chapter 08 |

## Going bigger

| | This chapter | Baseline | Pro size |
|---|---|---|---|
| Finest grid | 128 cells per side | 256 | 512 to 1,536 |
| Cells that hold tokens | 8 to 16 per side | 32 per side, about 3,000 tokens | 64 per side, about 10,000 tokens |
| Convolution | Our loop | Our loop, compiled | FlexGEMM |
| Attention | On the coarsest cells | The same | The same, or inside windows |

## Recap

- A surface touches few cells, and their share halves each time the grid gets twice as fine.
- Store active cells in a sorted list without duplicates, and find neighbors by their keys.
- An empty border keeps a step from landing on the wrong side of the cube.
- Convolution, coarser, finer and attention all work on the list, with the same numbers as on the cube.
- Convolution cannot cross empty space, so coarse cells need attention.

## Quiz

Answer first, then open the explanation.

**Question 1.** You go from 128 to 256 cells per side. How does the number of active cells change?

- A. It doubles
- B. It grows about four times
- C. It grows about eight times

<details><summary>Show the answer</summary>

- A is wrong. Each piece of surface is covered by twice as many cells in both of its directions.
- B is right. A surface has two directions, and 2 × 2 is 4.
- C is wrong. All cells together grow eight times. The active ones follow the surface.

Read again: [Most of the cube is air](#most-of-the-cube-is-air).

</details>

**Question 2.** Why does the grid get an empty border before the cells are numbered?

- A. So that a step over the edge finds nothing instead of a cell on the other side
- B. So that the convolution has room to grow
- C. So that the keys become smaller

<details><summary>Show the answer</summary>

- A is right. Without the border, the number after the end of a row is the start of the next row.
- B is wrong. Our convolution never adds cells.
- C is wrong. They become a little larger, which does not matter.

Read again: [A list instead of a cube](#a-list-instead-of-a-cube).

</details>

**Question 3.** An ordinary convolution fills cells next to the surface. Why does ours leave them empty?

- A. Because these cells would always get the value zero
- B. Because the layer cannot compute them
- C. Because the list would grow with every layer until it fills the cube

<details><summary>Show the answer</summary>

- A is wrong. The ordinary convolution shows that they get other values.
- B is wrong. It could: we would only have to add these cells to the list.
- C is right. After ten layers, cells up to ten steps from the surface would be active.

Read again: [Convolution on a list](#convolution-on-a-list).

</details>

**Question 4.** You make a list finer with `up`. Where does it learn which children exist?

- A. From the values of the parents
- B. From somebody outside, such as the original list or a trained network
- C. All eight children always exist

<details><summary>Show the answer</summary>

- A is wrong. The values are only copied. `up` does not read them.
- B is right. A parent says only that something is there. It does not say in which corner.
- C is wrong. Then the list would grow by eight with each step, just like the cube.

Read again: [Coarser and finer](#coarser-and-finer).

</details>

**Question 5.** The seat and the lamp shade of an object are separate islands of cells. Which tool can carry a message between them?

- A. Attention
- B. A stack of ten convolutions
- C. `find`

<details><summary>Show the answer</summary>

- A is right. Every cell looks at every other cell of the object, whatever lies between them.
- B is wrong. Each convolution moves the message by one cell, and it needs cells to stand on.
- C is wrong. It finds a cell by its place, but it mixes nothing.

Read again: [Attention on a list](#attention-on-a-list).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch12.e1 | warm-up | Find a neighbor by its key |
| ch12.e2 | warm-up | Follow a convolution on three cells |
| ch12.e3 | core | Predict memory from the area of a surface |
| ch12.e4 | core | Join two lists into one batch |
| ch12.e5 | stretch | Attention inside small windows |

## Further reading

- [Submanifold Sparse Convolutional Networks](https://arxiv.org/abs/1711.10275): the paper that kept the list from growing.
- [Structured 3D Latents for Scalable and Versatile 3D Generation](https://arxiv.org/abs/2412.01506): a large open model that generates active cells first, and their content second.
- [FlexGEMM](https://jeffreyxiang.github.io/en/blogs/flexgemm): how sparse convolution becomes fast on a graphics card.

**Next:** chapter 13 uses this toolbox to squeeze fine shapes into few tokens.
