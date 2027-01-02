<!-- GENERATED from main.py: edit main.py, not this file -->
# Attention and the Diffusion Transformer

*Last verified: 2026-12-25.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch05_transformer/main.ipynb), or on your own computer.

**In one sentence:** Attention lets every piece of a shape look at every other piece, and a stack of such layers makes a strong generator.

**Everyday analogy:** Twenty friends build a chair, and each one makes one part. If nobody talks, the legs will not match. Attention is the moment when everybody may ask the others: "What are you making?"

## What you will build

A generator that makes the shape you ask for: a sphere, a box, a cylinder, a ring or a capsule. Its network is the same kind that large 3D models use. Only the size differs.

![Noisy tokens, a time and a label go through a stack of blocks, and clean tokens come out](images/overview.svg)

## At a glance

After this chapter you can:

- Compute attention for three tokens by hand
- Say when tokens need positions, and when they must not have any
- Feed time and labels into a transformer
- Choose between predicting the velocity and predicting the clean shape

| | |
|---|---|
| Read first | chapter 01, chapter 04 |
| Reading time | about 50 minutes |
| Computing time | about 5 minutes on a laptop without a GPU |
| In Google Colab | 22 minutes, measured with a T4 |
| With the exercises | about 3.5 hours (estimate) |
| Memory and disk | 2 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (optional) |

## Shapes as tokens

A transformer reads a list of small pieces. Each piece is a **token**: one row of numbers. Our shapes are grids with 16 cells per side. We cut each grid into cubes with 4 cells per side. That gives 4 · 4 · 4 = 64 tokens, and each holds 4 · 4 · 4 = 64 distances.

So a batch of shapes becomes a tensor with the shape `(batch, 64, 64)`. The first 64 counts the tokens, and the second counts the numbers in each token.

## Attention

Each token sends out three things:

- a **query**: "What am I looking for?"
- a **key**: "What do I have?"
- a **value**: "What do I tell you if you are interested?"

A token compares its query with all keys. Where they match well, it listens more. This mixing step is called **attention**.

### Work it out on paper

One token asks, and three tokens answer. Every query and key has 4 numbers.

| | Key | Value |
|---|---|---|
| Token 1 | (1, 0, 0, 0) | 10 |
| Token 2 | (0, 1, 0, 0) | 20 |
| Token 3 | (1, 0, 1, 0) | 30 |

The query is (2, 0, 0, 0).

1. **Compare.** Multiply number by number and add: 2, 0 and 2.
2. **Scale.** Divide by the square root of the length, √4 = 2. This gives 1, 0 and 1.
3. **Turn into shares.** Take e to the power of each: 2.72, 1 and 2.72. The sum is 6.44. Divide: 0.42, 0.16 and 0.42. This step is called **softmax**.
4. **Mix.** 0.42 · 10 + 0.16 · 20 + 0.42 · 30 = 20.

As one formula:

$$answer = softmax\left(\frac{Q K^T}{\sqrt{d}}\right) V$$

Here $Q$ holds the queries, $K$ the keys and $V$ the values. $d$ is the length of a key, and $K^T$ is $K$ with rows and columns swapped.

Why do we scale? Long keys give large sums. Then the softmax would give nearly everything to one token, and the slopes for training would vanish.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple:
    """Mix the values v by how well each query matches each key. Also returns the shares."""
    match = q @ k.transpose(-1, -2) / math.sqrt(k.shape[-1])
    shares = match.softmax(dim=-1)
    return shares @ v, shares
```

The program must give the same numbers as the paper.

```python
import torch

from flow3d.nn.attention import attention

query = torch.tensor([[2.0, 0, 0, 0]])
keys = torch.tensor([[1.0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 1, 0]])
values = torch.tensor([[10.0], [20], [30]])
answer, shares = attention(query, keys, values)
print("shares:", [round(s, 2) for s in shares[0].tolist()], " answer:", round(answer.item(), 2))
```

Expected output:

```text
shares: [0.42, 0.16, 0.42]  answer: 20.0
```

### Several heads

One token may want to know several things at once: "Who is my neighbor?" and "Where is the top?" So we split the numbers into groups, and each group does its own attention. Each group is a **head**.

The class below can do two things. Without `other`, the tokens look at each other. With `other`, they look at a second list, such as the pieces of a photo. The second case is called **cross-attention**, and chapter 11 needs it.

```python
class Attention(nn.Module):
    """Attention with several heads, between x and itself or between x and other tokens."""

    def __init__(self, width: int, heads: int, other: int | None = None):
        super().__init__()
        self.heads = heads
        self.ask = nn.Linear(width, width)  # makes the queries
        self.tell = nn.Linear(other or width, 2 * width)  # makes the keys and values
        self.join = nn.Linear(width, width)  # mixes the answers of all heads

    def split(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, tokens, width) to (batch, heads, tokens, width / heads)."""
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, x: torch.Tensor, other: torch.Tensor | None = None) -> torch.Tensor:
        """x: (batch, tokens, width). other: (batch, any count, other width)."""
        q = self.split(self.ask(x))
        k, v = (self.split(part) for part in self.tell(x if other is None else other).chunk(2, -1))
        # The same result as our `attention`, from a faster built-in version.
        answer = F.scaled_dot_product_attention(q, k, v)
        return self.join(answer.transpose(1, 2).flatten(2))
```

Attention has a price. With 64 tokens there are 64 · 64 = 4,096 pairs to compare. With 10 times more tokens, there are 100 times more pairs. This is why later chapters work so hard to need fewer tokens.

## Positions: where am I?

Attention has a surprising gap. It does not know the order of the tokens. If you shuffle them, the answers are shuffled in the same way, and nothing else changes.

For our cubes this is bad. A piece at the bottom must know that it is at the bottom. So we add a **position code** to every token: numbers that depend only on its place.

We use waves of several speeds, as in chapter 01. A third of the numbers describes x, a third y and a third z. Slow waves tell the rough place, and fast waves tell the exact one.

```python
import torch


def grid_positions(side: int, width: int) -> torch.Tensor:
    """One row of numbers for each cell of a side x side x side grid: (side^3, width)."""
    speeds = 100.0 ** -torch.linspace(0, 1, width // 6)
    angle = torch.arange(side)[:, None] * speeds
    line = torch.cat([angle.sin(), angle.cos()], dim=-1)  # (side, width // 3)
    x, y, z = torch.meshgrid(*[torch.arange(side)] * 3, indexing="ij")
    place = torch.cat([line[x], line[y], line[z]], dim=-1).flatten(0, 2)
    return torch.nn.functional.pad(place, (0, width - place.shape[1]))  # fill up with zeros
```

Let us prove the gap. We shuffle the tokens, with and without positions.

```python
from flow3d.nn.attention import Attention
from flow3d.nn.positions import grid_positions

torch.manual_seed(0)
layer, tokens, order = Attention(48, 4), torch.randn(1, 64, 48), torch.randperm(64)
place = grid_positions(4, 48)
plain = layer(tokens[:, order]) - layer(tokens)[:, order]
placed = layer(tokens[:, order] + place) - layer(tokens + place)[:, order]
print(f"change after shuffling, without positions: {plain.abs().max().item():.6f}")
print(f"change after shuffling, with positions:    {placed.abs().max().item():.6f}")
```

Expected output:

```text
change after shuffling, without positions: 0.000000
change after shuffling, with positions:    0.065721
```

### When tokens must not carry positions

Sometimes the gap is exactly what we want. Ask yourself one question: **does token number 5 always mean the same place?**

| Tokens | Same place every time? | Positions? |
|---|---|---|
| Cubes of a grid (this chapter) | Yes, always | Yes, from the grid |
| Cells near the surface (chapter 13) | No, but each token has its own coordinates | Yes, from the coordinates |
| A set of points (chapter 09) | No, the order is random | Not from the number. The position is part of the input |
| A learned set of tokens (chapter 09) | The order has no meaning | No |

A wrong position code is worse than none. It tells the network that two tokens belong together only because they stand side by side in the list.

## Time and label

The network needs two more facts: how noisy is the input, and which shape do we want? Both become one row of numbers with the width of a token.

The time is one number between 0 and 1. We turn it into waves, because networks are bad at noticing small changes of one number. The label is looked up in a table with one row per kind of shape. One more row means "no label". Chapter 04 explained why we need it: for guidance.

```python
import math

import torch
import torch.nn as nn


def time_waves(t: torch.Tensor, count: int) -> torch.Tensor:
    """Turn times (batch,) into waves of many speeds (batch, count)."""
    speeds = torch.exp(torch.linspace(0, math.log(1000), count // 2, device=t.device))
    angle = t[:, None] * speeds
    return torch.cat([angle.sin(), angle.cos()], dim=-1)


class Clock(nn.Module):
    """Turns a time into one row of numbers."""

    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: (batch,). Returns (batch, width)."""
        return self.net(time_waves(t, 64))


class LabelTable(nn.Module):
    """One learned row for each label, and one more for "no label"."""

    def __init__(self, labels: int, width: int):
        super().__init__()
        self.nothing = labels
        self.rows = nn.Embedding(labels + 1, width)

    def forward(self, label: torch.Tensor) -> torch.Tensor:
        """label: (batch,) whole numbers. Returns (batch, width)."""
        return self.rows(label)
```

## The block

A **transformer** is a stack of equal blocks. In each block, two things happen:

1. **Look around.** The tokens exchange information with attention.
2. **Think.** Each token works on its own numbers with a small network.

Both times, the result is *added* to the token and does not replace it. So a block only makes a change, and a deep stack stays easy to train.

How do the time and the label get in? They steer every block. From their row, we compute three numbers for each channel: a *scale*, a *shift* and a *gate*. Scale and shift change the input of a step. The gate decides how much of the result is added. This method has the name **adaptive layer normalization (adaLN)**.

At the start of training, all gates are zero. So a new block does nothing at all, and the network learns step by step to use it. This small trick makes training much calmer.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.nn.attention import Attention
from flow3d.nn.conditioning import Clock, LabelTable
from flow3d.nn.positions import grid_positions


class Block(nn.Module):
    """Look around, maybe look at other tokens, then think. Time and label steer each step."""

    def __init__(self, width: int, heads: int, other: int = 0):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False)
        self.look = Attention(width, heads)
        self.think = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.steer = nn.Linear(width, 6 * width)
        nn.init.zeros_(self.steer.weight)  # so all gates are zero at the start
        nn.init.zeros_(self.steer.bias)
        self.look_at_other = None
        if other:  # the slot for a photo, used from chapter 11 on
            self.norm3 = nn.LayerNorm(width)
            self.look_at_other = Attention(width, heads, other)
            nn.init.zeros_(self.look_at_other.join.weight)
            nn.init.zeros_(self.look_at_other.join.bias)

    def forward(self, x, steer: torch.Tensor, other: torch.Tensor | None = None) -> torch.Tensor:
        """x: (batch, tokens, width). steer: (batch, width)."""
        numbers = self.steer(F.silu(steer))[:, None].chunk(6, dim=-1)
        scale1, shift1, gate1, scale2, shift2, gate2 = numbers
        x = x + gate1 * self.look(self.norm1(x) * (1 + scale1) + shift1)
        if self.look_at_other is not None:
            x = x + self.look_at_other(self.norm3(x), other)
        return x + gate2 * self.think(self.norm2(x) * (1 + scale2) + shift2)
```

### The whole network

Now we put a layer in front that widens each token, and one at the end that brings it back. The result is a **diffusion transformer (DiT)**. It is the network behind most 3D, image and video generators of today.

```python
class DiffusionTransformer(nn.Module):
    """Noisy tokens, a time and a condition go in. A guess for every token comes out.

    side: set it for tokens from a side x side x side grid, to add positions. 0 means none.
    labels: how many labels there are. other: the width of other tokens to look at.
    """

    def __init__(self, channels, width, layers, heads, side=0, labels=0, other=0):
        super().__init__()
        self.enter, self.clock = nn.Linear(channels, width), Clock(width)
        self.label = LabelTable(labels, width) if labels else None
        self.blocks = nn.ModuleList(Block(width, heads, other) for _ in range(layers))
        self.norm, self.leave = nn.LayerNorm(width), nn.Linear(width, channels)
        nn.init.zeros_(self.leave.weight)
        nn.init.zeros_(self.leave.bias)
        self.register_buffer("place", grid_positions(side, width) if side else torch.zeros(1))

    def forward(self, x, t: torch.Tensor, condition: torch.Tensor | None = None) -> torch.Tensor:
        """x: (batch, tokens, channels). t: (batch,). condition: labels, or other tokens."""
        steer = self.clock(t)
        if self.label is not None:
            if condition is None:
                condition = torch.full((len(x),), self.label.nothing, device=x.device)
            steer, condition = steer + self.label(condition), None
        x = self.enter(x) + self.place
        for block in self.blocks:
            x = block(x, steer, condition)
        return self.leave(self.norm(x))
```

How large is it? Most of the weights sit in the "think" part and in the steering.

```python
from flow3d.nn.dit import DiffusionTransformer

net = DiffusionTransformer(channels=64, width=128, layers=3, heads=4, side=4, labels=5)
parts = {"look": 0, "think": 0, "steer": 0, "rest": 0}
for name, p in net.named_parameters():
    kind = next((k for k in parts if f".{k}." in name), "rest")
    parts[kind] += p.numel()
total = sum(parts.values())
print(f"{total:,} weights:", ", ".join(f"{k} {n / total:.0%}" for k, n in parts.items()))
print("in and out:", tuple(net(torch.randn(2, 64, 64), torch.rand(2)).shape))
```

Expected output:

```text
932,928 weights: look 21%, think 42%, steer 32%, rest 5%
in and out: (2, 64, 64)
```

## Train it on shapes

We use 4,000 shapes of five kinds, and each comes with its label. As in chapter 00, we cut off large distances and scale the rest to about −1 to 1.

```python
from flow3d.core.metrics import overlap_matrix
from flow3d.simple.autoencoder import BAND, from_tokens, to_tokens
from flow3d.simple.shapes import FAMILIES, distance_grids, random_shapes

shapes = random_shapes(4000, seed=0)
grids, labels = distance_grids(shapes, 16), shapes.family
data = to_tokens(grids.clamp(-BAND, BAND) / BAND)
print("tokens:", tuple(data.shape), " kinds:", ", ".join(FAMILIES))
```

Expected output:

```text
tokens: (4000, 64, 64)  kinds: sphere, box, cylinder, ring, capsule
```

### Velocity or clean shape?

Chapter 04 showed that three things are linked: the noisy input, the velocity and the clean data. If you know two of them, you can compute the third. So the network may guess *either* the velocity or the clean shape. The formula turns one into the other.

On paper both are equal. In practice they are not. The velocity is data minus noise, so the network must also repeat the noise, number by number. That is 64 random numbers for each token, squeezed through a small network. The clean shape is much simpler: most cubes are fully inside, fully outside or cut by a smooth surface.

The class below can do both, so that we can compare them.

```python
import torch.nn as nn

from flow3d.flow.guidance import drop_labels, guided
from flow3d.flow.paths import flow_loss, velocity_from_clean
from flow3d.flow.sampler import euler
from flow3d.flow.time_sampling import middle_times, uniform_times


class ShapeModel(nn.Module):
    """A diffusion transformer that always returns a velocity, whatever it predicts inside."""

    def __init__(self, predict: str = "clean", side: int = 4):
        super().__init__()
        self.net = DiffusionTransformer(64, 128, 3, 4, side=side, labels=5)
        self.predict = predict

    def forward(self, x, t, label=None):
        """The arrow from noise to data at every number."""
        out = self.net(x, t, label)
        if self.predict == "velocity":
            return out
        return velocity_from_clean(x, out, t, least=0.05 if self.training else 1e-4)
```

The training function is the loop from chapter 01 with the loss from chapter 04. It also keeps an average of the weights, which gives calmer samples. In one of ten cases, the label is hidden.

```python
import copy
import math


def train_model(predict="clean", times=middle_times, side=4, steps=900) -> nn.Module:
    """Train one model from scratch. Every call sees the same shapes in the same order."""
    torch.manual_seed(0)
    model = ShapeModel(predict, side)
    average = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for step in range(steps):
        rate = 2e-3 * min(1, (step + 1) / 50) * (0.525 + 0.475 * math.cos(math.pi * step / steps))
        optimizer.param_groups[0]["lr"] = rate  # rise quickly, then fall slowly
        pick = torch.randint(0, len(data), (64,))
        label = drop_labels(labels[pick], nothing=5, rate=0.1)
        loss = flow_loss(model, data[pick], label, t=times(64))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            for a, b in zip(average.parameters(), model.parameters()):
                a.lerp_(b, 0.01 if step > 100 else 0.1)
    return average.eval()
```

How do we judge the result? For each new shape, we look for the most similar training shape.

- **Good:** the overlap with it is above 0.8, so the shape looks like a real one.
- **Right kind:** this most similar shape has the label that we asked for.

```python
def judge(model: nn.Module, strength: float = 1.0, count: int = 200) -> tuple:
    """Share of good shapes, share of the right kind, and the shapes themselves."""
    wanted = torch.arange(count) % 5
    noise = torch.randn(count, 64, 64, generator=torch.Generator().manual_seed(1))
    made = from_tokens(euler(guided(model, 5, strength), noise, 25, wanted)) * BAND
    best = overlap_matrix(made, grids).max(dim=1)
    right = (labels[best.indices] == wanted).float().mean().item()
    return (best.values > 0.8).float().mean().item(), right, made


results = {}
model = train_model()
results["clean, middle"] = judge(model)
good, right, made = results["clean, middle"]
print(f"good shapes: {good:.0%}, right kind: {right:.0%}")
```

Expected output:

```text
good shapes: 75%, right kind: 71%
```

Each row below shows one label. Remember that the network has never seen a formula. It only saw examples.

```python
from flow3d.core.pictures import make_sheet, shade
from flow3d.core.show import show

rows = [(name, shade(made[i::5][:6], 110)) for i, name in enumerate(FAMILIES)]
words = "Six new shapes for each label: sphere, box, cylinder, ring, capsule"
show(make_sheet(rows), "kinds", words)
```

![Six new shapes for each label: sphere, box, cylinder, ring, capsule](expected/images/kinds.png)

## What matters most?

Now we change one thing at a time. Each model trains equally long, on the same data, from the same start.

```python
results["velocity, middle"] = judge(train_model(predict="velocity"))
results["clean, uniform"] = judge(train_model(times=uniform_times))
results["no positions"] = judge(train_model(side=0))
for name, (good, right, _) in results.items():
    print(f"{name:17} good {good:4.0%}   right kind {right:4.0%}")
```

Expected output:

```text
clean, middle     good  75%   right kind  71%
velocity, middle  good  64%   right kind  73%
clean, uniform    good  74%   right kind  80%
no positions      good   1%   right kind  22%
```

What do we learn?

- Positions matter most. Without them, almost no shape is good, because the network cannot tell which cube belongs where.
- Predicting the clean shape helps when each token covers a large piece. Large models with small, compressed tokens often predict the velocity, and that works well there. Chapter 07 comes back to this.
- Middle times and uniform times are close here. This is one run with one seed, so do not read too much into a few points. In the published large models, middle times help clearly.

### Guidance in 3D

Guidance from chapter 04 works here without any change. A larger strength follows the label more closely. If it is too large, the shapes lose their variety or break.

```python
for strength in (1.0, 2.0, 4.0):
    good, right, _ = judge(model, strength)
    print(f"strength {strength:.0f}: good {good:.0%}, right kind {right:.0%}")
```

Expected output:

```text
strength 1: good 75%, right kind 71%
strength 2: good 79%, right kind 81%
strength 4: good 76%, right kind 81%
```

## The script

`script.py` trains the same model with settings from a file. Run it with other values, and compare the results.

```python
import argparse
from pathlib import Path

import torch

from flow3d.core.runs import RunFolder
from flow3d.core.settings import load
from flow3d.flow.guidance import drop_labels
from flow3d.flow.paths import flow_loss, velocity_from_clean
from flow3d.flow.time_sampling import middle_times, uniform_times
from flow3d.nn.dit import DiffusionTransformer
from flow3d.simple.autoencoder import BAND, to_tokens
from flow3d.simple.shapes import FAMILIES, distance_grids, random_shapes
from flow3d.train.loop import train
```

The model and the loss come from this chapter, and the loop comes from chapter 01.

```python
class LabelModel(torch.nn.Module):
    """The transformer of this chapter, built from a settings file."""

    def __init__(self, s):
        super().__init__()
        g = s.generator
        self.net = DiffusionTransformer(64, g.width, g.layers, g.heads, side=4, labels=5)
        self.clean = g.predict == "clean"

    def forward(self, x, t, label=None):
        """The arrow from noise to data."""
        out = self.net(x, t, label)
        return velocity_from_clean(x, out, t) if self.clean else out
```

`main` reads the settings, prepares the data and starts the loop.

```python
def main(argv: list[str] | None = None) -> torch.nn.Module:
    """Train the model named in a settings file."""
    parser = argparse.ArgumentParser(description="A transformer that makes the shape you ask for")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("changes", nargs="*", help="such as generator.predict=velocity")
    args = parser.parse_args(argv)
    s = load(args.config, args.changes)
    shapes = random_shapes(s.data.train_shapes, s.run.seed)
    data = to_tokens(distance_grids(shapes, s.data.grid).clamp(-BAND, BAND) / BAND)
    times = middle_times if s.generator.time_sampling == "middle" else uniform_times

    def loss(model, step):
        """A new batch and new noise, fixed by the step number."""
        torch.manual_seed(s.run.seed * 1_000_003 + step)
        pick = torch.randint(0, len(data), (s.train.batch_size,))
        label = drop_labels(shapes.family[pick], len(FAMILIES), s.condition.drop_rate)
        return flow_loss(model, data[pick], label, t=times(len(pick)))

    torch.manual_seed(s.run.seed)
    model, folder = LabelModel(s), RunFolder.create(s, args.runs)
    folder.set_state("running")
    losses = train(model, loss, s.train.steps, s.optim.lr, folder)
    folder.set_state("done")
    print(f"loss {losses[0]:.2f} at the start, {losses[-1]:.2f} at the end: {folder.path}")
    return model
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| The right pieces are in the wrong places | Positions are missing, or their order differs from that of the tokens | Compare `to_tokens` with `grid_positions`: both run over x, then y, then z |
| A new model outputs only zeros | This is on purpose: the last layer starts at zero | Train it. For a test, nudge the weights first |
| Shapes ignore the label | The label is always hidden, or guidance is off | Check `drop_labels`, and try strength 2 |
| The loss explodes near time 1 | Dividing by 1 − t makes small errors huge | Use a lower limit, as `velocity_from_clean` does |
| Memory runs out with more tokens | The number of pairs grows with the square | Use larger cubes, or compress first (chapter 06) |

## Going bigger

| | This chapter | Pro size |
|---|---|---|
| Tokens | 64 | 1,000 to 10,000 |
| Width and layers | 128 and 3 | 1,000 to 1,500 and about 30 |
| Weights | Under 1 million | 1 billion and more |
| Condition | 5 labels, through steering | A photo, through cross-attention (chapter 11) |
| Positions | Waves, added once | Turned into every attention step (chapter 10) |

## Recap

- Attention compares queries with keys, turns the matches into shares, and mixes the values.
- Attention does not know any order, so grid tokens need positions, and sets must not have any.
- Time and label steer each block with a scale, a shift and a gate that starts at zero.
- Predicting the clean shape helps when tokens are large pieces.
- Change one thing at a time, and do not trust small differences from a single run.

## Quiz

Answer first, then open the explanation.

**Question 1.** What does a key say in attention?

- A. What a token is looking for
- B. What a token has to offer
- C. Where a token is

<details><summary>Show the answer</summary>

- A is wrong. This is the query.
- B is right. The query of one token is compared with the keys of all tokens.
- C is wrong. The place is not part of attention. We must add it with a position code.

Read again: [Attention](#attention).

</details>

**Question 2.** You shuffle the tokens before a transformer without positions. What happens to the answers?

- A. They are shuffled in the same way
- B. They become random
- C. They all become equal

<details><summary>Show the answer</summary>

- A is right. Attention does not know any order. This is good for sets, and bad for grids.
- B is wrong. Each token still sees the same other tokens, so its answer stays the same.
- C is wrong. Tokens with different content still get different answers.

Read again: [Positions: where am I?](#positions-where-am-i).

</details>

**Question 3.** Why do the gates start at zero?

- A. To save memory
- B. To hide the label at the start
- C. So that a new block changes nothing and training starts calmly

<details><summary>Show the answer</summary>

- A is wrong. Zeros need as much memory as other numbers.
- B is wrong. Hiding labels is a different step, and it happens during the whole training.
- C is right. The network then learns bit by bit to use each block.

Read again: [The block](#the-block).

</details>

**Question 4.** You double the number of tokens. How many more pairs must attention compare?

- A. 2 times
- B. 4 times
- C. 8 times

<details><summary>Show the answer</summary>

- A is wrong. Each token also has twice as many partners.
- B is right. Twice as many tokens ask twice as many others: 2 · 2 = 4.
- C is wrong. This would be the growth of a dense 3D grid when its side doubles.

Read again: [Several heads](#several-heads).

</details>

**Question 5.** Why is it hard to predict the velocity when a token holds 64 raw distances?

- A. The velocity contains the noise, and the network must repeat all of it
- B. The velocity cannot be computed from the clean shape
- C. The velocity is always larger than 1

<details><summary>Show the answer</summary>

- A is right. Velocity is data minus noise. Random numbers cannot be compressed.
- B is wrong. It can: velocity = (clean − x) / (1 − t).
- C is wrong. Its size is not the problem.

Read again: [Velocity or clean shape?](#velocity-or-clean-shape).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch05.e1 | warm-up | Compute attention shares on paper |
| ch05.e2 | warm-up | Count pairs for more tokens |
| ch05.e3 | core | Remove the positions, and explain what happens |
| ch05.e4 | core | Turn a velocity into a clean shape |
| ch05.e5 | stretch | Hide padding tokens from attention |

## Further reading

- [Transformers and latents](../../docs/resources.md#stage-2-latents-and-transformers) has the original papers and clear walkthroughs.
- [Flow matching](../../docs/resources.md#stage-1-flow-matching) explains time sampling in more depth.
- [Efficiency techniques](../../docs/resources.md#8-efficiency-techniques) shows how attention gets faster.
