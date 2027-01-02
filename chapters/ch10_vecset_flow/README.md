<!-- GENERATED from main.py: edit main.py, not this file -->
# New Shapes from Sets of Vectors

*Last verified: 2026-12-25.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch10_vecset_flow/main.ipynb), or on your own computer.

**In one sentence:** We train a flow model that turns 64 noisy vectors into the vectors of a new piece of furniture, and we start with only 16 of them to save time.

**Everyday analogy:** A band can play in any seating order. And a good rehearsal starts with the rhythm section, before everybody joins in.

## What you will build

A generator for the vector sets of chapter 09. After a few minutes on a laptop, it makes chairs, lamps, sofas and shelves that nobody has designed.

![Noise becomes a set of vectors, first with few and later with all vectors](images/overview.svg)

## At a glance

After this chapter you can:

- Explain why a set of vectors needs no positions
- Hide padding in the attention and in the loss
- Save time by training with few vectors first
- Check that new shapes are good, varied and not copied

| | |
|---|---|
| Read first | chapter 05, chapter 07, chapter 08, chapter 09 |
| Reading time | about 40 minutes |
| Computing time | about 5 minutes on a laptop without a GPU |
| In Google Colab | not measured yet |
| With the exercises | about 3 hours, or 6 hours with the full-size work on a graphics card (estimate) |
| Memory and disk | 3 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (required) |

## What changes without an order?

In chapter 07, token number 5 always belonged to the same corner of the grid. So we added a position to every token.

The vectors of chapter 09 have no fixed place. Vector number 5 may hold a chair leg in one shape and a lampshade in the next. What they mean is *inside* the vectors. So we do less than before: we leave the positions out.

The rest of flow matching stays the same. Noise goes in, the network says where every number should move, and we take small steps.

### Work it out on paper

Take a set of two tokens with one number each: 1 and 5. To keep it simple, our "network" is one fixed rule. Every token moves toward the average of the set.

- The average is 3. So the arrows are 3 − 1 = 2 and 3 − 5 = −2.
- We take a step of 0.5. The tokens move to 1 + 1 = 2 and 5 − 1 = 4.

Now write the set as 5 and 1. The average is still 3. The arrows are −2 and 2, and the tokens move to 4 and 2. It is the same answer in the new order. The rule treats all tokens alike, so the order cannot matter.

Now a third token joins with the value 99, but it is only padding. The average must stay 3. If it becomes 35, all arrows are wrong. So padding must be hidden from the real tokens.

```python
import torch

tokens = torch.tensor([[1.0], [5.0], [99.0]])
real = torch.tensor([True, True, False])
for name, used in (("padding hidden", real), ("padding visible", torch.ones(3).bool())):
    middle = tokens[used].mean()
    arrows = middle - tokens[real]
    after = tokens[real] + 0.5 * arrows
    print(f"{name}: arrows {arrows.flatten().tolist()}, after the step {after.flatten().tolist()}")
```

Expected output:

```text
padding hidden: arrows [2.0, -2.0], after the step [2.0, 4.0]
padding visible: arrows [34.0, 30.0], after the step [18.0, 20.0]
```

## Attention for sets

The attention of chapter 05 fits already, because it treats all tokens alike. We only add a way to hide padding. A mask says which tokens are real. The others get a share of exactly zero.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.nn.attention import Attention
from flow3d.nn.conditioning import Clock


class SetAttention(Attention):
    """Attention that can hide padding."""

    def forward(self, x: torch.Tensor, other=None, real: torch.Tensor | None = None):
        """real: (batch, count), True for the tokens that may be looked at. None means all."""
        q = self.split(self.ask(x))
        k, v = (self.split(part) for part in self.tell(x if other is None else other).chunk(2, -1))
        mask = None if real is None else real[:, None, None]
        answer = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.join(answer.transpose(1, 2).flatten(2))
```

The block is the one from chapter 05. Tokens look at each other, then they may look at other tokens, and then they think alone. The time steers all of it, and all gates start at zero.

```python
class SetFlowBlock(nn.Module):
    """One round of looking and thinking for a set of tokens, steered by the time."""

    def __init__(self, width: int, heads: int, other: int = 0):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False)
        self.look = SetAttention(width, heads)
        self.think = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.steer = nn.Linear(width, 6 * width)
        starts_at_zero = [self.steer]
        self.look_at_other = None
        if other:  # the slot for a photo, used in chapter 11
            self.norm3, self.look_at_other = nn.LayerNorm(width), SetAttention(width, heads, other)
            starts_at_zero.append(self.look_at_other.join)
        for layer in starts_at_zero:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, steer: torch.Tensor, other=None, real=None) -> torch.Tensor:
        """x: (batch, tokens, width). steer: (batch, width). real hides padding in x."""
        numbers = self.steer(F.silu(steer))[:, None].chunk(6, dim=-1)
        scale1, shift1, gate1, scale2, shift2, gate2 = numbers
        x = x + gate1 * self.look(self.norm1(x) * (1 + scale1) + shift1, real=real)
        if self.look_at_other is not None:
            x = x + self.look_at_other(self.norm3(x), other)
        return x + gate2 * self.think(self.norm2(x) * (1 + scale2) + shift2)
```

The network puts the blocks together. The input `place` stays empty in this chapter. Chapter 14 needs it for tokens that do have a place.

```python
class SetTransformer(nn.Module):
    """Noisy tokens and a time go in, a guess for every token comes out. The order is ignored."""

    def __init__(self, channels: int, width: int, layers: int, heads: int, other: int = 0):
        super().__init__()
        self.enter, self.clock = nn.Linear(channels, width), Clock(width)
        self.blocks = nn.ModuleList(SetFlowBlock(width, heads, other) for _ in range(layers))
        self.norm, self.leave = nn.LayerNorm(width), nn.Linear(width, channels)
        nn.init.zeros_(self.leave.weight)
        nn.init.zeros_(self.leave.bias)

    def forward(self, x, t, other=None, real=None, place=None) -> torch.Tensor:
        """x: (batch, tokens, channels). t: (batch,). other: tokens of a photo, for example."""
        steer, x = self.clock(t), self.enter(x)
        if place is not None:
            x = x + place
        for block in self.blocks:
            x = block(x, steer, other, real)
        return self.leave(self.norm(x))
```

Let us check the promise. We shuffle the tokens, and the answers must be shuffled in the same way. A fresh network answers zero everywhere, which would hide mistakes. So we first give every weight a random push.

```python
torch.manual_seed(0)
net = SetTransformer(channels=8, width=32, layers=2, heads=4)
with torch.no_grad():
    for weight in net.parameters():
        weight += 0.05 * torch.randn_like(weight)
x, t, order = torch.randn(1, 6, 8), torch.rand(1), torch.tensor([3, 0, 5, 1, 4, 2])
gap = net(x, t)[:, order] - net(x[:, order], t)
print(f"largest answer: {net(x, t).abs().max():.2f}")
print(f"largest difference after shuffling: {gap.abs().max():.7f}")
```

Expected output:

```text
largest answer: 0.75
largest difference after shuffling: 0.0000000
```

## Growing the set

In chapter 09 we built the encoder with care: 16 vectors are exactly the first 16 of 64. Now this pays off.

A flow model first learns the big things, such as "this is a lamp". It needs few vectors for this, and with few vectors every step is cheap. The fine things come later, with all vectors. So we train in this way:

| Part of the training | Vectors |
|---|---|
| First half | 16 |
| Next quarter | 32 |
| Last quarter | 64 |

We encode the shapes only once, with 64 vectors. In the first half, we use the first 16 of them and ignore the others.

The network does not notice anything. Its weights are made for one token, not for a count of tokens. The same weights work for 16 and for 64.

```python
import math

import torch
import torch.nn.functional as F

from flow3d.core.device import seeded
from flow3d.core.stages import Generator, Latent, register
from flow3d.flow.paths import mix, velocity_from_clean, velocity_target
from flow3d.flow.sampler import euler
from flow3d.flow.time_sampling import middle_times, uniform_times
from flow3d.nn.set_transformer import SetTransformer


def vectors_now(progress: float, few: int, many: int) -> int:
    """How many vectors to train with. progress: from 0 to 1. few = 0 means always all."""
    if few <= 0 or few >= many:
        return many
    doublings = math.ceil(math.log2(many / few))
    done = 0 if progress < 0.5 else 1 + int((progress - 0.5) * 2 * doublings)
    return min(many, few * 2**done)
```

## The generator

It follows `DenseFlow` from chapter 07, with three changes. There are no positions, the set can grow, and padding does not count in the loss.

In this chapter all sets have the same size, so there is no padding yet. Chapter 14 will need it, because every shape has its own number of cells there.

```python
@register("generator", "vecset_flow")
class VecSetFlow(Generator):
    """Flow matching on sets of vectors that have no order."""

    def __init__(self, settings, other: int = 0):
        super().__init__()
        a, g = settings.autoencoder, settings.generator
        self.count, self.channels = a.latent_tokens, a.latent_channels
        self.grow_from = g.grow_from
        self.predict, self.steps = g.predict, settings.sample.steps
        self.times = middle_times if g.time_sampling == "middle" else uniform_times
        self.net = SetTransformer(a.latent_channels, g.width, g.layers, g.heads, other)

    def velocity(self, x: torch.Tensor, t: torch.Tensor, condition=None, real=None):
        """The arrow from noise to data, whatever the network predicts inside."""
        out = self.net(x, t, condition, real)
        if self.predict == "velocity":
            return out
        return velocity_from_clean(x, out, t, least=0.05 if self.training else 1e-4)

    def loss(self, latent: Latent, condition: torch.Tensor | None = None) -> torch.Tensor:
        """How wrong the arrows of the real tokens are at random times."""
        now = vectors_now(self.progress, self.grow_from, latent.tokens.shape[1])
        data = latent.tokens[:, :now]
        real = None if latent.mask is None else latent.mask[:, :now]
        noise, t = torch.randn_like(data), self.times(len(data), data.device)
        guess = self.velocity(mix(noise, data, t), t, condition, real)
        wanted = velocity_target(noise, data)
        if real is None:
            return F.mse_loss(guess, wanted)
        return F.mse_loss(guess[real], wanted[real])

    def sample(self, condition: torch.Tensor | None, seed: int, count: int = 1) -> Latent:
        """New sets from noise. The same seed gives the same shapes."""
        noise = torch.randn(count, self.count, self.channels, generator=seeded(seed, 3))
        start = noise.to(next(self.parameters()).device)
        return Latent(euler(self.velocity, start, self.steps, condition))
```

## Train it

The pipeline of chapter 07 does the work. It trains the autoencoder of chapter 09, encodes 2,000 toys once, and trains the flow model on the result.

```python
import shutil
import tempfile
import time
from pathlib import Path

from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load

runs = tempfile.TemporaryDirectory()


def prepare(changes: list[str], borrow: Pipeline | None = None) -> Pipeline:
    """A project with a trained autoencoder: a new one, or a copy from another project."""
    folder = RunFolder.create(load("configs/smoke.toml", changes), Path(runs.name))
    if borrow is not None:
        shutil.copy(borrow.folder.checkpoint("autoencoder"), folder.checkpoint("autoencoder"))
    pipeline = Pipeline(folder, say=lambda text: None)
    if borrow is None:
        pipeline.train_autoencoder()
    else:
        pipeline.autoencoder.load_state_dict(borrow.autoencoder.state_dict())
        pipeline.autoencoder.eval()
    return pipeline


growing = prepare([])
start = time.perf_counter()
growing.train_generator()
log = [e for e in growing.folder.read_log() if e["stage"] == "generator"]
print(f"flow model: {sum(p.numel() for p in growing.generator.parameters()):,} weights")
print(f"trained in {time.perf_counter() - start:.0f} s")
print(f"loss {log[0]['loss']:.2f} -> {log[-1]['loss']:.2f}")
```

Expected output:

```text
flow model: 1,214,600 weights
trained in 32 s
loss 1.90 -> 0.50
```

## Look at the results

```python
from flow3d.core.metrics import nearest_training_shape, pieces
from flow3d.core.pictures import BLUE, GREY, make_sheet, shade
from flow3d.core.show import show

train_grids, test_grids = growing.items("train").values, growing.items("test").values
made = growing.sample(seed=0, count=64)[0].values
close, which = nearest_training_shape(made, train_grids)
rows = [("new furniture", shade(made[:8], 110, color=BLUE)),
        ("", shade(made[8:16], 110, color=BLUE)),
        ("nearest to the first", shade(train_grids[which[:8]], 110, color=GREY))]
show(make_sheet(rows), "samples", "Sixteen new pieces of furniture, and nearest training shapes")
```

![Sixteen new pieces of furniture, and nearest training shapes](expected/images/samples.png)

Compare the first row with the last one. As in chapter 07, we ask if the model copies. We need the second line of numbers to judge the first one.

```python
test_close, _ = nearest_training_shape(test_grids, train_grids)
print(f"new shapes:  overlap with the nearest training shape {close.mean():.2f}")
print(f"test shapes: overlap with the nearest training shape {test_close.mean():.2f}")
kinds = growing.source.objects("train").names()
found = {k: sum(kinds[i] == k for i in which.tolist()) for k in sorted(set(kinds))}
print("kinds that the new shapes resemble:", found)
```

Expected output:

```text
new shapes:  overlap with the nearest training shape 0.87
test shapes: overlap with the nearest training shape 0.93
kinds that the new shapes resemble: {'bed': 7, 'chair': 12, 'lamp': 11, 'shelf': 6, 'sofa': 8, 'stool': 8, 'table': 12}
```

The new shapes are not closer to the training data than unseen real ones. So there is no sign of copying. All or nearly all kinds appear, so the model has not settled for one favorite.

## Before and after

Did the growing set really help? First the time. We measure one training step for each count with the stopwatch from chapter 08, which takes the fastest of several tries. Then we add up the whole plan.

```python
from flow3d.core.stages import Latent
from flow3d.train.profile import seconds

model, steps, where = growing.generator, growing.settings.train.steps, growing.device
cost = {}
for count in (16, 32, 64):
    some = Latent(torch.randn(32, count, 8, device=where))
    cost[count] = seconds(lambda some=some: model.loss(some).backward(), 15, where)
    print(f"{count} vectors: {cost[count] * 1000:.0f} ms for one step")
fixed_time = steps * cost[64]
growing_time = steps * (cost[16] / 2 + cost[32] / 4 + cost[64] / 4)
saved = 1 - growing_time / fixed_time
print(f"{steps} steps: {fixed_time:.0f} s with 64 vectors, {growing_time:.0f} s with a growing set")
print(f"time saved: {saved:.0%}")
```

Expected output:

```text
16 vectors: 11 ms for one step
32 vectors: 16 ms for one step
64 vectors: 25 ms for one step
1000 steps: 25 s with 64 vectors, 16 s with a growing set
time saved: 37%
```

Now the quality. We train a second flow model that uses 64 vectors from the start. Everything else is equal: the autoencoder, the number of steps and the seed.

```python
fixed = prepare(["generator.grow_from=0"], borrow=growing)
fixed.train_generator()


def judge(pipeline: Pipeline) -> tuple[float, float]:
    """Share of 128 new shapes that look like furniture, and share in one piece."""
    grids = pipeline.sample(seed=1, count=128)[0].values
    near, _ = nearest_training_shape(grids, train_grids)
    whole = sum(pieces(g) == 1 for g in grids) / len(grids)
    return (near > 0.7).float().mean().item(), whole


results = {"64 from the start": judge(fixed), "16, 32, then 64": judge(growing)}
print("vectors             like furniture   in one piece")
for name, (good, whole) in results.items():
    print(f"{name:18} {good:15.0%} {whole:14.0%}")
runs.cleanup()
```

Expected output:

```text
vectors             like furniture   in one piece
64 from the start              83%            90%
16, 32, then 64                92%            89%
```

"Like furniture" means an overlap above 0.7 with a training shape. The cheaper training is not worse. A difference of up to ten points can be luck here, so do not read more into it.

The gain is larger for large sets. There, attention takes most of the time, and it grows with the square of the count. With 128 instead of 512 vectors, attention needs one sixteenth of the comparisons.

Two warnings belong to this trick:

- It needs an encoder like ours, in which few vectors are the first of many. If the vectors talk to each other in the encoder, 16 vectors differ from the first 16 of 64. Then you have to encode everything again for each count.
- Do not stop before the last part. A model that has never seen 64 vectors makes poor sets of 64.

## Why the loss stays high

The loss is far from zero, although the shapes are good. This is normal for flow matching. From a very noisy set, nobody can know if it will become a chair or a lamp. The best answer is an average, and an average is never exactly right.

So never judge a flow model by its loss alone. Look at shapes, and measure them.

## The script

`script.py` runs the whole project and writes a report.

```python
import argparse
from pathlib import Path

from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load


def main(argv: list[str] | None = None) -> dict:
    """Train autoencoder and flow model from a settings file. Returns the report."""
    parser = argparse.ArgumentParser(description="Train a generator for sets of vectors")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("changes", nargs="*", help="such as generator.grow_from=0")
    args = parser.parse_args(argv)
    folder = RunFolder.create(load(args.config, args.changes), args.runs)
    report = Pipeline(folder).run()
    print(f"report and pictures: {folder.path}")
    return report
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| Shapes get worse when a batch holds sets of different sizes | Padding is not hidden, or it counts in the loss | Pass the mask to the attention and to the loss |
| The model learns, but slowly and poorly | Positions were added to the vectors | Leave them out: vector 5 has no fixed meaning |
| Shapes fall apart after the set grows | The encoder gives different vectors for each count | Encode again for each count, or use an encoder like ours |
| [All new shapes look alike](../../gallery/README.md#all_alike) | Too little training, or the noise has a fixed seed | Change the seed, then train longer |
| Good shapes with [floating crumbs](../../gallery/README.md#floating_pieces) | Small errors in the vectors | Train longer, or keep only the largest piece |

## Going bigger

| | This chapter | Pro size |
|---|---|---|
| Vectors | 16, then 64 | 256 or 512, then up to 4,096 |
| Weights | About 1.5 million | 1 to 4 billion |
| Training shapes | 2,000 toys | 100,000 to several million objects |
| Recipe | No positions, and a growing set | The same |

## Recap

- Vectors of a set have no order, so the flow model gets no positions.
- Shuffled tokens give the same answers in shuffled order.
- Padding must be hidden in the attention and in the loss.
- Training with few vectors first saves much time at about equal quality.
- The loss of a flow model stays high, so look at the shapes.

## Quiz

Answer first, then open the explanation.

**Question 1.** Why does this flow model get no positions?

- A. Because vector number 5 has no fixed meaning
- B. Because positions would make the steps too slow
- C. Because the positions are already saved in the settings file

<details><summary>Show the answer</summary>

- A is right. In one shape it may hold a leg, in the next a lampshade. Its number tells nothing.
- B is wrong. Adding positions costs almost nothing.
- C is wrong. There are none anywhere. What matters is inside the vectors.

Read again: [What changes without an order?](#what-changes-without-an-order).

</details>

**Question 2.** A set holds the tokens 2 and 6, and a padding token with 100. Every token moves toward the average of the set. What is the arrow of the first token?

- A. 34
- B. 2
- C. 4

<details><summary>Show the answer</summary>

- A is wrong. This counts the padding. The average would be 36, and every arrow would be wrong.
- B is right. The average of the real tokens is 4, and 4 − 2 = 2.
- C is wrong. 4 is the average. The arrow leads from the token to the average.

Read again: [What changes without an order?](#what-changes-without-an-order).

</details>

**Question 3.** What does the encoder need so that we can train with 16 vectors first and 64 later, without encoding again?

- A. The same number of weights for each count
- B. A flow model with 64 separate parts
- C. The first 16 of 64 vectors must be the same as a set of 16

<details><summary>Show the answer</summary>

- A is wrong. Almost every encoder has this, and it does not help.
- B is wrong. The weights of the flow model are made for one token. They fit any count.
- C is right. Then the first 16 are a complete small set, and we can use them alone.

Read again: [Growing the set](#growing-the-set).

</details>

**Question 4.** The loss of your flow model has stopped at 0.5, but the shapes look good. What do you do?

- A. Train until the loss is close to zero
- B. Accept it, because from a noisy set nobody can know the exact answer
- C. Lower the number of vectors until the loss is zero

<details><summary>Show the answer</summary>

- A is wrong. This will not happen, unless the model learns its training shapes by heart.
- B is right. The best answer is an average of many possible shapes. Its loss is never zero.
- C is wrong. The count does not remove the uncertainty. It would only cost detail.

Read again: [Why the loss stays high](#why-the-loss-stays-high).

</details>

**Question 5.** In attention alone, how much work is a step with 128 vectors, compared with 512?

- A. One sixteenth
- B. One quarter
- C. One half

<details><summary>Show the answer</summary>

- A is right. Every vector is compared with every other one: a quarter times a quarter.
- B is wrong. This is true for the part of the block where each token thinks alone.
- C is wrong. The count is four times smaller, not two times.

Read again: [Before and after](#before-and-after).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch10.e1 | warm-up | Move three tokens by hand |
| ch10.e2 | warm-up | Count the work of a growing set |
| ch10.e3 | core | Compare a fixed with a growing set at the same cost |
| ch10.e4 | core | Find the network that peeks at the order |
| ch10.e5 | stretch | Average only over real tokens |

## Further reading

- [3D generators](../../docs/resources.md#stage-4-full-3d-generators) lists the papers and projects behind this chapter.
- [The two main latent designs](../../docs/resources.md#the-two-main-latent-designs) compares vector sets with sparse voxels.
