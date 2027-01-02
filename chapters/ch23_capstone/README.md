<!-- GENERATED from main.py: edit main.py, not this file -->
# Capstone: the 3D speedrun

*Last verified: 2026-12-31.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch23_capstone/main.ipynb), or on your own computer.

**In one sentence:** One command trains the whole system, from a folder of shapes to a model that turns a photo into a 3D file.

**Everyday analogy:** You have practiced each dish of a menu alone. Tonight the restaurant opens. Nothing on the menu is new, but now everything must be ready in the right order, on time, and within the budget.

## What you will build

The command `flow3d speedrun`. It checks the data, trains five networks one after another, scores the result and writes a report card. The same recipe has three sizes: a laptop in minutes, one graphics card in a day, and eight graphics cards in one working day.

![The seven stages of the speedrun: from shapes, through two autoencoders and two generators, to a report card](images/overview.svg)

## At a glance

After this chapter you can:

- Explain the whole system on one page, from a shape to a finished file
- Divide a budget of hours and money between the stages, and check it before you pay
- Pack eight tokens into one, so that fine shapes stay affordable
- Run all stages with one command, stop it, and continue without any difference
- Read a report card, and say honestly what a model can and cannot do

| | |
|---|---|
| Read first | chapter 14, chapter 16, chapter 18, chapter 20, chapter 22 |
| Reading time | about 35 minutes |
| Computing time | about 2 minutes on a laptop without a GPU |
| In Google Colab | not measured yet |
| With the exercises | about 3 hours, or 8 hours with the full-size work on a graphics card (estimate) |
| Memory and disk | 2 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (required) |

## The whole system on one page

Every part comes from an earlier chapter. This table is the whole course in nine lines:

| Stage | What it does | Goes in | Comes out | Chapter |
|---|---|---|---|---|
| S0 | Check the data | Clean meshes | Distances near the surface | 02, 03 |
| S1 | Structure autoencoder | Which blocks are used | A few numbers for the rough shape | 14 |
| S2 | Shape autoencoder | Distances near the surface | One token for each used block | 04, 13 |
| S3 | Save latents and photo features | Shapes and photos | Files that the generators read | 08, 11 |
| S4 | Structure generator | Noise and a photo | A new rough shape | 05, 07, 14 |
| S5 | Detail generator | Noise, the photo and the rough shape | A token for each used block | 14 |
| S6 | Materials and splats, if you want them | The new shape and the photo | Colors, roughness, metalness | 15, 17 |
| S7 | Scores and report | New shapes | A report card with pictures | 18 |
| Use it | Demo and clean files | Your photo | A `.glb` file | 16, 22 |

To make a shape, the stages S4, S5 and S6 run in this order. The decoders of S1 and S2 unpack their results.

## A budget for a day

A graphics card with 24 GB may work for at most 24 hours, and may cost at most US$50. How do we divide this time?

### Work it out on paper

This is our plan for the baseline size:

1. Preparing: check the data (0.25 h) and save the latents and features (1 h). Together 1.25 h.
2. Autoencoders: structure (1 h) and shape (5 h). Together 6 h.
3. Generators: structure (6 h) and detail (8 h). Together 14 h.
4. Report: 0.75 h.
5. The sum: 1.25 + 6 + 14 + 0.75 = 22 h. So 24 − 22 = 2 h are left for surprises.
6. The money: US\$50 for 24 hours allows US\$50 / 24 = US\$2.08 for each hour.

The generators get the most time, because they have the hardest job. Now the same in code, with the plan for eight cards beside it:

```python
from flow3d.core.settings import Settings
from flow3d.train.planner import Card, operations, team_hours, weight_count

# Planned hours for each stage. Nobody has measured the baseline or the pro size yet.
PLANNED = {
    "baseline": {"S0": 0.25, "S1": 1, "S2": 5, "S3": 1, "S4": 6, "S5": 8, "S7": 0.75},
    "pro": {"S0": 0.1, "S1": 0.3, "S2": 1.5, "S3": 0.3, "S4": 1, "S5": 3, "S6": 1.3, "S7": 0.25},
}
```

Let the computer add it up, and compare both sizes with their limits:

```python
from flow3d.cli.speedrun import LIMITS
from flow3d.train.budget import PLANNED

for size, plan in PLANNED.items():
    hours, usd = LIMITS[size]
    total = sum(plan.values())
    print(f"{size:>8}: {total:.2f} h planned, {hours - total:.2f} h spare, "
          f"at most US${usd / hours:.2f} an hour")  # fmt: skip
```

Expected output:

```text
baseline: 22.00 h planned, 2.00 h spare, at most US$2.08 an hour
     pro: 7.75 h planned, 0.25 h spare, at most US$37.50 an hour
```

In December 2026, a rented RTX 4090 costs about US\$0.48 an hour, and eight H100 cards about US\$31 together. So the baseline stays far below its money limit, and time decides. At the pro size, both limits are close.

## One recipe, three sizes

A recipe that works only at one size teaches you little. So all three sizes use the same code. The folder `speedrun/configs/` holds one shared file, `recipe.toml`, and three short files that change only numbers and names:

```python
from flow3d.cli.speedrun import recipe

sizes = {name: recipe(name) for name in ("smoke", "baseline", "pro")}
rows = {
    "cells per side": lambda s: s.data.grid,
    "blocks per side": lambda s: s.structure.grid,
    "width of the detail generator": lambda s: s.generator.width,
    "layers": lambda s: s.generator.layers,
    "photo encoder": lambda s: s.condition.image_encoder.split(":")[1],
    "steps for the detail": lambda s: s.train.steps,
    "shapes in one step": lambda s: s.train.batch_size * s.train.accumulate,
    "generator": lambda s: s.generator.name,
}
print(f"{'':30}" + "".join(f"{name:>15}" for name in sizes))
for name, read in rows.items():
    print(f"{name:30}" + "".join(f"{read(s)!s:>15}" for s in sizes.values()))
```

Expected output:

```text
                                        smoke       baseline            pro
cells per side                             64            256            512
blocks per side                             8             32             64
width of the detail generator             128            512           1024
layers                                      4             12             12
photo encoder                            tiny   dinov2-small    dinov2-base
steps for the detail                     1000          75000          30000
shapes in one step                         16              8             64
generator                           two_stage      two_stage    three_stage
```

Only the smoke size makes its own shapes. The two large sizes read a data pack with real furniture. The pack for 256 and 512 cells is not published yet.

### Does it fit into the day?

Chapter 20 taught us to count operations, and to turn them into hours. We do this now for the real settings. One number cannot come from the settings: how many blocks does a real object use? We measured 280 pieces of furniture. With 32 blocks per side, the average is 3,007.

```python
USED_BLOCKS = 3007  # of 32 x 32 x 32, the average of 280 real pieces of furniture
PHOTO = {"dinov2-small": (65, 384), "dinov2-base": (65, 768)}  # tokens and their width


def photo_tokens(s: Settings) -> tuple[int, int]:
    """How many tokens a photo has, and how wide they are. Our own encoder fits its generator."""
    return PHOTO.get(s.condition.image_encoder.split(":")[1], (65, s.generator.width))


def networks(s: Settings) -> dict[str, tuple]:
    """For each generator of the recipe: width, layers, tokens, and how many shapes it sees."""
    t, pack = s.train, s.generator.pack
    blocks = round(USED_BLOCKS * (s.structure.grid / pack / 32) ** 2)  # a surface: the square
    size = (s.generator.width, s.generator.layers, blocks)
    seen = t.batch_size * t.accumulate
    rough = (s.structure.width, s.structure.layers, s.structure.latent_grid**3)
    often = (t.structure_steps or t.steps) * (t.structure_batch or t.batch_size) * t.accumulate
    parts = {"S4": (*rough, often), "S5": (*size, t.steps * seen)}
    if s.generator.name == "three_stage":
        parts["S6"] = (*size, (t.material_steps or t.steps) * seen)
    return parts


def generator_hours(s: Settings, card: Card, workers: int = 1) -> dict[str, tuple[float, float]]:
    """The shortest and the longest time that we expect for each generator."""
    photo, wide = photo_tokens(s)
    return {
        stage: team_hours(operations(width, layers, tokens, photo, wide), shapes, card, workers)
        for stage, (width, layers, tokens, shapes) in networks(s).items()
    }


def weights_of(s: Settings) -> dict[str, float]:
    """About how many weights each generator has."""
    wide = photo_tokens(s)[1]
    return {name: weight_count(w, n, wide) for name, (w, n, _, _) in networks(s).items()}
```

Now read the real settings files, and compare the expected hours with our plan:

```python
from flow3d.train.budget import generator_hours, networks, weights_of
from flow3d.train.planner import CARDS

cards = {card.name: card for card in CARDS}
for size, card, workers in (("baseline", "RTX 4090", 1), ("pro", "H100", 8)):
    print(f"{size} on {workers} x {card}")
    hours, count = generator_hours(sizes[size], cards[card], workers), weights_of(sizes[size])
    for stage, (_, _, tokens, shapes) in networks(sizes[size]).items():
        print(f"  {stage}: {count[stage] / 1e6:4.0f} M weights, {tokens:5,} tokens, "
              f"{shapes / 1e6:4.1f} M shapes: {hours[stage][0]:4.1f} to {hours[stage][1]:4.1f} h, "
              f"planned {PLANNED[size][stage]} h")  # fmt: skip
```

Expected output:

```text
baseline on 1 x RTX 4090
  S4:   68 M weights,   512 tokens,  2.4 M shapes:  1.4 to  4.3 h, planned 6 h
  S5:   68 M weights, 3,007 tokens,  0.6 M shapes:  3.3 to  9.9 h, planned 8 h
pro on 8 x H100
  S4:   72 M weights, 4,096 tokens,  2.6 M shapes:  0.5 to  1.8 h, planned 1 h
  S5:  271 M weights, 3,007 tokens,  1.9 M shapes:  0.7 to  2.6 h, planned 3 h
  S6:  271 M weights, 3,007 tokens,  0.8 M shapes:  0.3 to  1.0 h, planned 1.3 h
```

Our plan is above the middle of every range. In the slow case, some stages take longer than planned, and the spare hours are made for this. But nobody has measured these ranges on a real card yet. So the first thing to do on a rented card is to measure. The speedrun does this for you: it times a few steps of every stage before it starts. When the time or the money is not enough, it refuses, and says so.

## Eight tokens in one

The pro size has 64 blocks per side. A surface that is twice as fine needs about four times as many blocks, so 12,000 instead of 3,000. And with attention, four times the tokens can cost up to sixteen times the work. We need a trick.

The trick is **packing**. A cube of 2 × 2 × 2 neighboring blocks becomes one wide token with eight seats. The autoencoder keeps its fine blocks, and only the generator sees the wide tokens.

### Work it out on paper

To draw it on paper, we use a flat world with 4 × 4 places. Four neighbors share one wide token, with the seats 0 to 3. An object uses five places (row, column): (0, 0), (0, 1), (1, 1), (2, 3) and (3, 3).

1. Halve each number and drop the rest. This gives the wide token: (0, 0), (0, 0), (0, 0), (1, 1), (1, 1).
2. So two wide tokens replace five small ones.
3. The rests give the seat: 2 · row rest + column rest. This gives 0, 1, 3, 1, 3.
4. The first wide token has seat 2 empty. The second has the seats 0 and 2 empty.

Empty seats are filled with zeros. But a zero could also be a real value. So every seat gets one more number, which says whether it is taken. In three dimensions, there are eight seats:

```python
import torch
import torch.nn as nn

from flow3d.nn.positions import grid_positions
from flow3d.nn.set_transformer import SetTransformer


def packing_plan(cells: torch.Tensor, real: torch.Tensor, side: int) -> tuple:
    """Where each small token goes: (object, wide token, seat), and how many wide tokens we need.

    cells: (batch, tokens, 3). Neighbors in a cube of 2 x 2 x 2 share a wide token with 8 seats.
    """
    owner, small, half = real.nonzero()[:, 0], cells[real].long(), side // 2
    a, b, c = (small // 2).unbind(-1)
    cube = ((owner * half + a) * half + b) * half + c  # one number for each cube, objects in order
    cubes, which = cube.unique(return_inverse=True)  # sorted, so one object follows the other
    counts = torch.bincount(cubes // half**3, minlength=len(cells))
    first = counts.cumsum(0) - counts
    seat = (small % 2 * torch.tensor([4, 2, 1], device=cells.device)).sum(-1)
    return owner, which - first[owner], seat, int(counts.max())
```

The paper example, as one flat layer of a cube:

```python
from flow3d.models.sparse.packing import packing_plan

places = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 2, 3], [0, 3, 3]])
_, wide, seat, count = packing_plan(places[None], torch.ones(1, 5, dtype=torch.bool), side=4)
print(f"wide token {wide.tolist()}, seat {seat.tolist()}, {count} wide tokens")
```

Expected output:

```text
wide token [0, 0, 0, 1, 1], seat [0, 1, 3, 1, 3], 2 wide tokens
```

Now the network. From outside, it looks like the transformer of chapter 14: small tokens go in, and small tokens come out. Inside, it packs, thinks and unpacks. So nothing else in our code has to change.

```python
class PackedTransformer(nn.Module):
    """A transformer that sees wide tokens. From outside, it looks like one for small tokens."""

    def __init__(self, channels: int, size, side: int, other: int = 0):
        """size: the settings section with width, layers and heads. side: small places per side."""
        super().__init__()
        self.side, self.channels = side, channels
        numbers = 8 * (channels + 1)  # each seat holds a token, and says whether it is taken
        self.net = SetTransformer(numbers, size.width, size.layers, size.heads, other)
        self.register_buffer("places", grid_positions(side // 2, size.width), persistent=False)

    def forward(self, x, t, other=None, real=None, cells=None) -> torch.Tensor:
        """x: (batch, tokens, channels). cells: their places, (batch, tokens, 3)."""
        cells = cells.round().long()
        owner, wide, seat, count = packing_plan(cells, real, self.side)
        packed = x.new_zeros(len(x), count, 8, self.channels + 1)
        packed[owner, wide, seat] = torch.cat([x[real], x.new_ones(len(owner), 1)], dim=-1)
        half = self.side // 2
        middle = torch.zeros(len(x), count, 3, dtype=torch.long, device=x.device)
        middle[owner, wide] = cells[real] // 2
        a, b, c = middle.unbind(-1)
        place = self.places[(a * half + b) * half + c].to(x.dtype)
        used = packed[..., -1].any(-1)
        out = self.net(packed.flatten(2), t, other, used, place).unflatten(-1, (8, -1))
        answer = out.new_zeros(*x.shape[:2], self.channels)
        answer[real] = out[owner, wide, seat, :-1]
        return answer
```

The last function replaces the transformers of two stages by packed ones. The pipeline calls it when the settings say `pack = 2`.

```python
def pack_models(generator: nn.Module, settings) -> None:
    """Give the detail and the material stage a transformer with wide tokens."""
    size, side = settings.generator, settings.structure.grid
    spots = torch.arange(side)
    for name in ("detail", "paint"):  # not the structure: see the lesson of chapter 23
        flow = getattr(generator, name, None)
        if flow is None:
            continue
        other = 0 if flow.eye is None else flow.eye.width
        flow.net = PackedTransformer(flow.net.enter.in_features, size, side, other)
        # The packed network wants the place itself, not its waves.
        flow.places = torch.cartesian_prod(spots, spots, spots).float()
```

How much does this save? We take 4 toy objects with 32 blocks per side, and time one training step with and without packing. The weights are nearly the same.

```python
from types import SimpleNamespace

from flow3d.core.conventions import cell_centers
from flow3d.core.device import set_seed
from flow3d.models.sparse.packing import PackedTransformer
from flow3d.models.sparse.shape_autoencoder import to_latent
from flow3d.models.sparse.tensor import from_dense
from flow3d.nn.positions import grid_positions
from flow3d.nn.set_transformer import SetTransformer
from flow3d.simple.toy_furniture import distance, random_furniture
from flow3d.train.profile import seconds

set_seed(0)
points = cell_centers(32).reshape(1, -1, 3).expand(4, -1, -1)
used = (distance(random_furniture(4, 0), points).abs() < 1 / 64).view(4, 32, 32, 32)
latent = to_latent(from_dense(torch.randn(4, 8, 32, 32, 32), used))
size, waves = SimpleNamespace(width=128, layers=4, heads=4), grid_positions(32, 128)
a, b, c = latent.coords.long().unbind(-1)
place = waves[(a * 32 + b) * 32 + c]
plain, packed = SetTransformer(8, 128, 4, 4), PackedTransformer(8, size, 32)
t = torch.rand(4)
steps = {
    "plain": lambda: plain(latent.tokens, t, None, latent.mask, place).sum().backward(),
    "packed": lambda: packed(latent.tokens, t, None, latent.mask, latent.coords).sum().backward(),
}
owner, wide, _, _ = packing_plan(latent.coords, latent.mask, 32)
tokens = {"plain": len(owner) / 4, "packed": len(set(zip(owner.tolist(), wide.tolist()))) / 4}
speed = {name: seconds(step, 3) for name, step in steps.items()}
for name, model in (("plain", plain), ("packed", packed)):
    weights = sum(w.numel() for w in model.parameters())
    print(f"{name:>7}: {tokens[name]:5.0f} tokens for an object, {weights / 1e6:.2f} M weights, "
          f"{speed[name] * 1000:5.0f} ms for one step")  # fmt: skip
print(f"packed is {speed['plain'] / speed['packed']:.1f} times as fast")
```

Expected output:

```text
  plain:  2255 tokens for an object, 1.21 M weights,   407 ms for one step
 packed:   597 tokens for an object, 1.23 M weights,    56 ms for one step
packed is 7.2 times as fast
```

Is anything lost? The generator must now decide about eight blocks at once. We trained the smoke recipe with and without packing, and tested both stages alone, with 64 photos of unseen toys:

| Overlap with the true object | Plain | Packed |
|---|---|---|
| Structure stage: which blocks are used | 0.53 | 0.26 |
| Detail stage, inside the true structure | 0.65 | 0.63 |

For the detail, packing is nearly free. For the structure, it is a disaster, and a network with four times the weights did not help (0.29). There, the whole object is only 64 tokens, and packing leaves eight. Each of them must hold an eighth of the object.

So we pack only the detail and the materials. We tried this, too: with the packed detail, the whole model made shapes about twice as fast. The F-score with the photo was 0.35 instead of 0.36, which is no real difference. At the pro size, the structure stage keeps its 4,096 small tokens, and gets a smaller network instead. **This is why we test an idea at a small size first.** Our first plan for the pro size packed every stage, and nobody would have seen the mistake before the money was gone.

In the settings, packing is one line: `generator.pack = 2`.

## Run every stage

Now the restaurant opens. We call the same functions as the command `flow3d speedrun`. But this lesson must finish in a few minutes, so each network gets only 40 steps. **The shapes will be bad, and that is fine.** We want to see the machine work, not the result.

```python
import tempfile
from pathlib import Path

from flow3d.cli.speedrun import check_data, table
from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load

runs = tempfile.TemporaryDirectory()


def new_run(name: str) -> RunFolder:
    """A fresh run folder. The settings are the smoke recipe with only a few steps."""
    return RunFolder.create(load("configs/smoke.toml", [f"run.name={name}"]), Path(runs.name))


first = new_run("first")
pipeline = Pipeline(first, "cpu", say=lambda text: None)
print("\n".join(check_data(pipeline)))
report = pipeline.run()
hours = first.report()["cost"]["stage_hours"]
print("\n".join(table({stage: 60 * h for stage, h in hours.items()})))
```

Expected output:

```text
200 shapes to learn from, 16 kept for the test
careful: only one split has stool
kinds: bed, chair, lamp, shelf, sofa, stool, table
  S0  read and check the data            0.1 min
  S1  structure autoencoder              0.0 min
  S2  shape autoencoder                  0.3 min
  S3  save latents and photo features    0.1 min
  S4  structure generator                0.1 min
  S5  detail generator                   0.1 min
  S6  materials and splats                     -
  S7  scores and report                  1.0 min
```

You see the time of each stage. S6 is empty, because this recipe makes only shapes. You can add its parts with `--add materials,splats`. They have their own cost, and the command shows it before it starts.

## Stop in the middle

A run of 24 hours *will* be interrupted: by a rented machine that disappears, by a power cut, or by you. So the speedrun saves every few minutes. But is a stopped and continued run as good as an unbroken one?

Good is not enough. It must be *the same*. We start a second run with the same settings, and press Ctrl+C in the middle of the detail generator. Our program does this by itself:

```python
import signal

from flow3d.core.runs import load_checkpoint

second = new_run("second")


def press_ctrl_c(text: str) -> None:
    """Listen to the messages of a run, and stop it at step 20 of the detail generator."""
    if text.strip().startswith("generator: step 20/"):
        print(text.strip(), "... Ctrl+C!")
        signal.raise_signal(signal.SIGINT)


signal.signal(signal.SIGINT, signal.default_int_handler)  # programs in the background ignore it
try:
    Pipeline(second, "cpu", say=press_ctrl_c).run()
except KeyboardInterrupt:
    print(f"the run is {second.state}, and {second.steps_done('generator')} steps are saved")
```

Expected output:

```text
generator: step 20/40, loss 1.7657 ... Ctrl+C!
the run is stopped, and 20 steps are saved
```

Now we go on, as `flow3d speedrun --continue` does. Then we compare every number of every network with the unbroken run:

```python
again = RunFolder(second.path)  # read everything from the disk, like a new program
Pipeline(again, "cpu", say=lambda text: "skipping" in text and print(text)).run()
largest = 0.0
for stage in ("autoencoder", "structure_autoencoder", "structure_generator", "generator"):
    ours, theirs = (load_checkpoint(run.checkpoint(stage))[0] for run in (first, again))
    gaps = [(ours[k].float() - theirs[k].float()).abs().max().item() for k in ours]
    largest = max(largest, *gaps)
print(f"largest difference in all weights: {largest}")
```

Expected output:

```text
  autoencoder: already trained, skipping
  structure_autoencoder: already trained, skipping
  structure_generator: already trained, skipping
largest difference in all weights: 0.0
```

The difference is zero. Finished stages were skipped, and the detail generator went on at step 20. This works because each step takes its random numbers from the seed and from its own number, and not from the steps before. You learned this in chapter 08.

## The report card

At the end, every run has a file `report.json`. It holds everything that another person needs to judge the run, or to repeat it:

```python
report = again.report()
print("size:       ", report["size"], "| seed:", report["seed"])
print("code:       ", report["code_version"])
print("categories: ", ", ".join(report["categories"]))
print("computer:   ", report["hardware"]["device"])
cost = report["cost"]
print("cost:       ", f"{cost['wall_hours'] * 60:.1f} minutes, US${cost['usd']}")
print("autoencoder:", f"F-score {report['autoencoder']['fscore_2pct']['mean']:.2f}")
print("generator:  ", f"photo F-score {report['generator']['photo_fscore']['mean']:.2f}, "
      f"coverage {report['generator']['coverage']['mean']:.2f}")  # fmt: skip
print("reused:     ", report["reused_parts"] or "nothing")
runs.cleanup()
```

Expected output:

```text
size:        smoke | seed: 0
code:        38ba8b239ed025a9635ecd445e4fa72a1a3a9315-changed
categories:  bed, chair, lamp, shelf, sofa, stool, table
computer:    Darwin arm64 cpu
cost:        1.3 minutes, US$0.0
autoencoder: F-score 0.54
generator:   photo F-score 0.11, coverage 0.50
reused:      nothing
```

The categories are a promise. This model knows seven kinds of furniture, and nothing else. The report says so, and the demo of chapter 22 says so on its page.

### The real smoke run

Now the same recipe with all its steps. This is what `flow3d speedrun --size smoke` made on a laptop without a graphics card:

![Eight new shapes, their closest training shapes, eight unseen shapes, and the same shapes after the autoencoder](images/smoke_run.png)

| | Result |
|---|---|
| Time, with preparing and scoring | 9 minutes, and the limit is 30 |
| F-score of the shape autoencoder | 0.99 |
| F-score of new shapes with the object in the photo | 0.30, with a range from 0.18 to 0.42 |
| Clean, closed meshes | All 16 |
| Copies of training shapes | None |

Look at the rows of the picture. You can name most of the new objects: a sofa, two shelves, a bed, a lamp. But their surfaces have lumps, one table has pillars on top, and one bed fell apart. That is what 1,000 steps with a small network can do.

Where is the largest loss? The autoencoder alone reaches 0.99, so it is not the problem. The generators are. Exercise 2 shows how to find out *which* generator.

## Which parts do we not train?

"From scratch" is a strong claim, so we say exactly what it means. The large sizes reuse one trained part, and the photo tools reuse a second one:

| Part | Why we reuse it | License | From scratch instead |
|---|---|---|---|
| DINOv2, the photo encoder | It learned from 142 million photos | Apache-2.0 | `--from-scratch-encoder` |
| BiRefNet, the background remover | You need it only for photos with a busy background | MIT | A photo in front of an even wall |

You train everything else yourself: both autoencoders, all generators, and the decoders for materials and splats. Let us check this in the settings:

```python
from flow3d.core.report import reused_parts

for size in sizes:
    for scratch in (False, True):
        parts = [part["id"] for part in reused_parts(recipe(size, scratch=scratch))]
        option = "--from-scratch-encoder" if scratch else ""
        print(f"{size:>8} {option:22} reuses {', '.join(parts) or 'nothing'}")
```

Expected output:

```text
   smoke                        reuses nothing
   smoke --from-scratch-encoder reuses nothing
baseline                        reuses image_encoder
baseline --from-scratch-encoder reuses nothing
     pro                        reuses image_encoder_base
     pro --from-scratch-encoder reuses nothing
```

How much worse is our own small encoder on real photos? We have not measured it yet. It needs two full runs that differ only in this part.

## How good can it get?

Let us be honest. Even the pro size is a small model for one kind of object. Here it stands beside well-known models. The numbers of the others come from their papers:

| Model | Knows | Weights of the generators | Training |
|---|---|---|---|
| Our smoke size | 7 kinds of toy furniture | 2 × about 1 million | Minutes on a laptop |
| Our baseline | 7 kinds of real furniture | 2 × 68 million | Plan: 1 day on one card |
| Our pro size | The same, with materials | 68 + 2 × 270 million | Plan: 2.6 card days |
| [Dora](https://arxiv.org/abs/2412.17808) | Almost everything | 390 million | 96 card days, and 64 for the autoencoder |
| [TripoSG](https://arxiv.org/abs/2502.06608) | Almost everything | Up to 4 billion | 3,360 card days, and 384 for the autoencoder |

So expect good furniture, and nothing else. For all kinds of objects, start from a finished open model, as in chapter 21. What you get here is different. You have full control, clear rights for every part, and you understand each line.

Also remember what is still missing: nobody has run our baseline or our pro size yet. Their times are plans, and their quality is unknown. When a real run exists, its report card will appear in the leaderboard.

## Share your result

Did you make a run that others should see? This command checks the report card and prepares an entry for the [leaderboard](../../LEADERBOARD.md):

```bash
uv run flow3d submit runs/speedrun-smoke/report.json --name my-first-speedrun
```

It only writes files on your computer. Look at them, and then decide whether to share them. Full folder names are shortened, because they often contain your own name.

## Before and after

| | Chapter 14 | The speedrun |
|---|---|---|
| Commands | One for each stage or idea | One |
| Bad data | You notice it after hours | Checked before the first step |
| Too little time or money | The run stops somewhere | It refuses at the start |
| 64 blocks per side | Up to sixteen times the work | The same number of tokens as with 32 |
| Time of each part | Only the training | Every stage, also preparing and scoring |

## The script

`script.py` compares the plan with your own card before you rent it for a day. It reads the recipe, and says which stages fit:

```bash
uv run python chapters/ch23_capstone/script.py --size baseline --gpu "RTX 3090"
```

```python
import argparse

from flow3d.cli.speedrun import LIMITS, recipe
from flow3d.train.budget import PLANNED, generator_hours
from flow3d.train.planner import CARDS


def main(argv: list[str] | None = None) -> bool:
    """Compare the planned hours of a size with what a card can do."""
    cards = {card.name: card for card in CARDS}
    parser = argparse.ArgumentParser(description="Does the speedrun fit on this card?")
    parser.add_argument("--size", default="baseline", choices=tuple(PLANNED))
    parser.add_argument("--gpu", default="RTX 4090", choices=tuple(cards))
    parser.add_argument("--workers", type=int, help="how many cards. Default: 1, or 8 at pro size")
    args = parser.parse_args(argv)
    workers = args.workers or (8 if args.size == "pro" else 1)
    card, plan = cards[args.gpu], dict(PLANNED[args.size])
    expected = {}
    for stage, (low, high) in generator_hours(recipe(args.size), card, workers).items():
        expected[stage] = (low * high) ** 0.5  # the middle of a range with a large factor
        print(f"{stage}: {low:5.1f} to {high:5.1f} h, planned {plan[stage]} h")
    total, (hours, usd) = sum((plan | expected).values()), LIMITS[args.size]
    cost = total * workers * card.usd
    print(f"everything: about {total:.1f} h and US${cost:.0f}. Limit: {hours:g} h and US${usd:g}")
    fits = total <= hours and cost <= usd
    print("It probably fits." if fits else "It probably does not fit.")
    return fits
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| "This run needs about 60 more hours" | The card is slower than planned, or another program uses it | Use a faster card, or accept a longer run with `--over-limit` |
| The detail is good, but [thin parts are missing](../../gallery/README.md#missing_thin_parts) | The structure generator learned too little | Give S4 more steps, and check it alone with `rough.png` |
| The rough shape is right, but [the surface has steps](../../gallery/README.md#stair_steps) | The shape autoencoder is the limit, not the generator | Look at the autoencoder F-score in the report first |
| [Only noise](../../gallery/README.md#pure_noise) after a continued run | The scale of the latents was not restored | Always continue with `--resume` or `--continue`, and never copy checkpoints by hand |
| After packing one more stage, whole parts are in the wrong place | The structure stage was packed, and has too few tokens now | Pack only the detail and the materials |
| The report says "OVER the limit" | Preparing and scoring also take time | Keep at least 2 hours spare, as in our plan |

## Going bigger

| | Smoke | Baseline | Pro |
|---|---|---|---|
| Cells per side | 64 | 256 | 512 |
| Tokens of an object | About 150 | About 3,000 | About 12,000, packed into 3,000 |
| Weights of the structure and the detail generator | 1 million each | 68 million each | 68 and 270 million |
| Computer | Any laptop | 1 card with 24 GB | 8 cards with 80 GB |
| Limit | 30 minutes | 24 hours, US$50 | 8 hours, US$300 |

## Recap

- The whole system is a chain of small models, and you have built each of them before.
- Plan the hours of every stage on paper, keep a reserve, and measure before you pay.
- One recipe with three sizes lets you find mistakes on a laptop, where they cost nothing.
- Packing eight tokens into one makes fine detail affordable, but it hurts where tokens are few.
- A run is trustworthy when it can be stopped, repeated and judged by its report card.

## Quiz

Answer first, then open the explanation.

**Question 1.** A run needs 22 hours, and the card costs US$2.50 an hour. The limits are 24 hours and 50 dollars. What happens?

- A. It fits, with 2 hours to spare
- B. It breaks the money limit
- C. It breaks the time limit

<details><summary>Show the answer</summary>

- A is wrong. This is true for the time only. Look at the money, too.
- B is right. 22 hours cost US$55. At this price, 50 dollars buy only 20 hours.
- C is wrong. 22 hours are less than 24.

Read again: [A budget for a day](#a-budget-for-a-day).

</details>

**Question 2.** Why does the pro size pack eight blocks into one wide token?

- A. Finer blocks would give about four times as many tokens, which costs far too much
- B. The autoencoder cannot store fine blocks
- C. Wide tokens need fewer weights

<details><summary>Show the answer</summary>

- A is right. Attention compares every token with every other one. After packing, their number is as small as at the baseline.
- B is wrong. The autoencoder keeps its fine blocks. Only the generator sees wide tokens.
- C is wrong. The number of weights stays nearly the same.

Read again: [Eight tokens in one](#eight-tokens-in-one).

</details>

**Question 3.** In a wide token, why does each seat say whether it is taken?

- A. To save memory
- B. To sort the seats
- C. An empty seat is filled with zeros, and zeros could also be a real value

<details><summary>Show the answer</summary>

- A is wrong. It is one more number for each seat, so it needs a little more memory.
- B is wrong. The place of a block decides its seat.
- C is right. Without this number, the network could not see the difference.

Read again: [Eight tokens in one](#eight-tokens-in-one).

</details>

**Question 4.** You stop a run at step 20 of 40 and continue it. What do you get?

- A. Nearly the same model
- B. Exactly the same model as without a stop
- C. A better model, because it had a break

<details><summary>Show the answer</summary>

- A is wrong. Good, but we ask for more. The lesson measured a difference of zero.
- B is right. Each step takes its random numbers from the seed and its own number. So it does not matter when it runs.
- C is wrong. The computer does not get tired.

Read again: [Stop in the middle](#stop-in-the-middle).

</details>

**Question 5.** Which parts does the baseline not train itself?

- A. The photo encoder
- B. The shape autoencoder
- C. The structure generator

<details><summary>Show the answer</summary>

- A is right. DINOv2 is reused, and the report card names it with its license.
- B is wrong. You train it yourself in stage S2.
- C is wrong. You train it yourself in stage S4.

Read again: [Which parts do we not train?](#which-parts-do-we-not-train).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch23.e1 | warm-up | Divide a budget, and find out what is left |
| ch23.e2 | warm-up | Find the weakest stage from a report card |
| ch23.e3 | core | Pack and unpack tokens in a flat world |
| ch23.e4 | core | Choose what to give up when the time is too short |
| ch23.e5 | stretch | Improve one stage of the speedrun, and prove it |

## Further reading

- [TRELLIS](https://arxiv.org/abs/2412.01506): the paper behind the two stages. It packs its detail tokens in the same way.
- [TRELLIS.2](https://arxiv.org/abs/2512.14692): much finer grids, with materials.
- [TripoSG](https://arxiv.org/abs/2502.06608): what a very large training needs, with many honest details.
- [Modded-NanoGPT](https://github.com/KellerJordan/modded-nanogpt): the speedrun for text models that inspired our leaderboard.
- [Papers and tools for this course](../../docs/resources.md): what to read next.
- [Beyond this course](../../docs/frontier.md): ideas that are too new for a lesson.

**You have reached the end.** You can now build, judge, share and extend a model that turns photos into 3D. What will you teach it?
