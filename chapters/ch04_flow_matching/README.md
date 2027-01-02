<!-- GENERATED from main.py: edit main.py, not this file -->
# Flow Matching from Scratch

*Last verified: 2026-12-25.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch04_flow_matching/main.ipynb), or on your own computer.

**In one sentence:** Flow matching trains a network to tell every noisy point which way to move, until random noise has become data.

**Everyday analogy:** Think of leaves on a river. You do not plan the trip of each leaf. You only need to know the current at every place, and the river does the rest.

## What you will build

You start with random dots. A small network pushes them, a little at a time, until they form a chair, a table or a lamp. At the end, the same few lines of code make 3D shapes.

![Noise goes into the model, the model gives arrows, and many small steps give data](images/overview.svg)

This is the heart of nearly every modern image, video and 3D generator. The big models use the loss and the sampler that you write here. Only their network is larger.

## At a glance

After this chapter you can:

- Turn random noise into data by following small arrows
- Train a network that predicts those arrows, in about ten lines of code
- Choose a sampler and a number of steps, and measure the error
- Steer the result with a label, and explain what guidance does
- Explain how flow matching and diffusion are related

| | |
|---|---|
| Read first | chapter 00, chapter 01 |
| Reading time | about 45 minutes |
| Computing time | about 1 minute on a laptop without a GPU |
| In Google Colab | up to 5 minutes, measured with a T4 |
| With the exercises | about 3 hours (estimate) |
| Memory and disk | 1 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (required) |

## A straight path from noise to data

**Flow matching** needs two things: a place to start and a place to arrive.

- The start is **noise**: numbers drawn at random from a bell curve. Making noise is easy.
- The end is data: the things we want more of, such as shapes.

We join one noise point to one data point with a straight line, called the **path**. The **time** `t` says how far along the path we are. At `t = 0` we stand on the noise. At `t = 1` we stand on the data.

In words: the point at time `t` is a mix of noise and data. In symbols:

$$x_t = (1 - t) \cdot noise + t \cdot data$$

Here $x_t$ is the mixed point, and $t$ is a number from 0 to 1.

Walking along a straight line at a steady speed means the arrow never changes. That arrow is the **velocity**:

$$v = data - noise$$

Here $v$ is the velocity: the whole trip from start to end.

### Work it out on paper

Take the noise point (0, 6) and the data point (6, 3).

- The velocity is (6 − 0, 3 − 6) = (6, −3).
- We walk in 3 equal steps, so each step moves us by one third of it: (2, −1).

| Step | Place before | Move | Place after |
|---|---|---|---|
| 1 | (0, 6) | (2, −1) | (2, 5) |
| 2 | (2, 5) | (2, −1) | (4, 4) |
| 3 | (4, 4) | (2, −1) | (6, 3) |

We arrive exactly at the data point. Now let the computer do the same.

The two functions below are the whole idea. `mix` finds the point at time `t`, and `velocity_target` gives the arrow. Each example in a batch has its own time. So `_spread` reshapes `t` from `(batch,)` to `(batch, 1, 1, ...)`, which lets it multiply data of any shape.

```python
import torch
import torch.nn.functional as F


def _spread(t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Give t, shape (batch,), extra dimensions of size 1, so that it multiplies `like`."""
    return t.view(-1, *[1] * (like.ndim - 1))


def mix(noise: torch.Tensor, data: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """The point at time t on the straight path. t = 0 is noise, t = 1 is data."""
    t = _spread(t, data)
    return (1 - t) * noise + t * data


def velocity_target(noise: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
    """The arrow that leads from the noise to the data."""
    return data - noise
```

Compare these lines with your paper.

```python
noise, data = torch.tensor([[0.0, 6.0]]), torch.tensor([[6.0, 3.0]])
velocity = velocity_target(noise, data)
print("velocity:", velocity.tolist()[0])

x = noise
for step in range(3):
    x = x + velocity / 3
    print(f"after step {step + 1}: {x.tolist()[0]}")

halfway = mix(noise, data, torch.tensor([0.5]))
print("mix at t = 0.5:", halfway.tolist()[0])
```

Expected output:

```text
velocity: [6.0, -3.0]
after step 1: [2.0, 5.0]
after step 2: [4.0, 4.0]
after step 3: [6.0, 3.0]
mix at t = 0.5: [3.0, 4.5]
```

## What the network learns

There is a catch. When we make something new, we know the noise but not the data. So we train a network to guess the arrow. It sees only the mixed point `x` and the time `t`.

Many paths cross at the same place, and each has its own arrow. No network can guess them all. It learns their average, and that turns out to be exactly right: if every place has the average arrow, the whole crowd still arrives in the right places.

### Work it out on paper

Let the data be two points on a line, −2 and +2, equally common.

**At the start.** A dot sits at `x = 0` when `t = 0`. It may travel to +2 or to −2, with equal chance. The average arrow is (2 + (−2)) / 2 = 0. The network says "too early to know".

**Halfway.** A dot sits at `x = 1` when `t = 0.5`. Two paths go through this place:

| Data | Noise it must come from | Arrow | How common is that noise? |
|---|---|---|---|
| +2 | (1 − 0.5 · 2) / 0.5 = 0 | +2 | very common: 0.399 |
| −2 | (1 + 0.5 · 2) / 0.5 = 4 | −6 | very rare: 0.0001 |

The common path wins. The average arrow is almost +2, so the dot is now sure where to go. Early arrows are undecided and later arrows are clear. This is how one noise dot picks one result.

### The loss

Training needs a loss: one number that says how wrong the network is. Ours is the squared difference between the guessed arrow and the true arrow, averaged over everything. It takes four steps:

1. Pick random noise for every data example.
2. Pick a random time for every example.
3. Mix them.
4. Compare the guess with `data - noise`.

A squared difference has a useful property: the best possible guess is the average. So we get the average arrow without ever computing it.

```python
def flow_loss(model, data: torch.Tensor, condition=None, t: torch.Tensor | None = None):
    """How wrong the arrows of `model` are, as one number.

    model(x, t, condition) must return an arrow for every number in x.
    """
    noise = torch.randn_like(data)
    if t is None:
        t = torch.rand(len(data), device=data.device)
    guess = model(mix(noise, data, t), t, condition)
    return F.mse_loss(guess, velocity_target(noise, data))
```

### Data: furniture made of dots

We start in two dimensions, because we can draw everything. Each shape is made of a few rectangles. We drop dots into them at random. A larger rectangle gets more dots.

The next cell makes the data. `points` has shape `(count, 2)` and `label` has shape `(count,)`.

```python
FURNITURE = {  # rectangles: left, right, bottom, top
    "chair": [(-1, -0.7, 0, 1.6), (-1, 1, -0.3, 0), (-1, -0.7, -1.5, -0.3), (0.7, 1, -1.5, -0.3)],
    "table": [(-1.6, 1.6, 0.4, 0.8), (-1.4, -1.1, -1.4, 0.4), (1.1, 1.4, -1.4, 0.4)],
    "lamp": [(-0.8, 0.8, 0.7, 1.5), (-0.1, 0.1, -1.2, 0.7), (-0.6, 0.6, -1.5, -1.2)],
}
NAMES = list(FURNITURE)


def furniture_points(count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Random dots inside random furniture, and the number of the furniture piece."""
    label = torch.randint(0, 3, (count,))
    points = torch.zeros(count, 2)
    for i, name in enumerate(NAMES):
        boxes = torch.tensor(FURNITURE[name])
        low, size = boxes[:, [0, 2]], boxes[:, [1, 3]] - boxes[:, [0, 2]]
        mine = label == i
        which = torch.multinomial(size.prod(dim=1), int(mine.sum()), replacement=True)
        points[mine] = low[which] + torch.rand(len(which), 2) * size[which]
    return points, label


def inside(points: torch.Tensor, label: torch.Tensor, slack: float = 0.1) -> torch.Tensor:
    """True for dots that lie in their own furniture piece, or at most `slack` outside it."""
    result = torch.zeros(len(points), dtype=torch.bool)
    for i, name in enumerate(NAMES):
        for left, right, bottom, top in FURNITURE[name]:
            x, y = points[:, 0], points[:, 1]
            hit = (x > left - slack) & (x < right + slack)
            hit &= (y > bottom - slack) & (y < top + slack)
            result |= hit & (label == i)
    return result
```

Look at the data before you train on it. This habit saves more time than any trick.

```python
from flow3d.core.device import set_seed
from flow3d.core.plots import line_plot, point_plot
from flow3d.core.show import show

set_seed(0)
points, label = furniture_points(3000)
panels = [("noise", torch.randn(1000, 2))]
panels += [(name, points[label == i]) for i, name in enumerate(NAMES)]
words = "Random dots, then dots in the form of a chair, a table and a lamp"
show(point_plot(panels), "data", words)
print("points:", tuple(points.shape), " labels:", tuple(label.shape))
```

![Random dots, then dots in the form of a chair, a table and a lamp](expected/images/data.png)

Expected output:

```text
points: (3000, 2)  labels: (3000,)
```

### A small network

The network gets the dot, the time and the label of the furniture. We hand it the time as waves of different speeds. A plain number between 0 and 1 is hard for a network to read finely.

The label has one extra value, `NOTHING`. It means "no label given". You will need it for guidance.

```python
import torch.nn as nn

NOTHING = 3  # labels 0, 1 and 2 are furniture


class ArrowNet(nn.Module):
    """Guesses an arrow for each 2D dot from its place, the time and a label."""

    def __init__(self, width: int = 192):
        super().__init__()
        self.register_buffer("speeds", 2.0 ** torch.arange(6))
        self.label = nn.Embedding(4, 16)  # each label becomes 16 learned numbers
        self.layers = nn.Sequential(
            nn.Linear(2 + 12 + 16, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, 2),
        )

    def forward(self, x, t, label=None):
        """x: (batch, 2), t: (batch,), label: (batch,). Returns arrows: (batch, 2)."""
        if label is None:
            label = torch.full((len(x),), NOTHING)
        waves = t[:, None] * self.speeds
        inputs = [x, waves.sin(), waves.cos(), self.label(label)]
        return self.layers(torch.cat(inputs, dim=-1))
```

Now the training loop. For one dot in ten we hide the label. So the network also learns what to do without one. The helper `drop_labels` does this.

```python
import torch


def drop_labels(label: torch.Tensor, nothing: int, rate: float = 0.1) -> torch.Tensor:
    """Replace a random share of the labels by the "no label" value."""
    hide = torch.rand(label.shape, device=label.device) < rate
    return torch.where(hide, torch.full_like(label, nothing), label)
```

The loop repeats five lines: get data, compute the loss, clear old gradients, compute new ones, and take a step. Chapter 01 explains each of them.

```python
def train(pick_times=None, steps: int = 4000, seed: int = 0) -> tuple[nn.Module, list]:
    """Train an ArrowNet. `pick_times(count)` can replace evenly spread times."""
    set_seed(seed)
    model, losses = ArrowNet(), []
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    fade = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-4)
    for _ in range(steps):
        points, label = furniture_points(1024)
        t = pick_times(1024) if pick_times else None
        loss = flow_loss(model, points, drop_labels(label, NOTHING), t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        fade.step()
        losses.append(loss.item())
    return model, losses


model, losses = train()
print(f"loss at the start: {sum(losses[:50]) / 50:.2f}")
print(f"loss at the end:   {sum(losses[-500:]) / 500:.2f}")
```

Expected output:

```text
loss at the start: 1.52
loss at the end:   1.08
```

The loss stops far above zero, and that is normal. Remember the crossing paths: the best guess is an average, and an average misses each single arrow. **So a flow-matching loss does not tell you how good the samples are.** Always look at samples.

## Walking from noise to data

**Sampling** means making something new. We start from fresh noise and follow the arrows from `t = 0` to `t = 1`. The arrows now change along the way, because the network becomes more certain. So we take many small steps.

**Euler's method** is the plainest way to walk. Look at the arrow where you stand. Take a short step along it. Repeat.

$$x_{new} = x + \Delta t \cdot v(x, t)$$

Here $\Delta t$ is the length of a step in time, and $v(x, t)$ is the arrow that the network gives at place $x$ and time $t$. With 4 steps, $\Delta t$ is 0.25. A dot at 1 with arrow 2 moves to 1 + 0.25 · 2 = 1.5.

**Heun's method** is more careful. It takes a trial step, looks at the arrow there too, and then walks along the average of both arrows. It needs two looks per step, but it follows bends much better.

Say the arrow is 2 here and 4 at the end of the trial step. Heun then moves by 0.25 · (2 + 4) / 2 = 0.75.

```python
import torch


@torch.no_grad()
def euler(model, noise: torch.Tensor, steps: int, condition=None) -> torch.Tensor:
    """Walk from noise to data in equal steps. One look at the model per step."""
    x = noise
    for i in range(steps):
        t = torch.full((len(x),), i / steps, dtype=x.dtype, device=x.device)
        x = x + model(x, t, condition) / steps
    return x


@torch.no_grad()
def heun(model, noise: torch.Tensor, steps: int, condition=None) -> torch.Tensor:
    """Like `euler`, but average the arrows at both ends of each step. Two looks per step."""
    x = noise
    for i in range(steps):
        t = torch.full((len(x),), i / steps, dtype=x.dtype, device=x.device)
        here = model(x, t, condition)
        trial = x + here / steps
        if i + 1 == steps:  # nothing lies beyond t = 1, so finish with a plain step
            return trial
        there = model(trial, t + 1 / steps, condition)
        x = x + (here + there) / 2 / steps
    return x
```

Watch the dots travel. We stop the walk at five moments.

```python
def walk(model, noise, label, stops=(0, 0.25, 0.5, 0.75, 1.0), steps=40):
    """Follow the arrows with Euler steps and keep the dots at some moments."""
    x, kept = noise, []
    for i in range(steps + 1):
        if any(abs(i / steps - s) < 1e-9 for s in stops):
            kept.append((f"t = {i / steps:.2f}", x, label))
        if i < steps:
            with torch.no_grad():
                x = x + model(x, torch.full((len(x),), i / steps), label) / steps
    return kept


set_seed(1)
label = torch.arange(3000) % 3
panels = walk(model, torch.randn(3000, 2), label)
show(point_plot(panels), "walk", "Dots move from a round cloud to three pieces of furniture")
made = panels[-1][1]
share_inside = inside(made, label).float().mean().item()
print(f"dots inside their own furniture piece: {share_inside:.0%}")
```

![Dots move from a round cloud to three pieces of furniture](expected/images/walk.png)

Expected output:

```text
dots inside their own furniture piece: 97%
```

### Check the samplers against an exact answer

Is our sampler right, or does it only look right? There is one case with a known answer. When the data follow a bell curve with average 3 and spread 0.5, the noise value `z` must end at exactly `3 + 0.5 * z`. The best arrow is also known, so we need no network.

```python
def bell_velocity(x, t, condition=None):
    """The exact average arrow for bell-curve data with average 3 and spread 0.5."""
    t = t[:, None]
    slope = (0.25 * t - (1 - t)) / ((1 - t) ** 2 + 0.25 * t**2)
    return 3 + slope * (x - 3 * t)


z = torch.linspace(-2, 2, 101, dtype=torch.float64)[:, None]
counts = [2, 4, 8, 16, 32, 64]
errors = {}
for name, sampler, looks in (("Euler", euler, 1), ("Heun", heun, 2)):
    ends = [sampler(bell_velocity, z, n) for n in counts]
    error = [(end - (3 + 0.5 * z)).abs().max().item() for end in ends]
    errors[name] = ([looks * n for n in counts], error)
    print(f"{name} error:", ", ".join(f"{n} steps {e:.4f}" for n, e in zip(counts, error)))
title = "Error against the exact answer"
chart = line_plot(errors, title, "looks at the model", "error", log=True)
show(chart, "errors", "Both errors fall with more looks, and the error of Heun falls faster")
```

Expected output:

```text
Euler error: 2 steps 0.6000, 4 steps 0.3189, 8 steps 0.1704, 16 steps 0.0886, 32 steps 0.0453, 64 steps 0.0229
Heun error: 2 steps 0.5200, 4 steps 0.1346, 8 steps 0.0298, 16 steps 0.0067, 32 steps 0.0016, 64 steps 0.0004
```

![Both errors fall with more looks, and the error of Heun falls faster](expected/images/errors.png)

Read the table from left to right. Twice the steps halve the error of Euler. For Heun, they divide it by about four.

One step of Heun costs two looks, so compare the lines in the chart at the same number of looks. Below about 8 looks, Euler is better. After that, Heun wins clearly.

## Which times to practice

Not every time is equally hard. At `t = 0` the best arrow is a rough average. At `t = 1` the picture is nearly done. The decisions happen in the middle.

So many models practice the middle more often. We draw a number from a bell curve and squeeze it into 0 to 1 with an S-shaped curve:

$$t = \frac{1}{1 + e^{-z}}$$

Here $z$ is a random number from a bell curve, and $e$ is about 2.718. For example, `z = 0` gives 1 / (1 + 1) = 0.5. And `z = 1.1` gives 1 / (1 + 0.33) = 0.75.

```python
import torch


def uniform_times(count: int, device=None) -> torch.Tensor:
    """Every time is equally likely."""
    return torch.rand(count, device=device)


def middle_times(count: int, device=None) -> torch.Tensor:
    """Times near 0.5 come up more often. Often called logit-normal sampling."""
    return torch.sigmoid(torch.randn(count, device=device))
```

Does it help here? We measure instead of guessing. Both models train for the same number of steps, from the same seeds.

```python
def score(model, seed: int = 5) -> float:
    """Share of new dots that land inside their own furniture piece."""
    set_seed(seed)
    label = torch.arange(6000) % 3
    return inside(heun(model, torch.randn(6000, 2), 20, label), label).float().mean().item()


for name, times in (("evenly spread", uniform_times), ("mostly middle", middle_times)):
    results = [score(train(times, steps=1000, seed=s)[0]) for s in (1, 2, 3)]
    print(f"{name}: " + ", ".join(f"{r:.1%}" for r in results))
```

Expected output:

```text
evenly spread: 86.5%, 86.7%, 86.1%
mostly middle: 91.0%, 90.2%, 89.1%
```

Three runs per row tell us how much luck is involved. Inside a row, the results differ by one or two points. Between the rows, the gap is about four points. So practicing the middle really helps here.

Always compare like this. A single run of each could have fooled us. And a trick that helps one problem may do nothing for yours.

## Guidance: following the label more strongly

A **condition** is extra information that steers the result, such as a label or a photo. Our network already gets a label. Still, some dots land between the pieces.

**Guidance** asks the network twice: once with the label, and once without it. The difference between the two arrows is what the label adds. We go further in that direction.

$$v = v_{without} + s \cdot (v_{with} - v_{without})$$

Here $s$ is the strength. With $s = 1$ we get the normal arrow. For example, without a label the arrow is 2 and with it 5. Strength 3 gives 2 + 3 · (5 − 2) = 11.

The function below wraps any model, so every sampler works unchanged. It joins both questions into one batch, which is faster than asking twice.

```python
def guided(model, nothing: int, strength: float):
    """Wrap a model so that it follows its label more strongly. Costs two looks per step."""
    if strength == 1.0:
        return model  # the normal arrow needs only one look

    def velocity(x: torch.Tensor, t: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        """The arrow without the label, plus `strength` times what the label adds."""
        both = torch.cat([label, torch.full_like(label, nothing)])
        with_label, without = model(torch.cat([x, x]), torch.cat([t, t]), both).chunk(2)
        return without + strength * (with_label - without)

    return velocity
```

We ask for chairs only, and raise the strength step by step.

```python
chairs, shares, panels = torch.zeros(2000, dtype=torch.long), {}, []
for strength in (0.0, 1.0, 3.0, 8.0):
    set_seed(2)
    made = heun(guided(model, NOTHING, strength), torch.randn(2000, 2), 30, chairs)
    shares[strength] = inside(made, chairs).float().mean().item()
    spread = made.std(dim=0).mean().item()
    print(f"strength {strength:g}: {shares[strength]:.0%} inside the chair, spread {spread:.2f}")
    panels.append((f"strength {strength:g}", made))
show(point_plot(panels), "guidance", "Dots for a chair with guidance strength 0, 1, 3 and 8")
```

Expected output:

```text
strength 0: 35% inside the chair, spread 0.82
strength 1: 97% inside the chair, spread 0.74
strength 3: 100% inside the chair, spread 0.69
strength 8: 100% inside the chair, spread 0.61
```

![Dots for a chair with guidance strength 0, 1, 3 and 8](expected/images/guidance.png)

Strength 0 ignores the label, so we see all furniture at once. Strength 1 already gives a chair, with a few stray dots. Strength 3 removes the stray dots, but the thick parts shrink to thin lines. At strength 8 even the lines break up.

Guidance buys accuracy and pays with variety. The "inside" number alone would call strength 8 perfect. The picture shows that it is not.

## How this relates to diffusion

You may know **diffusion** models. They also turn noise into data, and they are close relatives. The two families differ mainly in three choices:

| | Diffusion (classic) | Flow matching |
|---|---|---|
| Path | curved | straight |
| Network predicts | the noise | the arrow |
| Sampling | often adds new noise at each step | follows the arrows, no new noise |

The network's guess can be converted. When you know the place `x`, the time `t` and the arrow `v`, you also know both ends of the path:

$$noise = x - t \cdot v \qquad data = x + (1 - t) \cdot v$$

Check it with the numbers from the start. At `t = 0.5` we stood at (3, 4.5) with the arrow (6, −3). The noise is (3 − 3, 4.5 + 1.5) = (0, 6). The data is (3 + 3, 4.5 − 1.5) = (6, 3). Both are right.

The last function goes the other way. Some networks guess the clean data, and we turn that guess into an arrow. Close to `t = 1` it divides by a tiny number, so a limit keeps the result calm.

```python
def noise_from(x: torch.Tensor, velocity: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Where the path started."""
    return x - _spread(t, x) * velocity


def clean_from(x: torch.Tensor, velocity: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Where the path ends."""
    return x + (1 - _spread(t, x)) * velocity


def velocity_from_clean(x, clean, t, least: float = 0.05) -> torch.Tensor:
    """The arrow from x to a guess of the clean data."""
    return (clean - x) / (1 - _spread(t, x)).clamp(min=least)
```

## The same code in 3D

Nothing above depends on two dimensions. Now each example is a tiny 3D shape instead of a dot. A shape is a grid of 16 × 16 × 16 distances. We cut it into 64 blocks of 64 numbers, as in chapter 00. So `x` has shape `(batch, 64, 64)` instead of `(batch, 2)`.

The network comes ready-made from the simple pipeline, and chapter 05 opens it up. It guesses the clean shape. We wrap it with the function you have just seen.

```python
import argparse
from pathlib import Path

import torch

from flow3d.core import stages
from flow3d.core.fit import fit
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load
from flow3d.flow.paths import flow_loss, velocity_from_clean
from flow3d.flow.sampler import heun
from flow3d.flow.time_sampling import middle_times
from flow3d.simple.generator import TokenTransformer


class ShapeModel(torch.nn.Module):
    """A small transformer that guesses clean shapes, and answers with arrows."""

    def __init__(self, settings):
        super().__init__()
        g = settings.generator
        self.net = TokenTransformer(64, 64, g.width, g.layers, g.heads)

    def forward(self, x, t, condition=None):
        """x: (batch, 64 blocks, 64 numbers). t: (batch,). Returns arrows shaped like x."""
        return velocity_from_clean(x, self.net(x, t), t)
```

`main` reads the settings, trains with `flow_loss`, and samples with `heun`. The helper `fit` is the same loop as before, with saving and resuming added.

```python
def main(argv: list[str] | None = None):
    """Train on small 3D grids. Returns the new shapes and the training shapes."""
    parser = argparse.ArgumentParser(description="Flow matching on small 3D grids")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("changes", nargs="*", help="such as train.steps=100")
    args = parser.parse_args(argv)
    settings = load(args.config, args.changes)
    torch.manual_seed(settings.run.seed)
    shapes = stages.build("shape_source", settings.data.source, settings).items("train")
    coder = stages.build("autoencoder", "simple", settings)
    tokens = coder.encode(shapes).tokens  # (1000, 64, 64)

    def loss(model, step):
        """The loss on a random batch of shapes."""
        batch = tokens[torch.randint(0, len(tokens), (settings.train.batch_size,))]
        return flow_loss(model, batch, t=middle_times(len(batch)))

    folder = RunFolder.create(settings, args.runs)
    folder.set_state("running")
    model = fit(folder, "generator", ShapeModel(settings), loss, settings,
                settings.train.steps, "formula-shapes")
    folder.set_state("done")
    noise = torch.randn(8, 64, 64, generator=torch.Generator().manual_seed(4))
    made = coder.decode(stages.Latent(heun(model, noise, settings.sample.steps)))
    return made.values, shapes.values
```

Run it. It takes about a minute. We train on boxes only, because this run is very short.

```python
import tempfile

from flow3d.core.metrics import nearest_training_shape
from flow3d.core.pictures import GREY, make_sheet, shade

with tempfile.TemporaryDirectory() as runs:
    made, training = main(["--runs", runs])
best, which = nearest_training_shape(made, training)
near = shade(training[which], color=GREY)
rows = [("new shapes", shade(made)), ("nearest training shapes", near)]
show(make_sheet(rows), "shapes", "Eight new boxes above their nearest training shapes")
print(f"average overlap with the nearest training shape: {best.mean():.2f}")
```

Expected output:

```text
  generator: one-batch check passed (loss fell to 2%)
  generator: step 35/700, loss 2.1430
  generator: step 70/700, loss 0.3422
  generator: step 105/700, loss 0.2441
  generator: step 140/700, loss 0.1865
  generator: step 175/700, loss 0.1452
  generator: step 210/700, loss 0.1274
  generator: step 245/700, loss 0.1040
  generator: step 280/700, loss 0.0890
  generator: step 315/700, loss 0.0853
  generator: step 350/700, loss 0.0881
  generator: step 385/700, loss 0.0672
  generator: step 420/700, loss 0.0613
  generator: step 455/700, loss 0.0616
  generator: step 490/700, loss 0.0614
  generator: step 525/700, loss 0.0545
  generator: step 560/700, loss 0.0525
  generator: step 595/700, loss 0.0526
  generator: step 630/700, loss 0.0481
  generator: step 665/700, loss 0.0467
  generator: step 700/700, loss 0.0486
```

![Eight new boxes above their nearest training shapes](expected/images/shapes.png)

Expected output:

```text
average overlap with the nearest training shape: 0.90
```

You wrote the loss and the sampler once. They work for dots in a plane and for shapes in space. In chapter 07 they will work for compressed shapes, without any change.

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| Samples [look like noise](../../gallery/README.md#pure_noise), but the loss looks fine | The arrows point the wrong way: the target is `noise - data`, or the step has the wrong sign | Repeat the paper example with your code |
| The loss stops falling early and you think training failed | The best guess is an average, so the loss never reaches 0 | Look at samples, and compare losses only between similar runs |
| Samples are too smooth, or miss details | Too few sampling steps | Double the steps. If nothing changes, the network is the problem |
| Results are [too similar](../../gallery/README.md#all_alike), or colors and shapes look extreme | Guidance is too strong | Lower the strength until variety returns |
| Guidance makes everything worse | Labels were never hidden in training | Train with `drop_labels` |

## Going bigger

| | This chapter | 10 times bigger | 100 times bigger |
|---|---|---|---|
| Network | 80 thousand numbers | about 1 million (chapter 07) | 100 million and more (chapters 10 and 14) |
| Loss | `flow_loss` | the same | the same |
| Times | any choice works | mostly middle | mostly middle, moved toward noise for large shapes |
| Sampler | 20 to 40 steps | 25 to 50 steps | 25 steps, or 1 to 4 after chapter 19 |

## Recap

- Flow matching joins noise and data with a straight path, and the arrow along it is `data - noise`.
- A network learns the average arrow at every place and time, from a plain squared difference.
- Sampling follows the arrows from `t = 0` to `t = 1` in small steps.
- Guidance asks with and without the label, and exaggerates the difference.
- The same loss and sampler work for 2D dots, 3D grids and compressed shapes.

## Quiz

Answer first, then open the explanation.

**Question 1.** A noise point is at (2, 2) and its data point is at (4, 8). What is the velocity target at t = 0.3?

- A. (0.6, 1.8)
- B. (2, 6)
- C. (-2, -6)
- D. (2.6, 3.8)

<details><summary>Show the answer</summary>

- A is wrong. This is the way covered after 0.3 of the trip, not the arrow.
- B is right. The arrow is data minus noise, and it is the same at every time.
- C is wrong. The sign is swapped. This arrow leads from data to noise.
- D is wrong. This is the place at t = 0.3, not the arrow.

Read again: [A straight path from noise to data](#a-straight-path-from-noise-to-data).

</details>

**Question 2.** Your training loss stopped falling at 1.1, far above zero. What should you do first?

- A. Stop, because the training failed
- B. Make samples and look at them
- C. Raise the learning rate until the loss reaches zero

<details><summary>Show the answer</summary>

- A is wrong. The loss cannot reach zero, because many paths cross. A flat loss is normal.
- B is right. Only samples show whether the model works.
- C is wrong. No learning rate can remove the part that comes from crossing paths.

Read again: [What the network learns](#what-the-network-learns).

</details>

**Question 3.** You may look at the network only 40 times per sample. Which plan follows bends in the path best?

- A. 40 Euler steps
- B. 20 Heun steps
- C. 40 Heun steps

<details><summary>Show the answer</summary>

- A is wrong. This is allowed, but each step uses only the arrow at its start.
- B is right. Each Heun step costs two looks, so this uses 40, and its error is much smaller.
- C is wrong. This would cost 80 looks.

Read again: [Walking from noise to data](#walking-from-noise-to-data).

</details>

**Question 4.** Why do we hide the label for some training examples?

- A. To make training faster
- B. So that the network also knows the arrow without a label, which guidance needs
- C. To balance chairs, tables and lamps

<details><summary>Show the answer</summary>

- A is wrong. Hiding labels does not change the amount of work.
- B is right. Guidance compares the arrow with the label to the arrow without it.
- C is wrong. Hiding is random and does not depend on the kind of furniture.

Read again: [Guidance: following the label more strongly](#guidance-following-the-label-more-strongly).

</details>

**Question 5.** With strength 8, 100% of the dots are inside the chair. Why is the result still bad?

- A. The dots cover only small parts of the chair
- B. The network was trained too long
- C. The sampler used too few steps

<details><summary>Show the answer</summary>

- A is right. Accuracy went up, but variety went down. One number can hide this.
- B is wrong. The same network gives a good chair at strength 1.
- C is wrong. More steps do not bring the lost variety back.

Read again: [Guidance: following the label more strongly](#guidance-following-the-label-more-strongly).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch04.e1 | warm-up | Walk four steps on paper, then check them |
| ch04.e2 | core | Swap the direction of time, and explain what you see |
| ch04.e3 | core | Find the smallest number of steps that is good enough |
| ch04.e4 | stretch | Write a sampler that takes smaller steps near the start |

## Further reading

- [Stage 1: flow matching](../../docs/resources.md#stage-1-flow-matching) lists the best short courses and notes on this topic.
- [The big picture](../../docs/resources.md#2-the-big-picture) shows where flow matching sits in a 3D generator.
- [Efficiency techniques](../../docs/resources.md#8-efficiency-techniques) covers time sampling and few-step models.
