<!-- GENERATED from main.py: edit main.py, not this file -->
# Tensors and the Training Loop

*Last verified: 2026-12-25.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch01_training_loop/main.ipynb), or on your own computer.

**In one sentence:** Training means guessing, measuring the mistake, and turning every number in the model a little in the direction that makes the mistake smaller.

**Everyday analogy:** You stand on a foggy hill and want to reach the valley. You cannot see far, but you can feel the slope under your feet. So you take a small step downhill, again and again.

## What you will build

A small network that learns the form of a chair. You give it any point in space, and it tells you how far the chair is. To get there, you write the same training loop that every later chapter uses.

![A point goes into the network, the guess is compared with the truth, and the slope changes the network](images/loop.svg)

## At a glance

After this chapter you can:

- Read and predict the shape of a tensor
- Compute one learning step by hand, and check it with PyTorch
- Write a training loop that can be stopped and continued
- Recognize a wrong learning rate from its loss picture

| | |
|---|---|
| Read first | appendix A |
| Reading time | about 40 minutes |
| Computing time | about 1 minute on a laptop without a GPU |
| In Google Colab | up to 5 minutes, measured with a T4 |
| With the exercises | about 3.5 hours (estimate) |
| Memory and disk | 1 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (optional) |

## Tensors: boxes of numbers

A **tensor** is a box of numbers with a fixed form, called its **shape**. A list has one direction, a table has two, and our grids have three. Reading shapes is the most useful skill in this course. Most bugs are shape bugs.

| What | Shape | Example |
|---|---|---|
| One number | `()` | a loss |
| One point in 3D | `(3,)` | `[0.1, 0.5, -0.2]` |
| 100 points | `(100, 3)` | a point cloud |
| 8 grids | `(8, 32, 32, 32)` | a batch of shapes |

The first direction usually counts the examples. A group of examples that is processed together is a **batch**.

### Work it out on paper

How far are the points (3, 4) and (6, 8) from the origin?

1. Square every number: (9, 16) and (36, 64).
2. Add along each row: 25 and 100.
3. Take the square root: 5 and 10.

The shape changes on the way: `(2, 2)` → `(2, 2)` → `(2,)` → `(2,)`. The word `dim=1` below means: add along the second direction, so that this direction disappears.

```python
import torch

points = torch.tensor([[3.0, 4.0], [6.0, 8.0]])
squares = points**2
distance = squares.sum(dim=1).sqrt()
print("points ", tuple(points.shape), points.tolist())
print("squares", tuple(squares.shape), squares.tolist())
print("result ", tuple(distance.shape), distance.tolist())
```

Expected output:

```text
points  (2, 2) [[3.0, 4.0], [6.0, 8.0]]
squares (2, 2) [[9.0, 16.0], [36.0, 64.0]]
result  (2,) [5.0, 10.0]
```

PyTorch stretches small tensors to fit large ones. This is called **broadcasting**. Below, one center is subtracted from both points. The shapes `(2, 2)` and `(2,)` are lined up from the right.

```python
center = torch.tensor([1.0, 1.0])
print("points - center =", (points - center).tolist())
print("shape:", tuple((points - center).shape))
```

Expected output:

```text
points - center = [[2.0, 3.0], [5.0, 7.0]]
shape: (2, 2)
```

## One learning step by hand

The smallest possible model has one adjustable number, called a **weight** and written `w`. It guesses `w * x`. We want the guess 6 for the input 2. So the right weight is 3, but the model does not know that. It starts with `w = 1`.

**Step 1: guess.** 1 · 2 = 2.

**Step 2: measure the mistake.** The loss is the squared difference: (2 − 6)² = 16.

**Step 3: find the slope.** The **gradient** tells how fast the loss changes when the weight grows. For a squared difference it is:

$$slope = 2 \cdot (guess - target) \cdot x$$

Here $guess$ is the model's answer, $target$ is the right answer, and $x$ is the input. With our numbers: 2 · (2 − 6) · 2 = −16. The slope is negative, so a larger weight makes the loss smaller.

**Step 4: take a small step downhill.** The **learning rate** sets how small. We use 0.1:

$$w_{new} = w - rate \cdot slope = 1 - 0.1 \cdot (-16) = 2.6$$

Here $rate$ is the learning rate. The new guess is 2.6 · 2 = 5.2, and the new loss is (5.2 − 6)² = 0.64. One step took the loss from 16 to 0.64.

PyTorch finds slopes by itself. It writes down every calculation, and then walks back through the list. This is called **automatic differentiation**. `requires_grad=True` says "keep track of this number", and `backward()` walks back.

```python
w = torch.tensor(1.0, requires_grad=True)
loss = (w * 2 - 6) ** 2
loss.backward()
print(f"loss {loss.item():.2f}, slope {w.grad.item():.2f}")

with torch.no_grad():  # changing the weight is not part of the calculation
    w -= 0.1 * w.grad
print(f"new weight {w.item():.2f}, new loss {((w * 2 - 6) ** 2).item():.2f}")
```

Expected output:

```text
loss 16.00, slope -16.00
new weight 2.60, new loss 0.64
```

Does this work for calculations that are too long for paper? There is a simple test. Push the input a tiny bit up and down, and see how the output changes.

```python
def wild(x: torch.Tensor) -> torch.Tensor:
    """A long calculation with a slope that nobody wants to work out by hand."""
    return (torch.sin(3 * x) * torch.exp(-x) + x**3).sum()


x = torch.linspace(-1, 1, 5, dtype=torch.float64, requires_grad=True)
wild(x).backward()
tiny = 1e-5
pushed = [(wild(x + tiny * e) - wild(x - tiny * e)) / (2 * tiny) for e in torch.eye(5)]
print("backward:", [f"{g:.4f}" for g in x.grad.tolist()])
print("pushing: ", [f"{g:.4f}" for g in pushed])
```

Expected output:

```text
backward: ['-4.6896', '2.7445', '3.0000', '0.2737', '1.8555']
pushing:  ['-4.6896', '2.7445', '3.0000', '0.2737', '1.8555']
```

## How large should a step be?

The learning rate is the most important setting in training. Let us try three of them on our one-weight model. For this model, one step changes the distance to the right weight by the factor 1 − 8 · rate.

| Rate | Factor | What happens |
|---|---|---|
| 0.01 | 0.92 | Slow: 8% closer in each step |
| 0.1 | 0.2 | Good: 80% closer in each step |
| 0.26 | −1.08 | It jumps over the valley and lands higher each time |

```python
from flow3d.core.plots import line_plot
from flow3d.core.show import show


def descend(rate: float, steps: int = 30) -> list[float]:
    """The loss after every step for the one-weight model."""
    w, losses = 1.0, []
    for _ in range(steps):
        losses.append((w * 2 - 6) ** 2)
        w -= rate * 2 * (w * 2 - 6) * 2
    return losses


lines = {f"rate {r}": (range(30), descend(r)) for r in (0.01, 0.1, 0.26)}
chart = line_plot(lines, "Too small, good and too large", "step", "loss", log=True)
show(chart, "rates", "Three loss lines: one falls slowly, one falls fast, and one rises")
```

![Three loss lines: one falls slowly, one falls fast, and one rises](expected/images/rates.png)

Remember these three lines. You will see them again in every project. When the loss grows, lower the rate first.

## A network that knows a chair

One weight can only draw a straight line. A **network** uses many weights in layers. Each layer mixes its inputs, and then bends the result. Without the bend, two layers would only be one straight line again.

Our network takes a point in space, shape `(3,)`. It answers with one number: the signed distance to a chair. That is negative inside the chair and positive outside. So the whole chair will be stored in the weights.

First, the chair. It is made of six boxes, and the nearest box decides the distance.

```python
from flow3d.core.conventions import box_distance, cell_centers

CHAIR = torch.tensor([  # low corner, high corner
    [[-0.25, -0.05, -0.25], [0.25, 0.03, 0.25]],    # seat
    [[-0.25, 0.03, -0.25], [0.25, 0.50, -0.17]],    # back
    [[-0.25, -0.50, -0.25], [-0.17, -0.05, -0.17]],  # four legs
    [[0.17, -0.50, -0.25], [0.25, -0.05, -0.17]],
    [[-0.25, -0.50, 0.17], [-0.17, -0.05, 0.25]],
    [[0.17, -0.50, 0.17], [0.25, -0.05, 0.25]],
])


def chair_distance(points: torch.Tensor) -> torch.Tensor:
    """Signed distance from points (..., 3) to the chair, shape (...)."""
    return torch.stack([box_distance(points, low, high) for low, high in CHAIR]).amin(dim=0)


print("a point in the seat:   ", round(chair_distance(torch.tensor([0.0, 0.0, 0.0])).item(), 3))
print("a point above the seat:", round(chair_distance(torch.tensor([0.0, 0.2, 0.1])).item(), 3))
```

Expected output:

```text
a point in the seat:    -0.03
a point above the seat: 0.17
```

Now the network. A plain network is bad at sharp details. So we first turn each coordinate into waves of several speeds. `nn.Linear(a, b)` mixes `a` numbers into `b` numbers. `nn.SiLU()` is the bend.

```python
import torch.nn as nn


class ShapeNet(nn.Module):
    """Stores one shape: a point goes in, its signed distance comes out."""

    def __init__(self, width: int = 120, waves: int = 4):
        super().__init__()
        self.register_buffer("speeds", torch.pi * 2.0 ** torch.arange(waves))
        self.layers = nn.Sequential(
            nn.Linear(3 + 6 * waves, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, 1),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """points: (batch, 3). Returns distances: (batch,)."""
        angles = (points[:, :, None] * self.speeds).flatten(1)  # (batch, 3 * waves)
        inputs = torch.cat([points, angles.sin(), angles.cos()], dim=1)
        return self.layers(inputs)[:, 0]


net = ShapeNet()
print("numbers to learn:", sum(p.numel() for p in net.parameters()))
print("four points in, distances out:", tuple(net(torch.zeros(4, 3)).shape))
```

Expected output:

```text
numbers to learn: 32521
four points in, distances out: (4,)
```

### Overfit one batch first

Never start with a long run. First check that the model can learn one tiny batch by heart. If it cannot, there is a bug, and a long run would only waste your time. This check takes seconds, and it finds most mistakes.

Learning by heart is called **overfitting**. Here we want it. In a real training it is a problem, because the model then knows its examples, but nothing else.

```python
def chair_loss(model: nn.Module, points: torch.Tensor) -> torch.Tensor:
    """Average size of the mistake."""
    return (model(points) - chair_distance(points)).abs().mean()


torch.manual_seed(0)
net, few = ShapeNet(), torch.rand(64, 3) - 0.5
optimizer = torch.optim.AdamW(net.parameters(), lr=3e-3)
for step in range(301):
    loss = chair_loss(net, few)   # 1. guess, and measure the mistake
    optimizer.zero_grad()         # 2. forget the old slopes
    loss.backward()               # 3. find the new slopes
    optimizer.step()              # 4. move every weight a little
    if step % 100 == 0:
        print(f"step {step:3d}: loss {loss.item():.4f}")
```

Expected output:

```text
step   0: loss 0.1443
step 100: loss 0.0066
step 200: loss 0.0059
step 300: loss 0.0030
```

The loss falls close to zero, so the code works. These four lines are the **training loop**. The **optimizer** moves the weights. AdamW gives each weight its own step length, which works better than one fixed rate.

## A loop that survives a crash

Real runs take hours. Laptops go to sleep, and power fails. So a good loop saves its state from time to time, and continues from there.

What do we have to save? The weights alone are not enough. The optimizer remembers past slopes, and we also need the step number. The next two functions save and load all of it. They use a `RunFolder`, which writes each file completely or not at all.

```python
from collections.abc import Callable

import torch
import torch.nn as nn

from flow3d.core.runs import RunFolder


def save_state(folder: RunFolder, name: str, step: int, model: nn.Module, optimizer) -> None:
    """Save the weights, and what the optimizer remembers about each of them."""
    tensors = {f"model.{k}": v for k, v in model.state_dict().items()}
    for i, memory in optimizer.state_dict()["state"].items():
        tensors |= {f"optimizer.{i}.{k}": torch.as_tensor(v) for k, v in memory.items()}
    folder.save(name, step, tensors, "none")


def load_state(folder: RunFolder, name: str, model: nn.Module, optimizer) -> int:
    """Load a saved state into the model and optimizer. Returns the step to continue with."""
    tensors, facts = folder.load(name)
    weights, memory = {}, {}
    for key, value in tensors.items():
        kind, rest = key.split(".", 1)
        if kind == "model":
            weights[rest] = value
        else:
            i, k = rest.split(".", 1)
            memory.setdefault(int(i), {})[k] = value
    model.load_state_dict(weights)
    optimizer.load_state_dict({**optimizer.state_dict(), "state": memory})
    return int(facts["step"])
```

Now the loop itself. `loss(model, step)` receives the step number, so it can pick the same batch again after a restart. That makes a continued run end with exactly the same weights as an unbroken one.

```python
def train(
    model: nn.Module,
    loss: Callable[[nn.Module, int], torch.Tensor],
    steps: int,
    lr: float,
    folder: RunFolder | None = None,
    name: str = "model",
    save_every: int = 500,
) -> list[float]:
    """Train a model and return the loss of every step. With a folder it saves and continues."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    start, losses = 0, []
    if folder is not None and folder.checkpoint(name).exists():
        start = load_state(folder, name, model, optimizer)
    for step in range(start, steps):
        value = loss(model, step)
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
        losses.append(value.item())
        done = step + 1
        if folder is not None and (done % save_every == 0 or done == steps):
            folder.log(name, done, loss=value.item())
            save_state(folder, name, done, model, optimizer)
    return losses
```

Let us prove it. We train once without a break. Then we train again, pull the plug in the middle, and continue. Both must give the same answer.

```python
import tempfile
from pathlib import Path

from flow3d.core.runs import RunFolder
from flow3d.core.settings import from_dict


def small_loss(model, step):
    """A small batch that depends only on the step number."""
    points = torch.rand(256, 3, generator=torch.Generator().manual_seed(step)) - 0.5
    return chair_loss(model, points)


def unlucky_loss(model, step):
    """The same, but the power fails at step 70."""
    if step == 70:
        raise RuntimeError("power cut")
    return small_loss(model, step)


with tempfile.TemporaryDirectory() as root:
    torch.manual_seed(1)
    whole = ShapeNet(32)
    train(whole, small_loss, steps=100, lr=3e-3)
    torch.manual_seed(1)
    broken = ShapeNet(32)
    folder = RunFolder.create(from_dict({"run": {"seed": 1}}), Path(root))
    try:
        train(broken, unlucky_loss, steps=100, lr=3e-3, folder=folder, save_every=20)
    except RuntimeError as problem:
        print("stopped:", problem)
    rest = train(broken, small_loss, steps=100, lr=3e-3, folder=folder, save_every=20)
    print("steps after the restart:", len(rest))
    probe = torch.rand(5, 3) - 0.5
    print("exactly the same answers:", torch.equal(whole(probe), broken(probe)))
```

Expected output:

```text
stopped: power cut
steps after the restart: 40
exactly the same answers: True
```

## Train the chair

Everything comes together in one small program. It is also the file `script.py`, which you can start from a terminal. More points lie near the surface than far from it, because that is where the details are.

```python
import argparse
from pathlib import Path

import torch

from flow3d.core.conventions import box_distance, cell_centers
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load
from flow3d.train.loop import train
```

The program needs the chair and the network from above. In `script.py` they appear again, so that the file works on its own.

```python
CHAIR = torch.tensor([
    [[-0.25, -0.05, -0.25], [0.25, 0.03, 0.25]], [[-0.25, 0.03, -0.25], [0.25, 0.50, -0.17]],
    [[-0.25, -0.50, -0.25], [-0.17, -0.05, -0.17]], [[0.17, -0.50, -0.25], [0.25, -0.05, -0.17]],
    [[-0.25, -0.50, 0.17], [-0.17, -0.05, 0.25]], [[0.17, -0.50, 0.17], [0.25, -0.05, 0.25]],
])


def chair_distance(points: torch.Tensor) -> torch.Tensor:
    """Signed distance from points (..., 3) to the chair, shape (...)."""
    return torch.stack([box_distance(points, low, high) for low, high in CHAIR]).amin(dim=0)


class ShapeNet(torch.nn.Module):
    """Stores one shape: a point goes in, its signed distance comes out."""

    def __init__(self, width: int = 120, waves: int = 4):
        super().__init__()
        self.register_buffer("speeds", torch.pi * 2.0 ** torch.arange(waves))
        sizes, layers = [3 + 6 * waves, width, width, width], []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [torch.nn.Linear(a, b), torch.nn.SiLU()]
        self.layers = torch.nn.Sequential(*layers, torch.nn.Linear(width, 1))

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """points: (batch, 3). Returns distances: (batch,)."""
        angles = (points[:, :, None] * self.speeds).flatten(1)
        return self.layers(torch.cat([points, angles.sin(), angles.cos()], dim=1))[:, 0]
```

`main` prepares a pool of points once. Then every step takes a random batch from the pool. The pool has the shape `(200000, 3)`.

```python
def main(argv: list[str] | None = None):
    """Train a network to store the chair. Returns the network and its losses."""
    parser = argparse.ArgumentParser(description="Store a chair in a small network")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("changes", nargs="*", help="such as train.steps=500")
    args = parser.parse_args(argv)
    s = load(args.config, args.changes)
    torch.manual_seed(s.run.seed)
    points = torch.rand(200_000, 3) - 0.5
    near = points[chair_distance(points).abs() < 0.05]
    points = torch.cat([points[: len(near)], near])  # half everywhere, half near the surface
    truth = chair_distance(points)

    def loss(model, step):
        """Average mistake on a batch that depends only on the step."""
        source = torch.Generator().manual_seed(step)
        pick = torch.randint(0, len(points), (s.train.batch_size,), generator=source)
        return (model(points[pick]) - truth[pick]).abs().mean()

    folder = RunFolder.create(s, args.runs)
    folder.set_state("running")
    model = ShapeNet(s.generator.width)
    losses = train(model, loss, s.train.steps, s.optim.lr, folder)
    folder.set_state("done")
    print(f"loss: {losses[0]:.4f} at the start, {losses[-1]:.4f} at the end")
    return model, losses
```

Run it, and ask the network for the distance at every cell of a fine grid. If it has learned the chair, we can draw the chair from the network alone. It takes less than a minute.

```python
import numpy as np

from flow3d.core.metrics import overlap
from flow3d.core.pictures import BLUE, GREY, make_sheet, shade

with tempfile.TemporaryDirectory() as runs:
    model, losses = main(["--runs", runs])

centers = cell_centers(64)  # (64, 64, 64, 3)
with torch.no_grad():
    learned = torch.cat([model(p) for p in centers.reshape(-1, 3).split(50_000)])
learned, true = learned.view(1, 64, 64, 64), chair_distance(centers)[None]
match = overlap(learned, true).item()
print(f"overlap with the true chair: {match:.2f}")
pictures = np.concatenate([shade(true, 256, color=GREY), shade(learned, 256, color=BLUE)])
rows = [("true chair, and the network's chair", pictures)]
words = "The true chair in grey, and the chair stored in the network in blue"
show(make_sheet(rows), "chair", words)
```

Expected output:

```text
loss: 0.0941 at the start, 0.0035 at the end
overlap with the true chair: 0.91
```

![The true chair in grey, and the chair stored in the network in blue](expected/images/chair.png)

The chair now lives in the weights. There is no mesh and no grid in the network, only numbers. Chapter 09 uses the same idea for thousands of shapes at once.

### Read the loss picture

Single losses jump around, because every batch is different. So we also draw an average over 50 steps.

```python
smooth = torch.tensor(losses).unfold(0, 50, 1).mean(dim=1).tolist()
middle = range(25, 25 + len(smooth))
lines = {"each step": (range(len(losses)), losses), "average of 50": (middle, smooth)}
chart = line_plot(lines, "Storing a chair", "step", "loss", log=True)
show(chart, "loss", "The loss falls quickly at first, and then more and more slowly")
```

![The loss falls quickly at first, and then more and more slowly](expected/images/loss.png)

| What you see | What it means |
|---|---|
| Falls quickly, then slowly | Healthy |
| Falls very slowly from the start | The learning rate is too small |
| Rises, or becomes `nan` | The learning rate is too large |
| Flat from the first step | A bug: no slope reaches the weights |

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| The loss never changes | `optimizer.step()` or `loss.backward()` is missing | Compare with the four lines of the loop |
| The loss jumps up again and again | Old slopes pile up, because `zero_grad()` is missing | Clear the slopes before every `backward()` |
| `size of tensor a must match size of tensor b` | Two shapes do not fit | Print both shapes, and line them up from the right |
| The loss is wrong, but there is no error | `(100,)` minus `(100, 1)` broadcasts to `(100, 100)` | Check that the shapes are equal before you subtract |
| Results differ after a restart | The optimizer state or the step was not saved | Save all three parts, as `save_state` does |

## Going bigger

| | This chapter | 10 times bigger | 100 times bigger |
|---|---|---|---|
| Weights | 33 thousand | About 1 million (chapter 07) | 60 million and more (chapter 10) |
| Loop | The same four lines | The same, on a graphics card | The same, plus lower precision (chapter 08) |
| Saving | Every 500 steps | Every few minutes | Every 15 minutes at most, to a safe place |

## Recap

- A tensor is a box of numbers, and its shape tells you what each direction means.
- The gradient says how the loss changes with each weight, and PyTorch finds it for you.
- The learning rate sets the step length: too small is slow, and too large blows up.
- The training loop has four lines: loss, clear slopes, new slopes, step.
- Overfit one batch before every long run, and save everything you need to continue.

## Quiz

Answer first, then open the explanation.

**Question 1.** `x` has the shape (8, 100, 3). What is the shape of `x.sum(dim=1)`?

- A. (8, 100)
- B. (8, 3)
- C. (100, 3)

<details><summary>Show the answer</summary>

- A is wrong. This would be the result of `dim=2`.
- B is right. Direction 1 has size 100, and it disappears.
- C is wrong. This would be the result of `dim=0`.

Read again: [Tensors: boxes of numbers](#tensors-boxes-of-numbers).

</details>

**Question 2.** The slope of the loss for a weight is +4. What should training do with this weight?

- A. Make it larger
- B. Make it smaller
- C. Leave it alone

<details><summary>Show the answer</summary>

- A is wrong. A positive slope means that a larger weight gives a larger loss.
- B is right. We step against the slope, so the weight goes down.
- C is wrong. Only a slope of 0 leaves the weight where it is.

Read again: [One learning step by hand](#one-learning-step-by-hand).

</details>

**Question 3.** Your loss grows from 0.5 to 80 within 20 steps. What do you try first?

- A. Train longer
- B. Use a larger network
- C. Lower the learning rate

<details><summary>Show the answer</summary>

- A is wrong. The steps jump over the valley. More of them make it worse.
- B is wrong. The size of the network is not the problem here.
- C is right. A growing loss is the clearest sign of steps that are too long.

Read again: [How large should a step be?](#how-large-should-a-step-be).

</details>

**Question 4.** Why do we overfit one tiny batch before a long run?

- A. It gives the network a good start
- B. It finds bugs within seconds
- C. It makes the long run faster

<details><summary>Show the answer</summary>

- A is wrong. We throw this network away and start again.
- B is right. If a network cannot learn 64 points by heart, something is broken.
- C is wrong. The long run takes as long as before. But you do not run it in vain.

Read again: [Overfit one batch first](#overfit-one-batch-first).

</details>

**Question 5.** Which three things must be saved to continue a run exactly?

- A. The weights, the optimizer's memory and the step number
- B. The weights, the training data and the loss
- C. The weights, the learning rate and the code

<details><summary>Show the answer</summary>

- A is right. With these three, the next step is the same as without a break.
- B is wrong. The data can be loaded again, and the loss is only a result.
- C is wrong. These are in the settings and in git. The optimizer's memory is missing here.

Read again: [A loop that survives a crash](#a-loop-that-survives-a-crash).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch01.e1 | warm-up | Do one learning step on paper |
| ch01.e2 | warm-up | Predict the shapes of five results |
| ch01.e3 | core | Find the wrong learning rate from its loss picture |
| ch01.e4 | core | Repair a broken training loop |
| ch01.e5 | stretch | Find slopes without `backward()` |

## Further reading

- [Start here](../../docs/resources.md#1-start-here) has gentle first steps into deep learning for 3D.
- [3D basics](../../docs/resources.md#stage-0-3d-basics) links to distance formulas for many more shapes.
- [Learning path](../../docs/resources.md#4-learning-path) shows what comes after this chapter.
