<!-- GENERATED from main.py: edit main.py, not this file -->
# Planning Bigger Models

*Last verified: 2026-12-27.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch20_scaling/main.ipynb), or on your own computer.

**In one sentence:** We predict what a training will cost before we pay for it, and share the work between several graphics cards without changing the result.

**Everyday analogy:** Before you cook for a hundred guests, you cook for four and take the time. Then you do the sums for the large pot. And you learn that two cooks are faster than one, but not if they talk all day.

## What you will build

A planner, `flow3d plan`. Give it a card and a budget, and it suggests a way, a model size, a number of objects, a time and a cost. You will also build the part that lets several cards train one model: `flow3d train generator --workers 2`.

![A small test gives a speed, the planner turns it into a plan, and several workers share the training](images/overview.svg)

## At a glance

After this chapter you can:

- Estimate the time, the memory and the cost of a training before you pay for it
- Predict the loss of a larger model from a few small tests
- Train one model with several workers, and get the same result as with one
- Pack a large data set so that no worker has to wait
- Decide whether to use, fine-tune or build a model

| | |
|---|---|
| Read first | chapter 07, chapter 08, chapter 11 |
| Reading time | about 45 minutes |
| Computing time | about 1 minute on a laptop without a GPU |
| In Google Colab | 6 to 20 minutes, measured with a T4 |
| With the exercises | about 4 hours, or 6 hours with the full-size work on a graphics card (estimate) |
| Memory and disk | 2 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (required) |

## What does one step cost?

The time of a training depends on three things: how much there is to calculate, how fast the card is, and how well we keep it busy. We begin with the first, because we can work it out without any computer.

Nearly all the work of a transformer is matrix multiplication. Take a row of `a` numbers and turn it into `b` numbers. Each of the `b` results needs `a` multiplications and `a` additions. So this costs 2 · a · b operations. A card with "100 teraflops" does 100 million million such operations in a second.

### Work it out on paper

One block of a tiny transformer: 8 tokens, and a width of 4.

1. *Prepare to look.* Each token gets a query, a key and a value, and at the end the answers are mixed. These are 4 matrices of 4 x 4. For 8 tokens: 8 · 4 · (2 · 4 · 4) = 1,024 operations.
2. *Look.* Each token compares itself with all 8 tokens: 8 · 8 · (2 · 4) = 512. Then it adds up the values, for the same price again. Together 1,024.
3. *Think.* From width 4 to 16 and back: 8 · (2 · 4 · 16 + 2 · 16 · 4) = 2,048.

The sum is 4,096 operations for one shape. In training, the backward pass costs about twice as much as the forward pass. So one training step costs about 3 · 4,096 = 12,288 operations for each shape.

As a formula, with N tokens and the width W, one block needs 24 · N · W² + 4 · N² · W operations. Look at what grows quickly. Twice the width costs four times as much. Twice the tokens cost two to four times as much.

Here is the same in code. A model that looks at a photo has one more part in each block:

```python
import math
from dataclasses import dataclass

BACKWARD = 3  # a training step costs about as much as three forward passes


def operations(width: int, layers: int, tokens: int, other: int = 0, other_width: int = 0) -> float:
    """Operations to send one shape through a transformer once. other: tokens of a photo."""
    look = 8 * tokens * width**2 + 4 * tokens**2 * width
    think = 16 * tokens * width**2
    photo = 4 * tokens * width**2 + 4 * other * other_width * width + 4 * tokens * other * width
    return layers * (look + think + (photo if other else 0))
```

Do we trust our own formula? PyTorch can count the operations of a real network. We compare both for the paper example and for two networks of our course:

```python
import torch
from torch.utils.flop_counter import FlopCounterMode

from flow3d.nn.set_transformer import SetTransformer
from flow3d.train.planner import operations

print(f"on paper: {operations(4, 1, 8):,.0f} operations\n")
print(f"{'width':>5}{'layers':>8}{'tokens':>8}{'photo':>7}{'formula':>16}{'PyTorch':>16}")
for width, layers, tokens, photo in ((128, 4, 64, 0), (576, 8, 512, 65)):
    model = SetTransformer(8, width, layers, 4, other=384 if photo else 0)
    seen = torch.zeros(1, photo, 384) if photo else None
    with FlopCounterMode(display=False) as counter, torch.no_grad():
        model(torch.zeros(1, tokens, 8), torch.zeros(1), seen)
    ours = operations(width, layers, tokens, photo, 384)
    print(f"{width:5}{layers:8}{tokens:8}{photo:7}{ours:16,.0f}{counter.get_total_flops():16,.0f}")
```

Expected output:

```text
on paper: 4,096 operations

width  layers  tokens  photo         formula         PyTorch
  128       4      64      0     109,051,904     110,149,632
  576       8     512     65  43,956,043,776  43,998,068,736
```

The difference is about one percent. We left out a few small layers, such as the one that reads the clock.

## From operations to hours

Now divide by the speed of the computer. But by which speed? The number on the box is the *peak*: what a card could do if it never had to wait. Real training reaches only a part of it. So we measure instead. We time one training step, and calculate how many operations per second that was:

```python
def measured_speed(
    width: int, layers: int, tokens: int = 64, batch: int = 32, device="cpu"
) -> tuple[float, float]:
    """Seconds for one training step on this computer, and operations per second."""
    import torch

    from flow3d.nn.set_transformer import SetTransformer
    from flow3d.train.profile import seconds

    model = SetTransformer(8, width, layers, 4).to(device)
    optimizer = torch.optim.AdamW(model.parameters())
    x, t = torch.randn(batch, tokens, 8, device=device), torch.rand(batch, device=device)

    def step() -> None:
        """Forward, backward, and one move of the weights."""
        optimizer.zero_grad()
        model(x, t).square().mean().backward()
        optimizer.step()

    time = seconds(step, 5, device)
    return time, BACKWARD * batch * operations(width, layers, tokens) / time
```

We measure a middle-sized model, and predict the time of others from it. Then we measure those, too, and compare. The first row is a very small model.

```python
from flow3d.core.device import set_seed
from flow3d.train.planner import BACKWARD, measured_speed

set_seed(0)
_, speed = measured_speed(192, 4)
print(f"measured with width 192: {speed / 1e9:.0f} billion operations per second\n")
print(f"{'model':>22}{'predicted':>13}{'measured':>12}{'ratio':>8}")
timing = {}
for width, layers, tokens in ((24, 2, 64), (128, 4, 256), (256, 4, 64), (256, 6, 128)):
    guess = BACKWARD * 32 * operations(width, layers, tokens) / speed
    real, _ = measured_speed(width, layers, tokens)
    timing[width, layers, tokens] = real / guess
    name = f"{width} x {layers}, {tokens} tokens"
    print(f"{name:>22}{guess * 1000:10.1f} ms{real * 1000:9.1f} ms{real / guess:8.1f}")
```

Expected output:

```text
measured with width 192: 634 billion operations per second

                 model    predicted    measured   ratio
     24 x 2, 64 tokens       0.4 ms      5.9 ms    15.3
   128 x 4, 256 tokens      81.3 ms     72.8 ms     0.9
    256 x 4, 64 tokens      63.5 ms     46.1 ms     0.7
   256 x 6, 128 tokens     198.3 ms    134.1 ms     0.7
```

For the larger models, the prediction is good enough to plan with. We promise no more than "right within a factor of 2".

The tiny model is a different story. It takes many times longer than predicted. Its matrices are so small that the computer spends its time on starting each job, not on doing it. So never measure the speed with a toy: **test with a model that is close to the real one.**

### Cards that you do not have yet

For a card that you want to rent, we need the number on the box, and a careful guess for the real share. The peaks below are for half precision, from the data sheets. The prices are typical offers from November and December 2026. They change every week, and offers for the same card differ by a factor of 2 or more.

```python
@dataclass(frozen=True)
class Card:
    """A graphics card: its memory, its peak speed and a typical price."""

    name: str
    memory_gb: float
    peak: float  # operations per second with half precision (bf16)
    usd: float  # rent for one hour
    share: tuple[float, float] = (0.15, 0.45)  # of the peak that real training reaches


CARDS = [
    Card("RTX 3090", 24, 71e12, 0.25),
    Card("RTX 4090", 24, 165e12, 0.48),
    Card("RTX 5090", 32, 209e12, 0.72),
    Card("A100", 80, 312e12, 1.94),
    Card("H100", 80, 989e12, 3.92),
]


def training_hours(work: float, shapes: float, card: Card) -> tuple[float, float]:
    """The shortest and the longest time that we expect. work: operations for one shape."""
    fastest = BACKWARD * work * shapes / card.peak / 3600
    return fastest / card.share[1], fastest / card.share[0]
```

Try it with the full-size photo model of chapter 11: width 576, 8 layers, 512 vectors and 65 tokens for the photo. It learns for 100,000 steps with 64 shapes each.

```python
from flow3d.train.planner import CARDS, training_hours

work = operations(576, 8, 512, 65, 384)
for card in CARDS:
    low, high = training_hours(work, 100_000 * 64, card)
    print(f"{card.name:>8}: {low:5.1f} to {high:5.1f} hours, "
          f"US${low * card.usd:5.2f} to US${high * card.usd:5.2f}")  # fmt: skip
```

Expected output:

```text
RTX 3090:   7.3 to  22.0 hours, US$ 1.83 to US$ 5.50
RTX 4090:   3.2 to   9.5 hours, US$ 1.52 to US$ 4.55
RTX 5090:   2.5 to   7.5 hours, US$ 1.79 to US$ 5.38
    A100:   1.7 to   5.0 hours, US$ 3.24 to US$ 9.72
    H100:   0.5 to   1.6 hours, US$ 2.06 to US$ 6.19
```

The range is wide, and that is honest. Nobody has run this training yet. As soon as you have the card, measure for two minutes, and the range gets much smaller: `flow3d plan --gpu here` does this.

Notice also that the expensive card is not the expensive choice. An H100 costs eight times as much per hour as an RTX 4090. But it is about six times as fast, so the bill grows much less than the price per hour.

## Small tests predict larger ones

We can predict the time. Can we also predict the *quality*? Large laboratories do this for every big model. They train a row of small models and draw a line through the results.

Such a line is called a **scaling law**. The surprise is its form. When the width doubles, the loss falls by about the same *factor* each time. On paper where each step to the right and up means "times two", this is a straight line.

### Work it out on paper

A model of width 32 has a loss of 0.8, and one of width 64 has a loss of 0.4. The width doubled, and the loss halved. So we expect 0.2 for width 128, and 0.1 for width 256. As a formula, the loss is 25.6 / width.

The function below finds the best line for any number of tests:

```python
def predict(sizes: list[float], losses: list[float], size: float) -> float:
    """The loss at another size, from a straight line through the logarithms."""
    x, y = [math.log(s) for s in sizes], [math.log(v) for v in losses]
    middle_x, middle_y = sum(x) / len(x), sum(y) / len(y)
    spread = sum((a - middle_x) ** 2 for a in x)
    slope = sum((a - middle_x) * (b - middle_y) for a, b in zip(x, y, strict=True)) / spread
    return math.exp(middle_y + slope * (math.log(size) - middle_x))
```

For a real test, we need data and a fair score. We use toy furniture on a small grid, cut into 64 tokens. The score is the loss on 256 unseen objects. The noise and the times are always the same, so that luck plays no role in the comparison.

```python
from flow3d.core.device import seeded
from flow3d.flow.paths import mix, velocity_target
from flow3d.nn.dit import DiffusionTransformer
from flow3d.simple.toy_furniture import furniture_grids, random_furniture


def furniture_tokens(count: int, seed: int) -> torch.Tensor:
    """Toy furniture as 64 tokens with 64 numbers, one for each block of 4 x 4 x 4 cells."""
    grids = furniture_grids(random_furniture(count, seed), 16).clamp(-0.1, 0.1) / 0.06
    return grids.view(-1, 4, 4, 4, 4, 4, 4).permute(0, 1, 3, 5, 2, 4, 6).reshape(count, 64, 64)


training, unseen = furniture_tokens(3000, seed=1), furniture_tokens(256, seed=2)
random = seeded(3)
test_noise = torch.randn(unseen.shape, generator=random)
test_times = torch.rand(len(unseen), generator=random)


@torch.no_grad()
def unseen_loss(model) -> float:
    """The loss on new objects, always with the same noise and times."""
    guess = model(mix(test_noise, unseen, test_times), test_times)
    return (guess - velocity_target(test_noise, unseen)).square().mean().item()
```

The training itself is the usual loop. All models get the same number of steps and see the same shapes.

```python
def train_size(width: int, steps: int = 500, lr: float = 2e-3) -> float:
    """Train a small generator of this width, and return its loss on unseen objects."""
    set_seed(0)
    model = DiffusionTransformer(64, width, layers=2, heads=4, side=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 50)
        data = training[torch.randint(len(training), (64,))]
        noise, t = torch.randn_like(data), torch.rand(len(data))
        loss = (model(mix(noise, data, t), t) - velocity_target(noise, data)).square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return unseen_loss(model)
```

We train three small models and predict two larger ones. Only then do we train those.

```python
from flow3d.train.planner import predict

SMALL, NEAR, FAR = [32, 48, 64], 96, 160
found = {width: train_size(width) for width in SMALL}
for width, loss in found.items():
    print(f"width {width:3}: loss {loss:.3f}")
expected = {w: predict(SMALL, [found[s] for s in SMALL], w) for w in (*SMALL, NEAR, FAR)}
for width in (NEAR, FAR):
    found[width] = train_size(width)
    print(f"width {width:3}: we expect {expected[width]:.3f}, and we get {found[width]:.3f}")
```

Expected output:

```text
width  32: loss 0.891
width  48: loss 0.684
width  64: loss 0.469
width  96: we expect 0.339, and we get 0.293
width 160: we expect 0.214, and we get 0.245
```

Draw it on paper where every step means "times something":

```python
import math

from flow3d.core.plots import line_plot
from flow3d.core.show import show

across = [math.log2(w / SMALL[0]) for w in found]
lines = {"measured": (across, list(found.values())),
         "from the small tests": (across, list(expected.values()))}  # fmt: skip
picture = line_plot(lines, "Loss of five models, and a line through the three small ones",
                    "how often the width was doubled, from 32", "loss", log=True)  # fmt: skip
show(picture, "scaling", "The next model is close to the line, and the largest one is above it")
```

![The next model is close to the line, and the largest one is above it](expected/images/scaling.png)

The model that is only a little larger lands close to the line. The largest one does worse than the line promises. Why? All models got only 500 steps, and that is too few for a large one. With more steps, it would come closer to the line again. This is the usual way to be wrong: the line shows what is possible, when data and steps grow with the model.

Three rules for such tests:

- **Do not look too far.** One step beyond your largest test is fine. Then train that size, and draw the line again.
- **Change one thing at a time.** Here only the width changed. A second row of tests should change only the steps, and a third one only the data.
- **Compare ideas with small models, too.** Is the new loss better than the old one? Try both at two small sizes. If the winner is the same at both, it will probably win at full size. This costs a few percent of the full run.

A lower loss is not yet a better shape. Before you spend real money, make new shapes with your small models, and score them as in chapter 18.

## Several workers, one model

A card has a limited speed. When one training takes a week, you can share it. Each card is run by its own program. We call such a program a **worker**.

The usual way is simple. Every worker has a complete copy of the model. In each step, the batch is divided. Each worker calculates the gradients for its part. Then they add up their gradients, and everybody makes the same move. So all copies stay equal, forever.

### Work it out on paper

A model has one weight, w = 1. It should turn x into 3 · x. The loss is the average of (w · x - 3 · x)² over the batch. For one number, the gradient is 2 · (w · x - 3 · x) · x = -4 · x².

1. *One worker*, batch 1, 2, 3 and 4. The gradients are -4, -16, -36 and -64. Their average is -30.
2. *Two workers.* The first has 1 and 2, so its sum is -20. The second has 3 and 4, so its sum is -100.
3. Both sums together are -120. Divide by 4 examples: -30. It is the same number, so it is the same step.

The workers never see the examples of the others. They only exchange gradients. Now in code, still with a single program that plays all workers, one after the other:

```python
import copy


def one_step(models: list, batch: torch.Tensor, lr: float = 0.01) -> None:
    """One step of several workers. Each has its own copy of the model and part of the batch."""
    for model, part in zip(models, batch.chunk(len(models)), strict=True):
        loss = (model(part) - 3 * part).square().sum() / len(batch)
        model.zero_grad()
        loss.backward()
    total = sum(model.weight.grad for model in models)  # what the workers exchange
    for model in models:
        model.weight.data -= lr * total


numbers = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
start = torch.nn.Linear(1, 1, bias=False)
start.weight.data.fill_(1.0)
for count in (1, 2, 4):
    team = [copy.deepcopy(start) for _ in range(count)]
    one_step(team, numbers)
    print(f"{count} worker(s): weights after one step {[round(m.weight.item(), 4) for m in team]}")
```

Expected output:

```text
1 worker(s): weights after one step [1.3]
2 worker(s): weights after one step [1.3, 1.3]
4 worker(s): weights after one step [1.3, 1.3, 1.3, 1.3]
```

The weight moved from 1 to 1 + 0.01 · 30 = 1.3, for every number of workers.

### Real workers

Now the real thing. PyTorch can send numbers between programs, and even between computers. On NVIDIA cards, it uses the NVIDIA Collective Communications Library (NCCL). On processors, it uses a library called Gloo. So we can try everything on a laptop, without any graphics card.

First three small helpers. Without other workers, they do nothing. So the same training code runs alone and in a team.

```python
import os
import pickle
import sys
import tempfile
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist


def team() -> tuple[int, int]:
    """My number, starting at 0, and how many workers there are."""
    if not (dist.is_available() and dist.is_initialized()):
        return 0, 1
    return dist.get_rank(), dist.get_world_size()


def wait_for_all() -> None:
    """Go on only when every worker is here."""
    if team()[1] > 1:
        dist.barrier()


def anybody(*questions: bool, device="cpu") -> list[bool]:
    """For each question: does at least one worker say yes? So all of them do the same."""
    if team()[1] == 1:
        return list(questions)
    answers = torch.tensor([float(q) for q in questions], device=device)
    dist.all_reduce(answers, op=dist.ReduceOp.MAX)
    return [a > 0 for a in answers.tolist()]
```

The helper `anybody` prevents a nasty problem. Imagine that one worker reaches its time limit and stops, while the other waits for its gradients. It would wait forever. So nobody ever decides alone.

The next function is the heart of it all. It packs all gradients into one long row, because sending one large package is much faster than many small ones.

```python
def sum_gradients(model: torch.nn.Module, loss: float = 0.0) -> float:
    """Replace the gradients by their sum over all workers. Returns the sum of the losses."""
    if team()[1] == 1:
        return loss
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    row = torch.cat([g.flatten() for g in grads] + [grads[0].new_tensor([loss])])
    dist.all_reduce(row)
    for g, new in zip(grads, row[:-1].split([g.numel() for g in grads]), strict=True):
        g.copy_(new.view_as(g))
    return row[-1].item()


@contextmanager
def first_worker_first():
    """The first worker does something, such as writing a file. Then the others follow."""
    if team()[0] > 0:
        wait_for_all()
    yield
    if team()[0] == 0:
        wait_for_all()
```

At last the start. `run_team` starts the programs, gives each one its number, and brings back the answer of the first one. If one of them fails, it stops all.

```python
def _worker(rank: int, count: int, device: str, folder: str, work, args: tuple) -> None:
    """The life of one worker: join the team, work, and leave."""
    if device == "cuda":
        torch.cuda.set_device(rank)  # from now on, "cuda" means my own card
    else:
        torch.set_num_threads(max(1, min(4, (os.cpu_count() or 1) // count)))
        if sys.platform != "win32":  # talk inside this computer only
            os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    meeting = (Path(folder) / "meeting").as_uri()
    backend = "nccl" if device == "cuda" else "gloo"
    patience = timedelta(days=1)  # the first worker may prepare something for hours
    dist.init_process_group(
        backend, init_method=meeting, rank=rank, world_size=count, timeout=patience
    )
    try:
        answer = work(*args)
        if rank == 0:
            (Path(folder) / "answer").write_bytes(pickle.dumps(answer))
    finally:
        dist.destroy_process_group()


def run_team(work, count: int, device: str, *args):
    """Call work(*args) in several programs at once. Returns the answer of the first one."""
    if device == "cuda" and torch.cuda.device_count() < count:
        raise ValueError(f"this computer has {torch.cuda.device_count()} cards, not {count}")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        torch.multiprocessing.spawn(_worker, (count, device, folder, work, args), nprocs=count)
        return pickle.loads((Path(folder) / "answer").read_bytes())
```

We need some work for the team. This function trains a small transformer on random numbers. Each worker takes its part of every batch. At the end, it returns the time for one step and all weights.

```python
def practice(width: int, batch: int, steps: int, device: str = "cpu") -> tuple[float, torch.Tensor]:
    """Train a small model alone or in a team. Returns seconds per step and the weights."""
    import time

    from flow3d.nn.set_transformer import SetTransformer

    torch.set_num_threads(1)
    rank, count = team()
    torch.manual_seed(0)  # the same first weights and the same batches for everybody
    model = SetTransformer(8, width, 4, 4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(steps + 1):
        x, goal = (torch.randn(batch, 64, 8, device=device) for _ in range(2))
        if step == 1:  # the first step is always slower, so the clock starts after it
            start = time.perf_counter()
        mine = slice(rank * batch // count, (rank + 1) * batch // count)
        t = torch.linspace(0, 1, batch, device=device)[mine]
        optimizer.zero_grad()
        loss = (model(x[mine], t) - goal[mine]).square().mean() * len(t) / batch
        loss.backward()
        sum_gradients(model)
        optimizer.step()
    weights = torch.cat([p.detach().flatten().cpu() for p in model.parameters()])
    return (time.perf_counter() - start) / steps, weights
```

Start it with one worker, then with two. For a fair race, every worker uses one core of the processor.

```python
from flow3d.train.distributed import practice, run_team

race = {}
for count in (1, 2):
    race[count] = run_team(practice, count, "cpu", 128, 32, 20)
    print(f"{count} worker(s): {race[count][0] * 1000:.0f} ms for one step")
difference = (race[1][1] - race[2][1]).abs().max()
print(f"largest difference between the two models: {difference:.1e}")
```

Expected output:

```text
1 worker(s): 63 ms for one step
2 worker(s): 39 ms for one step
largest difference between the two models: 8.2e-08
```

The two models are the same, up to tiny rounding errors. And two workers are faster than one, but not twice as fast. Why not?

### The price of talking

In every step, the workers must exchange all gradients. With *k* workers, each one sends and receives about 2 · (k - 1) / k times the size of the gradients.

Calculate an example. One card needs 1 second for a step. The gradients take 1 GB. The connection carries 10 GB per second.

1. *Two workers.* The work takes 0.5 s. Talking takes 2 · 1/2 · 1 GB / 10 = 0.1 s. Together 0.6 s, so they are 1.67 times as fast.
2. *Eight workers.* The work takes 0.125 s. Talking takes 2 · 7/8 · 1 GB / 10 = 0.175 s. Together 0.3 s, so they are only 3.3 times as fast.

So eight cards cost eight times as much per hour, and give little more than three times the speed. The training becomes 2.4 times as expensive. As a function:

```python
def team_speed(workers: int, step_seconds: float, weights: float, gb_per_second: float) -> float:
    """How many times faster a team is than one worker. weights: how many numbers they exchange."""
    talk = 2 * (workers - 1) / workers * weights * 4 / 1e9 / gb_per_second
    return step_seconds / (step_seconds / workers + talk)
```

A connection inside one server is about 20 times as fast as one between two computers. Compare both with perfect sharing:

```python
from flow3d.train.planner import team_speed

counts = list(range(1, 9))
links = {"perfect sharing": 1e9, "200 GB/s, in a server": 200, "10 GB/s, slow": 10}
teams = {}
print(f"{'workers':>22}{2:>8}{4:>8}{8:>8}")
for name, gb in links.items():
    teams[name] = counts, [team_speed(k, 1, 250e6, gb) for k in counts]
    print(f"{name:>22}" + "".join(f"{teams[name][1][k - 1]:7.2f}x" for k in (2, 4, 8)))
show(line_plot(teams, "How much faster is a team?", "workers", "times faster than one"),
     "team_speed", "With a fast connection, eight workers are 7.5 times as fast")  # fmt: skip
```

Expected output:

```text
               workers       2       4       8
       perfect sharing   2.00x   4.00x   8.00x
 200 GB/s, in a server   1.98x   3.88x   7.48x
         10 GB/s, slow   1.67x   2.50x   3.33x
```

![With a fast connection, eight workers are 7.5 times as fast](expected/images/team_speed.png)

Three things help: a fast connection, a large batch for each worker, and fewer meetings. The last one is easy. Let each worker calculate several batches before they add up their gradients.

### Workers in our own project

Every training of this project can now use several workers:

```bash
flow3d train generator --config my.toml --workers 2 train.batch_size=32 train.accumulate=2
```

Do you remember `train.accumulate` from chapter 08? A step then consists of several small batches, called parts. A team shares these parts. Each part has its own random numbers, so it does not matter which worker calculates it.

This gives us a nice rule: **the settings decide what the model learns, and the number of workers decides only how long it takes.** You can start with two workers, stop, and continue with one. A test in this project checks that the result stays the same.

Only the first worker writes files and prints. All others only calculate.

### Larger steps with more workers?

With eight cards, it is tempting to make the batch eight times as large, too. That works, up to a point. The average of more examples is a more reliable direction, so you may walk faster. Two rules are common:

- Multiply the learning rate by the *same factor* as the batch, for plain stochastic gradient descent (SGD).
- Multiply it only by the *square root* of the factor, for AdamW. A batch that is 4 times as large gets twice the learning rate.

Both are starting points and not laws. At some size, a larger batch brings nothing new. So keep the batch when you can, and let the workers finish earlier.

## Feed the workers

A fast card that waits for data is wasted money. A million small files on a disk are a real problem, because opening a file takes time, however small it is.

So large projects pack thousands of objects into one file. Such a file is called a **shard**. A worker reads a whole shard at once, and then uses its objects in random order.

```python
from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from flow3d.core.device import seeded


def write_shards(folder: Path, tensors: dict[str, torch.Tensor], per_shard: int) -> list[Path]:
    """Pack objects into files of nearly equal size. Row i of every tensor belongs to object i."""
    folder.mkdir(parents=True, exist_ok=True)
    count = len(next(iter(tensors.values())))
    parts = torch.arange(count).tensor_split(max(1, count // per_shard))
    paths = [folder / f"shard-{i:05d}.safetensors" for i in range(len(parts))]
    for path, rows in zip(paths, parts, strict=True):
        save_file({k: v[rows].contiguous() for k, v in tensors.items()}, path)
    return paths
```

Now the reader. In each round through the data, called an epoch, the shards get a new random order. Then they are dealt out like cards: worker 0 gets the first, worker 1 the second, and so on.

Two details matter. First, all workers must get the same number of batches. Otherwise one would wait forever for the others at the end. Second, a resumed run must be able to jump to its place without reading everything again.

```python
class Shards:
    """Reads shards for one worker, in an order that depends only on the seed and the epoch."""

    def __init__(self, folder: Path, seed: int = 0, worker: int = 0, workers: int = 1):
        self.paths = sorted(Path(folder).glob("shard-*.safetensors"))
        if len(self.paths) < workers:
            raise ValueError(f"{len(self.paths)} shards are not enough for {workers} workers")
        self.seed, self.worker, self.workers = seed, worker, workers
        self.smallest = min(self._rows(p) for p in self.paths)

    @staticmethod
    def _rows(path: Path) -> int:
        """How many objects a shard holds. This reads only the start of the file."""
        with safe_open(str(path), framework="pt") as f:
            return f.get_slice(next(iter(f.keys()))).get_shape()[0]

    def batches(self, epoch: int, size: int, skip: int = 0) -> Iterator[dict[str, torch.Tensor]]:
        """All batches of one epoch. skip: how many were used before the run was stopped."""
        if size > self.smallest:
            raise ValueError(f"a batch of {size} does not fit into a shard of {self.smallest}")
        order = torch.randperm(len(self.paths), generator=seeded(self.seed, epoch)).tolist()
        even = len(order) // self.workers * self.workers  # everybody gets equally many shards
        each = self.smallest // size  # and equally many batches from each shard
        for number, i in enumerate(order[self.worker : even : self.workers]):
            if skip >= (number + 1) * each:
                continue  # used before, so do not even open it
            shard = load_file(self.paths[i])
            rows = torch.randperm(len(next(iter(shard.values()))), generator=seeded(epoch, i))
            for k in range(max(0, skip - number * each), each):
                picked = rows[k * size : (k + 1) * size]
                yield {name: values[picked] for name, values in shard.items()}
```

Is it worth the effort? We save 2,000 small objects twice, once as single files and once as 8 shards. Then we read all of them once.

```python
import tempfile
import time
from pathlib import Path

from safetensors.torch import load_file, save_file

from flow3d.train.sharded_data import Shards, write_shards

objects = torch.randn(2000, 512, 8)
with tempfile.TemporaryDirectory() as folder:
    single, packed = Path(folder) / "single", Path(folder) / "packed"
    single.mkdir()
    for i, one in enumerate(objects):
        save_file({"points": one.clone()}, single / f"{i:05d}.safetensors")
    write_shards(packed, {"points": objects}, per_shard=250)
    start = time.perf_counter()
    for i in torch.randperm(2000).tolist():
        load_file(single / f"{i:05d}.safetensors")
    middle = time.perf_counter()
    seen = sum(len(batch["points"]) for batch in Shards(packed).batches(epoch=0, size=50))
    end = time.perf_counter()
reading = {"single files": middle - start, "shards": end - middle}
print(f"read {seen} objects from shards")
for name, seconds in reading.items():
    print(f"{name:>13}: {seconds * 1000:6.0f} ms")
```

Expected output:

```text
read 2000 objects from shards
 single files:    341 ms
       shards:     33 ms
```

This was the friendliest case, a fast disk inside the computer. On a network disk, as many cloud services use, each file needs its own trip. There the difference is much larger.

The price of shards: objects in the same file always come together. So mix all objects once, before you write them. And do you need shards at all? Our own data packs fit into the memory of a normal computer. Then the simplest way is the best: load everything once, and use no shards.

## What did the well-known models cost?

Now compare your plans with real projects. The hours come from the papers and the pages linked below. The dollars are our own calculation, with US$1.94 for one hour of an A100. The real price was certainly different, and it does not contain failed attempts or salaries.

```python
A100_HOUR = 1.94
published = [
    ("TRELLIS.2, fine-tuned on 179 shoes", 0.45),
    ("Dora, autoencoder", 32 * 2),
    ("Dora, photo model with 0.39 billion weights", 32 * 3),
    ("TripoSG, autoencoder", 32 * 12),
    ("TripoSG, flow model", 160 * 21),
    ("CLAY", 256 * 15),
]
for name, card_days in published:
    print(f"{name:<44}{card_days:>8,} card days  US${card_days * 24 * A100_HOUR:>9,.0f}")
```

Expected output:

```text
TRELLIS.2, fine-tuned on 179 shoes              0.45 card days  US$       21
Dora, autoencoder                                 64 card days  US$    2,980
Dora, photo model with 0.39 billion weights       96 card days  US$    4,470
TripoSG, autoencoder                             384 card days  US$   17,879
TripoSG, flow model                            3,360 card days  US$  156,442
CLAY                                           3,840 card days  US$  178,790
```

Look at the first and the last line. A model that knows *everything* costs more than a hundred thousand dollars. Teaching such a finished model something *new* costs about 20 dollars.

So you have three ways:

- *Use* a finished open model as it is. This is best when you need all kinds of objects, and good enough is good enough.
- *Fine-tune* a finished open model with your own objects. This is best when you have at least about 100 objects of the kind or style that you need. Chapter 21 shows how.
- *Build* your own small model. This is best when you need one kind of object, have thousands of examples, and want full control, or when you want to learn.

## The planner

Everything is ready. We only need two more estimates: the number of weights, and the memory of a card.

In a training, each weight needs 20 bytes. These are the weight itself, its gradient, two numbers of the optimizer and the average, with 4 bytes each. In addition, the network keeps about 25 numbers for each token, each channel and each layer, until the backward pass needs them. We measured this with `kept_bytes` from chapter 08.

```python
def weight_count(width: int, layers: int, other_width: int = 0) -> float:
    """About how many weights a transformer has. other_width: of the photo tokens."""
    photo = 2 * width**2 + 2 * other_width * width
    return layers * (18 * width**2 + (photo if other_width else 0))


def memory_gb(width: int, layers: int, tokens: int, batch: int, other_width: int = 0) -> float:
    """About how much memory a training needs with half precision."""
    kept = 25 * tokens * width * layers * batch * 2
    return (20 * weight_count(width, layers, other_width) + kept) / 1e9 + 1.5
```

How many objects and how much training does a model need? Nobody knows an exact answer. We use a rule of thumb, taken from the plan of our own baseline: one object for every 10,000 weights, and about 1,000 looks at each object. **This is a guess to start from.** Your small tests must confirm it.

The planner tries five sizes, from small to large. It keeps the largest one that fits the data and the budget, even when everything takes as long as we fear. It also keeps back 30% of the budget, because something always goes wrong.

```python
SIZES = [(384, 6), (576, 8), (768, 12), (1024, 16), (1536, 24)]  # width and layers
TOKENS, PHOTO, PHOTO_WIDTH = 512, 65, 384  # as in the full-size photo model of chapter 11
BATCH, KEEP_BACK = 64, 0.3
FINE_TUNE_SHAPES = 20_000  # 200 objects, 100 times each
ENOUGH_TO_FINE_TUNE = 100  # objects


@dataclass
class Plan:
    """What to do with a budget, and why."""

    way: str  # "build", "fine-tune" or "use"
    why: str
    width: int = 0
    layers: int = 0
    objects: int = 0  # how many objects this needs
    accumulate: int = 1
    memory_gb: float = 0.0
    hours: tuple[float, float] = (0.0, 0.0)
```

For each size, we calculate the time and the memory. If the batch does not fit into the memory, we split it into more parts, as in chapter 08.

```python
def team_hours(work: float, shapes: float, card: Card, workers: int) -> tuple[float, float]:
    """Hours for a team. In the bad case, a fifth of the time is lost with talking."""
    low, high = training_hours(work, shapes, card)
    return low / workers, high / (workers if workers == 1 else 0.8 * workers)


def part_memory(width: int, layers: int, parts: int) -> float:
    """Memory for one part of the batch."""
    return memory_gb(width, layers, TOKENS, max(1, BATCH // parts), PHOTO_WIDTH)


def size_plan(width: int, layers: int, card: Card, workers: int) -> Plan:
    """What it takes to build a model of this size."""
    weights = weight_count(width, layers, PHOTO_WIDTH)
    objects = round(weights / 10_000)
    work = operations(width, layers, TOKENS, PHOTO, PHOTO_WIDTH)
    low, high = team_hours(1.5 * work, 1000 * objects, card, workers)  # half more: autoencoder
    parts = workers
    while parts < BATCH and part_memory(width, layers, parts) > 0.9 * card.memory_gb:
        parts *= 2
    memory = part_memory(width, layers, parts)
    return Plan("build", "", width, layers, objects, parts, memory, (low, high))
```

And the decision itself. Read it from top to bottom: it is the three ways from above, written as code.

```python
def plan(card: Card, hours: float, objects: int, goal: str = "narrow", workers: int = 1) -> Plan:
    """The best way for a budget of hours. goal: "narrow" (one kind of object) or "general"."""
    usable = (1 - KEEP_BACK) * hours
    if objects < ENOUGH_TO_FINE_TUNE:
        return Plan("use", f"{objects} objects are too few to teach a model anything")
    if goal == "narrow":
        fits = [
            p
            for p in (size_plan(w, n, card, workers) for w, n in SIZES)
            if p.objects <= objects
            and p.hours[1] <= usable
            and p.memory_gb <= 0.9 * card.memory_gb
        ]
        if fits:
            fits[-1].why = "the largest size that fits your data, your budget and your card"
            return fits[-1]
    tune = team_hours(operations(2048, 21, 2049, 257, 1024), FINE_TUNE_SHAPES, card, workers)
    if tune[1] <= usable and card.memory_gb >= 22:
        large = "all kinds of objects need a very large model, so start from a finished one"
        small = "your data or budget is too small for a model of your own"
        why = large if goal == "general" else small
        return Plan("fine-tune", why, objects=ENOUGH_TO_FINE_TUNE, hours=tune)
    return Plan("use", "the budget or the card is too small for a training")
```

Ask for four very different projects:

```python
from flow3d.train.planner import plan

cards = {card.name: card for card in CARDS}
projects = [
    ("100 dollars, 20,000 chairs", "RTX 4090", 100, 20_000, "narrow", 1),
    ("the same, but 300 chairs", "RTX 4090", 100, 300, "narrow", 1),
    ("3,000 dollars, 8 cards, 200,000 cars", "H100", 3000, 200_000, "narrow", 8),
    ("3,000 dollars, everything", "H100", 3000, 200_000, "general", 1),
]
for name, card, usd, count, goal, workers in projects:
    p = plan(cards[card], usd / cards[card].usd / workers, count, goal, workers)
    cost = [h * workers * cards[card].usd for h in p.hours]
    size = f", width {p.width}, {p.layers} layers" if p.width else ""
    print(f"{name}: {p.way}{size}\n    {p.why}")
    print(f"    {p.hours[0]:.1f} to {p.hours[1]:.1f} hours, US${cost[0]:.0f} to US${cost[1]:.0f}")
```

Expected output:

```text
100 dollars, 20,000 chairs: build, width 768, 12 layers
    the largest size that fits your data, your budget and your card
    28.3 to 85.0 hours, US$14 to US$41
the same, but 300 chairs: fine-tune
    your data or budget is too small for a model of your own
    1.3 to 4.0 hours, US$1 to US$2
3,000 dollars, 8 cards, 200,000 cars: build, width 1024, 16 layers
    the largest size that fits your data, your budget and your card
    3.2 to 12.0 hours, US$100 to US$376
3,000 dollars, everything: fine-tune
    all kinds of objects need a very large model, so start from a finished one
    0.2 to 0.7 hours, US$1 to US$3
```

Notice that a plan does not use up the whole budget. The rest is not lost. Use it for small tests, for a second try, and for comparing two ideas.

On your own computer, the same planner is a command. It can also measure the speed of this computer for you:

```bash
flow3d plan --gpu "RTX 4090" --usd 100 --objects 20000
flow3d plan --gpu here --hours 48 --objects 5000
```

## The script

`script.py` measures how much faster a team is on your computer. Run it before you rent a second card. For real cards, add `--device cuda`.

```python
import argparse

from flow3d.train.distributed import practice, run_team


def main(argv: list[str] | None = None) -> dict[int, float]:
    """Time the same training with one worker and with several."""
    parser = argparse.ArgumentParser(description="How much faster is a team?")
    parser.add_argument("--workers", type=int, default=2, help="how many programs or cards")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--width", type=int, default=128, help="a multiple of 4")
    parser.add_argument("--batch", type=int, default=32, help="for the whole team")
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args(argv)
    size, times, models = (args.width, args.batch, args.steps, args.device), {}, {}
    for count in (1, args.workers):
        times[count], models[count] = run_team(practice, count, args.device, *size)
        print(f"{count} worker(s): {times[count] * 1000:.1f} ms for one step")
    print(f"{times[1] / times[args.workers]:.2f} times as fast")
    print(f"largest difference: {(models[1] - models[args.workers]).abs().max():.1e}")
    return times
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| The run takes many times longer than planned | The speed was measured with a tiny model | Measure with a model close to the real size |
| A team stops and nothing happens | One worker waits for others that have left | Let all workers decide together, as `anybody` does |
| More workers, and now [every shape is a blob](../../gallery/README.md#blob) | The batch grew, so there were fewer steps | Keep the number of steps, or adapt the learning rate |
| Two workers are slower than one | The model is so small that talking takes longer than working | Use larger batches for each worker, or only one worker |
| [Only noise comes out](../../gallery/README.md#pure_noise) after the batch was enlarged | The learning rate was multiplied by too much | Use the square root rule, and a longer warm-up |
| The large model makes [copies of its training shapes](../../gallery/README.md#copied) | Too many weights for so few objects | Take the size that the planner suggests, or collect more objects |
| The money is gone before the first good result | No small tests, and no reserve | Test at two small sizes first, and keep 30% back |

## Going bigger

| | This chapter | Baseline | Pro size |
|---|---|---|---|
| Workers | 2 programs on a processor | 1 card | 8 cards |
| Connection | Memory of the computer | – | Inside one server |
| Weights | 1 million | 60 million | About 1 billion |
| Data | In memory | In memory | Shards |
| Copies of the model | Each worker has all of it | One | All of it, up to a few billion weights |

Beyond a few billion weights, a model no longer fits on one card. Then each card keeps only a part of it. PyTorch calls this "fully sharded data parallel". No model in this course needs it.

We have tested teams only on processors so far. The speed-up on real cards is not measured yet.

## Recap

- Count the operations, divide by a measured speed, and you know the time within a factor of 2.
- A few small models, drawn on logarithmic paper, predict the loss of a somewhat larger one.
- Workers share a batch and add up their gradients, so the model stays the same and only the time changes.
- Talking costs time, so a team is never quite as fast as the number of its workers.
- Use, fine-tune or build: the data and the budget decide, and general models are far too expensive to build.

## Quiz

Answer first, then open the explanation.

**Question 1.** You double the width of a transformer and keep everything else. How much more work is a step?

- A. About twice as much
- B. About four times as much
- C. About eight times as much

<details><summary>Show the answer</summary>

- A is wrong. Both sides of each matrix grow, not only one.
- B is right. The largest part of the formula contains the width squared.
- C is wrong. The width appears squared, not cubed.

Read again: [What does one step cost?](#what-does-one-step-cost).

</details>

**Question 2.** A tiny test model ran 15 times slower than predicted. What does this say about the real, large model?

- A. It will be 15 times slower, too
- B. The formula is wrong
- C. Almost nothing, because a tiny model spends its time on starting jobs

<details><summary>Show the answer</summary>

- A is wrong. Large matrices keep the computer busy, so this loss disappears.
- B is wrong. The formula agrees with PyTorch's own counter within a few percent.
- C is right. Measure the speed with a model that is close to the real size.

Read again: [From operations to hours](#from-operations-to-hours).

</details>

**Question 3.** Small models of width 32, 48 and 64 lie on a straight line. What can you trust?

- A. The next size, such as 96, will be close to the line
- B. Every larger size will be on the line
- C. Nothing, because only the full size counts

<details><summary>Show the answer</summary>

- A is right. In our test this worked. Then draw the line again with the new point.
- B is wrong. In our test, width 160 was clearly above it. It needed more steps.
- C is wrong. Then every experiment would cost as much as the full run.

Read again: [Small tests predict larger ones](#small-tests-predict-larger-ones).

</details>

**Question 4.** One worker reaches its time limit and stops alone. What happens to the others?

- A. They finish the training without it
- B. They wait forever for its gradients
- C. They take over its part of the batch

<details><summary>Show the answer</summary>

- A is wrong. Adding up the gradients needs everybody.
- B is right. So all workers must decide together, as the function anybody does.
- C is wrong. Nobody tells them that it has left.

Read again: [Several workers, one model](#several-workers-one-model).

</details>

**Question 5.** You have 250 scans of your own shoes and US$50. What is the best way?

- A. Build a small model from scratch
- B. Fine-tune a finished open model
- C. Build a general model with many cards

<details><summary>Show the answer</summary>

- A is wrong. Even our smallest plan asks for about 2,000 objects.
- B is right. It already knows what objects look like. It needs to learn only your shoes.
- C is wrong. Such models cost more than a hundred thousand dollars.

Read again: [What did the well-known models cost?](#what-did-the-well-known-models-cost).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch20.e1 | warm-up | Count the operations of a wider model on paper |
| ch20.e2 | warm-up | Add up the gradients of unequal workers |
| ch20.e3 | core | Find the number of workers that is worth its money |
| ch20.e4 | core | Decide between two ideas with small tests |
| ch20.e5 | stretch | Plan a run for US$100 |

## Further reading

- [Scaling laws for neural language models](https://arxiv.org/abs/2001.08361): straight lines on logarithmic paper, for models of all sizes.
- [TripoSG](https://arxiv.org/abs/2502.06608): how a large 3D model was trained, with data, sizes and hardware.
- [Dora](https://arxiv.org/abs/2412.17808): a strong autoencoder with a published training time.
- [PyTorch: distributed overview](https://docs.pytorch.org/tutorials/beginner/dist_overview.html): ready-made tools for many cards.
- [Papers and tools for this course](../../docs/resources.md): section 7 lists what well-known models cost.

**Next:** chapter 21 takes a large finished model and teaches it something new with only a few objects.
