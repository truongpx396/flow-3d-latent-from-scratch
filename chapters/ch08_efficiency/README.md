<!-- GENERATED from main.py: edit main.py, not this file -->
# Efficient Training on One GPU

*Last verified: 2026-12-25.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch08_efficiency/main.ipynb), or on your own computer.

**In one sentence:** We measure where the time and the memory of a training step go, and then remove the waste piece by piece without changing the result.

**Everyday analogy:** A slow kitchen does not need a faster cook first. You watch one evening, and you see that the cook washes the same pan before every dish. So you change that, and then you watch again.

## What you will build

A toolbox for faster training, and the command `flow3d bench`, which measures every tool on your own computer. All later chapters train with these tools.

![Measure one step, change one thing, check that the result is the same, and measure again](images/overview.svg)

## At a glance

After this chapter you can:

- Find the slowest part of a training step with a profile
- Add up the memory of a network by hand
- Speed up training with saved codes, bf16, faster attention and compiling
- Save memory with checkpointing and accumulation
- Prove that a faster version still gives the same result

| | |
|---|---|
| Read first | chapter 05, chapter 06, chapter 07 |
| Reading time | about 55 minutes |
| Computing time | about 2 minutes on a laptop without a GPU |
| In Google Colab | 6 to 20 minutes, measured with a T4 |
| With the exercises | about 3.5 hours, or 6 hours with the full-size work on a graphics card (estimate) |
| Memory and disk | 3 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (required) |

## Where the memory goes

A training step keeps four kinds of numbers:

1. **Weights:** one number each.
2. **Gradients:** one number for each weight.
3. **Optimizer notes:** AdamW keeps two numbers for each weight.
4. **Kept results:** the backward pass needs what each layer has seen. So the forward pass must keep the input of almost every layer.

The first three depend on the size of the network. The last one also grows with the batch and with the number of tokens. In our transformers it is by far the largest.

### Work it out on paper

Take a tiny network: 4 numbers go in, a layer makes 8 of them, and a second layer makes 2. The batch has 3 examples.

- **Weights:** the first layer has 4 · 8 + 8 = 40, and the second has 8 · 2 + 2 = 18. Together that is 58.
- **With gradients and AdamW:** 4 · 58 = 232 numbers.
- **Kept results:** the input of layer one is 3 · 4 = 12, the input of layer two is 3 · 8 = 24, and the loss keeps 3 · 2 = 6. Together that is 42.

Each number needs 4 bytes. So the network needs (232 + 42) · 4 = 1,096 bytes.

To check this, we need two tools. The first one measures the time of a step. The section after next explains why it has to wait.

```python
import time
from collections import defaultdict
from contextlib import contextmanager

import torch


def wait(device: torch.device | str = "cpu") -> None:
    """Wait until the graphics card has finished. It works on its own while Python goes on."""
    kind = torch.device(device).type
    if kind == "cuda":
        torch.cuda.synchronize()
    elif kind == "mps":
        torch.mps.synchronize()


def seconds(step, tries: int = 5, device="cpu") -> float:
    """The fastest of several tries. Other programs can only make a step slower, never faster."""
    fastest = float("inf")
    for _ in range(tries + 1):  # one more, because the first call is always slow
        wait(device)
        start = time.perf_counter()
        step()
        wait(device)
        fastest = min(fastest, time.perf_counter() - start)
    return fastest
```

The second tool counts what a forward pass keeps. PyTorch offers a hook for this: a function that it calls for every tensor that it stores.

```python
def kept_bytes(model: torch.nn.Module, forward) -> int:
    """How many bytes a forward pass keeps for the backward pass, without the weights."""
    weights = {p.untyped_storage().data_ptr() for p in model.parameters()}
    kept = {}

    def note(x: torch.Tensor) -> torch.Tensor:
        """Remember the place and size of a stored tensor. A shared place counts once."""
        place = x.untyped_storage().data_ptr()
        if place not in weights:
            kept[place] = x.untyped_storage().nbytes()
        return x

    with torch.autograd.graph.saved_tensors_hooks(note, lambda x: x):
        result = forward()  # holding the result keeps every place in use
    del result
    return sum(kept.values())
```

The paper example has a layer that sets negative numbers to zero between the two others. It needs no extra memory, because it shares its result with the next layer.

```python
import torch.nn as nn

tiny = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
batch = torch.randn(3, 4)
weights = sum(p.numel() for p in tiny.parameters())
kept = kept_bytes(tiny, lambda: tiny(batch).square().mean())
print(f"{weights} weights, {kept // 4} kept numbers")
print(f"together: {4 * weights * 4 + kept} bytes")
```

Expected output:

```text
58 weights, 42 kept numbers
together: 1096 bytes
```

## Measure first

Most people guess what is slow, and most people guess wrong. A **profile** ends the guessing. It is a list of all parts of a step with their times.

Graphics cards have a trap here. Python only *asks* the card to work, and goes on at once. So a clock without waiting measures how fast Python can ask. The function `wait` above solves this.

Our stopwatch adds up the time of named parts.

```python
class Parts:
    """A stopwatch for the named parts of a step."""

    def __init__(self, device="cpu"):
        self.device, self.spent = device, defaultdict(float)

    @contextmanager
    def __call__(self, name: str):
        """Use it as: with parts("encode"): ..."""
        wait(self.device)
        start = time.perf_counter()
        yield
        wait(self.device)
        self.spent[name] += time.perf_counter() - start

    def share(self, name: str) -> float:
        """The part of the total time, from 0 to 1."""
        return self.spent[name] / sum(self.spent.values())

    def slowest(self) -> str:
        """Where to look first."""
        return max(self.spent, key=self.spent.get)

    def show(self) -> None:
        """The parts, slowest first."""
        for name in sorted(self.spent, key=self.spent.get, reverse=True):
            print(f"{name:16} {self.spent[name]:7.3f} s {self.share(name):6.0%}")
```

Now we write the step that a beginner would write. Each step makes the distance grids, squeezes them with the autoencoder of chapter 06, and trains the transformer of chapter 05.

From this chapter on, our shapes are *toy furniture*: chairs, tables, shelves, lamps, stools, sofas and beds. They are built from boxes and cylinders, so they still need no download. But they have thin legs and sharp corners, like real objects.

```python
from flow3d.core.pictures import make_sheet, shade
from flow3d.core.settings import load
from flow3d.core.show import show
from flow3d.core.stages import GridField, build
from flow3d.simple.toy_furniture import furniture_grids, random_furniture

settings = load("configs/smoke.toml")
torch.manual_seed(0)
furniture = random_furniture(settings.data.train_shapes, seed=0)
show(make_sheet([("toy furniture", shade(furniture_grids(furniture[slice(0, 8)], 64), 120))]),
     "furniture", "Eight pieces of toy furniture: beds, a sofa, two stools and a lamp")
autoencoder = build("autoencoder", "dense", settings).eval().requires_grad_(False)
flow = build("generator", "dense_flow", settings)
optimizer = torch.optim.AdamW(flow.parameters(), lr=1e-3)


def slow_step(parts: Parts) -> None:
    """One step that works everything out again."""
    picked = torch.randint(0, len(furniture), (settings.train.batch_size,))
    with parts("make grids"):
        grids = GridField(furniture_grids(furniture[picked], 32))
    with parts("encode"):
        latent = autoencoder.encode(grids)
    with parts("forward"):
        loss = flow.loss(latent)
    with parts("backward"):
        loss.backward()
    with parts("optimizer"):
        optimizer.step()
        optimizer.zero_grad()
```

![Eight pieces of toy furniture: beds, a sofa, two stools and a lamp](expected/images/furniture.png)

We skip the first step, because it is always slower. Then we measure five of them.

```python
slow_step(Parts())
parts = Parts()
for _ in range(5):
    slow_step(parts)
parts.show()
before_training = parts.share("make grids") + parts.share("encode")
print(f"\nBefore any training happens: {before_training:.0%} of the time")
```

Expected output:

```text
make grids         0.455 s    54%
backward           0.180 s    21%
encode             0.091 s    11%
forward            0.071 s     8%
optimizer          0.040 s     5%

Before any training happens: 65% of the time
```

A large share of the time goes into grids and codes. And they are the same in every step.

## Save what never changes

The autoencoder is fixed now, so a shape always gets the same code. We work out all codes once and store them. This is called **precomputing**. Later we do the same with photos, because the network that reads them is fixed too.

One mistake is easy to make. You train the autoencoder again, and the old codes are still on the disk. Nothing crashes, and the results are bad. So we store a **fingerprint** with the codes. It is a short text that changes when the encoder or the shapes change.

```python
import hashlib
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def fingerprint(model: torch.nn.Module, *data: torch.Tensor) -> str:
    """A short text that changes when any weight or any input changes."""
    mixed = hashlib.sha256()
    for x in [*model.state_dict().values(), *data]:
        mixed.update(str(tuple(x.shape)).encode())
        mixed.update(x.detach().cpu().contiguous().flatten().view(torch.uint8).numpy())
    return mixed.hexdigest()[:16]


def remember(path: Path, key: str, make) -> dict[str, torch.Tensor]:
    """Tensors from a file, if its fingerprint fits. Otherwise make them, and save them."""
    path = Path(path)
    if path.exists():
        with safe_open(str(path), framework="pt") as file:
            if (file.metadata() or {}).get("fingerprint") == key:
                return load_file(path)
    tensors = {name: x.contiguous() for name, x in make().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    save_file(tensors, partial, metadata={"fingerprint": key})
    os.replace(partial, path)  # so that a crash cannot leave half a file
    return tensors
```

We encode all shapes once. The second call reads the file.

```python
import tempfile

folder = tempfile.TemporaryDirectory()
every_grid = furniture_grids(furniture, 32)


def encode_all() -> dict[str, torch.Tensor]:
    """The codes of all shapes, scaled as in chapter 06."""
    tokens = [autoencoder.encode(GridField(some)).tokens for some in every_grid.split(128)]
    tokens = torch.cat(tokens)
    return {"tokens": (tokens - tokens.mean((0, 1))) / tokens.std((0, 1))}


file, key = Path(folder.name) / "codes.safetensors", fingerprint(autoencoder, every_grid)
start = time.perf_counter()
codes = remember(file, key, encode_all)["tokens"]
first = time.perf_counter() - start
again = remember(file, key, encode_all)["tokens"]
live = encode_all()["tokens"]
print(f"first call {first:.1f} s, {file.stat().st_size / 1e6:.1f} MB on the disk")
print("saved codes equal live codes:", torch.equal(again, live))
```

Expected output:

```text
first call 0.3 s, 2.1 MB on the disk
saved codes equal live codes: True
```

Pictures of the shapes may still change from step to step, for example with random light. Then you store several versions of each picture instead of one.

## Faster attention

Our `attention` from chapter 05 writes down the whole table of matches, with one entry for each pair of tokens. For 512 tokens and 8 heads, that is 2 million numbers for each shape and layer. All of them are kept for the backward pass.

PyTorch has a built-in version that never stores the table. It works through it in small blocks. On an NVIDIA card this is called *flash attention*. Our transformer uses it already. Here we switch it off for a moment, to see what it brings.

```python
from torch.nn.attention import SDPBackend, sdpa_kernel

from flow3d.nn.dit import DiffusionTransformer

torch.manual_seed(0)
large = DiffusionTransformer(8, 192, 6, 4, side=8)  # 512 tokens, as in the coming chapters
x, t = torch.randn(4, 512, 8), torch.rand(4)
nn.init.normal_(large.leave.weight, std=0.02)


def large_loss() -> torch.Tensor:
    """A loss that needs the whole network."""
    return large(x, t).square().mean()


def report(name: str, forward=large_loss, model=large) -> tuple[float, float]:
    """Print and return seconds and megabytes of one training step."""
    took = seconds(lambda: forward().backward(), tries=8)
    size = kept_bytes(model, forward) / 1e6
    print(f"{name:20} {took:6.3f} s {size:6.0f} MB kept")
    return took, size


with sdpa_kernel(SDPBackend.MATH):
    table = report("whole table")
built_in = report("built-in")
```

Expected output:

```text
whole table           0.101 s    293 MB kept
built-in              0.078 s    193 MB kept
```

## Lower precision

Numbers normally have 32 bits. This is called fp32. Half of the bits are often enough:

| Format | Bits | Correct digits | Largest number |
|---|---|---|---|
| fp32 | 32 | about 7 | 3 · 10³⁸ |
| bf16 | 16 | 2 to 3 | 3 · 10³⁸ |
| fp16 | 16 | 3 to 4 | 65,504 |

We use **bf16**. It is rough, but it can hold very large and very small numbers. With fp16, a large gradient turns into infinity and ruins the training. A tiny one becomes zero, and is lost.

The weights stay in fp32. A learning step is often thousands of times smaller than the weight itself. In bf16, such a small step would round to nothing. So only the calculations inside the network use bf16. This mix is called **mixed precision**.

```python
for kind in (torch.float32, torch.bfloat16, torch.float16):
    numbers = torch.tensor([1 / 3, 1.001, 100_000.0], dtype=kind)
    print(f"{str(kind)[6:]:9}", [round(v, 6) for v in numbers.tolist()])
```

Expected output:

```text
float32   [0.333333, 1.001, 100000.0]
bfloat16  [0.333984, 1.0, 99840.0]
float16   [0.333252, 1.000977, inf]
```

The third number shows the problem of fp16, and the second one shows why weights stay in fp32. Next come the switches for lower precision, and for two more tools that we explain below.

```python
import types
import weakref
from contextlib import nullcontext

import torch
from torch.utils.checkpoint import checkpoint

HALF = {"bf16": torch.bfloat16, "fp16": torch.float16}


def lower_precision(device, name: str):
    """Use it as: with lower_precision("cuda", "bf16"): ... Weights keep their precision."""
    if name == "fp32":
        return nullcontext()
    return torch.autocast(torch.device(device).type, dtype=HALF[name])


def blocks_of(model: torch.nn.Module) -> list[torch.nn.Module]:
    """All blocks of all transformers inside a model."""
    lists = [m for name, m in model.named_modules() if name.split(".")[-1] == "blocks"]
    return [block for group in lists for block in group]


def _forget(block, *inputs):
    """Run a block without keeping its results. The backward pass runs it again."""
    if not torch.is_grad_enabled():
        return type(block).forward(block, *inputs)
    return checkpoint(types.MethodType(type(block).forward, block), *inputs, use_reentrant=False)


def checkpoint_blocks(model: torch.nn.Module) -> torch.nn.Module:
    """Switch on gradient checkpointing for every block."""
    for block in blocks_of(model):
        block.forward = types.MethodType(_forget, block)
    return model
```

### An older card needs fp16

An NVIDIA card from 2020 or later has fast bf16 units. The free T4 in Google Colab is from 2018. It only imitates bf16, but it has fast units for fp16. We measured one training step there:

| Model | fp32 | bf16 | fp16 |
|---|---|---|---|
| Small: 128 wide, 4 blocks | 19 ms | 20 ms | 16 ms |
| Large: 768 wide, 12 blocks | 356 ms | 497 ms | 141 ms |

So a large model trains 2.5 times as fast with fp16. Our lessons are too small to gain much, and stay in fp32.

`LossScale` makes fp16 safe. It multiplies the loss by 65,536, and so all gradients grow too. Tiny ones no longer become zero. After the backward pass, it divides them again. If one was infinite, it takes half the factor, and the training loop repeats the step.

`fast_format` tells you which format suits your card. Use it with `speed.precision=fp16` or `speed.precision=bf16`.

```python
def fast_format(device) -> str:
    """The fastest format of this device. Older cards, such as the T4, only imitate bf16."""
    if torch.device(device).type != "cuda":
        return "fp32"
    return "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"


class LossScale:
    """Makes fp16 safe: multiply the loss before the backward pass, then divide the gradients."""

    def __init__(self, name: str):
        self.on = name == "fp16"
        self.value = 65536.0 if self.on else 1.0  # 1 changes nothing
        self.good = 0  # steps since the last change

    def restore(self, model: torch.nn.Module) -> bool:
        """Divide the gradients again. False means: one was infinite, so do this step again."""
        if not self.on:
            return True
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        finite = torch.stack(torch._foreach_norm(grads)).sum().isfinite()
        if not finite and self.value > 1:  # at 1, a smaller factor cannot be the cure
            self.value, self.good = self.value / 2, 0
            return False
        torch._foreach_div_(grads, self.value)
        self.good += 1
        if self.good == 2000:  # all went well for a long time, so try a larger one
            self.value, self.good = self.value * 2, 0
        return True
```

Here is the trick with one tiny gradient. Without the factor, fp16 loses it. With the factor, it comes back almost unchanged:

```python
tiny = torch.tensor(1e-8)  # a gradient that is too small for fp16
print("tiny in fp16:      ", tiny.half().item())
print("scaled, then back: ", f"{(tiny * 65536).half().item() / 65536:.3g}")
print("fast format here:  ", fast_format("cpu"))
```

Expected output:

```text
tiny in fp16:       0.0
scaled, then back:  1e-08
fast format here:   fp32
```

Now we look at the memory. We do *not* look at the time here, for an honest reason: most laptop processors have no fast path for half precision. They imitate it, and that is far slower.

```python
def half_precision_loss() -> torch.Tensor:
    """The same loss, calculated in bf16."""
    with lower_precision("cpu", "bf16"):
        return large(x, t).float().square().mean()


full = kept_bytes(large, large_loss)
half = kept_bytes(large, half_precision_loss)
print(f"kept in fp32: {full / 1e6:.1f} MB, in bf16: {half / 1e6:.1f} MB")
with torch.no_grad():
    difference = half_precision_loss() / large_loss() - 1
print(f"the loss differs by {abs(difference):.2%}")
```

Expected output:

```text
kept in fp32: 192.6 MB, in bf16: 129.0 MB
the loss differs by 0.00%
```

The memory does not fall to exactly one half. Some parts, such as the layer normalization, stay in fp32 because they need the digits.

## Trade time for memory

**Gradient checkpointing** goes against our intuition. The forward pass throws the results inside each block away. It keeps only what goes into the block. When the backward pass reaches a block, the block runs once more, and its results appear again.

So the memory falls a lot, and the step takes between a fifth and a half longer. Use it only when the memory is full. It is not a tool for speed.

```python
import copy

saving = checkpoint_blocks(copy.deepcopy(large))
plain = report("keep everything")
thrifty = report("checkpointing", lambda: saving(x, t).square().mean(), saving)
print(f"memory divided by {plain[1] / thrifty[1]:.1f}, time times {thrifty[0] / plain[0]:.2f}")
```

Expected output:

```text
keep everything       0.063 s    193 MB kept
checkpointing         0.070 s     13 MB kept
memory divided by 15.1, time times 1.12
```

There is another way to save memory. With **gradient accumulation** we cut a batch into parts, and add up their gradients. Then we take one step. The result equals one step with the large batch, but only one part is in memory at a time.

Watch the last part, because it can be smaller than the others. Each part must count by its size. Otherwise the small one has too much influence.

```python
import torch


def gradients_in_parts(loss, batch: torch.Tensor, parts: int) -> float:
    """Add up the gradients of a batch in several parts. Returns the loss of the whole batch."""
    total = 0.0
    for some in batch.chunk(parts):
        value = loss(some) * len(some) / len(batch)
        value.backward()  # adds to the gradients that are already there
        total += value.item()
    return total
```

We compare one batch of 10 shapes with three parts of 4, 4 and 2 shapes.

```python
many, times = torch.randn(10, 512, 8), torch.rand(10)


def loss_of(rows: torch.Tensor) -> torch.Tensor:
    """The loss of some shapes."""
    return large(many[rows], times[rows]).square().mean()


large.zero_grad()
loss_of(torch.arange(10)).backward()
at_once = large.leave.weight.grad.clone()
large.zero_grad()
gradients_in_parts(loss_of, torch.arange(10), parts=3)
gap = (large.leave.weight.grad - at_once).abs().max() / at_once.abs().max()
large.zero_grad()
print(f"largest difference: {gap:.6%}")
for count in (10, 4):
    size = kept_bytes(large, lambda: loss_of(torch.arange(count)))
    print(f"{count:2} shapes at a time keep {size / 1e6:4.0f} MB")
```

Expected output:

```text
largest difference: 0.000171%
10 shapes at a time keep  482 MB
 4 shapes at a time keep  193 MB
```

## Compile the network

Python gives its orders one by one. **Compiling** reads the whole block first. Then it joins small steps into larger ones, so the numbers travel less between memory and processor.

Two rules help:

- Compile each block, not the whole network. All blocks are alike, so PyTorch does the work once.
- Keep the sizes of the tensors fixed. A new size can mean compiling again.

The first step takes many seconds, unless PyTorch still has the result of an earlier run. This pays off in a run with thousands of steps, and it is a waste in a short test. Compiling on a processor also needs a C++ compiler, and not every computer has one. So we try it first.

```python
def compile_problem() -> str:
    """Why this computer cannot compile networks, or an empty text when it can."""
    try:
        double = torch.compile(lambda x: (x * 2).cos())
        double(torch.ones(4))
    except Exception as problem:  # every system fails in its own way
        return f"this computer cannot compile: {type(problem).__name__}"
    return ""


def compile_blocks(model: torch.nn.Module) -> torch.nn.Module:
    """Compile every block in place. The names of the weights stay the same."""
    for block in blocks_of(model):
        block.compile()
    return model


def with_speed(loss, speed):
    """Wrap loss(model, step) with the speed-ups that a settings file asks for."""
    ready = weakref.WeakSet()

    def faster(model: torch.nn.Module, step: int) -> torch.Tensor:
        """The same loss, faster or with less memory."""
        if model not in ready:
            ready.add(model)
            if speed.grad_checkpointing:
                checkpoint_blocks(model)
            if speed.compile:
                compile_blocks(model)
        with lower_precision(next(model.parameters()).device, speed.precision):
            return loss(model, step)

    return faster
```

The last function connects everything with the settings file. The section `[speed]` has the three switches `precision`, `compile` and `grad_checkpointing`. The training loop reads them.

```python
problem = compile_problem()
if problem:
    print(problem)
else:
    quick = compile_blocks(copy.deepcopy(large))
    start = time.perf_counter()
    quick(x, t).square().mean().backward()
    print(f"first step, with compiling: {time.perf_counter() - start:.1f} s")
    report("compiled", lambda: quick(x, t).square().mean(), quick)
    print("same answer:", torch.allclose(quick(x, t), large(x, t), atol=1e-4))
```

Expected output:

```text
first step, with compiling: 7.0 s
compiled              0.049 s    164 MB kept
same answer: True
```

## A better optimizer

All tools so far make a *step* cheaper. A better optimizer needs *fewer steps*.

Think of a weight matrix as a machine with many directions. The gradient often pushes strongly in a few directions, and hardly at all in the others. AdamW follows these pushes. So a few directions learn quickly, and the rest is slow.

**Muon** evens this out. It changes the update so that all directions get about the same push. There is an exact way to do this, but it is slow. Muon uses a trick: a short formula that is applied five times. Each time, weak directions grow and strong ones stay near 1.

Muon works only for matrices. For all other weights, such as shifts and scales, we keep AdamW.

```python
import torch


def even_out(update: torch.Tensor, rounds: int = 5) -> torch.Tensor:
    """Change a matrix so that it pushes about equally in all directions."""
    tall = update.shape[0] > update.shape[1]
    x = update.T if tall else update
    x = x / x.norm().clamp(min=1e-7)
    for _ in range(rounds):  # x -> 3.4445 x - 4.7750 x³ + 2.0315 x⁵, for the strengths
        square = x @ x.T
        x = 3.4445 * x + (-4.7750 * square + 2.0315 * square @ square) @ x
    return x.T if tall else x
```

Let us look at the strengths of eight directions, before and after.

```python
torch.manual_seed(0)
lopsided = torch.randn(32, 8) @ torch.diag(torch.logspace(0, -2, 8))
for name, matrix in (("before", lopsided / lopsided.norm()), ("after", even_out(lopsided))):
    print(f"{name:7}", [round(v, 2) for v in torch.linalg.svdvals(matrix).tolist()])
```

Expected output:

```text
before  [0.79, 0.55, 0.25, 0.11, 0.06, 0.04, 0.02, 0.01]
after   [1.1, 0.97, 0.94, 0.77, 0.75, 0.72, 0.68, 0.68]
```

The strongest direction was about 100 times stronger than the weakest one. Afterwards they are close together. They are not exactly 1, and they do not have to be.

The class below is a normal PyTorch optimizer. It keeps a running average of the gradients, called momentum, and evens out the result. The factor `0.2 * √(longer side)` makes its steps about as large as those of AdamW.

```python
class Muon(torch.optim.Optimizer):
    """Muon for matrices, and AdamW for all other weights."""

    def __init__(self, params, lr: float = 1e-3, weight_decay: float = 0.01):
        params = list(params)
        groups = [{"params": [p for p in params if p.ndim == 2], "matrix": True},
                  {"params": [p for p in params if p.ndim != 2], "matrix": False}]
        super().__init__(groups, {"lr": lr, "weight_decay": weight_decay})

    def matrix_step(self, p: torch.Tensor, notes: dict) -> torch.Tensor:
        """The direction for a matrix."""
        speed = notes.setdefault("speed", torch.zeros_like(p))
        speed.mul_(0.95).add_(p.grad)
        return even_out(p.grad + 0.95 * speed) * 0.2 * max(p.shape) ** 0.5

    def other_step(self, p: torch.Tensor, notes: dict) -> torch.Tensor:
        """The direction for any other weight, as in AdamW."""
        if not notes:
            notes |= {"steps": torch.tensor(0.0)}
            notes |= {"speed": torch.zeros_like(p), "size": torch.zeros_like(p)}
        notes["steps"] += 1
        notes["speed"].lerp_(p.grad, 0.1)
        notes["size"].lerp_(p.grad**2, 0.001)
        n = notes["steps"].item()
        size = (notes["size"] / (1 - 0.999**n)).sqrt()
        return notes["speed"] / (1 - 0.9**n) / (size + 1e-8)

    @torch.no_grad()
    def step(self) -> None:
        """Move every weight that has a gradient."""
        for group in self.param_groups:
            direction = self.matrix_step if group["matrix"] else self.other_step
            for p in group["params"]:
                if p.grad is not None:
                    way = direction(p, self.state[p])
                    p.mul_(1 - group["lr"] * group["weight_decay"]).sub_(way, alpha=group["lr"])
```

Now a fair race. Both train the same network on the saved codes, for the same number of steps and with the same learning rate. We tried several rates for both, and 0.008 was good for each of them.

```python
from flow3d.core.stages import Latent


def race(kind, steps: int = 250, peak: float = 0.008) -> tuple[list[float], float]:
    """Train from the same start. Returns the loss of every step, and the seconds."""
    torch.manual_seed(0)
    model = build("generator", "dense_flow", settings)
    optimizer, losses = kind(model.parameters(), lr=peak, weight_decay=0.01), []
    start = time.perf_counter()
    for i in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = peak * min(1, (i + 1) / 20) * (1 - 0.95 * i / steps)
        picked = torch.randint(0, len(codes), (settings.train.batch_size,))
        loss = model.loss(Latent(codes[picked]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses, time.perf_counter() - start


results = {"AdamW": race(torch.optim.AdamW), "Muon": race(Muon)}
for name, (losses, took) in results.items():
    marks = [sum(losses[i - 20 : i]) / 20 for i in (50, 100, 150, 200, 250)]
    print(f"{name:6} {took:4.0f} s  loss:", [round(m, 2) for m in marks])
```

Expected output:

```text
AdamW    20 s  loss: [1.22, 0.82, 0.6, 0.49, 0.43]
Muon     13 s  loss: [1.32, 0.75, 0.49, 0.37, 0.33]
```

Muon reaches the final loss of AdamW much earlier. Each of its steps takes a little longer. In a larger network this extra time hardly counts, because the optimizer is a small part of the step.

A lower training loss is a good sign, but it is no proof of better shapes. When you change an optimizer in a real project, compare the shapes too.

## Batches of similar size

So far, every shape had 64 tokens. From chapter 12 on, a shape has as many tokens as its surface needs. A batch must be a full block of numbers, so short shapes are filled up with empty tokens. This filling is called **padding**. The card works on it like on real tokens, and all that work is lost.

The cure is to put shapes of similar size together. We also give up a fixed number of shapes for each batch. Instead we limit the number of tokens. So a batch holds a few large shapes or many small ones, and it always fills the memory equally well.

There is one danger. If we always went from small to large, the training would first see only lamps, and at the end only shelves. So we shuffle first, sort only inside large groups, and shuffle the finished batches again.

```python
import torch


def size_batches(sizes: list[int], limit: int, seed: int, group: int = 256) -> list[list[int]]:
    """Batches of shape numbers. Shapes x largest size stays below the limit in each of them."""
    if max(sizes) > limit:
        raise ValueError(f"one shape has {max(sizes)} tokens, more than the limit of {limit}")
    random = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(sizes), generator=random).tolist()
    batches = []
    for start in range(0, len(order), group):
        batch = []
        for i in sorted(order[start : start + group], key=lambda i: sizes[i]):
            if (len(batch) + 1) * sizes[i] > limit:  # sizes[i] is the largest so far
                batches.append(batch)
                batch = []
            batch.append(i)
        batches.append(batch)
    return [batches[i] for i in torch.randperm(len(batches), generator=random).tolist()]


def wasted(batches: list[list[int]], sizes: list[int]) -> float:
    """The share of all tokens that is only padding."""
    full = sum(len(batch) * max(sizes[i] for i in batch) for batch in batches)
    return 1 - sum(sizes[i] for batch in batches for i in batch) / full
```

As an example we count the cells that touch the surface of each piece of furniture. This is how many tokens the shape will need in chapter 13.

```python
sizes = (every_grid.abs() < 0.87 / 32).flatten(1).sum(1).tolist()
simple = [list(range(i, min(i + 16, len(sizes)))) for i in range(0, len(sizes), 16)]
limit = 16 * max(sizes) // 2
sorted_well = size_batches(sizes, limit, seed=0)
print(f"cells per shape: {min(sizes)} to {max(sizes)}")
for name, batches in (("16 shapes each", simple), ("similar sizes", sorted_well)):
    print(f"{name:15} {len(batches):3} batches, {wasted(batches, sizes):4.0%} padding")
```

Expected output:

```text
cells per shape: 1152 to 9628
16 shapes each   64 batches,  46% padding
similar sizes    58 batches,   6% padding
```

## More tools for later

Two more tools speed up the finished model instead of its training:

- *Few-step distillation* teaches a second model to make shapes in 1 to 4 steps instead of 25. Chapter 19 builds it.
- *Less memory when making shapes* matters for small cards. Chapter 22 cuts the decoder into pieces, and moves parts of the model out of the way.

## Before and after

Now we join the tools that help on a processor, and compare them with the beginner's step. The command does the same on your computer, and on a graphics card it includes bf16 or fp16:

```bash
uv run flow3d bench
```

```python
from flow3d.cli.bench import measure, print_table

rows = measure("cpu", size="small", say=lambda text: None)
print_table(rows)
start_time, end_time = rows[0].seconds, rows[-1].seconds
print(f"\nThe whole step is {start_time / end_time:.1f} times faster.")
folder.cleanup()
```

Expected output:

```text
                    s per step  speed  MB kept same loss
simple step              0.190   1.0x      191       yes
saved codes              0.056   3.4x      191       yes
built-in attention       0.167   1.1x      174       yes
compiled blocks          0.163   1.2x      165       yes
checkpointing            0.189   1.0x       13       yes  saves memory, costs time
all for speed            0.039   4.9x      165       yes

The whole step is 4.9 times faster.
```

Read the table line by line. "Alone" means that only this tool is switched on. The gains do not add up exactly, because a faster part leaves less time to save.

The column "same loss" matters most. A fast step that calculates something else is worthless. So the command compares the loss of every version with the simple one.

These numbers come from a laptop processor. On a graphics card the order is different: bf16 and built-in attention help much more there. We have not measured it yet, so the [list of targets](../../docs/targets.md) marks these numbers as estimates.

### In which order?

1. Measure with a profile.
2. Save what never changes.
3. Switch on bf16, or fp16 on a card from before 2020. Check the loss.
4. Compile, if the run is longer than about 10 minutes.
5. Try Muon, with its own learning rate.
6. Only when the memory is full: use smaller parts with accumulation, and then checkpointing.

## The script

`script.py` measures all tools on your computer, and saves the table.

```python
import argparse
import json
from pathlib import Path

from flow3d.cli.bench import measure, print_table


def main(argv: list[str] | None = None) -> list:
    """Measure every tool, print the table, and save it. Returns the rows."""
    parser = argparse.ArgumentParser(description="Measure each way to train faster")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--size", default="small", choices=("tiny", "small", "large"))
    parser.add_argument("--out", type=Path, default=Path("output/bench.json"))
    args = parser.parse_args(argv)
    rows = measure(args.device, args.size)
    print_table(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps([vars(row) for row in rows], indent=2), encoding="utf-8")
    return rows
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| A tool seems to make everything 100 times faster | The clock did not wait for the graphics card | Call `wait` before you read the clock |
| The loss suddenly becomes `nan` | fp16 without `LossScale`, or a step that is too large | Use bf16 or `LossScale`, and keep the limit on the gradient |
| New shapes are bad after the autoencoder was trained again | Old codes were still on the disk | Store a fingerprint with them, as `remember` does |
| Compiling makes the run slower | The sizes change, or the run is short | Fix the sizes, or switch it off |
| Out of memory, but only sometimes | A batch with one very large shape | Limit the tokens of each batch, not the shapes |
| Muon makes the loss jump | A learning rate made for another optimizer | Start with the rate of AdamW, then try twice as much |

## Going bigger

| | This chapter | Pro size |
|---|---|---|
| Tokens per shape | 64 to 512 | 2,000 to 10,000 |
| Slowest part | Making grids and codes | The transformer, and loading data from the disk |
| Precision | fp32 on a processor | bf16 everywhere, sometimes 8 bits |
| Memory | Not a problem | Checkpointing in most runs |
| Saved codes | A few megabytes | Hundreds of gigabytes, read by several helpers |

## Recap

- Measure first: a profile shows the slow part, and it is rarely the one you expect.
- Save the results of every fixed network, together with a fingerprint.
- Built-in attention, bf16 and compiling make steps faster, and Muon needs fewer of them.
- Checkpointing and accumulation save memory. The first one costs time.
- After every change, check that the result is still the same.

## Quiz

Answer first, then open the explanation.

**Question 1.** A step takes 1 second: 0.6 s to encode shapes, 0.4 s to train. A friend makes the training part twice as fast. How long does a step take now?

- A. 0.5 s
- B. 0.8 s
- C. 0.7 s

<details><summary>Show the answer</summary>

- A is wrong. Only the training part got faster, not the whole step.
- B is right. 0.6 + 0.2 = 0.8. Work on the largest part first: saved codes would bring 0.4 s.
- C is wrong. Half of 0.4 is 0.2, and the 0.6 stay.

Read again: [Measure first](#measure-first).

</details>

**Question 2.** Your memory is full, and the step is fast enough. What helps, without any other change to the result?

- A. A larger batch
- B. Muon instead of AdamW
- C. Gradient checkpointing, or accumulation in smaller parts

<details><summary>Show the answer</summary>

- A is wrong. This needs even more memory.
- B is wrong. Muon saves steps, not much memory, and it changes the path of the training.
- C is right. Both keep fewer results at a time, and the gradients stay the same.

Read again: [Trade time for memory](#trade-time-for-memory).

</details>

**Question 3.** Why do the weights stay in fp32 when the calculations use bf16?

- A. Small learning steps would round to nothing in bf16
- B. bf16 cannot hold large numbers
- C. Graphics cards cannot store bf16

<details><summary>Show the answer</summary>

- A is right. bf16 has 2 to 3 correct digits, and one step often changes only the fourth digit.
- B is wrong. It can hold numbers as large as fp32. That is the weak point of fp16.
- C is wrong. They can, and the kept results are stored this way.

Read again: [Lower precision](#lower-precision).

</details>

**Question 4.** You measure a step on a graphics card without waiting for it. What does the clock show?

- A. The true time, a little too long
- B. Nothing: the program crashes
- C. Mostly the time that Python needs to give its orders

<details><summary>Show the answer</summary>

- A is wrong. It is far too short, because the card is still working.
- B is wrong. It runs without any warning. That is what makes this mistake dangerous.
- C is right. The card works on its own, so the clock stops too early.

Read again: [Measure first](#measure-first).

</details>

**Question 5.** Why do we shuffle before we sort shapes by size?

- A. So that every batch has the same number of shapes
- B. So that the training does not see all small shapes first and all large ones last
- C. So that there is no padding at all

<details><summary>Show the answer</summary>

- A is wrong. The number of shapes differs. The number of tokens is what we limit.
- B is right. We sort only inside random groups, and shuffle the batches again.
- C is wrong. A little padding always stays, unless all sizes are equal.

Read again: [Batches of similar size](#batches-of-similar-size).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch08.e1 | warm-up | Add up the memory of a network |
| ch08.e2 | warm-up | Choose the right tool for each problem |
| ch08.e3 | core | Find the slowest part with a profile |
| ch08.e4 | core | Repair accumulation with parts of different size |
| ch08.e5 | stretch | Find saved codes that are out of date |

## Further reading

- [Efficiency techniques](../../docs/resources.md#8-efficiency-techniques) lists the papers and tools behind this chapter.
- [What training costs](../../docs/resources.md#7-what-training-costs) shows why a factor of three matters.
- [Ten good habits](../../docs/patterns.md) has two habits about measuring and saving.
