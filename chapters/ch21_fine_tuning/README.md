<!-- GENERATED from main.py: edit main.py, not this file -->
# Fine-tuning a Large Open 3D Model

*Last verified: 2026-12-27.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch21_fine_tuning/main.ipynb), or on your own computer.

**In one sentence:** We freeze a finished model, and train only a few small extra matrices, so that it learns new objects from a small collection.

**Everyday analogy:** A trained cook does not have to go back to school for a new dish. You give the cook a small card with notes. Take the card away, and the cook works as before.

## What you will build

To teach a finished model something new is called **fine-tuning**. You will build **low-rank adaptation (LoRA)**, the usual way to do it. First you teach your own small model to make chairs, which it has never seen. Then you load TripoSG into code that you know already. It is an open model with 1.4 billion weights.

![A frozen model gets small extra matrices, learns from a few objects, and is compared with itself](images/overview.svg)

## At a glance

After this chapter you can:

- Teach a finished model new shapes by training only a small part of its size
- Check whether a model can store your objects before you train anything
- Notice when a model copies its training shapes
- Load the weights of a large open model into code that you know
- Choose between using, fine-tuning and building a model, and read its license

| | |
|---|---|
| Read first | chapter 09, chapter 10, chapter 11, chapter 18 |
| Reading time | about 60 minutes |
| Computing time | about 3 minutes on a laptop without a GPU |
| In Google Colab | not measured yet |
| With the exercises | about 3.5 hours, or 7 hours with the full-size work on a graphics card (estimate) |
| Memory and disk | 3 GB and 0.2 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (optional), Practitioner (required) |

## Small matrices next to large ones

A finished model knows a lot about shapes in general. If you train all of its weights on 200 lamps, two things happen. You need several times the memory of the model, and the model forgets much of what it knew.

LoRA leaves every old weight alone. Next to a large matrix, it places two thin ones. The first squeezes the input down to a few numbers. The second brings these few numbers up to the full size. Their answer is added to the old answer.

### Work it out on paper

An old layer passes two numbers on without a change: (3, 1) becomes (3, 1). We want (4, 1) for this input. Our extra pair squeezes to a single number.

1. *Down.* The first matrix is (1, 2). So the input becomes 1 · 3 + 2 · 1 = 5.
2. *Up.* The second matrix starts with zeros: (0, 0). So the pair adds nothing, and the answer is still (3, 1).
3. *Compare.* The error is (3 - 4, 1 - 1) = (-1, 0). The loss is the sum of the squares, 1.
4. *Slope.* For the second matrix, it is 2 · error · 5 = (-10, 0).
5. *Step.* With a learning rate of 0.01, the second matrix becomes (0.1, 0). Now the pair adds 5 · 0.1 = 0.5, and the answer is (3.5, 1). Half of the error is gone.

Because the second matrix starts with zeros, the model behaves at first exactly as before. This is important: the training starts from everything that the model knows.

How much do we save? A matrix of 2,048 x 2,048 has 4.2 million weights. A pair that squeezes to 16 numbers has 2 · 2,048 · 16 = 65,536 weights, which is 1.6 percent. The number 16 is called the **rank**.

```python
from pathlib import Path

import torch
import torch.nn as nn

from flow3d.core.fit import averaged_weights
from flow3d.core.runs import RunFolder
from flow3d.core.settings import SettingsError
from flow3d.core.stages import Generator, Latent, build, find, register
from flow3d.train.precision import checkpoint_blocks

PARTS = ("ask", "tell", "join")  # the matrices inside every attention layer


class Pair(nn.Module):
    """Two thin matrices. Together they change what one frozen layer does."""

    def __init__(self, inside: int, outside: int, rank: int):
        super().__init__()
        self.down = nn.Linear(inside, rank, bias=False)
        self.up = nn.Linear(rank, outside, bias=False)
        nn.init.zeros_(self.up.weight)  # at first, the pair changes nothing

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The extra part of the answer."""
        return self.up(self.down(x.to(self.down.weight.dtype)))
```

Check the example on paper:

```python
from flow3d.finetune.lora import Pair

old, pair = torch.eye(2), Pair(2, 2, rank=1)
pair.down.weight.data = torch.tensor([[1.0, 2.0]])
x, wanted = torch.tensor([3.0, 1.0]), torch.tensor([4.0, 1.0])
print("before:", (old @ x + pair(x)).tolist())
(old @ x + pair(x) - wanted).square().sum().backward()
print("slope of the second matrix:", pair.up.weight.grad.flatten().tolist())
pair.up.weight.data -= 0.01 * pair.up.weight.grad
print("after one step:", [round(v, 3) for v in (old @ x + pair(x)).tolist()])
```

Expected output:

```text
before: [3.0, 1.0]
slope of the second matrix: [-10.0, 0.0]
after one step: [3.5, 1.0]
```

Now all pairs for a whole model. We put them next to the matrices of the attention layers, because these decide what looks at what. This is a common choice. The pairs are a small model of their own, so only they are trained and saved.

```python
class Additions(nn.Module):
    """One pair for every chosen layer of a model. Only these are trained and saved."""

    def __init__(self, model: nn.Module, rank: int, parts: tuple[str, ...] = PARTS):
        super().__init__()
        layers = dict(model.named_modules())
        self.names = [
            name
            for name, layer in layers.items()
            if isinstance(layer, nn.Linear) and name.split(".")[-1] in parts
        ]
        self.pairs = nn.ModuleList(
            Pair(layers[n].in_features, layers[n].out_features, rank) for n in self.names
        )
```

How does a pair get into a layer that somebody else has written? PyTorch has *hooks* for this. A hook is a function that PyTorch calls after a layer has run. It may change the answer. So we do not touch the code of the old model at all.

```python
class Tuned:
    """A frozen model that can use additions. It holds the hooks between both."""

    def __init__(self, model: nn.Module, names: list[str]):
        self.model, self.now, self.strength = model.requires_grad_(False), None, 1.0
        layers = dict(model.named_modules())
        for number, name in enumerate(names):
            layers[name].register_forward_hook(self._add(number))

    def _add(self, number: int):
        """The hook for one layer."""

        def hook(_layer, inputs, answer: torch.Tensor):
            """Called after each run of the layer. It adds what the pair says."""
            if self.now is None or self.strength == 0:
                return answer
            return answer + (self.strength * self.now.pairs[number](inputs[0])).to(answer.dtype)

        return hook

    def use(self, additions: Additions | None, strength: float = 1.0) -> nn.Module:
        """The model with these additions, or without any."""
        self.now, self.strength = additions, strength
        return self.model
```

## A small world with a gap

To see what fine-tuning can do, we need a model with a gap in its knowledge. We build one with the settings of chapter 10. It makes toy furniture from sets of vectors.

- The *autoencoder* learns all seven kinds of furniture. In real life, this part has seen the most: the one of TripoSG has learned from about two million objects.
- The *generator* learns only six kinds. **It never sees a chair.**

```python
import tempfile
from pathlib import Path

from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load

SMALL = Path("chapters/ch10_vecset_flow/configs/smoke.toml")
SMALL = SMALL if SMALL.exists() else Path("../ch10_vecset_flow/configs/smoke.toml")
place = tempfile.TemporaryDirectory()
runs, quiet = Path(place.name), lambda _: None
KNOWN = ["table", "stool", "shelf", "lamp", "sofa", "bed"]

first = Pipeline(RunFolder.create(load(SMALL, ["run.name=coder"]), runs), say=quiet)
first.train_autoencoder()
old_settings = load(SMALL, ["run.name=old", f"autoencoder.from_run={first.folder.path}"])
old_settings.data.categories = KNOWN
old = Pipeline(RunFolder.create(old_settings, runs), say=quiet)
old.train_autoencoder()
old.train_generator()
print(f"the generator has {sum(p.numel() for p in old.generator.parameters()):,} weights")
```

Expected output:

```text
the generator has 1,214,600 weights
```

## First check your objects

Your new objects are the most important part of a fine-tuning. Three checks save you from wasted hours.

**Can the model store them at all?** The autoencoder stays frozen. A shape that it cannot store will never come out of the generator, however long you train. So rebuild your objects first.

```python
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from flow3d.core.conventions import read_mesh
from flow3d.core.device import seeded
from flow3d.core.metrics import overlap_matrix
from flow3d.core.stages import GridField
from flow3d.geometry.points import sample_surface
from flow3d.geometry.render import render


def storable(run, shapes: GridField) -> torch.Tensor:
    """How well the frozen autoencoder rebuilds each shape: overlap from 0 to 1."""
    rebuilt = run.rebuild(shapes).values
    return overlap_matrix(rebuilt, shapes.values.cpu()).diag()
```

We try it with 32 chairs. And we try it with the simple solids of chapter 00, such as rings and balls, which are very different from furniture:

```python
from dataclasses import replace

from flow3d.core.stages import build
from flow3d.finetune.prepare import storable


def objects(source: str, split: str, count: int, **data):
    """Some objects of a shape source, as this run would load them."""
    size = {"train_shapes": count, "test_shapes": count}
    wanted = replace(old_settings, data=replace(old_settings.data, source=source, **size, **data))
    return build("shape_source", source, wanted).items(split)


chairs = objects("toy_furniture", "test", 32, categories=["chair"])
solids = objects("formula", "test", 32, categories=[])
stored = {"chairs": storable(old, chairs), "solids": storable(old, solids)}
for name, overlap in stored.items():
    print(f"{name}: rebuilt with an overlap of {overlap.mean():.2f}, worst {overlap.min():.2f}")
```

Expected output:

```text
chairs: rebuilt with an overlap of 0.84, worst 0.69
solids: rebuilt with an overlap of 0.33, worst 0.01
```

The chairs pass. The solids do not: this autoencoder has never needed anything like a ball. If this happens with your objects, choose another model, or train the autoencoder, too.

**Are there enough, and are some held out?** About 100 objects of one kind is a good start. Keep at least one in ten away from the training. Without them, you cannot see whether the model learns or only remembers.

**May you use them?** You need the right to use every single object, as in chapter 03. This is also true for models that you have bought. Many shops do not allow the training of models.

## Learn from 150 chairs

The additions become a generator of our project, with the name `lora_flow`. First, a function that opens the old model with its weights. Please look at the last lines. The generator has learned with latents that were scaled in a certain way, as in chapter 07. The new latents must be scaled with *the same old numbers*, not with their own.

```python
def check_base(name: str) -> None:
    """Refuse generators with several stages: each of them would need its own additions."""
    kind = find("generator", name)
    if kind.parts is not Generator.parts or name in ("lora_flow", "few_step", "simple"):
        raise SettingsError(f"generator {name!r} cannot be fine-tuned. Use vecset_flow or similar")


def open_base(settings) -> Generator:
    """The finished generator to start from, with its weights and its scale."""
    start = settings.finetune.from_run
    if start == "reused:triposg":
        from flow3d.finetune.triposg import TripoFlow

        return TripoFlow(settings)
    run = RunFolder(Path(start))
    if not run.finished("generator"):
        raise SettingsError(f"{run.path} has no finished generator")
    base = build("generator", run.settings.generator.name, run.settings)
    base.load_state_dict(averaged_weights(run.load("generator")[0]))
    if run.checkpoint("latent_scale").exists():
        known, _ = run.load("latent_scale")
        base.scale = known["mean"], known["std"]
    return base
```

The generator itself is short. It uses the loss and the sampler of the old model, whatever they are. Only the additions are given to the training loop.

```python
@register("generator", "lora_flow")
class LoraFlow(Generator):
    """A finished generator with small additions that learn something new."""

    def __init__(self, settings):
        super().__init__()
        base = open_base(settings).eval()
        if settings.speed.grad_checkpointing:
            checkpoint_blocks(base)
        base.steps, base.strength = settings.sample.steps, settings.sample.guidance
        self.additions = Additions(base, settings.finetune.rank)
        self.scale, self.strength = base.scale, settings.finetune.scale
        # The old model knows best how it wants to see photos.
        self.photos, self.photo_from_file = base.photos, base.photo_from_file
        self.frozen_bytes = sum(p.numel() * p.element_size() for p in base.parameters())
        self._tuned = Tuned(base, self.additions.names)  # not a module, so it is never saved

    def base(self, additions: Additions) -> Generator:
        """The old model on the right device, with these additions."""
        model = self._tuned.use(additions, self.strength)
        return model.to(next(additions.parameters()).device)

    def parts(self) -> list:
        """Only the additions are trained."""
        return [("generator", self.additions, self.loss_with)]

    def loss_with(self, additions: Additions, latent: Latent, seen) -> torch.Tensor:
        """The usual loss of the old model."""
        return self.base(additions).loss(latent, seen)

    def loss(self, latent: Latent, seen=None) -> torch.Tensor:
        """The same, with its own additions."""
        return self.loss_with(self.additions, latent, seen)

    def sample(self, condition, seed: int, count: int = 1) -> Latent:
        """New latents in the usual way of the old model."""
        return self.base(self.additions).sample(condition, seed, count)
```

Now the training. `finetune_settings` belongs to the command `flow3d train finetune`. It copies the settings of the old run and changes what is needed.

```python
from flow3d.cli.train import finetune_settings

EASY = ["data.categories=['chair']", "data.test_shapes=64", "train.steps=400", "optim.lr=5e-3"]


def tune(name: str, count: int, steps: int = 400) -> Pipeline:
    """Fine-tune the old model with some chairs."""
    changes = [*EASY, f"run.name={name}", f"data.train_shapes={count}", f"train.steps={steps}"]
    settings = finetune_settings(str(old.folder.path), changes)
    run = Pipeline(RunFolder.create(settings, runs), say=quiet)
    run.train_autoencoder()
    run.train_generator()
    return run


new = tune("new", 150)
small = sum(p.numel() for p in new.generator.additions.parameters())
share = small / sum(p.numel() for p in old.generator.parameters())
print(f"{small:,} weights were trained, {share:.1%} of the old model")
```

Expected output:

```text
28,672 weights were trained, 2.4% of the old model
```

## Before and after

With a strength of 0, the additions are switched off, and we get the old model. So one run holds both, and we can compare them with the same noise. The strength may also lie in between:

```python
from flow3d.core.metrics import overlap_matrix
from flow3d.core.pictures import make_sheet, shade
from flow3d.core.show import show

unseen = new.items("test").values
rows, closest = [("real chairs that were held out", shade(unseen[:8]))], {}
for strength in (0.0, 0.5, 1.0):
    new.generator.strength = strength
    made = new.sample(seed=5, count=64)[0].values
    closest[strength] = overlap_matrix(made, unseen).amax(dim=1).mean().item()
    rows.append((f"strength {strength}", shade(made[:8])))
    print(f"strength {strength}: overlap with the closest real chair {closest[strength]:.2f}")
show(make_sheet(rows), "strength",
     "The same noise becomes beds and sofas, then mixtures, then chairs")  # fmt: skip
```

Expected output:

```text
strength 0.0: overlap with the closest real chair 0.20
strength 0.5: overlap with the closest real chair 0.47
strength 1.0: overlap with the closest real chair 0.77
```

![The same noise becomes beds and sofas, then mixtures, then chairs](expected/images/strength.png)

The picture shows what we wanted: the same noise, and now chairs. In between, the shapes are mixtures. So the strength is useful when a fine-tuned model has become too one-sided.

## Is it learning, or only copying?

With few objects and many steps, a model starts to repeat its training shapes. This is **overfitting**, as in chapter 18. Fine-tuning is where you will meet it most often, because your collection is small.

To detect it, we ask one question twice. How close is a shape to the nearest *training* shape? We ask this for the new shapes, and for real objects that were held out. If the new shapes are much closer than real ones ever are, the model copies.

```python
def nearest(shapes: torch.Tensor, others: torch.Tensor) -> float:
    """The overlap of each shape with the most similar other shape, on average."""
    return overlap_matrix(shapes, others).amax(dim=1).mean().item()


def copying_sign(made: torch.Tensor, training: torch.Tensor, unseen: torch.Tensor) -> float:
    """Above 0: new shapes are closer to the training shapes than real unseen objects are."""
    return nearest(made, training) - nearest(unseen, training)
```

Now a bad fine-tuning on purpose: only 4 chairs, and three times as many steps. Next to it, we train a new small model from zero on the 150 chairs, to be fair.

```python
from flow3d.finetune.prepare import copying_sign, nearest

few = tune("few", 4, steps=1200)
alone_settings = load(SMALL, ["run.name=alone", f"autoencoder.from_run={first.folder.path}",
                              *EASY, "data.train_shapes=150", "optim.lr=1e-3"])  # fmt: skip
alone = Pipeline(RunFolder.create(alone_settings, runs), say=quiet)
alone.train_autoencoder()
alone.train_generator()

new.generator.strength = 1.0
results = {}
for name, run in {"150 chairs": new, "4 chairs": few, "from zero": alone}.items():
    made, training = run.sample(seed=5, count=64)[0].values, run.items("train").values
    results[name] = nearest(made, unseen), copying_sign(made, training, unseen)
    print(f"{name:>10}: closest real chair {results[name][0]:.2f}, sign of copying "
          f"{results[name][1]:+.2f}")  # fmt: skip
```

Expected output:

```text
150 chairs: closest real chair 0.77, sign of copying -0.03
  4 chairs: closest real chair 0.80, sign of copying +0.22
 from zero: closest real chair 0.81, sign of copying +0.02
```

Look only at the first number, and the model with 4 chairs seems to be *better*. The second number shows the truth. Its shapes are far closer to its training chairs than real chairs ever are. It repeats what it has seen. With 150 chairs, the sign is close to 0, so the new chairs are as new as real ones.

The third line may surprise you: training from zero was just as good. Toy chairs are so simple that a small model learns them at once. So use our example to understand the method, and not as proof that you need it. The gain comes with a large model. There, starting from zero costs thousands of card days, as you saw in chapter 20.

Can you see it, too? Each new shape stands above the training chair that is closest to it:

```python
rows = []
for name, run in {"150 chairs": new, "4 chairs": few}.items():
    made, training = run.sample(seed=6, count=8)[0].values, run.items("train").values
    match = overlap_matrix(made, training).argmax(dim=1)
    rows += [(f"new, after {name}", shade(made)), ("closest in training", shade(training[match]))]
show(make_sheet(rows), "copies",
     "New chairs above their closest training chairs. After 4 chairs, they repeat")  # fmt: skip
```

![New chairs above their closest training chairs. After 4 chairs, they repeat](expected/images/copies.png)

With simple chairs, the eye is a poor judge. Both results look fine at first sight. That is the reason why we measure, and why we need objects that were held out. Exercise e3 shows a case with more variety, where you *can* see the copies.

What helps against copying, in this order: more objects, fewer steps, a smaller rank, a lower strength. Turned or mirrored copies of your objects are not new objects. They help only if the model should also make turned or mirrored shapes.

## The same with 1.4 billion weights

Now the real thing. [TripoSG](https://github.com/VAST-AI-Research/TripoSG) turns a photo into a shape. Its code and its weights have the MIT license. And it is built from parts that you know: a set of vectors, cross-attention and flow matching.

| Part | Our chapters | TripoSG |
|---|---|---|
| Vectors for one shape | 64 with 16 numbers | 2,048 with 64 numbers |
| Autoencoder | Chapter 09 | The same plan, 8 blocks in the encoder and 16 in the decoder |
| Flow network | Chapter 10, 4 blocks, width 128 | 21 blocks, width 2,048 |
| Photo | Chapter 11, a tiny encoder | DINOv2-large, 257 tokens |
| Time | Added inside of every block | One extra token at the front |

So we do not need its program. We write the few parts that differ, and then give our own code the published weights. **You may skip the code at first reading.** Go on at "Can your computer do it?".

The first difference is in the attention. Large models can become unstable when single matches between a query and a key grow too strong. TripoSG prevents this. It gives all queries and keys the same length before it compares them.

```python
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from flow3d.core.device import seeded
from flow3d.core.download import reused_part
from flow3d.core.settings import SettingsError
from flow3d.core.stages import Autoencoder, Generator, GridField, Latent, register
from flow3d.data.background import cut_out, open_photo
from flow3d.flow.paths import mix, velocity_target
from flow3d.flow.sampler import euler
from flow3d.flow.time_sampling import middle_times, uniform_times
from flow3d.models.image_guidance import follow
from flow3d.models.vecset_autoencoder import SetBlock, SetDecoder, VecSetField, far_points
from flow3d.nn.attention import Attention
from flow3d.nn.image_encoder import NEW_NAMES, DinoEncoder
from flow3d.train.precompute import fingerprint, remember


def even(x: torch.Tensor) -> torch.Tensor:
    """Give every row the same length, so that no single match can become too strong."""
    return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6).to(x.dtype)
```

With it, the attention of chapter 05 needs only one more line. Each head also learns how much every number counts.

```python
class EvenAttention(Attention):
    """Attention whose queries and keys all have the same length."""

    def __init__(self, width: int, heads: int, other: int | None = None):
        super().__init__(width, heads, other)
        self.ask_size = nn.Parameter(torch.ones(width // heads))
        self.tell_size = nn.Parameter(torch.ones(width // heads))

    def forward(self, x: torch.Tensor, other: torch.Tensor | None = None) -> torch.Tensor:
        """The same as in chapter 05, with one more line."""
        q = self.split(self.ask(x))
        k, v = (self.split(part) for part in self.tell(x if other is None else other).chunk(2, -1))
        q, k = even(q) * self.ask_size, even(k) * self.tell_size
        answer = F.scaled_dot_product_attention(q, k, v)
        return self.join(answer.transpose(1, 2).flatten(2))
```

The second difference: late blocks also receive the answer of an early block. The last block gets the answer of the first, and so on. This is called a *skip connection*. It carries fine details past the middle of the network.

```python
class TripoBlock(nn.Module):
    """Look at the shape, look at the photo, think. Late blocks also see an early result."""

    def __init__(self, width: int, heads: int, other: int, late: bool):
        super().__init__()
        if late:
            self.mix, self.mix_norm = nn.Linear(2 * width, width), nn.LayerNorm(width)
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(width) for _ in range(3))
        self.look = EvenAttention(width, heads)
        self.look_at_photo = EvenAttention(width, heads, other)
        self.think = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x: torch.Tensor, photo: torch.Tensor, early=None) -> torch.Tensor:
        """x: (batch, tokens, width). early: the answer of the matching early block."""
        if early is not None:
            x = self.mix_norm(self.mix(torch.cat([early, x], dim=-1)))
        x = x + self.look(self.norm1(x))
        x = x + self.look_at_photo(self.norm2(x), photo)
        return x + self.think(self.norm3(x))
```

The network puts the blocks together. Please watch the time. Ours runs from 0 (noise) to 1 (shape). TripoSG counts from 1,000 down to 0. Such small differences are the usual reason why borrowed weights produce only noise.

```python
def clock_waves(t: torch.Tensor, width: int) -> torch.Tensor:
    """The time as waves. TripoSG counts from 1000 (noise) down to 0 (shape)."""
    speeds = torch.exp(-math.log(10000) * torch.arange(width // 2, device=t.device) / (width // 2))
    angle = (1 - t.float())[:, None] * 1000 * speeds
    return torch.cat([angle.sin(), angle.cos()], dim=-1)
```

Early blocks put their answers on a stack. Late blocks take them from the top.

```python
class TripoNet(nn.Module):
    """The flow network of TripoSG. The time is an extra token at the front."""

    def __init__(self, channels=64, width=2048, layers=21, heads=16, other=1024):
        super().__init__()
        self.width, self.half = width, layers // 2
        self.enter = nn.Linear(channels, width)
        self.clock = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.blocks = nn.ModuleList(
            TripoBlock(width, heads, other, late=i > self.half) for i in range(layers)
        )
        self.norm, self.leave = nn.LayerNorm(width), nn.Linear(width, channels)

    def forward(self, x: torch.Tensor, t: torch.Tensor, photo: torch.Tensor) -> torch.Tensor:
        """x: (batch, tokens, channels). t: (batch,) from 0 (noise) to 1 (shape)."""
        kind = self.enter.weight.dtype
        clock = self.clock(clock_waves(t, self.width).to(kind))
        x, photo = torch.cat([clock[:, None], self.enter(x.to(kind))], dim=1), photo.to(kind)
        kept = []
        for i, block in enumerate(self.blocks):
            x = block(x, photo, kept.pop() if i > self.half else None)
            if i < self.half:
                kept.append(x)
        return self.leave(self.norm(x))[:, 1:].float()
```

### Give the weights our names

A file with weights is a long list of names and tables. The names of TripoSG differ from ours, but each table has its place. So we translate the names:

```python
FLOW_NAMES = {
    "time_proj.linear_1": "clock.0",
    "time_proj.linear_2": "clock.2",
    "proj_in": "enter",
    "norm_out": "norm",
    "proj_out": "leave",
    "skip_linear": "mix",
    "skip_norm": "mix_norm",
    "attn1.norm_q.weight": "look.ask_size",
    "attn1.norm_k.weight": "look.tell_size",
    "attn2.norm_q.weight": "look_at_photo.ask_size",
    "attn2.norm_k.weight": "look_at_photo.tell_size",
    "attn1": "look",
    "attn2": "look_at_photo",
    "to_out.0": "join",
    "ff.net.0.proj": "think.0",
    "ff.net.2": "think.2",
}
```

One case is harder. In chapter 05, a single matrix makes the keys and the values, called `tell`. TripoSG has separate matrices for queries, keys and values. It also deals their numbers out to the heads in another order. We found this out by reading its code. The next function puts the rows into our order.

```python
def join_heads(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int, cross: bool):
    """Our two matrices `ask` and `tell` from the three matrices of TripoSG.

    TripoSG puts q, k and v in one row and deals it out to the heads. So the first head finds its
    own q, k and v next to each other. We store all q first, and then all k and all v.
    """
    if cross:
        k, v = torch.cat([k, v]).unflatten(0, (heads, -1)).chunk(2, dim=1)
        return q, torch.cat([k.flatten(0, 1), v.flatten(0, 1)])
    parts = torch.cat([q, k, v]).unflatten(0, (heads, -1)).chunk(3, dim=1)
    q, k, v = (part.flatten(0, 1) for part in parts)
    return q, torch.cat([k, v])
```

Now everything for a whole file. We load the numbers in half precision, which saves half of the memory.

```python
def rename(weights: dict, names: dict[str, str], heads) -> dict[str, torch.Tensor]:
    """Published weights with our names. heads: a function from a name to a number of heads."""

    def ours(name: str) -> str:
        """Our name for one of theirs."""
        for old, new in names.items():
            name = name.replace(old, new)
        return name

    out = {}
    for name, values in weights.items():
        start, _, end = name.rpartition(".to_")
        if end in ("k.weight", "v.weight"):
            continue  # they come together with q
        if end != "q.weight":
            out[ours(name)] = values
            continue
        k, v = weights[f"{start}.to_k.weight"], weights[f"{start}.to_v.weight"]
        ask, tell = join_heads(values, k, v, heads(name), cross="attn2" in start)
        for part, matrix in (("ask", ask), ("tell", tell)):
            out[ours(f"{start}.{part}.weight")] = matrix
            out[ours(f"{start}.{part}.bias")] = torch.zeros(len(matrix), dtype=matrix.dtype)
    return out
```

PyTorch has a pretend device with the name *meta*. A model on it has shapes, but no numbers, so it needs no memory. We create the large network there. Then we put the loaded tables in.

```python
def read_weights(path: Path, kind: torch.dtype) -> dict[str, torch.Tensor]:
    """All tensors of a file in a smaller number format, one after the other to save memory."""
    with safe_open(str(path), framework="pt") as file:
        return {name: file.get_tensor(name).to(kind) for name in file.keys()}


def load_net(path: Path, kind: torch.dtype = torch.bfloat16, **size) -> TripoNet:
    """The flow network with its published weights, in half precision: 2.9 GB instead of 5.8."""
    with torch.device("meta"):  # no memory for weights that are replaced at once
        net = TripoNet(**size)
    heads = net.blocks[0].look.heads
    weights = rename(read_weights(path, kind), FLOW_NAMES, lambda _: heads)
    net.load_state_dict(weights, assign=True)
    return net.eval().requires_grad_(False)
```

### Is it really the same network?

Never trust a translation without a test. We ran the original program once with a tiny network of random weights, and saved its input and its answer. Our code must give the same answer with the same weights:

```python
from safetensors.torch import load_file, save_file

from flow3d.finetune.triposg import TripoNet, load_net

saved = Path("chapters/ch21_fine_tuning/tests/reference/flow.safetensors")
saved = saved if saved.exists() else Path("tests/reference/flow.safetensors")
known = load_file(saved)
weights = {name[4:]: values for name, values in known.items() if name.startswith("net.")}
save_file(weights, runs / "tiny.safetensors")
size = {"channels": 4, "width": 16, "layers": 5, "heads": 2, "other": 12}
tiny = load_net(runs / "tiny.safetensors", kind=torch.float32, **size)
answer = tiny(known["x"], 1 - known["sigma"], known["photo"])
difference = (answer - known["answer"]).abs().max().item()
print(f"largest difference between the original and our code: {difference:.0e}")
```

Expected output:

```text
largest difference between the original and our code: 0e+00
```

### The autoencoder and the photo

The autoencoder is that of chapter 09 with other waves for the positions. One number needs care: `UNITS`. Our fields contain distances, positive on the outside. The decoder of TripoSG answers in units of its own, with the opposite sign. We measured the factor with known shapes.

```python
UNITS = -600.0  # near the surface, its numbers are about -600 times the distance. We measured it.


def waves(points: torch.Tensor) -> torch.Tensor:
    """Positions for TripoSG: from -1 to 1, and 8 speeds without the factor pi."""
    points = points * 2
    angle = points[..., None] * 2.0 ** torch.arange(8, device=points.device)
    return torch.cat([points, angle.sin().flatten(-2), angle.cos().flatten(-2)], dim=-1)


class TripoDecoder(SetDecoder):
    """The decoder of chapter 09 with other waves."""

    def __init__(self, width: int, heads: int, channels: int, layers: int):
        super().__init__(width, heads, channels, layers)
        self.enter = nn.Linear(51, width)

    def answer(self, known: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
        """Distances (batch, count) at places (batch, count, 3), one shape after the other."""
        parts = [
            self.leave(self.ask(self.enter(waves(p[None]).to(k.dtype)), k[None]))[..., 0].float()
            for k, p in zip(known, places, strict=True)
        ]
        return torch.cat(parts) / UNITS
```

The encoder starts from a few chosen points on the surface. Each of them collects what it needs from all other points. As in chapter 06, it gives two answers for each number: a middle and a spread.

We need both, and we learned this the hard way. In TripoSG, 32 of the 64 channels are nearly empty: the middle is about 0, and the spread about 1. There, the generator has always seen pure noise. In our first test, we trained with the middles alone. The loss fell from 0.88 to 0.50, and it looked like a success. But much of it was false progress: the model learned that these channels are silent now, which is wrong. With the noise, the loss stays near 1.5, because nobody can predict pure noise. So remember: *a falling loss does not prove that a borrowed model gets what it expects.*

```python
class TripoEncoder(nn.Module):
    """The encoder of chapter 09 with more blocks."""

    def __init__(self, width: int, heads: int, channels: int, layers: int):
        super().__init__()
        self.enter = nn.Linear(54, width)
        self.blocks = nn.ModuleList(SetBlock(width, heads, cross=i == 0) for i in range(layers))
        self.leave = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * channels))

    def forward(self, points: torch.Tensor, normals: torch.Tensor, chosen: torch.Tensor):
        """Middle and spread of one vector for each chosen point. chosen: (batch, count)."""
        x = torch.cat([waves(points), normals], dim=-1).to(self.enter.weight.dtype)
        known = self.enter(x)
        x = known.gather(1, chosen[..., None].expand(-1, -1, known.shape[-1]))
        for i, block in enumerate(self.blocks):
            x = block(x, known) if i == 0 else block(x)
        middle, spread = self.leave(x).float().chunk(2, dim=-1)
        return torch.cat([middle, (spread / 2).exp()], dim=-1)
```

Its names need a table of their own, and then both halves can be loaded:

```python
SHAPE_NAMES = {
    "encoder.proj_in": "encoder.enter",
    "encoder.norm_out": "encoder.leave.0",
    "post_quant": "decoder.unpack",
    "quant": "encoder.leave.1",
    "decoder.proj_query": "decoder.enter",
    "decoder.norm_out": "decoder.leave.0",
    "decoder.proj_out": "decoder.leave.1",
    "norm3": "norm.think",
    "norm2": "norm.look",
    "attn2.norm_cross": "norm.other",
    "norm1": "norm.look",
    "norm.look": "norm1",
    "norm.think": "norm2",
    "norm.other": "norm3",
    "attn1": "look",
    "attn2": "look",
    "to_out.0": "join",
    "ff.net.0.proj": "think.0",
    "ff.net.2": "think.2",
}


def load_shape_coder(path: Path, size=(512, 8, 1024, 8, 16, 64)) -> nn.ModuleDict:
    """Encoder and decoder of TripoSG with their published weights."""
    wide, blocks, wide2, heads, blocks2, channels = size
    with torch.device("meta"):
        coder = nn.ModuleDict({
            "encoder": TripoEncoder(wide, heads, channels, blocks + 1),
            "decoder": TripoDecoder(wide2, heads, channels, blocks2),
        })  # fmt: skip
    names = {f"decoder.blocks.{blocks2}.": "decoder.ask."} | SHAPE_NAMES
    weights = rename(read_weights(path, torch.float32), names, lambda _: heads)
    coder.load_state_dict(weights, assign=True)
    return coder.eval().requires_grad_(False)
```

TripoSG looks at photos with DINOv2-large. In chapter 11, we wrote the small version of the same network. So only the sizes change.

```python
class TripoEye(DinoEncoder):
    """DINOv2-large, which is what TripoSG sees of a photo: 257 tokens with 1024 numbers."""

    def __init__(self, width: int = 1024, layers: int = 24, heads: int = 16):
        super().__init__(width, layers, heads)
        self.registers = nn.Parameter(torch.zeros(1, 0, width))  # this version has none

    def forward(self, photo: torch.Tensor) -> torch.Tensor:
        """Photos (batch, 3, 224, 224) as bytes. All 16 x 16 parts are kept."""
        mean = torch.tensor([0.485, 0.456, 0.406], device=photo.device)[:, None, None]
        spread = torch.tensor([0.229, 0.224, 0.225], device=photo.device)[:, None, None]
        x = self.patches((photo.float() / 255 - mean) / spread)
        grid = self.place[:, 1:].transpose(1, 2).unflatten(2, (37, 37))
        x = x + F.interpolate(grid, x.shape[-2:], mode="bicubic")
        whole = (self.whole + self.place[:, :1]).expand(len(x), -1, -1)
        tokens = torch.cat([whole, x.flatten(2).transpose(1, 2)], dim=1)
        for layer in self.layers:
            tokens = layer(tokens)
        return self.norm(tokens)


def load_eye(path: Path, **size) -> TripoEye:
    """The photo encoder with its published weights."""
    weights = {}
    for name, values in read_weights(path, torch.float32).items():
        for theirs, ours in NEW_NAMES.items():
            name = name.replace(theirs, ours)
        weights[name] = values
    weights.pop("embeddings.mask_token", None)
    model = TripoEye(**size)
    model.load_state_dict(weights | {"registers": model.registers})
    return model.eval().requires_grad_(False)
```

A photo must look like the photos of the training: the object in the middle, on white. The original program removes the background with RMBG-1.4. Its license forbids commercial use without a contract, although TripoSG itself is free. We use the function `cut_out` of chapter 11 instead, which has no such limit.

```python
def white_frame(picture: torch.Tensor, size: int = 224) -> torch.Tensor:
    """A cut-out (h, w, 4) in the middle of a white square, as TripoSG has learned it."""
    rows, columns = torch.where(picture[..., 3] > 0.5)
    if len(rows) == 0:
        raise ValueError("the mask is empty: no object was found in this photo")
    part = picture[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
    high, wide = part.shape[:2]
    side = round(max(high, wide) * 1.05)
    square = torch.ones(side, side, 3)
    top, left, mask = (side - high) // 2, (side - wide) // 2, part[..., 3:]
    square[top : top + high, left : left + wide] = part[..., :3] * mask + 1 - mask
    x = F.interpolate(square.permute(2, 0, 1)[None], (size, size), mode="bilinear", antialias=True)
    return (x[0].clamp(0, 1) * 255).round().byte()


@torch.no_grad()
def eye_tokens(photos: torch.Tensor, device) -> torch.Tensor:
    """What TripoSG sees of photos (count, 3, 224, 224): (count, 257, 1024), kept in a file."""
    eye = load_eye(reused_part("large_image_encoder")).to(device)
    key = fingerprint(eye.patches, photos)  # a small part is enough to know the encoder

    def look() -> dict:
        """A few photos at once."""
        return {"tokens": torch.cat([eye(p.to(device)).half().cpu() for p in photos.split(16)])}

    return remember(Path(f"output/features/triposg-{key}.safetensors"), key, look)["tokens"]
```

At last, both parts get the form that our pipeline expects. First the autoencoder:

```python
@register("autoencoder", "triposg")
class TripoAutoencoder(Autoencoder):
    """The finished autoencoder of TripoSG. It is not trained here."""

    trainable = False
    normalize_latents = False  # the generator has learned with these numbers as they are

    def __init__(self, settings):
        super().__init__()
        a = settings.autoencoder
        if a.latent_channels != 64:
            raise SettingsError("autoencoder 'triposg' needs latent_channels = 64")
        self.count, self.points, self.grid_size = a.latent_tokens, a.points, settings.data.grid
        self.coder = load_shape_coder(reused_part("shape_coder"))

    def encode(self, shape: GridField) -> Latent:
        """Surface points to the middle and the spread of each vector, a few shapes at once."""
        if "surface_points" not in shape.extra:
            raise SettingsError("TripoSG needs surface points: use a data pack")
        x, out = shape.extra, []
        for points, normals in zip(
            x["surface_points"].split(4), x["surface_normals"].split(4), strict=True
        ):
            points, normals = points[:, : self.points], normals[:, : self.points]
            chosen = far_points(points[:, : 4 * self.count], self.count)
            out.append(self.coder["encoder"](points, normals, chosen))
        return Latent(torch.cat(out))

    def decode(self, latent: Latent) -> VecSetField:
        """Shapes that can be read anywhere."""
        decoder = self.coder["decoder"]
        middle = latent.raw()[..., :64]  # encoded shapes also have a spread behind it
        known = decoder.talk(middle.to(decoder.unpack.weight.dtype))
        return VecSetField(decoder.answer, known, self.grid_size)
```

Then the generator. It prepares its photos in its own way:

```python
class SeesPhotos(Generator):
    """The part of the generator that prepares photos."""

    def photos(self, source, shapes, split: str, settings, device) -> torch.Tensor:
        """Tokens of the photos in a data pack: (shapes, photos of each, 257, 1024)."""
        if "views" not in shapes.extra:
            raise SettingsError("TripoSG needs photos. Make a pack with: flow3d data --views 8")
        views = shapes.extra["views"][:, : 4 if split == "train" else 2]
        framed = torch.stack([white_frame(v.float() / 255) for v in views.flatten(0, 1)])
        return eye_tokens(framed, device).unflatten(0, views.shape[:2]).to(device)

    def photo_from_file(self, path: Path, settings, device) -> torch.Tensor:
        """Tokens of one photo of your own, without its background."""
        return eye_tokens(white_frame(cut_out(open_photo(path)))[None], device).to(device)
```

And it learns and samples like the generator of chapter 11, with hidden photos and guidance. In `loss`, the first two lines draw new noise with the spread of the encoder.

```python
class TripoFlow(SeesPhotos):
    """The finished generator of TripoSG, ready for additions."""

    def __init__(self, settings, net: TripoNet | None = None):
        super().__init__()
        a, g = settings.autoencoder, settings.generator
        self.count, self.channels, self.steps = a.latent_tokens, 64, settings.sample.steps
        self.strength, self.drop_rate = settings.sample.guidance, settings.condition.drop_rate
        self.times = middle_times if g.time_sampling == "middle" else uniform_times
        self.net = net or load_net(reused_part("shape_flow"))

    def loss(self, latent: Latent, condition: torch.Tensor | None = None) -> torch.Tensor:
        """How wrong the arrows are. A share of the photos is replaced by zeros."""
        middle, spread = latent.tokens.chunk(2, dim=-1)
        data = middle + spread * torch.randn_like(middle)  # new every time, as in its training
        hide = torch.rand(len(data), device=data.device) < self.drop_rate
        seen = condition.float() * ~hide[:, None, None]
        noise, t = torch.randn_like(data), self.times(len(data), data.device)
        guess = self.net(mix(noise, data, t), t, seen)
        return F.mse_loss(guess, velocity_target(noise, data))

    def sample(self, condition: torch.Tensor | None, seed: int, count: int = 1) -> Latent:
        """New shapes for one photo, or for one photo each."""
        if condition is None:
            raise SettingsError("TripoSG needs a photo")
        device = next(self.parameters()).device
        noise = torch.randn(count, self.count, self.channels, generator=seeded(seed, 3)).to(device)
        photo = condition.to(device).float().expand(count, -1, -1)

        def arrow(x: torch.Tensor, t: torch.Tensor, _=None) -> torch.Tensor:
            """With and without the photo, one after the other to save memory."""
            with_photo = self.net(x, t, photo)
            return follow(self.net(x, t, torch.zeros_like(photo)), with_photo, self.strength)

        return Latent(euler(arrow, noise, self.steps))
```

## Can your computer do it?

We can count without downloading anything, again on the pretend device:

```python
from flow3d.finetune.lora import Additions

with torch.device("meta"):
    large = TripoNet()
    notes = Additions(large, rank=16)
weights = sum(p.numel() for p in large.parameters())
trained = sum(p.numel() for p in notes.parameters())
print(f"frozen: {weights / 1e9:.2f} billion weights, {weights * 2 / 1e9:.1f} GB in half precision")
print(f"trained: {trained / 1e6:.1f} million weights in {len(notes.names)} pairs")
print(f"training everything: about {weights * 16 / 1e9:.0f} GB, before the first photo")
print(f"training the pairs: about {(weights * 2 + trained * 16) / 1e9:.1f} GB")
```

Expected output:

```text
frozen: 1.44 billion weights, 2.9 GB in half precision
trained: 9.3 million weights in 126 pairs
training everything: about 23 GB, before the first photo
training the pairs: about 3.0 GB
```

Why 16 bytes for each trained weight? In full precision, it needs 4 bytes for itself, 4 for its gradient, and 8 for the memory of the optimizer. A frozen weight needs only its own 2 bytes. That is the reason why LoRA fits on a single card.

The steps in between need memory, too. They grow with the number of vectors and with the batch. Gradient checkpointing from chapter 08 keeps them small.

### What we have tried so far

We have run our code with the real weights on a laptop with 24 GB of memory:

| Test | Result |
|---|---|
| Two toy chairs, one photo of each | Overlap with the real chairs: 0.76 and 0.69 |
| One lamp, 512 vectors | Only fragments, overlap 0.00 |
| The same lamp, 2,048 vectors | A lamp with a very thin shade, overlap 0.60 |
| One training step, 2,048 vectors, one shape at a time | 5.6 GB and 4 seconds |
| Fine-tuning with 18 lamps | Stopped after 82 steps, because the laptop had no memory left |

So the weights work in our code, and the training runs. But we have *no result before and after* for real lamps yet. That needs a graphics card, and nobody has done it.

## Build, fine-tune or use?

| Your situation | The best way |
|---|---|
| An open model already makes what you need | Use it. Test it with 20 of your photos first |
| It makes good shapes, but not in your style or for your kind of object | Fine-tune it with 100 to 1,000 objects |
| You need a small and fast model for one kind of object, and have thousands of them | Build a narrow one, as in this course |
| You need another output, such as parts or your own file format | Build it, or fine-tune and change the decoder |
| You want a general model like the well-known ones | Use one. Building it costs thousands of card days |

Try them in this order: use, fine-tune, build. Each step costs far more than the one before. [The decision guide](../../docs/decision-guides.md) has the full list of questions.

### Read the license first

Two other open models also come with code for training. Both look free at first sight, and both have a catch.

| Model | License of code and weights | Watch out |
|---|---|---|
| [Step1X-3D](https://github.com/stepfun-ai/Step1X-3D) | Apache-2.0 | Its installation needs nvdiffrast from NVIDIA, which allows only research and evaluation |
| [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) | MIT | It needs nvdiffrast and nvdiffrec, too. Its photo encoder DINOv3 has terms of its own |

TripoSG itself has the MIT license. It has learned from objects of Objaverse, and these have licenses of their own. Its authors still allow commercial use of the weights. If this matters for your company, ask a lawyer.

A license can also change. So save a copy of it on the day when you download the weights.

## The script

For your own small runs, one command is enough. It takes the settings of the old run, and you say what is new:

```bash
uv run flow3d train finetune --base runs/m2-vector-sets data.categories="['chair']"
uv run flow3d eval --run RUN_FOLDER --compare base
```

The second command compares the new model with the old one on the held-out objects.

For TripoSG, you need a data pack with photos. `script.py` makes one from a folder with your own 3D files. It cleans them as in chapter 03, keeps some away from the training, photographs each from the front, and takes many points from its surface. TripoSG has learned from such photos and points. The folder needs the table `CREDITS.csv` of chapter 03, because objects without a license are left out.

```python
def add_photos_and_points(pack: Path, count: int = 4, size: int = 224) -> int:
    """Photos from the front in random colors, and many surface points, for each object."""
    files = sorted((pack / "shapes").glob("*.safetensors"))
    for number, file in enumerate(files):
        mesh, random = read_mesh(pack / "clean" / f"{file.stem}.glb"), seeded(number, 21)
        views = []
        for turn, tilt, *color in torch.rand(count, 5, generator=random).tolist():
            paint = tuple(int(60 + 180 * c) for c in color)
            drawn = render(mesh, size, turn=120 * turn - 60, tilt=30 * tilt, color=paint)
            mask = drawn["mask"][..., None].float()
            views.append((torch.cat([drawn["color"], mask], dim=-1) * 255).round().byte())
        points, normals = sample_surface(mesh, 16384, random)
        new = {"views": torch.stack(views), "surface_points": points, "surface_normals": normals}
        save_file(load_file(file) | new, str(file))
    return len(files)
```

Here is the whole program:

```python
import argparse
from pathlib import Path

from flow3d.data.pack import prepare
from flow3d.finetune.prepare import add_photos_and_points


def main(argv: list[str] | None = None) -> int:
    """Turn a folder of 3D files into a data pack for the fine-tuning of TripoSG."""
    parser = argparse.ArgumentParser(description="Prepare your own objects")
    parser.add_argument("--source", type=Path, required=True, help="a folder with 3D files")
    parser.add_argument("--out", type=Path, default=Path("my-pack"), help="the new data pack")
    parser.add_argument("--photos", type=int, default=4, help="photos of each object")
    parser.add_argument("--grid", type=int, default=64, help="only for scores and pictures")
    args = parser.parse_args(argv)
    rows = prepare(args.source, args.out, args.grid, pack=True)
    count = add_photos_and_points(args.out, args.photos)
    print(f"{count} of {len(rows)} objects are ready in {args.out}")
    if count < 100:
        print("This is a small collection. Watch out for copies, and stop early.")
    return count
```

Then start the training. It needs a card with 24 GB:

```bash
uv run flow3d train finetune --base triposg --config chapters/ch21_fine_tuning/configs/full.toml data.pack=my-pack
uv run flow3d sample --run RUN_FOLDER --image my-photo.jpg
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| The loss falls at once, but the shapes get no better | The borrowed model misses something, such as the noise of its encoder | Compare your inputs with those of the original program, one by one |
| A borrowed model makes [only fragments](../../gallery/README.md#floating_pieces) | Fewer vectors than in its training | Use the same number as the original program |
| [Only noise](../../gallery/README.md#pure_noise) comes out of a borrowed model | The time runs the other way, or a table is in the wrong order | Compare with one saved answer of the original program, as we did |
| The new shapes are [copies of your objects](../../gallery/README.md#copied) | Too few objects, too many steps | Collect more, stop earlier, or lower `finetune.scale` |
| [All new shapes look alike](../../gallery/README.md#all_alike) | The learning rate is too high, or the objects are too similar | Divide the learning rate by 3 |
| The first shapes after the start are [blobs](../../gallery/README.md#blob) | The latents were scaled with new numbers | Keep the mean and the spread of the old run |
| Fine details of your objects are [never there](../../gallery/README.md#missing_thin_parts) | The frozen autoencoder cannot store them | Check with `storable` before the training |
| The shapes [ignore the photo](../../gallery/README.md#photo_ignored) | Your photos look different from the photos of the old training | Same frame, same background, same direction of view |
| It works, but you may not sell the result | A part with a restricted license, often the background remover | List every part with its license, as in `flow3d/components.toml` |

## Going bigger

| | This chapter | One 24 GB card | Pro size |
|---|---|---|---|
| Old model | Chapter 10, 1.2 million weights | TripoSG, 1.4 billion | The same, or larger |
| New objects | 150 toy chairs | About 230 lamps | 1,000 to 10,000 objects |
| Rank | 8 | 16 | 32 to 128, or all weights |
| Steps | 400 | 4,000 | 10,000 and more |
| Vectors for one shape | 64 | 2,048 | 2,048 and more |

The settings for one card are in `configs/full.toml`. Nobody has run all of it yet, so we cannot promise a result or a time.

## Recap

- LoRA freezes the old model and trains thin pairs of matrices next to it.
- The second matrix starts with zeros, so the training starts from everything the model knows.
- Check first that the frozen autoencoder can store your objects, and that you may use them.
- Hold some objects back, and compare the new shapes with both groups to detect copying.
- Use, fine-tune, build: try them in this order, and read the license of every part.

## Quiz

Answer first, then open the explanation.

**Question 1.** The second matrix of each pair starts with zeros. Why?

- A. So that the model behaves at first exactly as before
- B. So that the pair needs no memory
- C. So that the first matrix is never trained

<details><summary>Show the answer</summary>

- A is right. The pair adds nothing in the beginning. The training starts from all that the model knows.
- B is wrong. Zeros need as much memory as other numbers.
- C is wrong. It is trained from the second step on, as soon as the second matrix is not zero anymore.

Read again: [Work it out on paper](#work-it-out-on-paper).

</details>

**Question 2.** The frozen autoencoder rebuilds your shoes with an overlap of 0.4. What should you do?

- A. Train the generator longer
- B. Choose another model, or train the autoencoder, too
- C. Use a larger rank

<details><summary>Show the answer</summary>

- A is wrong. The generator can only make what the autoencoder can turn into a shape.
- B is right. The shoes must be storable first. Everything else comes later.
- C is wrong. The rank belongs to the generator, and the problem is in the autoencoder.

Read again: [First check your objects](#first-check-your-objects).

</details>

**Question 3.** New shapes are much closer to the training shapes than held-out objects are. What does this mean?

- A. The model has learned very well
- B. The held-out objects are of bad quality
- C. The model copies its training shapes

<details><summary>Show the answer</summary>

- A is wrong. A good model makes shapes that are as new as real objects are.
- B is wrong. Even good objects differ from each other by a certain amount. Compare with this amount.
- C is right. This is overfitting. Collect more objects, stop earlier or lower the strength.

Read again: [Is it learning, or only copying?](#is-it-learning-or-only-copying).

</details>

**Question 4.** Why does LoRA for TripoSG fit on one card, while training all its weights does not?

- A. LoRA uses smaller photos
- B. A frozen weight needs 2 bytes, and a trained one needs 16
- C. LoRA removes most of the old weights

<details><summary>Show the answer</summary>

- A is wrong. The photos have the same size in both cases.
- B is right. Gradients and the memory of the optimizer are needed only for the small pairs.
- C is wrong. All old weights are still there and are still used.

Read again: [Can your computer do it?](#can-your-computer-do-it).

</details>

**Question 5.** An open model has the MIT license. May you sell what you build with it?

- A. Yes, always
- B. No, never
- C. Only after you have checked every other part that it needs

<details><summary>Show the answer</summary>

- A is wrong. The program may use a background remover or a renderer with stricter terms.
- B is wrong. The MIT license itself allows it.
- C is right. TripoSG is free, but its background remover is not. So we replaced it.

Read again: [Read the license first](#read-the-license-first).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch21.e1 | warm-up | Do one step of LoRA on paper |
| ch21.e2 | warm-up | Count the weights of a pair |
| ch21.e3 | core | Spot overfitting from pictures |
| ch21.e4 | core | Merge the pairs into the old model |
| ch21.e5 | stretch | Choose the best strength without copying |

## Further reading

- [LoRA](https://arxiv.org/abs/2106.09685): the original paper, short and clear.
- [TripoSG](https://arxiv.org/abs/2502.06608): how the large model was built and trained.
- [Fine-tuning TRELLIS.2 with LoRA](https://huggingface.co/blog/3d-lora-finetuning): a report with 179 shoes.
- [Step1X-3D](https://github.com/stepfun-ai/Step1X-3D): has its own training code for LoRA.
- [Papers and tools for this course](../../docs/resources.md): licenses and links of all open models.

**Next:** chapter 22 puts your model behind a small web page, so that other people can try it with their own photos. The page works with your own models. It does not work with a fine-tuned TripoSG yet.
