<!-- GENERATED from main.py: edit main.py, not this file -->
# Your First 3D Autoencoder

*Last verified: 2026-12-25.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch06_autoencoder/main.ipynb), or on your own computer.

**In one sentence:** An autoencoder squeezes a shape into a small code and rebuilds it, so that a generator only has to learn the small code.

**Everyday analogy:** You describe a chair to a friend on the phone, and the friend draws it. You cannot name every point, so you say only what matters. If the drawing looks right, your description was good.

## What you will build

A network that turns 32,768 distances into 512 numbers, and back again. It never sees the test shapes in training, and still rebuilds them well. This is the first half of every modern 3D generator.

![A shape is squeezed into a small latent by the encoder, and rebuilt by the decoder](images/overview.svg)

## At a glance

After this chapter you can:

- Explain why generators work on compressed shapes
- Build an encoder and a decoder for distance grids
- Measure how well unseen shapes are rebuilt
- Balance good rebuilding against easy generation

| | |
|---|---|
| Read first | chapter 02, chapter 05 |
| Reading time | about 45 minutes |
| Computing time | about 3 minutes on a laptop without a GPU |
| In Google Colab | 6 to 20 minutes, measured with a T4 |
| With the exercises | about 3.5 hours (estimate) |
| Memory and disk | 3 GB and 0.2 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (required) |

## Why squeeze at all?

A grid with 32 cells per side holds 32 · 32 · 32 = 32,768 distances. Most of them are boring. Far from the surface, every number says only "still outside". And neighbors are nearly equal.

A generator that works on all these numbers wastes its strength on boring ones. So we first learn a short code for shapes. The code is called a **latent**, and the space of all codes is the **latent space**.

An **autoencoder** has two halves:

- The **encoder** squeezes a shape into its latent.
- The **decoder** rebuilds the shape from the latent.

Both learn together, from one simple demand: what comes out must look like what went in.

### Work it out on paper

We squeeze 4 numbers into 1. This can only work if the 4 numbers follow a pattern. Say that all our rows look like "some number times (1, 2, 2, 1)".

- **Encoder:** multiply with the pattern, add up, and divide by 10. (10 = 1 + 4 + 4 + 1.)
- **Decoder:** multiply the code with the pattern.

| Row | Code | Rebuilt | Error |
|---|---|---|---|
| (3, 6, 6, 3) | (3 + 12 + 12 + 3) / 10 = 3 | (3, 6, 6, 3) | none |
| (3, 6, 5, 3) | (3 + 12 + 10 + 3) / 10 = 2.8 | (2.8, 5.6, 5.6, 2.8) | small |
| (3, 0, 0, −3) | (3 + 0 + 0 − 3) / 10 = 0 | (0, 0, 0, 0) | everything is lost |

So an autoencoder does not squeeze *anything*. It learns the pattern of its training data, and it fails for data without this pattern. A model trained on chairs will do badly with trees.

```python
import torch

pattern = torch.tensor([1.0, 2, 2, 1])
for row in ([3.0, 6, 6, 3], [3, 6, 5, 3], [3, 0, 0, -3]):
    code = torch.tensor(row).float() @ pattern / 10
    back = [round(v, 1) for v in (code * pattern).tolist()]
    print(row, "-> code", round(code.item(), 2), "->", back)
```

Expected output:

```text
[3.0, 6, 6, 3] -> code 3.0 -> [3.0, 6.0, 6.0, 3.0]
[3, 6, 5, 3] -> code 2.8 -> [2.8, 5.6, 5.6, 2.8]
[3, 0, 0, -3] -> code 0.0 -> [0.0, 0.0, 0.0, 0.0]
```

## The two networks

Our encoder works in steps. Each step makes the grid smaller and the rows of numbers longer.

| Step | Shape for one object | What happens |
|---|---|---|
| Start | 1 × 32³ | One distance per cell |
| Cut into cubes of 4 | 32 × 8³ | Each cube becomes 32 numbers |
| Refine | 32 × 8³ | Neighbors exchange information |
| Join cubes of 2 | 64 × 4³ | Fewer places, more numbers |
| Refine | 64 × 4³ | As before |
| Narrow | 8 × 4³ | 64 places with 8 numbers each: the latent |

The decoder walks the same way back.

The exchange between neighbors uses a **convolution**. It is a small window that slides over the grid, and mixes the 3 × 3 × 3 cells below it. The same window is used everywhere, so it needs few weights. Attention would also work. But on a small grid, neighbors matter most, and convolutions are cheaper.

`Refine` adds a small change to its input, like the blocks of chapter 05.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.core.settings import SettingsError
from flow3d.core.stages import Autoencoder, GridField, Latent, register
from flow3d.simple.autoencoder import BAND

CUBE = 8  # cells per side of the cube behind one token


class Refine(nn.Module):
    """Two convolutions whose result is added to the input."""

    def __init__(self, width: int):
        super().__init__()
        self.change = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv3d(width, width, 3, padding=1),
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv3d(width, width, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, width, n, n, n)."""
        return x + self.change(x)
```

The two networks follow the table step by step. Why does the encoder return a middle *and* a spread? The next section explains it.

```python
def make_encoder(width: int, channels: int) -> nn.Sequential:
    """(batch, 1, n, n, n) to (batch, 2 * channels, n/8, n/8, n/8): a middle and a spread."""
    return nn.Sequential(
        nn.Conv3d(1, width, 4, stride=4), Refine(width),
        nn.Conv3d(width, 2 * width, 2, stride=2), Refine(2 * width),
        nn.Conv3d(2 * width, 2 * channels, 1),
    )


def make_decoder(width: int, channels: int) -> nn.Sequential:
    """The way back: (batch, channels, n/8, n/8, n/8) to (batch, 1, n, n, n)."""
    return nn.Sequential(
        nn.Conv3d(channels, 2 * width, 1), Refine(2 * width), Refine(2 * width),
        nn.ConvTranspose3d(2 * width, width, 2, stride=2), Refine(width), Refine(width),
        nn.ConvTranspose3d(width, 1, 4, stride=4),
    )
```

## A tidy latent space

Good rebuilding is not enough. Soon a generator will make *new* codes, and they will never be perfect. So two things must hold:

1. A small error in the code must cause only a small error in the shape.
2. The codes must not lie scattered over a huge space, with empty deserts between them.

The trick is to make life harder for the decoder in training. The encoder does not return one code. It returns a middle and a spread, and we draw a random code from there. The decoder has to cope with this wobble.

But the encoder could cheat, by making the spread tiny. So a second term in the loss pulls each code towards a standard bell curve, with middle 0 and spread 1. It is called the **Kullback–Leibler divergence (KL)**. An autoencoder with this trick is a **variational autoencoder (VAE)**.

For one number with middle $m$ and spread $s$:

$$KL = \frac{m^2 + s^2 - 1 - \ln(s^2)}{2}$$

Check it by hand. For m = 0 and s = 1, the result is (0 + 1 − 1 − 0) / 2 = 0. For m = 1 and s = 1, it is (1 + 1 − 1 − 0) / 2 = 0.5. For s = 0.1 and m = 0, it is (0.01 − 1 + 4.6) / 2 = 1.8. So a tiny spread is expensive.

The full loss is the rebuilding error plus a little KL:

$$loss = |shape - rebuilt| + 0.001 \cdot KL$$

The factor 0.001 is small on purpose. We want tidy codes, but the shape comes first.

```python
def pull_to_center(mean: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """How far codes are from the standard bell curve. Zero when mean = 0 and spread = 1."""
    return (mean**2 + log_var.exp() - 1 - log_var).mean() / 2


def channel_scale(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and spread of each channel over all shapes and places. We need this at the end."""
    return tokens.mean((0, 1)), tokens.std((0, 1)).clamp(min=1e-6)
```

Now we join both networks in one class. The shared pipeline knows how to use it, because it has the three methods that every autoencoder in this project has: `encode`, `decode` and `loss`.

```python
@register("autoencoder", "dense")
class DenseAutoencoder(Autoencoder):
    """Squeezes a distance grid into one small code for each 8 x 8 x 8 cube."""

    kl_weight = 1e-3

    def __init__(self, settings):
        super().__init__()
        a, n = settings.autoencoder, settings.data.grid
        if n % CUBE or a.latent_tokens != (n // CUBE) ** 3:
            raise SettingsError(
                f"autoencoder.latent_tokens must be {(n // CUBE) ** 3} for data.grid={n}, "
                f"one for each cube of {CUBE} cells, not {a.latent_tokens}"
            )
        self.encoder = make_encoder(a.width, a.latent_channels)
        self.decoder = make_decoder(a.width, a.latent_channels)

    def codes(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Middle and spread of the codes for grids (batch, n, n, n)."""
        mean, log_var = self.encoder(values.clamp(-BAND, BAND)[:, None] / BAND).chunk(2, dim=1)
        return mean, log_var.clamp(-10, 5)

    def encode(self, shape: GridField) -> Latent:
        """The middle of each code, as (batch, tokens, channels). Nothing random here."""
        return Latent(self.codes(shape.values)[0].flatten(2).transpose(1, 2))

    def decode(self, latent: Latent) -> GridField:
        """Rebuild the distance grids."""
        tokens = latent.raw().transpose(1, 2)
        side = round(tokens.shape[2] ** (1 / 3))
        return GridField(self.decoder(tokens.unflatten(2, (side,) * 3))[:, 0] * BAND)

    def loss(self, shape: GridField) -> torch.Tensor:
        """Rebuilding error, plus a little KL to keep the codes tidy."""
        mean, log_var = self.codes(shape.values)
        rebuilt = self.decoder(mean + torch.randn_like(mean) * (log_var / 2).exp())  # the wobble
        error = F.l1_loss(rebuilt, shape.values.clamp(-BAND, BAND)[:, None] / BAND)
        return error + self.kl_weight * pull_to_center(mean, log_var)
```

## Train it

As always, we first try to learn one single shape by heart. If that fails, a longer run is useless.

```python
from flow3d.core.settings import load
from flow3d.core.stages import GridField
from flow3d.models.dense_autoencoder import DenseAutoencoder
from flow3d.simple.shapes import distance_grids, random_shapes

settings = load("configs/smoke.toml")
train_grids = distance_grids(random_shapes(4000, seed=0), 32)
test_grids = distance_grids(random_shapes(256, seed=1), 32)

torch.manual_seed(0)
trial, one = DenseAutoencoder(settings), GridField(train_grids[:1])
print(f"{sum(p.numel() for p in trial.parameters()):,} weights")
optimizer = torch.optim.AdamW(trial.parameters(), lr=2e-3)
for step in range(61):
    loss = trial.loss(one)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 20 == 0:
        print(f"step {step}: loss {loss.item():.3f}")
```

Expected output:

```text
869,777 weights
step 0: loss 0.673
step 20: loss 0.142
step 40: loss 0.066
step 60: loss 0.046
```

It learns. Now the real training with 4,000 shapes. We write it as a function, because we need it again below.

```python
import math


def train_autoencoder(kl_weight: float = 1e-3, steps: int = 300) -> DenseAutoencoder:
    """Train on random batches of 32 shapes."""
    torch.manual_seed(0)
    model = DenseAutoencoder(settings)
    model.kl_weight = kl_weight
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for step in range(steps):
        fall = 0.525 + 0.475 * math.cos(math.pi * step / steps)
        optimizer.param_groups[0]["lr"] = 2e-3 * min(1, (step + 1) / 50) * fall
        loss = model.loss(GridField(train_grids[torch.randint(0, 4000, (32,))]))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model.eval()


model = train_autoencoder()
```

## Original and rebuilt, side by side

Now comes the honest test: 256 shapes that the model has never seen. We compare each one with its rebuilt version.

| Score | Meaning | Good here |
|---|---|---|
| Overlap | Shared volume divided by joined volume | Above 0.88 |
| **F-score** | Share of surface points with a partner closer than 0.02 | Above 0.85 |
| Normal error | Angle between the two surfaces | Below 15 degrees |

```python
from flow3d.core.metrics import average_with_range, overlap, shape_scores


@torch.no_grad()
def rebuild(model: DenseAutoencoder, grids: torch.Tensor) -> torch.Tensor:
    """Squeeze shapes, and unpack them again."""
    return model.decode(model.encode(GridField(grids))).values


back = rebuild(model, test_grids)
each = overlap(back, test_grids)
rebuilt_overlap = each.mean().item()
scores = [shape_scores(a, b) for a, b in zip(back[:40], test_grids[:40])]
print(f"overlap      {rebuilt_overlap:.3f}")
for name in ("fscore", "normal_error_deg"):
    s = average_with_range([score[name] for score in scores])
    print(f"{name:12} {s['mean']:.3g} (range {s['low']:.3g} to {s['high']:.3g})")
```

Expected output:

```text
overlap      0.952
fscore       0.963 (range 0.944 to 0.979)
normal_error_deg 9.74 (range 8.57 to 11)
```

Numbers alone can hide a lot. So always look, and look at the *worst* cases too. The first pictures are typical shapes, and the last three are the worst of all 256.

```python
from flow3d.core.pictures import BLUE, GREY, make_sheet, shade
from flow3d.core.show import show

chosen = torch.cat([torch.arange(5), each.argsort()[:3]])
above, below = shade(test_grids[chosen], 110, color=GREY), shade(back[chosen], 110, color=BLUE)
rows = [("original (the last three are the worst cases)", above)]
rows += [("rebuilt from 512 numbers", below)]
show(make_sheet(rows), "rebuilt", "Eight original shapes above, and their rebuilt versions below")
print("overlap of each:", [round(v, 2) for v in each[chosen].tolist()])
```

![Eight original shapes above, and their rebuilt versions below](expected/images/rebuilt.png)

Expected output:

```text
overlap of each: [0.96, 0.97, 0.96, 0.99, 0.96, 0.78, 0.8, 0.81]
```

## Good rebuilding or easy generation?

These two goals pull in opposite directions. More KL makes the codes tidier, but less exact. How much is right?

We train three models with different KL weights. Then we do what a generator will do: we hand the decoder slightly wrong codes. We add noise with 0.5 of the usual spread.

```python
@torch.no_grad()
def noise_test(model: DenseAutoencoder, noise: float) -> float:
    """Overlap of the rebuilt test shapes when their codes are disturbed."""
    latent = model.encode(GridField(test_grids))
    spread = latent.tokens.std((0, 1))
    torch.manual_seed(0)
    wrong = latent.tokens + noise * spread * torch.randn_like(latent.tokens)
    return overlap(model.decode(latent.with_tokens(wrong)).values, test_grids).mean().item()


for weight in (0.0, 1e-3, 1e-1):
    candidate = model if weight == 1e-3 else train_autoencoder(weight)
    clean, disturbed = noise_test(candidate, 0.0), noise_test(candidate, 0.5)
    print(f"KL weight {weight:<6} exact codes {clean:.3f}, disturbed codes {disturbed:.3f}")
```

Expected output:

```text
KL weight 0.0    exact codes 0.951, disturbed codes 0.837
KL weight 0.001  exact codes 0.952, disturbed codes 0.854
KL weight 0.1    exact codes 0.926, disturbed codes 0.896
```

Read the two columns against each other. With a strong KL, exact codes give worse shapes, but disturbed codes do less harm. There is no perfect value. Most published models use a small weight, between 0.001 and 0.000001, and so do we.

The size of the latent is a second knob. More channels rebuild better, but the generator then has more numbers to invent. The third exercise lets you draw this trade-off yourself.

## The scale of the latent

The channels of our codes do not have the same size. One may vary between −4 and 4, and another between −1 and 1. But the generator starts from noise with spread 1 in every channel. If a channel is much larger than the noise, or much smaller, the learning task gets unbalanced.

So we measure mean and spread of each channel once, over all training shapes. Then we scale:

$$scaled = \frac{code - mean}{spread}$$

Here $code$ is one number of the latent, and $mean$ and $spread$ belong to its channel. Before decoding, we go back: code = scaled · spread + mean.

**Save the two rows of numbers together with the model.** A decoder that gets codes in the wrong scale makes blobs, and gives no error message.

```python
from flow3d.core.stages import Latent
from flow3d.models.dense_autoencoder import channel_scale

with torch.no_grad():
    tokens = torch.cat([model.encode(GridField(g)).tokens for g in train_grids.split(250)])
mean, spread = channel_scale(tokens)
print("spread of each channel:", [round(v, 2) for v in spread.tolist()])
scaled = (tokens - mean) / spread
print("after scaling:         ", [round(v, 2) for v in scaled.std((0, 1)).tolist()])
again = Latent(scaled, mean=mean, std=spread).raw()
print("back again, largest error:", f"{(again - tokens).abs().max().item():.6f}")
```

Expected output:

```text
spread of each channel: [1.18, 0.89, 0.67, 1.9, 1.02, 0.96, 0.84, 1.18]
after scaling:          [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
back again, largest error: 0.000000
```

## Before and after

In chapter 00, a very simple method made the grid smaller: it took the average of small blocks. Nothing was learned. It kept 16 cells per side, which are 4,096 numbers. To be fair, we also test it with 8 cells per side. That gives 512 numbers, as many as our latent has.

```python
def averages(grids: torch.Tensor, small: int) -> torch.Tensor:
    """Average blocks down to small x small x small cells, and enlarge the result smoothly."""
    part = torch.nn.functional.avg_pool3d(grids[:, None], 32 // small)
    return torch.nn.functional.interpolate(part, size=(32,) * 3, mode="trilinear")[:, 0]


simple_overlap = {n: overlap(averages(test_grids, n), test_grids).mean().item() for n in (16, 8)}
for n, value in simple_overlap.items():
    print(f"averages: {n**3:5} numbers per shape, overlap {value:.3f}")
print(f"learned:  {tokens[0].numel():5} numbers per shape, overlap {rebuilt_overlap:.3f}")
```

Expected output:

```text
averages:  4096 numbers per shape, overlap 0.964
averages:   512 numbers per shape, overlap 0.865
learned:    512 numbers per shape, overlap 0.952
```

With the same 512 numbers, the learned code is far better than averages. And it comes close to the averages that need 8 times as many numbers. For a generator, this is a great deal: 8 times fewer numbers to invent, at nearly the same quality.

In the settings file, only a few lines change:

| | Before | After |
|---|---|---|
| `autoencoder.name` | `"simple"` | `"dense"` |
| `autoencoder.latent_channels` | 64 | 8 |
| `autoencoder.width` | not used | 32 |
| `train.autoencoder_steps` | not used | 300 |

## The script

The script uses the shared pipeline. The pipeline times a run, saves it, and can continue it. With `train.stage = "autoencoder"`, it stops after the autoencoder.

```python
import argparse
from pathlib import Path

import torch

from flow3d.core.metrics import overlap
from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load


def main(argv: list[str] | None = None) -> float:
    """Train the autoencoder of a settings file. Returns the overlap on unseen shapes."""
    parser = argparse.ArgumentParser(description="Train a 3D autoencoder")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("changes", nargs="*", help="such as autoencoder.latent_channels=4")
    args = parser.parse_args(argv)
    settings = load(args.config, args.changes)
    pipeline = Pipeline(RunFolder.create(settings, args.runs), model_id="ch06")
    pipeline.run()
    test = pipeline.items("test")
    with torch.no_grad():
        score = overlap(pipeline.rebuild(test).values, test.values).mean().item()
    print(f"overlap on unseen shapes: {score:.3f}, saved in {pipeline.folder.path}")
    return score
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| All rebuilt shapes look like [the same blob](../../gallery/README.md#blob) | The KL weight is too large, so the codes carry nothing | Lower it by a factor of 10 |
| Training shapes are perfect, test shapes are bad | Too few training shapes | Use more shapes, or a smaller model |
| Thin parts vanish, or [have holes](../../gallery/README.md#holes) | The cubes are too coarse, or thin parts are rare in the loss | Use a finer grid, and more samples near the surface |
| Good rebuilding, but the generator fails | The codes were not scaled, or KL is zero | Print the spread of every channel |
| Memory runs out at 64 cells per side | A dense grid grows 8 times for each doubling | Use points (chapter 09) or sparse cells (chapter 13) |

## Going bigger

| | This chapter | Pro size |
|---|---|---|
| Grid | 32³, dense | Up to 1024³, only near the surface |
| Latent | 64 tokens × 8 | 1,000 to 10,000 tokens × 8 to 64 |
| Weights | Under 1 million | About 100 to 400 million |
| Loss | Distances and KL | Also normals, pictures and sharp edges |

## Recap

- An autoencoder learns the pattern of its data, and stores each shape as a short code.
- Judge it on shapes it has never seen, with numbers and with pictures of the worst cases.
- A little wobble and a little KL make the codes tidy, so that small errors stay small.
- Better rebuilding and easier generation pull in opposite directions.
- Scale each channel to spread 1, and save the scale with the model.

## Quiz

Answer first, then open the explanation.

**Question 1.** Why does an autoencoder trained on chairs fail on trees?

- A. Trees have too many triangles
- B. It learned the patterns of chairs, and trees do not follow them
- C. Its latent has the wrong scale

<details><summary>Show the answer</summary>

- A is wrong. It never sees triangles. It sees distances.
- B is right. It is like the row (3, 0, 0, −3) on paper: without the pattern, everything is lost.
- C is wrong. The scale is the same for every shape and does not help here.

Read again: [Work it out on paper](#work-it-out-on-paper).

</details>

**Question 2.** What does the KL term do?

- A. It pulls the codes towards a standard bell curve
- B. It makes the rebuilt shapes sharper
- C. It makes the model smaller

<details><summary>Show the answer</summary>

- A is right. So the codes stay close together, and small errors do little harm.
- B is wrong. It does the opposite: with more KL, details get lost.
- C is wrong. The number of weights does not change.

Read again: [A tidy latent space](#a-tidy-latent-space).

</details>

**Question 3.** Which shapes should you use to judge an autoencoder?

- A. The training shapes
- B. Unseen shapes, and only the best results
- C. Unseen shapes, with the worst results included

<details><summary>Show the answer</summary>

- A is wrong. The model may know them by heart.
- B is wrong. The best results hide the problems.
- C is right. The worst cases show you what to improve next.

Read again: [Original and rebuilt, side by side](#original-and-rebuilt-side-by-side).

</details>

**Question 4.** You add more channels to the latent. What usually happens?

- A. Rebuilding and generation both get easier
- B. Rebuilding gets better, and generation gets harder
- C. Rebuilding gets worse, and generation gets easier

<details><summary>Show the answer</summary>

- A is wrong. There is no free gain. The generator must now invent more numbers.
- B is right. The code has more room for details, but there is more to generate.
- C is wrong. This is what fewer channels do.

Read again: [Good rebuilding or easy generation?](#good-rebuilding-or-easy-generation).

</details>

**Question 5.** Your decoder makes blobs from generated codes, but works well with encoded shapes. What do you check first?

- A. Whether the codes were scaled back before decoding
- B. Whether the learning rate was too small
- C. Whether marching cubes is broken

<details><summary>Show the answer</summary>

- A is right. The generator works with scaled codes. The decoder needs the original scale.
- B is wrong. The decoder already works with encoded shapes, so it is trained.
- C is wrong. Then encoded shapes would look bad too.

Read again: [The scale of the latent](#the-scale-of-the-latent).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch06.e1 | warm-up | Squeeze and rebuild a row by hand |
| ch06.e2 | warm-up | Compute how strongly a latent compresses |
| ch06.e3 | core | Change the latent size and plot the trade-off |
| ch06.e4 | core | Scale the channels and go back |
| ch06.e5 | stretch | Walk from one shape to another |

## Further reading

- [3D autoencoders](../../docs/resources.md#stage-3-3d-vaes) lists the designs of today's large models.
- [The two main latent designs](../../docs/resources.md#the-two-main-latent-designs) compares sets of tokens with sparse cells.
- [Evaluation](../../docs/resources.md#10-evaluation) explains the scores used here.
