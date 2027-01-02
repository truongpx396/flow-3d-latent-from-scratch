<!-- GENERATED from main.py: edit main.py, not this file -->
# Your First 3D Latent Generator

*Last verified: 2026-12-25.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch07_latent_generator/main.ipynb), or on your own computer.

**In one sentence:** We join the autoencoder and the flow model, and the result is a complete 3D latent generator that you built yourself.

**Everyday analogy:** An architect does not start with bricks. First comes a small sketch, and a builder turns it into a house. The flow model draws the sketch, and the decoder is the builder.

## What you will build

Milestone M2: a model that starts from noise, makes a latent of 512 numbers, and turns it into a mesh. This is the same recipe that large 3D generators use. Every later chapter makes one part of it better.

![Noise becomes a latent in the flow model, the decoder makes a distance grid, and marching cubes makes a mesh](images/overview.svg)

## At a glance

After this chapter you can:

- Join an autoencoder, a flow model and a mesh decoder
- Explain why generating in latent space is easier
- Find out whether a model creates new shapes or copies old ones
- Swap a part of the project by changing one name in the settings

| | |
|---|---|
| Read first | chapter 04, chapter 05, chapter 06 |
| Reading time | about 40 minutes |
| Computing time | about 3 minutes on a laptop without a GPU |
| In Google Colab | up to 5 minutes, measured with a T4 |
| With the exercises | about 3 hours (estimate) |
| Memory and disk | 3 GB and 0.2 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (required) |

## The recipe

There are two trainings, one after the other.

1. Train the autoencoder (chapter 06). It learns to squeeze shapes and to rebuild them.
2. Squeeze all training shapes once, and keep the scaled latents. The shapes themselves are not needed any more.
3. Train the flow model (chapters 04 and 05) on these latents.

To make a new shape, we go the other way: noise → flow model → scale back → decoder → marching cubes → mesh.

Why not train both at once? The flow model needs a target that stands still. If the encoder kept changing, every latent would move while the flow model tries to learn it.

### Work it out on paper

Let us follow a tiny latent with only 2 numbers. The noise is (1, −1), the scaled latent of a shape is (3, 1), and the time is 0.5.

1. **Mix:** half of each gives (2, 0).
2. **Target:** velocity = data − noise = (2, 2).
3. **Guess:** say the network answers (1.8, 2.2).
4. **Step:** half of the time is left, so we add 0.5 · (1.8, 2.2) and get (2.9, 1.1). The right answer was (3, 1), so this is close.
5. **Scale back:** say the two channels have the means (1, 0) and the spreads (0.5, 2). Then 2.9 · 0.5 + 1 = 2.45 and 1.1 · 2 + 0 = 2.2.

The decoder receives (2.45, 2.2). If we forget step 5, it receives (2.9, 1.1), which means a different shape.

How much this hurts depends on the model. Our small decoder hardly notices a missing scale, because our codes already have a spread near 1. Codes of large models can be many times larger. There, a wrong scale ruins every shape.

```python
import torch

from flow3d.core.stages import Latent
from flow3d.flow.paths import mix, velocity_target

noise, data, half = torch.tensor([[1.0, -1]]), torch.tensor([[3.0, 1]]), torch.tensor([0.5])
x = mix(noise, data, half)
end = x + 0.5 * torch.tensor([[1.8, 2.2]])
latent = Latent(end, mean=torch.tensor([1.0, 0]), std=torch.tensor([0.5, 2]))
print("mixed:", x.tolist()[0], " target:", velocity_target(noise, data).tolist()[0])
print("after the step:", [round(v, 2) for v in end.tolist()[0]])
print("scaled back:   ", [round(v, 2) for v in latent.raw().tolist()[0]])
```

Expected output:

```text
mixed: [2.0, 0.0]  target: [2.0, 2.0]
after the step: [2.9, 1.1]
scaled back:    [2.45, 2.2]
```

## The generator

All hard parts are done already. The path and the loss come from chapter 04, and the transformer comes from chapter 05. This class only connects them, so it is short.

One thing differs from chapter 05: we predict the velocity. A token has only 8 numbers now, and every one of them matters. So the network has enough room to handle the noise. Then both ways work about equally well, and the velocity needs no division near time 1.

```python
import torch

from flow3d.core.device import seeded
from flow3d.core.settings import SettingsError
from flow3d.core.stages import Generator, Latent, register
from flow3d.flow.paths import flow_loss, velocity_from_clean
from flow3d.flow.sampler import euler
from flow3d.flow.time_sampling import middle_times, uniform_times
from flow3d.nn.dit import DiffusionTransformer
```

The class needs three methods. `velocity` asks the network, `loss` is for training, and `sample` makes new latents.

```python
@register("generator", "dense_flow")
class DenseFlow(Generator):
    """Flow matching on the latents of the dense autoencoder."""

    def __init__(self, settings):
        super().__init__()
        a, g = settings.autoencoder, settings.generator
        side = round(a.latent_tokens ** (1 / 3))
        if side**3 != a.latent_tokens:
            raise SettingsError(f"the tokens must fill a cube, and {a.latent_tokens} do not")
        self.shape = (a.latent_tokens, a.latent_channels)
        self.predict, self.steps = g.predict, settings.sample.steps
        self.times = middle_times if g.time_sampling == "middle" else uniform_times
        self.net = DiffusionTransformer(a.latent_channels, g.width, g.layers, g.heads, side=side)

    def velocity(self, x: torch.Tensor, t: torch.Tensor, condition=None) -> torch.Tensor:
        """The arrow from noise to data, whatever the network predicts inside."""
        out = self.net(x, t, condition)
        if self.predict == "velocity":
            return out
        return velocity_from_clean(x, out, t, least=0.05 if self.training else 1e-4)

    def loss(self, latent: Latent, condition: torch.Tensor | None = None) -> torch.Tensor:
        """How wrong the arrows are at random times."""
        times = self.times(len(latent), latent.tokens.device)
        return flow_loss(self.velocity, latent.tokens, condition, t=times)

    def sample(self, condition: torch.Tensor | None, seed: int, count: int = 1) -> Latent:
        """New latents from noise. The same seed gives the same shapes."""
        noise = torch.randn(count, *self.shape, generator=seeded(seed, 3))
        start = noise.to(next(self.parameters()).device)
        return Latent(euler(self.velocity, start, self.steps, condition))
```

The line with `register` gives the class a name. From now on, a settings file can ask for the generator `dense_flow`.

## Train everything

The settings file names one stage for each job. This is all it takes to join them:

| Section | Name | Built in |
|---|---|---|
| `data` | `formula` | Chapter 00, and your own meshes from chapter 03 |
| `autoencoder` | `dense` | Chapter 06 |
| `generator` | `dense_flow` | This chapter |
| `decoder` | `simple` | Marching cubes, chapter 02 |

The pipeline trains both parts, saves them, and writes a report.

```python
import shutil
import tempfile
from pathlib import Path

from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load

runs = tempfile.TemporaryDirectory()


def run(changes: list[str], borrow: Pipeline | None = None) -> Pipeline:
    """Train the whole project with some changed settings. It can borrow an autoencoder."""
    settings = load("configs/smoke.toml", changes)
    folder = RunFolder.create(settings, Path(runs.name))
    if borrow is not None:
        shutil.copy(borrow.folder.checkpoint("autoencoder"), folder.checkpoint("autoencoder"))
        folder.finish("autoencoder")
    pipeline = Pipeline(folder, say=lambda text: None)
    pipeline.run()
    return pipeline


latent_run = run([])
for stage in ("autoencoder", "generator"):
    log = [e for e in latent_run.folder.read_log() if e["stage"] == stage]
    print(f"{stage:12} loss {log[0]['loss']:.3f} -> {log[-1]['loss']:.3f}")
```

Expected output:

```text
autoencoder  loss 0.741 -> 0.047
generator    loss 1.301 -> 0.085
```

In a terminal you get the same with one command. It also makes a gallery of shapes that you can turn with the mouse:

```bash
uv run flow3d milestone m2
```

## Look at the results

Each new shape stands above its **nearest training shape**. That is the training shape with the highest overlap.

```python
from flow3d.core.metrics import nearest_training_shape
from flow3d.core.pictures import BLUE, GREY, make_sheet, shade
from flow3d.core.show import show

train_grids, test_grids = latent_run.items("train").values, latent_run.items("test").values
made = latent_run.sample(seed=0, count=128)[0].values
close, which = nearest_training_shape(made, train_grids)
rows = [("new shapes", shade(made[:8], 110, color=BLUE)),
        ("nearest training shapes", shade(train_grids[which[:8]], 110, color=GREY))]
words = "Eight new shapes above, and the nearest training shape below each"
show(make_sheet(rows), "samples", words)
print("overlap of each pair:", [round(v, 2) for v in close[:8].tolist()])
```

![Eight new shapes above, and the nearest training shape below each](expected/images/samples.png)

Expected output:

```text
overlap of each pair: [0.9, 0.95, 0.87, 0.82, 0.88, 0.83, 0.91, 0.94]
```

## Creating or copying?

A model could cheat: it could remember its training shapes and return them. The pictures would look perfect, and the model would be useless. So we must check.

But what does an overlap of 0.9 mean? Is that a copy? We need something to compare with. Real shapes that the model has *never seen* also have close neighbors in the training data, because there are only five kinds.

So we compare two averages:

- the overlap of *new* shapes with their nearest training shape
- the overlap of *test* shapes with their nearest training shape

If the first is much higher than the second, the model copies. We also count the pairs with an overlap above 0.98, which are almost the same shape.

```python
test_close, _ = nearest_training_shape(test_grids, train_grids)
copies = (close > 0.98).float().mean().item()
test_copies = (test_close > 0.98).float().mean().item()
print(f"new shapes:  overlap {close.mean():.2f}, almost equal {copies:.0%}")
print(f"test shapes: overlap {test_close.mean():.2f}, almost equal {test_copies:.0%}")
```

Expected output:

```text
new shapes:  overlap 0.82, almost equal 0%
test shapes: overlap 1.00, almost equal 98%
```

The new shapes are not closer to the training data than real unseen shapes. So we see no sign of copying.

Look at the last number again, because it is surprising. Nearly every *unseen* shape has an almost equal partner in the training data. Our 4,000 formula shapes are packed that densely. So here, a high number for the new shapes would not prove copying. It could also mean that the model has learned the family perfectly.

With real objects this is different, because no two chairs are the same. There, many almost equal pairs are a warning. That is why you always need the second line to compare with.

## Before and after

Is latent space really better? We compare with the generator of chapter 00, on the same five kinds of shapes. It works on 4,096 raw numbers, and our new one works on 512 latent numbers. Both networks have about 1.2 million weights.

We stop both after only 300 steps. A short race shows who learns faster. The last column is the finished model from above.

The autoencoder is trained already, so the latent racer borrows it. This is normal practice: train the autoencoder once, and use it for many flow models.

```python
from flow3d.core.metrics import mesh_is_closed, pieces
from flow3d.core.surface import grid_to_mesh


def judge(pipeline: Pipeline) -> dict[str, float]:
    """Score 256 new shapes of a finished run."""
    grids = pipeline.sample(seed=0, count=256)[0].values
    near, _ = nearest_training_shape(grids, train_grids)
    return {
        "good": (near > 0.8).float().mean().item(),
        "one piece": sum(pieces(g) == 1 for g in grids) / len(grids),
        "closed": sum(mesh_is_closed(grid_to_mesh(g)) for g in grids[:32]) / 32,  # slow, so few
    }


simple = ["autoencoder.name=simple", "autoencoder.latent_channels=64"]
simple += ["generator.name=simple", "generator.predict=clean", "sample.steps=40"]
short = ["train.steps=300", "train.overfit_first=false"]
before, early = judge(run(simple + short)), judge(run(short, borrow=latent_run))
after = judge(latent_run)
print("              raw, 300   latent, 300   latent, 1200")
for name in before:
    print(f"{name:12} {before[name]:9.0%} {early[name]:13.0%} {after[name]:14.0%}")
```

Expected output:

```text
              raw, 300   latent, 300   latent, 1200
good                7%           67%            77%
one piece          85%           91%            93%
closed            100%          100%           100%
```

Here "good" means an overlap above 0.8 with a training shape, as in chapter 05.

The latent model learns much faster. Three things help it:

- **Fewer numbers.** The flow model has 8 times fewer numbers to invent.
- **No boring numbers.** The autoencoder has already removed what is always the same.
- **A helpful decoder.** It knows how shapes look, so it repairs small mistakes.

Now the honest part. Give the raw model 1,200 steps as well, and it catches up. In our test it then made 74% good shapes. A gap of a few points to the last column can be luck. Our shapes are simple and our grid is small, so raw numbers still work.

This changes with size. At 256 cells per side, the same raw method has 2 million numbers per shape. Then a head start like this decides whether training takes days or months.

Latents also have a price. There is a second training, and the autoencoder loses some quality for good. No generator can be better than its decoder.

## From grid to file

At the end, a mesh comes out. You can open it in Blender, print it, or put it into a game.

```python
from flow3d.core.show import show_mesh

best = int(close[:16].argmax())
mesh = grid_to_mesh(made[best])
print(f"{len(mesh.vertices)} vertices, {len(mesh.faces)} faces, closed: {mesh_is_closed(mesh)}")
show_mesh(mesh, "new_shape", "A shape that never existed before, as a mesh")
runs.cleanup()
```

Expected output:

```text
4906 vertices, 9808 faces, closed: True
```

[![A shape that never existed before, as a mesh](expected/images/new_shape.png)](expected/images/new_shape.glb)

## What you have now

You have built a complete 3D generator, from raw distances to a mesh file. Nothing is hidden. Here is what the next parts improve:

| Weak point today | Chapter that fixes it |
|---|---|
| Slow on large models | 08: graphics cards and speed |
| 32 cells per side are coarse | 09 and 10: tokens from points; 13 and 14: sparse cells |
| You cannot choose the shape | 11: a photo decides |
| Round edges, no color | 12, 15 and 16: sharp edges, materials and clean meshes |
| Only meshes | 17: splats |

## The script

`script.py` is the whole project in a few lines. Everything else is a name in the settings file.

```python
import argparse
from pathlib import Path

from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load


def main(argv: list[str] | None = None) -> dict:
    """Train autoencoder and generator from a settings file. Returns the report."""
    parser = argparse.ArgumentParser(description="Train a complete 3D latent generator")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("changes", nargs="*", help="such as generator.width=192")
    args = parser.parse_args(argv)
    pipeline = Pipeline(RunFolder.create(load(args.config, args.changes), args.runs), model_id="m2")
    report = pipeline.run()
    print(f"report and pictures: {pipeline.folder.path}")
    return report
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| All new shapes are ragged, but rebuilt shapes are fine | The latents were scaled back in a wrong way | Compare the spread of each channel before and after, as in [lab 2](../../labs/lab2_generative_core/README.md) |
| New shapes are broken, and the loss looks good | The autoencoder was trained again after the flow model | Train the flow model again, because its latents have changed |
| Every new shape [looks the same](../../gallery/README.md#all_alike) | Too little training, or the noise has a fixed seed | Change the seed, then train longer |
| New shapes are [nearly equal to training shapes](../../gallery/README.md#copied) | Too few training shapes | Add shapes, or stop earlier |
| Good shapes with [floating crumbs](../../gallery/README.md#floating_pieces) | Small errors in the latent | Train longer, or keep only the largest piece |

## Going bigger

| | This chapter | Pro size |
|---|---|---|
| Autoencoder | Under 1 million weights | 100 to 400 million |
| Flow model | 1 million weights | 1 to 4 billion |
| Training shapes | 4,000 formulas | 100,000 to 1 million cleaned meshes |
| Training time | A few minutes on a laptop | Weeks on many graphics cards |
| Recipe | Squeeze, flow, decode | The same |

## Recap

- Train the autoencoder first, then the flow model on fixed, scaled latents.
- To generate: noise, flow model, scale back, decode, mesh.
- Fewer and more useful numbers make latent space the easier place to generate.
- Compare new shapes with the nearest training shapes, and use unseen real shapes as the yardstick.
- A part of the project is swapped by changing a name in the settings.

## Quiz

Answer first, then open the explanation.

**Question 1.** Why is the autoencoder trained before the flow model, and then kept fixed?

- A. The flow model needs a target that does not move
- B. Both together would not fit into memory
- C. The autoencoder needs the flow model's samples

<details><summary>Show the answer</summary>

- A is right. If the encoder kept changing, the latents would change while the flow model learns them.
- B is wrong. Here both would fit easily.
- C is wrong. It is the other way round: the flow model needs the autoencoder's latents.

Read again: [The recipe](#the-recipe).

</details>

**Question 2.** New shapes overlap 0.88 with their nearest training shapes. Unseen test shapes overlap 0.89. What do you conclude?

- A. The model copies its training shapes
- B. The model does not copy: real unseen shapes are just as close
- C. The model is broken

<details><summary>Show the answer</summary>

- A is wrong. Then its overlap would be clearly higher than that of the test shapes.
- B is right. The test shapes are the yardstick.
- C is wrong. An overlap this high shows that the shapes look real.

Read again: [Creating or copying?](#creating-or-copying).

</details>

**Question 3.** What limits the quality of every latent generator?

- A. The number of sampling steps
- B. The seed
- C. The decoder

<details><summary>Show the answer</summary>

- A is wrong. More steps help only up to a point.
- B is wrong. The seed only chooses which shape you get.
- C is right. What the decoder cannot rebuild, no latent can bring back.

Read again: [Before and after](#before-and-after).

</details>

**Question 4.** What happens to the training shapes after they were squeezed?

- A. The flow model still needs them in every step
- B. They are no longer needed for the flow training
- C. They are mixed with noise

<details><summary>Show the answer</summary>

- A is wrong. It works only on latents. This makes its steps fast.
- B is right. The latents are computed once and kept.
- C is wrong. The latents are mixed with noise, not the shapes.

Read again: [The recipe](#the-recipe).

</details>

**Question 5.** You want to use a better generator in this project. What do you change?

- A. The name in the settings file, after registering the new class
- B. The code of the pipeline
- C. The autoencoder and the decoder

<details><summary>Show the answer</summary>

- A is right. All generators have the same two methods, so the pipeline can use any of them.
- B is wrong. The pipeline only knows names. It stays as it is.
- C is wrong. The other parts do not notice the change.

Read again: [The generator](#the-generator).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch07.e1 | warm-up | Follow one latent through a flow step |
| ch07.e2 | warm-up | Put the steps of the recipe in order |
| ch07.e3 | core | Find and repair a wrong latent scale |
| ch07.e4 | core | Write a test for copying |
| ch07.e5 | stretch | Keep only the largest piece of a shape |

## Further reading

- [The big picture](../../docs/resources.md#2-the-big-picture) shows this recipe in the large open models.
- [Full 3D generators](../../docs/resources.md#stage-4-full-3d-generators) lists what to read before part III.
- [Open-source models](../../docs/resources.md#3-open-source-models-what-you-can-train) tells which ones you can train yourself.
