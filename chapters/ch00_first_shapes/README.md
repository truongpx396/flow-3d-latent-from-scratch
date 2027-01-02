<!-- GENERATED from main.py: edit main.py, not this file -->
# Setup and Your First 3D Shapes

*Last verified: 2026-12-25.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch00_first_shapes/main.ipynb), or on your own computer.

**In one sentence:** You train a small model that turns random noise into 3D shapes, and you turn the results on your own screen.

**Everyday analogy:** You are about to drive a car around the block. You will not learn how the engine works today. The rest of the course opens the hood, one part at a time.

## What you will build

A model that makes new 3D shapes from nothing but random numbers. It is tiny, and it learns only boxes, cylinders and balls. But it has the same five parts as the large ones.

![Five parts in a row: shapes, autoencoder, generator, decoder, report](images/pipeline.svg)

This is **milestone** M1, the first of four models you will build in this course.

## At a glance

After this chapter you can:

- Set up your computer and check it with one command
- Train a small 3D generator in a few minutes
- Turn your own generated shapes on the screen
- Name the five parts of every 3D generator

| | |
|---|---|
| Read first | nothing |
| Reading time | about 20 minutes |
| Computing time | about 2 minutes on a laptop without a GPU |
| In Google Colab | up to 5 minutes, measured with a T4 |
| With the exercises | about 1.5 hours (estimate) |
| Memory and disk | 2 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (required) |

## Set up your computer

You need two free tools: `git` copies the project, and `uv` installs Python and everything else. The commands are the same on every system. Only installing `uv` differs.

| System | Install `uv` |
|---|---|
| Windows (PowerShell) | `powershell -c "irm https://astral.sh/uv/install.ps1 \| iex"` |
| macOS or Linux | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |

Then open a new terminal and type:

```text
git clone https://github.com/truongpx396/flow-3d-latent-from-scratch.git
cd flow-3d-latent-from-scratch
uv sync
uv run flow3d doctor
```

The last command checks your computer and suggests a track. Every line should start with `ok` or `note`. If one starts with `FAIL`, it tells you what to do.

You can read this lesson as a page, or run it as a notebook. To run it, open `chapters/ch00_first_shapes/main.ipynb` in your editor.

Now check that Python finds the project. The code below prints your version numbers.

```python
import torch

import flow3d

print("flow3d", flow3d.__version__)
print("PyTorch is ready:", torch.ones(2, 2).sum().item() == 4)
```

Expected output:

```text
flow3d 0.1.0
PyTorch is ready: True
```

## Meet the training shapes

A model learns from examples. Ours come from formulas, so there is nothing to download. Each shape is stored as a **grid**: 32 × 32 × 32 cells, and one number per cell.

That number is the **signed distance**: how far the cell is from the surface. It is negative inside the shape and positive outside. The surface lies where the number changes its sign. Chapter 02 explains this in detail.

The next cell reads the settings file, makes the shapes and draws eight of them. The grids have the shape `(4000, 32, 32, 32)`.

```python
from flow3d.core.pictures import GREY, make_sheet, shade
from flow3d.core.settings import load
from flow3d.core.show import show
from flow3d.simple.shapes import FormulaShapes

settings = load("configs/smoke.toml")
source = FormulaShapes(settings)
training = source.items("train").values
print("training shapes:", tuple(training.shape))
print("the first eight:", ", ".join(source.shapes("train").names()[:8]))
pictures = shade(training[:8], color=GREY)
show(make_sheet([("training shapes", pictures)]), "training", "Eight boxes, cylinders and balls")
```

Expected output:

```text
training shapes: (4000, 32, 32, 32)
the first eight: box, box, box, box, cylinder, sphere, cylinder, cylinder
```

![Eight boxes, cylinders and balls](expected/images/training.png)

## How noise becomes a shape

Take a clean shape and mix it with random numbers. The more noise, the less you see. Our model learns the way back: it looks at a noisy grid and guesses the clean one.

To make something new, we start with pure noise. The model guesses a clean shape, and we move a small step toward the guess. Then it guesses again, now from a slightly cleaner grid. After 40 small steps, a shape has appeared.

### Work it out on paper

Take a tiny grid with 2 × 2 × 2 = 8 cells. The four lower cells are inside the shape (−1), and the four upper cells are outside (+1). We mix half noise with half shape.

| Cell | Clean | Noise | Half and half |
|---|---|---|---|
| lower 1 | −1 | 1 | 0 |
| lower 2 | −1 | −1 | −1 |
| lower 3 | −1 | 0 | −0.5 |
| lower 4 | −1 | 2 | 0.5 |
| upper 1 | 1 | 1 | 1 |
| upper 2 | 1 | −1 | 0 |
| upper 3 | 1 | 0 | 0.5 |
| upper 4 | 1 | −2 | −0.5 |

Look at one cell alone, such as lower 4, and you would guess wrong: 0.5 looks like "outside". But suppose you know that shapes are solid, so neighbors belong together. Then you can average them.

- Lower cells: (0 − 1 − 0.5 + 0.5) / 4 = −0.25, so inside. Right!
- Upper cells: (1 + 0 + 0.5 − 0.5) / 4 = 0.25, so outside. Right!

That is what the model learns: which cells belong together in real shapes. Check the numbers with code.

```python
clean = torch.tensor([-1.0, -1, -1, -1, 1, 1, 1, 1])
noise = torch.tensor([1.0, -1, 0, 2, 1, -1, 0, -2])
mixed = 0.5 * noise + 0.5 * clean
print("half and half:", mixed.tolist())
print("lower average:", mixed[:4].mean().item(), " upper average:", mixed[4:].mean().item())
```

Expected output:

```text
half and half: [0.0, -1.0, -0.5, 0.5, 1.0, 0.0, 0.5, -0.5]
lower average: -0.25  upper average: 0.25
```

Here is the same thing with a real shape. We add more and more noise from left to right.

```python
from flow3d.core.device import seeded

shape = training[1]
clean = (shape / 0.125).clamp(-1, 1)  # distances from -1 to 1
random = torch.randn(clean.shape, generator=seeded(0))
steps = [0.0, 0.2, 0.4, 0.6, 0.8]
noisy = torch.stack([(1 - amount) * clean + amount * random for amount in steps])
show(make_sheet([("more noise from left to right", shade(noisy))]), "noise",
     "One shape that disappears in more and more noise")
```

![One shape that disappears in more and more noise](expected/images/noise.png)

## Train the model

Everything is ready, and one command would do it all: `flow3d milestone m1`. Here we take the same steps one by one, so you can see them.

A `RunFolder` keeps everything that belongs to one training run. The `Pipeline` joins the five parts. First we ask how long training will take.

```python
import tempfile
from pathlib import Path

from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder

runs = tempfile.TemporaryDirectory()  # use a real folder, such as "runs", to keep your model
folder = RunFolder.create(settings, Path(runs.name))
pipeline = Pipeline(folder, model_id="m1")
numbers = sum(p.numel() for p in pipeline.generator.parameters())
print(f"the model has {numbers:,} numbers to learn")
print("less than 15 minutes:", pipeline.estimate().minutes < 15)
```

Expected output:

```text
the model has 1,237,184 numbers to learn
less than 15 minutes: True
```

Now train. The **loss** is a number that says how wrong the model is, so it should fall. Chapter 01 shows what happens inside.

```python
report = pipeline.run()
```

Expected output:

```text
  generator: one-batch check passed (loss fell to 2%)
  generator: step 60/1200, loss 1.5436
  generator: step 120/1200, loss 0.2507
  generator: step 180/1200, loss 0.1645
  generator: step 240/1200, loss 0.1145
  generator: step 300/1200, loss 0.0965
  generator: step 360/1200, loss 0.0765
  generator: step 420/1200, loss 0.0653
  generator: step 480/1200, loss 0.0582
  generator: step 540/1200, loss 0.0524
  generator: step 600/1200, loss 0.0488
  generator: step 660/1200, loss 0.0445
  generator: step 720/1200, loss 0.0404
  generator: step 780/1200, loss 0.0391
  generator: step 840/1200, loss 0.0364
  generator: step 900/1200, loss 0.0332
  generator: step 960/1200, loss 0.0326
  generator: step 1020/1200, loss 0.0309
  generator: step 1080/1200, loss 0.0306
  generator: step 1140/1200, loss 0.0306
  generator: step 1200/1200, loss 0.0291
  report: scoring and drawing
```

## Look at your shapes

Your model has never seen these shapes. It made them from random numbers. The **seed** decides which random numbers those are: the same seed gives the same shapes again.

We draw each one above the training shape that is most like it. This is the first question to ask about any generator: does it create, or does it copy?

```python
from flow3d.core.metrics import nearest_training_shape

made, seconds = pipeline.sample(seed=1, count=8)
overlap, nearest = nearest_training_shape(made.values, training)
rows = [
    ("new shapes", shade(made.values)),
    ("nearest training shapes", shade(training[nearest], color=GREY)),
]
show(make_sheet(rows), "samples", "Eight new shapes above their nearest training shapes")
print("overlap with the nearest one:", " ".join(f"{x:.2f}" for x in overlap))
```

![Eight new shapes above their nearest training shapes](expected/images/samples.png)

Expected output:

```text
overlap with the nearest one: 0.92 0.78 0.87 0.86 0.90 0.98 0.90 0.91
```

The **overlap** is the volume that two shapes share, divided by the volume of both together. An overlap of 1.00 would be a perfect copy. Most of yours should lie between 0.75 and 0.98: close to the family, but not the same.

You may see bumps and dents, or a shape that is half box and half cylinder. That is fine for a model that trained for a few minutes. Making them clean is the goal of the next seven chapters.

### Turn one with the mouse

The last part, the decoder, changes the grid into triangles. That is the form that every 3D program can open. In a notebook, drag the shape to turn it.

```python
from flow3d.core.show import show_mesh
from flow3d.core.surface import grid_to_mesh

best = overlap.argmax().item()
mesh = grid_to_mesh(made.values[best])
show_mesh(mesh, "best", "The new shape with the highest overlap, seen from four sides")
print(f"{len(mesh.vertices):,} corners and {len(mesh.faces):,} triangles")
```

[![The new shape with the highest overlap, seen from four sides](expected/images/best.png)](expected/images/best.glb)

Expected output:

```text
4,136 corners and 8,268 triangles
```

You can also do this outside a notebook. The first command trains and makes a gallery. The second opens any 3D file in your browser:

```text
uv run flow3d milestone m1
uv run flow3d view runs/m1-first-shapes/gallery/shape-00.glb
```

## The five parts

You have now used every part once. Each later chapter replaces a simple part by a better one. The others stay as they are.

| Part | What it does | Today | Gets better in |
|---|---|---|---|
| Shape source | Gives training shapes | Formulas | Chapters 03 and 08 |
| **Autoencoder** | Makes shapes small, and large again | Averages blocks of cells | Chapters 06, 09 and 13 |
| **Generator** | Turns noise into small shapes | A small network | Chapters 07, 10 and 14 |
| **Decoder** | Writes triangles or other 3D files | Marching cubes | Chapters 16 and 17 |
| Reporter | Judges the result | Scores and one picture | Chapter 18 |

The report holds the scores of the run. Let us read three of them.

```python
closed = report["mesh"]["clean_closed_rate"]
rebuilt = report["autoencoder"]["fscore_2pct"]["mean"]
print(f"meshes without holes:              {closed:.0%}")
print(f"shape kept by the autoencoder:     {rebuilt:.2f} of 1.00")
print(f"seconds for one new shape:         {report['speed']['seconds_per_asset']:.2f}")
runs.cleanup()
```

Expected output:

```text
meshes without holes:              100%
shape kept by the autoencoder:     0.99 of 1.00
seconds for one new shape:         0.02
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| `uv: command not found` | The terminal was open before you installed `uv` | Open a new terminal |
| `No module named flow3d` | The notebook uses another Python | Choose the Python inside the `.venv` folder of this project |
| Training takes more than 10 minutes | Another program uses the processor, or a battery saver is on | Close other programs and plug in the laptop |
| The shapes are only crumbs | Training stopped too early | Look at the last line of training: the loss should be below 0.1 |

## Going bigger

| | Today | 10 times bigger | 100 times bigger |
|---|---|---|---|
| Grid | 32 cells per side | 64 | 256 and more, but only near the surface (chapter 12) |
| Shapes | 4,000 from formulas | 40,000 | Hundreds of thousands of real objects |
| Training | Minutes on a laptop | An hour on a graphics card | A day on a large graphics card |

A grid that is twice as fine has eight times as many cells. That is why large 3D models do not work on grids like ours. Finding something better is the story of this course.

## Recap

- A 3D shape can be stored as a grid of distances: negative inside, positive outside.
- A generator learns to remove noise, and makes new shapes from noise alone.
- Every 3D generator has five parts: shapes, autoencoder, generator, decoder and report.
- Always compare new shapes with their nearest training shapes, to see if the model copies.
- One command repeats everything: `flow3d milestone m1`.

## Quiz

Answer first, then open the explanation.

**Question 1.** A cell of a distance grid holds the value -0.2. Where is the cell?

- A. Outside the shape
- B. Inside the shape
- C. Exactly on the surface

<details><summary>Show the answer</summary>

- A is wrong. Outside cells have positive values.
- B is right. Negative means inside, here 0.2 away from the surface.
- C is wrong. On the surface the value is 0.

Read again: [Meet the training shapes](#meet-the-training-shapes).

</details>

**Question 2.** What does the generator start from when it makes a new shape?

- A. A training shape
- B. Random noise
- C. An empty grid of zeros
- D. A photo

<details><summary>Show the answer</summary>

- A is wrong. Then it could only change known shapes.
- B is right. It removes noise in small steps until a shape is left.
- C is wrong. Zeros are always the same, so every result would be the same too.
- D is wrong. Photos come in chapter 11.

Read again: [How noise becomes a shape](#how-noise-becomes-a-shape).

</details>

**Question 3.** All new shapes have an overlap of 1.00 with a training shape. What does that mean?

- A. The model is perfect
- B. The model copies its training shapes
- C. Training was too short

<details><summary>Show the answer</summary>

- A is wrong. A perfect generator makes new shapes, not copies.
- B is right. An overlap of 1.00 means that both shapes fill exactly the same cells.
- C is wrong. Short training gives rough shapes with a low overlap.

Read again: [Look at your shapes](#look-at-your-shapes).

</details>

**Question 4.** You double the number of cells along each side of a grid. How many times more cells are there?

- A. 2
- B. 4
- C. 8

<details><summary>Show the answer</summary>

- A is wrong. This is true for a line.
- B is wrong. This is true for a flat picture.
- C is right. The grid grows in three directions: 2 x 2 x 2 = 8.

Read again: [Going bigger](#going-bigger).

</details>

**Question 5.** Which part turns a grid into triangles that other programs can open?

- A. The autoencoder
- B. The generator
- C. The decoder
- D. The reporter

<details><summary>Show the answer</summary>

- A is wrong. It makes shapes small and large again, but they stay grids.
- B is wrong. It turns noise into a small shape.
- C is right. It finds the surface and writes a mesh file.
- D is wrong. It scores the result.

Read again: [The five parts](#the-five-parts).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch00.e1 | warm-up | Count the solid cells of a grid |
| ch00.e2 | core | Change the mix of shapes and the seed |
| ch00.e3 | core | Decide whether a generator copies |
| ch00.e4 | stretch | Choose the number of training steps for a time limit |

## Further reading

- [Start here](../../docs/resources.md#1-start-here) lists the best first articles and videos.
- [The big picture](../../docs/resources.md#2-the-big-picture) shows how large 3D generators are built.
- [3D basics](../../docs/resources.md#stage-0-3d-basics) prepares you for chapter 02.
