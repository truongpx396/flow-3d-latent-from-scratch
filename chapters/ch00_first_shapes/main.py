# %% [markdown]
# # Setup and Your First 3D Shapes
#
# **In one sentence:** You train a small model that turns random noise into 3D shapes, and you turn the results on your own screen.
#
# **Everyday analogy:** You are about to drive a car around the block. You will not learn how the engine works today. The rest of the course opens the hood, one part at a time.
#
# ## What you will build
#
# A model that makes new 3D shapes from nothing but random numbers. It is tiny, and it learns only boxes, cylinders and balls. But it has the same five parts as the large ones.
#
# ![Five parts in a row: shapes, autoencoder, generator, decoder, report](images/pipeline.svg)
#
# This is **milestone** M1, the first of four models you will build in this course.
#
# ## At a glance
#
# <!-- facts -->
#
# ## Set up your computer
#
# You need two free tools: `git` copies the project, and `uv` installs Python and everything else. The commands are the same on every system. Only installing `uv` differs.
#
# | System | Install `uv` |
# |---|---|
# | Windows (PowerShell) | `powershell -c "irm https://astral.sh/uv/install.ps1 \| iex"` |
# | macOS or Linux | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
#
# Then open a new terminal and type:
#
# ```text
# git clone https://github.com/truongpx396/flow-3d-latent-from-scratch.git
# cd flow-3d-latent-from-scratch
# uv sync
# uv run flow3d doctor
# ```
#
# The last command checks your computer and suggests a track. Every line should start with `ok` or `note`. If one starts with `FAIL`, it tells you what to do.
#
# You can read this lesson as a page, or run it as a notebook. To run it, open `chapters/ch00_first_shapes/main.ipynb` in your editor.
#
# Now check that Python finds the project. The code below prints your version numbers.

# %%
import torch

import flow3d

print("flow3d", flow3d.__version__)
print("PyTorch is ready:", torch.ones(2, 2).sum().item() == 4)

# %% [markdown]
# ## Meet the training shapes
#
# A model learns from examples. Ours come from formulas, so there is nothing to download. Each shape is stored as a **grid**: 32 × 32 × 32 cells, and one number per cell.
#
# That number is the **signed distance**: how far the cell is from the surface. It is negative inside the shape and positive outside. The surface lies where the number changes its sign. Chapter 02 explains this in detail.
#
# The next cell reads the settings file, makes the shapes and draws eight of them. The grids have the shape `(4000, 32, 32, 32)`.

# %%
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

# %% [markdown]
# ## How noise becomes a shape
#
# Take a clean shape and mix it with random numbers. The more noise, the less you see. Our model learns the way back: it looks at a noisy grid and guesses the clean one.
#
# To make something new, we start with pure noise. The model guesses a clean shape, and we move a small step toward the guess. Then it guesses again, now from a slightly cleaner grid. After 40 small steps, a shape has appeared.
#
# ### Work it out on paper
#
# Take a tiny grid with 2 × 2 × 2 = 8 cells. The four lower cells are inside the shape (−1), and the four upper cells are outside (+1). We mix half noise with half shape.
#
# | Cell | Clean | Noise | Half and half |
# |---|---|---|---|
# | lower 1 | −1 | 1 | 0 |
# | lower 2 | −1 | −1 | −1 |
# | lower 3 | −1 | 0 | −0.5 |
# | lower 4 | −1 | 2 | 0.5 |
# | upper 1 | 1 | 1 | 1 |
# | upper 2 | 1 | −1 | 0 |
# | upper 3 | 1 | 0 | 0.5 |
# | upper 4 | 1 | −2 | −0.5 |
#
# Look at one cell alone, such as lower 4, and you would guess wrong: 0.5 looks like "outside". But suppose you know that shapes are solid, so neighbors belong together. Then you can average them.
#
# - Lower cells: (0 − 1 − 0.5 + 0.5) / 4 = −0.25, so inside. Right!
# - Upper cells: (1 + 0 + 0.5 − 0.5) / 4 = 0.25, so outside. Right!
#
# That is what the model learns: which cells belong together in real shapes. Check the numbers with code.

# %%
clean = torch.tensor([-1.0, -1, -1, -1, 1, 1, 1, 1])
noise = torch.tensor([1.0, -1, 0, 2, 1, -1, 0, -2])
mixed = 0.5 * noise + 0.5 * clean
print("half and half:", mixed.tolist())
print("lower average:", mixed[:4].mean().item(), " upper average:", mixed[4:].mean().item())

# %% [markdown]
# Here is the same thing with a real shape. We add more and more noise from left to right.

# %%
from flow3d.core.device import seeded

shape = training[1]
clean = (shape / 0.125).clamp(-1, 1)  # distances from -1 to 1
random = torch.randn(clean.shape, generator=seeded(0))
steps = [0.0, 0.2, 0.4, 0.6, 0.8]
noisy = torch.stack([(1 - amount) * clean + amount * random for amount in steps])
show(make_sheet([("more noise from left to right", shade(noisy))]), "noise",
     "One shape that disappears in more and more noise")

# %% [markdown]
# ## Train the model
#
# Everything is ready, and one command would do it all: `flow3d milestone m1`. Here we take the same steps one by one, so you can see them.
#
# A `RunFolder` keeps everything that belongs to one training run. The `Pipeline` joins the five parts. First we ask how long training will take.

# %%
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

# %% [markdown]
# Now train. The **loss** is a number that says how wrong the model is, so it should fall. Chapter 01 shows what happens inside.

# %%
report = pipeline.run()

# %% [markdown]
# ## Look at your shapes
#
# Your model has never seen these shapes. It made them from random numbers. The **seed** decides which random numbers those are: the same seed gives the same shapes again.
#
# We draw each one above the training shape that is most like it. This is the first question to ask about any generator: does it create, or does it copy?

# %%
from flow3d.core.metrics import nearest_training_shape

made, seconds = pipeline.sample(seed=1, count=8)
overlap, nearest = nearest_training_shape(made.values, training)
rows = [
    ("new shapes", shade(made.values)),
    ("nearest training shapes", shade(training[nearest], color=GREY)),
]
show(make_sheet(rows), "samples", "Eight new shapes above their nearest training shapes")
print("overlap with the nearest one:", " ".join(f"{x:.2f}" for x in overlap))

# %% [markdown]
# The **overlap** is the volume that two shapes share, divided by the volume of both together. An overlap of 1.00 would be a perfect copy. Most of yours should lie between 0.75 and 0.98: close to the family, but not the same.
#
# You may see bumps and dents, or a shape that is half box and half cylinder. That is fine for a model that trained for a few minutes. Making them clean is the goal of the next seven chapters.
#
# ### Turn one with the mouse
#
# The last part, the decoder, changes the grid into triangles. That is the form that every 3D program can open. In a notebook, drag the shape to turn it.

# %%
from flow3d.core.show import show_mesh
from flow3d.core.surface import grid_to_mesh

best = overlap.argmax().item()
mesh = grid_to_mesh(made.values[best])
show_mesh(mesh, "best", "The new shape with the highest overlap, seen from four sides")
print(f"{len(mesh.vertices):,} corners and {len(mesh.faces):,} triangles")

# %% [markdown]
# You can also do this outside a notebook. The first command trains and makes a gallery. The second opens any 3D file in your browser:
#
# ```text
# uv run flow3d milestone m1
# uv run flow3d view runs/m1-first-shapes/gallery/shape-00.glb
# ```
#
# ## The five parts
#
# You have now used every part once. Each later chapter replaces a simple part by a better one. The others stay as they are.
#
# | Part | What it does | Today | Gets better in |
# |---|---|---|---|
# | Shape source | Gives training shapes | Formulas | Chapters 03 and 08 |
# | **Autoencoder** | Makes shapes small, and large again | Averages blocks of cells | Chapters 06, 09 and 13 |
# | **Generator** | Turns noise into small shapes | A small network | Chapters 07, 10 and 14 |
# | **Decoder** | Writes triangles or other 3D files | Marching cubes | Chapters 16 and 17 |
# | Reporter | Judges the result | Scores and one picture | Chapter 18 |
#
# The report holds the scores of the run. Let us read three of them.

# %%
closed = report["mesh"]["clean_closed_rate"]
rebuilt = report["autoencoder"]["fscore_2pct"]["mean"]
print(f"meshes without holes:              {closed:.0%}")
print(f"shape kept by the autoencoder:     {rebuilt:.2f} of 1.00")
print(f"seconds for one new shape:         {report['speed']['seconds_per_asset']:.2f}")
runs.cleanup()

# %% [markdown]
# ## Pitfalls
#
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | `uv: command not found` | The terminal was open before you installed `uv` | Open a new terminal |
# | `No module named flow3d` | The notebook uses another Python | Choose the Python inside the `.venv` folder of this project |
# | Training takes more than 10 minutes | Another program uses the processor, or a battery saver is on | Close other programs and plug in the laptop |
# | The shapes are only crumbs | Training stopped too early | Look at the last line of training: the loss should be below 0.1 |
#
# ## Going bigger
#
# | | Today | 10 times bigger | 100 times bigger |
# |---|---|---|---|
# | Grid | 32 cells per side | 64 | 256 and more, but only near the surface (chapter 12) |
# | Shapes | 4,000 from formulas | 40,000 | Hundreds of thousands of real objects |
# | Training | Minutes on a laptop | An hour on a graphics card | A day on a large graphics card |
#
# A grid that is twice as fine has eight times as many cells. That is why large 3D models do not work on grids like ours. Finding something better is the story of this course.
#
# ## Recap
#
# - A 3D shape can be stored as a grid of distances: negative inside, positive outside.
# - A generator learns to remove noise, and makes new shapes from noise alone.
# - Every 3D generator has five parts: shapes, autoencoder, generator, decoder and report.
# - Always compare new shapes with their nearest training shapes, to see if the model copies.
# - One command repeats everything: `flow3d milestone m1`.
#
# ## Quiz
#
# Answer first, then open the explanation.
#
# <!-- quiz -->
#
# ## Exercises
#
# The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).
#
# | Task | Level | What you do |
# |---|---|---|
# | ch00.e1 | warm-up | Count the solid cells of a grid |
# | ch00.e2 | core | Change the mix of shapes and the seed |
# | ch00.e3 | core | Decide whether a generator copies |
# | ch00.e4 | stretch | Choose the number of training steps for a time limit |
#
# ## Further reading
#
# - [Start here](../../docs/resources.md#1-start-here) lists the best first articles and videos.
# - [The big picture](../../docs/resources.md#2-the-big-picture) shows how large 3D generators are built.
# - [3D basics](../../docs/resources.md#stage-0-3d-basics) prepares you for chapter 02.
