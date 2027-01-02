# Flow-3D-Latent-from-Scratch

Learn to build a small photo-to-3D model yourself. Start with basic Python. Finish with a model that turns one photo into one 3D object.

> **Status: early construction.** Chapters 00 to 22 are drafts that run from start to end. No outside reader has tested them yet. The contents below link only to finished chapters.

## How the finished model works

1. A **3D autoencoder** squeezes a shape into a short code.
2. A **flow-matching model** learns to turn random noise into that code, guided by a photo.
3. **Decoders** turn the code into a mesh or into Gaussian splats.

You write and train each of these parts.

## An honest promise

Published general-purpose models used from tens to thousands of days of GPU time. Here you build a small model for a narrow set of objects, and then learn to fine-tune a large open one. One consumer GPU cannot match a commercial product, and we will never suggest that it can.

## What you need

- Basic Python. No deep learning or 3D graphics.
- A laptop with 16 GB of memory. Every lesson has a small run that needs no GPU.
- Later, one 24 GB NVIDIA GPU for the full-size runs. Renting one is fine: see [hardware and cost](docs/hardware-and-cost.md).

## How much time will I need?

<!-- time:start -->
| Your route | Study | Calendar time | Computer time |
|---|---|---|---|
| Laptop: every chapter in its small size | about 80 hours | 16 weeks | 56 min for all small runs together |
| Graphics card: also the full-size runs | about 120 hours | 24 weeks | 86 more hours on a card with 24 GB |
<!-- time:end -->

Most of it is study time, and you can stop at any milestone. Chapters 00 to 07 take about 25 hours and end with your own small 3D generator. The weeks assume five hours a week.

The study hours and the full-size runs are estimates. No learner has confirmed them, and no full-size run has happened yet. The small runs are measured on a laptop with 12 cores. A free T4 in Google Colab or Kaggle is enough for every small run, but the full-size runs are planned for a larger card. The [roadmap](docs/roadmap.md#time-for-each-chapter) shows the time for each chapter.

## Set up

You need [uv](https://docs.astral.sh/uv/) and `git`.

```bash
git clone https://github.com/truongpx396/flow-3d-latent-from-scratch.git
cd flow-3d-latent-from-scratch
uv sync
uv run flow3d doctor                  # checks your computer
uv run flow3d milestone m1            # your first new shapes in about 2 minutes, no GPU needed
```

## Your first results

```bash
uv run flow3d milestone m2   # chapter 07: your own 3D latent generator, in about 3 minutes
uv run flow3d milestone m3   # chapter 11: a photo of toy furniture becomes a shape, in about 4 minutes
uv run flow3d speedrun       # chapter 23: every stage of the course in one run, in about 10 minutes
```

Each command trains a model on your computer. Then it lists pages where you can turn the new shapes with the mouse. A long run was stopped? Start the same command again with `--continue`.

No good computer at hand? Run the course on a [free cloud computer](docs/free-cloud.md), such as Google Colab or Kaggle. Something broken? Look at the [failure gallery](gallery/README.md) and at [troubleshooting](docs/troubleshooting.md). New here? Read [how to use this course](docs/how-to-use.md), or look at the [roadmap](docs/roadmap.md) first. Before you share a model or a shape, read about [responsible use](docs/responsible-use.md). Do you want to improve a lesson? The [contribution guide](CONTRIBUTING.md) shows how.

## Contents

<!-- contents:start -->
No chapter is finished yet. Drafts are in the [chapters](chapters) folder. They run, but no outside reader has tested them.

| Part | Chapter | After it, you can | Study | Status |
|---|---|---|---|---|
| **0. First win** | 00 Setup and your first 3D shapes 🏁 M1 | train a tiny generator and rotate its shapes on screen | 1.5 h | planned |
|  | 01 Tensors and the training loop | build and debug a small network by hand | 3.5 h | planned |
| **I. Speaking 3D** | 02 Ways to store a shape | convert between mesh, points, voxels, distance field and splats | 3.5 h | planned |
|  | 03 From messy models to training data | clean, sample, render and check 3D data | 3.5 h | planned |
| **II. The generative core** | 04 Flow matching from scratch | turn noise into data, and explain why it works | 3 h | planned |
|  | 05 Attention and the diffusion transformer | build a guided generator from transformer blocks | 3.5 h | planned |
|  | 06 Autoencoders: squeezing 3D shapes | compress shapes and measure what is lost | 3.5 h | planned |
|  | 07 Your first 3D latent generator 🏁 M2 | join the autoencoder, flow model and mesh output | 3 h | planned |
| **III. Photo to 3D** | 08 Efficient training on one GPU | train at least 3 times faster and prove it | 3.5 h | planned |
|  | 09 VecSet autoencoder | describe any shape with a small set of vectors | 3 h | planned |
|  | 10 VecSet flow transformer | generate real objects from noise | 3 h | planned |
|  | 11 Guiding 3D with an image 🏁 M3 | turn a photo into a shape | 3.5 h | planned |
| **IV. Detail and materials** | 12 Sparse voxels and sparse operations | work only where the surface is | 3 h | planned |
|  | 13 Sparse-voxel autoencoder | store fine detail in few tokens | 3 h | planned |
|  | 14 Structure first, detail second | build a two-stage generator | 3 h | planned |
|  | 15 Materials in 3D | generate color, roughness and metalness | 3 h | planned |
| **V. Usable assets** | 16 From latent to clean mesh | extract, clean, simplify, unwrap and export | 5 h | planned |
|  | 17 From latent to Gaussian splats | decode, view and export splats | 5 h | planned |
| **VI. Going pro** | 18 Evaluation done right | judge a model with numbers and pictures | 3.5 h | planned |
|  | 19 Fewer steps, faster models | distil a many-step model into a fast one | 3 h | planned |
|  | 20 Scaling up: budgets, data and many GPUs | plan and run larger training | 4 h | planned |
|  | 21 Fine-tuning a large open 3D model | adapt a strong model to their own objects | 3.5 h | planned |
|  | 22 Serving a photo-to-3D demo | make it small, fast and shareable | 3 h | planned |
|  | 23 Capstone: the 3D speedrun 🏁 M4 | rebuild the full model with one command | 3 h | planned |
<!-- contents:end -->

## Licenses

Code is under [Apache-2.0](LICENSE). Lesson text and pictures are under [CC BY 4.0](LICENSE-TEXT). Some tools are adapted from [Omni-from-Scratch](https://github.com/truongpx396/Omni-from-scratch); see [NOTICE](NOTICE).
