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

| Part | Chapter | After it, you can | Status |
|---|---|---|---|
| **0. First win** | 00 Setup and your first 3D shapes 🏁 M1 | train a tiny generator and rotate its shapes on screen | planned |
|  | 01 Tensors and the training loop | build and debug a small network by hand | planned |
| **I. Speaking 3D** | 02 Ways to store a shape | convert between mesh, points, voxels, distance field and splats | planned |
|  | 03 From messy models to training data | clean, sample, render and check 3D data | planned |
| **II. The generative core** | 04 Flow matching from scratch | turn noise into data, and explain why it works | planned |
|  | 05 Attention and the diffusion transformer | build a guided generator from transformer blocks | planned |
|  | 06 Autoencoders: squeezing 3D shapes | compress shapes and measure what is lost | planned |
|  | 07 Your first 3D latent generator 🏁 M2 | join the autoencoder, flow model and mesh output | planned |
| **III. Photo to 3D** | 08 Efficient training on one GPU | train at least 3 times faster and prove it | planned |
|  | 09 VecSet autoencoder | describe any shape with a small set of vectors | planned |
|  | 10 VecSet flow transformer | generate real objects from noise | planned |
|  | 11 Guiding 3D with an image 🏁 M3 | turn a photo into a shape | planned |
| **IV. Detail and materials** | 12 Sparse voxels and sparse operations | work only where the surface is | planned |
|  | 13 Sparse-voxel autoencoder | store fine detail in few tokens | planned |
|  | 14 Structure first, detail second | build a two-stage generator | planned |
|  | 15 Materials in 3D | generate color, roughness and metalness | planned |
| **V. Usable assets** | 16 From latent to clean mesh | extract, clean, simplify, unwrap and export | planned |
|  | 17 From latent to Gaussian splats | decode, view and export splats | planned |
| **VI. Going pro** | 18 Evaluation done right | judge a model with numbers and pictures | planned |
|  | 19 Fewer steps, faster models | distil a many-step model into a fast one | planned |
|  | 20 Scaling up: budgets, data and many GPUs | plan and run larger training | planned |
|  | 21 Fine-tuning a large open 3D model | adapt a strong model to their own objects | planned |
|  | 22 Serving a photo-to-3D demo | make it small, fast and shareable | planned |
|  | 23 Capstone: the 3D speedrun 🏁 M4 | rebuild the full model with one command | planned |
<!-- contents:end -->

## Licenses

Code is under [Apache-2.0](LICENSE). Lesson text and pictures are under [CC BY 4.0](LICENSE-TEXT). Some tools are adapted from [Omni-from-Scratch](https://github.com/truongpx396/Omni-from-scratch); see [NOTICE](NOTICE).
