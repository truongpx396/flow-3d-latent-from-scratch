# Flow-3D-Latent-from-Scratch

Learn to build a small photo-to-3D model yourself. Start with basic Python. Finish with a model that turns one photo into one 3D object.

> **Status: early construction.** Lessons are being written now. The contents below link only to finished chapters.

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
- Later, one 24 GB NVIDIA GPU for the full-size runs. Renting one is fine.

## Set up

You need [uv](https://docs.astral.sh/uv/) and `git`.

```bash
git clone https://github.com/truongpx396/flow-3d-latent-from-scratch.git
cd flow-3d-latent-from-scratch
uv sync
uv run flow3d doctor                  # checks your computer
uv run flow3d speedrun --size smoke   # shapes to report in a few minutes, no GPU needed
```

## Contents

<!-- contents:start -->
No chapter is finished yet. The full plan is in the [chapter map](specs/001-3d-latent-curriculum/spec.md#chapter-map).
<!-- contents:end -->

## Licenses

Code is under [Apache-2.0](LICENSE). Lesson text and pictures are under [CC BY 4.0](LICENSE-TEXT). Some tools are adapted from [Omni-from-Scratch](https://github.com/truongpx396/Omni-from-scratch); see [NOTICE](NOTICE).
