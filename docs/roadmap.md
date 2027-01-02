# Roadmap

You start with basic Python. You end with a small model that turns one photo into one 3D object. This page shows the way there.

| Part | Chapters | What you gain | Study hours | Hardware | Milestone |
|---|---|---|---|---|---|
| **0. First win** | 00–01 | Your first shapes, and how training works | 5 | Laptop | **M1:** new shapes that you can rotate |
| **I. Speaking 3D** | 02–03 | Every common way to store a 3D shape, and clean data | 7 | Laptop | |
| **II. The generative core** | 04–07 | A tiny 3D latent generator that you built yourself | 13 | Laptop | **M2:** a complete small generator |
| **III. Photo to 3D** | 08–11 | Photo to 3D on one graphics card | 25 | One 24 GB graphics card | **M3:** a photo becomes a shape |
| **IV. Detail and materials** | 12–15 | Fine detail, colors and materials | 22 | One 24 GB graphics card | |
| **V. Usable assets** | 16–17 | Files that other programs can use | 10 | Laptop | |
| **VI. Going pro** | 18–23 | Judging, scaling, fine-tuning and sharing a model | 38 | One 24 GB graphics card, or up to 8 | **M4:** the full model from one command |

The hours are estimates for reading and exercises, on the route with a graphics card. No learner has confirmed them yet. Waiting for training runs comes on top. [Time for each chapter](#time-for-each-chapter) also shows the shorter laptop route.

Every chapter also has a small run for a laptop without a graphics card. So you can read and try the whole course for free. Only the full-size results need the hardware in the table. [Hardware and cost](hardware-and-cost.md) has the details.

## Four ways through

| Track | For whom | Hardware | Hours | Final project |
|---|---|---|---|---|
| **Laptop** | You want to understand how it works, at no cost | 16 GB of memory | about 80 | Small size |
| **Single-GPU** | You want to train a useful model yourself | One 24 GB NVIDIA card, owned or rented | about 120 | Baseline size |
| **Scale-up** | You want the best quality this course can reach | One machine with up to 8 large NVIDIA cards | about 140 | Pro size |
| **Practitioner** | You know deep learning, and want 3D quickly | One 24 GB NVIDIA card, owned or rented | about 50 | None |

The first table counts the Single-GPU track. Other tracks skip some chapters, or add longer runs. Each chapter says at the top which tracks need it.

## Time for each chapter

<!-- time:start -->
| Chapter | Study, laptop route | Study, graphics card route | Small run, laptop | Small run, Colab with a T4 | Full-size run, 24 GB card |
|---|---|---|---|---|---|
| **0. First win** | **5 h** | **5 h** | **2 min** | | |
| [00 Setup and Your First 3D Shapes](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch00_first_shapes/README.md) | 1.5 h | 1.5 h | 2 min | up to 5 min | – |
| [01 Tensors and the Training Loop](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch01_training_loop/README.md) | 3.5 h | 3.5 h | under 1 min | up to 5 min | – |
| **I. Speaking 3D** | **7 h** | **7 h** | **under 1 min** | | |
| [02 Ways to Store a Shape](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch02_storing_shapes/README.md) | 3.5 h | 3.5 h | under 1 min | up to 5 min | – |
| [03 From Messy Models to Training Data](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch03_training_data/README.md) | 3.5 h | 3.5 h | under 1 min | up to 5 min | – |
| **II. The generative core** | **13 h** | **13 h** | **10 min** | | |
| [04 Flow Matching from Scratch](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch04_flow_matching/README.md) | 3 h | 3 h | under 1 min | up to 5 min | – |
| [05 Attention and the Diffusion Transformer](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch05_transformer/README.md) | 3.5 h | 3.5 h | 5 min | 22 min | – |
| [06 Your First 3D Autoencoder](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch06_autoencoder/README.md) | 3.5 h | 3.5 h | 3 min | 6 to 20 min | – |
| [07 Your First 3D Latent Generator](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch07_latent_generator/README.md) | 3 h | 3 h | 3 min | up to 5 min | – |
| **III. Photo to 3D** | **13 h** | **25 h** | **14 min** | | |
| [08 Efficient Training on One GPU](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch08_efficiency/README.md) | 3.5 h | 6 h | 2 min | 6 to 20 min | – |
| [09 Shapes as Sets of Vectors](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch09_vecset_autoencoder/README.md) | 3 h | 6 h | 3 min | 6 to 20 min | 6 h |
| [10 New Shapes from Sets of Vectors](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch10_vecset_flow/README.md) | 3 h | 6 h | 5 min | not measured yet | 6 h |
| [11 From a Photo to a 3D Shape](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch11_image_to_3d/README.md) | 3.5 h | 7 h | 6 min | 6 to 20 min | 12 h |
| **IV. Detail and materials** | **12 h** | **22 h** | **11 min** | | |
| [12 Working Only Where the Surface Is](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch12_sparse_voxels/README.md) | 3 h | 4 h | under 1 min | up to 5 min | – |
| [13 Fine Shapes in Few Tokens](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch13_sparse_autoencoder/README.md) | 3 h | 6 h | 3 min | 6 to 20 min | 6 h |
| [14 Rough Shape First, Fine Detail Second](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch14_two_stage/README.md) | 3 h | 6.5 h | 5 min | about 42 min | 15 h |
| [15 Color, Roughness and Metal](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch15_materials/README.md) | 3 h | 5.5 h | 4 min | not measured yet | 12 h |
| **V. Usable assets** | **10 h** | **10 h** | **4 min** | | |
| [16 A Clean Mesh for Real Tools](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch16_clean_mesh/README.md) | 5 h | 5 h | under 1 min | up to 5 min | – |
| [17 From Latent to Gaussian Splats](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch17_splats/README.md) | 5 h | 5 h | 4 min | not measured yet | – |
| **VI. Going pro** | **20 h** | **38 h** | **16 min** | | |
| [18 Is It Really Good?](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch18_evaluation/README.md) | 3.5 h | 6 h | 4 min | 6 to 20 min | – |
| [19 Fewer Steps](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch19_few_steps/README.md) | 3 h | 6 h | 3 min | not measured yet | 3 h |
| [20 Planning Bigger Models](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch20_scaling/README.md) | 4 h | 6 h | under 1 min | 6 to 20 min | – |
| [21 Fine-tuning a Large Open 3D Model](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch21_fine_tuning/README.md) | 3.5 h | 7 h | 3 min | not measured yet | 4 h |
| [22 From Photo to 3D on Your Computer](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch22_serving/README.md) | 3 h | 5 h | 4 min | not measured yet | – |
| [23 Capstone: the 3D speedrun](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch23_capstone/README.md) | 3 h | 8 h | 2 min | not measured yet | 22 h |
| **Everything** | **80 h** | **120 h** | **56 min** | | **86 h** |
<!-- time:end -->

How to read the table:

- **Study** counts reading, running the code, the quiz and the exercises. These hours are estimates. On the graphics card route, you also prepare, watch and judge the full-size runs.
- **Small run, laptop** is measured on an Apple laptop with 12 cores, and rounded up. An older laptop may need two or three times as long.
- **Small run, Colab with a T4** is measured with the lesson's notebook on 2027-01-01. Most lessons train on the processor there, so a T4 does not make them faster. The [free cloud page](free-cloud.md#run-one-lesson) lists the lessons that use it.
- **Full-size run** is a goal for a rented card with 24 GB. Nobody has run these yet. Chapter 15 is optional on this route. The [hardware page](hardware-and-cost.md#full-runs-goals) adds memory and cost.

**Kaggle** also offers a T4 for free. We have not measured any lesson there yet.

**Full-size runs on a T4** have no number, and we do not promise that they work. A T4 is much slower and has only 16 GB. Use smaller settings there, and expect many sessions.

## How the chapters build on each other

1. The project has a simple version of every part from the first day. It already runs from shapes to report.
2. Each chapter replaces one simple part by a better one, and shows both results side by side.
3. At the end, all better parts work together in the final project.

So you always have something that runs, and you always see what a chapter changed.

## Where the project is now

All chapters are written as drafts. They run, but no outside reader has tested them. The full-size runs of chapters 08 to 15, 19, 20, 21 and 23 have not happened yet. So nobody knows how good the baseline and the pro size of the final project are. The [front page](https://github.com/truongpx396/flow-3d-latent-from-scratch#contents) shows the state of every chapter.

Not sure where to begin? Read [how to use this course](how-to-use.md).
