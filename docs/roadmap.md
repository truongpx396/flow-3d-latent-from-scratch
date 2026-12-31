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

The hours are estimates for reading and exercises. No learner has confirmed them yet. Waiting for training runs comes on top.

Every chapter also has a small run for a laptop without a graphics card. So you can read and try the whole course for free. Only the full-size results need the hardware in the table. [Hardware and cost](hardware-and-cost.md) has the details.

## Four ways through

| Track | For whom | Hardware | Hours | Final project |
|---|---|---|---|---|
| **Laptop** | You want to understand how it works, at no cost | 16 GB of memory | about 80 | Small size |
| **Single-GPU** | You want to train a useful model yourself | One 24 GB NVIDIA card, owned or rented | about 120 | Baseline size |
| **Scale-up** | You want the best quality this course can reach | One machine with up to 8 large NVIDIA cards | about 140 | Pro size |
| **Practitioner** | You know deep learning, and want 3D quickly | One 24 GB NVIDIA card, owned or rented | about 50 | None |

The first table counts the Single-GPU track. Other tracks skip some chapters, or add longer runs. Each chapter says at the top which tracks need it.

## How the chapters build on each other

1. The project has a simple version of every part from the first day. It already runs from shapes to report.
2. Each chapter replaces one simple part by a better one, and shows both results side by side.
3. At the end, all better parts work together in the final project.

So you always have something that runs, and you always see what a chapter changed.

## Where the project is now

All chapters are written as drafts. They run, but no outside reader has tested them. The full-size runs of chapters 08 to 15, 19, 20, 21 and 23 have not happened yet. So nobody knows how good the baseline and the pro size of the final project are. The [front page](https://github.com/truongpx396/flow-3d-latent-from-scratch#contents) shows the state of every chapter.

Not sure where to begin? Read [how to use this course](how-to-use.md).
