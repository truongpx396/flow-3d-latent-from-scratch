# Hardware and Cost

What do you need, what does it cost, and what helps when the memory runs out?

Every number here is either **measured** or a **goal**. A goal is our plan. Nobody has run it yet, so do not rent a machine because of it alone.

## What do I need?

| You want to | You need |
|---|---|
| Read, and run every lesson in its small size | A laptop with 16 GB of memory and 5 GB of free disk. No graphics card |
| Train the full-size models of chapters 09 to 15 | One NVIDIA card with 24 GB, 32 GB of memory and 60 GB of disk |
| Try a graphics card for free | A [free cloud computer](free-cloud.md) |

Not sure what you have? This command looks at your computer and suggests a track:

```bash
uv run flow3d doctor
```

## Small runs: measured

Every lesson has a small run that needs no graphics card. We measured the times on an Apple laptop with 12 cores. An older laptop may need two or three times as long.

| Chapter | Minutes |
|---|---|
| [00 First shapes](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch00_first_shapes/README.md) | 1.8 |
| [01 Training loop](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch01_training_loop/README.md) | 0.1 |
| [02 Storing shapes](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch02_storing_shapes/README.md) | 0.1 |
| [03 Training data](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch03_training_data/README.md) | 0.3 |
| [04 Flow matching](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch04_flow_matching/README.md) | 0.8 |
| [05 Transformer](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch05_transformer/README.md) | 4.4 |
| [06 Autoencoder](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch06_autoencoder/README.md) | 2.3 |
| [07 Latent generator](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch07_latent_generator/README.md) | 2.4 |
| [08 Efficiency](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch08_efficiency/README.md) | 1.7 |
| [09 VecSet autoencoder](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch09_vecset_autoencoder/README.md) | 2.4 |
| [10 VecSet flow](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch10_vecset_flow/README.md) | 4.8 |
| [11 Photo to 3D](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch11_image_to_3d/README.md) | 5.1 |
| [12 Sparse voxels](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch12_sparse_voxels/README.md) | 0.2 |
| [13 Sparse autoencoder](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch13_sparse_autoencoder/README.md) | 2.5 |
| [14 Rough shape, then detail](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch14_two_stage/README.md) | 4.8 |
| [15 Materials](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch15_materials/README.md) | 3.4 |
| [16 Clean mesh](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch16_clean_mesh/README.md) | 0.3 |
| [17 Splats](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch17_splats/README.md) | 3.1 |
| [18 Evaluation](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch18_evaluation/README.md) | 3.5 |
| [19 Fewer steps](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch19_few_steps/README.md) | 2.8 |
| [20 Bigger models](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch20_scaling/README.md) | 0.9 |
| [21 Fine-tuning](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch21_fine_tuning/README.md) | 2.9 |
| [22 Photo demo](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch22_serving/README.md) | 3.4 |
| [23 Capstone](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch23_capstone/README.md) | 1.7 |

The [roadmap](roadmap.md#time-for-each-chapter) puts these times next to the study hours and the times in Google Colab.

These runs use 1 to 3 GB of memory. The electricity costs less than one cent. The [targets page](targets.md#time-of-the-small-runs) also shows how long the free machines of GitHub need.

The final project at its small size, `flow3d speedrun --size smoke`, takes about 10 minutes and 3 GB.

## Full runs: goals

The settings files for these runs are ready, but the runs have not happened. The data pack is not published yet either.

| Run | Hours | Memory | Disk | Cost |
|---|---|---|---|---|
| Chapter 09, autoencoder for furniture | 6 | 22 GB | 12 GB | US$3 |
| Chapter 10, generator without a photo | 6 | 22 GB | 14 GB | US$3 |
| Chapter 11, generator with a photo | 12 | 22 GB | 20 GB | US$6 |
| Chapter 13, sparse autoencoder | 6 | 22 GB | 10 GB | US$3 |
| Chapter 14, generator in two stages | 15 | 22 GB | 20 GB | US$8 |
| Chapter 15, materials (optional) | 12 | 22 GB | 25 GB | US$6 |
| Chapter 19, a fast copy of the photo model | 3 | 22 GB | 10 GB | US$1.5 |
| Chapter 21, fine-tuning of TripoSG | 4 | 12 GB | 10 GB | US$2 |
| Chapter 23, final project at baseline size | 22 | 22 GB | 60 GB | US$11 |
| Chapter 23, final project at pro size, 8 cards | 7.75 | 80 GB for each card | 200 GB | US$243 |

The cost assumes a rented card with 24 GB at US\$0.50 an hour. The pro size assumes eight H100 cards at US\$31.36 an hour together, and a computer with at least 320 GB of memory. The optional parts of the baseline, `--add materials,splats`, come on top. The command prints their time before it starts.

Offers for such cards were between US\$0.40 and US\$1.00 an hour in December 2026.

Chapters 10 and 11 can share the autoencoder of chapter 09. Chapter 14 uses the one of chapter 13. So you pay for each of them once.

## Before you rent a machine

1. **Run the small size first.** A bug costs nothing on your laptop.
2. **Read the estimate.** Every training command first times a few steps. Then it prints how many minutes, how much memory and how much disk the run needs. Long runs wait for your yes.
3. **Set a spending limit** at the provider. Many of them let you pay in advance, so nothing can go wrong while you sleep.
4. **Look at the price of the disk.** Many providers charge for the disk even when the machine is off.
5. **Copy the run folder** to your own computer when the run is done. Then delete the machine. Switching it off is often not enough.

Cheap machines can disappear at any moment. That is fine here: every run saves itself every few minutes. The same command with `--continue` goes on from there.

## Out of memory

Change one thing at a time, from top to bottom. The first rows cost you little, the last ones change the result.

| Step | Add to your command | What you give up |
|---|---|---|
| 1. Half precision | `speed.precision=bf16` | Nothing on a modern card. A card from before 2020, such as the T4, needs `fp16` instead. Do not use it on a laptop, where it is slow |
| 2. Recompute | `speed.grad_checkpointing=true` | Time: a step takes longer |
| 3. Smaller batches | `train.batch_size=32 train.accumulate=2` | Time. The model still learns from 64 shapes at once |
| 4. Fewer points | `autoencoder.points=2048` | A little detail |
| 5. Fewer vectors | `autoencoder.latent_tokens=256` | Detail. Train the autoencoder again |
| 6. A smaller network | `generator.width=384 generator.heads=6` | Quality |

[Chapter 08](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch08_efficiency/README.md) explains and measures steps 1 to 3.

What to try first in each full run:

| Run | First | Then |
|---|---|---|
| Chapter 09 | `train.batch_size=16 train.accumulate=2` | `autoencoder.points=2048` |
| Chapter 10 | `speed.grad_checkpointing=true` | `train.batch_size=32 train.accumulate=2` |
| Chapter 11 | `speed.grad_checkpointing=true` | `train.batch_size=32 train.accumulate=2` |
| Chapter 13 | `train.batch_size=8 train.accumulate=2` | `data.grid=128` |
| Chapters 14 and 15 | `train.batch_size=8 train.accumulate=4` | `generator.width=768 generator.heads=12` |
| Chapter 23, baseline | `train.batch_size=4 train.accumulate=2` | `generator.pack=2` |

The full settings use half precision already. The image encoder of chapter 11 does not count here: it runs once, before the training, and its results are saved.

Sparse models need a different amount of memory for each object, because large surfaces have more tokens. So a run can work for an hour and then stop. A stopped run cannot change its batch size. But a new run can take over the finished parts: add `autoencoder.from_run=FOLDER` and `structure.from_run=FOLDER`.

For small runs on a laptop, use the [troubleshooting page](troubleshooting.md#out-of-memory).

## What large models cost

Published models of this kind trained on many large cards for weeks. That is thousands of times more than one card can do in a day. So our models are smaller, and they know only furniture. [Resources](resources.md) lists the published models with links.
