# Hardware and Cost

What do you need, what does it cost, and what helps when the memory runs out?

Every number here is either **measured** or a **goal**. A goal is our plan. Nobody has run it yet, so do not rent a machine because of it alone.

## What do I need?

| You want to | You need |
|---|---|
| Read, and run every lesson in its small size | A laptop with 16 GB of memory and 5 GB of free disk. No graphics card |
| Train the full-size models of chapters 09 to 11 | One NVIDIA card with 24 GB, 32 GB of memory and 60 GB of disk |
| Try a graphics card for free | A [free cloud computer](free-cloud.md) |

Not sure what you have? This command looks at your computer and suggests a track:

```bash
uv run flow3d doctor
```

## Small runs: measured

Every lesson has a small run that needs no graphics card. We measured the times on an Apple laptop with 12 cores. An older laptop may need two or three times as long.

| Chapter | Minutes |
|---|---|
| 00 First shapes | 1.8 |
| 01 Training loop | 0.1 |
| 02 Storing shapes | 0.1 |
| 03 Training data | 0.3 |
| 04 Flow matching | 0.8 |
| 05 Transformer | 4.4 |
| 06 Autoencoder | 2.3 |
| 07 Latent generator | 2.4 |
| 08 Efficiency | @08 |
| 09 VecSet autoencoder | @09 |
| 10 VecSet flow | @10 |
| 11 Photo to 3D | @11 |

They use 1 to 3 GB of memory. The electricity costs less than one cent.

## Full runs: goals

The settings files for these runs are ready, but the runs have not happened. The data pack is not published yet either.

| Run | Hours | Memory | Disk | Cost |
|---|---|---|---|---|
| Chapter 09, autoencoder for furniture | 6 | 22 GB | 12 GB | US$3 |
| Chapter 10, generator without a photo | 6 | 22 GB | 14 GB | US$3 |
| Chapter 11, generator with a photo | 12 | 22 GB | 20 GB | US$6 |

The cost assumes a rented card with 24 GB at US$0.50 an hour. Offers for such cards were between US$0.40 and US$1.00 an hour in December 2026.

Chapters 10 and 11 can share the autoencoder of chapter 09. So you pay for it once.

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
| 1. Half precision | `speed.precision=bf16` | Nothing on a modern card. Do not use it on a laptop, where it is slow |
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

The full settings use half precision already. The image encoder of chapter 11 does not count here: it runs once, before the training, and its results are saved.

For small runs on a laptop, use the [troubleshooting page](troubleshooting.md#out-of-memory).

## What large models cost

Published models of this kind trained on many large cards for weeks. That is thousands of times more than one card can do in a day. So our models are smaller, and they know only furniture. [Resources](resources.md) lists the published models with links.
