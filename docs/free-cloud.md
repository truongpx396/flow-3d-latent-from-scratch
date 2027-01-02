# Free Cloud Computers

You can do the small run of every chapter on your own laptop. A free cloud computer helps when your laptop is slow, or when you want to try a graphics card.

## Which one should I use?

| You want to | Use | Why |
|---|---|---|
| Try a chapter in the browser | Google Colab | One click on the lesson's page, and nothing to install |
| Train for hours | Kaggle | It runs with the browser closed, and gives the most free hours |
| Test a change to this project | GitHub Actions | It starts by itself for every pull request, on three systems |
| Edit code without installing anything | GitHub Codespaces | A full editor in the browser, without a graphics card |

## Run one lesson

Every lesson page has a link near the top: **Run this lesson in Google Colab**.

1. Click the link, and sign in to Google.
2. Choose *Runtime > Run all*. Google warns you that it did not write this notebook. Choose *Run anyway*.
3. Wait for the first cell. It fetches this project and two small packages in about 10 seconds.

Good to know:

- The menu under the title opens the exercises and all other chapters. Each notebook starts on a new, empty machine, so run its first code cell again.
- Your answers to the exercises are gone when you close the page. Choose *File > Save a copy in Drive* before you start.
- You do not need your Google Drive for a lesson. Nothing is saved there.
- You can have one free session at a time. Before you open the next lesson, choose *Runtime > Disconnect and delete runtime*.
- Choose a T4 only for chapters 00, 07, 10, 11, 18, 19, 21 and 22 (*Runtime > Change runtime type > T4 GPU*). Chapter 00 then takes less than 2 minutes instead of about 17. All other lessons train on the processor. A T4 would only wait, and use up your free time on it.
- Google limits the free T4. In our tests, it was gone after about three hours on one day and less than two on the next, and Colab then only offered a session without it. The files of the old session were lost.
- The page of `flow3d demo` (chapter 22) only answers your own computer. It does not open through Colab.

## Train, test, or run many lessons

1. Open the notebook [in Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/cloud/run.ipynb) or [in Kaggle](https://www.kaggle.com/kernels/welcome?src=https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/cloud/run.ipynb).
2. Choose a graphics card if you want one. The first cell says where.
3. Choose a job in the cell below "Choose what to do". It can train, run a lesson, or run the tests.
4. Run all cells.

If the session ends early, open the notebook and run all cells again. Training goes on where it was saved.

## Save your free time on a graphics card

A graphics card cannot make training shapes or draw photos. While the processor does that, the card waits. So split the work:

1. Start **without** a graphics card. In the [cloud notebook](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/cloud/run.ipynb), set `TASK = "prepare"` and your `COMMAND`, such as `"milestone m3"`. Run all cells.
2. Change the runtime type to a T4. You get a new, empty machine, but the prepared data is in your Google Drive.
3. Set `TASK = "train"`, keep the same `COMMAND`, and run all cells. The run finds the data by itself.

On your own computer, the same step is an option:

```bash
uv run flow3d milestone m3 --prepare-only
uv run flow3d milestone m3
```

- It helps runs that use toy furniture, and most of all runs with photos. Milestones M1 and M2 need no preparation: their shapes are made in seconds.
- The data of M3 needs 500 MB, and that of `speedrun --size smoke` 2.4 GB. A free Google Drive holds 15 GB. Making the data of M3 took 3 minutes on a free Colab machine without a card. Delete the folder `prepared` beside your runs when you are done.
- Google asks for access to your Drive on every new machine. If the cell then says "mount failed", run it again. This happened in both of our tests, and the second try worked.
- After an update of this project, or with other settings, prepare again. Old data is never used by mistake.
- For your own 3D files, prepare a data pack with `uv run flow3d data FOLDER --pack --out PACK`. That needs no card either.

## What is free

Checked on 2026-12-25. Free offers change often, so look at the service's own page before you plan a long run.

| Service | Free graphics card | Longest session | Where your runs are safe |
|---|---|---|---|
| [Google Colab](https://research.google.com/colaboratory/faq.html) | Often a T4 with 16 GB, not guaranteed | At most 12 hours, often less | Your Google Drive |
| [Kaggle](https://www.kaggle.com/docs/notebooks) | Two T4 with 16 GB each, about 30 hours a week \* | 12 hours \* | The output of a saved version |
| [GitHub Actions](https://docs.github.com/en/actions/reference/limits) | None | 6 hours per job, no monthly limit for public projects | Files that the job uploads |
| [GitHub Codespaces](https://docs.github.com/en/billing/concepts/product-billing/github-codespaces) | None | 120 hours a month, used up faster by larger machines | Its own disk, 15 GB a month |
| [Lightning AI](https://lightning.ai/pricing) | Not clear from its page | Restart every 4 hours | Its own disk |
| [Modal](https://modal.com/pricing) | US$30 of computing a month, at most 55 hours of a T4 | Not stated on its price page | A storage volume that you create |

\* Several independent guides agree on these numbers. We could not read them on Kaggle's own pages.

We ran most of our notebooks in Google Colab on 2027-01-01, but none on Kaggle yet. Please tell us if a step fails there.

These do not fit this course:

- **Amazon SageMaker Studio Lab** takes [no new users](https://docs.aws.amazon.com/sagemaker/latest/dg/studio-lab.html).
- **Hugging Face ZeroGPU** gives [5 minutes a day](https://huggingface.co/docs/hub/spaces-zerogpu). That is made for demos, not for training.

## Rules to respect

- Colab's free machines are for notebooks. Remote control, such as a remote shell, is not allowed there without paid units.
- Use one account per person. Do not open more accounts to get more hours.
- Never put passwords or keys into a notebook. Colab and Kaggle both have a place for secrets.
- Do not upload private photos or 3D files.

## Is a T4 enough?

It is enough for the small run of every chapter. Those runs do not need a graphics card at all, but some are faster with one.

We measured these times with a T4 on 2027-01-01:

| Time in Colab | Lessons |
|---|---|
| Up to 5 minutes | Chapters 00 to 04, 07, 12 and 16, and both refreshers |
| 6 to 20 minutes | Chapters 06, 08, 09, 11, 13, 18 and 20 |
| More than 20 minutes | Chapters 05 (22 minutes) and 14 (about 42 minutes) |

Chapters 05 and 14 train on the processor, which keeps their code short. So a T4 does not make them faster. A laptop needs about 5 minutes for each, so run them there if you can. We did not measure chapters 10, 15, 17, 19 and 21 to 23 in Colab.

The full-size runs from chapter 08 on are planned for a card with 24 GB. A T4 has 16 GB and is much slower. Expect smaller settings and more sessions. We will add measured times when those chapters exist.

For a large model on a T4, add `speed.precision=fp16` to the command. One training step of a network with 12 blocks, each 768 wide, then takes 141 ms instead of 356 ms. Do not use `bf16` there: a T4 only imitates it, and the step takes 497 ms. Small runs such as M3 gain nothing, so leave them as they are. [Chapter 08](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch08_efficiency/README.md) explains why.

One warning: PyTorch 2.16 no longer lists older cards, such as the P100, as supported. Choose a T4.

## Long runs in many short sessions

Every training command can stop and go on:

```bash
uv run flow3d milestone m2 --continue --stop-after 660
```

| Option | What it does |
|---|---|
| `--continue` | Goes on with the newest run that has the same settings, or starts one |
| `--stop-after 660` | Saves and stops after 660 minutes, before the service ends the session |
| `--runs FOLDER` | Puts the runs in a safe folder, such as Google Drive |
| `train.save_every_minutes=5` | How often the run is saved. 5 minutes is the default. |

Start the same command as often as you need. When the run is complete, it only shows the report again.

### What happens when it stops?

| How it stops | What you lose |
|---|---|
| Time limit, Ctrl+C, or a normal shutdown | Nothing. The current step is finished and saved. |
| The machine disappears without warning | At most the last 5 minutes |
| The newest saved file is damaged | A few more minutes. The run uses the saved file before it. |

On the same computer, a run that was stopped ends with exactly the same weights as one that was not. On another kind of computer, tiny differences are normal.

### Three habits

1. Keep runs outside the cloud computer's own disk. That disk is deleted.
2. Try a new run for 10 minutes first. Stop it, continue it, and check that it goes on.
3. Do not change the project's code in the middle of a run.
