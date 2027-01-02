# How to Use This Course

## Where should I start?

| You are | Start here | You can skip | Go to |
|---|---|---|---|
| **A beginner.** You know Python, but no deep learning and no 3D. | Chapter 00, then all chapters in order | Nothing. If the math feels rusty, read the math refresher first. | Milestone M2 in chapter 07 |
| **A practitioner.** You train models, but 3D or flow matching is new. | Chapter 00, then chapter 02 | Chapter 01, and what you know of chapter 05 | Chapter 11, then fine-tuning in chapter 21 |
| **A builder or researcher.** You want a clean model to change and measure. | Chapter 00, then chapter 07. `flow3d speedrun` shows the whole system in about 10 minutes | Chapters whose quiz you pass at first try | Chapters 08, 18, 20 and 23 |
| **A 3D artist or game developer who codes.** You want files for your own tools. | Chapter 00, then chapters 02 and 03 | Chapter 01, if you only want to use models | Chapters 16, 17 and 21 |
| **A contributor.** You want to fix or add something. | The [contribution guide](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/CONTRIBUTING.md). It explains which file to edit. | Everything that your change does not touch | Your first pull request |

The [roadmap](roadmap.md) shows the whole way.

## Set up once

You need [uv](https://docs.astral.sh/uv/) and `git`.

```bash
git clone https://github.com/truongpx396/flow-3d-latent-from-scratch.git
cd flow-3d-latent-from-scratch
uv sync
uv run flow3d doctor
```

The last command checks your computer, and suggests a track.

No good computer at hand? Use a [free cloud computer](free-cloud.md).

## Three ways to read a chapter

Every chapter exists in three forms. They have the same content, so choose the one you like.

| Form | Good for | How |
|---|---|---|
| Page (`README.md`) | Reading, also on a phone | Open the chapter folder on GitHub, or use the website |
| Notebook (`main.ipynb`) | Running and changing code step by step | Open it in VS Code or Jupyter, or click the Google Colab link on the lesson's page |
| Program (`script.py`) | Running everything at once | `uv run python script.py --config configs/smoke.toml` |

Run notebooks and programs from inside the chapter's folder.

Every notebook has a menu under its title, and a shorter one at its end. They open the next chapter, the exercises or any other chapter in Google Colab or Kaggle.

## A good way to learn from a chapter

1. Read "In one sentence" and look at the picture. Guess how it works.
2. Do the example on paper before you run the code. It takes five minutes, and it is worth more than an hour of reading.
3. Run each cell. Before you run it, say what you expect.
4. Change one number and run it again. Broken results teach you the most.
5. Do the quiz without looking back.
6. Do the exercises. They are where the learning happens. Use `exercises.py` in your editor, or `exercises.ipynb` as a notebook. Both have the same tasks and checks.
7. After chapters 01, 03, 07, 11, 15, 16 and 18, repair a broken model in a [debugging lab](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/labs/README.md).

A chapter takes about three hours on a laptop, and about five if you also do the full-size runs. Chapter 00 is the shortest, and chapters 16 and 17 are longer. The [roadmap](roadmap.md#time-for-each-chapter) lists the time for each one. Two short evenings are better than one long night.

## Exercises

Each chapter has a file `exercises.py` with gaps to fill. Check your answers with:

```bash
uv run python chapters/ch01_training_loop/exercises.py
```

Stuck for ten minutes? Read the hint below the task. Look at `solutions.py` last. Solving it with a hint counts.

The [ten good habits](patterns.md) show how to work on models without losing days.

## When something goes wrong

1. Read the last line of the message first. Our own messages say what is wrong and what to do.
2. Run `uv run flow3d doctor`. It finds most setup problems.
3. Does your shape look wrong? Find a picture like yours in the [failure gallery](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/gallery/README.md).
4. Read "Pitfalls" in the chapter, and then the page [Troubleshooting](troubleshooting.md).
5. Look an unknown word up in the [glossary](glossary.md).
6. Check your result against "Expected output" on the chapter's page. Small differences are normal.

## Ask for help

Open an [issue](https://github.com/truongpx396/flow-3d-latent-from-scratch/issues) on GitHub. "I do not understand this sentence" is a good issue. It means that the sentence must become better.

Please include:

- the chapter, and the step where you got stuck
- what you expected, and what happened
- the full message, and the output of `uv run flow3d doctor`

Read the message before you post it, and remove private folder names.
