# Contract: Chapter Anatomy

`tools/check_chapters.py` checks this layout and names anything missing (FR-011, FR-059).

```text
chapters/chNN_slug/
├── chapter.toml        # facts about the chapter (data-model §1)
├── main.py             # THE ONLY AUTHORED LESSON SOURCE
├── main.ipynb          # generated notebook
├── README.md           # generated page
├── script.py           # generated script: python script.py --config configs/smoke.toml
├── quiz.toml           # 5 questions with explanations
├── configs/            # smoke.toml; also full.toml if the chapter trains a model
├── exercises.py        # tasks with folded hints
├── exercises.ipynb     # generated notebook of the same tasks
├── solutions.py        # worked answers
├── tests/              # reference, equivalence, overfit, smoke
├── expected/           # outputs.md, images, and train_log.jsonl for full runs
└── bonus/              # optional pages that no lesson needs (CONTRIBUTING.md)
```

## Sections of `main.py`, in order

1. **In one sentence** (≤ 30 words) and an **everyday analogy** (≤ 3 sentences)
2. **What you will build**: a picture, and which pipeline piece changes
3. **At a glance**: goals, needs, reading time, compute time, cost, memory, disk, tracks
4. **Concepts**, each as: intuition and picture → tiny example by hand → simple code → reference test → faster version → measurement
5. **Before and after**: the same objects with the old and new pipeline piece
6. **Pitfalls**: at least 3 rows of symptom, cause, fix, with gallery links
7. **Going bigger**: what changes at 10× and 100×
8. **Recap**: exactly 5 one-sentence points
9. **Quiz**, then **Exercises**: at least one warm-up and one core
10. **Further reading**: at least 3 links to `docs/resources.md`

"Before and after" may be skipped only if `chapter.toml` says the chapter changes no pipeline piece.

## Cell tags

| Tag | Meaning |
|---|---|
| `script` | Goes into `script.py` |
| `export=flow3d/<path>.py` | Goes into the shared library, owned by this chapter |
| `gpu` | Skipped without an NVIDIA GPU; the text shows the saved result instead |
| `long` | Skipped in smoke runs |

## Style limits (automatic)

| Rule | Limit |
|---|---|
| Sentence length | average ≤ 20 words, longest ≤ 35 |
| Text before code | every code cell |
| Code cell | ≤ 40 lines, ≤ 100 characters per line |
| Functions | one-line description |
| New terms | bold at first use and in the glossary |
| Abbreviations | spelled out at first use |
| Expected output | after every runnable step that prints or shows something |
| Banned words | "simply", "obviously", "trivially", "just" before an instruction |

Checked by a person: tone, the hand-worked example, whether each formula's symbols are all named, tensor shapes where they change, and whether pictures read well without color.

## Full runs

A run with `configs/full.toml` must be started through `flow3d train` or another `flow3d` command, never through its own loop. So it gets saving, `--continue` and `--stop-after` for free (FR-027).

## Ownership

- Each library file belongs to exactly one chapter. Later chapters add files and never edit earlier ones.
- A chapter may import only from itself, earlier chapters, `flow3d/core` and `flow3d/simple`.
- Later behavior is added by registering a new stage, or through hooks that do nothing by default.
