# Quickstart: How to Check That It Works

These checks prove each part of the curriculum from a clean copy. Commands are defined in [contracts/cli.md](./contracts/cli.md). Checks that need a graphics card, a published checkpoint or test people are still open. [dev/LOG.md](../../dev/LOG.md) has the results.

## Setup

You need Python 3.13 or 3.12, `uv`, `git` and about 5 GB of free disk. Checks marked **GPU** need one 24 GB NVIDIA GPU.

```bash
git clone <repo-url> && cd flow-3d-latent-from-scratch
uv sync --group dev
uv run flow3d doctor
```

**Expect:** a list of what was found, a suggested track, and exit code 0.

## Release 1: first win to tiny latent generator

| # | Do this | Expect | Proves |
|---|---|---|---|
| 1 | `uv run flow3d milestone m1` | New 3D shapes you can rotate, in under 10 minutes | US1.1, SC-001 |
| 2 | `uv run flow3d speedrun --size smoke` | Every stage of the capstone runs, then writes a valid report, in under 30 minutes | FR-007, US6.1 |
| 3 | `uv run flow3d data data/samples/broken_chair.glb` | Repairs listed. A hopeless mesh is rejected with a reason. | US1.2 |
| 4 | `uv run pytest chapters/ch04_flow_matching` | The hand-worked numbers and the reference test pass | US1.3 |
| 5 | `uv run flow3d milestone m2` | Rebuilt shapes, new shapes and nearest training shapes side by side, in under 10 minutes | US1.4, US1.5 |
| 6 | `uv run python labs/lab2_generative_core/run.py`, then the same with `--answer` | A visibly broken result and a failed check. The repaired version passes. | US2.3 |
| 7 | Follow chapters 00–07 on a computer that has never run the project | No undocumented step | SC-002, SC-014 |

## Release 2: photo to 3D

| # | Do this | Expect | Proves |
|---|---|---|---|
| 8 | `uv run flow3d bench` **GPU** | One row per technique, and at least 3× total speed | US3.1, SC-010 |
| 9 | `uv run flow3d fetch ch11/image-to-3d` | Size and license shown first, then a verified download | FR-005, FR-055 |
| 10 | `uv run flow3d sample --run <fetched> --image chair.png` | A chair that matches the photo | US3.3 |
| 11 | Run the four-image test on M3 outputs with at least 10 people | At least 60% correct | SC-017 |

## Release 3: detail, materials and export

| # | Do this | Expect | Proves |
|---|---|---|---|
| 12 | `uv run pytest chapters/ch12_sparse_voxels` | Sparse and dense answers match; sparse uses less memory | US4.1 |
| 13 | `uv run flow3d export --run <dir> --format glb --faces 20000` | A valid file within 5% of 20,000 faces | US5.1, US5.2, SC-009 |
| 14 | `uv run flow3d export --run <dir> --format ply` | A splat file that opens in the viewer | US5.3 |

## Release 4: capstone and pro topics

| # | Do this | Expect | Proves |
|---|---|---|---|
| 15 | `uv run flow3d speedrun --size baseline` **GPU** | Finished within 24 hours and US$50, with a report and demo | US6.2, SC-006 |
| 16 | Stop check 15 halfway, then start it again with `--continue` | Continues, repeating at most 15 minutes | US6.4, FR-027 |
| 17 | `uv run flow3d speedrun --size pro` on an 8-GPU machine | Within 8 hours and US$300, with materials and better scores | US6.3 |
| 18 | `uv run flow3d eval --run <fast> --compare <original>` | At least 5× faster generation, with the quality change shown | US7.3, SC-011 |
| 19 | Run the four-image test on baseline capstone outputs with at least 10 people | At least 80% correct | SC-008 |
| 20 | Chapter 21 with the provided sample set **GPU** | Before and after on held-out objects | US8.1 |

## Every change

```bash
uv run python tools/build_chapters.py --check
uv run python tools/check_chapters.py
uv run pytest -m "not gpu"
```

**Expect:** all pass on Linux, macOS and Windows. Now remove a quiz file and run the second command again. It must fail and name the missing file (US9.1).
