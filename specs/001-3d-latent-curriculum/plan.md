# Implementation Plan: Flow-3D-Latent-from-Scratch Learning Curriculum

**Branch**: `main` (feature id `001-3d-latent-curriculum`) | **Date**: 2026-12-24 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `specs/001-3d-latent-curriculum/spec.md`

## Summary

Build 24 chapters, 8 appendices and a small library, `flow3d`. They take a learner from basic Python to an image-to-3D model that they trained themselves.

The project grows around **one pipeline that always runs**. The first release contains a simple version of every stage. Each build chapter then swaps in a better one. Learners see generated 3D shapes in chapter 00.

The capstone is a two-stage sparse model for home furniture. It first generates rough structure, then fine detail. One recipe runs at three sizes: a laptop, one 24 GB GPU, and eight GPUs. The code is plain PyTorch, and everything in the core path allows commercial use.

**Biggest risk:** the one-GPU budget gives far less training than published models had. A trial run starts early, before the chapters that depend on it are written. See [research R8](./research.md#r8-capstone-budget-and-trial).

## Technical Context

**Language/Version**: Python 3.12

**Primary Dependencies**:
- Core: PyTorch (2.16.0 current), numpy, safetensors, trimesh, scikit-image, pillow, tomli-w, jsonschema.
- `geometry` group: point-cloud-utils, libigl, fast-simplification, xatlas, mitsuba.
- `hub` group: huggingface_hub. `demo` group: gradio.
- `gpu` group: gsplat, and optional flexgemm.
- `docs` group: zensical, jupytext. `dev` group: pytest, ruff, jupytext.

**Storage**: files only. TOML settings, `safetensors` checkpoints, sharded data packs, JSONL logs and JSON reports. Large files are on Hugging Face Hub with checksums.

**Testing**: pytest with `smoke`, `gpu`, `multigpu`, `slow` and `net` markers. Each chapter has reference, equivalence, overfit and smoke tests where they apply.

**Target Platform**: Linux, macOS (including Apple Silicon) and Windows for lessons, tests and smoke runs. Linux with an NVIDIA GPU for full runs.

**Project Type**: educational repository with chapters, a Python library, a command-line tool and a docs site.

**Performance Goals**:
- Smoke runs: 5-minute design goal, 10-minute limit. Capstone smoke: under 30 minutes.
- Baseline: 22 hours planned, limit of 24 hours and US$50. Pro: 7.75 hours planned, limit of 8 hours and US$300.
- Photo to asset: under 30 seconds on a 24 GB GPU.

**Constraints**:
- Core dependencies, data and weights must allow commercial use, including indirect dependencies.
- The core path cannot need a compiled 3D package that lacks a plain fallback.
- Bundled samples total at most 20 MB.
- Default capstone reuses only an image encoder and a background remover.

**Scale/Scope**: 24 chapters, 8 appendices, 7 debugging labs, at least 20 failure entries, 4 milestones, 4 tracks. Baseline data has about 4,300 ABO objects plus up to 15,000 from Objaverse (estimate).

No open clarifications remain. Items marked ⚠️ in [research.md](./research.md) are estimates, each with a planned check.

## Constitution Check

*GATE: checked before research and again after design, against constitution v1.0.0.*

| Principle | Before | After | How the design meets it |
|---|---|---|---|
| I. Learner-First Clarity | ✅ | ✅ | [Chapter contract](./contracts/chapter-anatomy.md) fixes the order, limits, quiz and recap. Pilot is chapter 04. |
| II. See It Working | ✅ | ✅ | M1 in chapter 00 was prototyped. `simple` stages ship first. "Before and after" is a required section. |
| III. Honest From-Scratch | ✅ | ✅ | Plain PyTorch, plain sparse operations, two reused parts with replacements. The demo states its limits. |
| IV. Runs Small, Scales Clearly | ✅ | ✅ ⚠️ | One recipe, three sizes. The budget is an estimate until the trial run. |
| V. Test Against a Reference | ✅ | ✅ | Four test kinds, "L"-shape convention tests, and `overfit_first` before full runs |
| VI. Measure, Then Claim | ✅ | ✅ | Targets file has labels and run links. Trial gate and fallback order are set in advance. |
| VII. Simple, Single-Source, Reproducible | ✅ | ✅ | One source per chapter, five small interfaces, pinned environment |
| VIII. Open and Respectful | ⚠️ | ✅ | Chapter 21's conflict is solved by using TripoSG weights in our own code (R11). Restricted tools are listed and avoided (R10). |

**Result: pass.** The ⚠️ under Principle IV is not a violation. The constitution requires the trial run to settle it before chapters 12–15 and 23 are finished.

## Project Structure

### Documentation (this feature)

```text
specs/001-3d-latent-curriculum/
├── spec.md
├── plan.md                      # this file
├── research.md                  # decisions and evidence
├── data-model.md                # records and rules
├── quickstart.md                # how to check that it works
├── contracts/
│   ├── pipeline-stages.md       # stage interfaces and 3D conventions
│   ├── chapter-anatomy.md
│   ├── cli.md
│   ├── config-schema.md
│   ├── artifact-manifest.md
│   └── report-card.schema.json
├── checklists/requirements.md
└── tasks.md                     # made by /speckit-tasks
```

### Source Code (repository root)

```text
README.md                        # contents page: links only to finished chapters
CONTRIBUTING.md  CHANGELOG.md  LEADERBOARD.md  LICENSE
pyproject.toml  uv.lock  zensical.toml

chapters/
├── ch00_first_shapes/           ├── ch12_sparse_voxels/
├── ch01_training_loop/          ├── ch13_sparse_autoencoder/
├── ch02_storing_shapes/         ├── ch14_two_stage/
├── ch03_training_data/          ├── ch15_materials/
├── ch04_flow_matching/  (pilot) ├── ch16_clean_mesh/
├── ch05_transformer/            ├── ch17_splats/
├── ch06_autoencoder/            ├── ch18_evaluation/
├── ch07_latent_generator/       ├── ch19_few_steps/
├── ch08_efficiency/             ├── ch20_scaling/
├── ch09_vecset_autoencoder/     ├── ch21_fine_tuning/
├── ch10_vecset_flow/            ├── ch22_serving/
└── ch11_image_to_3d/            └── ch23_capstone/

labs/                            # lab0_ … lab6_, one or more per part
gallery/                         # entries.toml, scripts/, images/
appendix/                        # A_tensors/ and B_math/; C–H are pages in docs/

flow3d/
├── core/                        # settings, seeds, devices, saving, estimates, metrics, reports, human test (hand-written)
├── simple/                      # first version of every stage (hand-written)
├── cli/                         # commands (hand-written)
├── components.toml              # reused parts and licenses
├── geometry/                    # 02, 03, 16
├── data/                        # 03
├── nn/                          # 05
├── flow/                        # 04
├── train/                       # 01, 08, 20
├── models/                      # dense 06–07, vecset 09–11, sparse 12–15, splats 17
├── eval/                        # 18
├── distill/                     # 19
├── finetune/                    # 21
└── serve/                       # 22

curriculum/tracks.toml
speedrun/configs/                # smoke.toml, baseline.toml, pro.toml
artifacts/manifest.toml
data/cards/  data/samples/
docs/                            # roadmap, how-to-use, decision-guides, patterns, responsible-use,
                                 # targets, glossary, gallery, troubleshooting, hardware-and-cost,
                                 # frontier, resources
dev/LOG.md  dev/trials/          # experiment log and the baseline trial
templates/chapter/
tools/                           # build_chapters, new_chapter, build_gallery, build_contents, maintenance, packs/,
                                 # and check_chapters, which also runs readability and every other check_*.py
tests/                           # core/, pipeline/, tools/
leaderboard/entries/
.github/workflows/               # ci, gpu, docs, maintenance
```

**Structure Decision**: one repository. `chapters/` is the source of truth. It generates most of `flow3d/`, except `core/`, `simple/` and `cli/`. Numbers above show the owning chapters. The layout follows Omni-from-Scratch, and adds `simple/`, `labs/` and `gallery/`.

## Delivery

| Release | Content | Done when |
|---|---|---|
| **R0 Proof** (internal step, not a public release) | Small core, `simple` pipeline, chapter 04 pilot, chapter 00, and only the tools these need | 5 learners have tried the pilot, and the pipeline smoke run passes on 3 systems |
| **R1 MVP** (US1, US2) | Chapters 01–03 and 05–07, labs for parts 0–II, first gallery entries, template and checks | 10 learners finish; M2 works on a laptop |
| **R2 Photo to 3D** (US3) | Chapters 08–11, furniture pack, M3 | M3 measured on one 24 GB GPU, and people pick the right photo at least 60% of the time (SC-017) |
| **R3 Detail and export** (US4, US5) | Chapters 12–17 | **Trial gate passed**; assets open in standard viewers |
| **R4 Pro and capstone** (US6–US8) | Chapters 18–23, frontier appendix | Baseline and pro runs measured; human test done |

US9 (contributing) grows with each release. The template is fixed after the pilot, and the checks are complete by R1.

**Baseline trial (starts in R0, runs beside R1):** a rough script in `dev/trials/` tests stages S1–S5 on the 24 GB GPU. It answers the riskiest question before 6 chapters depend on it. Trial code is thrown away. The numbers and lessons go into `dev/LOG.md`.

**Order inside each chapter:** hand-worked example → tests → code → text → pictures → quiz and exercises → outside reader → measured targets.

## Where Each Requirement Is Met

| Requirements | Met by |
|---|---|
| FR-001 to FR-006 | Chapter files, `tracks.toml`, roadmap, manifest, generated contents page |
| FR-007 to FR-010 | [Pipeline stages](./contracts/pipeline-stages.md), `flow3d milestone` and `flow3d speedrun` |
| FR-011 to FR-023 | [Chapter contract](./contracts/chapter-anatomy.md), labs, gallery, quizzes |
| FR-024 to FR-029 | [Settings](./contracts/config-schema.md), `flow3d/core`, targets file, baseline trial |
| FR-030 to FR-046 | Chapters 01–22 and the frontier appendix, following the Chapter Map |
| FR-047 to FR-052 | R7–R9, `speedrun/configs/`, [report card](./contracts/report-card.schema.json) |
| FR-053 to FR-057 | Docs pages, component list, dataset cards, `CREDITS.csv` |
| FR-058 to FR-062 | Workflows, `tools/`, template, changelog, experiment log, docs pages |
| FR-063 | [`flow3d demo`](./contracts/cli.md), chapter 22, saved 3D results on the website |

**Learner testing:** the constitution asks for at least 10 learners per release. R0 is not a release, so 5 are enough for the pilot. R1 to R4 each need at least 10. A release may be published earlier if it is labelled **preview** and its published chapters are finished. The label is removed once the 10 learners' feedback has been reviewed. Until then, the next release can be worked on but not marked finished.

## Risks

| Risk | Early sign | Response |
|---|---|---|
| Baseline shapes are not recognizable | Trial scores below 60% | Follow the fallback order in R8 |
| Too much work before learners benefit | R0 grows beyond the pilot, chapter 00 and the simple pipeline | Move the extra work to the release that needs it |
| Plain sparse operations are too slow | Shape autoencoder misses its 5 hours in the trial | Offer FlexGEMM as the fast option; keep the plain version for learning |
| Not enough outside readers | No reader booked when a chapter is drafted | Leave it `drafted`; recruit before starting the next chapter |
| License of a tool or dataset changes | Monthly license and link check | Switch to the alternative listed on its card |
| GPU spending grows | Spending passes US$1,000 | Owner decides before any further full run |

## Complexity Tracking

There are no constitution violations. These choices add complexity and are recorded for review.

| Choice | Why it is needed | Simpler option rejected because |
|---|---|---|
| Build tool that generates views and library code | One source per chapter | Hand-kept copies drift apart |
| Stage registry with five interfaces | The pipeline must run from the first release | Fixed imports would need edits in every chapter |
| Two latent designs (VecSet and sparse) | Both are current practice, and learners must choose between them | One design would leave out half of the field |
| Separate trial code | Finds a budget failure before chapters depend on it | Waiting for finished chapters finds it too late |
| Optional `geometry`, `gpu` and `demo` groups | Keeps the laptop install small | One large install fails more often |
