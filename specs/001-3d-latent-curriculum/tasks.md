---

description: "Task list for the Flow-3D-Latent-from-Scratch curriculum"
---

# Tasks: Flow-3D-Latent-from-Scratch Learning Curriculum

**Input**: Design documents from `specs/001-3d-latent-curriculum/`

**Prerequisites**: [plan.md](./plan.md), [spec.md](./spec.md), [research.md](./research.md), [data-model.md](./data-model.md), [contracts/](./contracts/), [quickstart.md](./quickstart.md), and the [constitution](../../.specify/memory/constitution.md)

**Tests**: included, because the spec (FR-011, FR-058) and Principle V require them. In every chapter, tests are written before code and must fail first.

**Organization**: one phase per user story, in the order the work can really be done. Story 6 (the capstone, P2) comes after Stories 7 and 8 (P3), because it needs their report, demo and multi-GPU code. Its riskiest part, the budget trial, is moved forward to Phase 5.

## How to read a task

`- [ ] ID [P] [Story] What to do, with file paths (after: tasks that must be done first)`

- **[P]**: can run beside other open tasks once its "after" tasks are done. For a chapter, the mark is on its first task. The rest of that chapter follows in order.
- **[Story]**: the user story it belongs to (US1–US9). Setup, foundation and final tasks have none.
- **[GPU]**: needs one 24 GB NVIDIA GPU on Linux, unless the task says otherwise.
- **[Owner]**: needs the project owner, because it involves money, accounts or people.
- **`DM §n`**: section n of [data-model.md](./data-model.md), followed by the exact `Entity.field` names. The rules for those fields are there and are not repeated here.
- Entity names join the words of their heading. For example, `DatasetCard` is "Dataset card" in DM §7.
- `R1`–`R15` are decisions in [research.md](./research.md). FR, SC and US numbers are in [spec.md](./spec.md).

### Rules for every chapter

1. `main.py` is the only lesson source. Library files under `flow3d/` that a chapter "exports" are generated from it and never edited by hand (FR-009, FR-013).
2. Section order, cell tags and style limits follow [chapter-anatomy.md](./contracts/chapter-anatomy.md) (FR-011, FR-012, FR-016 to FR-020).
3. Tests cover the four kinds in R13: reference, equivalence, overfit and smoke, where they apply.
4. Every smoke run needs no GPU and no download. It aims for 5 minutes, with a 10-minute limit (FR-024).
5. A chapter starts alone from artifacts in `artifacts/manifest.toml` (FR-005).
6. A build chapter names the pipeline piece it changes, and shows the same objects before and after (FR-008).
7. The opening has the one-sentence summary, analogy and picture before any formula or code (US2.1).

### Finishing steps for every chapter

"Apply the finishing steps" means all of these. If one fails, the chapter stays `drafted`.

1. Rebuild all views, then pass `python tools/check_chapters.py` and all tests, including the smoke run, on Linux, macOS and Windows.
2. If the chapter has cells tagged `gpu`, pass its GPU tests on the reference GPU.
3. Confirm that every dataset, checkpoint, library and tool it uses states its source and license and allows commercial use, including indirect dependencies (Principle VIII).
4. **[Owner]** Have one person who did not write the chapter follow it from a clean setup, using only the artifacts the chapter lists.
5. Measure every target on the stated hardware, and record it in `docs/targets.toml` as `measured`. Full runs also need a training record and expected ranges.
6. Publish any checkpoint the next chapters need, with its license and hash, in `artifacts/manifest.toml`.
7. Add new terms to `docs/glossary.md`, and add an entry to `CHANGELOG.md`.
8. Set the status, reader and dates in `chapter.toml`, then rebuild the contents page.

## Phase 1: Setup

**Purpose**: an empty but working project.

- [X] T001 Create `pyproject.toml` (Python 3.12; core, `geometry`, `hub`, `demo`, `gpu`, `docs` and `dev` groups from plan.md; pytest markers `smoke`, `gpu`, `multigpu`, `slow`, `net`) and lock it in `uv.lock`
- [X] T002 Create the folder layout from plan.md with an empty `flow3d/__init__.py`, plus `.gitignore` covering `runs/`, downloads and caches (after T001)
- [X] T003 [P] Add Apache-2.0 for code in `LICENSE`, CC BY 4.0 for text in `LICENSE-TEXT`, and credit to Omni-from-Scratch for adapted tools in `NOTICE`
- [X] T004 [P] Create `README.md` with the honest promise from the spec and a generated contents block, plus empty `CHANGELOG.md` and `dev/LOG.md` with their entry formats (FR-061)
- [X] T005 Create `.github/workflows/ci.yml`: format check, chapter checks, tests and smoke runs on Linux, macOS and Windows, with a 20-minute limit per chapter. Give the capstone smoke size its own job with a 60-minute limit (FR-058, R13) (after T002)

---

## Phase 2: Foundation (blocks all stories)

**Purpose**: a small core, a simple version of every pipeline stage, and only the tools the pilot needs. Do not build more here (R2 guard).

### Core

- [X] T006 [P] Write failing tests in `tests/core/test_conventions.py`: the lopsided "L" shape must survive every conversion with the right axes, scale and face direction ([pipeline-stages.md](./contracts/pipeline-stages.md)) (after T002)
- [X] T007 Implement axes, unit scale, grid indexing and file-boundary conversion in `flow3d/core/conventions.py` (after T006)
- [X] T008 Implement the `Latent` and `Field` data types and the five-stage registry (`ShapeSource`, `Autoencoder`, `Generator`, `Decoder`, `Reporter`) in `flow3d/core/stages.py` (after T007)
- [X] T009 [P] Implement typed settings with every rule in [config-schema.md](./contracts/config-schema.md) in `flow3d/core/settings.py`, with tests for unknown names and wrong types in `tests/core/test_settings.py` (after T002)
- [X] T010 [P] Implement fixed seeds and device choice in `flow3d/core/device.py` (after T002)
- [X] T011 Implement run folders, the run states in DM §13, `safetensors` checkpoints, and saving and resuming with at most 15 minutes lost, in `flow3d/core/runs.py`. Test an interrupted run in `tests/core/test_runs.py` (FR-026, FR-027) (after T009, T010)
- [X] T012 [P] Implement time, memory, disk and cost estimates with a stop-or-continue question in `flow3d/core/estimate.py` (FR-025) (after T009)
- [X] T013 [P] Implement overlap, F-score, Chamfer distance and nearest-training-shape search in `flow3d/core/metrics.py`, tested on spheres with known answers in `tests/core/test_metrics.py` (after T007)
- [X] T014 Implement report writing and checking against `contracts/report-card.schema.json`, plus an image sheet, in `flow3d/core/report.py`. Ship a copy of the schema in `flow3d/core/`, with a test that both copies match (after T011, T013)

### Simple pipeline (FR-007)

- [X] T015 Write the shared stage checks in `tests/pipeline/test_stages.py`: shapes, conventions, saving, loading and a repeatable seed. Every later stage is added to this test (after T008)
- [X] T016 [P] Implement formula shapes with exact distances (sphere, box, cylinder, ring) in `flow3d/simple/shapes.py` (after T015)
- [X] T017 [P] Implement the block-averaging autoencoder in `flow3d/simple/autoencoder.py` (after T015)
- [X] T018 [P] Implement the 16³ grid model that predicts the clean shape (R4) in `flow3d/simple/generator.py`, with an overfit-one-batch test in `tests/pipeline/test_simple_generator.py` (after T015)
- [X] T019 [P] Implement marching-cubes export with `scikit-image` in `flow3d/simple/decoder.py` (after T015)
- [X] T020 [P] Implement the loss-and-pictures reporter, with the nearest training shape beside each sample, in `flow3d/simple/reporter.py` (after T014, T015)

### Commands

- [X] T021 Implement the `flow3d` entry point, shared options and exit codes from [cli.md](./contracts/cli.md) in `flow3d/cli/main.py`, tested in `tests/core/test_cli.py` (after T009, T011, T012)
- [X] T022 [P] Implement `flow3d doctor`, which checks the machine and suggests a track, in `flow3d/cli/doctor.py` (after T021)
- [X] T023 [P] Implement `flow3d train` and `flow3d sample` in `flow3d/cli/train.py` and `flow3d/cli/sample.py` (after T016, T017, T018, T021)
- [X] T024 [P] Implement `flow3d view` as an offline page using `model-viewer`, with still images as a fallback, in `flow3d/cli/view.py` (FR-015) (after T019, T021)
- [X] T025 Implement `flow3d speedrun --size smoke` with skip-finished-stages and `--resume` in `flow3d/cli/speedrun.py`, using `speedrun/configs/smoke.toml` (FR-007) (after T019, T020, T023)

### Tools the pilot needs

- [X] T026 [P] Adapt the builder from [Omni-from-Scratch](https://github.com/truongpx396/Omni-from-scratch/tree/main/tools) in `tools/build_chapters.py`: notebook, page, script, library exports and `--check`. Each page shows when it was last verified (FR-061). Tested in `tests/tools/test_build.py` (FR-013) (after T002)
- [X] T027 [P] Adapt the sentence, term, banned-word and code-block checks in `tools/readability.py`, tested in `tests/tools/test_readability.py` (FR-016, FR-017, FR-019). Create `docs/glossary.md`, which the term check reads (after T002)
- [X] T028 Implement basic part checks (sections in order, required files, clear messages) in `tools/check_chapters.py`. It also runs `tools/readability.py`, the view check and every later `tools/check_*.py`, so one command covers everything (after T026, T027)
- [X] T029 [P] Write the shared diagram color key with labels that work without color in `docs/diagram-style.md`, and matching drawing helpers in `tools/diagrams.py` (FR-020) (after T002)

**Checkpoint**: `flow3d speedrun --size smoke` runs all five simple stages in CI on all three systems.

---

## Phase 3: User Story 1 - From zero to a first 3D latent generator (P1) 🎯 MVP

**Goal**: chapters 00–07. Learners go from basic Python to a tiny 3D latent generator they trained.

**Independent test**: a person who knows only Python completes chapters 00–07 on a laptop without a GPU, and ends with a model that generates new, viewable shapes.

### Pilot first: chapters 04 and 00

- [X] T030 [P] [US1] Chapter 04, example and tests: create `chapters/ch04_flow_matching/` and write the hand-worked example and failing tests in `chapters/ch04_flow_matching/tests/`: three noise-to-data steps with small whole numbers, matching the printed result (US1.3); the velocity target against known values; Euler and Heun sampling against an exact solution; overfit one tiny 2D batch (after T026, T027, T028, T029)
- [X] T031 [US1] Chapter 04, code: write the code cells in `chapters/ch04_flow_matching/main.py` and settings in `chapters/ch04_flow_matching/configs/`. Start in 2D. Export `flow3d/flow/paths.py`, `time_sampling.py`, `sampler.py` and `guidance.py`. Use t=0 for noise, t=1 for data, and velocity = data − noise (after T030)
- [X] T032 [US1] Chapter 04, lesson: write the text, pictures and expected outputs in `chapters/ch04_flow_matching/main.py` and `chapters/ch04_flow_matching/expected/`. Cover paths, the velocity target, steps, time sampling, guidance and the relation to diffusion (FR-018, FR-033). End by applying the same code to one tiny 3D grid (after T031)
- [X] T033 [US1] Chapter 04, practice: write `chapters/ch04_flow_matching/quiz.toml`, `chapters/ch04_flow_matching/exercises.py` and `chapters/ch04_flow_matching/solutions.py`. Five quiz questions, plus warm-up, core and stretch exercises with hints. Include "swap time direction and explain what you see" (after T032)
- [X] T034 [P] [US1] Write the learner feedback form in `dev/feedback/form.md`: clarity rating, time spent, exercises done without the full solution, and "explain it in your own words" questions (SC-002 to SC-005)
- [ ] T035 [US1] **[Owner]** Test chapter 04 with at least 5 learners and record results in `dev/feedback/pilot.md`. Fix the chapter until at least 4 of 5 rate it clear (FR-021) (after T033, T034)
- [X] T036 [P] [US1] Chapter 00, example and tests: create `chapters/ch00_first_shapes/` and write the hand-worked example and failing tests in `chapters/ch00_first_shapes/tests/`: a hand-worked 2×2×2 example of adding noise and predicting the clean shape; generated grids have the right shape and seed; smoke time limit (after T024, T025, T033)
- [X] T037 [US1] Chapter 00, code: write the code cells in `chapters/ch00_first_shapes/main.py` and settings in `chapters/ch00_first_shapes/configs/`. Use `flow3d/core` and `flow3d/simple` only. Provide `flow3d milestone m1` in `flow3d/cli/milestone.py` with its gallery (FR-010) (after T036)
- [X] T038 [US1] Chapter 00, lesson: write the text, pictures and expected outputs in `chapters/ch00_first_shapes/main.py` and `chapters/ch00_first_shapes/expected/`. Setup on three systems, `flow3d doctor`, train, then rotate the shapes. First win within 30 minutes of starting setup, without downloads (US1.1, SC-001) (after T037)
- [X] T039 [US1] Chapter 00, practice: write `chapters/ch00_first_shapes/quiz.toml`, `chapters/ch00_first_shapes/exercises.py` and `chapters/ch00_first_shapes/solutions.py`. Exercises change the shape mix, seed and number of steps (after T038)

### Finish the pilot and fix the standard

- [X] T040 [US1] Complete `tools/check_chapters.py` for chapter facts, enforcing DM §1: `Chapter.id`, `Chapter.title`, `Chapter.part`, `Chapter.story`, `Chapter.goals`, `Chapter.needs_chapters`, `Chapter.needs_artifacts`, `Chapter.makes_artifacts`, `Chapter.changes_stage`, `Chapter.tracks`, `Chapter.reading_minutes`, `Chapter.smoke`, `Chapter.full`, `Chapter.reused_parts`, `Chapter.status`, `Chapter.outside_reader`, `Chapter.gpu_verified`, `Chapter.last_verified`. Also enforce the ownership and import rules in [chapter-anatomy.md](./contracts/chapter-anatomy.md). Test one failure per field in `tests/tools/test_check_chapters.py` (FR-059, SC-012) (after T028, T031)
- [X] T041 [US1] Add targets in `docs/targets.toml`, the generated page `docs/targets.md`, and checks in `tools/check_targets.py` for DM §3: `Target.id`, `Target.owner`, `Target.source`, `Target.low`, `Target.high`, `Target.unit`, `Target.label`, `Target.run`, `Target.hardware`, `Target.date`. A chapter with an estimate cannot be finished (FR-028, SC-014) (after T040)
- [X] T042 [P] [US1] Create the four tracks in `curriculum/tracks.toml` and check them in `tools/check_tracks.py` against DM §2: `Track.id`, `Track.hardware`, `Track.audience`, `Track.study_hours`, `Track.capstone_size` (FR-002) (after T040)
- [X] T043 [P] [US1] Generate the contents block in `README.md` from chapter status, with links only for finished chapters and "planned" for the rest, in `tools/build_contents.py`. Show a "preview" label on the contents page and website while a release has one (FR-001, FR-006, SC-015) (after T004, T040)
- [X] T044 [P] [US1] Create `flow3d/components.toml`, empty until chapter 11, and its check in `tools/check_components.py`, enforcing DM §12: `Component.id`, `Component.name`, `Component.revision`, `Component.url`, `Component.license`, `Component.commercial_use`, `Component.scope`, `Component.replacement`, `Component.notes`. Add an indirect-dependency license check in `tools/check_licenses.py` that rejects everything R5 and R10 reject, starting with the core and `geometry` packages (FR-055, SC-016) (after T040)
- [ ] T045 [US1] Chapter 04, finish: apply the finishing steps to `chapters/ch04_flow_matching/chapter.toml`. The pilot learners count as outside readers (after T033, T035, T041, T043, T044)
- [ ] T046 [US1] Create the chapter template from the finished pilot in `templates/chapter/`, and the generator in `tools/new_chapter.py` (FR-060). The template `chapter.toml` holds every field in DM §1 (after T045)
- [ ] T047 [US1] Chapter 00, finish: apply the finishing steps to `chapters/ch00_first_shapes/chapter.toml`. Also time it on a typical 16 GB laptop, slower than the prototype machine (R4) (after T039, T041, T043, T044)

### Shared pieces and the remaining chapters

- [X] T048 [P] [US1] Implement `flow3d fetch` in `flow3d/cli/fetch.py`: show size, source and license first, verify hashes, resume partial downloads, and enforce every rule in [artifact-manifest.md](./contracts/artifact-manifest.md) on `artifacts/manifest.toml`. Tests go in `tests/core/test_fetch.py` (FR-005, FR-055) (after T021)
- [ ] T049 [P] [US1] **[Owner]** Create the Hugging Face organization and record the chosen address in `artifacts/README.md`
- [X] T050 [P] [US1] Write the tensor primer in `appendix/A_tensors/main.py` (after T046)
- [X] T051 [P] [US1] Write the math refresher in `appendix/B_math/main.py`: vectors, chance, averages, slopes, each with worked numbers (FR-030) (after T046)
- [X] T052 [P] [US1] Chapter 01, example and tests: create `chapters/ch01_training_loop/` and write the hand-worked example and failing tests in `chapters/ch01_training_loop/tests/`: one hand-computed gradient and update; our loop against a plain PyTorch loop; overfit one batch (after T046, T047)
- [X] T053 [US1] Chapter 01, code: write the code cells in `chapters/ch01_training_loop/main.py` and settings in `chapters/ch01_training_loop/configs/`. Export `flow3d/train/loop.py`, which uses the shared run folder, logging and resume (after T052)
- [X] T054 [US1] Chapter 01, lesson: write the text, pictures and expected outputs in `chapters/ch01_training_loop/main.py` and `chapters/ch01_training_loop/expected/`. Tensors, automatic differentiation and the training loop in plain language, and "overfit one example first" (FR-030) (after T053)
- [X] T055 [US1] Chapter 01, practice: write `chapters/ch01_training_loop/quiz.toml`, `chapters/ch01_training_loop/exercises.py` and `chapters/ch01_training_loop/solutions.py`. Include one exercise that finds a wrong learning rate from its loss picture (after T054)
- [ ] T056 [US1] Chapter 01, finish: apply the finishing steps to `chapters/ch01_training_loop/chapter.toml` (after T055)
- [X] T057 [P] [US1] Chapter 02, example and tests: create `chapters/ch02_storing_shapes/` and write the hand-worked example and failing tests in `chapters/ch02_storing_shapes/tests/`: a hand-worked distance from a point to a triangle; sphere and box distances against exact values; inside/outside against `libigl`; marching cubes against `scikit-image`; the "L" shape through every conversion (after T046, T047)
- [X] T058 [US1] Chapter 02, code: write the code cells in `chapters/ch02_storing_shapes/main.py` and settings in `chapters/ch02_storing_shapes/configs/`. Export `flow3d/geometry/distance.py`, `inside.py`, `voxels.py`, `points.py`, `marching_cubes.py` and `render.py` (a tiny CPU renderer). Compiled tools stay optional (R10) (after T057)
- [X] T059 [US1] Chapter 02, lesson: write the text, pictures and expected outputs in `chapters/ch02_storing_shapes/main.py` and `chapters/ch02_storing_shapes/expected/`. Meshes, points, voxels, distance fields and splats, conversions, axes, and a strengths-and-limits table (FR-031). Splats are shown here and built in chapter 17 (after T058)
- [X] T060 [US1] Chapter 02, practice: write `chapters/ch02_storing_shapes/quiz.toml`, `chapters/ch02_storing_shapes/exercises.py` and `chapters/ch02_storing_shapes/solutions.py`. Include one exercise that spots a mirrored shape (after T059)
- [ ] T061 [US1] Chapter 02, finish: apply the finishing steps to `chapters/ch02_storing_shapes/chapter.toml` (after T060)
- [X] T062 [P] [US1] Confirm Mitsuba 3 CPU mode installs without extra system packages on all three systems, using `.github/workflows/install-check.yml`. Record the result in `dev/LOG.md` (R10) (after T005)
- [X] T063 [P] [US1] Build at most 20 MB of openly licensed or formula-made samples in `data/samples/`, including `broken_chair.glb` and one hopeless mesh, listed in `data/samples/README.md` (after T058)
- [X] T064 [P] [US1] Chapter 03, example and tests: create `chapters/ch03_training_data/` and write the hand-worked example and failing tests in `chapters/ch03_training_data/tests/`: sampling area checked by hand on one triangle; repair of known holes; sampled points lie on the surface; near-duplicates stay in one split (after T058, T062, T063)
- [X] T065 [US1] Chapter 03, code: write the code cells in `chapters/ch03_training_data/main.py` and settings in `chapters/ch03_training_data/configs/`. Export `flow3d/data/clean.py`, `sample.py`, `render_views.py` (Mitsuba, with the chapter 02 renderer as fallback), `split.py`, `mesh_folder.py` and `pack.py`, plus `flow3d data` in `flow3d/cli/data.py`. Pack records follow DM §8: `ShapeExample.surface_points`, `ShapeExample.surface_normals`, `ShapeExample.sharp_points`, `ShapeExample.query_points`, `ShapeExample.query_distance`, `ShapeExample.cells`, `ShapeExample.cell_distance`, `ShapeExample.cell_materials`, `ShapeExample.views`, `ShapeExample.quality`. Always report the reason for a rejection (after T064)
- [X] T066 [US1] Chapter 03, lesson: write the text, pictures and expected outputs in `chapters/ch03_training_data/main.py` and `chapters/ch03_training_data/expected/`. Cover every step in FR-032, including licenses and per-object credits. Show US1.2 on the broken chair (after T065)
- [X] T067 [US1] Chapter 03, practice: write `chapters/ch03_training_data/quiz.toml`, `chapters/ch03_training_data/exercises.py` and `chapters/ch03_training_data/solutions.py`. Include one exercise that writes a dataset card for the sample folder (after T066)
- [ ] T068 [US1] Chapter 03, finish: apply the finishing steps to `chapters/ch03_training_data/chapter.toml` (after T067)
- [X] T069 [P] [US1] Define dataset cards and check them in `tools/check_data.py`, starting with `data/cards/formula-shapes.md`. Enforce DM §7: `DatasetCard.id`, `DatasetCard.source_url`, `DatasetCard.revision`, `DatasetCard.license`, `DatasetCard.object_licenses`, `DatasetCard.commercial_use`, `DatasetCard.objects`, `DatasetCard.bytes`, `DatasetCard.categories`, `DatasetCard.filters`, `DatasetCard.split_rule`, `DatasetCard.known_problems`, `DatasetCard.alternative`, `DatasetCard.sample`, and the DM §7 object-credit columns in `CREDITS.csv` (after T065)
- [X] T070 [P] [US1] Chapter 05, example and tests: create `chapters/ch05_transformer/` and write the hand-worked example and failing tests in `chapters/ch05_transformer/tests/`: attention on three tokens by hand; our attention against PyTorch's; permutation test with and without positions; overfit one batch (after T031, T053)
- [X] T071 [US1] Chapter 05, code: write the code cells in `chapters/ch05_transformer/main.py` and settings in `chapters/ch05_transformer/configs/`. Export `flow3d/nn/attention.py`, `positions.py`, `conditioning.py` and `dit.py`, with a slot for cross-attention (after T070)
- [X] T072 [US1] Chapter 05, lesson: write the text, pictures and expected outputs in `chapters/ch05_transformer/main.py` and `chapters/ch05_transformer/expected/`. Attention, positions, time and class inputs, the diffusion transformer, and when tokens should not carry positions (FR-034). Compare predicting velocity with predicting the clean shape, and middle-weighted with uniform time (R4, R7) (after T071)
- [X] T073 [US1] Chapter 05, practice: write `chapters/ch05_transformer/quiz.toml`, `chapters/ch05_transformer/exercises.py` and `chapters/ch05_transformer/solutions.py`. Include one exercise that removes positions and explains the result (after T072)
- [ ] T074 [US1] Chapter 05, finish: apply the finishing steps to `chapters/ch05_transformer/chapter.toml` (after T073)
- [X] T075 [P] [US1] Chapter 06, example and tests: create `chapters/ch06_autoencoder/` and write the hand-worked example and failing tests in `chapters/ch06_autoencoder/tests/`: a hand-worked squeeze from 4 numbers to 1; held-out overlap above a set floor; latent normalization returns the input; overfit one shape (after T053, T058)
- [X] T076 [US1] Chapter 06, code: write the code cells in `chapters/ch06_autoencoder/main.py` and settings in `chapters/ch06_autoencoder/configs/`. Export `flow3d/models/dense_autoencoder.py`, the 32³ patch-based design from R4, and register it as `dense` (after T075)
- [X] T077 [US1] Chapter 06, lesson: write the text, pictures and expected outputs in `chapters/ch06_autoencoder/main.py` and `chapters/ch06_autoencoder/expected/`. Compression, regularization, reconstruction versus easy generation, and latent normalization (FR-035). Show original and rebuilt shapes side by side with scores (US1.4) (after T076)
- [X] T078 [US1] Chapter 06, practice: write `chapters/ch06_autoencoder/quiz.toml`, `chapters/ch06_autoencoder/exercises.py` and `chapters/ch06_autoencoder/solutions.py`. Include one exercise that changes the latent size and plots the trade-off (after T077)
- [ ] T079 [US1] Chapter 06, finish: apply the finishing steps to `chapters/ch06_autoencoder/chapter.toml` (after T078)
- [X] T080 [P] [US1] Chapter 07, example and tests: create `chapters/ch07_latent_generator/` and write the hand-worked example and failing tests in `chapters/ch07_latent_generator/tests/`: one flow step on a two-number latent by hand; swapping `simple` for `dense` stages needs only settings; sampling is repeatable; overfit one latent (after T048, T065, T071, T076)
- [X] T081 [US1] Chapter 07, code: write the code cells in `chapters/ch07_latent_generator/main.py` and settings in `chapters/ch07_latent_generator/configs/`. Export `flow3d/models/dense_flow.py` (64 tokens), register it as `dense_flow`, and add `flow3d milestone m2` with its gallery (after T080)
- [X] T082 [US1] Chapter 07, lesson: write the text, pictures and expected outputs in `chapters/ch07_latent_generator/main.py` and `chapters/ch07_latent_generator/expected/`. Join autoencoder, flow model and mesh output. Explain why latent space helps, and show nearest training shapes (US1.5) (after T081)
- [X] T083 [US1] Chapter 07, practice: write `chapters/ch07_latent_generator/quiz.toml`, `chapters/ch07_latent_generator/exercises.py` and `chapters/ch07_latent_generator/solutions.py`. Include one exercise that uses the wrong latent scale and repairs it (after T082)
- [ ] T084 [US1] Chapter 07, finish: apply the finishing steps to `chapters/ch07_latent_generator/chapter.toml`. Also time M2 on a typical 16 GB laptop (R4) (after T083)
- [X] T085 [P] [US1] Write the one-page `docs/roadmap.md` (parts, gains, hours, hardware, milestones) and `docs/how-to-use.md` (where each persona starts, how to get help) (FR-003, FR-004) (after T042)
- [X] T086 [P] [US1] Set up the website in `zensical.toml` and `.github/workflows/docs.yml`, with chapter pages and rotating saved 3D results (FR-063) (after T043, T047)
- [ ] T087 [US1] Run quickstart checks 1–5 and 7 from a computer that has never run the project, and record results in `dev/LOG.md` (after T045, T047, T056, T061, T068, T069, T074, T079, T084, T085, T086)

**Checkpoint**: chapters 00–07 work alone on a laptop, and M1 and M2 run with one command each.

---

## Phase 4: User Story 2 - Understand, get unstuck and prove it (P1)

**Goal**: labs, a failure gallery and help pages, so learners can fix problems alone. Quizzes and exercises are written inside each chapter. This phase can start once chapter 04 is drafted.

**Independent test**: a learner gets one finished chapter and a broken model, then names the cause and fixes it using only the curriculum.

- [X] T088 [P] [US2] Implement lab loading and checks in `labs/common.py` and `tests/tools/test_labs.py`. Every lab check must fail before the fix and pass after it. Enforce DM §10: `DebuggingLab.part`, `DebuggingLab.fault`, `DebuggingLab.symptom`, `DebuggingLab.steps`, `DebuggingLab.check` (FR-023) (after T031)
- [X] T089 [P] [US2] Build the gallery tool in `tools/build_gallery.py` and `gallery/entries.toml`. Each picture is made by its own script in `gallery/scripts/`. Enforce DM §11: `FailureEntry.id`, `FailureEntry.title`, `FailureEntry.image`, `FailureEntry.script`, `FailureEntry.cause`, `FailureEntry.check`, `FailureEntry.fix`, `FailureEntry.chapters` (FR-022) (after T024)
- [X] T090 [P] [US2] Add quiz and exercise checks to `tools/check_practice.py`, enforcing DM §9: `Exercise.id`, `Exercise.level`, `Exercise.hint`, `Exercise.solution`, `Exercise.check`, `QuizQuestion.question`, `QuizQuestion.answers`, `QuizQuestion.correct`, `QuizQuestion.why`, `QuizQuestion.section`. Show quizzes with folded answers in the generated page (US2.4, US2.5) (after T040)
- [X] T091 [P] [US2] Create `labs/lab0_first_win/`: a training loop with one planted fault (learning rate too high) (after T053, T088)
- [X] T092 [P] [US2] Create `labs/lab1_speaking_3d/`: swapped axes when reading a file (after T065, T088)
- [X] T093 [P] [US2] Create `labs/lab2_generative_core/`: a wrong latent scale in the M2 model (US2.3) (after T081, T088)
- [X] T094 [US2] Add the first 8 gallery entries in `gallery/entries.toml` and `gallery/scripts/`: blob, pure noise, mirrored shape, holes, inside-out faces, floating pieces, all samples alike, copied training shape (US2.2) (after T081, T089)
- [X] T095 [P] [US2] Complete `docs/glossary.md` for chapters 00–07, and write `docs/troubleshooting.md`, covering install problems, out-of-memory steps, unstable training and broken scores versus good shapes (FR-062) (after T040)
- [X] T096 [P] [US2] Write the ten habits in `docs/patterns.md`, each linked to a line of code that shows it (FR-053). Mark habits whose chapter is not finished as planned (after T081)
- [ ] T097 [US2] Run quickstart check 6, and test one lab with at least 3 learners. Record results in `dev/feedback/r1.md` (after T093, T094)
- [ ] T098 [US2] **[Owner]** Publish release 1 as a labelled preview, and record the date in `CHANGELOG.md` (after T003, T022, T049, T050, T051, T087, T090, T091, T092, T095, T096, T097)
- [ ] T099 [US2] **[Owner]** Test release 1 with at least 10 learners, record SC-001 to SC-005 in `dev/feedback/r1.md`, review the feedback, then remove the preview label (after T098)

**Checkpoint**: release 1 (MVP) is public. Release 2 work can start before the 10 learners finish, but release 2 cannot be marked finished until their feedback is reviewed.

---

## Phase 5: Capstone budget trial (User Story 6, risk first)

**Goal**: find out early whether one 24 GB GPU can make recognizable furniture (FR-029, R8). It may start right after Phase 2 and runs beside Phases 3 and 4. Trial code in `dev/trials/` is throwaway, except the human test.

**Independent test**: a small group picks the right photo at least 60% of the time, with wrong choices from the same furniture group.

- [X] T100 [P] [US6] Build the human-test page in `flow3d/core/human_test.py`: one render, four photos, wrong choices from the same furniture group with a fixed seed, results as a range (R12). Tests go in `tests/core/test_human_test.py` (after T002)
- [X] T101 [P] [US6] Prepare a rough ABO furniture set in `dev/trials/data.py`: 7 groups from R6, held-out objects, distance bands at 256³, views and masks (after T007, T013)
- [X] T102 [US6] Measure real active-cell counts per object at 256³ and 128³ with `dev/trials/tokens.py`, and correct the token estimates in `specs/001-3d-latent-curriculum/research.md` (R7) (after T101)
- [X] T103 [US6] Write rough structure and shape autoencoders in `dev/trials/autoencoders.py`, each passing an overfit-one-shape check. Set a reconstruction target for both (after T102)
- [X] T104 [US6] Write rough structure and detail flow models with saved DINOv2-small features in `dev/trials/flows.py`, each passing an overfit-one-batch check (after T103)
- [ ] T105 [US6] **[Owner]** Choose a GPU provider, approve a spending limit for the trial, and record both in `dev/LOG.md` (after T104)
- [ ] T106 [US6] **[GPU]** Run stages S1–S5 within the R8 hours. Train each flow model only after its autoencoder meets its target. Log time, memory, cost, samples seen and pictures in `dev/LOG.md` (after T105)
- [ ] T107 [US6] **[Owner]** Run the small human test on trial outputs with `flow3d/core/human_test.py`, and record pass or miss against 60% in `dev/LOG.md` (after T100, T106)
- [ ] T108 [US6] If the trial misses, apply the R8 steps one at a time, repeating the run and test after each. Update FR-029 and SC-006 in `specs/001-3d-latent-curriculum/spec.md`, and amend `.specify/memory/constitution.md` with the owner's approval before using the 48-hour step. If all steps fail, stop and ask the owner (after T107)
- [ ] T109 [US6] Record the gate decision and the settings to carry forward in `dev/LOG.md`, and save the first real numbers in `docs/targets.toml` (after T041, T108)

**Gate**: chapters 12–15 and 23 may be drafted before this passes, but cannot be finished.

---

## Phase 6: User Story 3 - Turn a photo into a 3D shape, efficiently (P2)

**Goal**: chapters 08–11, the furniture data pack and milestone M3.

**Independent test**: from provided data and checkpoints, without Story 1, a learner trains M3 on one 24 GB GPU and generates shapes from unseen images.

### Data and reused parts

- [X] T110 [P] [US3] Add toy furniture made from simple parts in `flow3d/simple/toy_furniture.py`, with no imports from chapter code. All later smoke runs use it, and render its views with `flow3d/data/render_views.py` (R5) (after T016, T065)
- [X] T111 [P] [US3] Write the ABO reader and furniture grouping in `tools/packs/abo.py`, with a card in `data/cards/abo.md` (after T068, T069)
- [X] T112 [P] [US3] Write the Objaverse filter in `tools/packs/objaverse.py`: CC BY or CC0 only, furniture only, and only objects also in TexVerse. Record the usable count, with a card in `data/cards/objaverse-furniture.md` (R5, FR-056) (after T068, T069)
- [ ] T113 [US3] Build the `furniture-baseline` pack with `tools/packs/build_pack.py`: remove duplicates, split, store points, distances and views, write `CREDITS.csv` and `data/cards/furniture-baseline.md`, and record its real size against the 20 GB goal. Distance bands are added after the trial gate, because it may change their detail (after T111, T112)
- [ ] T114 [US3] **[Owner]** Approve the pack's licenses and credits, then publish it and add it to `artifacts/manifest.toml` (after T048, T049, T113)
- [X] T115 [P] [US3] Create `.github/workflows/gpu.yml`, started by hand or weekly, which runs tests marked `gpu` on the reference GPU (R13) (after T005)

### Chapters

- [X] T116 [P] [US3] Chapter 08, example and tests: create `chapters/ch08_efficiency/` and write the hand-worked example and failing tests in `chapters/ch08_efficiency/tests/`: memory of a tiny network added up by hand; accumulated steps equal one large batch; saved features equal live ones; each fast version equals its simple version (after T084)
- [X] T117 [US3] Chapter 08, code: write the code cells in `chapters/ch08_efficiency/main.py` and settings in `chapters/ch08_efficiency/configs/`. Export `flow3d/train/precision.py`, `accumulate.py`, `precompute.py`, `buckets.py`, `optim.py` and `profile.py`, plus `flow3d bench` in `flow3d/cli/bench.py` (after T116)
- [ ] T118 [US3] Chapter 08, full run **[GPU]**: run `flow3d bench` and confirm at least 3 times total speed at equal or better quality (US3.1, SC-010). Save the log and expected ranges in `chapters/ch08_efficiency/expected/` (after T115, T117)
- [X] T119 [US3] Chapter 08, lesson: write the text, pictures and expected outputs in `chapters/ch08_efficiency/main.py` and `chapters/ch08_efficiency/expected/`. Every training technique in FR-042, one at a time, profiling first. Few-step distillation and inference memory are linked to chapters 19 and 22 (after T118)
- [X] T120 [US3] Chapter 08, practice: write `chapters/ch08_efficiency/quiz.toml`, `chapters/ch08_efficiency/exercises.py` and `chapters/ch08_efficiency/solutions.py`. Include one exercise that finds the slowest step from a profile (after T119)
- [X] T121 [US3] Chapter 08, finish: apply the finishing steps to `chapters/ch08_efficiency/chapter.toml` (after T120)
- [X] T122 [P] [US3] Chapter 09, example and tests: create `chapters/ch09_vecset_autoencoder/` and write the hand-worked example and failing tests in `chapters/ch09_vecset_autoencoder/tests/`: cross-attention from 3 points to 2 vectors by hand; output is unchanged when input points are shuffled; distance at any point; overfit one shape (after T071, T110, T117)
- [X] T123 [US3] Chapter 09, code: write the code cells in `chapters/ch09_vecset_autoencoder/main.py` and settings in `chapters/ch09_vecset_autoencoder/configs/`. Export `flow3d/models/vecset_autoencoder.py` and register it as `vecset`, with a choice of latent vector count (after T122)
- [ ] T124 [US3] Chapter 09, full run **[GPU]**: train on `furniture-baseline`, meet the reconstruction target before any generator training, and publish the checkpoint. Save the log and expected ranges in `chapters/ch09_vecset_autoencoder/expected/` (after T114, T115, T123)
- [X] T125 [US3] Chapter 09, lesson: write the text, pictures and expected outputs in `chapters/ch09_vecset_autoencoder/main.py` and `chapters/ch09_vecset_autoencoder/expected/`. Points into vector sets, and reading a shape at any point (FR-036). Show detail against cost for several vector counts (US3.2) (after T124)
- [X] T126 [US3] Chapter 09, practice: write `chapters/ch09_vecset_autoencoder/quiz.toml`, `chapters/ch09_vecset_autoencoder/exercises.py` and `chapters/ch09_vecset_autoencoder/solutions.py`. Include one exercise on sharp-edge sampling (after T125)
- [X] T127 [US3] Chapter 09, finish: apply the finishing steps to `chapters/ch09_vecset_autoencoder/chapter.toml` (after T126)
- [X] T128 [P] [US3] Chapter 10, example and tests: create `chapters/ch10_vecset_flow/` and write the hand-worked example and failing tests in `chapters/ch10_vecset_flow/tests/`: one unordered-token flow step by hand; shuffled tokens give matching output; padding is ignored; overfit one latent (after T123)
- [X] T129 [US3] Chapter 10, code: write the code cells in `chapters/ch10_vecset_flow/main.py` and settings in `chapters/ch10_vecset_flow/configs/`. Export `flow3d/models/vecset_flow.py` and register it as `vecset_flow`, growing from 128 to 512 vectors during training (after T128)
- [ ] T130 [US3] Chapter 10, full run **[GPU]**: train the unconditional furniture model on the chapter 09 latents, and publish the checkpoint. Save the log and expected ranges in `chapters/ch10_vecset_flow/expected/` (after T124, T129)
- [X] T131 [US3] Chapter 10, lesson: write the text, pictures and expected outputs in `chapters/ch10_vecset_flow/main.py` and `chapters/ch10_vecset_flow/expected/`. Flow on unordered tokens and growing token counts (FR-036), with nearest training shapes (after T130)
- [X] T132 [US3] Chapter 10, practice: write `chapters/ch10_vecset_flow/quiz.toml`, `chapters/ch10_vecset_flow/exercises.py` and `chapters/ch10_vecset_flow/solutions.py`. Include one exercise that compares fixed and growing token counts (after T131)
- [X] T133 [US3] Chapter 10, finish: apply the finishing steps to `chapters/ch10_vecset_flow/chapter.toml` (after T132)
- [X] T134 [P] [US3] Chapter 11, example and tests: create `chapters/ch11_image_to_3d/` and write the hand-worked example and failing tests in `chapters/ch11_image_to_3d/tests/`: guidance with small numbers by hand; dropped conditions match the unconditional path; saved features equal live ones; overfit one image and shape pair (after T044, T129)
- [X] T135 [US3] Chapter 11, code: write the code cells in `chapters/ch11_image_to_3d/main.py` and settings in `chapters/ch11_image_to_3d/configs/`. Export `flow3d/nn/image_encoder.py` (`reused:dinov2-small` and `scratch:tiny`), `flow3d/data/background.py` and `flow3d/models/image_guidance.py`. List both reused parts in `flow3d/components.toml`. Smoke uses the tiny encoder, so it needs no download. Add `flow3d milestone m3` (after T134)
- [ ] T136 [US3] Chapter 11, full run **[GPU]**: train M3 with a goal of at most 12 hours, and publish its checkpoint, gallery and report. Save the log and expected ranges in `chapters/ch11_image_to_3d/expected/` (after T130, T135)
- [X] T137 [US3] Chapter 11, lesson: write the text, pictures and expected outputs in `chapters/ch11_image_to_3d/main.py` and `chapters/ch11_image_to_3d/expected/`. Everything in FR-037. Compare guidance strengths (US3.4), state that hidden sides are guesses, and show real photos beside renders (after T136)
- [X] T138 [US3] Chapter 11, practice: write `chapters/ch11_image_to_3d/quiz.toml`, `chapters/ch11_image_to_3d/exercises.py` and `chapters/ch11_image_to_3d/solutions.py`. Include one exercise that breaks background removal (after T137)
- [ ] T139 [US3] **[Owner]** Run the four-image test on M3 outputs with at least 10 people using `flow3d/core/human_test.py`, and record it as SC-017 in `docs/targets.toml` (US3.3) (after T100, T136)
- [X] T140 [US3] Chapter 11, finish: apply the finishing steps to `chapters/ch11_image_to_3d/chapter.toml` (after T138, T139)

### Help and release

- [X] T141 [P] [US3] Create `labs/lab3_photo_to_3d/`: image features normalized the wrong way (after T088, T135)
- [X] T142 [P] [US3] Add 4 gallery entries in `gallery/entries.toml`: ignored image, guidance too strong, background treated as object, flat hidden side (after T094, T135)
- [X] T143 [P] [US3] Write `docs/responsible-use.md`: artists' rights, opt-outs, removal requests, labels on generated assets, and no engineering use (FR-057) (after T113)
- [X] T144 [P] [US3] Write `docs/hardware-and-cost.md` with measured costs so far and out-of-memory steps for each full run (FR-062) (after T136)
- [ ] T145 [US3] Run quickstart checks 8–11 and record results in `dev/LOG.md` (after T121, T139, T140)
- [ ] T146 [US3] **[Owner]** Publish release 2 as a labelled preview, and record the date in `CHANGELOG.md` (after T098, T127, T133, T141, T142, T143, T144, T145)
- [ ] T147 [US3] **[Owner]** Test release 2 with at least 10 learners, review feedback in `dev/feedback/r2.md`, then remove the preview label (after T099, T146)

**Checkpoint**: a learner can turn a furniture photo into a shape with a model they trained.

---

## Phase 7: User Story 4 - Add fine detail and materials with sparse voxels (P2)

**Goal**: chapters 12–15. Finishing them needs the Phase 5 gate.

**Independent test**: from a provided structure checkpoint, a learner trains the detail stage and compares it with M3 on the same objects.

- [X] T148 [P] [US4] Chapter 12, example and tests: create `chapters/ch12_sparse_voxels/` and write the hand-worked example and failing tests in `chapters/ch12_sparse_voxels/tests/`: neighbor lookup on a 4×4 grid by hand; sparse convolution, down, up and attention against dense versions; cells stay sorted without duplicates (after T076, T121)
- [X] T149 [US4] Chapter 12, code: write the code cells in `chapters/ch12_sparse_voxels/main.py` and settings in `chapters/ch12_sparse_voxels/configs/`. Export `flow3d/models/sparse/tensor.py`, `ops.py` and `attention.py` in plain PyTorch. FlexGEMM is an optional faster version with an equivalence test (after T148)
- [X] T150 [US4] Chapter 12, lesson: write the text, pictures and expected outputs in `chapters/ch12_sparse_voxels/main.py` and `chapters/ch12_sparse_voxels/expected/`. Sparse storage and operations, with a measured memory comparison (FR-038, US4.1) (after T149)
- [X] T151 [US4] Chapter 12, practice: write `chapters/ch12_sparse_voxels/quiz.toml`, `chapters/ch12_sparse_voxels/exercises.py` and `chapters/ch12_sparse_voxels/solutions.py`. Include one exercise that predicts memory from surface area (after T150)
- [ ] T152 [US4] Chapter 12, finish: apply the finishing steps to `chapters/ch12_sparse_voxels/chapter.toml` (after T109, T151)
- [ ] T153 [US4] Add distance bands, and color, roughness and metalness on the same cells, to the furniture pack with `tools/packs/add_bands.py`: 256³ for baseline, or the detail the trial chose, and 512³ for pro. **[Owner]** Approve and publish it as a new version in `artifacts/manifest.toml` (after T109, T114)
- [X] T154 [P] [US4] Chapter 13, example and tests: create `chapters/ch13_sparse_autoencoder/` and write the hand-worked example and failing tests in `chapters/ch13_sparse_autoencoder/tests/`: encode and decode one tiny cell block by hand; active cells match the input; band distances against exact spheres; overfit one shape (after T149)
- [X] T155 [US4] Chapter 13, code: write the code cells in `chapters/ch13_sparse_autoencoder/main.py` and settings in `chapters/ch13_sparse_autoencoder/configs/`. Export `flow3d/models/sparse/shape_autoencoder.py` and register it as `sparse`. Add a small `dual_grid.py` for thin and open shapes (after T154)
- [ ] T156 [US4] Chapter 13, full run **[GPU]**: train at the detail set by the trial, meet an F-score of at least 0.95 at 2% on unseen objects (SC-007), and publish the checkpoint. Save the log and expected ranges in `chapters/ch13_sparse_autoencoder/expected/` (after T115, T153, T155)
- [X] T157 [US4] Chapter 13, lesson: write the text, pictures and expected outputs in `chapters/ch13_sparse_autoencoder/main.py` and `chapters/ch13_sparse_autoencoder/expected/`. Narrow bands, pruning, and why open surfaces are hard. Compare distance fields with the dual grid (FR-038) (after T156)
- [X] T158 [US4] Chapter 13, practice: write `chapters/ch13_sparse_autoencoder/quiz.toml`, `chapters/ch13_sparse_autoencoder/exercises.py` and `chapters/ch13_sparse_autoencoder/solutions.py`. Include one exercise on a thin sheet (after T157)
- [ ] T159 [US4] Chapter 13, finish: apply the finishing steps to `chapters/ch13_sparse_autoencoder/chapter.toml` (after T158)
- [X] T160 [P] [US4] Chapter 14, example and tests: create `chapters/ch14_two_stage/` and write the hand-worked example and failing tests in `chapters/ch14_two_stage/tests/`: structure then detail on a 4×4 grid by hand; the middle result can be viewed; dropped cells do not crash detail; overfit one object through both stages (after T135, T155)
- [X] T161 [US4] Chapter 14, code: write the code cells in `chapters/ch14_two_stage/main.py` and settings in `chapters/ch14_two_stage/configs/`. Export `flow3d/models/sparse/structure_autoencoder.py`, `structure_flow.py`, `detail_flow.py` and `two_stage.py`, and register `two_stage` as one `Generator` that uses chapter 11 image guidance (after T160)
- [ ] T162 [US4] Chapter 14, full run **[GPU]**: train the structure autoencoder to its reconstruction target first, then both flow models, and publish the checkpoints. Save the log and expected ranges in `chapters/ch14_two_stage/expected/` (after T136, T156, T161)
- [X] T163 [US4] Chapter 14, lesson: write the text, pictures and expected outputs in `chapters/ch14_two_stage/main.py` and `chapters/ch14_two_stage/expected/`. Two-stage generation with results after each stage (US4.2). Compare with M3 on the same objects at a similar training cost (US4.4) (after T162)
- [X] T164 [US4] Chapter 14, practice: write `chapters/ch14_two_stage/quiz.toml`, `chapters/ch14_two_stage/exercises.py` and `chapters/ch14_two_stage/solutions.py`. Include one exercise that feeds a damaged structure to the detail stage (after T163)
- [ ] T165 [US4] Chapter 14, finish: apply the finishing steps to `chapters/ch14_two_stage/chapter.toml` (after T164)
- [X] T166 [P] [US4] Chapter 15, example and tests: create `chapters/ch15_materials/` and write the hand-worked example and failing tests in `chapters/ch15_materials/tests/`: one light, one surface color by hand; color space is converted only when saving; material values stay in range; overfit one textured object (after T161)
- [X] T167 [US4] Chapter 15, code: write the code cells in `chapters/ch15_materials/main.py` and settings in `chapters/ch15_materials/configs/`. Export `flow3d/models/sparse/material_autoencoder.py` and `material_flow.py`, and register `materials` (after T166)
- [ ] T168 [US4] Chapter 15, full run **[GPU]**: train the material stages on ABO, record their own cost as the optional baseline stage (FR-047), and publish the checkpoint. Save the log and expected ranges in `chapters/ch15_materials/expected/` (after T162, T167)
- [X] T169 [US4] Chapter 15, lesson: write the text, pictures and expected outputs in `chapters/ch15_materials/main.py` and `chapters/ch15_materials/expected/`. Color, roughness and metalness, making them in 3D, and multi-view painting as the alternative (FR-039). Show the result beside the reference object under three lighting setups, with the color error (US4.3) (after T168)
- [X] T170 [US4] Chapter 15, practice: write `chapters/ch15_materials/quiz.toml`, `chapters/ch15_materials/exercises.py` and `chapters/ch15_materials/solutions.py`. Include one exercise that spots baked-in light (after T169)
- [ ] T171 [US4] Chapter 15, finish: apply the finishing steps to `chapters/ch15_materials/chapter.toml` (after T170)
- [X] T172 [P] [US4] Start `docs/decision-guides.md` with "which representation" and "VecSet or sparse voxels", using the measured comparison (FR-054) (after T162)
- [X] T173 [P] [US4] Create `labs/lab4_detail_and_materials/`: detail cells shifted by half a cell (after T088, T161)
- [X] T174 [P] [US4] Add 4 gallery entries in `gallery/entries.toml`: missing thin parts, stair-step surface, detail on empty space, light baked into color (after T142, T167)
- [ ] T175 [US4] Run quickstart check 12, and the independent test above from the published structure checkpoint. Record results in `dev/LOG.md` (after T152, T159, T165, T171, T172)

**Checkpoint**: the two-stage sparse model works and is compared fairly with VecSet.

---

## Phase 8: User Story 5 - Export assets that work in real tools (P2)

**Goal**: chapters 16–17. Chapter 16 needs only Story 1 and can run beside Phases 6 and 7. Chapter 17 needs the chapter 13 autoencoder.

**Independent test**: from a provided latent, a learner exports a textured mesh and a splat file, and opens both in a standard viewer.

- [ ] T176 [P] [US5] Confirm `gsplat` 1.5.3 builds with the locked PyTorch version, and record the result in `dev/LOG.md`. If it does not, pin a working pair in `pyproject.toml` (R10) **[GPU]** (after T115)
- [X] T177 [P] [US5] Chapter 16, example and tests: create `chapters/ch16_clean_mesh/` and write the hand-worked example and failing tests in `chapters/ch16_clean_mesh/tests/`: one edge collapse by hand; closed shapes have no broken edges after cleanup; face count within 5%; a colored box survives unwrap and export (after T061, T081)
- [X] T178 [US5] Chapter 16, code: write the code cells in `chapters/ch16_clean_mesh/main.py` and settings in `chapters/ch16_clean_mesh/configs/`. Export `flow3d/geometry/cleanup.py`, `simplify.py`, `unwrap.py`, `bake.py` and `export_glb.py`, register `clean_mesh`, and add `flow3d export` in `flow3d/cli/export.py`. Test materials with formula colors, so chapter 15 is not required (after T177)
- [X] T179 [US5] Chapter 16, lesson: write the text, pictures and expected outputs in `chapters/ch16_clean_mesh/main.py` and `chapters/ch16_clean_mesh/expected/`. Everything in FR-040, ending with a materials file that opens in an ordinary viewer (US5.1). State plainly that the result is dense triangles, and show the options for better topology (US5.4). Report shape error before and after (US5.2) (after T178)
- [X] T180 [US5] Chapter 16, practice: write `chapters/ch16_clean_mesh/quiz.toml`, `chapters/ch16_clean_mesh/exercises.py` and `chapters/ch16_clean_mesh/solutions.py`. Include one exercise that picks a face count for a game (after T179)
- [ ] T181 [US5] Chapter 16, finish: apply the finishing steps to `chapters/ch16_clean_mesh/chapter.toml`. Also check 100 exported files with the glTF validator, and confirm at least 90% of closed objects have no holes or broken edges (SC-009) (after T180)
- [X] T182 [P] [US5] Chapter 17, example and tests: create `chapters/ch17_splats/` and write the hand-worked example and failing tests in `chapters/ch17_splats/tests/`: blending two overlapping splats by hand; our small sorted renderer against `gsplat`; colors and axes survive export; overfit one object (after T155, T176)
- [X] T183 [US5] Chapter 17, code: write the code cells in `chapters/ch17_splats/main.py` and settings in `chapters/ch17_splats/configs/`. Export `flow3d/models/splats/render.py`, `decoder.py` and `export_ply.py`, and register `splats`. Smoke uses the small CPU renderer (after T182)
- [ ] T184 [US5] Chapter 17, full run **[GPU]**: train the splat decoder from the published shape latents, record its own cost as an optional stage, and publish the checkpoint. Save the log and expected ranges in `chapters/ch17_splats/expected/` (after T156, T183)
- [X] T185 [US5] Chapter 17, lesson: write the text, pictures and expected outputs in `chapters/ch17_splats/main.py` and `chapters/ch17_splats/expected/`. What splats are, decoding a latent into them, viewing and exporting, and when to prefer them (FR-041). Compare the same object as mesh and splats (US5.3) (after T184)
- [X] T186 [US5] Chapter 17, practice: write `chapters/ch17_splats/quiz.toml`, `chapters/ch17_splats/exercises.py` and `chapters/ch17_splats/solutions.py`. Include one exercise that views splats from below (after T185)
- [ ] T187 [US5] Chapter 17, finish: apply the finishing steps to `chapters/ch17_splats/chapter.toml` (after T186)
- [X] T188 [P] [US5] Create `labs/lab5_usable_assets/`: faces turned inside out during cleanup (after T088, T178)
- [X] T189 [P] [US5] Add 4 gallery entries in `gallery/entries.toml`: over-simplified mesh, texture seams, spiky splats, wrong scale in another tool (after T174, T183)
- [X] T190 [US5] Add "mesh or splats" to `docs/decision-guides.md` (FR-054) (after T172, T185)
- [X] T191 [US5] Run quickstart checks 13 and 14, and open the files in an ordinary viewer. Record results in `dev/LOG.md` (after T181, T187)
- [ ] T192 [US5] **[Owner]** Publish release 3 as a labelled preview, and record the date in `CHANGELOG.md` (after T146, T173, T175, T188, T189, T190, T191)
- [ ] T193 [US5] **[Owner]** Test release 3 with at least 10 learners, review feedback in `dev/feedback/r3.md`, then remove the preview label (after T147, T192)

**Checkpoint**: generated objects open correctly in real tools.

---

## Phase 9: User Story 7 - Measure, speed up and share the model (P3)

**Goal**: chapters 18, 19 and 22. Chapters 18 and 22 are needed by the capstone.

**Independent test**: from any provided checkpoint, a learner produces a full report, then a faster version with its speed gain and quality change measured.

- [X] T194 [P] [US7] Chapter 18, example and tests: create `chapters/ch18_evaluation/` and write the hand-worked example and failing tests in `chapters/ch18_evaluation/tests/`: F-score on five points by hand; each score against known shapes; two runs of the same model are called "no real difference" (after T140, T178)
- [X] T195 [US7] Chapter 18, code: write the code cells in `chapters/ch18_evaluation/main.py` and settings in `chapters/ch18_evaluation/configs/`. Export `flow3d/eval/shape.py`, `sharp.py`, `variety.py`, `copying.py`, `image_match.py`, `mesh_health.py` and `compare.py`, register the `full` reporter, and add `flow3d eval` in `flow3d/cli/eval.py`. The human test uses `flow3d/core/human_test.py` (after T194)
- [X] T196 [US7] Chapter 18, lesson: write the text, pictures and expected outputs in `chapters/ch18_evaluation/main.py` and `chapters/ch18_evaluation/expected/`. Everything in FR-043, with autoencoder and generator scored separately, untextured renders, and the limits of each score (US7.1, US7.2) (after T195)
- [X] T197 [US7] Chapter 18, practice: write `chapters/ch18_evaluation/quiz.toml`, `chapters/ch18_evaluation/exercises.py` and `chapters/ch18_evaluation/solutions.py`. Include one exercise where a good score hides a bad shape (after T196)
- [ ] T198 [US7] Chapter 18, finish: apply the finishing steps to `chapters/ch18_evaluation/chapter.toml` (after T197)
- [X] T199 [P] [US7] Chapter 19, example and tests: create `chapters/ch19_few_steps/` and write the hand-worked example and failing tests in `chapters/ch19_few_steps/tests/`: one distillation step by hand; one-step output against the many-step teacher on a 2D toy; overfit one sample (after T129, T195)
- [X] T200 [US7] Chapter 19, code: write the code cells in `chapters/ch19_few_steps/main.py` and settings in `chapters/ch19_few_steps/configs/`. Export `flow3d/distill/few_step.py` and register `few_step`. Test it first on the chapter 04 toy, then on M2 (after T199)
- [ ] T201 [US7] Chapter 19, full run **[GPU]**: distil M3, then confirm generation is at least 5 times faster with the quality change reported (SC-011). Save the log and expected ranges in `chapters/ch19_few_steps/expected/` (after T200)
- [X] T202 [US7] Chapter 19, lesson: write the text, pictures and expected outputs in `chapters/ch19_few_steps/main.py` and `chapters/ch19_few_steps/expected/`. Few-step distillation and its costs (FR-042). Always show speed and quality change together (US7.3) (after T201)
- [X] T203 [US7] Chapter 19, practice: write `chapters/ch19_few_steps/quiz.toml`, `chapters/ch19_few_steps/exercises.py` and `chapters/ch19_few_steps/solutions.py`. Include one exercise that chooses a step count from a plot (after T202)
- [ ] T204 [US7] Chapter 19, finish: apply the finishing steps to `chapters/ch19_few_steps/chapter.toml` (after T203)
- [X] T205 [P] [US7] Chapter 22, example and tests: create `chapters/ch22_serving/` and write the hand-worked example and failing tests in `chapters/ch22_serving/tests/`: memory needed by a model by hand; low-memory and normal modes give matching output; the page refuses other computers; no photo remains on disk afterward (after T135, T178)
- [X] T206 [US7] Chapter 22, code: write the code cells in `chapters/ch22_serving/main.py` and settings in `chapters/ch22_serving/configs/`. Export `flow3d/serve/demo.py` and `memory.py`, and add `flow3d demo` in `flow3d/cli/demo.py`. It listens only on this computer, keeps no photos, states the supported categories, warns when a photo falls outside them (US6.5), and labels every asset as generated (FR-051, FR-063) (after T205)
- [X] T207 [US7] Chapter 22, lesson: write the text, pictures and expected outputs in `chapters/ch22_serving/main.py` and `chapters/ch22_serving/expected/`. Inference memory, speed and a photo-to-asset page with download (US7.4). Add an optional guide to putting it online safely on the learner's own account (after T206)
- [X] T208 [US7] Chapter 22, practice: write `chapters/ch22_serving/quiz.toml`, `chapters/ch22_serving/exercises.py` and `chapters/ch22_serving/solutions.py`. Include one exercise that handles a photo of an unsupported object (after T207)
- [ ] T209 [US7] Chapter 22, finish: apply the finishing steps to `chapters/ch22_serving/chapter.toml`. Also measure photo-to-asset time with M3, as an early check of SC-011 (after T136, T208)
- [X] T210 [US7] Run quickstart check 18 and the independent test above, and record results in `dev/LOG.md` (after T198, T204, T209)

**Checkpoint**: any model can be scored, made faster and shown in a local demo.

---

## Phase 10: User Story 8 - Go pro: fine-tune, scale and choose the right path (P3)

**Goal**: chapters 20 and 21, and the frontier appendix. Only the pro-size capstone needs this phase.

**Independent test**: from a provided sample set, a learner fine-tunes a large open model on one rented GPU and compares it with the original on held-out objects.

- [ ] T211 [P] [US8] **[GPU]** Early check: load TripoSG weights in a throwaway script `dev/trials/triposg_memory.py`, train tiny LoRA layers for 100 steps, and record peak memory in `dev/LOG.md`. If it does not fit in 24 GB, record the hardware needed (R11) (after T044, T115)
- [ ] T212 [P] [US8] Chapter 20, example and tests: create `chapters/ch20_scaling/` and write the hand-worked example and failing tests in `chapters/ch20_scaling/tests/`: cost of a run from size, tokens and steps by hand; two simulated workers give the same update as one; the planner reproduces a measured run within its stated range (after T121, T129)
- [ ] T213 [US8] Chapter 20, code: write the code cells in `chapters/ch20_scaling/main.py` and settings in `chapters/ch20_scaling/configs/`. Export `flow3d/train/distributed.py`, `sharded_data.py` and `planner.py`, and add `flow3d plan` in `flow3d/cli/plan.py`. Provide a CPU walkthrough with simulated workers (after T212)
- [ ] T214 [US8] Chapter 20, full run **[GPU]**: measure the speed-up on two or more GPUs. Save the log and expected ranges in `chapters/ch20_scaling/expected/` (after T130, T213)
- [ ] T215 [US8] Chapter 20, lesson: write the text, pictures and expected outputs in `chapters/ch20_scaling/main.py` and `chapters/ch20_scaling/expected/`. Budgets, small tests that predict larger ones, several GPUs, data pipelines and published costs, credited to their sources (FR-044, US8.2, US8.3) (after T214)
- [ ] T216 [US8] Chapter 20, practice: write `chapters/ch20_scaling/quiz.toml`, `chapters/ch20_scaling/exercises.py` and `chapters/ch20_scaling/solutions.py`. Include one exercise that plans a US$100 run (after T215)
- [ ] T217 [US8] Chapter 20, finish: apply the finishing steps to `chapters/ch20_scaling/chapter.toml` (after T216)
- [ ] T218 [P] [US8] Prepare a licensed sample set of at least 100 objects of one kind, with a held-out split, credits and a card in `data/cards/finetune-sample.md` (after T113)
- [ ] T219 [P] [US8] Chapter 21, example and tests: create `chapters/ch21_fine_tuning/` and write the hand-worked example and failing tests in `chapters/ch21_fine_tuning/tests/`: a rank-1 LoRA update by hand; LoRA with zero weights changes nothing; our VecSet code with TripoSG weights matches the original output on one fixed input; overfit one object (after T140, T211, T218)
- [ ] T220 [US8] Chapter 21, code: write the code cells in `chapters/ch21_fine_tuning/main.py` and settings in `chapters/ch21_fine_tuning/configs/`. Export `flow3d/finetune/lora.py`, `triposg.py` (weight mapping) and `prepare.py`. Replace its restricted background remover. Smoke fine-tunes the tiny chapter 10 model (after T219)
- [ ] T221 [US8] Chapter 21, full run **[GPU]**: fine-tune on the sample set, and compare before and after on held-out objects (US8.1). Save the log and expected ranges in `chapters/ch21_fine_tuning/expected/` (after T220)
- [ ] T222 [US8] Chapter 21, lesson: write the text, pictures and expected outputs in `chapters/ch21_fine_tuning/main.py` and `chapters/ch21_fine_tuning/expected/`. Preparing personal assets, avoiding overfitting, and choosing between build, fine-tune and use (FR-045). Link Step1X-3D and TRELLIS.2 with a license warning (after T221)
- [ ] T223 [US8] Chapter 21, practice: write `chapters/ch21_fine_tuning/quiz.toml`, `chapters/ch21_fine_tuning/exercises.py` and `chapters/ch21_fine_tuning/solutions.py`. Include one exercise that spots overfitting from pictures (after T222)
- [ ] T224 [US8] Chapter 21, finish: apply the finishing steps to `chapters/ch21_fine_tuning/chapter.toml` (after T223)
- [ ] T225 [US8] Finish `docs/decision-guides.md` with "build, fine-tune or use" (FR-054) (after T190, T222)
- [ ] T226 [P] [US8] Write `docs/frontier.md`: latent-free models, refinement, part-aware generation and learned topology, each placed by the pipeline stage it changes (FR-046, US8.4)
- [ ] T227 [US8] Run quickstart check 20 and record results in `dev/LOG.md` (after T217, T224)

**Checkpoint**: a practitioner can plan a run and adapt a strong open model.

---

## Phase 11: User Story 6 - Capstone: rebuild the whole model with one command (P2)

**Goal**: chapter 23 and milestone M4 at three sizes. The baseline size needs chapters 14, 16, 18 and 22, plus the code of 15 and 17 for its optional stages. The pro size needs chapters 15 and 20 finished.

**Independent test**: on the reference hardware, the speedrun finishes inside its limit and produces checkpoints, a report card and a working demo.

- [ ] T228 [US6] Write one sparse recipe at three sizes in `speedrun/configs/smoke.toml`, `baseline.toml` and `pro.toml`, with a test in `tests/pipeline/test_recipe.py` that only settings differ (FR-048). Add DINOv2-base, used by the pro size (R7), to `flow3d/components.toml` (after T025, T109, T165)
- [ ] T229 [US6] Extend `flow3d/cli/speedrun.py` with stages S0–S7, `--add materials,splats`, `--from-scratch-encoder`, limits and exact resume (FR-047, FR-050, US6.4) (after T167, T183, T195, T206, T228)
- [ ] T230 [P] [US6] Chapter 23, example and tests: create `chapters/ch23_capstone/` and write the hand-worked example and failing tests in `chapters/ch23_capstone/tests/`: the 22-hour budget added up by hand; a stopped and resumed smoke run matches an unbroken one; reports pass the schema; only the two allowed parts are reused (after T229)
- [ ] T231 [US6] Chapter 23, code: write the code cells in `chapters/ch23_capstone/main.py` and settings in `chapters/ch23_capstone/configs/`. Call the speedrun stages, not copies of them. The chapter's own smoke run stays under 10 minutes and shows only a few steps of each stage. The capstone smoke size runs in under 30 minutes on a laptop (US6.1) (after T230)
- [ ] T232 [US6] Chapter 23, full run **[GPU]**: **[Owner]** approve the cost, then run baseline end to end, and confirm the FR-029 limit (US6.2, SC-006) and photo-to-asset time under 30 seconds (SC-011). Publish the checkpoints and report. Save the log and expected ranges in `chapters/ch23_capstone/expected/` (after T231)
- [ ] T233 [US6] Chapter 23, lesson: write the text, pictures and expected outputs in `chapters/ch23_capstone/main.py` and `chapters/ch23_capstone/expected/`. The whole system on one page, what each stage costs, the report card, supported categories, and an honest comparison with published models (FR-049, FR-051, FR-052) (after T232)
- [ ] T234 [US6] Chapter 23, practice: write `chapters/ch23_capstone/quiz.toml`, `chapters/ch23_capstone/exercises.py` and `chapters/ch23_capstone/solutions.py`. Include one exercise that improves one stage and proves it (after T233)
- [ ] T235 [US6] **[Owner]** Run the four-image test on baseline outputs with at least 10 people using `flow3d/core/human_test.py`, and record SC-008 in `docs/targets.toml` (after T232)
- [ ] T236 [P] [US6] **[GPU]** Train the from-scratch image encoder option and record its quality difference in `chapters/ch23_capstone/expected/encoder_comparison.md` (FR-050) (after T232)
- [ ] T237 [US6] **[GPU] [Owner]** Approve the cost, then run the pro size on one 8-GPU node within 8 hours and US$300. Compare it with baseline on the shared test set in `chapters/ch23_capstone/expected/pro.md` (US6.3, SC-006) (after T171, T217, T232)
- [ ] T238 [US6] Chapter 23, finish: apply the finishing steps to `chapters/ch23_capstone/chapter.toml` (after T234, T235, T237)
- [ ] T239 [P] [US6] Implement `flow3d submit` in `flow3d/cli/submit.py`, with entries in `leaderboard/entries/` and the generated page `LEADERBOARD.md` (FR-052) (after T195)
- [X] T240 [P] [US6] Create `labs/lab6_going_pro/`: a run that trains on un-normalized saved latents after a resume. Done together with chapter 18, because part VI needs a lab as soon as it has a chapter (after T088, T195)
- [ ] T241 [US6] Run quickstart checks 15, 16, 17 and 19, and record results in `dev/LOG.md` (after T238)

**Checkpoint**: one command rebuilds the full photo-to-3D model.

---

## Phase 12: User Story 9 - Contribute and keep the curriculum current (P3)

**Goal**: contributors can add chapters safely, and stale content is found automatically. It needs only Phase 3, and can start any time after it.

**Independent test**: a contributor creates a chapter from the template, leaves out one required part, and gets a clear message naming it.

- [ ] T242 [P] [US9] Write `CONTRIBUTING.md`: template use, writing order, checks, finishing steps, bonus topics outside the core path, and how to amend the spec (FR-014, FR-060) (after T046)
- [ ] T243 [P] [US9] Test the checks from a contributor's view in `tests/tools/test_contributor.py`: a missing quiz, a missing smoke run and an outdated view each fail with a message that says how to fix it (US9.1, US9.2) (after T090)
- [ ] T244 [P] [US9] Adapt the link checker in `tools/check_links.py` for chapters and `docs/resources.md`, following DM §14 (FR-059) (after T002)
- [ ] T245 [US9] Write the maintenance report in `tools/maintenance.py`: chapters not verified for 6 months, changed licenses, dead links, and a `docs/frontier.md` not reviewed for 6 months (US9.3, SC-015, FR-046) (after T040, T044, T244)
- [ ] T246 [US9] Run it monthly in `.github/workflows/maintenance.yml`, which opens or updates one issue (after T245)
- [ ] T247 [US9] Have one new contributor make a small chapter from the template, and fix whatever blocked them in `CONTRIBUTING.md` (after T242, T243)

---

## Phase 13: Final checks and release 4

- [ ] T248 Bring `gallery/entries.toml` to at least 20 entries, and confirm every picture regenerates (FR-022) (after T189, T229)
- [ ] T249 Confirm in `docs/targets.md` that no finished chapter has an estimate, and replace every † in `specs/001-3d-latent-curriculum/spec.md` with a measured value or a recorded change (FR-028) (after T210, T227, T241)
- [ ] T250 [P] Complete the links in `docs/patterns.md`, `docs/troubleshooting.md`, `docs/hardware-and-cost.md` and `docs/glossary.md` for chapters 08–23 (FR-053, FR-062) (after T095, T096, T144, T233)
- [ ] T251 [P] Refresh `docs/resources.md`: recheck every link and license, and add anything the chapters now use (after T233, T244)
- [ ] T252 Time every smoke run on a typical laptop and on all three systems, and record the results in `docs/targets.toml` (SC-013) (after T238)
- [ ] T253 Run all 20 checks in `specs/001-3d-latent-curriculum/quickstart.md` from a clean copy, including the commands under "Every change" (after T246, T248, T249, T250, T251, T252)
- [ ] T254 **[Owner]** Publish release 4 as a labelled preview, and record the date in `CHANGELOG.md` (after T192, T225, T226, T236, T239, T240, T247, T253)
- [ ] T255 **[Owner]** Test release 4 with at least 10 learners, review feedback in `dev/feedback/r4.md`, then remove the preview label (after T193, T254)

---

## Dependencies and order

```text
Setup ─> Foundation ─┬─> US1 chapters 00–07 ─> US3 chapters 08–11 ─> US4 chapters 12–15 ─┐
                     │        ├─> US2 labs and gallery                                    │
                     │        ├─> US5 chapter 16 ··· chapter 17 (needs chapter 13)        ├─> US6 capstone
                     │        └─> US9 contributing        US7 chapters 18, 19, 22 ────────┤
                     │                                    US8 chapters 20, 21 ── pro size ┘
                     └─> US6 budget trial ── gate for finishing chapters 12–15 and 23
```

| Story | Can start when | Works alone because |
|---|---|---|
| US1 | Foundation is done | It needs nothing else |
| US2 | Chapter 04 has code (T031) | One chapter and one lab are enough to test it |
| US6 trial | Foundation core is done (T013) | It uses throwaway code |
| US3 | US1 chapters 03 and 07 are done | Learners start from published data and checkpoints |
| US4 | Chapters 08 and 11 are drafted | A structure checkpoint is provided |
| US5 | Chapter 02 is finished and 07 has code | A latent is provided |
| US7 | Chapter 11 is finished and 16 has code | Any provided checkpoint works |
| US8 | Chapter 08 or 11 is finished | A sample set is provided |
| US6 capstone | Chapters 14, 16, 18, 22 and the gate are done, and 15 and 17 have code; pro needs 15 and 20 finished | All stages come from the library |
| US9 | The template exists (T046) | It tests only tools and the template |

Building a story may need earlier code. Learners do not need earlier chapters, because data and checkpoints are provided.

## What can run at the same time

- **Foundation**: the five simple stages (T016–T020), and the tools T026, T027 and T029 beside the core.
- **US1**: after T047, chapters 01 and 02. Then chapters 05 and 06 beside chapter 03.
- **US2**: labs T091, T092 and T093, once their chapters have code.
- **US6 trial**: all of Phase 5 beside Phases 3 and 4.
- **US3**: ABO T111 and Objaverse T112. Pages T143 and T144 beside chapter 11.
- **US4**: lab T173 and guide T172 beside chapter 15.
- **US5**: chapter 16 beside Phases 6 and 7.
- **US7**: chapters 18 and 22.
- **US8**: chapter 20 beside the TripoSG check T211 and sample set T218.
- **US9**: T242, T243 and T244.

Example for US1, after T047:

```text
Person or agent A: chapter 01, T052 to T056
Person or agent B: chapter 02, T057 to T061
Person or agent C: appendices, T050 and T051
```

## How to deliver it

1. **Proof (internal)**: Phases 1 and 2, then the pilot and chapter 00 (T030 to T047). Stop here and fix anything the 5 pilot learners found confusing.
2. **MVP, release 1**: the rest of Phase 3, plus Phase 4. Run the trial (Phase 5) at the same time.
3. **Release 2**: Phase 6, ending with M3.
4. **Trial gate**: decide before finishing any sparse chapter.
5. **Release 3**: Phases 7 and 8.
6. **Release 4**: Phases 9–13, ending with the capstone.

**MVP scope**: User Stories 1 and 2 together. Story 1 alone is a working course, but Story 2 carries the "very easy to understand" promise, and both are P1.

## Notes

- Mark a task done only when its files exist and its tests pass.
- Stop for the owner at every **[Owner]** task and before every **[GPU]** run on rented hardware. Never spend money, publish or contact people without approval.
- If total GPU spending passes US$1,000, the owner decides before any further full run (plan.md, Risks).
- Tasks that change the gallery or decision guide edit the same file, so they run in the order given.
- Parallel chapters all add lines to `docs/targets.toml`, `docs/glossary.md`, `artifacts/manifest.toml`, `CHANGELOG.md` and `dev/LOG.md`. Merge those lines one chapter at a time.
- A people test that misses its goal follows the edge case in spec.md. Do not lower a goal without the owner.
