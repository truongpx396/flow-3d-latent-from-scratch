# Phase 1 Data Model: Flow-3D-Latent-from-Scratch

**Date**: 2026-12-24 | **Spec**: [spec.md](./spec.md) | **Research**: [research.md](./research.md)

Records live in plain files (TOML, JSON, CSV or Markdown) and are checked automatically. There is no database.

```text
Track ──< Chapter ──< Exercise, Quiz, Settings, Target
             │ ├── owns ──> Library file ── implements ──> Pipeline stage
             │ └── needs / makes ──> Artifact ──> Dataset card ──> Object credit
             └── links to ──> Failure entry, Debugging lab, Resource
Run ── uses ──> Settings, Artifact ── produces ──> Checkpoint, Report card ──> Target
```

## 1. Chapter: `chapters/chNN_slug/chapter.toml`

| Field | Type | Rule |
|---|---|---|
| `id` | text | `chNN` or `appX`; matches the folder |
| `title` | text | ≤ 60 characters |
| `part` | 0, I–VI, appendix | Matches the Chapter Map |
| `story` | list of numbers | User stories it serves |
| `goals` | list | 3–6, each starting with a verb |
| `needs_chapters` | list of ids | Earlier chapters only |
| `needs_artifacts`, `makes_artifacts` | list of ids | Each exists in the manifest |
| `changes_stage` | stage name or `none` | Drives the "Before and after" section |
| `tracks` | table | `required`, `optional` or `skip` for all 4 tracks |
| `reading_minutes` | number | > 0 |
| `study_hours` | `small`, `full` | With exercises. 0 < `small` ≤ `full`. The chapters add up to the `study_hours` of the `laptop` and `single_gpu` tracks |
| `smoke` | minutes, memory, disk | minutes < 10, and the measured time rounded up. Chapter 23 lists its own short run here; the capstone's smoke size follows SC-006. |
| `full` | hardware, hours, memory, disk, cost | Required if the chapter trains a model at full size |
| `reused_parts` | list of ids | Each exists in the component list |
| `status` | see below | — |
| `outside_reader` | name or handle, date | Required for `finished` |
| `gpu_verified`, `last_verified` | date | `gpu_verified` required if any cell is tagged `gpu` |

**Status**

```text
planned ──> drafted ──> finished
               ↑            │
               └────────────┘  a check fails, or content changes in a major way
```

- `planned`: listed without a link.
- `drafted`: tests pass, may be merged, still not linked from the contents page.
- `finished`: meets every item in the constitution's definition, with all targets measured.
- A finished chapter older than 6 months is reported as `overdue`. This is a computed flag and not a status.

## 2. Track: `curriculum/tracks.toml`

| Field | Rule |
|---|---|
| `id` | `laptop`, `single_gpu`, `scale_up` or `practitioner` |
| `hardware`, `audience`, `study_hours` | Text and an estimate |
| `capstone_size` | `smoke`, `baseline`, `pro` or `none` |

Which chapters belong to a track comes only from the chapter files.

## 3. Target: `docs/targets.toml` (shown as `docs/targets.md`)

| Field | Rule |
|---|---|
| `id` | Unique, such as `ch07.good_samples` |
| `owner` | Chapter id |
| `source` | Success criterion or scenario, such as `SC-007` or `US1.4` |
| `low`, `high`, `unit` | A range |
| `label` | `estimate` or `measured` |
| `run`, `hardware`, `date` | Required when `measured` |

A chapter with any `estimate` cannot be `finished`.

The same file holds one `small_run` for each chapter and for the capstone (SC-013): `name`, and the minutes on `laptop`, `linux`, `macos` and `windows`. `laptop` is required, must stay below 10 for a chapter, and must agree with `docs/hardware-and-cost.md`. The other three are times of hosted machines.

## 4. Run settings

Fields and rules are in [contracts/config-schema.md](./contracts/config-schema.md).

## 5. Pipeline stage and library file

- Interfaces and conventions are in [contracts/pipeline-stages.md](./contracts/pipeline-stages.md).
- Each library file has one owner chapter and starts with a "generated, edit the chapter instead" note.
- `flow3d/core`, `flow3d/simple` and `flow3d/cli` are hand-written shared code.

## 6. Artifact: `artifacts/manifest.toml`

Fields and rules are in [contracts/artifact-manifest.md](./contracts/artifact-manifest.md).

## 7. Dataset card: `data/cards/<id>.md`

| Field | Rule |
|---|---|
| `id`, `source_url`, `revision` | Required |
| `license`, `object_licenses` | The list's license and the allowed licenses of its objects |
| `commercial_use` | Must be true for core data |
| `objects`, `bytes` | Counts per split |
| `categories` | Count per group |
| `filters` | Ordered steps, with how many objects each removed |
| `split_rule` | How near-duplicates are kept in one split |
| `known_problems`, `alternative` | Required |
| `sample` | Small bundled example, at most 20 MB for all cards together |

**Object credit** (`CREDITS.csv`): object id, title, creator, license, link, changes made.

## 8. Shape example (inside a data pack)

| Field | Shape | Rule |
|---|---|---|
| `surface_points`, `surface_normals` | N × 3 | Points lie on the surface; normals have length 1 |
| `sharp_points` | M × 3 | May be empty for smooth objects |
| `query_points`, `query_distance` | Q × 3, Q | Negative inside |
| `cells`, `cell_distance` | K × 3, K × 8 | Narrow band, one value per cell corner |
| `cell_materials` | K × 5 | Optional: color, roughness, metalness |
| `grid` | n × n × n | Distances at all cell centers; n is written in the report |
| `views` | V images with masks and cameras | Core packs have at least 8 |
| `quality` | flags | Watertight, thin parts, repairs made |

**Rejected** when the mesh is empty, holds several unrelated objects, has more than the allowed volume error after repair, has no usable license, or its creator opted out. The report always names the reason.

## 9. Exercise and quiz

| Record | Fields |
|---|---|
| Exercise | `id` (`chNN.eK`), level (`warm-up`, `core`, `stretch`), hint, solution, optional automatic check |
| Quiz question | question, 3–4 answers, correct answer, why each answer is right or wrong, section to re-read |

## 10. Debugging lab: `labs/labN_slug/`

The facts are in `lab.toml`. The page `README.md` is made from them.

| Field | Rule |
|---|---|
| `part` | One lab or more for each of parts 0–VI |
| `fault` | One planted fault, revealed only at the end |
| `symptom` | What the learner sees first, with a picture |
| `steps` | Ordered questions, not answers |
| `check` | Fails before the fix and passes after it. It is a function in `run.py` |

## 11. Failure entry: `gallery/entries.toml`

| Field | Rule |
|---|---|
| `id`, `title` | Unique |
| `image` | Generated by `script`, with alternative text |
| `script` | Creates the failure on purpose |
| `cause`, `check`, `fix` | One to three plain sentences each |
| `chapters` | Where it can happen. Each of them links back from its pitfalls |

At least 20 entries (FR-022).

## 12. Component: `flow3d/components.toml`

| Field | Rule |
|---|---|
| `id` | Default capstone: only `image_encoder` (at pro size `image_encoder_base`) and `background_remover` |
| `name`, `revision`, `url`, `license` | Required |
| `commercial_use` | True for core parts |
| `scope` | `core`, `practitioner` or `bonus` |
| `replacement` | The from-scratch or no-tool option |
| `notes` | Known concerns, such as training-data terms |

## 13. Run and report card

A run folder holds `settings.toml`, `log.jsonl`, `checkpoints/`, `images/` and `report.json`.

```text
created ──> running ──> done
               │  ↑
               ↓  │ resume
            stopped / failed
```

The report follows [contracts/report-card.schema.json](./contracts/report-card.schema.json). A leaderboard entry is a `done` report with its settings, code version and images.

## 14. Resource entry

A row or bullet in `docs/resources.md` with a link and a short reason. Entries for tools and data also state the license. Links are checked every month.
