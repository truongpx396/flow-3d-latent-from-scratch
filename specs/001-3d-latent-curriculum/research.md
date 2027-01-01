# Phase 0 Research: Flow-3D-Latent-from-Scratch

**Date**: 2026-12-24 | **Spec**: [spec.md](./spec.md) | **Plan**: [plan.md](./plan.md)

Each item gives a Decision, the Rationale and the Alternatives considered.

- ✅ checked during planning against a primary source or a prototype.
- ⚠️ still an estimate or assumption. Each one needs a task that confirms it.

## Summary of decisions

| # | Topic | Decision |
|---|---|---|
| R1 | Language and framework | Python 3.13 (3.12 works, too), plain PyTorch (2.16.0 current) |
| R2 | Chapter format | One percent-format source; everything else generated |
| R3 | Growing pipeline | Small fixed stage interfaces; chapters register better versions |
| R4 | Laptop models | Proven by prototype; two designs changed as a result |
| R5 | Data | Formula shapes → ABO → openly licensed Objaverse furniture |
| R6 | Baseline categories | Home furniture, 7 groups |
| R7 | Capstone model | Sparse distance field, structure then detail, flow transformers |
| R8 | Baseline budget | 22 h plan with an early trial and a fixed fallback order |
| R9 | Reused parts | DINOv2 (Apache-2.0) and BiRefNet (MIT) |
| R10 | Geometry and rendering tools | Commercially usable only; no nvdiffrast, no diso |
| R11 | Fine-tuning chapter | Load TripoSG weights into the learner's own VecSet code |
| R12 | Evaluation | Own small tools, plus a human matching test |
| R13 | Tests and automation | Four test kinds, three systems, separate GPU runs |
| R14 | Understanding aids | Generated failure gallery, fault-injection labs, quizzes |
| R15 | Site, demo, hosting | Zensical, Gradio, Hugging Face Hub |

---

## A. Foundations

### R1. Language, framework and environment

- **Decision**: Python 3.13 with PyTorch, locked by `uv`. The core install is `torch`, `numpy`, `safetensors`, `trimesh`, `scikit-image`, `pillow`, `tomli-w` and `jsonschema`. Everything else is in optional groups.
- **Rationale**: ✅ PyTorch 2.16.0 has wheels for Linux, macOS and Windows. We started on Python 3.12, the version of Omni-from-Scratch. On 2027-01-01 we moved to 3.13, because Google Colab uses it, and kept 3.12 as the oldest version that we test.
- **Alternatives**: Python 3.12 only (Colab and the current Blender module use 3.13); conda (heavier).

### R2. One source per chapter

- **Decision**: each chapter is one Jupytext percent file, `main.py`. A build tool generates the notebook, the page and the script. Cells marked for export also generate the shared library. Adapt this tool from Omni-from-Scratch, which is Apache-2.0 and has the same owner.
- **Rationale**: it already solves drift between views, and plain Python files give readable diffs.
- **Alternatives**: hand-kept notebooks (drift); nbdev (heavier, notebook as source).
- **Guard**: port only what the pilot chapter needs first. The rest follows when a chapter needs it.

### R3. One growing pipeline

- **Decision**: five stage interfaces: `ShapeSource`, `Autoencoder`, `Generator`, `Decoder` and `Reporter`. A settings file picks an implementation for each by name. The first release has a deliberately simple version of all five. Chapters register better ones.
- **Rationale**: the pipeline always runs, and "before and after" becomes a one-line settings change.
- **Alternatives**: join everything in the capstone (late payoff, late integration bugs); a plugin framework (too much machinery).
- **Contract**: [contracts/pipeline-stages.md](./contracts/pipeline-stages.md).

### R4. Laptop feasibility (prototyped)

- **Decision**: chapter 00 uses a 16³ grid and a small transformer that **predicts the clean shape**. Chapter 07 uses a 32³ grid, a patch-based 3D autoencoder and a flow model on 64 latent tokens.
- **Evidence** ✅: planning prototypes on formula shapes (sphere, box, cylinder, ring), CPU only, 4 threads on an Apple M4 Pro. Each result is one run with 128 samples. "Good" means overlap above 0.8 with the closest of 4,000 reference shapes.

  | Prototype | Training time | Good samples | Single clean piece |
  |---|---|---|---|
  | 16³ grid, network predicts velocity | 90 s | 18% | 23% |
  | 16³ grid, network predicts clean shape | 75 s | **59%** | **50%** |
  | 32³ latent, plain 3D convolutions | 70 s + 70 s | 44% | 100% |
  | 32³ latent, patch-based autoencoder | 60 s + 75 s | **75%** | **90%** |

- **What we learned**:
  - Predicting the clean shape matters when each token covers a large patch. This agrees with [JiT](https://arxiv.org/abs/2511.13720) and makes a good lesson in chapter 05.
  - Plain 3D convolutions are too slow on a CPU: 69 steps against 198 for the patch version in similar time. Held-out overlap rose from 0.65 to 0.90.
  - Latent flow beats raw-grid flow even at toy size, so chapter 07 has a real story to tell.
- **Limits** ⚠️: this laptop is faster than a typical one. Nearest-shape overlap does not measure variety. These numbers guide design and are not targets.
- **Plan**: about 5 minutes for chapter 00 and 8 minutes for chapter 07. Aim for 5 minutes per smoke run, so the 10-minute limit has room.

## B. Data and model design

### R5. Data

- **Decision**: three levels.
  1. **Formula shapes** for chapters 00–07, and "toy furniture" built from simple parts for every later smoke run. No download and no license.
  2. **ABO** (Amazon Berkeley Objects) as the main real dataset.
  3. **Objaverse** objects licensed CC BY or CC0, in furniture categories only, to add variety.
- **Evidence** ✅:
  - ABO states CC BY 4.0. It has 7,953 models, with real material textures and a median of 18,240 faces. Files can be downloaded one by one.
  - In a sample of 40,000 Objaverse records (8 of 160 files), 88.4% were CC BY or CC0. The rest had non-commercial or share-alike terms.
  - That sample held 2,505 usable "furniture-home" objects, which suggested about 50,000 in total. Counting all 798,759 records on 2026-12-25 left only **3,420** ✅: with an allowed license, a name or tag of our 7 groups, and also in TexVerse. The card `objaverse-furniture` has every step.
- **Opt-outs**: the sampled Objaverse records contained no "NoAI" tag, so that metadata cannot show opt-outs. Use only objects that also appear in [TexVerse](https://arxiv.org/abs/2508.10868), whose authors removed NoAI items. Check again when building the pack, and remove objects on request.
- **Credits**: a generated `CREDITS` file lists every object, creator, license and link.
- **Delivery**: publish processed packs, so learners do not need raw files. Target at most 20 GB for baseline. A sample of 28 objects needs 1.04 MB each ✅, so 6,507 objects would need about 6.8 GB ⚠️.
- **Alternatives rejected**: HY3D-Bench (license excludes the EU, UK and South Korea); ShapeNet (restricted terms); HSSD (non-commercial); GitHub-sourced Objaverse-XL objects (unclear licenses).

### R6. Baseline categories

- **Decision**: home furniture in 7 groups. ABO counts ✅ are: chairs 1,184; sofas and benches 898; tables and desks 729; stools and ottomans 628; lamps 345; cabinets, shelves and dressers 305; beds 192. Total: **4,281**. Many are one shape in several colors: only **3,087** differ in size ✅. Color variants must share a split, and must not appear together in a human test. Objaverse adds **3,420** more after filtering ✅.
- **Rationale**: one coherent domain makes a small model useful. It also has clean files, real materials and shapes that are easy to judge.
- **Known gap**: ABO shows catalogue products, so real photos will be harder. The Objaverse share and varied lighting reduce this. The demo states the limit.
- **Alternatives**: many categories from Objaverse-LVIS (its largest, chairs, has only 453 objects); animals or characters (harder, more rights concerns).

### R7. Capstone model

- **Decision**: a two-stage sparse model.

  | Part | Baseline | Pro |
  |---|---|---|
  | Shape stored as | Narrow-band distance field at 256³ | 512³ |
  | Structure autoencoder | 32³ occupancy → 8³ latent (512 tokens) | 64³ → 16³ latent (4,096 tokens, not packed) |
  | Shape autoencoder | Tokens on active 32³ cells, 8 times smaller per side | Tokens on active 64³ cells |
  | Structure flow model | ~68M parameters | ~68M |
  | Detail flow model | ~68M, ~3,000 tokens ✅ | ~270M, ~3,000 tokens after 2³ packing ⚠️ |
  | Image features | DINOv2-small | DINOv2-base |
  | Materials | Optional | Included: color, roughness and metalness on the same cells |

- **Real token counts** ✅ (T102, `dev/trials/tokens.py`): active cells of 280 ABO objects, 40 from each group.

  | Group | Middle at 256³ | 9 of 10 are below | Middle at 128³ | 9 of 10 are below |
  |---|---|---|---|---|
  | Chairs | 3,544 | 5,966 | 876 | 1,378 |
  | Sofas and benches | 2,646 | 3,795 | 608 | 872 |
  | Tables and desks | 2,393 | 5,651 | 596 | 1,219 |
  | Stools and ottomans | 2,136 | 4,005 | 553 | 953 |
  | Lamps | 1,793 | 2,618 | 464 | 634 |
  | Cabinets, shelves and dressers | 2,512 | 5,495 | 675 | 997 |
  | Beds | 3,398 | 4,336 | 698 | 1,041 |
  | **Average, weighted by group size** | **3,007** | | **709** | |

  The first estimate for 256³ was 2,000, which is 50% too low. At 256³, 18% of the objects have more than 4,096 tokens, and 1% have more than 8,192. Lower detail saves a factor of 4.2.
- **Packing** ✅ (2026-12-31, `dev/LOG.md`): the first plan packed the structure tokens, too. At smoke size, this halved the overlap of new structures (0.53 to 0.26), and a network with four times the weights did not repair it (0.29). Packing the detail cost almost nothing (0.65 to 0.63). So only the detail and the materials are packed.
- **Flow convention**: `t = 0` is noise, `t = 1` is data, and velocity is `data − noise`. Start with timesteps weighted toward the middle, and compare with uniform sampling in chapter 05.
- **Sparse operations**: written in plain PyTorch, using sorted cell coordinates and neighbor lookup. FlexGEMM (MIT) is an optional faster version.
- **Open surfaces**: chapter 13 builds a small dual-grid version that handles thin and open shapes, and compares it. The capstone keeps distance fields, because they are simpler and furniture is mostly solid.
- **VecSet milestone (M3)**: 128 growing to 512 vectors, a ~25M autoencoder and a ~60M flow model. Goal: at most 12 hours on one 24 GB GPU ⚠️.
- **Alternatives**: VecSet capstone (simpler, but weaker for materials); full O-Voxel copy (more complex, and its code installs restricted rendering tools); no autoencoder, as in Direct3D-V3 (needs a coarse mesh first, so it belongs in the frontier appendix).

### R8. Capstone budget and trial

- **Decision**: plan 22 of the 24 baseline hours and keep 2 hours spare. Downloads are not included.

  | Stage | Baseline: 1 × 24 GB | Pro: 8 GPUs |
  |---|---|---|
  | S0 Check data | 0.25 h | 0.1 h |
  | S1 Structure autoencoder | 1 h | 0.3 h |
  | S2 Shape autoencoder | 5 h | 1.5 h |
  | S3 Save latents and image features | 1 h | 0.3 h |
  | S4 Structure flow | 6 h | 1 h |
  | S5 Detail flow | 8 h | 3 h |
  | S6 Materials (autoencoder and flow) | optional, own budget | 1.3 h |
  | S7 Evaluate and report | 0.75 h | 0.25 h |
  | **Total** | **22 h** | **7.75 h** |

- **Estimated training volume** ⚠️: training cost per sample is roughly 6 × parameters × tokens. We assume 20–30 useful TFLOP/s on the 24 GB GPU.
  - Structure flow: about 2.3–3.5 million samples.
  - Detail flow: about 0.5–0.8 million samples at 256³, or 2.1–3.2 million at 128³. The first estimate was 0.8–1.2 million, before the token counts were measured (R7).
  - ✅ TRELLIS used 400,000 steps with a batch size of 256, or about 100 million samples. Ours is roughly 30–200 times less. A narrow domain has to make up the difference. **This is the largest risk in the project.**
- **Trial gate** (FR-029): run a rough version of S1–S5 early, before and during the first release. Pass if people pick the right input image at least 60% of the time in a small internal test. The final goal stays 80%.
- **If it misses, change one thing at a time in this order**:
  1. Cut to 3 groups: chairs, sofas and tables.
  2. Lower detail from 256³ to 128³, which frees time for training.
  3. Raise the time limit to at most 48 hours, still within US$50. Two days cost about US$19–48 at the prices below. This also needs a constitution change (Principle IV), and the reason must be recorded.

  Starting from a provided autoencoder checkpoint is ruled out (FR-029, FR-049). If all three steps fail, the owner decides what to do next.
- **Money** ⚠️: a 24 GB GPU costs about US$0.40–1.00 an hour, so a baseline run costs about US$10–24. Eight H100-class GPUs at about US$2.50 each cost about US$155 for 7.75 hours. Reference runs, retries and milestones need about **US$600–1,000** in total.

### R9. Reused parts

- **Decision**: DINOv2 with registers for image features (Apache-2.0 ✅), and BiRefNet for background removal (MIT ✅).
- **Rationale**: both allow commercial use. DINOv2 is not gated.
- **Note**: BiRefNet's author says the released weights may be used commercially, but that some of its training data is non-commercial. The dataset card repeats this. An image with a ready-made mask skips this part completely.
- **From-scratch option** (FR-050): a small image encoder trained together with the structure flow model.
- **Alternatives rejected**: DINOv3 (gated, custom terms); RMBG (custom license, non-commercial for 1.4).

### R10. Geometry, rendering and export tools

- **Decision**:

  | Job | First, from scratch | Then, the fast or trusted tool |
  |---|---|---|
  | Distance to mesh | Point-to-triangle in PyTorch | `point-cloud-utils` (MIT) |
  | Inside or outside | Winding number | `libigl` (MPL-2.0) as reference |
  | Watertight repair | Flood fill on a grid | `point-cloud-utils` |
  | Surface extraction | Marching cubes | `scikit-image` (BSD) as reference |
  | Simplify | Edge collapse, small demo | `fast-simplification` (MIT) |
  | Unwrap | Explained with a box | `xatlas` (MIT) |
  | Condition images | Tiny renderer | Mitsuba 3 (BSD) |
  | Splat rendering | Small sorted renderer | `gsplat` (Apache-2.0), NVIDIA only |
  | Viewing | Still images | `model-viewer` (Apache-2.0) and Spark (MIT) |

- **Rejected for licensing** ✅: nvdiffrast and nvdiffrec (research or evaluation only) and diso (CC BY-NC 4.0). Many open 3D projects need them, so each new dependency gets an indirect-license check.
- **How we avoid differentiable mesh rendering**: autoencoders learn directly from distance and material values. Only the splat decoder learns from images.
- **Blender**: allowed for commercial use, but its current Python module needs exactly Python 3.13. Our default fits since 2027-01-01, but 3.12 does not. It is documented as an alternative.
- ⚠️ Confirm Mitsuba's CPU mode installs without extra system packages on all three systems, and that `gsplat` 1.5.3 builds with PyTorch 2.16.

### R11. Fine-tuning chapter (resolves the licensing conflict)

- **Decision**: chapter 21 loads **TripoSG** weights into the learner's own VecSet model from chapters 09–11, adds hand-written LoRA layers, and trains on saved latents and image features.
- **Evidence** ✅:
  - TripoSG's code and weights are MIT. Its image encoder is DINOv2-large (Apache-2.0).
  - Its default path does not use nvdiffrast or diso. Its RMBG background remover is restricted, so we replace it.
  - The flow model has 21 layers of width 2,048, and its file is 5.76 GB.
- **Rationale**: loading strong weights into code you wrote yourself is a powerful moment for learners. It also needs no restricted tool.
- **Hardware** ⚠️: expected to fit in 24 GB, because only small added layers train and features are saved first.
- **Alternatives**: Step1X-3D (Apache-2.0, but its requirements and its data script need nvdiffrast); TRELLIS.2 (same problem, plus gated DINOv3). Both are linked as optional reading with a license warning.

### R12. Evaluation

- **Decision**: our own small evaluation package.

  | Question | Measures |
  |---|---|
  | Autoencoder quality | F-score at 2% of the longest side, Chamfer distance, normal error, sharp-edge error |
  | Image match | DINOv2 similarity between input and render, plus the four-image human test |
  | Variety and copying | Coverage, and nearest training shape shown beside each sample |
  | Mesh health | Holes, broken edges, separate pieces, face count, valid file |
  | Cost | Training hours, cost, peak memory, seconds per asset |

- **Human test**: a static page shows one render and four images. Use at least 50 outputs and 10 people. Report the range, not just the average.
  - **Wrong choices**: the three other images show different objects from the same furniture group, picked at random with a fixed seed. For example, a chair is tested against three other chairs. This makes the test harder, but it checks the shape and not just the object type.
  - **Pass marks**: 60% for the baseline trial and for M3 (SC-017), and 80% for the baseline capstone (SC-008). All three use the same rule for wrong choices. The trial may use fewer people and outputs.
- **Rationale**: automatic image similarity is weak at judging geometry, so people decide the main quality claim (SC-008).
- **Alternatives**: Uni3D and ULIP as defaults (heavier and mainly measure meaning; kept as a bonus).

## C. Quality and delivery

### R13. Tests and automation

- **Decision**: `pytest` with four kinds of test per chapter: **reference**, **equivalence**, **overfit** and **smoke**.
- **On every change**: format, chapter checks, all tests and all smoke runs on Linux, macOS and Windows. Work is split into parallel groups to stay fast. Hosted machines are slower than laptops, so their time limit is 20 minutes per chapter. The capstone's smoke size runs in its own job with a 60-minute limit. The official 10-minute check uses a reference laptop.
- **Needs a GPU**: a separate workflow, started by hand or weekly. A chapter needs a pass before it is finished.
- **Always-on geometry tests**: a deliberately lopsided "L" shape catches flipped axes, mirroring and wrong scale at every conversion.
- **Alternatives**: GPU tests on every change (too expensive); testing only changed chapters (breaks FR-058).

### R14. Helping learners understand

- **Failure gallery**: each entry has a small script that creates the failure on purpose, so its picture can be regenerated and trusted.
- **Debugging labs**: 7 labs, one per part. Each plants one realistic fault, such as a wrong latent scale, swapped axes or reversed time. A check confirms the fix.
- **Quizzes**: 5 questions in a small text file per chapter. They are shown on the page with folded answers and a link back to the right section.
- **Readability**: adapt Omni's checker (average ≤ 20 words, longest ≤ 35).
- **Pilot**: chapter 04 is tested with at least 5 learners before the template is fixed. Each later release uses at least 10.
- **Alternatives**: a quiz website (needs hosting and accounts, little extra learning).

### R15. Site, demo and hosting

- **Decision**: Zensical (MIT) for the site, Gradio (Apache-2.0) for the photo-to-3D demo, and Hugging Face Hub for checkpoints and data packs with checksums.
- **Rationale**: ✅ Zensical 0.1.8 is current, and Material for MkDocs is in maintenance mode. Gradio gives image upload and a 3D viewer in one short file.
- **Changed on 2026-12-26 (chapter 22)**: the local demo uses the small web server of Python itself. It needs no extra install, and learners can read every line that touches a photo. Gradio stays in the optional guide for putting a demo online. See `dev/LOG.md`.
- **Fallback**: `mkdocs-material` reads nearly the same settings, if Zensical lacks something.
- **Project licenses**: Apache-2.0 for code and CC BY 4.0 for text, as in Omni-from-Scratch.

## Open checks for implementation

| Check | From | Needed before |
|---|---|---|
| Baseline trial passes, or fallback applied | R8 | Chapters 12–15 and 23 finished |
| Chapters 00 and 07 fit their time on a slower laptop | R4 | Release 1 |
| Usable Objaverse furniture count (done: 3,420) and pack size (about 6.8 GB from a sample) | R5 | Release 2 |
| Real token counts per object: done, see R7 | R7 | Baseline trial |
| Mitsuba and `gsplat` install cleanly | R10 | Release 2 and chapter 17 |
| TripoSG LoRA fits in 24 GB | R11 | Chapter 21 |
