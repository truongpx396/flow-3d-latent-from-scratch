# Feature Specification: Flow-3D-Latent-from-Scratch Learning Curriculum

**Feature Branch**: `main` (no branch hook configured; spec directory `001-3d-latent-curriculum`)

**Created**: 2026-12-24

**Status**: Draft

**Input**: User description: "A comprehensive, highly practical, very easy to understand from-scratch learning guideline that takes learners from zero to pro at building efficient native 3D latent generators (3D VAE + flow matching + mesh/splat decoders), based on docs/resources.md and modelled on (and improving on) the structure of https://github.com/truongpx396/Omni-from-scratch"

---

## Overview *(context)*

**What it is:** a free, open curriculum with companion code. A learner who knows basic Python starts here. They finish able to design, train, evaluate and ship a small but real **image-to-3D model**: one photo in, one usable 3D asset out.

**How the finished model works, in plain words:** a 3D autoencoder squeezes shapes into a compact code. A flow-matching model learns to turn random noise into that code, guided by the photo. Decoders then turn the code into a mesh with materials, or into Gaussian splats.

**Why it matters:** the pieces exist, but they are scattered across papers and large research codebases. The research behind [docs/resources.md](../../docs/resources.md) found no beginner tutorial that trains a small 3D autoencoder *and* a flow model end to end. This curriculum fills that gap.

**An honest promise:** published general-purpose models used from tens to thousands of GPU-days. This curriculum builds a small, narrow model from scratch, then teaches learners to fine-tune a large open one. It never suggests that one consumer GPU can match a commercial product.

### What we keep and improve from Omni-from-Scratch

| Keep | Why it works |
|---|---|
| Numbered chapters with the same parts every time | Learners always know where they are |
| One source per chapter, with all other views generated from it | Notebook, page and script never disagree |
| A tiny "smoke" run and a full run for every training chapter | Anyone can try everything on a laptop |
| Intuition → hand-checkable example → code → reference test → fast version → measurement | Understanding comes before speed |
| Automated readability checks, and a pilot chapter that sets the standard | "Easy to understand" becomes testable |
| Two capstone budgets, a report card and downloadable checkpoints | Results are reproducible and can be compared |

| Improve | What changes here |
|---|---|
| The first trained model that produces something arrives about 21 study hours in | Learners generate their first 3D shapes in chapter 00 |
| Chapters feel separate until the capstone | One pipeline runs end to end from the first release. Each chapter replaces one simple piece with a better one. |
| The contents page links to chapters that do not exist yet | Only finished chapters are linked. Others are listed as planned. |
| Targets can stay "pending" while later work continues | Each target is labelled *estimate* or *measured*, and capstone budgets are proven early |
| Exercises mostly check code | Quick quizzes and "fix the broken model" labs also check understanding |
| Problems are diagnosed mainly from numbers | A visual gallery shows what each 3D failure looks like, why, and how to fix it |

---

## Clarifications

### Session 2026-12-24

- Q: Should the final capstone model use the sparse-voxel design rather than the simpler VecSet design? → A: Yes, sparse voxels at every size. VecSet keeps its own milestone model (M3, chapter 11).
- Q: If the baseline trial still fails after narrowing the categories and lowering the detail, what should be relaxed next? → A: The time limit, up to 48 hours and still within US$50. Everything stays trained from scratch.
- Q: Can a release be published before 10 learners have tested it, if it is clearly labelled a preview? → A: Yes. The label is removed after at least 10 learners have tested it and their feedback is reviewed.
- Q: Should the project host its own public photo-to-3D demo? → A: No. The demo runs on the learner's own machine. Putting it online is an optional step on the learner's own account.
- Q: How do we decide that the chapter 11 photo-to-3D model (M3) works well enough? → A: People shown a generated shape pick its source photo from four choices at least 60% of the time. The capstone goal stays 80%.

---

## User Scenarios & Testing *(mandatory)*

### Primary personas

- **Beginner:** knows Python, little or no deep learning and no 3D graphics. Wants every idea explained from the ground up.
- **Practitioner:** trains models already, but is new to 3D or to flow matching. Wants the 3D-specific parts quickly.
- **Builder / researcher:** wants a clean baseline to modify, measure and scale.
- **3D artist or game developer who codes:** wants to fine-tune a model on their own assets and get files that open in their tools.
- **Contributor:** wants to add or fix a chapter without breaking consistency.

### User Story 1 - From zero to a first 3D latent generator (Priority: P1)

A beginner sets up their machine and, in the first chapter, generates simple 3D shapes they can rotate on screen. They then learn how it worked: how shapes are stored, how flow matching turns noise into data, and why models work in a compressed latent space. By chapter 07 they have built the full recipe themselves at small scale: autoencoder, flow model and mesh output.

**Why this priority**: this is the whole idea of the curriculum in miniature. On its own it is a complete course (the MVP), and every later chapter upgrades it.

**Independent Test**: a person who knows only Python completes chapters 00–07 on a laptop without a GPU, and ends with a model they trained that generates new, viewable 3D shapes. No later chapter is needed.

**Acceptance Scenarios**:

1. **Given** a supported laptop with no GPU, **When** the learner follows chapter 00, **Then** they view 3D shapes generated by a model they just trained, within 30 minutes of starting setup (download time excluded).
2. **Given** a downloaded 3D model with holes and an odd scale, **When** the learner runs the data chapter on it, **Then** they get a clean training example and a report showing what was changed, or a clear reason for rejecting the model.
3. **Given** the flow-matching chapter, **When** the learner follows the hand-worked example, **Then** their paper result matches the printed result.
4. **Given** the first 3D autoencoder, **When** the learner rebuilds shapes it has not seen, **Then** original and rebuilt shapes are shown side by side with a reconstruction score inside the documented range.
5. **Given** the finished tiny generator, **When** the learner generates a batch of shapes, **Then** each is shown next to its nearest training shape, so the learner can see whether the model creates or copies.

---

### User Story 2 - Understand, get unstuck and prove it (Priority: P1)

A learner meets a new idea, checks that they understood it, and recovers by themselves when something breaks. They use a short quiz, a "fix the broken model" lab, and a visual gallery that matches what they see on screen to a cause and a fix.

**Why this priority**: "very easy to understand" is the main promise. Generative 3D models often fail silently: training runs, but the shapes are blobs, noise or full of holes. Learners who cannot diagnose this give up.

**Independent Test**: give a learner one finished chapter and a deliberately broken model. Using only the curriculum, they name the cause and fix it.

**Acceptance Scenarios**:

1. **Given** any chapter, **When** the learner opens it, **Then** they see a one-sentence summary, an everyday analogy and a picture before any formula or code.
2. **Given** a failed result such as a blob, floating pieces, holes or a mirrored shape, **When** the learner opens the visual gallery, **Then** they find a matching picture with its likely cause, a check to confirm it, and a fix.
3. **Given** a debugging lab with one planted fault, **When** the learner follows the diagnosis steps, **Then** they can find the fault and confirm the fix with an automatic check.
4. **Given** the quiz at the end of a chapter, **When** the learner answers wrongly, **Then** they see why and are pointed to the section to re-read.
5. **Given** an exercise, **When** the learner is stuck, **Then** they can open a hint first and the worked solution second.

---

### User Story 3 - Turn a photo into a 3D shape, efficiently (Priority: P2)

The learner moves from toy shapes to real objects. They learn to train efficiently on one GPU, then build a VecSet autoencoder, which describes a shape as a small set of vectors. They add a flow transformer and guide it with an image. The result is their first image-to-3D model.

**Why this priority**: image-to-3D is what most learners come for. VecSet is the simplest serious design, because it needs no special sparse operations.

**Independent Test**: starting from provided data and checkpoints, without doing Story 1, the learner trains the image-to-3D milestone model on one 24 GB GPU and generates shapes from unseen images.

**Acceptance Scenarios**:

1. **Given** the efficiency chapter, **When** the learner turns on each technique one at a time, **Then** they get a before/after table of speed, memory and quality from their own machine.
2. **Given** the VecSet autoencoder, **When** the learner changes the number of latent vectors, **Then** they see the trade-off between detail and cost in pictures and numbers.
3. **Given** the trained milestone model and an unseen image from the supported object categories, **When** the learner runs it, **Then** the shape matches the image well enough to meet SC-017.
4. **Given** the same image and different guidance strengths, **When** results are compared, **Then** the learner sees and can explain the trade-off between matching the image and variety.

---

### User Story 4 - Add fine detail and materials with sparse voxels (Priority: P2)

The learner builds the second major design. Tokens sit only near the surface, so detail can grow without wasting memory on empty space. They generate in two steps, rough structure first and detail second, then add physically based materials: color, roughness and metalness.

**Why this priority**: this is the design behind leading open models such as TRELLIS.2. It is also the natural home for materials.

**Independent Test**: starting from a provided structure checkpoint, the learner trains the detail stage and compares it with the VecSet milestone on the same test objects.

**Acceptance Scenarios**:

1. **Given** the sparse-operations chapter, **When** the learner runs their own simple version and a dense version on the same input, **Then** both give the same answer and the sparse one uses less memory.
2. **Given** the two-stage generator, **When** the learner runs it, **Then** they can view the result after each stage.
3. **Given** an image of an object, **When** the material stage runs, **Then** the asset has color, roughness and metalness, and is shown beside the reference object under at least three lighting setups, with the color error reported.
4. **Given** both designs at a similar training cost, **When** the learner reads the comparison, **Then** they can choose one for a stated goal using a decision guide.

---

### User Story 5 - Export assets that work in real tools (Priority: P2)

The learner turns a generated result into a file that opens correctly in common 3D tools. They extract a mesh, clean and simplify it, unwrap it, and store its materials. They also decode to Gaussian splats and learn when each format is the better choice.

**Why this priority**: a latent has no practical use until it becomes an asset. Research code often leaves this step out.

**Independent Test**: starting from a provided latent, the learner exports a textured mesh and a splat file, and opens both in a standard viewer.

**Acceptance Scenarios**:

1. **Given** a provided latent, **When** the learner runs the export steps, **Then** they get a mesh file with materials that passes a standard format check and opens in an ordinary viewer.
2. **Given** a dense generated mesh, **When** the learner asks for a target face count, **Then** the result meets it within 5%, with a before/after report on shape error.
3. **Given** the same object as a mesh and as splats, **When** the learner compares them, **Then** they see the differences in look, size, speed and editability.
4. **Given** the topology section, **When** the learner reads it, **Then** it states plainly that these meshes are dense triangles and not artist-made topology, and shows the options for improving them.

---

### User Story 6 - Capstone: rebuild the whole model with one command (Priority: P2)

The learner runs one "speedrun" command. It prepares data, trains every stage, evaluates the model, and opens a demo where they upload a photo and get a 3D asset. A report card records quality, time, cost and hardware.

**Why this priority**: it joins every chapter into one result that proves the learner can build the full system.

**Independent Test**: on the reference hardware, the speedrun finishes inside its time or cost limit and produces checkpoints, a report card and a working demo.

**Acceptance Scenarios**:

1. **Given** a laptop with no GPU, **When** the learner runs the smoke version, **Then** all stages complete in under 30 minutes. Good quality is not expected.
2. **Given** one 24 GB GPU, **When** the learner runs the baseline version, **Then** it finishes within both 24 hours and US$50, and its shapes for the supported categories meet SC-008.
3. **Given** one 8-GPU node, **When** the learner runs the same recipe at the pro size, **Then** it finishes within both 8 hours and US$300, adds materials, and scores higher than baseline on the shared test set.
4. **Given** an interrupted run, **When** the learner restarts it, **Then** it continues from the last saved point without repeating finished stages.
5. **Given** a photo outside the supported categories, **When** the learner uses the demo, **Then** the demo explains that quality may be poor and why.

---

### User Story 7 - Measure, speed up and share the model (Priority: P3)

The learner evaluates honestly, with the autoencoder and generator scored separately, and with pictures as well as numbers. They cut the number of generation steps through distillation, reduce memory, and serve the model behind a simple web demo on their own machine.

**Why this priority**: it turns an experiment into something others can use, and builds the judgment that professionals rely on.

**Independent Test**: starting from any provided checkpoint, the learner produces a full report, then a faster version with its speed gain and quality change measured.

**Acceptance Scenarios**:

1. **Given** any curriculum checkpoint, **When** the evaluation command runs, **Then** one report shows reconstruction, image match, variety, copying check, mesh health, speed and memory, plus untextured renders.
2. **Given** two models, **When** they are compared, **Then** the report shows the same objects from the same views and says whether the difference is larger than run-to-run noise.
3. **Given** a many-step model, **When** the learner distils it, **Then** it runs at least 5 times faster with the quality change reported.
4. **Given** the demo running on the learner's machine, **When** they upload a photo, **Then** they can view and download the asset, and the photo is not kept.

---

### User Story 8 - Go pro: fine-tune, scale and choose the right path (Priority: P3)

A practitioner learns to adapt a large open model to their own objects, plan a bigger training run, use several GPUs, and decide when to build, fine-tune or simply use an existing model.

**Why this priority**: this is how most professional work is done, but learners benefit most once they understand the parts.

**Independent Test**: starting from a provided sample set, the learner fine-tunes a large open model on one rented GPU and compares it with the original on held-out objects.

**Acceptance Scenarios**:

1. **Given** at least 100 licensed 3D objects of one kind, **When** the learner follows the fine-tuning chapter, **Then** they get a before/after comparison on objects not used in training.
2. **Given** a budget and a goal, **When** the learner uses the planning guide, **Then** they get a recommended path, model size, data size, expected time and cost, with the uncertainty stated.
3. **Given** two or more GPUs, **When** the learner switches to the multi-GPU setup, **Then** the speed-up is measured. Without them, a simulated walkthrough teaches the same ideas.
4. **Given** the frontier appendix, **When** the learner reads it, **Then** they can place a new paper by asking which part of the pipeline it changes.

---

### User Story 9 - Contribute and keep the curriculum current (Priority: P3)

A contributor adds a chapter or bonus topic using a template. Automatic checks tell them exactly what is missing. Maintainers can see which chapters are out of date.

**Why this priority**: this field changes monthly, so the curriculum must be easy to update without losing its quality.

**Independent Test**: a contributor creates a chapter from the template, leaves out one required part, and gets a clear message naming it.

**Acceptance Scenarios**:

1. **Given** a chapter with no quiz or smoke run, **When** checks run, **Then** they fail and name the missing part.
2. **Given** an edited chapter source, **When** its other views are not refreshed, **Then** checks fail and say how to fix it.
3. **Given** a finished chapter that has not been re-verified for 6 months, **When** the maintenance report runs, **Then** the chapter is listed as out of date.

---

### Edge Cases

- **No GPU:** every chapter has a laptop run. Provided results let learners study full-size outcomes without training them.
- **Apple Silicon or other non-NVIDIA machines:** all smoke runs work. Each chapter states what differs and which full runs need a rented NVIDIA GPU.
- **Out of memory:** each full run lists the memory it needs and an ordered list of switches to reduce it.
- **Specialized 3D packages fail to install:** the core path keeps a plain, slower version of each operation, so no chapter is blocked.
- **Broken or unusual meshes:** the data chapter detects holes, flipped faces, thin sheets, hidden interiors, multiple objects and extreme scale. It repairs or rejects each with a reason.
- **Shapes with no clear inside,** such as cloth or leaves: the curriculum explains why distance-based methods struggle and which representations cope.
- **Mixed axis or scale conventions:** one convention is documented, checked automatically and shown in the first 3D chapter.
- **The model copies its training data:** every generation chapter includes a nearest-training-shape check.
- **Good scores but bad shapes, or the reverse:** reports always pair numbers with renders and explain the disagreement.
- **Single photos hide the back of an object:** the curriculum explains that hidden sides are plausible guesses, not measurements.
- **Training becomes unstable:** a diagnosis checklist and a known-good training record are provided.
- **A dataset disappears or changes its license:** each has a documented alternative and a small bundled sample.
- **Slow internet or little disk space:** download and disk needs are stated before any download starts.
- **A learner starts in the middle:** provided data and checkpoints let any chapter start alone.
- **A capstone budget proves impossible:** for the baseline, the changes in FR-029 are tried in order. For the pro size, scope is reduced or the budget is openly changed. The miss is recorded and never hidden.
- **A people test misses its goal** (SC-008 or SC-017): the result is published, and the chapter stays unfinished. The project owner then chooses to improve the model or to change the goal in this specification.

## Requirements *(mandatory)*

### Functional Requirements

**A. Structure and learning path**

- **FR-001**: The curriculum MUST be organized into numbered parts and chapters that follow the Chapter Map below.
- **FR-002**: The curriculum MUST offer four tracks: **Laptop** (no GPU, smoke runs), **Single-GPU** (one 24 GB GPU, full runs, baseline capstone), **Scale-up** (up to one 8-GPU node, pro capstone) and **Practitioner** (a shorter route to image-to-3D and fine-tuning).
- **FR-003**: A one-page roadmap MUST show every part, what the learner gains, study hours, hardware and the milestone reached.
- **FR-004**: A "how to use this" guide MUST tell each persona where to start and how to get help.
- **FR-005**: Every chapter MUST be startable alone, using provided checkpoints or processed data.
- **FR-006**: The contents page MUST link only to finished chapters. Unfinished ones MUST be marked "planned" and have no link.

**B. One growing project**

- **FR-007**: A complete but simple pipeline (data → autoencoder → flow model → mesh → report) MUST run end to end from the first release.
- **FR-008**: Each build chapter MUST state which piece of the pipeline it adds or replaces, and show the result before and after.
- **FR-009**: Finished chapter code MUST move into a shared library that later chapters reuse. Learners never copy code between chapters.
- **FR-010**: The curriculum MUST have four milestone models, each with its own single command and gallery:
  - M1, first shapes (chapter 00);
  - M2, tiny 3D latent generator (chapter 07);
  - M3, image-to-3D with VecSet (chapter 11);
  - M4, the sparse-voxel capstone (chapter 23).

**C. What every chapter contains**

- **FR-011**: Every chapter MUST contain:
  - a one-sentence summary, an everyday analogy and a picture of what will be built;
  - goals, prerequisites, reading time, compute time, cost, and memory and disk needs;
  - runnable steps, each followed by its expected output;
  - a smoke run, plus a full run if the chapter trains a model;
  - at least 3 pitfalls written as symptom, cause and fix;
  - notes on what changes at 10 and 100 times the size;
  - a five-point recap, a short quiz, and exercises with hints and worked solutions;
  - automated tests;
  - at least 3 links to entries in the curated resources.
- **FR-012**: Each main concept MUST be taught in this order: plain-words intuition with a picture, a tiny example checkable by hand, simple code, a test against a trusted reference, then a faster version with a measured comparison where one exists.
- **FR-013**: Each chapter MUST have one authored source. The notebook, web page and standalone script MUST be generated from it and always match it.
- **FR-014**: Optional bonus topics MUST be clearly separate from the core path and never be needed later in it.
- **FR-015**: Every step that produces a 3D result MUST show it visually, as an interactive view where possible and as still images otherwise.

**D. Easy to understand**

- **FR-016**: Learner-facing text MUST average at most 20 words per sentence, with none over 35. This is checked automatically.
- **FR-017**: Every abbreviation and new term MUST be explained at first use in each chapter and listed in the glossary.
- **FR-018**: Every formula MUST be introduced in plain words, have each symbol named, and be followed by a worked example with real numbers.
- **FR-019**: Every code block MUST be preceded by a plain-words explanation, and be at most 40 lines long. Data shapes MUST be stated wherever they change.
- **FR-020**: Diagrams MUST use one shared color code and labels that remain readable without color.
- **FR-021**: One chapter MUST be finished first as the **pilot**, tested with learners, and used as the standard for all others. The pilot is chapter 04 (flow matching).
- **FR-022**: A visual failure gallery MUST cover at least 20 common 3D and training failures. Each entry has a picture, a likely cause, a confirming check and a fix.
- **FR-023**: Each part MUST include at least one debugging lab: a model with one planted fault, guided steps and an automatic check of the fix.

**E. Runnable, reproducible and affordable**

- **FR-024**: Every chapter's smoke run MUST finish in under 10 minutes on a typical laptop with no GPU. The capstone's smoke size is separate, and has its own 30-minute limit (SC-006).
- **FR-025**: Every full run MUST show its estimated time, memory, disk space and cost before starting. The learner can stop at that point.
- **FR-026**: Every full run MUST be repeatable from saved settings, a fixed starting seed and a fixed environment. Expected results MUST be given as ranges, with a known-good training record.
- **FR-027**: All long runs MUST be able to stop and resume without losing more than 15 minutes of work. This also holds when the machine disappears without warning, as free cloud machines do. Preparing data and scoring count as long runs when they take more than 15 minutes.
- **FR-028**: Every number promised to learners MUST be listed in one targets page and labelled *estimate* or *measured*. A chapter cannot be marked finished while any of its targets is an estimate.
- **FR-029**: The baseline capstone budget MUST be proven by a real trial run before the chapters that depend on it (12–15 and 23) are finished. The trial's quality goal is that people pick the correct image at least 60% of the time in the SC-008 test. If the trial misses its budget or its quality goal, these changes MUST be tried one at a time, in this order, and recorded in this specification:
  1. support fewer object categories;
  2. lower the shape detail;
  3. raise the baseline time limit to at most 48 hours, still within US$50. This step also needs a constitution amendment first.

  Starting the default capstone from a provided autoencoder checkpoint is not an allowed change (FR-049).

**F. Content coverage**

- **FR-030**: *Foundations* MUST cover tensors, automatic differentiation, the training loop, and the small amount of math needed, all in plain language.
- **FR-031**: *3D representations* MUST cover meshes, point clouds, voxels, distance fields and Gaussian splats, with conversions between them, axis conventions, and a comparison of strengths and limits.
- **FR-032**: *3D data* MUST cover sourcing, licenses, quality filtering, duplicate removal, repair, normalization, watertight conversion, uniform and sharp-edge sampling, distance values, rendering of condition images, and train/test separation.
- **FR-033**: *Flow matching* MUST cover paths from noise to data, the velocity target, sampling steps, time sampling, guidance, and the relation to diffusion. It starts in two dimensions.
- **FR-034**: *Transformers* MUST cover attention, position information, time and condition inputs, and the diffusion transformer. It MUST explain when tokens should and should not carry positions.
- **FR-035**: *Autoencoders* MUST cover compression, latent regularization, the balance between good reconstruction and easy generation, and latent normalization.
- **FR-036**: *VecSet models* MUST cover encoding points into vector sets, querying a shape at any point, flow training on unordered tokens, and growing token counts during training.
- **FR-037**: *Image conditioning* MUST cover image features, cross-attention, condition dropout, background removal, view and lighting variety, and the gap between renders and real photos.
- **FR-038**: *Sparse-voxel models* MUST cover sparse storage and operations, sparse autoencoders, structure-then-detail generation, and surfaces that are not closed.
- **FR-039**: *Materials* MUST cover color, roughness and metalness, generating them in 3D, and the alternative of multi-view painting.
- **FR-040**: *Mesh output* MUST cover surface extraction, cleanup, simplification, unwrapping, storing materials and exporting. It MUST explain dense versus artist-made topology and the learned and classic tools for improving it.
- **FR-041**: *Splat output* MUST cover what splats are, decoding a latent into them, viewing and exporting them, and when to prefer them.
- **FR-042**: *Efficiency* MUST cover lower precision, faster attention, compilation, gradient checkpointing and accumulation, optimizers, precomputed latents and features, balanced batches of different-sized shapes, profiling, few-step distillation, and inference memory. Each technique MUST be measured on its own.
- **FR-043**: *Evaluation* MUST score the autoencoder and generator separately. It covers shape error, sharp detail, image match, variety, copying, mesh health, speed, memory and human preference, plus the limits of each measure.
- **FR-044**: *Scaling* MUST cover budgeting, small experiments that predict larger ones, multi-GPU training, data pipelines, and published costs of real models.
- **FR-045**: *Fine-tuning* MUST cover adapting a large open 3D model on one GPU, preparing personal assets, avoiding overfitting, and choosing between building, fine-tuning and using a model as it is.
- **FR-046**: *Frontier topics* MUST be a regularly updated appendix covering at least latent-free models, refinement models, part-aware generation and learned topology.

**G. Capstone**

- **FR-047**: The capstone MUST take one image and produce one 3D asset. Baseline produces shape. Pro produces shape and materials. Materials and splats MUST also be available at baseline as optional stages with their own stated cost.
- **FR-048**: The capstone MUST run in smoke, baseline and pro sizes using the same sparse-voxel recipe. Only settings change.
- **FR-049**: Learners MUST train from scratch the shape autoencoder, all flow models, and the material and splat decoders. Only the image encoder and background remover MAY be reused. Each reuse MUST be labelled with its license.
- **FR-050**: A fully from-scratch option MUST replace the reused image encoder with a small one trained by the learner, with the quality difference reported.
- **FR-051**: The baseline MUST target a small, published list of object categories. The demo and report card MUST state this limit.
- **FR-052**: Every capstone run MUST produce a report card with quality, time, cost, hardware, settings, seed and sample images. Learners can submit it to a public leaderboard.
- **FR-063**: The demo MUST run on the learner's own machine by default, accept connections only from that machine, and not keep uploaded photos. Chapter 22 MUST include an optional guide to putting it online safely on the learner's own account. The project itself hosts no live demo. Its website MUST show saved 3D results that visitors can rotate.

**H. Good practice and responsible use**

- **FR-053**: A patterns handbook MUST teach at least these habits, each linked to a place in the code:
  - overfit one shape first;
  - look at the result, not only the loss;
  - test every part against a reference;
  - fix the autoencoder before blaming the generator;
  - change one thing at a time;
  - precompute what does not change;
  - start small and grow;
  - estimate cost before training;
  - write simple code first, then speed up measured bottlenecks;
  - record data, settings and results together.
- **FR-054**: Decision guides MUST help learners choose a representation, a latent design, an output format, and whether to build or fine-tune.
- **FR-055**: Every dataset, checkpoint and third-party component MUST show its source and license. The core path and default capstone MUST use only items that allow commercial use. Restricted items may appear only in marked optional sections.
- **FR-056**: Provided data MUST respect the license of each individual 3D object, not only the license of the list that points to it, and MUST include the required credits.
- **FR-057**: The curriculum MUST cover responsible use: respecting artists' rights and opt-outs, labelling generated assets, and not presenting generated geometry as measured or safe for engineering use.

**I. Quality and upkeep**

- **FR-058**: Tests and smoke runs MUST run automatically on every change, on the three major desktop operating systems.
- **FR-059**: Automatic checks MUST verify chapter parts, readability, matching generated views, links, licenses and target labels, with messages that say how to fix each problem.
- **FR-060**: A chapter template and contribution guide MUST exist and be based on the pilot chapter.
- **FR-061**: Each chapter MUST show when it was last verified. A changelog and an experiment log MUST record what changed and why.
- **FR-062**: The curriculum MUST include a glossary, troubleshooting guide, hardware and cost guide, and the curated resources list.

### Chapter Map

⭐ marks the pilot chapter. 🏁 marks a milestone model.

| Part | # | Chapter | After it, the learner can… | Story |
|---|---|---|---|---|
| **0. First win** | 00 | Setup and your first 3D shapes 🏁 M1 | Train a tiny generator and rotate its shapes on screen | 1 |
| | 01 | Tensors and the training loop | Build and debug a small network by hand | 1 |
| **I. Speaking 3D** | 02 | Ways to store a shape | Convert between mesh, points, voxels, distance field and splats | 1 |
| | 03 | From messy models to training data | Clean, sample, render and check 3D data | 1 |
| **II. The generative core** | 04 | Flow matching from scratch ⭐ | Turn noise into data, and explain why it works | 1 |
| | 05 | Attention and the diffusion transformer | Build a guided generator from transformer blocks | 1 |
| | 06 | Autoencoders: squeezing 3D shapes | Compress shapes and measure what is lost | 1 |
| | 07 | Your first 3D latent generator 🏁 M2 | Join the autoencoder, flow model and mesh output | 1 |
| **III. Photo to 3D** | 08 | Efficient training on one GPU | Train at least 3 times faster and prove it | 3 |
| | 09 | VecSet autoencoder | Describe any shape with a small set of vectors | 3 |
| | 10 | VecSet flow transformer | Generate real objects from noise | 3 |
| | 11 | Guiding 3D with an image 🏁 M3 | Turn a photo into a shape | 3 |
| **IV. Detail and materials** | 12 | Sparse voxels and sparse operations | Work only where the surface is | 4 |
| | 13 | Sparse-voxel autoencoder | Store fine detail in few tokens | 4 |
| | 14 | Structure first, detail second | Build a two-stage generator | 4 |
| | 15 | Materials in 3D | Generate color, roughness and metalness | 4 |
| **V. Usable assets** | 16 | From latent to clean mesh | Extract, clean, simplify, unwrap and export | 5 |
| | 17 | From latent to Gaussian splats | Decode, view and export splats | 5 |
| **VI. Going pro** | 18 | Evaluation done right | Judge a model with numbers and pictures | 7 |
| | 19 | Fewer steps, faster models | Distil a many-step model into a fast one | 7 |
| | 20 | Scaling up: budgets, data and many GPUs | Plan and run larger training | 8 |
| | 21 | Fine-tuning a large open 3D model | Adapt a strong model to their own objects | 8 |
| | 22 | Serving a photo-to-3D demo | Make it small, fast and shareable | 7 |
| | 23 | Capstone: the 3D speedrun 🏁 M4 | Rebuild the full model with one command | 6 |

**Appendices:** A. Python tensor primer · B. Math refresher · C. Visual failure gallery · D. Troubleshooting · E. Hardware and cost · F. Glossary · G. Frontier watch · H. Curated resources.

Stories 2 and 9 apply to every chapter.

### Key Entities

- **Chapter**: one learning unit with a single source, generated views, required parts, status (planned, drafted or finished) and last-verified date.
- **Track**: a route through the chapters. Each chapter is required, optional or skipped in each track.
- **Milestone model**: one of four working models (M1–M4), with a command, checkpoint, gallery and report.
- **Pipeline stage**: one replaceable step of the growing project, such as the autoencoder, flow model or mesh exporter.
- **Run settings**: the saved choices for one run, in smoke, baseline or pro size.
- **Provided artifact**: a downloadable checkpoint or processed dataset, with its origin, license and size.
- **Dataset card**: source, size, licenses, credits, filters applied, known problems and an alternative.
- **Target**: a promised number with its owner chapter, its label (estimate or measured) and the run that produced it.
- **Report card**: quality, time, cost, hardware, settings, seed and images from one run.
- **Failure entry**: a picture, likely cause, confirming check and fix in the visual gallery.
- **Debugging lab**: a model with one planted fault, guided steps and an automatic check.
- **Resource entry**: an outside project, paper, dataset or tutorial in the curated list.

## Success Criteria *(mandatory)*

Numbers marked † are design targets that no run has confirmed yet. Trial runs must confirm or revise them (FR-028, FR-029).

### Measurable Outcomes

**Learning**

- **SC-001**: At least 90% of pilot learners generate and view their first 3D shape within 30 minutes of starting setup, excluding downloads.
- **SC-002**: A learner who knows only basic Python finishes chapters 00–07 in about 25 study hours on a laptop, ending with milestone M2.
- **SC-003**: At least 90% of pilot learners rate explanations "clear" or "very clear", and at least 80% finish each chapter's core exercises without opening the full solution.
- **SC-004**: At least 80% of pilot learners fix a debugging-lab fault using only the curriculum.
- **SC-005**: At least 85% of pilot learners can explain in their own words why the model works in a latent space, how flow matching generates, and when to choose VecSet or sparse voxels.

**Results**

- **SC-006**: The capstone finishes in under 30 minutes on a laptop (smoke), within both 24 hours and US$50 on one 24 GB GPU (baseline)†, and within both 8 hours and US$300 on one 8-GPU node (pro)†. FR-029 states the only way the baseline time limit may change.
- **SC-007**: On unseen objects from the supported categories, the capstone autoencoder rebuilds shapes with an F-score of at least 0.95, at a tolerance of 2% of the object's longest side†.
- **SC-008**: Shown a baseline capstone output and four possible input images, people pick the correct image at least 80% of the time†. Guessing would give 25%.
- **SC-009**: 100% of exported mesh files pass a standard format check and open in an ordinary viewer. At least 90% of meshes of closed objects have no holes or broken edges after cleanup†.
- **SC-010**: The efficiency chapter speeds up training by at least 3 times at equal or better quality†.
- **SC-011**: The baseline capstone turns a photo into a finished asset in under 30 seconds on one 24 GB GPU†. The distilled version of M3 makes its generation step at least 5 times faster†.
- **SC-017**: In the same four-image test as SC-008, people pick the correct image for M3 outputs at least 60% of the time†.

**What is known about the numbers marked †** (2026-12-31). No full-size run has happened yet, so every † stays. Small runs on a laptop say this:

| Criterion | Result at laptop size | Needed to remove the † |
|---|---|---|
| SC-006 | Smoke size: 7 to 10 minutes | A baseline and a pro run (T235, T236, T237) |
| SC-007 | F-score 0.99 on unseen toy furniture with 64 cells per side | The baseline autoencoder on real furniture |
| SC-008, SC-017 | Not tested with people | Full-size results, and at least 10 people |
| SC-009 | 100 of 100 files pass the format check. 99 of 100 are closed | The same check with full-size shapes |
| SC-010 | Not comparable: the largest gains need a graphics card | `flow3d bench` on the reference card |
| SC-011 | Photo to file in less than 2 seconds. Distilled generator 8.5 times as fast | The same two measurements on the reference card |

**Quality and upkeep**

- **SC-012**: 100% of finished chapters contain every required part and pass readability checks.
- **SC-013**: 100% of chapter smoke runs finish in under 10 minutes on a typical laptop, on all three major desktop operating systems.
- **SC-014**: 100% of finished chapters can be started alone, and every target in them is measured.
- **SC-015**: The contents page has no links to missing chapters, and every finished chapter was verified within the last 6 months.
- **SC-016**: 100% of components in the core path and default capstone allow commercial use.

## Assumptions

**Choices confirmed by the project owner (2026-12-24)**

- **One 24 GB GPU is the main target.** A laptop track (16 GB memory, no GPU) and a track for one node with eight data-center GPUs are also offered, as in Omni-from-Scratch.
- **Everything in the core path allows commercial use.** The planned license is a permissive one for code and an attribution license for text, as in Omni-from-Scratch.
- **The baseline capstone generates shape only.** Materials are included at the pro size and optional at baseline, because adding them could break the 24-hour budget.
- **The final capstone uses the sparse-voxel design at every size,** because it supports fine detail and materials. VecSet is taught first and has its own milestone model.

**Scope**

- **In scope:** single objects from one image.
- **Out of scope for version 1:** a live demo hosted by the project, full scenes, animation and rigging, text-only input, video lectures, and models that compete with commercial products. Text input works indirectly by first making an image with another tool.
- **"From scratch"** means the learner writes and understands the core parts. General numerical and deep-learning tools are still used.

**Audience and content**

- Learners know basic Python. No deep-learning or 3D graphics knowledge is assumed.
- Text is in simple English.
- The code uses Python and plain PyTorch, matching the reference project. Final tool choices belong to the planning phase.

**Data**

- Early chapters use shapes generated from simple formulas, so they need no download or license.
- Later chapters use openly licensed objects that allow commercial use. The dataset and categories are chosen during planning, after checking per-object licenses.

**Delivery**

- Releases follow this order, each useful on its own:
  1. Chapters 00–07 (MVP), including the pilot and the end-to-end pipeline.
  2. Chapters 08–11.
  3. Chapters 12–17, after the baseline trial run.
  4. Chapters 18–23.
- Each release is tested with at least 10 learners who give short feedback on clarity, time and exercises.
- A release may be published before that test if it is clearly labelled **preview**. Its published chapters must already meet every rule for finished chapters, including one outside reader.
- The preview label is removed once the 10 learners' feedback has been reviewed. Work on the next release may start earlier, but that release cannot be marked finished until then.

**Dependencies**

- [docs/resources.md](../../docs/resources.md) is the starting reference list, checked on 2026-12-24.
- Trial runs and provided checkpoints need a budget for rented GPUs, set during planning.
