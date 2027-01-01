# Resources: building a native 3D latent generator from scratch

Source material for a zero-to-pro guide on 3D VAEs, flow matching and mesh/splat decoders.
Last checked: **2026-12-31**.

**How this was checked.** Every link was opened, and every license was read from GitHub or Hugging Face, on 2026-12-31. Training scripts were looked up on 2026-12-24, and arXiv IDs were matched to their titles. No code of others was run, except for TripoSG, DINOv2 and the tools that our lessons use. Benchmark claims are the authors' own. A [monthly report](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/CONTRIBUTING.md#keeping-the-course-current) repeats the check of links and licenses. Items marked 💡 are recommendations made for this guide, not sourced facts.

## Contents

1. [Start here](#1-start-here)
2. [The big picture](#2-the-big-picture)
3. [Open-source models: what you can train](#3-open-source-models-what-you-can-train)
4. [Learning path](#4-learning-path)
5. [Datasets](#5-datasets)
6. [Tools](#6-tools)
7. [What training costs](#7-what-training-costs)
8. [Efficiency techniques](#8-efficiency-techniques)
9. [Turning latents into usable assets](#9-turning-latents-into-usable-assets)
10. [Evaluation](#10-evaluation)
11. [License traps](#11-license-traps)
12. [Proposed guide outline](#12-proposed-guide-outline)
13. [Open questions](#13-open-questions)

---

## 1. Start here

If you only use eight things, use these.

| # | Resource | Why |
|---|---|---|
| 1 | [MIT 6.S184, 2026 edition](https://diffusion.csail.mit.edu/2026/) | Free lectures, notes and three Colab labs. You build a latent diffusion model from scratch. |
| 2 | [minRF](https://github.com/cloneofsimo/minRF) | Tiny, readable rectified-flow transformer. The best code to read before any 3D repo. |
| 3 | [Building Large 3D Generative Models, part 1: data](https://hwan-h-heo.github.io/blogs/posts/building-large-3d-generative-model-1-data-pre-processing) and [part 2: VAE and DiT](https://hwan-h-heo.github.io/blogs/posts/building-large-3d-generative-model-2-vae-and-dit-deep-dive) | The closest existing write-up to the guide we want. Covers watertight meshes, sampling, VecSet and sparse voxels. |
| 4 | [3DShape2VecSet](https://github.com/1zb/3DShape2VecSet) | Small codebase with both stages: autoencoder, then diffusion. Good first real 3D model. |
| 5 | [Dora](https://github.com/Seed3D/Dora) | VAE training code, plus a README full of practical training tips. |
| 6 | [Step1X-3D](https://github.com/stepfun-ai/Step1X-3D) | VAE, DiT, LoRA and texture training in one Apache-2.0 repo. |
| 7 | [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) | The main reference for sparse voxels. MIT license, with data toolkit, VAE training and flow training. |
| 8 | [Fine-tuning TRELLIS.2 with LoRA](https://huggingface.co/blog/3d-lora-finetuning) | A realistic single-GPU project on a large model, with [code](https://github.com/suvadityamuk/trellis2-finetuning). |

## 2. The big picture

Most systems here follow the same recipe:

```text
raw mesh ─► clean + convert ─► 3D VAE encoder ─► latent tokens
                                                     │
image ─► DINO features ─► flow-matching transformer ◄┘  (learns noise ─► latent)
                                     │
                          3D VAE decoder ─► mesh or splats ─► cleanup, UVs, PBR textures ─► GLB
```

- **3D VAE:** compresses a shape into a small set of numbers and can rebuild the shape from them.
- **Flow matching:** trains a network to predict the direction from random noise to real data. To generate, follow that direction in small steps.
- **DiT:** the transformer that makes that prediction.
- **Decoder / converter:** turns the finished latent into something a renderer or game engine can load.

### The two main latent designs

| | VecSet | Sparse voxels |
|---|---|---|
| Idea | An unordered set of vectors describes the whole shape | Tokens sit at grid cells near the surface |
| Strength | Very compact, simple transformer | Fine local detail, easy to attach materials |
| Weakness | Fine detail is harder; tokens have no fixed location | Many tokens; needs sparse operations |
| Typical stages | One shape stage | First predict occupied cells, then fill in detail |
| Examples | 3DShape2VecSet, CLAY, Dora, TripoSG, Hunyuan3D 2.x, Step1X-3D | XCube, TRELLIS, TRELLIS.2, Direct3D-S2, Sparc3D |

💡 Teach VecSet first, because it needs no custom sparse CUDA code. Then teach sparse voxels.

### Corrections to the starting brief

The original summary is right about the main idea. The guide should be more careful on four points:

1. **Closed products are not fully documented.** Tripo, Rodin and Meshy do not publish their current production architecture. The closest public evidence is related research: [TripoSG](https://arxiv.org/abs/2502.06608) from Tripo's team, and [CLAY](https://arxiv.org/abs/2406.13897), linked to Rodin.
2. **Clean topology does not come free.** Latent decoders usually give dense triangle meshes. Artist-style or quad topology is normally a separate step (see [section 9](#9-turning-latents-into-usable-assets)).
3. **Multi-view diffusion is not dead.** It is still used for *textures*, for example in Step1X-3D. TRELLIS.2 instead generates PBR materials natively in 3D.
4. **The VAE itself is now being questioned.** [Direct3D-V3](https://arxiv.org/abs/2611.26511) (Nov 2026) removes it and runs diffusion directly on SDF voxels, starting from a coarse mesh.

## 3. Open-source models: what you can train

"Open source" often means inference only. This table separates the two.

### Training code available

| Repo | Latent | What you can train | License |
|---|---|---|---|
| [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) · [paper](https://arxiv.org/abs/2512.14692) | Sparse voxel (O-Voxel) | Shape and texture VAEs, all flow stages, data toolkit | MIT |
| [TRELLIS](https://github.com/microsoft/TRELLIS) · [paper](https://arxiv.org/abs/2412.01506) | Sparse voxel (SLAT) | VAEs and flow models; decodes to splats, radiance fields or meshes | MIT |
| [Pixal3D](https://github.com/TencentARC/Pixal3D) · [paper](https://arxiv.org/abs/2605.10922) | Sparse voxel | Flow stages with pixel-aligned image conditioning, data toolkit | MIT |
| [Step1X-3D](https://github.com/stepfun-ai/Step1X-3D) · [paper](https://arxiv.org/abs/2505.07747) | VecSet | VAE, DiT, LoRA, multi-view texture model | Apache-2.0 |
| [Dora](https://github.com/Seed3D/Dora) · [paper](https://arxiv.org/abs/2412.17808) | VecSet | VAE | Apache-2.0 |
| [3DShape2VecSet](https://github.com/1zb/3DShape2VecSet) · [paper](https://arxiv.org/abs/2301.11445) | VecSet | Autoencoder and class-conditional diffusion | MIT file; README says academic use only |
| [VecSetX](https://github.com/1zb/VecSetX) | VecSet | Modernised autoencoder (SDF output, no KL weight to tune) | MIT |
| [HY3D-Bench baseline](https://github.com/Tencent-Hunyuan/HY3D-Bench) · [paper](https://arxiv.org/abs/2602.03907) | VecSet | 832M-parameter DiT, using the existing Hunyuan VAE | Tencent community |
| [Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) · [paper](https://arxiv.org/abs/2506.15442) | VecSet | Shape DiT and PBR paint model. I found no VAE training config. | Tencent community |
| [PartCrafter](https://github.com/wgsxm/PartCrafter) · [paper](https://arxiv.org/abs/2506.05573) | VecSet | Part-aware DiT, starting from TripoSG | MIT |
| [UltraShape 1.0](https://github.com/PKU-YuanGroup/UltraShape-1.0) · [paper](https://arxiv.org/abs/2512.21185) | Refinement stage | Refinement VAE and DiT | Tencent community |
| [3DTopia-XL](https://github.com/3DTopia/3DTopia-XL) · [paper](https://arxiv.org/abs/2409.12957) | Primitives | Fitting, VAE and DiT, with PBR | Apache-2.0 |
| [XCube](https://github.com/nv-tlabs/XCube) · [paper](https://arxiv.org/abs/2312.03806) | Sparse voxel hierarchy | VAE and diffusion; has ShapeNet configs | NVIDIA, non-commercial |
| [LiTo](https://github.com/apple-aiml-research/ml-lito) and [FLiTo](https://github.com/apple-aiml-research/ml-flito) · [paper](https://arxiv.org/abs/2612.29504) | Surface light field | Tokenizer, generator, one-step distillation | Apple; FLiTo weights are research-only |

### Inference only, or no training script found

| Repo | Use it for | License |
|---|---|---|
| [TripoSG](https://github.com/VAST-AI-Research/TripoSG) | Clean VecSet model code. Runs with 8 GB VRAM. | MIT |
| [Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3) | VAE-free approach. Training code is on its to-do list. | MIT (default pipeline also uses a research-licensed Qwen model) |
| [VecShape](https://github.com/DreamTechAI/VecShape) | Coarse mesh generator that feeds Direct3D-V3 | MIT |
| [Direct3D-S2](https://github.com/DreamTechAI/Direct3D-S2) · [paper](https://arxiv.org/abs/2505.17412) | Sparse attention at high resolution | MIT |
| [Hi3D v1.0](https://github.com/hi3d-official/Hi3Dv1.0) | Refining a coarse mesh; built on [Sparc3D](https://arxiv.org/abs/2505.14521) | Custom; check |
| [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) · [paper](https://arxiv.org/abs/2511.16624) | Real photos with clutter and occlusion | SAM License |
| [TripoSF / SparseFlex](https://github.com/VAST-AI-Research/TripoSF) · [paper](https://arxiv.org/abs/2503.21732) | VAE for open surfaces | MIT |

### If you are on a Mac

The official TRELLIS.2 code is tested only on Linux and needs an NVIDIA GPU with at least 24 GB. For inference on Apple silicon, see the community port [trellis2-mlx](https://github.com/gtrg55/trellis2-mlx) or the FLiTo demo. 💡 Do serious training on a rented NVIDIA GPU.

## 4. Learning path

### Stage 0: 3D basics

- [Hugging Face ML for 3D course](https://huggingface.co/learn/ml-for-3d-course/unit0/introduction): gentle introduction.
- [Inigo Quilez: distance functions](https://iquilezles.org/articles/distfunctions/): shapes as simple formulas. 💡 Also a free source of toy training data.
- [SDFs and the Eikonal equation](https://hwan-h-heo.github.io/blogs/posts/sdf-and-eikonal-equation) and [generalized winding numbers](https://hwan-h-heo.github.io/blogs/posts/generalized-winding-number): the math behind inside/outside tests.
- [Filament PBR guide](https://google.github.io/filament/Filament.md.html): base color, metallic and roughness explained.
- [Scene representations course (inverse graphics)](https://scenerepresentations.org/courses/inverse-graphics/): deeper background.

### Stage 1: flow matching

- [MIT 6.S184](https://diffusion.csail.mit.edu/2026/) and its [lecture notes](https://arxiv.org/abs/2506.02070): main course.
- [Cambridge MLG: introduction to flow matching](https://mlg.eng.cam.ac.uk/blog/2024/01/20/flow-matching.html): visual and careful.
- [Flow With What You Know](https://drscotthawley.github.io/blog/posts/FlowModels.html): easiest starting point, little math.
- [Diffusion meets flow matching](https://diffusionflow.github.io/): shows how the two are related.
- [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264) with the [flow_matching library](https://github.com/facebookresearch/flow_matching) (non-commercial).
- [TorchCFM](https://github.com/atong01/conditional-flow-matching): MIT-licensed alternative.

### Stage 2: latents and transformers

- [Generative modelling in latent space](https://sander.ai/2025/04/15/latents.html) by Sander Dieleman: the best explanation of *why* latents work.
- [Latent Diffusion](https://arxiv.org/abs/2112.10752), [DiT](https://arxiv.org/abs/2212.09748), [SiT](https://arxiv.org/abs/2401.08740) and [Stable Diffusion 3](https://arxiv.org/abs/2403.03206).
- [Reconstruction vs. Generation](https://arxiv.org/abs/2501.01423): why a better VAE can make generation harder.

### Stage 3: 3D VAEs

- [3DShape2VecSet](https://arxiv.org/abs/2301.11445), then [Dora](https://arxiv.org/abs/2412.17808): the basic design, then better sampling near sharp edges.
- [XCube](https://arxiv.org/abs/2312.03806), [TRELLIS](https://arxiv.org/abs/2412.01506), then [TRELLIS.2](https://arxiv.org/abs/2512.14692): the sparse-voxel line.
- [CUHK tutorial slides, Oct 2025](https://yg256li.github.io/files/3DGenTutorial.pdf): datasets, VAEs, shape and texture models side by side.

### Stage 4: full 3D generators

- [CLAY](https://arxiv.org/abs/2406.13897) and [TripoSG](https://arxiv.org/abs/2502.06608): scaling recipes. TripoSG is especially clear about its training steps.
- [Hunyuan3D 2.0](https://arxiv.org/abs/2501.12202) and [2.1](https://arxiv.org/abs/2506.15442): shape plus texture.
- [LATTICE](https://arxiv.org/abs/2512.03052): adds location to VecSet tokens, bridging the two designs.
- [Seed3D 1.0](https://arxiv.org/abs/2510.19944) and [ShapeGen](https://arxiv.org/abs/2511.20624): more system and design comparisons.

### Papers and books behind single lessons

- [Dual Contouring of Hermite Data](https://www.cs.rice.edu/~jwarren/papers/dualcontour.pdf): surfaces with sharp edges (chapter 13).
- [Submanifold Sparse Convolutional Networks](https://arxiv.org/abs/1711.10275) and [FlexGEMM](https://jeffreyxiang.github.io/en/blogs/flexgemm): work only where the surface is (chapter 12).
- [Physically Based Rendering](https://pbr-book.org/) and [the glTF 2.0 standard](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html): how light meets a material, and how a file stores it (chapters 15, 16 and 22).
- [Surface Simplification Using Quadric Error Metrics](https://www.cs.cmu.edu/~garland/Papers/quadrics.pdf): fewer triangles, nearly the same shape (chapter 16).
- [Progressive distillation](https://arxiv.org/abs/2202.00512): a fast student learns from a slow teacher (chapter 19).
- [Scaling laws for neural language models](https://arxiv.org/abs/2001.08361): guess the loss of a larger model from small ones (chapter 20).
- [LoRA](https://arxiv.org/abs/2106.09685): teach a large model with small extra matrices (chapter 21).
- [Modded-NanoGPT](https://github.com/KellerJordan/modded-nanogpt): the speedrun for text models that inspired our leaderboard (chapter 23). MIT.

### Stage 5: current frontier

- [FILIGREE3D](https://arxiv.org/abs/2609.34900): sparse latents at 2048³ resolution.
- [Direct3D-V3](https://arxiv.org/abs/2611.26511): no VAE.
- [FLiTo](https://arxiv.org/abs/2612.29504): one-step image-to-3D.
- [LATO.2](https://arxiv.org/abs/2607.10623): flow matching directly on mesh vertices and edges.
- [PixGS](https://arxiv.org/abs/2607.01803): splats without a latent.
- [OmniPart](https://arxiv.org/abs/2507.06165) ([code](https://github.com/HKU-MMLab/OmniPart), MIT): plans a box for each part, then fills all boxes.
- [Frontier watch](frontier.md) sorts these by the part of the pipeline that they change.

### Surveys and running lists

- [3D Shape Generation: A Survey](https://arxiv.org/abs/2506.22678)
- [Recent Advances in 3D Object and Scene Generation](https://arxiv.org/abs/2504.11734)
- [Awesome-AIGC-3D](https://github.com/hitcslj/Awesome-AIGC-3D) and [Awesome-Text-to-3D](https://github.com/yyeboah/Awesome-Text-to-3D): both updated in the last two months.

## 5. Datasets

| Dataset | Size | Best for | License and access |
|---|---|---|---|
| Procedural SDF shapes 💡 | Unlimited | First VAE and flow model, no download | Yours |
| [ShapeNetCore](https://huggingface.co/datasets/ShapeNet/ShapeNetCore) | Classic category set | First real-data training | Custom terms; manual approval |
| [TRELLIS-500K](https://huggingface.co/datasets/JeffreyXiang/TRELLIS-500K) | 500K filtered asset list | Serious training with TRELLIS tools | List is MIT; assets keep their own licenses |
| [Step1X-3D list](https://huggingface.co/datasets/stepfun-ai/Step1X-3D-obj-data) | 800K filtered IDs | VecSet training | List is Apache-2.0; assets keep their own |
| [HY3D-Bench](https://huggingface.co/datasets/tencent/HY3D-Bench) | 252K full objects (~11 TB), 240K part-level, 125K synthetic | Skipping mesh cleanup: already watertight, sampled and rendered | Tencent community |
| [TexVerse](https://huggingface.co/datasets/YiboZhang2001/TexVerse) | 858K models, 158K with PBR | Texture and material training; [1K version](https://huggingface.co/datasets/YiboZhang2001/TexVerse-1K) available | ODC-BY; assets keep their own |
| [Objaverse-XL](https://huggingface.co/datasets/allenai/objaverse-xl) | 10M+ | Raw source; needs heavy filtering | ODC-BY; assets keep their own |
| [ABO](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) | 7,953 product models, mostly furniture and home goods | Clean, real-world PBR training data | CC BY 4.0; open download |
| [HSSD](https://huggingface.co/datasets/hssd/hssd-models) | Indoor objects | Extra furniture and decor | CC BY-NC 4.0; gated |
| [Dora-Bench](https://huggingface.co/datasets/aruichen/Dora-bench-256) | Benchmark | Testing VAE reconstruction | CC BY 4.0 |

Data preparation code: [TRELLIS.2 data toolkit](https://github.com/microsoft/TRELLIS.2/blob/main/data_toolkit/README.md) (sparse voxels), Step1X-3D's `watertight_and_sampling.py` (VecSet), and [sdf_gen](https://github.com/1zb/sdf_gen) (the original VecSet pipeline).

## 6. Tools

| Job | Tools | License |
|---|---|---|
| Load and inspect meshes | [trimesh](https://github.com/mikedh/trimesh), [Polyscope](https://github.com/nmwsharp/polyscope), [PyVista](https://github.com/pyvista/pyvista), [Open3D](https://github.com/isl-org/Open3D) | MIT |
| Make watertight, sample, compute SDF | [point-cloud-utils](https://github.com/fwilliams/point-cloud-utils), [cubvh](https://github.com/ashawkey/cubvh) | MIT |
| Compute distances and winding numbers | [libigl](https://github.com/libigl/libigl) (a reference in our tests) | MPL-2.0; its separate `copyleft` part is GPL |
| Combine and repair solid meshes | [Manifold](https://github.com/elalish/manifold) | Apache-2.0 |
| Render training images | [BlenderProc](https://github.com/DLR-RM/BlenderProc), [Blender Python API](https://docs.blender.org/api/current/) | GPL. The license covers the tools, not the pictures that they make. |
| Render training images | [Mitsuba 3](https://github.com/mitsuba-renderer/mitsuba3) (a reference in our tests) | BSD-3-Clause |
| Differentiable rendering | [Kaolin](https://github.com/NVIDIAGameWorks/kaolin) | Apache-2.0 |
| Differentiable rendering | [PyTorch3D](https://github.com/facebookresearch/pytorch3d) | BSD-3-Clause |
| Differentiable rendering | [nvdiffrast](https://github.com/NVlabs/nvdiffrast) | NVIDIA, research or evaluation only |
| Sparse convolution | [FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM) (used by TRELLIS.2) | MIT |
| Sparse convolution | [spconv](https://github.com/traveller59/spconv), [fVDB](https://github.com/openvdb/fvdb-core) | Apache-2.0 |
| Field to mesh | [PyMCubes](https://github.com/pmneila/PyMCubes) | BSD-3-Clause |
| Field to mesh | [FlexiCubes](https://github.com/nv-tlabs/FlexiCubes), [FaithC](https://github.com/Luo-Yihao/FaithC) | Apache-2.0 |
| Mesh cleanup and UVs | [CuMesh](https://github.com/JeffreyXiang/CuMesh), [xatlas](https://github.com/jpcy/xatlas) | MIT |
| Reduce the number of triangles | [fast-simplification](https://github.com/pyvista/fast-simplification) | MIT |
| Gaussian splats | [gsplat](https://github.com/nerfstudio-project/gsplat) | Apache-2.0 |
| View and edit splats | [SuperSplat](https://github.com/playcanvas/supersplat) ([online editor](https://superspl.at/editor)), [Spark](https://github.com/sparkjsdev/spark) | MIT |
| Remove the background of a photo | [BiRefNet](https://github.com/ZhengPeng7/BiRefNet), run with [ONNX Runtime](https://github.com/microsoft/onnxruntime) | MIT |
| Image encoder | [DINOv2](https://github.com/facebookresearch/dinov2) | Apache-2.0 |
| Image encoder | [DINOv3](https://github.com/facebookresearch/dinov3) | Custom; gated weights |
| Training at scale | [Accelerate](https://github.com/huggingface/accelerate), [Diffusers](https://github.com/huggingface/diffusers) | Apache-2.0 |
| View and check output | [model-viewer](https://github.com/google/model-viewer), [glTF Validator](https://github.com/KhronosGroup/glTF-Validator) ([try it online](https://github.khronos.org/glTF-Validator/)) | Apache-2.0 |

## 7. What training costs

Published figures, so learners know what is realistic. GPU-days are GPUs × days.

| Run | Hardware and time | About |
|---|---|---|
| [TRELLIS.2 LoRA, 179 shoes](https://huggingface.co/blog/3d-lora-finetuning) | 1 × A100 80 GB, 7.2 h + 3.6 h | 0.45 GPU-days |
| [Dora VAE](https://arxiv.org/abs/2412.17808), ~400K meshes | 32 × A100, 2 days | 64 GPU-days |
| Dora image-to-3D model, 0.39B | 32 × A100, 3 days | 96 GPU-days |
| [FILIGREE3D](https://arxiv.org/abs/2609.34900) | 16 × H20, 10 days | 160 GPU-days |
| [TripoSG VAE](https://arxiv.org/abs/2502.06608) | 32 × A100, ~12 days | 384 GPU-days |
| TripoSG flow model, up to 4B | 160 × A100, ~3 weeks | 3,360 GPU-days |
| [CLAY](https://arxiv.org/abs/2406.13897), as reported by TripoSG | 256 × A800, 15 days | 3,840 GPU-days |

TRELLIS.2 used 16 H100s for its VAEs and 32 H100s for each 1.3B DiT. I did not find the total time.

**What this means:** training a general-purpose model from scratch is a cluster job. The guide should promise a *small* from-scratch model, then fine-tuning of a large one.

## 8. Efficiency techniques

| Technique | Why it helps | Source |
|---|---|---|
| Compact latents | TRELLIS.2 fits a textured 1024³ asset in ~9.6K tokens with 16× downsampling. | [TRELLIS.2](https://arxiv.org/abs/2512.14692) |
| Start with few tokens, then grow | Dora calls this crucial. It warms up at 256 tokens. Hunyuan's small model starts at 512. | [Dora README](https://github.com/Seed3D/Dora) |
| Sample points near sharp edges | Keeps detail that uniform sampling misses. | [Dora](https://arxiv.org/abs/2412.17808) |
| Precompute latents and image features | Avoids re-encoding every step. TRELLIS.2 trains from stored latents. | [Data toolkit](https://github.com/microsoft/TRELLIS.2/blob/main/data_toolkit/README.md) |
| bf16 instead of fp16 | Dora reports more stable DiT training. | [Dora README](https://github.com/Seed3D/Dora) |
| Focus on middle timesteps | Used by SD3 and TripoSG. TRELLIS.2's released shape config samples uniformly, so test both. | [SD3](https://arxiv.org/abs/2403.03206), [config](https://github.com/microsoft/TRELLIS.2/blob/main/configs/gen/slat_flow_img2shape_dit_1_3B_512_bf16.json) |
| Windowed or sparse attention | Cuts the cost of large voxel grids. | [Direct3D-S2](https://arxiv.org/abs/2505.17412), [Ultra3D](https://arxiv.org/abs/2507.17745) |
| Align features with a pretrained encoder | Speeds up DiT training on images. | [REPA](https://arxiv.org/abs/2410.06940) |
| Muon optimizer | Direct3D-V3 reports faster convergence and better meshes. | [Muon](https://github.com/KellerJordan/Muon), [Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3) |
| Few-step distillation | Cuts 25 or more steps to between 1 and 5. | [FlashVDM](https://arxiv.org/abs/2503.16302), [MDT-dist](https://arxiv.org/abs/2509.04406), [MeanFlow](https://arxiv.org/abs/2505.13447), [FLiTo](https://arxiv.org/abs/2612.29504) |
| Faster sparse inference | Custom GPU kernels and skipping wasted attention. | [Practical write-up](https://hwan-h-heo.github.io/blogs/posts/optimizing-sparse-3d-generation-inference) |

**Common trap:** Dora advises against positional encoding on VecSet latents, because the tokens have no order. Sparse voxel tokens do have a position, and TRELLIS.2 uses rotary encoding for them.

## 9. Turning latents into usable assets

**Dense mesh.** Marching Cubes is the simplest option. FlexiCubes and O-Voxel's dual grid preserve sharp features better. O-Voxel also handles open surfaces.

**Artist-style low-poly mesh.**

- [LATO.2](https://github.com/LoHhhha/LATO.2): flow matching for vertices, then edges. MIT, about 8 GB VRAM. Inference only.
- [MeshAnything V2](https://github.com/buaacyw/MeshAnythingV2): autoregressive, with training code. Non-commercial.
- [BPT](https://github.com/Tencent-Hunyuan/bpt): compact mesh tokens. Tencent community license.
- [TreeMeshGPT](https://github.com/sail-sg/TreeMeshGPT): MIT.
- [PartDiffuser](https://arxiv.org/abs/2511.18801): part by part, with all triangles of one part together. Paper only.
- [Meshtron](https://arxiv.org/abs/2412.09548): influential NVIDIA paper on meshes with up to 64K faces.

**Quads.** [Instant Meshes](https://github.com/wjakob/instant-meshes) and [QuadriFlow](https://github.com/hjwdzh/QuadriFlow) are classic non-AI tools. [QuadLink](https://github.com/Graphic-Kiliani/QuadLink) is a 2026 learned method with no license file yet. [QuadGPT](https://arxiv.org/abs/2509.21420) writes quads one after the other. Background: [quad remeshing explained](https://hwan-h-heo.github.io/blogs/posts/quad-remesh).

**Splats.** TRELLIS decodes the same latent to Gaussians or a mesh, which makes it the best teaching example. The original method is [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079).

**Textures.** Two routes: native 3D materials (TRELLIS.2) or multi-view painting ([MV-Adapter](https://github.com/huanngzh/MV-Adapter), Hunyuan3D-2.1 paint).

**Rigging.** [UniRig](https://github.com/VAST-AI-Research/UniRig) (MIT).

## 10. Evaluation

Test the VAE and the generator separately. A generator cannot produce detail its VAE cannot rebuild.

| Question | Measure | Resource |
|---|---|---|
| Does the VAE rebuild shapes well? | Chamfer distance, F-score, normal error | [Dora-Bench](https://huggingface.co/datasets/aruichen/Dora-bench-256) (includes sharp-edge tests) |
| Does the output match the image? | 3D-to-image similarity | [Uni3D](https://github.com/baaivision/Uni3D), [ULIP](https://github.com/salesforce/ULIP) (archived) |
| Do people prefer it? | Side-by-side votes | [3D Arena](https://arxiv.org/abs/2506.18787), [3DGen-Bench](https://arxiv.org/abs/2503.21745) |
| Can it be used? 💡 | Holes, non-manifold edges, face count, UV overlap, VRAM, seconds per asset | trimesh, glTF Validator |

Two papers explain the scores of chapter 18. [What do single-view 3D reconstruction networks learn?](https://arxiv.org/abs/1905.03678) shows why the F-score is a fair choice. [PointFlow](https://arxiv.org/abs/1906.12320) compares whole sets of shapes.

Uni3D and ULIP mostly measure meaning, not precise geometry. Always look at untextured renders too, because textures hide bad geometry.

## 11. License traps

This is a summary, not legal advice. Read the license before shipping anything.

- **Tencent community license** (Hunyuan3D, HY3D-Bench, BPT, UltraShape): does not apply in the EU, UK or South Korea. Products above 1M monthly users need separate permission.
- **nvdiffrast and nvdiffrec:** NVIDIA licenses for research or evaluation use. MIT projects such as TRELLIS.2 depend on them, so the *full pipeline* is not simply MIT.
- **XCube, MeshAnything, flow_matching:** non-commercial.
- **DINOv3:** gated, with its own terms. TRELLIS.2 uses it. DINOv2 is Apache-2.0.
- **RMBG background removal:** non-commercial, and bundled in some demos.
- **Asset lists:** a permissive list does not relicense the 3D models it points to.

💡 For a guide others can reuse, prefer MIT/Apache code, DINOv2, gsplat and procedural or openly licensed data.

## 12. Proposed guide outline

> **Superseded:** the current chapter list is the Chapter Map in [the specification](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/specs/001-3d-latent-curriculum/spec.md). This table is the early sketch.

💡 This whole section is a suggestion. Hardware figures are planning estimates and must be tested before publishing.

| Part | Learner builds | Main sources | Hardware |
|---|---|---|---|
| 1. Flow matching in 2D | Noise turns into two moons, in under 100 lines | MIT labs, Flow Matching Guide | CPU |
| 2. Image DiT | Small conditional model with guidance | minRF | Laptop or free GPU |
| 3. 3D data | SDFs, watertight meshes, sampling, viewing | Heo part 1, Quilez | CPU |
| 4. Tiny dense 3D latent model | 32³ SDF VAE + flow model on procedural shapes | Our own code | One consumer GPU |
| 5. VecSet model | Point cloud to vector set to SDF, then a DiT | 3DShape2VecSet, VecSetX, Dora | One 24 GB GPU, small config |
| 6. Image conditioning | DINOv2 features, cross-attention, guidance | TripoSG, Step1X-3D | One 24 GB GPU |
| 7. Sparse voxels | Structure stage, then detail stage | TRELLIS, TRELLIS.2 | 24 GB or more |
| 8. Real assets | Mesh cleanup, UVs, PBR, GLB and splats | O-Voxel, xatlas, gsplat | One GPU |
| 9. Fine-tune a large model | LoRA on your own objects | Hugging Face guide | A100 80 GB, about 11 h |
| 10. Go pro | Distillation, multi-GPU training, evaluation, scaling plan | FlashVDM, FLiTo, HY3D-Bench | Rented GPUs |

Part 4 is the gap worth filling. I found papers and large repos, but no beginner-friendly tutorial that trains a small 3D VAE *and* a flow model end to end.

Each part should include one runnable script, one picture of the expected result, one "overfit a single shape first" check, and a short list of common failures.

## 13. Open questions

- **Which GPU will learners have?** This decides the model sizes in parts 5 to 7.
- **Can learners use the output commercially?** If yes, avoid the items in section 11.
- **Will Direct3D-V3 training code appear?** If it does, VAE-free generation may deserve its own chapter.
- **Does the TRELLIS.2 LoRA result hold up?** The post reports F-score rising from 0.276 to 0.803, but on only nine test objects.
- **Not checked here:** closed-product quality, current leaderboard rankings, and whether each repo installs cleanly today.
