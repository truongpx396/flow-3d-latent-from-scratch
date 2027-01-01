# Frontier Watch

New papers about 3D generation appear every week. You do not have to read them all. This page shows how to find out quickly what a paper changes, and lists the four directions that matter most right now.

Last checked: 27 December 2026. We have read the papers named here, but not repeated their results. "They report" always means: measured by the authors.

## One question for every new paper

**Which part of the pipeline does it change?** Nearly every model in this field has the parts that you have built:

| Part | What you have built | Chapters |
|---|---|---|
| 1. Data | Clean shapes, distances, photos | 03 |
| 2. Autoencoder | Shapes become a small latent, and come back | 06, 09, 13 |
| 3. Condition | A photo tells the generator what to make | 11 |
| 4. Generator | Flow matching turns noise into a latent | 04, 07, 10, 14 |
| 5. Decoder and files | Surface, materials, splats | 02, 15, 16, 17 |

When you have found the part, three more questions tell you whether to read on:

1. **What stays the same?** Often four of the five parts do. Then you can compare the new part with your old one.
2. **What does it cost?** Look for the number of cards, the number of days and the number of objects. If they are missing, be careful.
3. **Can you try it?** Look for code, weights and the license. A paper without them is an idea, not a tool.

## The four directions

| Direction | Part it changes | The idea in one line |
|---|---|---|
| Without a latent | 2, the autoencoder disappears | The generator works on the shape itself |
| Refinement | A new part between 4 and 5 | A second model adds detail to a rough shape |
| Shapes in parts | 4, the generator | Several connected shapes come out instead of one |
| Learned triangles | 5, the decoder | A model lays the triangles or quads as an artist would |

## Without a latent

**What it changes:** part 2. The autoencoder is gone.

An autoencoder can only give back what it has stored. You saw this limit in chapters 09 and 21: no generator can be better than its autoencoder. So some researchers remove it.

- [Direct3D-V3](https://arxiv.org/abs/2611.26511) (November 2026) works directly on a grid of signed distances. An extra loss keeps the surface closed. A second loss compares rendered surfaces with real ones. It also guesses the camera of the photo.
- [PixGS](https://arxiv.org/abs/2607.01803) (July 2026) does the same for splats. It makes them directly, without a compressed form in between. They report 1 second for each object on a large card.

**What you can already do:** chapter 04 trains flow matching on numbers without any latent. Try it on a small grid of distances, and compare the memory with chapter 07.

**Still open:** a full grid is large. The question is whether the better detail is worth the higher cost.

## Refinement

**What it changes:** it adds a step after the generator. The other parts can stay.

The first model decides the rough form. The second one looks at the rough form and the photo, and adds detail in the right places. You know the idea from chapter 14, where the first stage chooses the blocks and the second one fills them.

- [UltraShape 1.0](https://arxiv.org/abs/2512.21185) (December 2025) refines a rough shape at fixed places in a grid. So the model does not have to find out *where* something is, only what it looks like. Code and weights are public. Its license does not apply in the European Union, the United Kingdom and South Korea.
- Direct3D-V3 also starts from a rough mesh.

**What you can already do:** put your chapter 10 result into the second stage of chapter 14.

**Still open:** a refiner cannot repair a wrong rough form. If a leg is missing, it stays missing.

## Shapes in parts

**What it changes:** part 4. The generator makes several shapes at the same time.

A game needs a car whose wheels can turn. Our models make one closed surface. These models make the parts one by one, but let them see each other:

- [PartCrafter](https://arxiv.org/abs/2506.05573) (June 2025, [code](https://github.com/wgsxm/PartCrafter) with MIT license) starts from the weights of TripoSG. Each part gets its own set of vectors. Some layers look inside one part, and others look across all parts.
- [OmniPart](https://arxiv.org/abs/2507.06165) (July 2025, [code](https://github.com/HKU-MMLab/OmniPart) with MIT license) first plans a box for each part, and then fills all boxes together.

**What you can already do:** with chapters 10 and 21, you know everything that PartCrafter builds on. The new pieces are a number for each part, and layers that look only inside one part.

**Still open:** training needs objects that are already divided into parts. Few data sets have them, and people do not agree on what a part is.

## Learned triangles

**What it changes:** part 5. A model decides where the triangles go.

Marching cubes gives thousands of small triangles. Artists use few, and lay them along the form. Chapter 16 simplifies a mesh with fixed rules. These models learn it from meshes made by artists. Most write a mesh like a text, one corner after the other:

- [Meshtron](https://arxiv.org/abs/2412.09548) (December 2024): up to 64,000 triangles, as they report. We found no public code from the authors.
- [Blocked and Patchified Tokenization (BPT)](https://arxiv.org/abs/2411.07025) (November 2024) makes the text about 75% shorter, as they report. [TreeMeshGPT](https://github.com/sail-sg/TreeMeshGPT) has the MIT license.
- [QuadGPT](https://arxiv.org/abs/2509.21420) (September 2025) writes quads directly. [QuadLink](https://arxiv.org/abs/2605.16813) (May 2026) first places points, and then links them to quads.

Others use the methods of this course instead of a text:

- [LATO.2](https://arxiv.org/abs/2607.10623) (July 2026, [code](https://github.com/LoHhhha/LATO.2) with MIT license) uses flow matching twice: first for the corners, then for the edges between them.
- [PartDiffuser](https://arxiv.org/abs/2511.18801) (November 2025) goes from part to part, and makes all triangles of one part together.

**What you can already do:** give your mesh from chapter 16 to one of these tools. They read points on a surface, and your mesh has them.

**Still open:** a single wrong corner can leave a hole. So check the result as in chapter 16.

## Where else is it moving?

- **Fewer steps:** chapter 19 shows the idea. [FLiTo](https://arxiv.org/abs/2612.29504) makes a shape in one step.
- **Finer grids:** [FILIGREE3D](https://arxiv.org/abs/2609.34900) works with 2,048 cells per side, as sparse voxels.
- **Vectors with a place:** [LATTICE](https://arxiv.org/abs/2512.03052) gives each vector a position, which is a bridge between chapters 09 and 13.

## Try the question yourself

Take the title and the first paragraph of these three papers. Which part does each one change?

1. [Dora](https://arxiv.org/abs/2412.17808)
2. [Pixal3D](https://arxiv.org/abs/2605.10922)
3. [FlashVDM](https://arxiv.org/abs/2503.16302)

<details markdown="1"><summary>Answers</summary>

1. The autoencoder. It takes more points near sharp edges, as in chapter 09.
2. The condition. It connects each place of the shape with the matching pixels of the photo.
3. The generator and the decoder. Both become faster, and the rest stays.

</details>

All licenses and further links are in [resources](resources.md). Check the license again before you use anything, because it can change.
