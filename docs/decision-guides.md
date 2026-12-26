# Decision Guides

You have a project, and several ways to build it. These guides help you choose. Each one starts with a short answer, and then shows the numbers behind it.

"Mesh or splats" and "build, fine-tune or use a finished model" follow with later chapters.

## Which way to store a shape?

**Short answer:** learn from distances near the surface, and hand over a mesh.

| You want to | Use | Why | Learn it in |
|---|---|---|---|
| Give a file to a game, a printer or a 3D program | A mesh | Every tool reads it | [Chapter 02](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch02_storing_shapes/README.md) |
| Train a network on closed shapes | Signed distances | Smooth numbers, and always a closed surface | [Chapter 03](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch03_training_data/README.md) |
| Do the same with fine detail | Distances only near the surface | The memory grows with the surface, not with the space around it | [Chapter 13](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch13_sparse_autoencoder/README.md) |
| Keep open surfaces, such as cloth or leaves | A dual grid | It needs no inside and no outside | [Chapter 13](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch13_sparse_autoencoder/README.md) |
| Feed a network that reads scans or points | Points | A scanner gives you points anyway | [Chapter 02](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch02_storing_shapes/README.md) |

Three questions that decide most cases:

1. **Is your shape closed?** A chair is. A curtain is not. Signed distances need an inside.
2. **How thin is the thinnest part?** It must be thicker than one cell. For a leg of 2 cm on a table of 2 m, you need at least 100 cells per side, better 200.
3. **Who uses the result?** Convert at the end. The format for learning and the format for the file may differ.

## Vector sets or sparse voxels?

Both are forms of the *latent*: the few numbers that the generator invents.

- **Vector set** (chapters 09 to 11): a fixed number of vectors without places. One model does everything.
- **Sparse voxels** (chapters 12 to 15): one token for each used block. The first model chooses the blocks, and the second one fills them.

**Short answer:** start with a vector set. Change to sparse voxels when you need sharp detail or materials, and when you have the graphics card to train them.

### What we measured

We trained both on the same 2,000 pieces of toy furniture, and gave them the same 48 photos of unseen objects.

| | Vector set (M3) | Sparse voxels in two stages |
|---|---|---|
| Training on a laptop | 8.0 minutes | 5.3 minutes |
| Numbers that the generator invents | 512 | About 1,600 |
| F-score of the autoencoder alone | 0.97 | 0.99 |
| F-score with the photo | 0.54 | 0.46 |
| Angle between the surfaces, smaller is better | 31° | 42° |

The vector set wins at this small size, and nearly twice the training steps did not change that. The sparse model keeps more detail in its autoencoder, but its generator is not good enough to use it.

This is one small test with toys. We have not compared both at full size yet. Many large open models with fine detail and materials use sparse voxels: see [resources](resources.md).

### How to choose

| Question | Vector set | Sparse voxels |
|---|---|---|
| How much work is it? | One generator, simple code | Two or three generators, and sparse operations |
| A small budget? | Good: gives whole shapes early | Weak: the first stage must be good before the second one helps |
| Sharp edges and fine detail? | They get rounded | Strong: detail has its place |
| Materials on the surface? | Needs a separate method | They lie on the same cells |
| Changing one part of a shape? | Hard: no vector belongs to a place | Possible: change some blocks and keep the others |
| Memory for a large object? | Always the same | Grows with the surface, so it varies |
| Open surfaces? | Only with special distances | Yes, with a dual grid |

### Test it yourself

Do not trust our table for your own objects. Train both with your data, with the same time, and compare them on the same unseen objects. [Chapter 14](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch14_two_stage/README.md) shows how.

Look at the pictures too. A single score cannot tell you if you prefer a smooth shape with a missing arm or a sharp one with a hole.
