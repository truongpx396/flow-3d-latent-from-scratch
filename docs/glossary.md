# Glossary

Every new term is **bold** where a lesson uses it for the first time. The last column names that lesson.

| Term | Meaning | First used |
|---|---|---|
| active cell | A cell of a grid that is kept because the surface runs through it or close to it. | [ch12] |
| adaptive layer normalization (adaLN) | Steering a block with a scale, a shift and a gate made from the time and the label. | [ch05] |
| attention | A step in which every token looks at all others, and mixes what it finds. | [ch05] |
| autoencoder | Two networks that learn together: one squeezes a shape, the other rebuilds it. | [ch06] |
| automatic differentiation | The way PyTorch finds all gradients: it records every calculation and walks back through it. | [ch01] |
| baked-in light | Light and shadow of a photo that were stored as part of the color. The object then looks wrong in any other light | [ch15] |
| base color | How much red, green and blue light a material sends back. It does not depend on the light around it | [ch15] |
| batch | A group of examples that is processed together. | [ch01] |
| bf16 | A number format with 16 bits. It has few digits, but it can hold very large and very small numbers. | [ch08] |
| bootstrap | A way to find the range of an average: draw from your own results again and again, with repeats, and see how much the average changes. | [ch18] |
| brick | A small cube of cells that is stored as one row of a sparse list | [ch13] |
| broadcasting | Stretching a small tensor so that it fits a large one. | [ch01] |
| compiling | Translating a network into fewer, larger steps before it runs. | [ch08] |
| condition | Extra information that steers the result, such as a label or a photo. | [ch04] |
| convolution | A small window that slides over a grid and mixes the cells below it. | [ch06] |
| covariance | A small table that says how wide a soft blob is in every direction, and how it is turned. | [ch17] |
| cross-attention | Attention from one list of tokens to another, such as from a shape to a photo. | [ch05] |
| data leak | Test shapes, or near copies of them, that are also in the training split. | [ch03] |
| data pack | One folder with everything that training needs: distances, points, views and a report. | [ch03] |
| dataset card | A short description of a dataset: source, licenses, counts, filters and known problems. | [ch03] |
| decoder | The half of an autoencoder that turns a code back into a shape. | [ch06] |
| depth map | A picture that stores the distance to the camera at each pixel. | [ch02] |
| detail stage | The second of two stages. It makes one token for each block that the structure uses | [ch14] |
| diffusion | A family of models that also turn noise into data, usually along a curved path. A close relative of flow matching. | [ch04] |
| diffusion transformer (DiT) | A transformer that turns noisy tokens into clean ones, steered by the time. | [ch05] |
| distance grid | A grid that stores the signed distance to the surface in every cell. | [ch02] |
| distillation | Training a fast model, the student, with the help of a slow one, the teacher. | [ch19] |
| domain gap | The difference between the data a model learned from and the data it meets later | [ch11] |
| dual grid | A way to store a surface by the grid lines that it crosses, with one point for each cell. It needs no inside | [ch13] |
| encoder | The half of an autoencoder that turns a shape into a short code. | [ch06] |
| Euler's method | The plainest way to follow arrows: look at the arrow where you are, take a short step, repeat. | [ch04] |
| F-score | How well two surfaces agree: the share of points of each that lie very close to the other. 1 is perfect. | [ch06] |
| faces | The triangles of a mesh. Each one names three vertices by number. | [ch02] |
| farthest point sampling (FPS) | Picking points one by one, each as far as possible from those already chosen. | [ch02] |
| fine-tuning | Teaching a finished model something new with a small collection of examples. | [ch21] |
| fingerprint | A short text that changes when the data or weights behind it change. | [ch08] |
| flow matching | Training a network to predict the arrow that leads from noise to data. | [ch04] |
| generator | The part that turns noise into a new shape. | [ch00] |
| glTF binary (GLB) | A file with triangles, materials and pictures in one piece. Browsers and most 3D programs can open it. | [ch16] |
| gradient | How fast the loss changes when a weight grows. Also called the slope. | [ch01] |
| gradient accumulation | Adding up the gradients of several small batches before one step. | [ch08] |
| gradient checkpointing | Throwing away the results inside a block, and calculating them again in the backward pass. It saves memory and costs time. | [ch08] |
| grid | A block of cells, like stacked boxes, with one number per cell. | [ch00] |
| guidance | Asking the network with and without the condition, and exaggerating the difference. | [ch04] |
| head | One of several groups of numbers that do attention on their own. | [ch05] |
| Heun's method | Following arrows with a trial step first, then moving along the average of two arrows. | [ch04] |
| key | What a token has to offer in attention. | [ch05] |
| Kullback–Leibler divergence (KL) | A number that tells how far codes are from a standard bell curve. | [ch06] |
| latent | The short code of a shape, made by an encoder. | [ch06] |
| latent space | The space of all possible codes. | [ch06] |
| learning rate | How large a step training takes. | [ch01] |
| license | The text that says what others may do with a work. | [ch03] |
| linear | Color numbers where twice the light gives twice the number. All calculations use them. Files use sRGB instead | [ch15] |
| loss | One number that says how wrong a model is. Training makes it smaller. | [ch00] |
| low-rank adaptation (LoRA) | Freezing a model and training only thin pairs of matrices next to its layers. | [ch21] |
| marching cubes | A way to turn a distance grid into triangles, one small cube at a time. | [ch02] |
| mesh | A shape stored as a list of points in space and a list of triangles that join them. | [ch02] |
| metalness | A number that says if a surface is metal (1) or not (0). The shine of metal has a color | [ch15] |
| milestone | One of the four models you build in this course, from M1 to M4. | [ch00] |
| Mitsuba | A free renderer that follows light as in the real world. | [ch03] |
| mixed precision | Calculating with 16 bits, while the weights keep 32 bits. | [ch08] |
| Muon | An optimizer for matrices that pushes about equally in all directions. | [ch08] |
| narrow band | Only those cells of a grid that lie near the surface. | [ch03] |
| nearest training shape | The training shape with the highest overlap with a new shape. It shows whether a model copies. | [ch07] |
| nearest-neighbor accuracy | A test for a set of new shapes: how often does the most similar shape come from the same set? 50% is best, because then new and real shapes cannot be told apart. | [ch18] |
| network | A model with many weights in layers, with a bend after each layer. | [ch01] |
| neural field | A network that gives a value, such as a distance, for any point in space | [ch09] |
| noise | Numbers drawn at random from a bell curve. The starting point of every new sample. | [ch04] |
| normal | The direction that points straight out of a surface. | [ch02] |
| open surface | A surface without an inside, such as a sheet of paper | [ch13] |
| optimizer | The part that moves the weights, such as AdamW. | [ch01] |
| overfitting | Learning the training examples by heart. Useful as a first test, and a problem later. | [ch01] |
| overlap | The volume that two shapes share, divided by the volume of both together. 1 means equal. | [ch00] |
| packing | Putting several neighboring tokens into one wide token, so that a transformer has fewer tokens to compare. | [ch23] |
| padding | Empty tokens that fill up a short shape, so that a batch is a full block of numbers. | [ch08] |
| path | The line that joins one noise point to one data point. | [ch04] |
| physically based rendering | Drawing a surface with a few numbers that describe its material, so that it looks right in every light. The short form is PBR | [ch15] |
| point cloud | A shape stored as a list of positions on its surface. | [ch02] |
| position code | Numbers added to a token that tell where it belongs. | [ch05] |
| precomputing | Working out something once and storing it, instead of repeating it in every step. | [ch08] |
| profile | A list of the parts of a program with the time that each one takes. | [ch08] |
| pruning | Dropping cells that a decoder does not believe in, before the next finer level | [ch13] |
| query | What a token is looking for in attention. | [ch05] |
| rank | How many numbers fit through the narrow middle of a pair of thin matrices. | [ch21] |
| renderer | A program that turns a 3D shape into a picture. | [ch02] |
| roughness | A number from 0 (a mirror) to 1 (chalk). It says how wide the shine on a surface is | [ch15] |
| sampling | Making something new with a trained model, by walking from noise to data. | [ch04] |
| scaling law | A simple rule that says how the loss falls when a model, its data or its training grows. | [ch20] |
| seed | A number that fixes all random choices. The same seed gives the same result again. | [ch00] |
| shape | The size of a tensor in each direction, such as `(8, 32, 32, 32)`. In 3D chapters, "a shape" can also mean an object. | [ch01] |
| shard | One of several large files that together hold a data set. Each contains many objects. | [ch20] |
| signed distance | How far a point is from the surface: negative inside, positive outside. | [ch00] |
| signed distance field (SDF) | A rule that gives the distance to the surface at any point, negative inside and positive outside. | [ch02] |
| softmax | A way to turn any numbers into positive shares that add up to 1. | [ch05] |
| sparse | Mostly empty. Sparse tools store and visit only the cells with content. | [ch12] |
| splat | A soft blob with a position, size, direction, color and opacity. Thousands of them draw a picture. | [ch02] |
| structure stage | The first of two stages. It decides which blocks of the cube the object touches | [ch14] |
| submanifold convolution | A convolution on a list of cells that never adds new cells to the list. | [ch12] |
| tensor | A box of numbers with a fixed form, such as a list, a table or a grid. | [ch01] |
| test split | Shapes put aside to judge a model. The model never trains on them. | [ch03] |
| time | How far along the path we are, from 0 (noise) to 1 (data). Written `t`. | [ch04] |
| token | One piece of a shape or a picture, written as a row of numbers. | [ch05] |
| topology | The pattern of the triangles or four-sided pieces of a mesh. Artists make clean rows, algorithms usually do not. | [ch16] |
| training loop | Four repeated lines: loss, clear the old slopes, find new ones, take a step. | [ch01] |
| training split | The shapes that a model learns from. | [ch03] |
| transformer | A network made of equal blocks: tokens look at each other, then each one thinks alone. | [ch05] |
| unwrapping | Giving every corner of a mesh a place in a flat picture, as when a cardboard box is unfolded. | [ch16] |
| value | What a token passes on when another token listens to it. | [ch05] |
| variational autoencoder (VAE) | An autoencoder whose codes wobble a little in training and are kept near a bell curve. | [ch06] |
| vector set (VecSet) | A shape stored as a list of short vectors without order or place | [ch09] |
| velocity | The arrow along the path: data minus noise. | [ch04] |
| vertices | The corner points of a mesh. | [ch02] |
| voxel | One small cell of a 3D grid, like a pixel with depth. | [ch02] |
| watertight | Without any holes, so that inside and outside are clear everywhere. | [ch03] |
| weight | A number inside a model that training may change. | [ch01] |
| winding number | How often a surface wraps around a point: 1 inside, 0 outside. | [ch02] |
| worker | One of several programs that train the same model together. Each usually has its own graphics card. | [ch20] |

[ch00]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch00_first_shapes/README.md
[ch01]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch01_training_loop/README.md
[ch02]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch02_storing_shapes/README.md
[ch03]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch03_training_data/README.md
[ch04]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch04_flow_matching/README.md
[ch05]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch05_transformer/README.md
[ch06]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch06_autoencoder/README.md
[ch07]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch07_latent_generator/README.md
[ch08]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch08_efficiency/README.md
[ch09]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch09_vecset_autoencoder/README.md
[ch11]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch11_image_to_3d/README.md
[ch12]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch12_sparse_voxels/README.md
[ch13]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch13_sparse_autoencoder/README.md
[ch14]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch14_two_stage/README.md
[ch15]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch15_materials/README.md
[ch16]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch16_clean_mesh/README.md
[ch17]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch17_splats/README.md
[ch18]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch18_evaluation/README.md
[ch19]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch19_few_steps/README.md
[ch20]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch20_scaling/README.md
[ch21]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch21_fine_tuning/README.md
[ch23]: https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch23_capstone/README.md
