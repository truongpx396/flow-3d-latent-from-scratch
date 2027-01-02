# Troubleshooting

Read the last line of the message first. Then find your problem below.

Do your shapes look wrong, but nothing failed? Then go to the [failure gallery](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/gallery/README.md) and look for a picture like yours.

| What happens | Go to |
|---|---|
| Something cannot be installed or found | [Install problems](#install-problems) |
| `out of memory`, or the computer becomes very slow | [Out of memory](#out-of-memory) |
| The loss jumps, becomes `nan` or never falls | [Unstable training](#unstable-training) |
| The scores look good and the shapes bad, or the other way round | [Scores and shapes disagree](#scores-and-shapes-disagree) |
| A run stopped | [Stopped runs](#stopped-runs) |
| Another message, from chapter 08 or later | [Messages of later chapters](#messages-of-later-chapters) |
| No message, but something is wrong | [Problems without a message](#problems-without-a-message) |

## Install problems

Always start with this command. It checks your computer, line by line:

```bash
uv run flow3d doctor
```

| Message | Cause | What to do |
|---|---|---|
| `uv: command not found` | The terminal was open before you installed `uv` | Open a new terminal |
| `No module named flow3d` | Another Python is running | Put `uv run` in front of the command. In a notebook, choose the Python inside `.venv` |
| `No module named igl` or `mitsuba` | These tools are optional | Run `uv sync --group geometry`. No lesson needs them |
| Doctor says that Python 3.12 or 3.13 is needed | The folder `.venv` was made with another version | Delete the folder `.venv`, then run `uv sync` |
| The download of PyTorch stops | It is a large file, and the connection broke | Run `uv sync` again |
| A file such as `configs/smoke.toml` does not exist | You are in the wrong folder | Lessons run inside their chapter folder, and `flow3d` commands in the project folder |

**Windows:** If the terminal shows strange signs instead of `→` or `−`, set `PYTHONUTF8=1` first.

**No good computer?** Use a [free cloud computer](free-cloud.md).

## Out of memory

Try these in order, and stop at the first one that works:

1. **Close other programs.** Restart open notebooks as well, because each one keeps its memory.
2. **Halve the batch.** Add `train.batch_size=32` to your command, then 16.
3. **Use a smaller network.** Add `generator.width=96`. The width must stay a multiple of `generator.heads`.
4. **Use a coarser grid.** This helps most, because half the cells per side need only one eighth of the memory. The dense autoencoder needs one token for each cube of 8 cells per side. So use `data.grid=16` together with `autoencoder.latent_tokens=8`.

A complete command looks like this:

```bash
uv run flow3d milestone m2 train.batch_size=32
```

A smaller batch makes the loss more jumpy. If it becomes unstable, lower the learning rate as well.

Two more ways save memory without a smaller model. Recomputing works everywhere: add `speed.grad_checkpointing=true`. Half precision needs a graphics card: add `speed.precision=bf16`, or `fp16` on a card from before 2020, such as the T4. For full-size runs, see [hardware and cost](hardware-and-cost.md#out-of-memory).

## Unstable training

Change one thing, then run again. If you change two things at once, you will not know which one helped.

| What the loss does | Likely cause | Check | Fix |
|---|---|---|---|
| Rises in the first steps | The learning rate is too high | Divide it by 10. Does the loss fall now? | Keep the largest rate that is still calm |
| Falls, then suddenly jumps | One strange batch, or a rate that is a little too high | Look at the shapes of that batch | Clip the slopes, as our training loop does, and halve the rate |
| Becomes `nan` | A division by almost zero, or a jump that went too far | Print the smallest and the largest number that enter the loss | Use a lower limit in the division. Then lower the rate |
| Stays flat from the first step | No slope reaches the weights | Can the model learn one batch by heart? | Look for a bug before you touch the settings |
| Stops falling early in flow matching | This is normal: the best answer is an average | Look at new shapes | Compare losses only between runs with the same settings |

Do you want to practice? [Lab 0](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/labs/lab0_first_win/README.md) has a loss that jumps.

Before each long run, the project checks that the model can learn one tiny batch. If that fails, it says `Look for a bug before a full run`. Take this message seriously. More training will not help.

## Scores and shapes disagree

A score sums up many shapes in one number, so it can hide a lot. When score and picture disagree, trust neither of them yet.

### The score is good, but the shapes look bad

| Cause | Check |
|---|---|
| All shapes are alike, and each one is close to *some* training shape | Compare new shapes with each other: `overlap_matrix(new, new)`. An average near 1 means no variety |
| The model copies training shapes | Compare with unseen test shapes, as in chapter 07 |
| The overlap counts volume, so it does not see small crumbs, holes or a rough surface | Count the pieces with `pieces(grid)`, and look at the mesh from several sides |
| The loss is low, but a step after the network is wrong | Rebuild real shapes first. Then follow [lab 2](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/labs/lab2_generative_core/README.md) |

### The shapes look good, but the score is bad

| Cause | Check |
|---|---|
| The two shapes use different axes, sizes or centers | Score a shape against itself. It must get the best value |
| Inside and outside are swapped | Print `signed_volume(mesh)`. It must be positive |
| Too few points on the surface | Score the same pair twice with different seeds. The results must be close |
| Too few shapes | Look at the range next to the score. With 16 shapes, a difference of a few points is luck |

A good habit: before you trust a new score, test it on two cases that you know. A shape against itself must get the best value, and a shape against noise must get a bad one.

## Stopped runs

Nothing is lost. Start the same command again, and add `--continue`:

```bash
uv run flow3d milestone m2 --continue
```

| Message | Meaning |
|---|---|
| `reached the limit of ... minutes` | The run has a time limit, so that it never surprises you. Add a higher `train.max_minutes` and continue |
| `cannot change while resuming` | You changed a setting that changes the result. Start a new run instead |
| `is not finished` | You want shapes from a run that has stopped too early. Continue it first |

## Messages of later chapters

The last column leads to the pitfalls of the chapter that explains more.

| Message | Cause | What to do | Chapter |
|---|---|---|---|
| `This photo needs BiRefNet` | The background of the photo is not even | Run `uv sync --group photo`, or take the photo in front of a plain wall | [11](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch11_image_to_3d/README.md#pitfalls), [22](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch22_serving/README.md#pitfalls) |
| `the mask is empty` | No object was found in the photo | Show the whole object, and use a background with another color | [11](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch11_image_to_3d/README.md#pitfalls) |
| `needs materials` | The data pack holds only shapes | Make the pack again with `--materials`. The message shows the command | [15](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch15_materials/README.md#pitfalls) |
| `Port 7860 is not free` | Another program uses the port of the demo | Choose another number with `--port` | [22](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch22_serving/README.md#pitfalls) |
| `this pack has data.grid=...` | The settings and the data pack do not fit together | Use the number that the pack has, or make a new pack | [03](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch03_training_data/README.md#pitfalls), [13](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch13_sparse_autoencoder/README.md#pitfalls) |
| `is a fast copy already` | A fast copy cannot teach another one | Give the run of its teacher | [19](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch19_few_steps/README.md#pitfalls) |
| `one shape has ... tokens, more than the limit` | One object has a very large surface | Raise the limit, or leave this object out | [08](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch08_efficiency/README.md#pitfalls), [12](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch12_sparse_voxels/README.md#pitfalls) |
| `needs about ... more hours` | The run would break its time limit | Use a faster card, or add `--over-limit` on purpose | [23](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch23_capstone/README.md#pitfalls) |

## Problems without a message

| What you see | First check | Chapter |
|---|---|---|
| A sparse model runs out of memory, but only sometimes | One batch holds a very large object. Group objects by size | [08](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch08_efficiency/README.md#pitfalls), [12](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch12_sparse_voxels/README.md#pitfalls) |
| The photo makes no difference | Compare the match with the right photo and with a wrong one | [11](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch11_image_to_3d/README.md#pitfalls), [15](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch15_materials/README.md#pitfalls), [21](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch21_fine_tuning/README.md#pitfalls) |
| Both stages are good alone and bad together | Look at `rough.png`. Stage 2 cannot repair a wrong rough shape | [14](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch14_two_stage/README.md#pitfalls) |
| Colors are too dark or too pale | Look for a missing or a double change between linear and sRGB numbers | [15](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch15_materials/README.md#pitfalls), [16](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch16_clean_mesh/README.md#pitfalls), [17](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch17_splats/README.md#pitfalls) |
| The file looks wrong in another program | Check the unit, the up direction and the side that faces outward | [16](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch16_clean_mesh/README.md#pitfalls), [17](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch17_splats/README.md#pitfalls), [22](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch22_serving/README.md#pitfalls) |
| Every small change seems to help | Look at the range next to the score, and compare the same objects | [18](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch18_evaluation/README.md#pitfalls) |
| A faster model is not faster in daily use | Time the generator and the decoder apart | [19](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch19_few_steps/README.md#pitfalls) |
| More workers, but no gain or worse shapes | Count the steps. A larger batch means fewer of them | [20](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch20_scaling/README.md#pitfalls) |
| A borrowed model makes noise or fragments | Compare each input with the original program | [21](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch21_fine_tuning/README.md#pitfalls) |
| An autoencoder is soft or has gaps | Look at rebuilt shapes, and at how thin the parts are compared with a cell | [09](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch09_vecset_autoencoder/README.md#pitfalls), [13](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch13_sparse_autoencoder/README.md#pitfalls) |
| New shapes are weak, but rebuilt ones are fine | Train the generator longer, and check its numbers of vectors | [10](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch10_vecset_flow/README.md#pitfalls) |

## Still stuck?

Open an [issue](https://github.com/truongpx396/flow-3d-latent-from-scratch/issues). Tell us the chapter, the command, the full message, and the output of `uv run flow3d doctor`. Remove private folder names first.
