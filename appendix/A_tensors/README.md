<!-- GENERATED from main.py: edit main.py, not this file -->
# Tensor Primer

*Last verified: 2026-12-25.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/appendix/A_tensors/main.ipynb), or on your own computer.

**In one sentence:** Everything a model reads, stores and writes is a tensor, so this page collects the few operations that this course uses all the time.

**Everyday analogy:** Think of an egg box. A row holds eggs, a box holds rows, and a crate holds boxes. You can reach one egg by naming its crate, box, row and place.

Read this page once, and come back when a line of code puzzles you. Chapter 01 explains tensors slowly and uses them to train. This page is the short list.

## At a glance

After this chapter you can:

- Read the shape of any tensor in this course
- Pick, reshape and combine tensors without guessing
- Fix the five most common shape errors

| | |
|---|---|
| Read first | nothing |
| Reading time | about 20 minutes |
| Computing time | about 1 minute on a laptop without a GPU |
| Memory and disk | 1 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (optional), Single-GPU (optional), Scale-up (optional), Practitioner (optional) |

## Making tensors

Every tensor has a shape, a number type and a device. The shape lists its sizes. The type says how precise the numbers are. The device says where they are stored.

```python
import torch

row = torch.tensor([1.0, 2.0, 3.0])
grid = torch.zeros(2, 32, 32, 32)
print("row :", tuple(row.shape), row.dtype, row.device)
print("grid:", tuple(grid.shape), "holds", grid.numel(), "numbers")
print("count to five:", torch.arange(5).tolist())
print("five even steps from 0 to 1:", torch.linspace(0, 1, 5).tolist())
```

Expected output:

```text
row : (3,) torch.float32 cpu
grid: (2, 32, 32, 32) holds 65536 numbers
count to five: [0, 1, 2, 3, 4]
five even steps from 0 to 1: [0.0, 0.25, 0.5, 0.75, 1.0]
```

Two number types matter here. `float32` holds numbers with a decimal point, and networks use it. `int64` holds whole numbers, and we use it to name things, such as the three corners of a triangle.

Random numbers come from a starting number, the seed. The same seed gives the same numbers, so you can repeat an experiment.

```python
maker = torch.Generator().manual_seed(0)
first = torch.randn(2, 3, generator=maker)
again = torch.randn(2, 3, generator=torch.Generator().manual_seed(0))
print("same numbers with the same seed:", torch.equal(first, again))
```

Expected output:

```text
same numbers with the same seed: True
```

## Picking parts

Square brackets pick parts. A single number removes a direction. A range such as `1:3` keeps it. Counting starts at 0, and the end of a range is left out.

```python
table = torch.arange(12).reshape(3, 4)
print(table)
print("row 1        :", table[1].tolist())
print("column 2     :", table[:, 2].tolist())
print("rows 0 and 1 :", tuple(table[0:2].shape))
print("last row     :", table[-1].tolist())
```

Expected output:

```text
tensor([[ 0,  1,  2,  3],
        [ 4,  5,  6,  7],
        [ 8,  9, 10, 11]])
row 1        : [4, 5, 6, 7]
column 2     : [2, 6, 10]
rows 0 and 1 : (2, 4)
last row     : [8, 9, 10, 11]
```

You can also pick with a question. The answer is a tensor of yes and no, called a mask. Our lessons use masks to keep the points that lie inside a shape.

```python
large = table > 6
print(large)
print("numbers above 6:", table[large].tolist())
print("how many:", int(large.sum()))
```

Expected output:

```text
tensor([[False, False, False, False],
        [False, False, False,  True],
        [ True,  True,  True,  True]])
numbers above 6: [7, 8, 9, 10, 11]
how many: 5
```

A list of row numbers also works, and rows may repeat. That is how a mesh finds its corners: `points[faces]` replaces every corner number by its position.

```python
points = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
faces = torch.tensor([[0, 1, 2], [0, 2, 3]])
corners = points[faces]
print("points", tuple(points.shape), "and faces", tuple(faces.shape))
print("points[faces]", tuple(corners.shape), "= triangles, corners, x-y-z")
```

Expected output:

```text
points (4, 3) and faces (2, 3)
points[faces] (2, 3, 3) = triangles, corners, x-y-z
```

## Changing the shape

| Operation | What it does | Shape before → after |
|---|---|---|
| `reshape(2, 6)` | same numbers in the same order, in new boxes | `(3, 4)` → `(2, 6)` |
| `flatten(1)` | joins all directions from number 1 on | `(8, 4, 4, 4)` → `(8, 64)` |
| `transpose(1, 2)` | swaps two directions | `(8, 64, 5)` → `(8, 5, 64)` |
| `unsqueeze(1)` or `[:, None]` | adds a direction of size 1 | `(8, 5)` → `(8, 1, 5)` |
| `squeeze(1)` | removes a direction of size 1 | `(8, 1, 5)` → `(8, 5)` |
| `cat([a, b])` | puts tensors behind each other | two `(8, 5)` → `(16, 5)` |
| `stack([a, b])` | puts tensors into a new direction | two `(8, 5)` → `(2, 8, 5)` |

Do not mix up `reshape` and `transpose`. Both can turn `(2, 3)` into `(3, 2)`, but only `transpose` turns rows into columns.

```python
small = torch.tensor([[1, 2, 3], [4, 5, 6]])
print("reshape  :", small.reshape(3, 2).tolist())
print("transpose:", small.transpose(0, 1).tolist())
```

Expected output:

```text
reshape  : [[1, 2], [3, 4], [5, 6]]
transpose: [[1, 4], [2, 5], [3, 6]]
```

## Making many numbers into few

`sum`, `mean`, `max` and `min` can work along one direction. The direction that you name with `dim` disappears. With `keepdim=True` it stays, with size 1.

```python
scores = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 9.0]])
print("mean of everything:", scores.mean().item())
print("mean per row      :", scores.mean(dim=1).tolist())
print("mean per column   :", scores.mean(dim=0).tolist())
print("shape with keepdim:", tuple(scores.mean(dim=1, keepdim=True).shape))
```

Expected output:

```text
mean of everything: 4.0
mean per row      : [2.0, 6.0]
mean per column   : [2.5, 3.5, 6.0]
shape with keepdim: (2, 1)
```

## Stretching to fit

PyTorch lines up two shapes from the right. Sizes must be equal, or one of them must be 1. A size of 1 is stretched.

| First | Second | Result |
|---|---|---|
| `(8, 5)` | `(5,)` | `(8, 5)` |
| `(8, 5)` | `(8, 1)` | `(8, 5)` |
| `(8, 5)` | `(8,)` | error: 5 and 8 do not match |

The last row is the most common mistake. In flow matching each example has its own time, so the times have the shape `(8,)`. Add directions of size 1 first.

```python
noise = torch.randn(8, 4, 4, 4)
time = torch.linspace(0, 1, 8)
try:
    time * noise
except RuntimeError as error:
    print("error:", error)
print("fixed:", tuple((time[:, None, None, None] * noise).shape))
```

Expected output:

```text
error: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 3
fixed: (8, 4, 4, 4)
```

## Matrix products

The sign `@` multiplies matrices. Each output number is a sum of products: one row of the left matrix with one column of the right one. The inner sizes must match and disappear: `(8, 5) @ (5, 3)` gives `(8, 3)`.

With numbers: the row (1, 2) and the column (3, 4) give 1 · 3 + 2 · 4 = 11.

```python
print("one number:", (torch.tensor([[1.0, 2.0]]) @ torch.tensor([[3.0], [4.0]])).item())
turn = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
print("(1, 0) after a quarter turn:", (turn @ torch.tensor([1.0, 0.0])).tolist())
batch = torch.randn(8, 10, 5) @ torch.randn(8, 5, 3)
print("many matrices at once:", tuple(batch.shape))
```

Expected output:

```text
one number: 11.0
(1, 0) after a quarter turn: [0.0, 1.0]
many matrices at once: (8, 10, 3)
```

## When something goes wrong

| Message or sign | Usual cause | What to do |
|---|---|---|
| "The size of tensor a must match the size of tensor b" | shapes do not line up from the right | print both shapes, then add a direction with `[:, None]` |
| "mat1 and mat2 shapes cannot be multiplied" | the inner sizes differ | check the last size on the left and the first on the right |
| "expected scalar type Float but found Long" | whole numbers went into a network | add `.float()` |
| "Expected all tensors to be on the same device" | one tensor is on the graphics card, the other is not | add `.to(other.device)` |
| The loss is a number, but learning fails | a stretched shape such as `(8, 8)` hides in the loss | check that guess and truth have equal shapes |

The last one gives no error at all. So make it a habit to print shapes.

```python
guess, truth = torch.zeros(8, 1), torch.ones(8)
print("wrong:", tuple((guess - truth).shape), " right:", tuple((guess[:, 0] - truth).shape))
```

Expected output:

```text
wrong: (8, 8)  right: (8,)
```

## Recap

- A tensor has a shape, a number type and a device.
- A single number removes a direction, and a range keeps it.
- `reshape` keeps the order of the numbers, and `transpose` swaps directions.
- Shapes are lined up from the right, and only a size of 1 is stretched.
- Print shapes whenever a result surprises you.

Next: [chapter 01](../../chapters/ch01_training_loop/README.md) uses all of this to train a network. For more, see the [learning path](../../docs/resources.md#4-learning-path).
