<!-- GENERATED from main.py: edit main.py, not this file -->
# Math Refresher

*Last verified: 2026-12-25.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/appendix/B_math/main.ipynb), or on your own computer.

**In one sentence:** This course needs four pieces of math, and you can do each of them with small numbers on paper: vectors, chance, averages and slopes.

**Everyday analogy:** A cook does not need chemistry, but must be able to weigh, time and taste. These four pieces are the scales, the clock and the spoon.

Every section has the same form. First comes the idea, then numbers by hand, then code that agrees. The last line of each section says where the course uses it.

## At a glance

After this chapter you can:

- Calculate lengths, directions and areas with small vectors
- Explain why the best single guess is the average
- Follow a slope downhill by hand, one step at a time

| | |
|---|---|
| Read first | nothing |
| Reading time | about 25 minutes |
| Computing time | about 1 minute on a laptop without a GPU |
| Memory and disk | 1 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (optional), Single-GPU (optional), Scale-up (optional), Practitioner (optional) |

## Vectors: numbers with a direction

A vector is a list of numbers. It can be a place, such as a corner of a chair. It can also be an arrow that leads from one place to another.

To get the arrow from A to B, subtract: B − A. With A = (1, 2) and B = (4, 6), the arrow is (3, 4).

The length of an arrow comes from Pythagoras: square, add, take the root. For (3, 4) that is √(9 + 16) = 5. Divide an arrow by its length, and you get the same direction with length 1: (0.6, 0.8).

To go part of the way, multiply. One quarter of the way from A to B is A + 0.25 · (3, 4) = (1.75, 3).

```python
import torch

a, b = torch.tensor([1.0, 2.0]), torch.tensor([4.0, 6.0])
arrow = b - a
print("arrow        :", arrow.tolist())
print("length       :", arrow.norm().item())
print("direction    :", [round(x, 2) for x in (arrow / arrow.norm()).tolist()])
print("a quarter way:", (a + 0.25 * arrow).tolist())
```

Expected output:

```text
arrow        : [3.0, 4.0]
length       : 5.0
direction    : [0.6, 0.8]
a quarter way: [1.75, 3.0]
```

*Used in chapter 04.* A flow model learns the arrow from noise to data, and then walks along it in small parts.

### Dot product: do two arrows agree?

Multiply matching numbers and add them up. For (3, 4) and (2, 1) that is 6 + 4 = 10. The result tells how well two arrows agree:

- above 0: they point in a similar way
- exactly 0: they form a right angle
- below 0: they point against each other

### Cross product: an arrow that sticks out

In 3D, two arrows span a small plane. Their cross product is an arrow that stands upright on it. Its length is the area of the tilted square between them, so half of it is the area of the triangle.

The arrows (2, 0, 0) and (0, 3, 0) lie flat on the floor of x and y. Their cross product is (0, 0, 6), and the triangle has the area 3.

```python
print("dot:", torch.dot(torch.tensor([3.0, 4.0]), torch.tensor([2.0, 1.0])).item())
upright = torch.linalg.cross(torch.tensor([2.0, 0.0, 0.0]), torch.tensor([0.0, 3.0, 0.0]))
print("cross:", upright.tolist(), " area of the triangle:", upright.norm().item() / 2)
```

Expected output:

```text
dot: 10.0
cross: [0.0, 0.0, 6.0]  area of the triangle: 3.0
```

*Used in chapters 02 and 05.* The cross product tells which way a triangle faces. The dot product is the heart of attention.

## Chance: numbers you cannot predict

One roll of a die is a surprise. A thousand rolls are not: each side comes up about 167 times. Chance is about what happens when you repeat.

A *distribution* says which values are likely. Two of them matter here:

- Even: every value between two limits is equally likely, as with a die.
- Bell-shaped: values near the middle are common, and values far away are rare. This one is also called normal or Gaussian.

Our noise is bell-shaped with middle 0 and spread 1. About 68 of 100 numbers lie between −1 and 1, and about 95 between −2 and 2.

```python
from flow3d.core.plots import line_plot
from flow3d.core.show import show

maker = torch.Generator().manual_seed(0)
bell = torch.randn(100_000, generator=maker)
print(f"between -1 and 1: {(bell.abs() < 1).float().mean():.1%}")
print(f"between -2 and 2: {(bell.abs() < 2).float().mean():.1%}")
edges = torch.linspace(-4, 4, 41)
middles = ((edges[1:] + edges[:-1]) / 2).tolist()
even = torch.rand(100_000, generator=maker) * 4 - 2
lines = {
    "bell-shaped": (middles, (torch.histc(bell, 40, -4, 4) / 1000).tolist()),
    "even, from -2 to 2": (middles, (torch.histc(even, 40, -4, 4) / 1000).tolist()),
}
picture = line_plot(lines, "How often each value comes up", "value", "share in percent")
show(picture, "chance", "Two curves: a bell with its top at 0, and a flat line from -2 to 2")
```

Expected output:

```text
between -1 and 1: 68.1%
between -2 and 2: 95.5%
```

![Two curves: a bell with its top at 0, and a flat line from -2 to 2](expected/images/chance.png)

*Used in chapters 00, 04 and 07.* Every generated shape starts as bell-shaped noise.

## Averages: many numbers in one

The mean is the sum divided by the count. For 2, 4 and 9 it is 15 / 3 = 5.

The mean hides how far the numbers are spread. So we also measure the distance to the mean. It takes three steps:

1. Subtract the mean: −3, −1, 4.
2. Square, so that minus signs disappear: 9, 1, 16. Their mean is 26 / 3 ≈ 8.67. This is the variance.
3. Take the root: about 2.94. This is the standard deviation, or spread.

Subtract the mean and divide by the spread, and any list gets mean 0 and spread 1. This is called normalizing.

```python
numbers = torch.tensor([2.0, 4.0, 9.0])
mean, spread = numbers.mean(), numbers.std(correction=0)
print(f"mean {mean:.2f}, variance {spread**2:.2f}, spread {spread:.2f}")
print("normalized:", [round(x, 2) for x in ((numbers - mean) / spread).tolist()])
```

Expected output:

```text
mean 5.00, variance 8.67, spread 2.94
normalized: [-1.02, -0.34, 1.36]
```

*Used in chapters 05 and 07.* Networks normalize inside every block. The code from chapter 06 is also normalized, so that it is as large as the noise.

### The error of a guess

To judge guesses, take the mean of the squared differences. The guesses 1 and 5 for the true values 2 and 3 give (1 + 4) / 2 = 2.5.

This has an effect that surprises many people. Suppose the truth is sometimes 0 and sometimes 10, and you must give one answer. The best answer is 5, the mean, although 5 never happens.

```python
truth = torch.tensor([0.0, 10.0])
for guess in (0.0, 5.0, 10.0):
    print(f"always guess {guess:>4}: error {((guess - truth) ** 2).mean():.0f}")
```

Expected output:

```text
always guess  0.0: error 50
always guess  5.0: error 25
always guess 10.0: error 50
```

*Used in chapter 04.* A model that must answer in one step gives the mean of all shapes, which is a blur. That is why we walk in many small steps.

## Slopes: what happens when I change this a little?

The slope says how fast a result changes. Take f(x) = x² at x = 3. The result is 9. Now move a little, to 3.01. The result is 9.0601.

The slope is change divided by step: 0.0601 / 0.01 = 6.01. The smaller the step, the closer this gets to 6. The rule for x² is 2x, and 2 · 3 = 6.

### One thing after another

If one calculation feeds the next, multiply their slopes. Take y = 2x and z = y² at x = 3. Then y = 6. The slope of y is 2, and the slope of z is 2y = 12. Together that gives 24.

This is all that training needs. A network is a long chain of small calculations, and PyTorch multiplies the slopes for us.

```python
for step in (1.0, 0.1, 0.01):
    print(f"step {step:<4}: slope {((3 + step) ** 2 - 3**2) / step:.2f}")
x = torch.tensor(3.0, requires_grad=True)
z = (2 * x) ** 2
z.backward()
print("slope of the chain, found by PyTorch:", x.grad.item())
```

Expected output:

```text
step 1.0 : slope 7.00
step 0.1 : slope 6.10
step 0.01: slope 6.01
slope of the chain, found by PyTorch: 24.0
```

### Walking downhill

To make a result smaller, step against the slope. Start at x = 3, and use a step size of 0.1. The slope of x² is 6, so the new x is 3 − 0.1 · 6 = 2.4. Repeat, and x moves towards 0, where x² is smallest.

```python
place = 3.0
for number in range(1, 5):
    place = place - 0.1 * 2 * place
    print(f"step {number}: x = {place:.3f}, x squared = {place**2:.3f}")
```

Expected output:

```text
step 1: x = 2.400, x squared = 5.760
step 2: x = 1.920, x squared = 3.686
step 3: x = 1.536, x squared = 2.359
step 4: x = 1.229, x squared = 1.510
```

*Used in every chapter.* Training is this walk, with thousands or millions of numbers instead of one.

## Signs you will meet

| Sign | Read it as | Example |
|---|---|---|
| Σ | add them all up | Σ of 1, 2, 3 is 6 |
| √ | the number that gives this when squared | √25 = 5 |
| \|x\| | size without the minus sign, or length of an arrow | \|−3\| = 3 |
| ≈ | about equal | 26 / 3 ≈ 8.67 |
| ε | noise, or a tiny number | x + ε |
| θ | all weights of a network together | the model with weights θ |
| log | which power gives this number | log₁₀ of 1000 is 3 |

## Recap

- Subtract two places to get the arrow between them.
- Bell-shaped noise lies mostly between −2 and 2.
- The mean is the best single guess, even when it never happens.
- The slope says how a small change passes on, and slopes in a chain are multiplied.
- Step against the slope, again and again, and the error shrinks.

Next: [chapter 00](../../chapters/ch00_first_shapes/README.md) if you have not started yet. For more, see the [learning path](../../docs/resources.md#4-learning-path).
