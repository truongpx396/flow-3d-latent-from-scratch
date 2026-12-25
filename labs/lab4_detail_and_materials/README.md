<!-- GENERATED from lab.toml by labs/common.py: edit lab.toml, not this file -->
# Lab 4: Good Blocks, Bad Object

One thing in this lab is broken on purpose. Find it, repair it, and let the check confirm it.

*You need [chapter 13](../../chapters/ch13_sparse_autoencoder/README.md) and [chapter 15](../../chapters/ch15_materials/README.md). The first run takes about 1 minutes on a laptop.*

## What you see

A small network has learned the fine shape and the color of six objects by heart. Each block of the rough structure has its own token, as in chapter 13. The loss is low, and the rough structure is exactly right. But the finished objects are broken into blocks that do not fit together, and the colors lie in the wrong places.

![Six real pieces of furniture above, and the same six below, broken into steps and shifted blocks](images/symptom.png)

## Start

Run this in the project folder:

```bash
uv run python labs/lab4_detail_and_materials/run.py
```

It uses the code in [broken.py](broken.py), saves a picture in `labs/lab4_detail_and_materials/output/`, and checks the result. The check fails now. That is right.

There is exactly **one** fault, and it is in `broken.py`. Do not open `fixed.py` yet.

## Find the cause

Answer one question after the other. Write your guess down before you change anything. Open a hint only when you are stuck.

**1.** Is the training the cause? Name one fact that speaks against it.

<details><summary>Hint</summary>

Look at the first number that the lab prints. What does a small loss say about the network?

</details>

**2.** Look at a leg or at a flat board. How large are the pieces that belong together?

<details><summary>Hint</summary>

The cube has 8 blocks along each edge. Compare this size with the steps in the picture.

</details>

**3.** So the network is good, and the blocks are in the right places. What is left?

<details><summary>Hint</summary>

The network gets two things: a token, and a place inside of the block. In training the place comes from `split_up`. Where does it come from in the end?

</details>

**4.** Both functions should give the same answer for the same point. Do they?

<details><summary>Hint</summary>

Add these lines at the start of `experiment` in `run.py`:

```python
point = torch.tensor([[0.01, 0.2, -0.3]])
block, place = code.split_up(point, SIDE)
print("in training:", place)
print("in the end: ", code.inside(point, block, SIDE))
```

</details>

**5.** The two answers differ by the same number along every axis. Which number is it, and how large is it in blocks?

<details><summary>Hint</summary>

A block goes from -1 to 1, so it is 2 long. A difference of 1 is half a block. Which line in `broken.py` calculates the middle of a block?

</details>

## Check your repair

Change `broken.py`, then run the same command again. It prints `CHECK PASSED` when the fault is gone.

Did you get lost? This brings back the original file:

```bash
git restore labs/lab4_detail_and_materials/broken.py
```

## The answer

<details><summary>Open this only after the check has passed</summary>

`inside` measures from the corner of a block instead of its center. In training, `split_up` told the network that a block goes from -1 to 1. Later, `inside` asks for places from 0 to 2. So every block shows its second half in the place of the first one. The other half was never seen in training, and the network has to guess it. Everything is shifted by half a block, but the blocks themselves stay where they are. That is why the borders do not fit.

The center of block number `b` is `(b + 0.5) / side - 0.5`. The `+ 0.5` is easy to forget, because a cell number names a corner and not the center. The best protection is a round trip in a test: one function finds the place of a point, and the other one must give the same answer. See [From a brick to a few numbers](../../chapters/ch13_sparse_autoencoder/README.md#from-a-brick-to-a-few-numbers).

```diff
-    center = blocks / side - 0.5
+    center = (blocks + 0.5) / side - 0.5
```

</details>
