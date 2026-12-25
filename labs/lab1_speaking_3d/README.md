<!-- GENERATED from lab.toml by labs/common.py: edit lab.toml, not this file -->
# Lab 1: The Shape That Turned Inside Out

One thing in this lab is broken on purpose. Find it, repair it, and let the check confirm it.

*You need [chapter 02](../../chapters/ch02_storing_shapes/README.md) and [chapter 03](../../chapters/ch03_training_data/README.md). The first run takes about 10 seconds on a laptop.*

## What you see

A friend wrote a reader for Stereolithography (STL) files, the usual format for 3D printing. The test shape stands upright, so your friend is happy. But the shape looks hollow. When we fill a grid with it, not a single cell is inside.

![Above, the grey test shape from three sides. Below, the blue shape that was read: we look into it, and its arms point the wrong way](images/symptom.png)

## Start

Run this in the project folder:

```bash
uv run python labs/lab1_speaking_3d/run.py
```

It uses the code in [broken.py](broken.py), saves a picture in `labs/lab1_speaking_3d/output/`, and checks the result. The check fails now. That is right.

There is exactly **one** fault, and it is in `broken.py`. Do not open `fixed.py` yet.

## Find the cause

Answer one question after the other. Write your guess down before you change anything. Open a hint only when you are stuck.

**1.** Run the lab and look at the two volumes. What does a negative volume tell you?

<details><summary>Hint</summary>

`signed_volume` is positive when all faces point outward. The size of the number is right here. Only the sign is wrong.

</details>

**2.** You could turn every face around with `mesh.flipped()`. Try it on the result in `broken.py`. Does the check pass now?

<details><summary>Hint</summary>

Write `return normalize(mesh.flipped())[0]`. Read the new message of the check, and take this change back afterwards. It repairs the symptom and not the cause.

</details>

**3.** Look at the two short arms at the foot of the shape. Can you turn the blue shape in your mind so that it fits onto the grey one?

<details><summary>Hint</summary>

Hold up your two hands. They have the same parts, but no turn makes a left hand into a right hand.

</details>

**4.** Take the point (1, 0, 0), then (0, 1, 0), then (0, 0, 1) through the line that builds `vertices`. Where does each of them go? Which one is up in the file, and where is it afterwards?

<details><summary>Hint</summary>

In the file, +z is up and −y is the front. In our project, +y is up and +z is the front. So the point (0, −1, 0) must become (0, 0, 1).

</details>

**5.** Up arrives at the right place. Does front arrive there too? What is the smallest change that repairs it?

<details><summary>Hint</summary>

Compare with `Z_UP_TO_OURS` in `flow3d/core/conventions.py`. Count the minus signs.

</details>

## Check your repair

Change `broken.py`, then run the same command again. It prints `CHECK PASSED` when the fault is gone.

Did you get lost? This brings back the original file:

```bash
git restore labs/lab1_speaking_3d/broken.py
```

## The answer

<details><summary>Open this only after the check has passed</summary>

Two axes were swapped, and nothing else. A swap turns the shape upright, but it is not a turn: it is a **mirror**. A mirror also reverses the order of the corners in every triangle. So all faces point inward, the volume is negative, and every point counts as outside.

A real quarter turn swaps the two axes **and** changes one sign. Our up is the z of the file, and our front is its −y. Turning the faces around would hide the hollow look, but the shape would stay mirrored. See [One test shape for everything](../../chapters/ch02_storing_shapes/README.md#one-test-shape-for-everything).

```diff
-    vertices = np.stack([x, z, y], axis=1)
+    vertices = np.stack([x, z, -y], axis=1)
```

</details>
