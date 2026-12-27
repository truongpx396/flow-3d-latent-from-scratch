<!-- GENERATED from lab.toml by labs/common.py: edit lab.toml, not this file -->
# Lab 6: Worse After the Break

One thing in this lab is broken on purpose. Find it, repair it, and let the check confirm it.

*You need [chapter 06](../../chapters/ch06_autoencoder/README.md), [chapter 08](../../chapters/ch08_efficiency/README.md) and [chapter 18](../../chapters/ch18_evaluation/README.md). The first run takes about 1 minute on a laptop.*

## What you see

A long training stops in the middle, because the rented computer was switched off. The same command starts it again, and no error appears. At the end, the loss is almost as low as before the break. But the shapes are worse than in the middle of the training, although the model has trained twice as long.

![Three rows: seven real shapes, seven new shapes from before the break that are a little soft, and seven shapes from the end with a rough surface full of steps](images/symptom.png)

## Start

Run this in the project folder:

```bash
uv run python labs/lab6_going_pro/run.py
```

It uses the code in [broken.py](broken.py), saves a picture in `labs/lab6_going_pro/output/`, and checks the result. The check fails now. That is right.

There is exactly **one** fault, and it is in `broken.py`. Do not open `fixed.py` yet.

## Find the cause

Answer one question after the other. Write your guess down before you change anything. Open a hint only when you are stuck.

**1.** The last loss looks fine. So which number in the output does not look fine?

<details><summary>Hint</summary>

Compare the loss of the last steps before the break with the first steps after it. The model is the same, so what should the second number be?

</details>

**2.** What can make the loss jump at a break? Write down three things that a training needs to go on.

<details><summary>Hint</summary>

It needs the weights, the data, and the memory of the optimizer. A lost optimizer memory makes the loss a little bumpy. Here it becomes many times larger.

</details>

**3.** The weights are the same before and after the break. What about the data?

<details><summary>Hint</summary>

Add this line to `experiment` in `run.py`, once after `first_start` and once after `go_on`:

```python
print("spread:", saved["tokens"].std((0, 1)))
```

</details>

**4.** Before the break, every spread is 1. After it, they are not. Which numbers do you see instead?

<details><summary>Hint</summary>

Print `saved["std"]`, too. Then compare `first_start` and `go_on` line by line. What does the first one do with the tokens before it returns them?

</details>

**5.** Why does the loss fall again, although the data is wrong? And why are the shapes bad all the same?

<details><summary>Hint</summary>

The model does not know which scale is right. It learns whatever it gets. Now follow a new latent through `make` in `run.py`: what happens to it before the decoder sees it?

</details>

## Check your repair

Change `broken.py`, then run the same command again. It prints `CHECK PASSED` when the fault is gone.

Did you get lost? This brings back the original file:

```bash
git restore labs/lab6_going_pro/broken.py
```

## The answer

<details><summary>Open this only after the check has passed</summary>

`go_on` forgets to scale the latents. The file holds them as the encoder made them, and `first_start` scales them only for its own use. So the model learns with scaled latents before the break, and with unscaled ones after it. For the model, this is a new task, and it learns it: the loss jumps, and then falls again. But at the end, `make` still multiplies each new latent by the spread and adds the mean. The decoder gets latents that are scaled one time too many.

Scale the tokens in `go_on` in the same way as in `first_start`. Even better, let both starts read the latents through the same function, so that they cannot differ. The best test for a break is short: train 20 steps without a break, then 10 steps, a break, and 10 more. Both runs must end with the same numbers. See [The scale of the latent](../../chapters/ch06_autoencoder/README.md#the-scale-of-the-latent).

```diff
-    return {"tokens": tokens, "mean": mean, "std": std}
+    return {"tokens": (tokens - mean) / std, "mean": mean, "std": std}
```

</details>
