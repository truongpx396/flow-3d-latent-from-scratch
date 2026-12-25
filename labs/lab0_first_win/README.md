<!-- GENERATED from lab.toml by labs/common.py: edit lab.toml, not this file -->
# Lab 0: The Chair That Never Forms

One thing in this lab is broken on purpose. Find it, repair it, and let the check confirm it.

*You need [chapter 01](../../chapters/ch01_training_loop/README.md). The first run takes about 30 seconds on a laptop.*

## What you see

A small network should learn the shape of a chair, as in chapter 01. The training runs to the end, and there is no error message. But instead of a chair, only a few crumbs appear.

![The loss jumps up, falls back and then stays high. Below, the grey chair is whole, and the blue one is only crumbs](images/symptom.png)

## Start

Run this in the project folder:

```bash
uv run python labs/lab0_first_win/run.py
```

It uses the code in [broken.py](broken.py), saves a picture in `labs/lab0_first_win/output/`, and checks the result. The check fails now. That is right.

There is exactly **one** fault, and it is in `broken.py`. Do not open `fixed.py` yet.

## Find the cause

Answer one question after the other. Write your guess down before you change anything. Open a hint only when you are stuck.

**1.** Look at the loss curve, and only at the first 20 steps. Does the loss fall from the start?

<details><summary>Hint</summary>

The first value is about 0.09. Then the line shoots up. The scale on the left grows by factors of 10, so a small rise in the picture is a large rise in the number.

</details>

**2.** Now look at the end of the curve. Is the loss at least much lower than at the start? What does a healthy loss look like?

<details><summary>Hint</summary>

Compare with [Read the loss picture](../../chapters/ch01_training_loop/README.md#read-the-loss-picture) in chapter 01. A table there lists four kinds of curves.

</details>

**3.** Is the loop itself right? Find the four lines of every training loop in `broken.py`. Are all of them there, and in the right order?

<details><summary>Hint</summary>

Guess and measure, clear the old slopes, find the new slopes, take a step. If one were missing, the loss would look different: flat, or slowly growing.

</details>

**4.** The loop is fine, so a setting must be wrong. The file has three of them. Which one decides how far each step goes?

<details><summary>Hint</summary>

The number of steps decides how long we train. The batch size decides how many points we look at. Only one is left.

</details>

**5.** Chapter 01 uses 0.003 for the same network. How many times larger is the number here? What happens when you divide it by 10, and by 10 again?

<details><summary>Hint</summary>

Change one number, run the lab, and look at both pictures. Then change it again.

</details>

## Check your repair

Change `broken.py`, then run the same command again. It prints `CHECK PASSED` when the fault is gone.

Did you get lost? This brings back the original file:

```bash
git restore labs/lab0_first_win/broken.py
```

## The answer

<details><summary>Open this only after the check has passed</summary>

The learning rate is 100 times too high. Each step jumps over the valley and lands on the other side. The first steps push the loss above 1,000. That throws the weights so far away that the network hardly recovers.

Lower the rate from `0.3` to `3e-3`. Values from about 0.001 to 0.03 work as well. When a loss jumps, change the learning rate first. See [How large should a step be?](../../chapters/ch01_training_loop/README.md#how-large-should-a-step-be).

```diff
-RATE = 0.3
+RATE = 3e-3
```

</details>
