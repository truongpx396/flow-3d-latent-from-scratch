<!-- GENERATED from lab.toml by labs/common.py: edit lab.toml, not this file -->
# Lab 2: Good Parts, Bad Shapes

One thing in this lab is broken on purpose. Find it, repair it, and let the check confirm it.

*You need [chapter 06](../../chapters/ch06_autoencoder/README.md) and [chapter 07](../../chapters/ch07_latent_generator/README.md). The first run takes about 2 minutes on a laptop.*

## What you see

This is a small version of milestone M2. The autoencoder rebuilds unseen shapes well, and the loss of the flow model falls nicely. Both parts seem fine. But every new shape is the same ragged block, whatever the noise was.

![Three rows: seven real shapes, the same shapes rebuilt well, and seven new shapes that are all the same ragged block](images/symptom.png)

## Start

Run this in the project folder:

```bash
uv run python labs/lab2_generative_core/run.py
```

It uses the code in [broken.py](broken.py), saves a picture in `labs/lab2_generative_core/output/`, and checks the result. The check fails now. That is right.

There is exactly **one** fault, and it is in `broken.py`. Do not open `fixed.py` yet.

## Find the cause

Answer one question after the other. Write your guess down before you change anything. Open a hint only when you are stuck.

**1.** Which of the three rows in the picture are good? Which part of the model does each row test?

<details><summary>Hint</summary>

The second row uses the encoder and the decoder. The third row uses the flow model and the decoder. So the decoder works, at least with latents that come from the encoder.

</details>

**2.** Is the flow model the problem? Look at its loss. What would you expect to see if it had learned nothing?

<details><summary>Hint</summary>

The loss falls from about 1.8 to about 0.2. A model that has learned nothing would stay near its first value. So the flow model has learned something.

</details>

**3.** Both parts work alone. What lies between them, on the way from the flow model to the decoder?

<details><summary>Hint</summary>

Follow `make_shapes` in `broken.py`, line by line. Chapter 07 calls this step "scale back".

</details>

**4.** What does the decoder know, and what does it get? Print the mean and the spread of every channel for the latents of the encoder. Then do the same for `raw`. Do they agree?

<details><summary>Hint</summary>

Add this line to `make_shapes`, after `raw` is made:

```python
print("decoder gets:", raw.mean((0, 1)), raw.std((0, 1)))
```

Print `mean` and `std` in the same function. They describe what the encoder made.

</details>

**5.** The numbers do not agree. But do you find the same numbers somewhere else? What must have happened to them?

<details><summary>Hint</summary>

Compare the *means* that the decoder gets with the *spreads* that the encoder made.

</details>

## Check your repair

Change `broken.py`, then run the same command again. It prints `CHECK PASSED` when the fault is gone.

Did you get lost? This brings back the original file:

```bash
git restore labs/lab2_generative_core/broken.py
```

## The answer

<details><summary>Open this only after the check has passed</summary>

The scale is undone with the wrong numbers. `unscale` expects the mean first and the spread second, but it receives them the other way round. So each channel is multiplied by its mean, which is close to zero. That wipes out almost everything the flow model has made. Then the spread is added, and it is the same for every shape. No error appears, because both have the same form: one number per channel.

Pass the two in the right order. Even better, use names, as in `unscale(tokens, mean=mean, std=std)`. Then a swap cannot happen. Our library stores both numbers inside `Latent`, so that nobody has to pass them around. See [The scale of the latent](../../chapters/ch06_autoencoder/README.md#the-scale-of-the-latent).

```diff
-    raw = unscale(tokens, std, mean)
+    raw = unscale(tokens, mean, std)
```

</details>
