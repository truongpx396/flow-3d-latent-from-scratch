<!-- GENERATED from lab.toml by labs/common.py: edit lab.toml, not this file -->
# Lab 3: It Worked With Seven Photos

One thing in this lab is broken on purpose. Find it, repair it, and let the check confirm it.

*You need [chapter 11](../../chapters/ch11_image_to_3d/README.md). The first run takes about 2 minutes on a laptop.*

## What you see

This is a small version of milestone M3. It makes shapes from photos. The team tested it with 64 photos of unseen objects, all in one batch, and the shapes matched. Then the first visitor sent a single photo and got a round lump. The next visitor sent another photo and got nearly the same lump.

![Four rows: seven photos, the real shapes, seven matching shapes made from all photos at once, and seven similar lumps made from one photo at a time](images/symptom.png)

## Start

Run this in the project folder:

```bash
uv run python labs/lab3_photo_to_3d/run.py
```

It uses the code in [broken.py](broken.py), saves a picture in `labs/lab3_photo_to_3d/output/`, and checks the result. The check fails now. That is right.

There is exactly **one** fault, and it is in `broken.py`. Do not open `fixed.py` yet.

## Find the cause

Answer one question after the other. Write your guess down before you change anything. Open a hint only when you are stuck.

**1.** The third and the fourth row use the same photos, the same noise and the same trained model. What is the only difference?

<details><summary>Hint</summary>

Look at the two lines in `experiment` in `run.py` that fill `together` and `alone`.

</details>

**2.** Does the generator work? Name one fact that speaks for it, and one that speaks against it.

<details><summary>Hint</summary>

The third row matches its photos, so the generator can follow a photo. The fourth row is bad, but the generator is the same. So look at what it receives.

</details>

**3.** The model should get the same tokens for a photo, whether it comes alone or with others. Does it?

<details><summary>Hint</summary>

Add these lines to `experiment` in `run.py`, before `together` is made:

```python
print("in a group:", reader.read(photos)[0].abs().mean())
print("alone:     ", reader.read(photos[:1])[0].abs().mean())
```

</details>

**4.** One of the two numbers is exactly 0. Which line in `broken.py` can turn a whole photo into zeros?

<details><summary>Hint</summary>

Take a group with one number, such as 7. What is its mean? What is 7 minus this mean?

</details>

**5.** Which mean and which spread did the generator see in its training? Where are they now?

<details><summary>Hint</summary>

Read `__init__` of `PhotoReader`. It stores two values. Who uses them?

</details>

## Check your repair

Change `broken.py`, then run the same command again. It prints `CHECK PASSED` when the fault is gone.

Did you get lost? This brings back the original file:

```bash
git restore labs/lab3_photo_to_3d/broken.py
```

## The answer

<details><summary>Open this only after the check has passed</summary>

`read` measures the mean and the spread on the photos that it gets. With 64 photos, that is nearly the scale of the training photos, so nobody notices. But a single photo is its own mean. Subtract it, and only zeros are left. So every visitor's photo turns into the same empty tokens, and the generator has to guess. No error appears, because the tokens still have the right form.

Use the scale of the training photos, always. `PhotoReader` has stored it already, in `self.mean` and `self.spread`. A scale belongs to the model, like its weights. So measure it once, save it with the model, and never measure it again. See [Photos become tokens](../../chapters/ch11_image_to_3d/README.md#photos-become-tokens).

```diff
-        mean, spread = scale_of(tokens)
+        mean, spread = self.mean, self.spread
```

</details>
