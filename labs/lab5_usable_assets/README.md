<!-- GENERATED from lab.toml by labs/common.py: edit lab.toml, not this file -->
# Lab 5: Holes That Are Not There

One thing in this lab is broken on purpose. Find it, repair it, and let the check confirm it.

*You need [chapter 16](../../chapters/ch16_clean_mesh/README.md). The first run takes about 1 minutes on a laptop.*

## What you see

A cleanup step turns all triangles outward before the export. It was tested with a ball and with a box, and both came out perfect. But in a game, the furniture has holes: parts of the seat, the legs and the boards are invisible. The files contain all triangles, and no hole was ever cut.

![A ball and four pieces of furniture seen from below, complete above, and with missing sides below](images/symptom.png)

## Start

Run this in the project folder:

```bash
uv run python labs/lab5_usable_assets/run.py
```

It uses the code in [broken.py](broken.py), saves a picture in `labs/lab5_usable_assets/output/`, and checks the result. The check fails now. That is right.

There is exactly **one** fault, and it is in `broken.py`. Do not open `fixed.py` yet.

## Find the cause

Answer one question after the other. Write your guess down before you change anything. Open a hint only when you are stuck.

**1.** Are triangles really missing? Find a way to be sure.

<details><summary>Hint</summary>

Print `len(good.faces)` and `len(fixed.faces)` inside `experiment` in `run.py`.

</details>

**2.** So all triangles are there, but some cannot be seen. What decides if a triangle is drawn?

<details><summary>Hint</summary>

Our function `draw_mesh`, like most games, skips triangles that look away from the viewer.

</details>

**3.** The ball is perfect. Which parts of the furniture are wrong? What do they have in common?

<details><summary>Hint</summary>

Look at the lower side of the seat, and at the sides of the legs that face each other. In which direction is the middle of the object?

</details>

**4.** Read `look_outward`. What does it compare each triangle with? When is this the same as "outward"?

<details><summary>Hint</summary>

It works for every shape where you can see the whole surface from the middle. Can you see the outside of a chair leg from there?

</details>

**5.** How can a triangle know the outside, without knowing the middle?

<details><summary>Hint</summary>

It can ask its neighbors. Chapter 03 has a function for this: `agree` in `flow3d.data.clean`. It returns which triangles to turn so that all neighbors agree. The last line of the function then handles the case that all of them agree on the wrong side.

</details>

## Check your repair

Change `broken.py`, then run the same command again. It prints `CHECK PASSED` when the fault is gone.

Did you get lost? This brings back the original file:

```bash
git restore labs/lab5_usable_assets/broken.py
```

## The answer

<details><summary>Open this only after the check has passed</summary>

`look_outward` asks the wrong question. It turns every triangle that looks toward the *middle of the object*. For a ball or a box, that is the same as looking inward. For a chair it is not: the lower side of the seat and the inner sides of the legs look toward the middle, and still they look *out of the wood*. So these triangles were turned the wrong way. Most games do not draw triangles that look away from the viewer. That is why they seem to be missing.

Outward cannot be decided for one triangle alone. First let all neighbors agree: two triangles that share an edge must walk along it in opposite directions. Then one question is left for the whole piece: is its volume positive? If not, turn everything. This is what `agree` and `signed_volume` do. See [Step 1: clean up](../../chapters/ch16_clean_mesh/README.md#step-1-clean-up).

```diff
-    away = mesh.triangle_centers() - mesh.vertices.mean(axis=0)
-    wrong = (normals_of(mesh) * away).sum(axis=1) < 0  # it looks toward the middle
+    from flow3d.data.clean import agree
+
+    wrong, _ = agree(mesh.faces)  # neighbors must agree about the outside
```

</details>
