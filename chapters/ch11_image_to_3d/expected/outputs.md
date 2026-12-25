# Expected outputs

Recorded on 2026-12-26 (Darwin arm64, CPU only, 5.1 minutes in total). Your numbers may differ a little.

<!-- cell 63dc3d609d1c -->

```text
strength 0: 2
strength 1: 5
strength 3: 11
```

<!-- cell 0fb3a3f1f55b -->

No output.

<!-- cell 72c46d6ed310 -->

No output.

<!-- cell 94ed17d99e15 -->

No output.

<!-- cell 3ea113ff30dd -->

No output.

<!-- cell a71fd27db49d -->

```text
[picture] photos.png: Training photos, real photos, and the real photos after cleaning
```

<!-- cell c3bd63ff1b95 -->

No output.

<!-- cell d3c963a3e84d -->

No output.

<!-- cell 5035b61c796b -->

No output.

<!-- cell c608e370b217 -->

No output.

<!-- cell bfc58b6b7769 -->

No output.

<!-- cell 8b6bfda9421f -->

No output.

<!-- cell cf9cc01df1f9 -->

No output.

<!-- cell b9b64c0068d7 -->

No output.

<!-- cell df217e9b4a06 -->

```text
autoencoder: 100 s
photos and generator: 105 s
loss 1.64 -> 0.48
```

<!-- cell 87a4d7601e90 -->

```text
[picture] from_photos.png: Unseen photos, the true shapes, and what the model made
overlap with the shape in the photo: 0.54
overlap with the shape in another photo: 0.16
```

<!-- cell 624225d9a654 -->

```text
strength   match   variety   in one piece
       0    0.11      0.82            88%
       1    0.51      0.50            92%
       2    0.54      0.38            94%
       4    0.56      0.29            94%
       8    0.56      0.23            92%
[picture] strengths.png: The same photos and the same noise with five strengths
```

<!-- cell a400699bbc03 -->

```text
outlines from the front: overlap between tries 0.75
outlines from the side: overlap between tries 0.65
[picture] hidden.png: Front photos, and three tries for each, seen from the side
```

<!-- cell ddca32a52a8b -->

```text
all steps            match 0.54
background left in   match 0.09
not framed           match 0.11
[picture] steps.png: The same toys with all steps, and with one step left out
```

<!-- cell 75d6fcd1d0b9 -->

```text
[picture] real_photos.png: Real photos, and what our toy model makes of them
```

<!-- cell 5311b3e9e4c4 -->

No output.
