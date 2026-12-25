# Expected outputs

Recorded on 2026-12-25 (Darwin arm64, CPU only, 5.5 minutes in total). Your numbers may differ a little.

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

<!-- cell 297683e51793 -->

No output.

<!-- cell ba59d66916c5 -->

```text
autoencoder: 126 s
photos and generator: 127 s
loss 1.64 -> 0.48
```

<!-- cell 5715569bb39f -->

```text
[picture] from_photos.png: Unseen photos, the true shapes, and what the model made
overlap with the shape in the photo: 0.54
overlap with the shape in another photo: 0.16
```

<!-- cell 7aa6ac6620af -->

```text
strength   match   variety   in one piece
       0    0.11      0.82            88%
       1    0.51      0.50            92%
       2    0.54      0.38            94%
       4    0.56      0.29            94%
       8    0.56      0.23            92%
[picture] strengths.png: The same photos and the same noise with five strengths
```

<!-- cell bd8bd3f9a2ae -->

```text
outlines from the front: overlap between tries 0.75
outlines from the side: overlap between tries 0.65
[picture] hidden.png: Front photos, and three tries for each, seen from the side
```

<!-- cell 4a8820fa0037 -->

```text
all steps            match 0.54
background left in   match 0.09
not framed           match 0.11
[picture] steps.png: The same toys with all steps, and with one step left out
```

<!-- cell a32be2191088 -->

```text
[picture] real_photos.png: Real photos, and what our toy model makes of them
```

<!-- cell 4cadab6ed165 -->

No output.
