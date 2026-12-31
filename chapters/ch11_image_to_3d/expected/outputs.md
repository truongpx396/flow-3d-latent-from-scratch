# Expected outputs

Recorded on 2026-12-31 (Darwin arm64, CPU only, 5.4 minutes in total). Your numbers may differ a little.

<!-- cell 63dc3d609d1c -->

```text
strength 0: 2
strength 1: 5
strength 3: 11
```

<!-- cell 8a1f5391a700 -->

No output.

<!-- cell 5f8838d2f828 -->

No output.

<!-- cell dbe7e4f67c7a -->

No output.

<!-- cell 5340a555a41c -->

No output.

<!-- cell e5a299939741 -->

```text
[picture] photos.png: Training photos, real photos, and the real photos after cleaning
```

<!-- cell 7a58b7d82395 -->

No output.

<!-- cell 8a1d8154d7da -->

No output.

<!-- cell 4cb78ba0c4e5 -->

No output.

<!-- cell 088ae26d3282 -->

No output.

<!-- cell bd5ef1edad3d -->

No output.

<!-- cell 46ac6e09b39f -->

No output.

<!-- cell 9769d7c4cc3d -->

No output.

<!-- cell 45ceb8ba6c51 -->

No output.

<!-- cell e1057a15303f -->

```text
autoencoder: 103 s
photos and generator: 125 s
loss 1.64 -> 0.48
```

<!-- cell f08226c764c0 -->

```text
[picture] from_photos.png: Unseen photos, the true shapes, and what the model made
overlap with the shape in the photo: 0.54
overlap with the shape in another photo: 0.16
```

<!-- cell fc8f989e525d -->

```text
strength   match   variety   in one piece
       0    0.11      0.82            88%
       1    0.51      0.50            92%
       2    0.54      0.38            94%
       4    0.56      0.29            94%
       8    0.56      0.23            92%
[picture] strengths.png: The same photos and the same noise with five strengths
```

<!-- cell c0eb2b103377 -->

```text
outlines from the front: overlap between tries 0.75
outlines from the side: overlap between tries 0.65
[picture] hidden.png: Front photos, and three tries for each, seen from the side
```

<!-- cell 74b41f51a050 -->

```text
all steps            match 0.54
background left in   match 0.09
not framed           match 0.11
[picture] steps.png: The same toys with all steps, and with one step left out
```

<!-- cell 8632e896f745 -->

```text
[picture] real_photos.png: Real photos, and what our toy model makes of them
```

<!-- cell a5da1c7a14c9 -->

No output.
