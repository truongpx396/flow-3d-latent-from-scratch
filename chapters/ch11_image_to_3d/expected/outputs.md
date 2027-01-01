# Expected outputs

Recorded on 2027-01-01 (Darwin arm64, CPU only, 4.8 minutes in total). Your numbers may differ a little.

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

<!-- cell 93c8e5760da3 -->

No output.

<!-- cell 1ea24cdf24ca -->

No output.

<!-- cell fd79eeb1808c -->

```text
[picture] photos.png: Training photos, real photos, and the real photos after cleaning
```

<!-- cell fa13c512f2aa -->

No output.

<!-- cell 31d33f76183b -->

No output.

<!-- cell 3e7180004fdb -->

No output.

<!-- cell f49461e1841c -->

No output.

<!-- cell 5d4344ac9bfa -->

No output.

<!-- cell a7300f03e233 -->

No output.

<!-- cell 34df8e5d770a -->

No output.

<!-- cell cbdf9beae6b5 -->

No output.

<!-- cell af6ed56fc143 -->

```text
autoencoder: 120 s
photos and generator: 105 s
loss 1.64 -> 0.48
```

<!-- cell c0c00dcf9690 -->

```text
[picture] from_photos.png: Unseen photos, the true shapes, and what the model made
overlap with the shape in the photo: 0.54
overlap with the shape in another photo: 0.16
```

<!-- cell 68aa64e72e98 -->

```text
strength   match   variety   in one piece
       0    0.11      0.82            88%
       1    0.51      0.50            92%
       2    0.54      0.38            94%
       4    0.56      0.29            94%
       8    0.56      0.23            92%
[picture] strengths.png: The same photos and the same noise with five strengths
```

<!-- cell 27b983f6566c -->

```text
outlines from the front: overlap between tries 0.75
outlines from the side: overlap between tries 0.65
[picture] hidden.png: Front photos, and three tries for each, seen from the side
```

<!-- cell d636cbeb02e1 -->

```text
all steps            match 0.54
background left in   match 0.09
not framed           match 0.11
[picture] steps.png: The same toys with all steps, and with one step left out
```

<!-- cell 92ce418c5309 -->

```text
[picture] real_photos.png: Real photos, and what our toy model makes of them
```

<!-- cell 1e33d8930db0 -->

No output.
