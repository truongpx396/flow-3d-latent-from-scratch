# Expected outputs

Recorded on 2026-12-31 (Darwin arm64, CPU only, 3.5 minutes in total). Your numbers may differ a little.

<!-- cell 9a645c63afe7 -->

No output.

<!-- cell 1d9c69e64146 -->

```text
cells per side   numbers in the cube   numbers in the band   share
            32                32,768                 9,600   29.3%
            64               262,144                47,448   18.1%
           128             2,097,152               211,712   10.1%
```

<!-- cell acef06b6e403 -->

No output.

<!-- cell 0378656954ec -->

```text
every cell is on the right side: True
largest error near the surface: 0.0e+00
```

<!-- cell 6717448424ee -->

No output.

<!-- cell 38367c0ebefc -->

No output.

<!-- cell cc9b3a3cb26d -->

No output.

<!-- cell 2b06fae7a105 -->

```text
flat   [-1.0, 1.0, 1.0, 3.0] -> [1.0, 2.0, 2.0] -> [-1.0, 1.0, 1.0, 3.0]
corner [-1.0, 1.0, 1.0, 1.0] -> [0.5, 1.0, 1.0] -> [-0.5, 0.5, 0.5, 1.5]
```

<!-- cell e21e3be5d540 -->

No output.

<!-- cell fbaba44c1869 -->

No output.

<!-- cell 64e9a6351136 -->

No output.

<!-- cell 4c8d2106f25b -->

No output.

<!-- cell 9165c4ad805a -->

No output.

<!-- cell 805983c9657c -->

```text
1,126,696 weights, 300 steps in 96 s
loss: 0.38 -> 0.069
```

<!-- cell f38ada7bdd41 -->

```text
tokens: 153 on average, 264 at most
overlap 0.91, F-score 0.987, angle 14°
children chosen rightly: 98.6%
[picture] rebuilt.png: Seven unseen pieces of furniture, and the rebuilt versions
```

<!-- cell fcaee08a3dea -->

```text
model    steps   tokens   overlap   F-score   angle
dense      888      512      0.91     0.995     15°
sparse     300      153      0.91     0.987     14°
```

<!-- cell b4bee07b4dff -->

No output.

<!-- cell 519fb5a21789 -->

```text
cells per side   cells inside, if the sheet is 0.02 thick   thickness in cells
            16                                         34                 0.32
            32                                        246                 0.64
            64                                      1,676                 1.28
           128                                     13,948                 2.56
```

<!-- cell 42d4ed69a740 -->

No output.

<!-- cell 69bbfce45d0b -->

No output.

<!-- cell cdbd302bb880 -->

```text
share of the true surface that is found, and triangles
object       distance grid   dual grid   triangles
closed L               96%         97%     656   736
flat board              0%        100%       0   450
wavy sheet             45%        100%     672   802
```

<!-- cell 0b9d1048553e -->

```text
[picture] open.png: Three objects: the true surface, and what two grids with 16 cells per side keep of it
```
