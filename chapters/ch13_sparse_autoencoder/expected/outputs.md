# Expected outputs

Recorded on 2026-12-25 (Darwin arm64, CPU only, 7.9 minutes in total). Your numbers may differ a little.

<!-- cell bd85ed47979d -->

No output.

<!-- cell 241834ce8965 -->

```text
cells per side   numbers in the cube   numbers in the band   share
            32                32,768                 9,600   29.3%
            64               262,144                47,448   18.1%
           128             2,097,152               211,712   10.1%
```

<!-- cell 1933387fd298 -->

No output.

<!-- cell 07056247a7f2 -->

```text
every cell is on the right side: True
largest error near the surface: 0.0e+00
```

<!-- cell cb89b0f1db8f -->

No output.

<!-- cell 9a1edf02d3ab -->

No output.

<!-- cell 5c0ece4a89b7 -->

```text
flat   [-1.0, 1.0, 1.0, 3.0] -> [1.0, 2.0, 2.0] -> [-1.0, 1.0, 1.0, 3.0]
corner [-1.0, 1.0, 1.0, 1.0] -> [0.5, 1.0, 1.0] -> [-0.5, 0.5, 0.5, 1.5]
```

<!-- cell caf2721926cd -->

No output.

<!-- cell 046e8bd2dffd -->

No output.

<!-- cell c5e84c3d83e4 -->

No output.

<!-- cell 98568fca0ff1 -->

No output.

<!-- cell e538166c3ee0 -->

No output.

<!-- cell eaafeffe2cca -->

```text
1,126,696 weights, 300 steps in 207 s
loss: 0.38 -> 0.069
```

<!-- cell c662bd1fca25 -->

```text
tokens: 153 on average, 264 at most
overlap 0.91, F-score 0.987, angle 14°
children chosen rightly: 98.6%
[picture] rebuilt.png: Seven unseen pieces of furniture, and the rebuilt versions
```

<!-- cell 4fcee7261732 -->

```text
model    steps   tokens   overlap   F-score   angle
dense      520      512      0.89     0.993     16°
sparse     300      153      0.91     0.987     14°
```

<!-- cell a99b39efdcdc -->

No output.

<!-- cell 5ec40946e03c -->

```text
cells per side   cells inside, if the sheet is 0.02 thick   thickness in cells
            16                                         34                 0.32
            32                                        246                 0.64
            64                                      1,676                 1.28
           128                                     13,948                 2.56
```

<!-- cell 7c455aea3e71 -->

No output.

<!-- cell 0ffb4fcc1e69 -->

No output.

<!-- cell 03d08d72e598 -->

```text
share of the true surface that is found, and triangles
object       distance grid   dual grid   triangles
closed L               96%         97%     656   736
flat board              0%        100%       0   450
wavy sheet             45%        100%     672   802
```

<!-- cell 54ef5edac746 -->

```text
[picture] open.png: Three objects: the true surface, and what two grids with 16 cells per side keep of it
```
