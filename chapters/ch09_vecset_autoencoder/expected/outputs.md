# Expected outputs

Recorded on 2026-12-25 (Darwin arm64, CPU only, 2.4 minutes in total). Your numbers may differ a little.

<!-- cell 73de44000d1a -->

```text
shares: [[0.33, 0.33, 0.33], [0.25, 0.25, 0.5]]
vectors: [[8.0, 4.0], [9.0, 3.0]]
same after swapping the points: True
```

<!-- cell de158d83e1ac -->

No output.

<!-- cell 26015a8ed919 -->

```text
[picture] points.png: A chair, its 1,024 surface points, and the 16 and 64 points that ask
```

<!-- cell f8e34a23ec05 -->

No output.

<!-- cell 6d9f864b24b7 -->

No output.

<!-- cell 2d9bc082a01f -->

No output.

<!-- cell ce992e19c126 -->

No output.

<!-- cell 2c74ad55e5b1 -->

No output.

<!-- cell 36dab4203008 -->

No output.

<!-- cell 66bd40676735 -->

No output.

<!-- cell 165b868c5f50 -->

No output.

<!-- cell 919e5a272d89 -->

```text
570,257 weights
1200 steps in 79 s
loss: 0.47 -> 0.038
```

<!-- cell f1963b5727af -->

```text
overlap with unseen objects: 0.85, worst 0.53
[picture] rebuilt.png: Eight unseen pieces of furniture, and the rebuilt versions
```

<!-- cell fed1d3d69544 -->

```text
[picture] any_grid.png: The same eight objects, read with 16, 32 and 64 cells per side
[3D shape] fine.glb: One rebuilt object, read with 64 cells per side
```

<!-- cell 2dad39423b64 -->

```text
vectors  numbers  overlap  angle error  comparisons
      2       16    0.834        13.0°            4
      8       64    0.849        12.6°           64
     32      256    0.848        12.5°        1,024
     64      512    0.848        12.5°        4,096
```

<!-- cell 5bdfeb366c6d -->

```text
grid autoencoder: 600 steps in 39 s
overlap with unseen objects: grid 0.82, vectors 0.85

cells per side   codes of the grid model   vectors
            32                        64        64
            64                       512        64
           128                     4,096        64
           256                    32,768        64
```

<!-- cell 7db84930287b -->

No output.
