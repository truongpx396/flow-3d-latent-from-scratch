# Expected outputs

Recorded on 2026-12-26 (Darwin arm64, CPU only, 4.8 minutes in total). Your numbers may differ a little.

<!-- cell 833df2a795d8 -->

```text
..####..
..##.#..
..##....
..##....
..##....
..##....
..##.#..
..####..
16 answers and 24 numbers, instead of 64 numbers
```

<!-- cell 7fed75066b9d -->

No output.

<!-- cell 0e8d6636d116 -->

```text
shape autoencoder: 71 s, overlap 0.89
tokens for each object: 136 on average
```

<!-- cell 1f470d5d7ae4 -->

No output.

<!-- cell 0f81715bc6c2 -->

No output.

<!-- cell 220142b31a47 -->

```text
structure autoencoder: 12 s, unseen structures agree by 100.0%
```

<!-- cell f94b3462a007 -->

No output.

<!-- cell 2d94abdd7ba4 -->

No output.

<!-- cell 0692c0f35452 -->

No output.

<!-- cell ea7092577a4c -->

```text
stage 1: 82 s
new structures agree with the object in the photo by 73%
with another object: 30%
```

<!-- cell e01c804be289 -->

```text
[picture] stage1.png: Seven photos, the structures that stage 1 made from them, and the true ones
```

<!-- cell eacb3d074ba1 -->

No output.

<!-- cell bf1095926235 -->

```text
stage 2: 80 s
[picture] stage2.png: Seven photos, the result after each stage, and the true objects
```

<!-- cell 736a5a0637a7 -->

```text
                               overlap   F-score at 2%
only the autoencoder              0.89         0.99
true structure, then stage 2      0.60         0.66
stage 1, then stage 2             0.45         0.50
```

<!-- cell e936c7ea4fa8 -->

No output.

<!-- cell 73a560b032c0 -->

No output.

<!-- cell 0bfde5ad33c3 -->

```text
rough structure: (4, 8, 8, 8), 155 blocks on average
tokens: (4, 240, 8), filled up to the longest list
trained in this order: structure_autoencoder, structure_generator, generator
```

<!-- cell f1c345f9b744 -->

No output.

<!-- cell e094829a3b5f -->

No output.
