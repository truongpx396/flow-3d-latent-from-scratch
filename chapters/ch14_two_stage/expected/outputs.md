# Expected outputs

Recorded on 2026-12-31 (Darwin arm64, CPU only, 5.9 minutes in total). Your numbers may differ a little.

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
shape autoencoder: 82 s, overlap 0.89
tokens for each object: 136 on average
```

<!-- cell 1f470d5d7ae4 -->

No output.

<!-- cell 0f81715bc6c2 -->

No output.

<!-- cell 220142b31a47 -->

```text
structure autoencoder: 14 s, unseen structures agree by 100.0%
```

<!-- cell 73e27d0cda53 -->

No output.

<!-- cell 38a859033698 -->

No output.

<!-- cell 893e019c4491 -->

No output.

<!-- cell 5a157bf86a70 -->

```text
stage 1: 100 s
new structures agree with the object in the photo by 73%
with another object: 30%
```

<!-- cell 9de85c14f9b6 -->

```text
[picture] stage1.png: Seven photos, the structures that stage 1 made from them, and the true ones
```

<!-- cell 857bf6891485 -->

No output.

<!-- cell e9bbde978f08 -->

```text
stage 2: 99 s
[picture] stage2.png: Seven photos, the result after each stage, and the true objects
```

<!-- cell 1c6ae1fdf124 -->

```text
                               overlap   F-score at 2%
only the autoencoder              0.89         0.99
true structure, then stage 2      0.60         0.66
stage 1, then stage 2             0.45         0.50
```

<!-- cell ed1d129dd681 -->

No output.

<!-- cell 62a664cd8c7d -->

No output.

<!-- cell 565a61aee2cf -->

```text
rough structure: (4, 8, 8, 8), 155 blocks on average
tokens: (4, 240, 8), filled up to the longest list
trained in this order: structure_autoencoder, structure_generator, generator
```

<!-- cell c40c578b6f0d -->

No output.

<!-- cell fbd106848dac -->

No output.
