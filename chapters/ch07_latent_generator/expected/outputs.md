# Expected outputs

Recorded on 2026-12-25 (Darwin arm64, CPU only, 4.0 minutes in total). Your numbers may differ a little.

<!-- cell 8d2224d307e1 -->

```text
mixed: [2.0, 0.0]  target: [2.0, 2.0]
after the step: [2.9, 1.1]
scaled back:    [2.45, 2.2]
```

<!-- cell 9955d189f796 -->

No output.

<!-- cell e021ecf68e5b -->

No output.

<!-- cell 9cc71cd834f7 -->

```text
autoencoder  loss 0.695 -> 0.042
generator    loss 1.303 -> 0.086
```

<!-- cell 1645da4792e0 -->

```text
[picture] samples.png: Eight new shapes above, and the nearest training shape below each
overlap of each pair: [0.86, 0.95, 0.87, 0.89, 0.88, 0.81, 0.92, 0.95]
```

<!-- cell 1d799c128988 -->

```text
new shapes:  overlap 0.82, almost equal 0%
test shapes: overlap 1.00, almost equal 98%
```

<!-- cell c99f551358ab -->

```text
              raw, 300   latent, 300   latent, 1200
good                7%           64%            73%
one piece          86%           93%            96%
closed            100%           99%           100%
```

<!-- cell 59824fd33335 -->

```text
4786 vertices, 9568 faces, closed: True
[3D shape] new_shape.glb: A shape that never existed before, as a mesh
```

<!-- cell 2e6e2014e7f6 -->

No output.
