# Expected outputs

Recorded on 2026-12-25 (Darwin arm64, CPU only, 2.4 minutes in total). Your numbers may differ a little.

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

<!-- cell d265475fb47a -->

```text
autoencoder  loss 0.741 -> 0.047
generator    loss 1.301 -> 0.085
```

<!-- cell 61873b0d0068 -->

```text
[picture] samples.png: Eight new shapes above, and the nearest training shape below each
overlap of each pair: [0.9, 0.95, 0.87, 0.82, 0.88, 0.83, 0.91, 0.94]
```

<!-- cell e0539a756d9f -->

```text
new shapes:  overlap 0.82, almost equal 0%
test shapes: overlap 1.00, almost equal 98%
```

<!-- cell 001b52f97a45 -->

```text
              raw, 300   latent, 300   latent, 1200
good                7%           67%            77%
one piece          85%           91%            93%
closed            100%          100%           100%
```

<!-- cell 5b2bf2497041 -->

```text
4906 vertices, 9808 faces, closed: True
[3D shape] new_shape.glb: A shape that never existed before, as a mesh
```

<!-- cell 35d76e6d5685 -->

No output.
