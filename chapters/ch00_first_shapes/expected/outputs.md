# Expected outputs

Recorded on 2026-12-25 (Darwin arm64, CPU only, 1.8 minutes in total). Your numbers may differ a little.

<!-- cell d8dcf0be655e -->

```text
flow3d 0.1.0
PyTorch is ready: True
```

<!-- cell 43f7e4805051 -->

```text
training shapes: (4000, 32, 32, 32)
the first eight: box, box, box, box, cylinder, sphere, cylinder, cylinder
[picture] training.png: Eight boxes, cylinders and balls
```

<!-- cell 9d5254593394 -->

```text
half and half: [0.0, -1.0, -0.5, 0.5, 1.0, 0.0, 0.5, -0.5]
lower average: -0.25  upper average: 0.25
```

<!-- cell 1fd977123df0 -->

```text
[picture] noise.png: One shape that disappears in more and more noise
```

<!-- cell d3c288e4124f -->

```text
the model has 1,237,184 numbers to learn
less than 15 minutes: True
```

<!-- cell 7768fe416087 -->

```text
  generator: one-batch check passed (loss fell to 2%)
  generator: step 60/1200, loss 1.5436
  generator: step 120/1200, loss 0.2507
  generator: step 180/1200, loss 0.1645
  generator: step 240/1200, loss 0.1145
  generator: step 300/1200, loss 0.0965
  generator: step 360/1200, loss 0.0765
  generator: step 420/1200, loss 0.0653
  generator: step 480/1200, loss 0.0582
  generator: step 540/1200, loss 0.0524
  generator: step 600/1200, loss 0.0488
  generator: step 660/1200, loss 0.0445
  generator: step 720/1200, loss 0.0404
  generator: step 780/1200, loss 0.0391
  generator: step 840/1200, loss 0.0364
  generator: step 900/1200, loss 0.0332
  generator: step 960/1200, loss 0.0326
  generator: step 1020/1200, loss 0.0309
  generator: step 1080/1200, loss 0.0306
  generator: step 1140/1200, loss 0.0306
  generator: step 1200/1200, loss 0.0291
  report: scoring and drawing
```

<!-- cell 247e7bcbaffd -->

```text
[picture] samples.png: Eight new shapes above their nearest training shapes
overlap with the nearest one: 0.92 0.78 0.87 0.86 0.90 0.98 0.90 0.91
```

<!-- cell 75aa3f2a64e0 -->

```text
[3D shape] best.glb: The new shape with the highest overlap, seen from four sides
4,136 corners and 8,268 triangles
```

<!-- cell c6b0a6df4c7e -->

```text
meshes without holes:              100%
shape kept by the autoencoder:     0.99 of 1.00
seconds for one new shape:         0.02
```
