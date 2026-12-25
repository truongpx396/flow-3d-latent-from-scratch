# Expected outputs

Recorded on 2026-12-25 (Darwin arm64, CPU only, 0.8 minutes in total). Your numbers may differ a little.

<!-- cell fa2b2c10e716 -->

No output.

<!-- cell 54a0d1f5708b -->

```text
velocity: [6.0, -3.0]
after step 1: [2.0, 5.0]
after step 2: [4.0, 4.0]
after step 3: [6.0, 3.0]
mix at t = 0.5: [3.0, 4.5]
```

<!-- cell c3cb09218e7c -->

No output.

<!-- cell 9b006394ec3e -->

No output.

<!-- cell a6a2331aa89e -->

```text
[picture] data.png: Random dots, then dots in the form of a chair, a table and a lamp
points: (3000, 2)  labels: (3000,)
```

<!-- cell 9bc4fff2cc9b -->

No output.

<!-- cell 613d961f1e38 -->

No output.

<!-- cell da2726d2ee6a -->

```text
loss at the start: 1.52
loss at the end:   1.08
```

<!-- cell fdfd30cd8bb2 -->

No output.

<!-- cell 4e8a3754f719 -->

```text
[picture] walk.png: Dots move from a round cloud to three pieces of furniture
dots inside their own furniture piece: 97%
```

<!-- cell e67ddd70603e -->

```text
Euler error: 2 steps 0.6000, 4 steps 0.3189, 8 steps 0.1704, 16 steps 0.0886, 32 steps 0.0453, 64 steps 0.0229
Heun error: 2 steps 0.5200, 4 steps 0.1346, 8 steps 0.0298, 16 steps 0.0067, 32 steps 0.0016, 64 steps 0.0004
[picture] errors.png: Both errors fall with more looks, and the error of Heun falls faster
```

<!-- cell 7a047b9271ae -->

No output.

<!-- cell 75c33551ba04 -->

```text
evenly spread: 86.5%, 86.7%, 86.1%
mostly middle: 91.0%, 90.2%, 89.1%
```

<!-- cell 67c6530baa7b -->

No output.

<!-- cell f72553d8be0c -->

```text
strength 0: 35% inside the chair, spread 0.82
strength 1: 97% inside the chair, spread 0.74
strength 3: 100% inside the chair, spread 0.69
strength 8: 100% inside the chair, spread 0.61
[picture] guidance.png: Dots for a chair with guidance strength 0, 1, 3 and 8
```

<!-- cell c6d8ea02b061 -->

No output.

<!-- cell 8f329adff347 -->

No output.

<!-- cell 3dd826ee8a7d -->

No output.

<!-- cell 2930662b2c3e -->

```text
  generator: one-batch check passed (loss fell to 2%)
  generator: step 35/700, loss 2.1430
  generator: step 70/700, loss 0.3422
  generator: step 105/700, loss 0.2441
  generator: step 140/700, loss 0.1865
  generator: step 175/700, loss 0.1452
  generator: step 210/700, loss 0.1274
  generator: step 245/700, loss 0.1040
  generator: step 280/700, loss 0.0890
  generator: step 315/700, loss 0.0853
  generator: step 350/700, loss 0.0881
  generator: step 385/700, loss 0.0672
  generator: step 420/700, loss 0.0613
  generator: step 455/700, loss 0.0616
  generator: step 490/700, loss 0.0614
  generator: step 525/700, loss 0.0545
  generator: step 560/700, loss 0.0525
  generator: step 595/700, loss 0.0526
  generator: step 630/700, loss 0.0481
  generator: step 665/700, loss 0.0467
  generator: step 700/700, loss 0.0486
[picture] shapes.png: Eight new boxes above their nearest training shapes
average overlap with the nearest training shape: 0.90
```
