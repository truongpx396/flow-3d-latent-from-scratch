# Expected outputs

Recorded on 2026-12-31 (Darwin arm64, CPU only, 3.0 minutes in total). Your numbers may differ a little.

<!-- cell 3893fc422b56 -->

No output.

<!-- cell 2c6e0f4c9d6e -->

```text
baseline: 22.00 h planned, 2.00 h spare, at most US$2.08 an hour
     pro: 7.75 h planned, 0.25 h spare, at most US$37.50 an hour
```

<!-- cell 18b72f73d548 -->

```text
                                        smoke       baseline            pro
cells per side                             64            256            512
blocks per side                             8             32             64
width of the detail generator             128            512           1024
layers                                      4             12             12
photo encoder                            tiny   dinov2-small    dinov2-base
steps for the detail                     1000          75000          30000
shapes in one step                         16              8             64
generator                           two_stage      two_stage    three_stage
```

<!-- cell 4532e34ccafb -->

No output.

<!-- cell 9d431079a886 -->

```text
baseline on 1 x RTX 4090
  S4:   68 M weights,   512 tokens,  2.4 M shapes:  1.4 to  4.3 h, planned 6 h
  S5:   68 M weights, 3,007 tokens,  0.6 M shapes:  3.3 to  9.9 h, planned 8 h
pro on 8 x H100
  S4:   72 M weights, 4,096 tokens,  2.6 M shapes:  0.5 to  1.8 h, planned 1 h
  S5:  271 M weights, 3,007 tokens,  1.9 M shapes:  0.7 to  2.6 h, planned 3 h
  S6:  271 M weights, 3,007 tokens,  0.8 M shapes:  0.3 to  1.0 h, planned 1.3 h
```

<!-- cell a4bbeeb64a7a -->

No output.

<!-- cell cf078b7b5384 -->

```text
wide token [0, 0, 0, 1, 1], seat [0, 1, 3, 1, 3], 2 wide tokens
```

<!-- cell 8ae3bf7f3d66 -->

No output.

<!-- cell feea5523c67e -->

No output.

<!-- cell 41d4a03ccd87 -->

```text
  plain:  2255 tokens for an object, 1.21 M weights,   407 ms for one step
 packed:   597 tokens for an object, 1.23 M weights,    56 ms for one step
packed is 7.2 times as fast
```

<!-- cell eb3ea4d73531 -->

```text
200 shapes to learn from, 16 kept for the test
careful: only one split has stool
kinds: bed, chair, lamp, shelf, sofa, stool, table
  S0  read and check the data            0.1 min
  S1  structure autoencoder              0.0 min
  S2  shape autoencoder                  0.3 min
  S3  save latents and photo features    0.1 min
  S4  structure generator                0.1 min
  S5  detail generator                   0.1 min
  S6  materials and splats                     -
  S7  scores and report                  1.0 min
```

<!-- cell b1fcbc0a3709 -->

```text
generator: step 20/40, loss 1.7657 ... Ctrl+C!
the run is stopped, and 20 steps are saved
```

<!-- cell 7ea26b0ebbcc -->

```text
  autoencoder: already trained, skipping
  structure_autoencoder: already trained, skipping
  structure_generator: already trained, skipping
largest difference in all weights: 0.0
```

<!-- cell 3f604b75199b -->

```text
size:        smoke | seed: 0
code:        38ba8b239ed025a9635ecd445e4fa72a1a3a9315-changed
categories:  bed, chair, lamp, shelf, sofa, stool, table
computer:    Darwin arm64 cpu
cost:        1.3 minutes, US$0.0
autoencoder: F-score 0.54
generator:   photo F-score 0.11, coverage 0.50
reused:      nothing
```

<!-- cell 622a09dd31c4 -->

```text
   smoke                        reuses nothing
   smoke --from-scratch-encoder reuses nothing
baseline                        reuses image_encoder
baseline --from-scratch-encoder reuses nothing
     pro                        reuses image_encoder_base
     pro --from-scratch-encoder reuses nothing
```

<!-- cell 45a6947bc858 -->

No output.
