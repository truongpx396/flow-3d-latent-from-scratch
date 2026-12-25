# Expected outputs

Recorded on 2026-12-25 (Darwin arm64, CPU only, 15.1 minutes in total). Your numbers may differ a little.

<!-- cell ca4388a51062 -->

```text
padding hidden: arrows [2.0, -2.0], after the step [2.0, 4.0]
padding visible: arrows [34.0, 30.0], after the step [18.0, 20.0]
```

<!-- cell c1625c845abe -->

No output.

<!-- cell fe5559618cf9 -->

No output.

<!-- cell c0e07dddf856 -->

No output.

<!-- cell cf5f045992a1 -->

```text
largest answer: 0.75
largest difference after shuffling: 0.0000000
```

<!-- cell d282dbc0390c -->

No output.

<!-- cell ec58d3f7c360 -->

No output.

<!-- cell 828b5234360e -->

```text
flow model: 1,214,600 weights
trained in 288 s
loss 1.90 -> 0.50
```

<!-- cell 5e046269ff28 -->

```text
[picture] samples.png: Sixteen new pieces of furniture, and nearest training shapes
```

<!-- cell b9a8fd758b81 -->

```text
new shapes:  overlap with the nearest training shape 0.87
test shapes: overlap with the nearest training shape 0.93
kinds that the new shapes resemble: {'bed': 7, 'chair': 12, 'lamp': 11, 'shelf': 6, 'sofa': 8, 'stool': 8, 'table': 12}
```

<!-- cell dca0968cbe08 -->

```text
16 vectors: 61 ms for one step
32 vectors: 93 ms for one step
64 vectors: 130 ms for one step
1000 steps: 130 s with 64 vectors, 86 s with a growing set
time saved: 34%
```

<!-- cell 01efd7b92e88 -->

```text
vectors             like furniture   in one piece
64 from the start              83%            90%
16, 32, then 64                92%            89%
```

<!-- cell 807d3056d2fd -->

No output.
