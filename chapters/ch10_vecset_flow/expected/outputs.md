# Expected outputs

Recorded on 2027-01-01 (Darwin arm64, CPU only, 3.3 minutes in total). Your numbers may differ a little.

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
trained in 32 s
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

<!-- cell da8438679044 -->

```text
16 vectors: 11 ms for one step
32 vectors: 16 ms for one step
64 vectors: 25 ms for one step
1000 steps: 25 s with 64 vectors, 16 s with a growing set
time saved: 37%
```

<!-- cell 340d0d164c79 -->

```text
vectors             like furniture   in one piece
64 from the start              83%            90%
16, 32, then 64                92%            89%
```

<!-- cell a3e34fc0c120 -->

No output.
