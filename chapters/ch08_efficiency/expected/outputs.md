# Expected outputs

Recorded on 2026-12-25 (Darwin arm64, CPU only, 1.7 minutes in total). Your numbers may differ a little.

<!-- cell 006b2fe5da17 -->

No output.

<!-- cell 6931618aa054 -->

No output.

<!-- cell 7587b60c6768 -->

```text
58 weights, 42 kept numbers
together: 1096 bytes
```

<!-- cell 6071c7d4e74d -->

No output.

<!-- cell 3cd96c60f028 -->

```text
[picture] furniture.png: Eight pieces of toy furniture: beds, a sofa, two stools and a lamp
```

<!-- cell 6b27022d0795 -->

```text
make grids         0.511 s    55%
backward           0.209 s    22%
encode             0.089 s    10%
forward            0.085 s     9%
optimizer          0.038 s     4%

Before any training happens: 64% of the time
```

<!-- cell 8167f60f3908 -->

No output.

<!-- cell 285bdf88af77 -->

```text
first call 0.2 s, 2.1 MB on the disk
saved codes equal live codes: True
```

<!-- cell 6ef6664bb29c -->

```text
whole table           0.123 s    293 MB kept
built-in              0.112 s    193 MB kept
```

<!-- cell 9995fc5c2ece -->

```text
float32   [0.333333, 1.001, 100000.0]
bfloat16  [0.333984, 1.0, 99840.0]
float16   [0.333252, 1.000977, inf]
```

<!-- cell 540c51dd4bdf -->

No output.

<!-- cell a1e8ae98ab3f -->

```text
kept in fp32: 192.6 MB, in bf16: 129.0 MB
the loss differs by 0.00%
```

<!-- cell c8729aea6cea -->

```text
keep everything       0.088 s    193 MB kept
checkpointing         0.108 s     13 MB kept
memory divided by 15.1, time times 1.22
```

<!-- cell d66beca5b3f9 -->

No output.

<!-- cell be8fd0c62625 -->

```text
largest difference: 0.000171%
10 shapes at a time keep  482 MB
 4 shapes at a time keep  193 MB
```

<!-- cell 69363010844f -->

No output.

<!-- cell e30d79b624b0 -->

```text
first step, with compiling: 9.0 s
compiled              0.087 s    164 MB kept
same answer: True
```

<!-- cell b1d4da6dc379 -->

No output.

<!-- cell 4c327517e66a -->

```text
before  [0.79, 0.55, 0.25, 0.11, 0.06, 0.04, 0.02, 0.01]
after   [1.1, 0.97, 0.94, 0.77, 0.75, 0.72, 0.68, 0.68]
```

<!-- cell df5345e53fc1 -->

No output.

<!-- cell f4d9947ecd55 -->

```text
AdamW    18 s  loss: [1.22, 0.82, 0.6, 0.49, 0.43]
Muon     24 s  loss: [1.32, 0.75, 0.49, 0.37, 0.33]
```

<!-- cell d8b9f533b4f7 -->

No output.

<!-- cell 04401ef090f9 -->

```text
cells per shape: 1152 to 9628
16 shapes each   64 batches,  46% padding
similar sizes    58 batches,   6% padding
```

<!-- cell 6905b2ffd2d0 -->

```text
                    s per step  speed  MB kept same loss
simple step              0.131   1.0x      191       yes
saved codes              0.041   3.2x      191       yes
built-in attention       0.116   1.1x      174       yes
compiled blocks          0.118   1.1x      165       yes
checkpointing            0.142   0.9x       13       yes  saves memory, costs time
all for speed            0.032   4.0x      165       yes

The whole step is 4.0 times faster.
```

<!-- cell 59ed9222a033 -->

No output.
