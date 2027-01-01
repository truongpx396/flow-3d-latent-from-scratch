# Expected outputs

Recorded on 2027-01-02 (Darwin arm64, CPU only, 1.7 minutes in total). Your numbers may differ a little.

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
make grids         0.455 s    54%
backward           0.180 s    21%
encode             0.091 s    11%
forward            0.071 s     8%
optimizer          0.040 s     5%

Before any training happens: 65% of the time
```

<!-- cell 8167f60f3908 -->

No output.

<!-- cell 285bdf88af77 -->

```text
first call 0.3 s, 2.1 MB on the disk
saved codes equal live codes: True
```

<!-- cell 6ef6664bb29c -->

```text
whole table           0.101 s    293 MB kept
built-in              0.078 s    193 MB kept
```

<!-- cell 9995fc5c2ece -->

```text
float32   [0.333333, 1.001, 100000.0]
bfloat16  [0.333984, 1.0, 99840.0]
float16   [0.333252, 1.000977, inf]
```

<!-- cell 036a447050d6 -->

No output.

<!-- cell d563cb55b74f -->

No output.

<!-- cell 1a2149759495 -->

```text
tiny in fp16:       0.0
scaled, then back:  1e-08
fast format here:   fp32
```

<!-- cell 000623d01d30 -->

```text
kept in fp32: 192.6 MB, in bf16: 129.0 MB
the loss differs by 0.00%
```

<!-- cell 0415b4836701 -->

```text
keep everything       0.063 s    193 MB kept
checkpointing         0.070 s     13 MB kept
memory divided by 15.1, time times 1.12
```

<!-- cell 73e98194cf44 -->

No output.

<!-- cell 7f75b660855e -->

```text
largest difference: 0.000171%
10 shapes at a time keep  482 MB
 4 shapes at a time keep  193 MB
```

<!-- cell e11d8ed253de -->

No output.

<!-- cell a06fd323a13d -->

```text
first step, with compiling: 7.0 s
compiled              0.049 s    164 MB kept
same answer: True
```

<!-- cell a04e5c2705ac -->

No output.

<!-- cell 93598142cfb3 -->

```text
before  [0.79, 0.55, 0.25, 0.11, 0.06, 0.04, 0.02, 0.01]
after   [1.1, 0.97, 0.94, 0.77, 0.75, 0.72, 0.68, 0.68]
```

<!-- cell c72466b52a39 -->

No output.

<!-- cell ad4d5faf3f39 -->

```text
AdamW    20 s  loss: [1.22, 0.82, 0.6, 0.49, 0.43]
Muon     13 s  loss: [1.32, 0.75, 0.49, 0.37, 0.33]
```

<!-- cell 18da3c534821 -->

No output.

<!-- cell de4279f2f207 -->

```text
cells per shape: 1152 to 9628
16 shapes each   64 batches,  46% padding
similar sizes    58 batches,   6% padding
```

<!-- cell 3018949210c8 -->

```text
                    s per step  speed  MB kept same loss
simple step              0.190   1.0x      191       yes
saved codes              0.056   3.4x      191       yes
built-in attention       0.167   1.1x      174       yes
compiled blocks          0.163   1.2x      165       yes
checkpointing            0.189   1.0x       13       yes  saves memory, costs time
all for speed            0.039   4.9x      165       yes

The whole step is 4.9 times faster.
```

<!-- cell 12bc41ab0257 -->

No output.
