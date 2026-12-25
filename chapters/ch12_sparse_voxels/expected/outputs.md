# Expected outputs

Recorded on 2026-12-26 (Darwin arm64, CPU only, 0.2 minutes in total). Your numbers may differ a little.

<!-- cell eaae53c0272c -->

```text
cells per side      all cells    active   share
            16          4,096       989   24.1%
            32         32,768     4,566   13.9%
            64        262,144    19,004    7.2%
           128      2,097,152    72,516    3.5%
```

<!-- cell e9e61c14fb30 -->

```text
width 4: keys [3, 4, 5, 14]. The cell below (1, 0) has 3: True
width 6: keys [10, 13, 14, 27]. The cell below (1, 0) has 12: False
```

<!-- cell 80f5c61f580c -->

No output.

<!-- cell 486b441771f5 -->

No output.

<!-- cell 5f52fca3f0e5 -->

No output.

<!-- cell e2fd990ff03d -->

```text
24 objects with 109,576 cells, [6818, 3704, 3744, 4962, 5280, 1644] ... in each
first rows: [[0, 2, 8, 0], [0, 2, 8, 1], [0, 2, 8, 2]]
the same after a round trip: True
```

<!-- cell 191f15e92555 -->

No output.

<!-- cell 1ecfb9ccdab7 -->

```text
largest difference at active cells: 1.4e-06
the dense result also has numbers in 197,648 cells
our list still has 109,576 cells
```

<!-- cell 068361743acf -->

No output.

<!-- cell 2438e8e3bd44 -->

```text
cells: 109,576 -> 19,346 -> 3,630
the finer list came back: True
[picture] scales.png: Six toys, and their active cells at three scales
```

<!-- cell c2dda4111f2c -->

No output.

<!-- cell 49432a3ba990 -->

```text
largest difference: 8.9e-08
rows of 320 tokens, 53% of them are filling
```

<!-- cell ee00b2dcbde5 -->

```text
cells per side   memory: cube     list      time: cube     list
            32       8.4 MB   3.2 MB        4.2 ms   3.5 ms
            64      67.1 MB  12.8 MB       34.5 ms   7.8 ms
           128     536.9 MB  51.5 MB     1755.4 ms  25.3 ms
```

<!-- cell 544513e21509 -->

```text
object       area   guess at 64   counted
bed          2.91        23,810    27,168
sofa         1.97        16,152    15,586
stool        2.09        17,097    16,896
bed          2.11        17,279    19,926
bed          2.33        19,121    21,280
lamp         0.93         7,589     7,072
```

<!-- cell fee6ca928adf -->

No output.
