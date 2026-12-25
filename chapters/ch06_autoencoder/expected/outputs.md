# Expected outputs

Recorded on 2026-12-25 (Darwin arm64, CPU only, 2.3 minutes in total). Your numbers may differ a little.

<!-- cell b0d64138910b -->

```text
[3.0, 6, 6, 3] -> code 3.0 -> [3.0, 6.0, 6.0, 3.0]
[3, 6, 5, 3] -> code 2.8 -> [2.8, 5.6, 5.6, 2.8]
[3, 0, 0, -3] -> code 0.0 -> [0.0, 0.0, 0.0, 0.0]
```

<!-- cell 7c36ecb684c5 -->

No output.

<!-- cell 9cbb4ddeb29e -->

No output.

<!-- cell 28a7cfd1cc5a -->

No output.

<!-- cell ed5180eabf73 -->

No output.

<!-- cell b33ff3fd7a29 -->

```text
869,777 weights
step 0: loss 0.673
step 20: loss 0.142
step 40: loss 0.066
step 60: loss 0.046
```

<!-- cell fb6c51aebe45 -->

No output.

<!-- cell d2bb07677880 -->

```text
overlap      0.952
fscore       0.963 (range 0.944 to 0.979)
normal_error_deg 9.74 (range 8.57 to 11)
```

<!-- cell d8c1598bbdbc -->

```text
[picture] rebuilt.png: Eight original shapes above, and their rebuilt versions below
overlap of each: [0.96, 0.97, 0.96, 0.99, 0.96, 0.78, 0.8, 0.81]
```

<!-- cell 0f8568bc858c -->

```text
KL weight 0.0    exact codes 0.951, disturbed codes 0.837
KL weight 0.001  exact codes 0.952, disturbed codes 0.854
KL weight 0.1    exact codes 0.926, disturbed codes 0.896
```

<!-- cell 0d7b1155c48b -->

```text
spread of each channel: [1.18, 0.89, 0.67, 1.9, 1.02, 0.96, 0.84, 1.18]
after scaling:          [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
back again, largest error: 0.000000
```

<!-- cell 4352d35e7c6e -->

```text
averages:  4096 numbers per shape, overlap 0.964
averages:   512 numbers per shape, overlap 0.865
learned:    512 numbers per shape, overlap 0.952
```

<!-- cell b0dac066d3c2 -->

No output.
