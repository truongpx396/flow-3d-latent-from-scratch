# Expected outputs

Recorded on 2026-12-25 (Darwin arm64, CPU only, 0.1 minutes in total). Your numbers may differ a little.

<!-- cell 279d73351262 -->

```text
points  (2, 2) [[3.0, 4.0], [6.0, 8.0]]
squares (2, 2) [[9.0, 16.0], [36.0, 64.0]]
result  (2,) [5.0, 10.0]
```

<!-- cell ebe617d118ef -->

```text
points - center = [[2.0, 3.0], [5.0, 7.0]]
shape: (2, 2)
```

<!-- cell f73d157e1b3b -->

```text
loss 16.00, slope -16.00
new weight 2.60, new loss 0.64
```

<!-- cell 4e9bbf5db228 -->

```text
backward: ['-4.6896', '2.7445', '3.0000', '0.2737', '1.8555']
pushing:  ['-4.6896', '2.7445', '3.0000', '0.2737', '1.8555']
```

<!-- cell e007714880b9 -->

```text
[picture] rates.png: Three loss lines: one falls slowly, one falls fast, and one rises
```

<!-- cell ad56e9cc795d -->

```text
a point in the seat:    -0.03
a point above the seat: 0.17
```

<!-- cell 05518a02c5f0 -->

```text
numbers to learn: 32521
four points in, distances out: (4,)
```

<!-- cell 93290456c128 -->

```text
step   0: loss 0.1443
step 100: loss 0.0066
step 200: loss 0.0059
step 300: loss 0.0030
```

<!-- cell a6a522992612 -->

No output.

<!-- cell b405e412d475 -->

No output.

<!-- cell 2787304246dd -->

```text
stopped: power cut
steps after the restart: 40
exactly the same answers: True
```

<!-- cell 812460508cc0 -->

No output.

<!-- cell aa496f4bc873 -->

No output.

<!-- cell a84718f18ceb -->

No output.

<!-- cell 4fcba61d56fd -->

```text
loss: 0.0941 at the start, 0.0035 at the end
overlap with the true chair: 0.91
[picture] chair.png: The true chair in grey, and the chair stored in the network in blue
```

<!-- cell e1f38cb6f81c -->

```text
[picture] loss.png: The loss falls quickly at first, and then more and more slowly
```
