# Expected outputs

Recorded on 2026-12-25 (Darwin arm64, CPU only, 0.0 minutes in total). Your numbers may differ a little.

<!-- cell 0a9ef30ebfc6 -->

```text
row : (3,) torch.float32 cpu
grid: (2, 32, 32, 32) holds 65536 numbers
count to five: [0, 1, 2, 3, 4]
five even steps from 0 to 1: [0.0, 0.25, 0.5, 0.75, 1.0]
```

<!-- cell d80867beb88e -->

```text
same numbers with the same seed: True
```

<!-- cell 3814c7bbd8b8 -->

```text
tensor([[ 0,  1,  2,  3],
        [ 4,  5,  6,  7],
        [ 8,  9, 10, 11]])
row 1        : [4, 5, 6, 7]
column 2     : [2, 6, 10]
rows 0 and 1 : (2, 4)
last row     : [8, 9, 10, 11]
```

<!-- cell dc6c2eddfd34 -->

```text
tensor([[False, False, False, False],
        [False, False, False,  True],
        [ True,  True,  True,  True]])
numbers above 6: [7, 8, 9, 10, 11]
how many: 5
```

<!-- cell ce845fdd9645 -->

```text
points (4, 3) and faces (2, 3)
points[faces] (2, 3, 3) = triangles, corners, x-y-z
```

<!-- cell e874cf882295 -->

```text
reshape  : [[1, 2], [3, 4], [5, 6]]
transpose: [[1, 4], [2, 5], [3, 6]]
```

<!-- cell 3042e525c594 -->

```text
mean of everything: 4.0
mean per row      : [2.0, 6.0]
mean per column   : [2.5, 3.5, 6.0]
shape with keepdim: (2, 1)
```

<!-- cell 9747957f997b -->

```text
error: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 3
fixed: (8, 4, 4, 4)
```

<!-- cell d9ecc8e68910 -->

```text
one number: 11.0
(1, 0) after a quarter turn: [0.0, 1.0]
many matrices at once: (8, 10, 3)
```

<!-- cell e685c7b5c4e7 -->

```text
wrong: (8, 8)  right: (8,)
```
