# Expected outputs

Recorded on 2026-12-26 (Darwin arm64, CPU only, 3.5 minutes in total). Your numbers may differ a little.

<!-- cell f88a00a9f321 -->

No output.

<!-- cell d4aef7c127ff -->

```text
F-score: 0.686
```

<!-- cell badc11263a21 -->

No output.

<!-- cell 7399ed9eba2e -->

No output.

<!-- cell 17b204ef9bcb -->

```text
[picture] broken.png: One chair in six versions, from the front and the back
```

<!-- cell adcc708db46e -->

```text
                     F 1%   F 2%   F 5%   worst  angle   edges
the same chair       0.96   1.00   1.00    1.5%     3°   0.63%
moved 3 cells        0.52   0.64   1.00    4.9%    28°   2.14%
round edges          0.79   1.00   1.00    2.2%    13°   1.65%
bumpy                0.77   0.99   1.00    4.9%    19°   0.80%
a leg is missing     0.92   0.95   0.96   28.9%    11°   2.61%
with a crumb         0.96   0.99   0.99   25.6%     3°   0.63%
```

<!-- cell 10337a7b30ae -->

No output.

<!-- cell 245b877af998 -->

No output.

<!-- cell 813cf607434b -->

```text
                     coverage  same set  copies  one piece
a perfect model           53%       55%     44%       100%
always one chair           2%       98%      0%       100%
makes only chairs         19%       87%      6%       100%
hands out copies          61%       47%    100%       100%
breaks everything         56%       52%      2%        50%
unseen real shapes that look like copies: 45%
```

<!-- cell e4de996c2f6d -->

```text
[picture] fooled.png: Eight perfect shapes above, and the same shapes with holes below
```

<!-- cell 2c7e06bbeaea -->

No output.

<!-- cell d0eb0ef57a29 -->

No output.

<!-- cell ba96bd513455 -->

No output.

<!-- cell b75781112361 -->

```text
right object 0.85, wrong object 0.55
the right object is the best of all 24 for 75% of the photos
```

<!-- cell 8abb2bc1ef47 -->

```text
[picture] outlines.png: A chair fits the outline of its own photo, not that of another
```

<!-- cell c5d9d1215c07 -->

No output.

<!-- cell 90384984bd2f -->

```text
the same chair: {'valid': True, 'closed': True, 'pieces': 1, 'crumbs': 0, 'triangles': 15676}
with a crumb: {'valid': True, 'closed': True, 'pieces': 2, 'crumbs': 1, 'triangles': 15924}
```

<!-- cell 64386a27562e -->

No output.

<!-- cell bc89114f960f -->

```text
equal models, 32 objects:            6% wrong alarms
2% better, 32 objects, no pairs:     found in 0%
2% better, 32 objects, with pairs:   found in 78%
```

<!-- cell 54a1f22f7305 -->

No output.

<!-- cell 84ea03261499 -->

No output.

<!-- cell f3d39477502f -->

No output.

<!-- cell 87893b0d2117 -->

No output.

<!-- cell 83025c7d8336 -->

No output.

<!-- cell ce96daedccc9 -->

No output.

<!-- cell d6941ec0827b -->

No output.

<!-- cell f79c40e83d37 -->

No output.

<!-- cell c30880c7460d -->

No output.

<!-- cell 8ef58507538b -->

No output.

<!-- cell 1308ec09e0a6 -->

```text
  autoencoder: one-batch check passed (loss fell to 11%)
  generator: one-batch check passed (loss fell to 5%)
  report: scoring and drawing
  autoencoder: taken from TEMP/short
  generator: one-batch check passed (loss fell to 5%)
  report: scoring and drawing
the longer run:
  autoencoder
    fscore_2pct                 0.811
    chamfer                     0.029
    normal_error_deg            30.223
    sharp_edge_error            0.025
    objects                     32
  generator
    samples                     32
    coverage                    0.531
    nearest_neighbor_accuracy   0.734
    nearest_train_fscore        0.691
  mesh
    valid_file_rate             1.0
    clean_closed_rate           1.0
    one_piece_rate              0.375
    median_faces                5036
  speed
    seconds_per_asset           0.005
    generator_seconds           0.00697
    sampling_steps              25
    peak_memory_gb              2.32
```

<!-- cell 99f46ee4dc33 -->

```text
[picture] report.png: The picture of the report: new, copied, unseen and rebuilt shapes
```

<!-- cell d07393068a7e -->

No output.

<!-- cell 1c7b6bb8c44e -->

```text
short  generator 8.0 ms, whole shape 8.9 ms
long   generator 9.3 ms, whole shape 10.2 ms

The same model twice
                                         first  second  range of the difference  second run is
autoencoder: F-score at 2%               0.817   0.817  +0.000 to +0.000         no real difference
autoencoder: angle between surfaces     29.344  29.344  +0.000 to +0.000         no real difference
autoencoder: gap at sharp edges          0.025   0.025  +0.000 to +0.000         no real difference
coverage                                 0.516   0.508  -0.142 to +0.126         no real difference
nearest-neighbor accuracy                0.758   0.777  -0.094 to +0.131         no real difference
shapes in one piece                      0.234   0.195  -0.173 to +0.105         no real difference

Short training, then long training
                                         first  second  range of the difference  second run is
autoencoder: F-score at 2%               0.817   0.817  +0.000 to +0.000         no real difference
autoencoder: angle between surfaces     29.344  29.344  +0.000 to +0.000         no real difference
autoencoder: gap at sharp edges          0.025   0.025  +0.000 to +0.000         no real difference
coverage                                 0.445   0.516  -0.079 to +0.230         no real difference
nearest-neighbor accuracy                0.828   0.758  -0.180 to +0.043         no real difference
shapes in one piece                      0.055   0.234  +0.077 to +0.282         better
```

<!-- cell 0fe7e46f222d -->

```text
[picture] pairs.png: Eight shapes of the short and of the long training
```

<!-- cell ed5d05a0e364 -->

No output.
