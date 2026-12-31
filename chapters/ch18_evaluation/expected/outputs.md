# Expected outputs

Recorded on 2026-12-31 (Darwin arm64, CPU only, 5.5 minutes in total). Your numbers may differ a little.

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

<!-- cell 5cf61afa4a43 -->

No output.

<!-- cell 36b88d35780c -->

No output.

<!-- cell 7d7819911823 -->

No output.

<!-- cell 5e5be22da400 -->

```text
right object 0.85, wrong object 0.55
the right object is the best of all 24 for 75% of the photos
```

<!-- cell 977e89689107 -->

```text
[picture] outlines.png: A chair fits the outline of its own photo, not that of another
```

<!-- cell 7c6b6e2b33e7 -->

No output.

<!-- cell 20f8386bf35d -->

```text
the same chair: {'valid': True, 'closed': True, 'pieces': 1, 'crumbs': 0, 'triangles': 15676}
with a crumb: {'valid': True, 'closed': True, 'pieces': 2, 'crumbs': 1, 'triangles': 15924}
```

<!-- cell d8a220da37db -->

No output.

<!-- cell 8679b359f042 -->

```text
equal models, 32 objects:            6% wrong alarms
2% better, 32 objects, no pairs:     found in 0%
2% better, 32 objects, with pairs:   found in 78%
```

<!-- cell 84a316bf1f6b -->

No output.

<!-- cell 500f63523669 -->

No output.

<!-- cell 477dc36cebb6 -->

No output.

<!-- cell d681992104bd -->

No output.

<!-- cell cfd2b7598a59 -->

No output.

<!-- cell e450cd6ebcbd -->

No output.

<!-- cell 56cda1b6ab27 -->

No output.

<!-- cell ce538e9c324e -->

No output.

<!-- cell 6ce0adea3266 -->

No output.

<!-- cell f71273fa1508 -->

No output.

<!-- cell 9e08624acfc8 -->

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
    coverage                    0.500
    nearest_neighbor_accuracy   0.750
    nearest_train_fscore        0.683
  mesh
    valid_file_rate             1.0
    clean_closed_rate           1.0
    one_piece_rate              0.28125
    median_faces                4821
  speed
    seconds_per_asset           0.0163
    generator_seconds           0.01884
    sampling_steps              25
    peak_memory_gb              1.43
```

<!-- cell 9aee5bdf98ee -->

```text
[picture] report.png: The picture of the report: new, copied, unseen and rebuilt shapes
```

<!-- cell 703c3acfcd52 -->

No output.

<!-- cell 3dede7223057 -->

```text
short  generator 9.5 ms, whole shape 10.5 ms
long   generator 9.9 ms, whole shape 10.8 ms

The same model twice
                                         first  second  range of the difference  second run is
autoencoder: F-score at 2%               0.817   0.817  +0.000 to +0.000         no real difference
autoencoder: angle between surfaces     29.344  29.344  +0.000 to +0.000         no real difference
autoencoder: gap at sharp edges          0.025   0.025  +0.000 to +0.000         no real difference
coverage                                 0.516   0.555  -0.079 to +0.160         no real difference
nearest-neighbor accuracy                0.754   0.770  -0.098 to +0.129         no real difference
shapes in one piece                      0.227   0.180  -0.181 to +0.087         no real difference

Short training, then long training
                                         first  second  range of the difference  second run is
autoencoder: F-score at 2%               0.817   0.817  +0.000 to +0.000         no real difference
autoencoder: angle between surfaces     29.344  29.344  +0.000 to +0.000         no real difference
autoencoder: gap at sharp edges          0.025   0.025  +0.000 to +0.000         no real difference
coverage                                 0.445   0.516  -0.082 to +0.236         no real difference
nearest-neighbor accuracy                0.828   0.754  -0.174 to +0.037         no real difference
shapes in one piece                      0.055   0.227  +0.070 to +0.274         better
```

<!-- cell 72d262b5e7b8 -->

```text
[picture] pairs.png: Eight shapes of the short and of the long training
```

<!-- cell 8b48c3a1df90 -->

No output.
