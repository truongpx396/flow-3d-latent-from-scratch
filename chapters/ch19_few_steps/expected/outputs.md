# Expected outputs

Recorded on 2026-12-26 (Darwin arm64, CPU only, 2.8 minutes in total). Your numbers may differ a little.

<!-- cell 4c024f777339 -->

No output.

<!-- cell f15c9b0baa7d -->

No output.

<!-- cell ac2a1a10b9ba -->

```text
landmarks:        [0.0, 1.5, 2.0]
student's arrows: [3.0, 1.0]
teacher in 2 steps: 2.5
```

<!-- cell b8a5ad53c85b -->

No output.

<!-- cell b4e6853a3b75 -->

No output.

<!-- cell 6b893be672eb -->

```text
teacher, 48 steps: 97% on the chair

                 teacher               student        
            on chair   way off    on chair   way off
1 look          100%      0.92         95%      0.02
2 looks          63%      0.47         96%      0.02
4 looks          91%      0.23         97%      0.01
[picture] dots.png: Where the dots land with one look and with two looks
```

<!-- cell 883485ed8d43 -->

No output.

<!-- cell b15217fc304f -->

No output.

<!-- cell a8a6c017d94a -->

No output.

<!-- cell 9b822def6882 -->

No output.

<!-- cell 472d7a08b61f -->

No output.

<!-- cell 39ad8ae14b14 -->

No output.

<!-- cell b66d213392b1 -->

```text
ch19: 1.9 minutes
ch19-fast: 0.5 minutes
changed: Distill(from_run='TEMP/ch19', generator='dense_flow', paths=2000, teacher_steps=24)
looks for each shape: 24 and 4
```

<!-- cell 9abb9fdb1354 -->

```text
                           time  same shape   good
teacher, 24 steps         4.8 ms       0.992    77%
teacher,  8 steps         2.1 ms       0.913    75%
teacher,  4 steps         1.3 ms       0.833    70%
teacher,  2 steps         1.0 ms       0.747    70%
teacher,  1 step          0.8 ms       0.653    48%
student,  4 steps         1.3 ms       0.918    71%
```

<!-- cell e80edecf400f -->

```text
[picture] tradeoff.png: Quality against time, for the teacher and the student
```

<!-- cell 033505961a6e -->

```text
[picture] shapes.png: Eight shapes of the slow teacher, the hasty teacher and the student
```

<!-- cell 3863c79bf899 -->

No output.
