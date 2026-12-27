# Expected outputs

Recorded on 2026-12-27 (Darwin arm64, CPU only, 0.9 minutes in total). Your numbers may differ a little.

<!-- cell aa2c0b3bff3d -->

No output.

<!-- cell d1e2edc8c6d8 -->

```text
on paper: 4,096 operations

width  layers  tokens  photo         formula         PyTorch
  128       4      64      0     109,051,904     110,149,632
  576       8     512     65  43,956,043,776  43,998,068,736
```

<!-- cell 31467955228e -->

No output.

<!-- cell b1b16beddf38 -->

```text
measured with width 192: 634 billion operations per second

                 model    predicted    measured   ratio
     24 x 2, 64 tokens       0.4 ms      5.9 ms    15.3
   128 x 4, 256 tokens      81.3 ms     72.8 ms     0.9
    256 x 4, 64 tokens      63.5 ms     46.1 ms     0.7
   256 x 6, 128 tokens     198.3 ms    134.1 ms     0.7
```

<!-- cell b3c8d597d6cb -->

No output.

<!-- cell b94022830743 -->

```text
RTX 3090:   7.3 to  22.0 hours, US$ 1.83 to US$ 5.50
RTX 4090:   3.2 to   9.5 hours, US$ 1.52 to US$ 4.55
RTX 5090:   2.5 to   7.5 hours, US$ 1.79 to US$ 5.38
    A100:   1.7 to   5.0 hours, US$ 3.24 to US$ 9.72
    H100:   0.5 to   1.6 hours, US$ 2.06 to US$ 6.19
```

<!-- cell 58ffc23443a4 -->

No output.

<!-- cell 9304a8f66730 -->

No output.

<!-- cell 4b36467a3f28 -->

No output.

<!-- cell 62fa9a0732a2 -->

```text
width  32: loss 0.891
width  48: loss 0.684
width  64: loss 0.469
width  96: we expect 0.339, and we get 0.293
width 160: we expect 0.214, and we get 0.245
```

<!-- cell 34ed2732f28b -->

```text
[picture] scaling.png: The next model is close to the line, and the largest one is above it
```

<!-- cell 13fd0bc1d905 -->

```text
1 worker(s): weights after one step [1.3]
2 worker(s): weights after one step [1.3, 1.3]
4 worker(s): weights after one step [1.3, 1.3, 1.3, 1.3]
```

<!-- cell ca4a71f16cc6 -->

No output.

<!-- cell 5bf483faa297 -->

No output.

<!-- cell 90502ffb4e23 -->

No output.

<!-- cell 0027b6a6ee72 -->

No output.

<!-- cell 064fab7790fa -->

```text
1 worker(s): 63 ms for one step
2 worker(s): 39 ms for one step
largest difference between the two models: 8.2e-08
```

<!-- cell aaf35db39133 -->

No output.

<!-- cell edc2662bb8ce -->

```text
               workers       2       4       8
       perfect sharing   2.00x   4.00x   8.00x
 200 GB/s, in a server   1.98x   3.88x   7.48x
         10 GB/s, slow   1.67x   2.50x   3.33x
[picture] team_speed.png: With a fast connection, eight workers are 7.5 times as fast
```

<!-- cell 5cbbed64d454 -->

No output.

<!-- cell e783338d7f08 -->

No output.

<!-- cell 46bb65e61f88 -->

```text
read 2000 objects from shards
 single files:    341 ms
       shards:     33 ms
```

<!-- cell 974b4d5d3f66 -->

```text
TRELLIS.2, fine-tuned on 179 shoes              0.45 card days  US$       21
Dora, autoencoder                                 64 card days  US$    2,980
Dora, photo model with 0.39 billion weights       96 card days  US$    4,470
TripoSG, autoencoder                             384 card days  US$   17,879
TripoSG, flow model                            3,360 card days  US$  156,442
CLAY                                           3,840 card days  US$  178,790
```

<!-- cell 40914bcaf57f -->

No output.

<!-- cell 06633ce27ae0 -->

No output.

<!-- cell a36a6e6d630a -->

No output.

<!-- cell ca83aafd2cd2 -->

No output.

<!-- cell 28015f4670db -->

```text
100 dollars, 20,000 chairs: build, width 768, 12 layers
    the largest size that fits your data, your budget and your card
    28.3 to 85.0 hours, US$14 to US$41
the same, but 300 chairs: fine-tune
    your data or budget is too small for a model of your own
    1.3 to 4.0 hours, US$1 to US$2
3,000 dollars, 8 cards, 200,000 cars: build, width 1024, 16 layers
    the largest size that fits your data, your budget and your card
    3.2 to 12.0 hours, US$100 to US$376
3,000 dollars, everything: fine-tune
    all kinds of objects need a very large model, so start from a finished one
    0.2 to 0.7 hours, US$1 to US$3
```

<!-- cell 766003d96460 -->

No output.
