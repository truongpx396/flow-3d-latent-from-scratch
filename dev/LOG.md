# Experiment log

One entry per experiment, newest first. Record misses as carefully as successes.

Copy this format:

```text
## YYYY-MM-DD: short title

- Question: what we wanted to know
- Setup: command or settings file, code version, hardware
- Result: numbers with their range, and a link to pictures
- Cost: time and money
- Decision: what we will do because of it
```

## 2026-12-25: making chapter 07 lighter

- Question: chapter 07 took 15 minutes on GitHub's Linux machine, 20 on Windows, and more than its 20-minute limit on macOS. Can it be shorter without worse shapes?
- Setup: 256 samples per run, processor only on an Apple laptop, four runs at the same time
- Result:

  | Autoencoder steps | Flow steps | Seed | Rebuilt | Good shapes |
  |---|---|---|---|---|
  | 300 | 1,200 | 1 | 0.954 | 81% |
  | 300 | 900 | 0 | 0.953 | 72% |
  | 200 | 900 | 0 | 0.940 | 75% |
  | 200 | 900 | 1 | 0.945 | 75% |

- Cost: about 4 minutes, free
- Decision: use 200 autoencoder steps, and keep 1,200 flow steps. With 900, the finished model was no better than after 300 steps in one recording (65% and 66%), which would confuse learners. Most of the time is saved elsewhere: the short race borrows the trained autoencoder, and the slow mesh check looks at 32 shapes. The lesson now takes 2.4 minutes instead of 4.0 on our laptop. The limit stays where it is.

## 2026-12-25: does latent space help at 32 cells per side?

- Question: is the generator of chapter 07 better than the raw-grid generator of chapter 00?
- Setup: `chapters/ch07_latent_generator/configs/smoke.toml`, both generators about 1.2 million weights. 256 samples per run, or 128 for the long runs. CPU only on an Apple laptop, with several runs at the same time.
- Result: "good" means an overlap above 0.8 with the nearest training shape. Two seeds, except for 1,200 steps.

  | Generator steps | Raw grid | Latent |
  |---|---|---|
  | 250 | 0%, 0% | 53%, 58% |
  | 500 | 50%, 46% | 68%, 67% |
  | 1,200 | 74% | 73% |

- Cost: about 7 minutes, free
- Decision: the first draft claimed that latent space gives better shapes. That is wrong at this size. It learns faster, and the end result is equal. The lesson now shows a short race of 300 steps, and tells the reader about the tie.

## 2026-12-25: how strong should the KL term be?

- Question: which KL weight gives codes that survive small errors, and still rebuild well?
- Setup: chapter 06, 300 steps, 256 unseen shapes, one run per value. The noise has half of the usual spread of the codes.
- Result:

  | KL weight | Exact codes | Disturbed codes |
  |---|---|---|
  | 0 | 0.951 | 0.837 |
  | 0.001 | 0.952 | 0.854 |
  | 0.1 | 0.926 | 0.896 |

- Cost: about 2 minutes, free
- Decision: use 0.001, because rebuilding limits everything that follows. Test 0.01 and 0.03 again when shapes get harder.

## 2026-12-25: which parts of the transformer matter?

- Question: what does each choice in chapter 05 bring?
- Setup: chapter 05, raw-grid tokens, one run per variant. Differences below about 5 points can be luck.
- Result: 75% good shapes with all parts, 74% with even times, 64% when predicting the velocity, 1% without positions.
- Cost: about 4 minutes, free
- Decision: keep all parts. Predict clean data while a token holds 64 numbers. Chapter 07 has 8 numbers per token, so it predicts the velocity.

## 2026-12-25: settings for the smoke speedrun

- Question: which small settings give good formula shapes in a few minutes on a laptop?
- Setup: simple pipeline, 1,500 steps, 4,000 shapes, 64 samples, seed 0, 3 CPU threads each on an Apple laptop. Code before the first Phase 2 commit. Each setting ran once, and other jobs shared the computer.
- Result: "good" means an overlap above 0.8 with the nearest training shape.

  | Setting | Good shapes | One piece | Training time |
  |---|---|---|---|
  | width 192, times mostly in the middle | 83% | 98% | 299 s |
  | width 192, times spread evenly | 72% | 95% | 302 s |
  | width 128, learning rate 2e-3 | 81% | 97% | 219 s |

- Cost: about 5 minutes, free
- Decision: use width 128. On an idle laptop the whole speedrun then took 1 min 44 s, and 94% of its 16 shapes were good. The shapes are still lumpy, and several mix two families. Chapter 07 has to beat this.
