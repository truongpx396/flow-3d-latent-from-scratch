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
