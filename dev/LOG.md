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

## 2026-12-26: quickstart check 18, a fast copy of M3

- Question: is a distilled model at least 5 times as fast, and what does it cost in quality (US7.3, SC-011)?
- Setup: `quickstart.md`, check 18, with our own small M3 run instead of a published checkpoint. Teacher with 25 steps and guidance, student with 4 steps. 32 unseen toys, 3 tries each. Apple laptop without an NVIDIA card
- Result:

  | | Teacher | Student |
  |---|---|---|
  | Generator alone, for each shape | 12.7 ms | 1.5 ms (8.5 times as fast) |
  | Whole shape, with decoder | 23 ms | 11.5 ms (2 times as fast) |
  | F-score between shape and photo object | 0.552 | 0.537 (no real difference) |
  | Outline match with the photo | 0.826 | 0.828 (no real difference) |

- Cost: free. The copy took 95 seconds to train
- Decision: the goal is reached at laptop size, but only for the generator. After that, the decoder takes most of the time. The full-size run (T201) is still open, and only it can confirm SC-011.

## 2026-12-26: does the demo notice a photo of something else?

- Question: can a small model warn when the photo shows no furniture (US6.5)?
- Setup: the lesson of chapter 22. Two checks: before the model runs, is the photo far from all training photos? Afterwards, does the outline of the new shape fit the photo? Seven objects that are not furniture, 4 photos each, and 32 photos of unseen toy furniture
- Result: share of photos with a warning.

  | Object | Before | After | Together |
  |---|---|---|---|
  | Ball | 100% | 0% | 100% |
  | Ring | 75% | 25% | 75% |
  | Bottle | 75% | 100% | 100% |
  | Cross | 100% | 100% | 100% |
  | Plane | 25% | 100% | 100% |
  | Dog | 100% | 75% | 100% |
  | Car | 0% | 0% | 0% |
  | Unseen furniture (should be 0%) | 3% | 19% | 19% |

  The same lesson on a Windows machine of GitHub gave another model. With both checks together: ball 25%, ring 25%, bottle 75%, cross, plane and dog 100%, car 0%, and furniture 3%. So on average, strange objects got a warning for 82% of the photos on the laptop, and for 61% on Windows

- Cost: free
- Decision: keep both checks, because they catch different objects. The gap between strange objects and furniture is large in both runs, but the single rows are not stable. So the lesson test now checks the gap, and no longer counts the objects. The car is never noticed, and up to one good photo in five gets a needless warning. So the page always names the objects that the model knows, also without a warning. Test again with real photos and the full-size model.

## 2026-12-26: a web page without Gradio

- Question: which tool should show the demo of chapter 22?
- Setup: the plan (R15) named Gradio. We built the page with the web server that is part of Python instead. We did not build a second page with Gradio to compare
- Result: our page needs one HTML file and about 160 lines of Python. It adds no package and works offline. Every line that touches a photo can be read in the lesson. Gradio is a large extra install, and by default it keeps uploaded files in a temporary folder
- Cost: free
- Decision: the local demo uses Python's own server and listens only on this computer. That server is not made for the internet. The optional guide for sharing a demo therefore uses Gradio on a hosting service. `few_step.py` also became two files, because one lesson cell must stay short: `landmarks.py` holds the walk and the loss.

## 2026-12-26: quickstart checks 13 and 14

- Question: does release 3 write files that other tools can use (US5.1, US5.2, US5.3)?
- Setup: `quickstart.md`, checks 13 and 14, with our own small run of chapter 15 instead of a published checkpoint. Apple laptop without an NVIDIA card
- Result:

  | Check | Result |
  |---|---|
  | 13 `flow3d export --format glb --faces 20000` | Passed. One shape was reduced from 29,964 to exactly 20,000 triangles, and its surface moved by 0.002% on average. Another had only 18,458 triangles, so nothing was removed, and the command says so. The glTF check of the next entry covers the format |
  | 14 `flow3d export --format ply` | Passed after `flow3d train splats --resume` (9.2 minutes). Before that, the command stopped and said what to do. The file has 12,054 splats and 0.8 MB, and a browser shows it in our viewer. Settings and report of the run did not change |

- Cost: free
- Decision: chapters 16 and 17 stay drafts until an outside reader has followed them. The files must still be opened in Blender and in a game engine by a person.

## 2026-12-26: are 100 exported files valid?

- Question: do our files pass the official glTF check, and are at least 90% of them closed (SC-009)?
- Setup: 100 generated shapes from the small run of chapter 15, 2,000 triangles each. glTF-Validator of the Khronos Group
- Result: 0 errors and 0 warnings in all 100 files. 99 of 100 are closed. The surface moved by 0.08% of the longest side on average. In the worst place of the worst file, it moved by 5.2%
- Cost: free
- Decision: goal reached at laptop size. Check again with full-size shapes, because these have more thin parts.

## 2026-12-26: how should a latent become splats?

- Question: which decoder design gives clear splats after a few minutes on a laptop?
- Setup: a trial script with 150 toys and 64 cells per side. Average picture error of 8 unseen toys, one seed for each variant
- Result: splats directly from the tokens were blurry, because our tokens are 8 times coarser than those of Trellis. The rest of the table puts splats only into fine cells that the surface passes through.

  | Splats per fine cell | Smallest size, in cells | Knows the exact distances | Steps | Batch | Error |
  |---|---|---|---|---|---|
  | 4 | 0.1 | yes | 200 | 4 | 0.0151 |
  | 2 | 0.3 | yes | 200 | 4 | 0.0139 |
  | 2 | 0.1 | no | 200 | 4 | 0.0152 |
  | 3 | 0.3 | no | 300 | 6 | 0.0124 |

- Limit: several things changed from row to row, and differences below 0.001 can be luck

- Second finding: a decoder that learned from pictures with 64 pixels had holes when we drew it larger. The blur of small pictures hides gaps
- Cost: free
- Decision: use the last row, and pictures with 96 pixels. It needs no exact distances, so the decoder stays simple. The lesson uses batches of 4 to save time.

## 2026-12-26: a viewer for splats

- Question: which viewer opens splat files without the internet?
- Setup: research R10 had chosen [Spark](https://github.com/sparkjsdev/spark). It is under the MIT license, but it needs the library three.js, and we would have to ship both
- Result: a viewer of our own with about 100 lines of WebGL. Its picture differs from our renderer by 0.2 of 255 on average
- Cost: free
- Decision: use our own viewer. For large files, the lesson links to Spark and to [SuperSplat](https://github.com/playcanvas/supersplat). We have not opened our files in these two yet.
- Open: task T176, the check of `gsplat` on an NVIDIA card. We have no such card, so `render_on_gpu` has never run.

## 2026-12-26: vector sets or sparse voxels, at laptop size?

- Question: does the two-stage sparse model beat M3 on the same objects at a similar training cost (US4.4)?
- Setup: `flow3d milestone m3` and `chapters/ch14_two_stage/configs/smoke.toml`, both with the same 2,000 toys and one seed. 48 photos of unseen toys. A third run had 1,800 instead of 1,000 steps for the flow models
- Result: no. The F-score at 2% is 0.54 for M3 (8.0 minutes), 0.46 for two stages (5.3 minutes) and 0.44 for the longer run (6.2 minutes). The uncertainty is about 0.04. The angle between the surfaces is 31, 42 and 44 degrees. The sparse autoencoder alone is a little better than the one of M3 (0.99 against 0.97)
- Cost: 20 minutes, free
- Decision: the lesson and the decision guide say so. The comparison at full size stays open until the GPU runs. It must decide which design the capstone uses.

## 2026-12-26: can real furniture give us materials?

- Question: do the files of ABO hold color, roughness and metalness in a form that we can store on our bricks?
- Setup: `paint_from_web` in `tools/packs/add_bands.py`, three objects (a sofa and two others), 128 cells per side
- Result: yes. Wood, cloth and painted drawers look right at noon and in the evening. Each object took 25 to 51 seconds with the download, on a busy laptop
- Cost: free
- Decision: the tool is ready. The complete pack waits for the owner's approval, like the pack itself.

## 2026-12-26: quickstart check 12

- Question: do sparse and dense answers match, and does sparse use less memory (US4.1)?
- Setup: `uv run pytest chapters/ch12_sparse_voxels`, on an Apple laptop without an NVIDIA card
- Result: passed: 12 tests, and one skipped because FlexGEMM needs an NVIDIA card. The largest difference between sparse and dense is 1.4e-06. At 128 cells per side, the list needs 51.5 MB and the cube 536.9 MB
- Cost: free
- Decision: chapters 12 to 15 stay drafts until the full-size runs have happened. The independent test of this story needs a published structure checkpoint, so it is not done. With our own checkpoint, `structure.from_run` works: a run took over the structure and trained only the detail.

## 2026-12-25: quickstart checks 8 to 11

- Question: does release 2 pass its checks?
- Setup: `quickstart.md`, checks 8 to 11, on an Apple laptop without an NVIDIA card
- Result:

  | Check | Result |
  |---|---|
  | 8 `flow3d bench` on a GPU | **Not run**: no NVIDIA card. On the laptop, every technique gives the same loss as before, and a whole step is 3 to 4 times faster |
  | 9 `flow3d fetch ch11/image-to-3d` | **Not run**: no checkpoint is published yet. The download code itself is tested with a local file |
  | 10 `flow3d sample --image` | Passed with a small model of our own instead of the published one. Unseen toy furniture matches its photo with an overlap of 0.54, and a wrong photo with 0.16. `flow3d milestone m3` finished in 9 minutes on a busy laptop. With three real product photos, a lamp gave a lamp and a sofa gave a sofa in 2 of 3 tries. A photo of two bar stools gave broken shapes, because the model has only seen toys, one at a time |
  | 11 Four-image test with 10 people | **Not run**: needs people, and the full-size model |

- Cost: free
- Decision: chapters 08 to 11 stay drafts until checks 8, 9 and 11 have run.

## 2026-12-25: how much open furniture is there?

- Question: research R5 guessed that Objaverse adds up to 15,000 objects. Is that right?
- Setup: `tools/packs/objaverse.py` over all 798,759 records, then `tools/packs/build_pack.py` for 28 sample objects
- Result: 3,420 usable objects, not 15,000. Together with 3,087 different ABO shapes, that is 6,507. All 28 sample objects could be prepared. Each needs 1.04 MB and about one minute of one processor core.
- Cost: free
- Decision: keep the goal of one narrow kind of object. The full pack would need about 6.8 GB and about 110 core-hours. Building it waits for the owner's approval.

## 2026-12-25: do vector sets need places between the cells?

- Question: rebuilt shapes had fine ripples when chapter 09 read them on a finer grid. Why?
- Setup: chapter 09, small run, one seed
- Result: the training had asked only for cell centers of the 32-cell grid. Between them, the network was free to do anything. With training places everywhere, the ripples are gone.
- Cost: a few minutes, free
- Decision: the toy furniture gives exact distances at any place. The mistake is now a pitfall and a quiz question.

## 2026-12-25: do the trial autoencoders work on unseen furniture?

- Question: is the design of the budget trial sound enough to pay for a GPU?
- Setup: `dev/trials/autoencoders.py` at 256 cells per side, trained on 255 ABO objects and scored on 25 unseen ones. Apple laptop with its built-in graphics. One run each, seed 0.
- Result:

  | Autoencoder | Training | Score | Target |
  |---|---|---|---|
  | Structure | 5 minutes, 416 steps | 0.93 overlap, 3% of the cells lost | 0.95, **missed** |
  | Shape | 11 minutes, 1,059 steps | F-score 0.999 at 2%, and 0.995 at 0.5% | 0.95 and 0.90, met |

  For comparison, solid blocks in the right cells score 0.52 at 2% and 0.03 at 0.5%. The surface directions of the rebuilt shapes are still 11 degrees off on average, so they look slightly rough.
- Checks: both autoencoders learn one object, and both flow models learn one batch of four objects from their photos (errors 0.11 and 0.08, limit 0.3). Our DINOv2 gives exactly the same numbers as the version in `transformers`.
- Not tested: the flow models at full size, any NVIDIA card, and the real speed. Only the paid run can answer these.
- Cost: about 20 minutes, free
- Decision: the design is ready for the paid run. Five hours for the shape autoencoder look generous. If the first GPU run confirms this, move some of them to the detail flow model, which needs them more.

## 2026-12-25: how many tokens does real furniture need?

- Question: the budget assumed about 2,000 tokens per object for the detail model. Is that right?
- Setup: `dev/trials/data.py --per-group 40 --views 0`, then `dev/trials/tokens.py`. 280 ABO objects, each with a different size.
- Result: 3,007 tokens on average at 256 cells per side, and 709 at 128. The table for each group is in research R7. 18% of the objects need more than 4,096.
- Also found: 4,281 objects have only 3,087 different sizes. The others are color variants, which would have leaked from the training set into the test set.
- Cost: 17 minutes on 4 processor cores, free
- Decision: correct the estimates in R7 and R8. Eight hours now buy about 0.5–0.8 million samples for the detail model, not 0.8–1.2 million. This makes a miss more likely. The second fallback step, 128 cells per side, buys about four times more samples, and its shapes still look good.

## 2026-12-25: which learning rate always breaks lab 0?

- Question: lab 0 failed as planned on macOS, but its broken version passed on GitHub's Windows machine. Which rate is broken everywhere?
- Setup: `labs/lab0_first_win`, 12 random starts for each rate, processor only on an Apple laptop
- Result: overlap with the true chair

  | Rate | Lowest | Highest |
  |---|---|---|
  | 0.003 | 0.71 | 0.85 |
  | 0.01 | 0.74 | 0.89 |
  | 0.1 | 0.00 | 0.79 |
  | 0.3 | 0.00 | 0.34 |
  | 1.0 | 0.00 | 0.25 |

- Cost: about 1 minute, free
- Decision: plant 0.3 instead of 0.1, and pass above 0.5. One seed on one computer was not enough to trust a planted fault.

## 2026-12-25: which mistakes in the latent scale can you see?

- Question: lab 2 needs a wrong latent scale that visibly breaks milestone M2. Is it enough to forget the scale, as the pitfalls of chapter 07 said?
- Setup: a small M2 (autoencoder width 16, flow width 96, 400 steps), 48 new shapes for each way of undoing the scale. One seed per KL weight, processor only on a busy Apple laptop.
- Result: "good" means an overlap above 0.8 with the nearest training shape.

  | How the scale is undone | KL weight 0.001 | KL weight 0.000001 |
  |---|---|---|
  | Right | 60% | 58% |
  | Forgotten | 62% | 35% |
  | Mean added before multiplying | 52% | 0% |
  | Mean and spread swapped | 0% | 67%, but all shapes are the same block |

- Cost: about 20 minutes, free
- Decision: lab 2 swaps mean and spread. Its check also compares the new shapes with each other, because the usual score can call equal blocks good. The pitfall in chapter 07 now describes what really happens, and the text says that our small decoder hardly notices a missing scale.

## 2026-12-25: does time in the wrong direction give noise?

- Question: chapter 04 said that a sampler running from time 1 to 0 gives noise. The gallery needs a picture of it.
- Setup: a small generator that knows six shapes, sampled with the time reversed, and with the arrows reversed
- Result: Reversed time gives lumpy blobs that look alike, in one piece each. Reversed arrows give noise, with 48 to 63 loose pieces per shape.
- Cost: about 2 minutes, free
- Decision: the pitfall and the gallery now name the reversed arrows as the cause.

## 2026-12-25: does a killed run come back exactly?

- Question: can a run survive a cloud machine that disappears?
- Setup: `flow3d milestone m2` with small settings on an Apple laptop. The program was killed twice without warning (SIGKILL), and once with a shutdown signal (SIGTERM). After each stop, the same command was started again with `--continue`. All stops fell into the autoencoder stage. A unit test covers the signal in the loop that both stages share.
- Result: both networks ended with exactly the same weights as an unbroken run. Before the fix, half a line at the end of `log.jsonl` made resuming impossible, and SIGTERM lost everything since the last save.
- Cost: about 1 minute, free
- Decision: keep one older checkpoint, forget half a log line, and finish the step on any stop signal.

## 2026-12-25: do Mitsuba and libigl install everywhere?

- Question: does Mitsuba 3 draw on the processor without extra system packages (research R10)?
- Setup: `.github/workflows/install-check.yml` on GitHub's Linux, macOS and Windows machines, pull request 3
- Result: both tests pass on all three systems, in about one minute each
- Cost: free
- Decision: keep Mitsuba as the renderer for training views. Our own renderer stays as the fallback.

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
