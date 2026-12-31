# Ten Good Habits

These habits save more time than any clever trick. Each one has a reason, a way to do it, and one line in our code that shows it.

## 1. Overfit one shape first

- **Why:** a model that cannot learn one tiny batch by heart has a bug. A long run will not repair it.
- **How:** train on one fixed batch until the loss is close to zero. This takes seconds.
- **See the code:** [`check_it_can_learn`](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/flow3d/core/fit.py#L69) runs before each training.
- **Learn it in:** [chapter 01](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch01_training_loop/README.md), [chapter 07](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch07_latent_generator/README.md), [chapter 21](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch21_fine_tuning/README.md)

## 2. Look at the result, not only at the loss

- **Why:** a low loss does not mean good shapes. In lab 2, the loss is fine and every shape is broken.
- **How:** draw a few rebuilt and a few new shapes after each run, always from the same seeds.
- **See the code:** [`make_sheet`](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/flow3d/core/pictures.py#L87) puts labelled rows of shapes into one picture.
- **Learn it in:** [chapter 04](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch04_flow_matching/README.md), [chapter 07](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch07_latent_generator/README.md), [chapter 15](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch15_materials/README.md), [chapter 17](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch17_splats/README.md)

## 3. Test every part against a reference

- **Why:** mistakes in models rarely crash. They only make the result a little worse.
- **How:** compare your part with a trusted version, a formula, or an example worked out on paper.
- **See the code:** [`test_marching_cubes_matches_scikit_image`](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch02_storing_shapes/tests/test_reference.py#L73) compares our triangles with those of a known library.
- **Learn it in:** [chapter 02](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch02_storing_shapes/README.md), [chapter 05](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch05_transformer/README.md), [chapter 12](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch12_sparse_voxels/README.md), [chapter 21](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch21_fine_tuning/README.md)

## 4. Fix the autoencoder before you blame the generator

- **Why:** the decoder makes every shape. No generator can be better than its decoder.
- **How:** rebuild unseen shapes first. Only when they look good, look at new shapes.
- **See the code:** [`rebuild`](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/flow3d/core/pipeline.py#L413) squeezes and unpacks real shapes.
- **Learn it in:** [chapter 06](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch06_autoencoder/README.md), [chapter 07](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch07_latent_generator/README.md), [chapter 09](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch09_vecset_autoencoder/README.md), [chapter 13](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch13_sparse_autoencoder/README.md)

## 5. Change one thing at a time

- **Why:** if you change two things and the result moves, you do not know which one did it.
- **How:** keep the seed and all other settings. Change one value on the command line, and compare.
- **See the code:** [`parse_change`](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/flow3d/core/settings.py#L366) reads a single change such as `train.steps=300`.
- **Learn it in:** [chapter 07](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch07_latent_generator/README.md), [chapter 18](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch18_evaluation/README.md), [chapter 19](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch19_few_steps/README.md)

## 6. Precompute what does not change

- **Why:** a fixed encoder gives the same latents every time. Computing them again in each step wastes hours.
- **How:** encode all training shapes once, keep the result, and train on that.
- **See the code:** [`latents`](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/flow3d/core/pipeline.py#L199) encodes every training shape a single time.
- **Learn it in:** [chapter 07](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch07_latent_generator/README.md), [chapter 08](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch08_efficiency/README.md), [chapter 11](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch11_image_to_3d/README.md), [chapter 14](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch14_two_stage/README.md)

## 7. Start small and grow

- **Why:** a small run shows most mistakes in minutes. A large run shows the same ones after a day.
- **How:** make the smallest version work first. Then grow the shapes, the network or the grid, and check again.
- **See the code:** [`size = "smoke"`](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch07_latent_generator/configs/smoke.toml#L5) marks the small settings that each chapter has.
- **Learn it in:** [chapter 00](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch00_first_shapes/README.md), [chapter 20](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch20_scaling/README.md), [chapter 23](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch23_capstone/README.md)

## 8. Estimate the cost before you train

- **Why:** a run that cannot finish in time wastes hours or money.
- **How:** time a few steps, and multiply. Compare time, memory and disk with what you have.
- **See the code:** [`from_steps`](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/flow3d/core/estimate.py#L48) turns the seconds of one step into the cost of a whole run.
- **Learn it in:** [chapter 08](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch08_efficiency/README.md), [chapter 20](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch20_scaling/README.md), [chapter 23](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch23_capstone/README.md)

## 9. Write simple code first, then speed up what you measured

- **Why:** fast code that is wrong is worse than slow code that is right. And the slow part is rarely where you expect it.
- **How:** write the readable version and test it. Measure which part takes the time. Speed up only that part, and test that both versions agree.
- **See the code:** [`test_fast_grid_agrees_with_the_slow_one`](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch03_training_data/tests/test_reference.py#L101) compares the two versions of one step.
- **Learn it in:** [chapter 03](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch03_training_data/README.md), [chapter 08](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch08_efficiency/README.md), [chapter 12](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch12_sparse_voxels/README.md), [chapter 16](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch16_clean_mesh/README.md), [chapter 22](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch22_serving/README.md)

## 10. Record data, settings and results together

- **Why:** a good result that nobody can repeat is only a nice memory.
- **How:** save the settings, the seed, the version of the code, the data card and the scores in one folder.
- **See the code:** [`settings_sha256`](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/flow3d/core/report.py#L97) is a fingerprint of all settings inside each report.
- **Learn it in:** [chapter 00](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch00_first_shapes/README.md), [chapter 18](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch18_evaluation/README.md), [chapter 23](https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch23_capstone/README.md)
