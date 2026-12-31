<!-- GENERATED from docs/targets.toml by tools/check_targets.py --write -->
# Targets

Every number that this project promises is listed here. *Measured* means that a real run gave this result. *Estimate* means that nobody has confirmed it yet, so do not rely on it.

A range allows for luck and for different computers. Your result should lie inside it.

## Time of the small runs

Minutes for each small run. The promise is less than 10 minutes on a typical laptop (SC-013). *Laptop* is an Apple laptop with 12 cores, without its graphics chip. The other columns are the free machines of GitHub. They have few cores, so they often need two to six times as long. We have not timed a Linux or a Windows laptop yet.

| Run | Laptop | Linux | macOS | Windows |
|---|---|---|---|---|
| Chapter 00 | 1.8 | 4.3 | 4.6 | 5.7 |
| Chapter 01 | 0.1 | 0.4 | 0.5 | 0.6 |
| Chapter 02 | 0.1 | 0.1 | 0.3 | 0.2 |
| Chapter 03 | 0.3 | 1.7 | 2 | 3.1 |
| Chapter 04 | 0.8 | 2.1 | 3.9 | 2.5 |
| Chapter 05 | 4.4 | 9.6 | 13.2 | 11.3 |
| Chapter 06 | 2.3 | 3 | 7.8 | 2.1 |
| Chapter 07 | 2.4 | 8.3 | 14.5 | 8.3 |
| Chapter 08 | 1.7 | 5.3 | 7 | 5.4 |
| Chapter 09 | 2.4 | 6 | 9 | 9.3 |
| Chapter 10 | 4.8 | 10.8 | 19.4 | 17.9 |
| Chapter 11 | 5.1 | 11.6 | 17.9 | 20.4 |
| Chapter 12 | 0.2 | 0.3 | 1.1 | 0.4 |
| Chapter 13 | 2.5 | 3.4 | 5.9 | 6.1 |
| Chapter 14 | 4.8 | 12.7 | 17.2 | 15.1 |
| Chapter 15 | 3.4 | 7.6 | 7.1 | 11.8 |
| Chapter 16 | 0.3 | 0.6 | 1.1 | 1.3 |
| Chapter 17 | 3.1 | 5.6 | 9.4 | 9.6 |
| Chapter 18 | 3.5 | 8.9 | 10.8 | 10.7 |
| Chapter 19 | 2.8 | 12.1 | 12.2 | 14.3 |
| Chapter 20 | 0.9 | 3.3 | 5 | 3.1 |
| Chapter 21 | 2.9 | 11.3 | 14.9 | 16 |
| Chapter 22 | 3.4 | 8.2 | 13.1 | 11.5 |
| Chapter 23 | 1.7 | 4.6 | not yet | not yet |
| Final project, small | 7 | not yet | not yet | not yet |

## Chapter 00

| What | Range | Label | Measured on |
|---|---|---|---|
| Time to run the whole chapter | 1 to 10 minutes | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-25 |
| Average overlap of new shapes with their nearest training shape | 75% to 100% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-25 |
| New meshes without holes | 90% to 100% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-25 |

## Chapter 01

| What | Range | Label | Measured on |
|---|---|---|---|
| Overlap of the stored chair with the true chair | 85% to 100% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-25 |

## Chapter 02

| What | Range | Label | Measured on |
|---|---|---|---|
| Error of surface directions, 64 cells per side, from distances | 0.5 to 2 degrees | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-25 |

## Chapter 03

| What | Range | Label | Measured on |
|---|---|---|---|
| Average health score of the broken files after cleaning | 97% to 100% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-25 |

## Chapter 04

| What | Range | Label | Measured on |
|---|---|---|---|
| Dots that land inside their own piece of furniture | 75% to 100% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-25 |

## Chapter 05

| What | Range | Label | Measured on |
|---|---|---|---|
| New shapes that are good (overlap above 0.8) | 45% to 90% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-25 |

## Chapter 06

| What | Range | Label | Measured on |
|---|---|---|---|
| Overlap of unseen shapes with their rebuilt versions | 88% to 100% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-25 |

## Chapter 07

| What | Range | Label | Measured on |
|---|---|---|---|
| New shapes that are good (overlap above 0.8) | 50% to 90% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-25 |
| New shapes that are in one piece | 60% to 100% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-25 |
| Time to run the whole chapter | 3 to 10 minutes | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-25 |
| Study time for chapters 00 to 07 | 20 to 30 hours | estimate | not yet |

## Chapter 08

| What | Range | Label | Measured on |
|---|---|---|---|
| Time to run the whole chapter | 2 to 10 minutes | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-25 |
| How many times faster a full training step gets, on one graphics card | 3 to 10 times | estimate | not yet |

## Chapter 09

| What | Range | Label | Measured on |
|---|---|---|---|
| Overlap of unseen toy furniture with its rebuilt version | 78% to 100% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-25 |
| F-score at 2% on unseen real furniture, full size | 95% to 100% | estimate | not yet |

## Chapter 10

| What | Range | Label | Measured on |
|---|---|---|---|
| New shapes that look like toy furniture | 60% to 100% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-25 |

## Chapter 11

| What | Range | Label | Measured on |
|---|---|---|---|
| Overlap with the object in the photo, unseen toy furniture | 40% to 80% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-25 |
| Time to run the whole chapter | 3 to 10 minutes | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-25 |
| People who pick the right photo out of four, full size | 60% to 100% | estimate | not yet |

## Chapter 12

| What | Range | Label | Measured on |
|---|---|---|---|
| How many times less memory the list needs than the cube, 128 cells per side | 5 to 20 times | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-26 |

## Chapter 13

| What | Range | Label | Measured on |
|---|---|---|---|
| Overlap of unseen toy furniture with its rebuilt version | 80% to 100% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-26 |
| F-score at 2% on unseen real furniture, full size | 95% to 100% | estimate | not yet |

## Chapter 14

| What | Range | Label | Measured on |
|---|---|---|---|
| Overlap with the object in the photo after both stages, unseen toy furniture | 30% to 80% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-26 |
| Time to run the whole chapter | 3 to 10 minutes | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-26 |

## Chapter 15

| What | Range | Label | Measured on |
|---|---|---|---|
| Color error of paint from a photo, average of three lights | 0 to 12 Delta E | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-26 |
| Time to run the whole chapter | 3 to 10 minutes | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-26 |

## Chapter 16

| What | Range | Label | Measured on |
|---|---|---|---|
| Toy furniture without holes or broken edges after cleanup | 90% to 100% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-26 |
| Average gap between a toy and its version with 1,000 triangles | 0 to 0.5 % of the longest side | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-26 |

## Chapter 17

| What | Range | Label | Measured on |
|---|---|---|---|
| Average difference between pictures of splats and of the true object, unseen toy furniture | 0.005 to 0.03 | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-26 |
| Time to run the whole chapter | 3 to 10 minutes | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-26 |

## Chapter 18

| What | Range | Label | Measured on |
|---|---|---|---|
| False alarms when both models are equal | 0% to 12% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-26 |
| A real difference of 0.02 in the score that the test finds with pairs | 60% to 100% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-26 |
| Time to run the whole chapter | 3 to 10 minutes | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-26 |

## Chapter 19

| What | Range | Label | Measured on |
|---|---|---|---|
| Average overlap of the student's shapes (4 steps) with those of its teacher (24 steps) | 85% to 100% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-26 |
| Time to run the whole chapter | 2 to 10 minutes | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-26 |

## Chapter 20

| What | Range | Label | Measured on |
|---|---|---|---|
| Real loss of the next larger model, divided by the predicted one | 0.7 to 1.3 ratio | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-27 |
| How many times faster two workers are than one, on one processor | 1.2 to 2 times | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-27 |
| Time to run the whole chapter | 0.5 to 4 minutes | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-27 |

## Chapter 21

| What | Range | Label | Measured on |
|---|---|---|---|
| Overlap of new chairs with the closest held-out chair after fine-tuning, 0.20 before | 65% to 85% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-27 |
| Share of the weights that are trained | 2% to 3% | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-27 |
| Time to run the whole chapter | 2 to 8 minutes | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-27 |

## Chapter 22

| What | Range | Label | Measured on |
|---|---|---|---|
| Largest difference between the normal and the small-memory mode | 0 to 0.0001 | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-26 |
| Time from the photo to the 3D file, small model | 0 to 2 seconds | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-26 |
| Time to run the whole chapter | 3 to 10 minutes | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-26 |

## Chapter 23

| What | Range | Label | Measured on |
|---|---|---|---|
| Largest difference between a stopped and an unbroken run | 0 to 0 | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-31 |
| Speed-up of one step with eight tokens packed into one | 3 to 12 times | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-31 |
| Time of the whole capstone at smoke size | 5 to 30 minutes | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-31 |
| Time to run the whole chapter | 1 to 10 minutes | measured | Apple laptop, 12 cores, no graphics card used, 2026-12-31 |
