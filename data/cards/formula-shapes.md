+++
id = "formula-shapes"
source_url = "https://github.com/truongpx396/flow-3d-latent-from-scratch"
revision = "made on your computer by the code of the version you use"
license = "MIT"
object_licenses = ["CC0-1.0"]
commercial_use = true
objects = { train = 4000, test = 256 }
bytes = { train = 0, test = 0 }
categories = { sphere = 851, box = 851, cylinder = 851, ring = 851, capsule = 852 }
filters = ["none: every shape comes from an exact formula, so nothing has to be removed"]
split_rule = "Training and test shapes come from different random seeds"
known_problems = "Only five simple families, no thin parts, no colors. Two spheres are always equal, so test spheres also appear in training"
alternative = "The meshes in data/samples, or any folder of your own with a CREDITS.csv"
sample = "data/samples"
+++

# Formula shapes

Spheres, boxes, cylinders, rings and capsules with random sizes. They are made in memory at the start of a run, so there is nothing to download. The table counts the shapes of the smoke setting; the categories are averages, because the families are drawn at random.

The files in [samples](../samples/README.md) are also made from formulas. Chapter 03 uses them to practice repairs.
