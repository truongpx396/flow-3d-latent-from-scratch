+++
id = "toy-furniture"
source_url = "https://github.com/truongpx396/flow-3d-latent-from-scratch"
revision = "made on your computer by the code of the version you use"
license = "MIT"
object_licenses = ["CC0-1.0"]
commercial_use = true
objects = { train = 4000, test = 256 }
bytes = { train = 0, test = 0 }
categories = { chair = 608, table = 608, stool = 608, shelf = 608, lamp = 608, sofa = 608, bed = 608 }
filters = ["none: every object comes from an exact formula, so nothing has to be removed"]
split_rule = "Training and test objects come from different random seeds"
known_problems = "Only boxes and standing cylinders. No curved or tilted parts, no wood grain, and always the same viewing direction for the front. About 4 of 10 test objects are almost equal to a training object at 32 cells per side"
alternative = "The meshes in data/samples, or any folder of your own with a CREDITS.csv"
sample = "data/samples"
+++

# Toy furniture

Chairs, tables, stools, shelves, lamps, sofas and beds. Each object has up to 8 parts, and each part is a box or a standing cylinder. Parts have a color, a roughness and a metalness, so chapter 15 can use the same objects.

They are made in memory at the start of a run, so there is nothing to download. The table counts the default settings. The groups are averages, because the kinds are drawn at random.
