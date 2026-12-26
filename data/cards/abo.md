+++
id = "abo"
source_url = "https://amazon-berkeley-objects.s3.amazonaws.com/index.html"
revision = "The first public release, read on 2026-12-25"
license = "CC-BY-4.0"
object_licenses = ["CC-BY-4.0"]
commercial_use = true
objects = { train = 2778, test = 309 }
bytes = { train = 0, test = 0 }
categories = { chair = 795, table = 626, sofa = 552, stool = 450, lamp = 262, cabinet = 257, bed = 145 }
filters = [
    "7,953 objects have a 3D model",
    "3,672 removed: not furniture from our seven groups",
    "1,194 removed: same size and group as another object, so the same shape in another color",
]
split_rule = "Only one object of each shape is used. The name decides the split, and about 1 in 10 goes to the test split"
known_problems = "Catalog products only, from one shop. Many models are open sheets, so the inside has to be guessed. Photos are cleaner than photos from a phone"
alternative = "The toy furniture, or any folder of your own with a CREDITS.csv"
sample = "chapters/ch11_image_to_3d/photos"
+++

# Amazon Berkeley Objects, furniture only

Catalog products of Amazon as 3D models with real materials and photos. We use seven groups of furniture. The list is made by `tools/packs/abo.py`, which downloads only the tables of the collection.

Credit: Amazon.com, under CC BY 4.0. The bytes are zero, because we do not publish this list as a pack of its own. Its objects become part of `furniture-baseline`. The numbers of the two splits are averages.
