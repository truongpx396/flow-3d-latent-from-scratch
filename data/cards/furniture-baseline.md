+++
id = "furniture-baseline"
source_url = "https://github.com/truongpx396/flow-3d-latent-from-scratch"
revision = "Not built yet. A sample of 28 objects was measured on 2026-12-25"
license = "CC-BY-4.0"
object_licenses = ["CC-BY-4.0", "CC0-1.0"]
commercial_use = true
objects = { train = 5856, test = 651 }
bytes = { train = 6100000000, test = 700000000 }
categories = { chair = 1731, table = 1555, sofa = 1013, cabinet = 678, lamp = 616, stool = 595, bed = 319 }
filters = [
    "3,087 different shapes from ABO: see the card abo",
    "3,420 objects from Objaverse: see the card objaverse-furniture",
    "Objects that cannot be read or have no surface are removed when the pack is built",
    "Objects with an overlap above 0.95 with an earlier one of their group are removed as copies",
]
split_rule = "The name of an object decides, so an object never changes its split. About 1 in 10 goes to the test split. Copies are removed first"
known_problems = "Open sheets are made solid, so thin parts are about 1.5 of 128 cells thicker than in the original. Some Objaverse files hold several pieces of furniture. Mostly western styles"
alternative = "The toy furniture needs no download. With a graphics card and a day of time, you can build this pack yourself"
sample = "data/samples"
+++

# Furniture for the full-size chapters

Real furniture for chapters 09 to 11, made by `tools/packs/build_pack.py`. Every object comes with a distance grid, surface points, points on sharp edges, places with known distance, and 8 photos.

**This pack does not exist as a download yet.** The numbers above come from the lists and from a sample of 28 objects, all of which worked. One object needs 1.04 MB, so the whole pack should need about 6.8 GB. The goal was at most 20 GB. On 4 processor cores, one object took about one minute of one core. The exact numbers will replace these when the pack is built.

`CREDITS.csv` in the pack names every object with its creator, license and link.
