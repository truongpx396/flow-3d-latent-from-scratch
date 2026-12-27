+++
id = "finetune-sample"
source_url = "https://amazon-berkeley-objects.s3.amazonaws.com/index.html"
revision = "Not built yet. A sample of 24 lamps was built on 2026-12-27"
license = "CC-BY-4.0"
object_licenses = ["CC-BY-4.0"]
commercial_use = true
objects = { train = 234, test = 28 }
bytes = { train = 243000000, test = 29000000 }
categories = { lamp = 262 }
filters = [
    "All lamps of ABO with different shapes: see the card abo",
    "Objects that cannot be read or have no surface are removed when the pack is built",
    "Objects with an overlap above 0.95 with an earlier one are removed as copies",
]
split_rule = "The name of an object decides, so an object never changes its split. About 1 in 10 goes to the test split. Copies are removed first"
known_problems = "Only one shop, so the styles are narrow. Open sheets such as lamp shades are made solid, so thin parts are about 1.5 of 128 cells thicker than in the original. Cables are often missing"
alternative = "Use your own objects with chapters/ch21_fine_tuning/script.py, or another kind of furniture with --kind"
sample = "data/samples"
+++

# Lamps for the fine-tuning chapter

One kind of object for chapter 21, made by `tools/packs/finetune_sample.py`. Lamps are a good test for a large model: they have thin poles, wide shades and heavy feet. Every object comes with a distance grid, surface points and 8 photos. The photos show it mostly from the front.

**This pack does not exist as a download yet.** The numbers above come from the list of ABO and from a sample of 24 lamps, all of which worked. One lamp needs 1.04 MB, so the pack should need about 270 MB. With three processes on a laptop, the sample took 8.5 minutes, mostly for the downloads.

`CREDITS.csv` in the pack names every object with its creator, license and link.
