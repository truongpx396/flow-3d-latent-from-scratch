+++
id = "objaverse-furniture"
source_url = "https://huggingface.co/datasets/allenai/objaverse"
revision = "d77892b9b88fbd7967754d6f022fe8fe2bec15a9, compared with TexVerse 5f1f5a1f8a6c7e63feafaf87c238fd8ce459aafc"
license = "ODC-BY-1.0"
object_licenses = ["CC-BY-4.0", "CC0-1.0"]
commercial_use = true
objects = { train = 3078, test = 342 }
bytes = { train = 0, test = 0 }
categories = { chair = 936, table = 929, sofa = 461, cabinet = 421, lamp = 354, bed = 174, stool = 145 }
filters = [
    "798,759 objects in 160 metadata files, read on 2026-12-25",
    "90,448 removed: the license is not CC BY or CC0",
    "660,233 removed: the creator did not choose the category furniture-home",
    "27,176 removed: not in TexVerse, so the creator may have opted out of training",
    "3,804 removed: fewer than 100 or more than 200,000 faces, or animated",
    "13,678 removed: the name fits none of our seven groups, or speaks of a room or a set",
]
split_rule = "About 1 in 10 goes to the test split. Near copies are removed when the pack is built"
known_problems = "Names are written by people, so some objects are in the wrong group, and some hold several pieces of furniture. Styles range from scans to simple game models. Creators may ask for removal at any time"
alternative = "ABO alone, or the toy furniture"
sample = "data/samples"
+++

# Furniture from Objaverse

Objects that people have shared on Sketchfab. We keep only furniture that everybody may use, also in products. The list is made by `tools/packs/objaverse.py`, and it holds the creator, license and link of every object.

Of 798,759 objects, 3,420 are left. This is much less than we first guessed. Most of the furniture is lost in one step: we use only objects that are also in TexVerse, because its authors removed everything whose creator does not want it used for training.

The bytes are zero, because we do not publish this list as a pack of its own. Its objects become part of `furniture-baseline`. The numbers of the two splits are averages.
