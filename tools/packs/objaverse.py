"""Choose furniture from Objaverse that everybody may use (T112).

    python tools/packs/objaverse.py                  # filter all 160 metadata files (577 MB)
    python tools/packs/objaverse.py --files 8        # a quick look at a part of them

An object stays when all of this is true. The report counts what each step removes.

1. Its license is CC BY or CC0.
2. Its creator put it into the category "furniture-home".
3. It is also in TexVerse. Its authors left out all objects whose creators do not want them used
   for training ("NoAI"). The old Objaverse metadata cannot show this wish.
4. It has 100 to 200,000 faces and no animation.
5. Its name says which piece of furniture it is, and does not speak of a whole room or a set.

Names are written by people, so some choices are wrong. `build_pack.py` checks the shapes later.
"""

import argparse
import concurrent.futures as futures
import csv
import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dev.trials.data import fetch  # noqa: E402

HUB = "https://huggingface.co/datasets/"
OBJAVERSE = HUB + "allenai/objaverse/resolve/d77892b9b88fbd7967754d6f022fe8fe2bec15a9/"
TEXVERSE = HUB + "YiboZhang2001/TexVerse/resolve/5f1f5a1f8a6c7e63feafaf87c238fd8ce459aafc/"
LICENSES = {"by": "CC-BY-4.0", "cc0": "CC0-1.0"}
FACES = (100, 200_000)
WORDS = {  # the first group that fits wins
    "stool": r"stools?|ottomans?|footstools?|pouf",
    "lamp": r"lamps?|floorlamp|desklamp",
    "bed": r"beds?|bunkbed",
    "sofa": r"sofas?|couch(es)?|bench(es)?|loveseat|settee",
    "chair": r"(arm)?chairs?|throne|recliner",
    "table": r"(night|dining|coffee|side)?tables?|desks?",
    "cabinet": r"cabinets?|(book)?shel(f|ves)|dressers?|wardrobes?|cupboards?|bookcases?|drawers?",
}
MANY = r"sets?|rooms?|scenes?|interiors?|kitchens?|packs?|collections?|houses?|apartments?|assets"
FIELDS = ("id", "path", "group", "title", "creator", "license", "link", "faces")


def group_of(name: str) -> str:
    """The furniture group that a name speaks of, or an empty text."""
    words = " ".join(re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", name).lower()))
    if re.search(rf"\b({MANY})\b", words):
        return ""
    return next((g for g, w in WORDS.items() if re.search(rf"\b({w})\b", words)), "")


def problem(item: dict, allowed: set[str]) -> str:
    """The first step that removes this object, or an empty text."""
    if item.get("license") not in LICENSES:
        return "license is not CC BY or CC0"
    if "furniture-home" not in {c["name"] for c in item.get("categories", [])}:
        return "not in the category furniture-home"
    if item["uid"] not in allowed:
        return "not in TexVerse, so the creator may have opted out"
    if not FACES[0] <= (item.get("faceCount") or 0) <= FACES[1] or item.get("animationCount"):
        return "too few or too many faces, or animated"
    if not group_of(item.get("name", "")):
        return "the name fits none of our seven groups, or speaks of several objects"
    return ""


def choose(items: dict[str, dict], allowed: set[str]) -> tuple[list[dict], Counter]:
    """The objects that stay, and how many each step removed."""
    kept, removed = [], Counter(looked_at=len(items))
    for name, item in items.items():
        why = problem(item, allowed)
        if why:
            removed[why] += 1
            continue
        row = {"id": name, "group": group_of(item["name"]), "title": item["name"]}
        row |= {"creator": item["user"]["displayName"], "license": LICENSES[item["license"]]}
        kept.append(row | {"link": item["viewerUrl"], "faces": item["faceCount"]})
    return kept, removed


def main() -> int:
    """Filter, count and save the list."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--files", type=int, default=160, help="how many metadata files to read")
    parser.add_argument("--out", type=Path, default=ROOT / "downloads/packs/objaverse")
    args = parser.parse_args()
    allowed = set(fetch(TEXVERSE + "TexVerse_id_list.txt").decode().split())
    paths = json.loads(gzip.decompress(fetch(OBJAVERSE + "object-paths.json.gz")))

    def one(number: int) -> tuple[list[dict], Counter]:
        """Read and filter one metadata file. Nothing else of it is kept."""
        address = f"{OBJAVERSE}metadata/000-{number:03d}.json.gz"
        return choose(json.loads(gzip.decompress(fetch(address))), allowed)

    rows, removed = [], Counter()
    with futures.ThreadPoolExecutor(4) as pool:
        for kept, counts in pool.map(one, range(args.files)):
            rows += kept
            removed += counts
    rows = [row | {"path": paths[row["id"]]} for row in rows if row["id"] in paths]
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "objects.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["id"]))
    facts = {"files": args.files, "kept": len(rows), "steps": removed}
    facts |= {"groups": Counter(r["group"] for r in rows)}
    facts |= {"licenses": Counter(r["license"] for r in rows)}
    text = json.dumps(facts, indent=2, ensure_ascii=False)
    (args.out / "counts.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
