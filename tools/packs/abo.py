"""List the furniture of Amazon Berkeley Objects in our seven groups (T111).

    python tools/packs/abo.py

ABO is the main source of real furniture: 3D scans of catalog products, all under CC BY 4.0.
Many objects are one shape in several colors. They have the same size to the millimeter and get
the same `twin` name. A pack takes one object of each twin group, so no shape appears twice.

The reader itself comes from the capstone trial in dev/trials/data.py. It fetches only the lists
here. `build_pack.py` fetches the objects.
"""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dev.trials.data import ABO, object_list  # noqa: E402

CREDIT = {
    "creator": "Amazon.com",
    "license": "CC-BY-4.0",
    "link": ABO + "index.html",
}


def furniture(folder: Path) -> list[dict]:
    """One row for each different shape, ready for `build_pack.py`."""
    rows, seen = [], set()
    for row in object_list(folder):
        if row.twin in seen:
            continue
        seen.add(row.twin)
        title = f"ABO {row.group} {row.id}"
        rows.append({"id": row.id, "group": row.group, "title": title, "path": row.path} | CREDIT)
    return rows


def main() -> int:
    """Save the list and show the counts."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "downloads/packs/abo")
    args = parser.parse_args()
    every, rows = object_list(args.out), furniture(args.out)
    with open(args.out / "furniture.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(every)} furniture objects, {len(rows)} different shapes")
    print(dict(Counter(r["group"] for r in rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
