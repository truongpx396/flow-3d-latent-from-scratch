"""GENERATED from chapters/ch21_fine_tuning/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse
from pathlib import Path

from flow3d.data.pack import prepare
from flow3d.finetune.prepare import add_photos_and_points


def main(argv: list[str] | None = None) -> int:
    """Turn a folder of 3D files into a data pack for the fine-tuning of TripoSG."""
    parser = argparse.ArgumentParser(description="Prepare your own objects")
    parser.add_argument("--source", type=Path, required=True, help="a folder with 3D files")
    parser.add_argument("--out", type=Path, default=Path("my-pack"), help="the new data pack")
    parser.add_argument("--photos", type=int, default=4, help="photos of each object")
    parser.add_argument("--grid", type=int, default=64, help="only for scores and pictures")
    args = parser.parse_args(argv)
    rows = prepare(args.source, args.out, args.grid, pack=True)
    count = add_photos_and_points(args.out, args.photos)
    print(f"{count} of {len(rows)} objects are ready in {args.out}")
    if count < 100:
        print("This is a small collection. Watch out for copies, and stop early.")
    return count


if __name__ == "__main__":
    main()
