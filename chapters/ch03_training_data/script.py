"""GENERATED from chapters/ch03_training_data/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse
from pathlib import Path

from flow3d.core.settings import load
from flow3d.data.pack import prepare


def main(argv: list[str] | None = None) -> list[dict]:
    """Clean the folder named in the settings, and write a data pack."""
    parser = argparse.ArgumentParser(description="Turn a folder of meshes into a data pack")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--out", type=Path, default=Path("output/pack"))
    parser.add_argument("changes", nargs="*", help="such as data.grid=64")
    args = parser.parse_args(argv)
    data = load(args.config, args.changes).data
    rows = prepare(Path(data.folder), args.out, grid=data.grid, pack=True)
    kept = sum(row["kept"] for row in rows)
    print(f"{kept} of {len(rows)} shapes kept. Report: {args.out / 'report.json'}")
    return rows


if __name__ == "__main__":
    main()
