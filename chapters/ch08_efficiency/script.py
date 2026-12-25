"""GENERATED from chapters/ch08_efficiency/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse
import json
from pathlib import Path

from flow3d.cli.bench import measure, print_table


def main(argv: list[str] | None = None) -> list:
    """Measure every tool, print the table, and save it. Returns the rows."""
    parser = argparse.ArgumentParser(description="Measure each way to train faster")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--size", default="small", choices=("tiny", "small", "large"))
    parser.add_argument("--out", type=Path, default=Path("output/bench.json"))
    args = parser.parse_args(argv)
    rows = measure(args.device, args.size)
    print_table(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps([vars(row) for row in rows], indent=2), encoding="utf-8")
    return rows


if __name__ == "__main__":
    main()
