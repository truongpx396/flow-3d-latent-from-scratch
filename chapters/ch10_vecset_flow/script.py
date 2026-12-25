"""GENERATED from chapters/ch10_vecset_flow/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse
from pathlib import Path

from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load


def main(argv: list[str] | None = None) -> dict:
    """Train autoencoder and flow model from a settings file. Returns the report."""
    parser = argparse.ArgumentParser(description="Train a generator for sets of vectors")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("changes", nargs="*", help="such as generator.grow_from=0")
    args = parser.parse_args(argv)
    folder = RunFolder.create(load(args.config, args.changes), args.runs)
    report = Pipeline(folder).run()
    print(f"report and pictures: {folder.path}")
    return report


if __name__ == "__main__":
    main()
