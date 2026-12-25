"""GENERATED from chapters/ch14_two_stage/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse
from pathlib import Path

from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load


def main(argv: list[str] | None = None) -> Path:
    """Train the two-stage generator from a settings file. Returns the run folder."""
    parser = argparse.ArgumentParser(description="Train a generator in two stages")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("--resume", type=Path, help="continue this run folder")
    parser.add_argument("changes", nargs="*", help="such as train.stage=structure_generator")
    args = parser.parse_args(argv)
    folder = RunFolder(args.resume) if args.resume else None
    folder = folder or RunFolder.create(load(args.config, args.changes), args.runs)
    Pipeline(folder, model_id="two-stage").run()
    print(f"everything is in {folder.path}")
    return folder.path


if __name__ == "__main__":
    main()
