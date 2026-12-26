"""GENERATED from chapters/ch19_few_steps/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse
from pathlib import Path

from flow3d.cli.train import distill_settings
from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder


def main(argv: list[str] | None = None) -> dict:
    """Train a fast copy of a finished run."""
    parser = argparse.ArgumentParser(description="Make a finished generator faster")
    parser.add_argument("--teacher", type=Path, required=True, help="a finished run folder")
    parser.add_argument("--jumps", type=int, default=4, help="looks at the network per shape")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where run folders go")
    args = parser.parse_args(argv)
    settings = distill_settings(args.teacher, [f"sample.steps={args.jumps}"])
    folder = RunFolder.create(settings, args.runs)
    report = Pipeline(folder).run()
    print(f"written: {folder.path}")
    return report


if __name__ == "__main__":
    main()
