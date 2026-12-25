"""GENERATED from chapters/ch11_image_to_3d/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse
from pathlib import Path

from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load


def main(argv: list[str] | None = None) -> dict:
    """Train a photo-to-3D model from a settings file. Returns the report."""
    parser = argparse.ArgumentParser(description="Train a model that turns photos into shapes")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("changes", nargs="*", help="such as sample.guidance=3")
    args = parser.parse_args(argv)
    folder = RunFolder.create(load(args.config, args.changes), args.runs)
    report = Pipeline(folder, model_id="m3").run()
    print(f"report and pictures: {folder.path}")
    return report


if __name__ == "__main__":
    main()
