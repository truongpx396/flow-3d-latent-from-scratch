"""GENERATED from chapters/ch06_autoencoder/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse
from pathlib import Path

import torch

from flow3d.core.metrics import overlap
from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load


def main(argv: list[str] | None = None) -> float:
    """Train the autoencoder of a settings file. Returns the overlap on unseen shapes."""
    parser = argparse.ArgumentParser(description="Train a 3D autoencoder")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("changes", nargs="*", help="such as autoencoder.latent_channels=4")
    args = parser.parse_args(argv)
    settings = load(args.config, args.changes)
    pipeline = Pipeline(RunFolder.create(settings, args.runs), model_id="ch06")
    pipeline.run()
    test = pipeline.items("test")
    with torch.no_grad():
        score = overlap(pipeline.rebuild(test).values, test.values).mean().item()
    print(f"overlap on unseen shapes: {score:.3f}, saved in {pipeline.folder.path}")
    return score


if __name__ == "__main__":
    main()
