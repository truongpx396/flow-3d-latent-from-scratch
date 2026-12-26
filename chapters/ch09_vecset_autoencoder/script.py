"""GENERATED from chapters/ch09_vecset_autoencoder/main.py (cells tagged `script`): edit main.py, not this file.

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
    """Train the autoencoder from a settings file. Returns the overlap with unseen shapes."""
    parser = argparse.ArgumentParser(description="Train the VecSet autoencoder")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("changes", nargs="*", help="such as autoencoder.latent_tokens=128")
    args = parser.parse_args(argv)
    torch.manual_seed(0)
    run = RunFolder.create(load(args.config, args.changes), args.runs)
    pipeline = Pipeline(run)
    pipeline.train_autoencoder()
    test = pipeline.items("test")
    score = overlap(pipeline.rebuild(test).values, test.values).mean().item()
    print(f"overlap with unseen shapes: {score:.3f}")
    print(f"checkpoint: {run.checkpoint('autoencoder')}")
    return score


if __name__ == "__main__":
    main()
