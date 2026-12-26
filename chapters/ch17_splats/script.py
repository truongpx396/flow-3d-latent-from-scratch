"""GENERATED from chapters/ch17_splats/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse
from pathlib import Path

from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load


def main(argv: list[str] | None = None) -> Path:
    """Train an autoencoder and its splat decoder. Returns the file with one test object."""
    parser = argparse.ArgumentParser(description="Train a splat decoder")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("--resume", type=Path, help="continue this run folder")
    parser.add_argument("changes", nargs="*", help="such as train.steps=300")
    args = parser.parse_args(argv)
    folder = RunFolder(args.resume) if args.resume else None
    folder = folder or RunFolder.create(load(args.config, args.changes), args.runs)
    pipeline = Pipeline(folder, model_id="splats")
    pipeline.run()  # train.stage = "splats" in the settings: stop after the splat decoder
    shape = pipeline.rebuild(pipeline.items("test")[0])
    path = pipeline.decoder.export(shape, folder.path / "exports" / "test-00.ply")
    print(path, pipeline.decoder.facts)
    return path


if __name__ == "__main__":
    main()
