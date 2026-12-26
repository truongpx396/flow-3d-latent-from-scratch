"""GENERATED from chapters/ch16_clean_mesh/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse
from pathlib import Path

from flow3d.core.pipeline import open_run
from flow3d.core.settings import load
from flow3d.core.stages import build


def main(argv: list[str] | None = None) -> list[Path]:
    """Turn new shapes of a finished run into clean files. Returns their paths."""
    parser = argparse.ArgumentParser(description="Export shapes as clean meshes")
    parser.add_argument("--run", type=Path, required=True, help="a finished run folder")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args(argv)
    pipeline, settings = open_run(args.run), load(args.config)
    decoder = build("decoder", settings.decoder.name, settings)
    shapes, _ = pipeline.sample(0, args.count)
    paths = []
    for i in range(args.count):
        paths.append(decoder.export(shapes[i], args.run / "exports" / f"shape-{i:02d}.glb"))
        print(paths[-1], decoder.facts)
    return paths


if __name__ == "__main__":
    main()
