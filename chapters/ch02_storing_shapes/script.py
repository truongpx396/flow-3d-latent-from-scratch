"""GENERATED from chapters/ch02_storing_shapes/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse
from pathlib import Path

from flow3d.core.conventions import normalize, read_mesh, write_mesh
from flow3d.core.settings import load
from flow3d.geometry.marching_cubes import marching_cubes
from flow3d.geometry.voxels import mesh_to_grid


def main(argv: list[str] | None = None) -> None:
    """Send a mesh through a distance grid, and save what comes back."""
    parser = argparse.ArgumentParser(description="Mesh to distance grid, and back")
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("changes", nargs="*", help="such as data.grid=64")
    args = parser.parse_args(argv)
    n = load(args.config, args.changes).data.grid
    mesh, _, _ = normalize(read_mesh(args.source))
    back = marching_cubes(mesh_to_grid(mesh, n))
    write_mesh(args.target, back)
    print(f"{args.source.name}: {len(mesh.faces)} faces in, {len(back.faces)} faces out")


if __name__ == "__main__":
    main()
