"""GENERATED from chapters/ch12_sparse_voxels/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse

from flow3d.models.sparse.ops import neighbors
from flow3d.models.sparse.tensor import from_dense
from flow3d.simple.toy_furniture import furniture_grids, random_furniture


def main(argv: list[str] | None = None) -> dict[int, float]:
    """Compare the memory of cubes and lists. Returns how many times smaller the list is."""
    parser = argparse.ArgumentParser(description="Memory of a cube and of a list of active cells")
    parser.add_argument("--grids", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--objects", type=int, default=4)
    args = parser.parse_args(argv)
    toys, saved = random_furniture(args.objects, 0), {}
    for n in args.grids:
        grids = furniture_grids(toys, n)
        x = from_dense(grids[:, None], grids.abs() < 1 / n)
        cube = 4 * args.channels * args.objects * n**3
        short = 4 * args.channels * len(x) + 8 * neighbors(x).numel()
        saved[n] = cube / short
        print(f"{n} cells per side: {cube / 1e6:.1f} MB against {short / 1e6:.1f} MB", end=", ")
        print(f"{saved[n]:.1f} times less")
    return saved


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
