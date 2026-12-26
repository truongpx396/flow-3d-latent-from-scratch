"""Lab 5. Run: python labs/lab5_usable_assets/run.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flow3d.core.conventions import Mesh, cell_centers, signed_volume
from flow3d.core.metrics import mesh_is_closed
from flow3d.core.pictures import draw_mesh, make_sheet
from flow3d.core.surface import grid_to_mesh
from flow3d.geometry.simplify import simplify
from flow3d.simple.toy_furniture import furniture_grids, random_furniture
from labs import common

KINDS, SIZE = ("chair", "table", "stool", "bed"), 170


def test_shapes() -> dict[str, Mesh]:
    """A ball and four pieces of furniture, all closed and all looking outward."""
    grids = {"ball": cell_centers(32).norm(dim=-1) - 0.45}
    for kind in KINDS:
        grids[kind] = furniture_grids(random_furniture(1, 6, (kind,)), 48)[0]
    return {name: simplify(grid_to_mesh(grid), 800) for name, grid in grids.items()}


def experiment(code, keep: Path) -> dict:
    """Turn a third of all triangles at random, as in a bad file, and let the code repair it."""
    random, results, pictures = np.random.default_rng(0), {}, []
    for name, good in test_shapes().items():
        mixed = np.where(random.random(len(good.faces))[:, None] < 0.33, good.faces[:, ::-1],
                         good.faces)  # fmt: skip
        fixed = code.look_outward(Mesh(good.vertices, mixed))
        right = (code.normals_of(fixed) * code.normals_of(good)).sum(axis=1) > 0
        volume = signed_volume(fixed) / signed_volume(good)
        results[name] = (right.mean(), mesh_is_closed(fixed), volume)
        pictures.append([np.asarray(draw_mesh(m, SIZE, tilt=-20)) for m in (good, fixed)])
    names = ("as they should be, seen from below", "after the cleanup")
    rows = [(words, np.stack([p[i] for p in pictures])) for i, words in enumerate(names)]
    return {
        "numbers": {
            f"{name}: triangles that look outward": f"{share:.0%}, closed: {closed}"
            for name, (share, closed, _) in results.items()
        },
        "results": results,
        "picture": make_sheet(rows),
    }


def check(result: dict) -> None:
    """Every shape must be closed, with the full volume."""
    for name, (share, closed, volume) in result["results"].items():
        assert share > 0.999, f"The {name}: {1 - share:.0%} of its triangles look into the object."
        assert closed and abs(volume - 1) < 1e-6, f"The {name} is not closed."


if __name__ == "__main__":
    sys.exit(common.main(Path(__file__).resolve().parent))
