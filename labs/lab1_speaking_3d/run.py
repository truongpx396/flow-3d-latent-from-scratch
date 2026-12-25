"""Lab 1. Run: python labs/lab1_speaking_3d/run.py"""

import sys
import tempfile
from pathlib import Path

import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flow3d.core.conventions import cell_centers, l_shape_mesh, normalize, signed_volume, write_mesh
from flow3d.core.pictures import BACKGROUND, BLUE, GREY, draw_mesh
from flow3d.geometry.inside import inside
from labs import common

CELLS = 16


def experiment(code, keep: Path) -> dict:
    """Write the lopsided "L" to a file, read it with the learner's code, and compare."""
    true = normalize(l_shape_mesh())[0]
    with tempfile.TemporaryDirectory() as folder:
        path = write_mesh(Path(folder) / "l_shape.stl", true)  # written with +z up
        mesh = code.read_stl(path)
    points = cell_centers(CELLS).reshape(-1, 3)
    cells = {}
    for name, shape in (("true", true), ("read", mesh)):
        # The winding number needs outward faces. Turned faces make every cell count as outside.
        cells[name] = inside(points, shape)
        cells[name + ", faces turned"] = inside(points, shape.flipped())
    volume = signed_volume(mesh)
    upright = cells["read"] if volume > 0 else cells["read, faces turned"]
    return {
        "numbers": {"volume of the true shape": f"{signed_volume(true):.3f}",
                    "volume of the shape you read": f"{volume:.3f}",
                    "cells inside the true shape": int(cells["true"].sum()),
                    "cells inside the shape you read": int(cells["read"].sum())},
        "volume": volume,
        "same place": torch.equal(upright, cells["true"]),
        "picture": draw(true, mesh),
    }  # fmt: skip


def draw(true, mesh, size: int = 200) -> Image.Image:
    """The true shape above and the read shape below, from three sides."""
    sheet = Image.new("RGB", (3 * size, 2 * (size + 18)), BACKGROUND)
    pen = ImageDraw.Draw(sheet)
    rows = (("the true shape", true, GREY), ("the shape you read", mesh, BLUE))
    for r, (words, shape, color) in enumerate(rows):
        pen.text((6, r * (size + 18) + 3), words, fill=(40, 40, 48))
        for c, turn in enumerate((35, 125, 215)):
            sheet.paste(draw_mesh(shape, size, turn, color=color), (c * size, r * (size + 18) + 18))
    return sheet


def check(result: dict) -> None:
    """The shape must have the right side out, and every arm in its place."""
    turned, moved = result["volume"] < 0, not result["same place"]
    assert not (turned and moved), "The faces point inward, and the arms are in the wrong place."
    assert not turned, "The shape is in the right place, but its faces point inward."
    assert not moved, (
        "The faces point outward, but the arms are in the wrong place. Compare the pictures again."
    )


if __name__ == "__main__":
    sys.exit(common.main(Path(__file__).resolve().parent))
