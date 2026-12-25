"""The colors look right in one light only: the light of a photo was stored as color."""

import numpy as np
import torch
from fine_shapes import KINDS, SIZE

from flow3d.core.pictures import make_sheet, view_axes
from flow3d.core.surface import grid_to_mesh
from flow3d.geometry.lighting import AWAY, ZOOM, color_error, develop, take_photo
from flow3d.simple.toy_furniture import furniture_grids, materials, random_furniture


def copied(photo: torch.Tensor):
    """Paint that takes its color from the pixels of a photo."""
    size = len(photo)

    def ask(points: torch.Tensor) -> torch.Tensor:
        """The pixel that shows each point, as if it were the color of the material."""
        across, up, near = (points @ view_axes().T).unbind(-1)
        column = ((across * ZOOM / (AWAY - near) + 0.5) * size).long().clamp(0, size - 1)
        row = ((0.5 - up * ZOOM / (AWAY - near)) * size).long().clamp(0, size - 1)
        chalk = torch.tensor([1.0, 0.0]).expand(len(points), 2)
        return torch.cat([photo[row, column, :3], chalk], dim=1)

    return ask


def make():
    """Copy the pixels of an evening photo, and look at the object at noon."""
    rows, errors = [[], [], []], []
    for kind in KINDS:
        toy = random_furniture(1, 8, (kind,))
        mesh = grid_to_mesh(furniture_grids(toy, 64)[0])

        def true(points: torch.Tensor, toy=toy) -> torch.Tensor:
            """The real material."""
            return materials(toy, points[None])[0]

        evening = take_photo(mesh, true, "evening", size=SIZE)
        wrong = take_photo(mesh, copied(evening), "noon", size=SIZE)
        right = take_photo(mesh, true, "noon", size=SIZE)
        errors.append(color_error(wrong, right))
        for row, photo in zip(rows, (evening, wrong, right), strict=True):
            row.append(develop(photo).numpy())
    assert min(errors) > 8, "everybody must see the difference"
    names = (
        "a photo in the evening",
        "its pixels as color, seen at noon",
        "the real material at noon",
    )
    return make_sheet([(n, np.stack(r)) for n, r in zip(names, rows, strict=True)])
