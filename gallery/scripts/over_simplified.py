"""Thin parts break and round parts get corners: too few triangles were left."""

import numpy as np
from fine_shapes import SIZE, furniture

from flow3d.core.pictures import draw_mesh, make_sheet
from flow3d.core.surface import grid_to_mesh
from flow3d.geometry.simplify import simplify, surface_gap


def make():
    """The same five pieces with 40 and with 1,000 triangles."""
    rows = [[], []]
    for grid in furniture():
        mesh = grid_to_mesh(grid)
        few, enough = simplify(mesh, 40), simplify(mesh, 1000)
        assert surface_gap(mesh, few)["worst"] > 5 * surface_gap(mesh, enough)["worst"]
        for row, one in zip(rows, (few, enough), strict=True):
            row.append(np.asarray(draw_mesh(one, SIZE)))
    return make_sheet([("40 triangles", np.stack(rows[0])), ("1,000 triangles", np.stack(rows[1]))])
