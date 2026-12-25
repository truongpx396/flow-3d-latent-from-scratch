"""The shape is mirrored: two axes were swapped, and the faces were turned to hide it."""

import numpy as np

from flow3d.core.conventions import Mesh, l_shape_mesh, signed_volume
from flow3d.core.pictures import BLUE, GREY, draw_mesh, make_sheet


def turned(mesh: Mesh, color) -> np.ndarray:
    """The mesh from four sides."""
    return np.stack([np.asarray(draw_mesh(mesh, 150, a, color=color)) for a in (35, 125, 215, 305)])


def make():
    """Swap the axes x and z of the lopsided test shape."""
    true = l_shape_mesh()
    swapped = Mesh(true.vertices[:, [2, 1, 0]], true.faces)
    assert signed_volume(swapped) < 0, "a swap of two axes turns the shape inside out"
    return make_sheet([
        ("mirrored", turned(swapped.flipped(), BLUE)),
        ("right", turned(true, GREY)),
    ])  # fmt: skip
