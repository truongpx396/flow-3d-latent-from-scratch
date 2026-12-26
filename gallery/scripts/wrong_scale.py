"""The object lies on its back and is far too small: axes and units were mixed up."""

import numpy as np
import torch
from fine_shapes import SIZE, furniture

from flow3d.core.conventions import Z_UP_TO_OURS, Mesh, boxes_mesh
from flow3d.core.pictures import make_sheet
from flow3d.core.surface import grid_to_mesh
from flow3d.geometry.lighting import develop, take_photo

DOOR = boxes_mesh(np.array([[[-0.5, -0.5, -0.3], [-0.12, 0.5, -0.24]]]))


def beside_a_door(mesh: Mesh) -> np.ndarray:
    """A photo of an object that stands next to a grey door."""
    lift = mesh.vertices - [mesh.vertices[:, 0].min() - 0.0, mesh.vertices[:, 1].min() + 0.5, 0]
    both = Mesh(np.concatenate([DOOR.vertices, lift]),
                np.concatenate([DOOR.faces, mesh.faces + len(DOOR.vertices)]))  # fmt: skip

    def paint(points: torch.Tensor) -> torch.Tensor:
        """Grey for the door, blue for the object."""
        grey, blue = (torch.tensor([*c, 0.8, 0.0]) for c in ((0.4, 0.4, 0.42), (0.09, 0.27, 0.67)))
        return torch.where(points[:, :1] < -0.1, grey, blue)

    return develop(take_photo(both, paint, size=SIZE)).numpy()


def make():
    """The file as another program understands it, and as it was meant."""
    rows = [[], []]
    for grid in furniture():
        mesh = grid_to_mesh(grid)
        right = Mesh(mesh.vertices * 0.6, mesh.faces)
        wrong = Mesh(mesh.vertices @ Z_UP_TO_OURS.T * 0.2, mesh.faces)
        rows[0].append(beside_a_door(wrong))
        rows[1].append(beside_a_door(right))
    names = ("another up direction and another unit", "both agree: +Y is up, one unit is a meter")
    return make_sheet([(n, np.stack(r)) for n, r in zip(names, rows, strict=True)])
