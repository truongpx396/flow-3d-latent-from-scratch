"""Reads STL files. They have +z up, and our project has +y up. One thing here is wrong."""

from pathlib import Path

import numpy as np
import trimesh

from flow3d.core.conventions import Mesh, normalize


def read_stl(path: Path) -> Mesh:
    """Read a file, stand the shape up, move it to the center and make its longest side 1."""
    file = trimesh.load_mesh(path)
    x, y, z = np.asarray(file.vertices, dtype=np.float64).T
    vertices = np.stack([x, z, y], axis=1)
    mesh = Mesh(vertices, np.asarray(file.faces, dtype=np.int64))
    return normalize(mesh)[0]
