# GENERATED from chapters/ch16_clean_mesh/main.py: edit the chapter, not this file.
"""Library code from chapters/ch16_clean_mesh. Its page explains every line."""

import numpy as np

from flow3d.core.conventions import Mesh
from flow3d.data.clean import agree, face_outward, fill_holes, weld


def triangle_sizes(mesh: Mesh) -> np.ndarray:
    """The area of every triangle."""
    a, b, c = np.moveaxis(mesh.vertices[mesh.faces], 1, 0)
    return np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2


def drop_crumbs(mesh: Mesh, repairs: list[str], share: float = 0.03) -> Mesh:
    """Remove pieces whose surface is less than this share of the largest piece."""
    _, part = agree(mesh.faces)  # the number of the piece that each triangle belongs to
    area = np.bincount(part, weights=triangle_sizes(mesh), minlength=len(mesh.faces))
    keep = area[part] >= share * area.max()
    if keep.all():
        return mesh
    repairs.append(f"removed {len(np.unique(part[~keep]))} loose pieces")
    used, faces = np.unique(mesh.faces[keep], return_inverse=True)
    return Mesh(mesh.vertices[used], faces.reshape(-1, 3))


def cleanup(mesh: Mesh) -> tuple[Mesh, list[str]]:
    """Repair a generated mesh. Also returns what was done, in words."""
    repairs: list[str] = []
    mesh = drop_crumbs(weld(mesh, repairs), repairs)
    return fill_holes(face_outward(mesh, repairs), repairs), repairs
