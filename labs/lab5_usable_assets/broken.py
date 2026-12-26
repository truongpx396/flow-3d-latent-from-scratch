"""Turns the triangles of a mesh outward, before it goes into a file. One thing is wrong."""

import numpy as np

from flow3d.core.conventions import Mesh, signed_volume


def normals_of(mesh: Mesh) -> np.ndarray:
    """The direction in which each triangle looks, (triangles, 3)."""
    a, b, c = np.moveaxis(mesh.vertices[mesh.faces], 1, 0)
    return np.cross(b - a, c - a)


def look_outward(mesh: Mesh) -> Mesh:
    """Turn every triangle that looks into the object."""
    away = mesh.triangle_centers() - mesh.vertices.mean(axis=0)
    wrong = (normals_of(mesh) * away).sum(axis=1) < 0  # it looks toward the middle
    faces = np.where(wrong[:, None], mesh.faces[:, ::-1], mesh.faces)
    turned = Mesh(mesh.vertices, faces)
    return turned if signed_volume(turned) > 0 else turned.flipped()
