# GENERATED from chapters/ch18_evaluation/main.py: edit the chapter, not this file.
"""Library code from chapters/ch18_evaluation. Its page explains every line."""

from pathlib import Path

import numpy as np

from flow3d.core.conventions import read_mesh
from flow3d.core.metrics import mesh_is_closed
from flow3d.data.clean import weld


def separate_parts(faces: np.ndarray, corners: int) -> np.ndarray:
    """A number for every triangle. Triangles that hang together get the same one."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    links = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
    graph = coo_matrix((np.ones(len(links)), links.T), shape=(corners, corners))
    return connected_components(graph, directed=False)[1][faces[:, 0]]


def health(path: Path) -> dict:
    """What a file holds. An unreadable or empty file counts as not valid."""
    try:
        mesh = weld(read_mesh(path), [])  # join corners that a texture has split
    except Exception as problem:  # whatever is wrong with the file, the report must go on
        return {"valid": False, "problem": str(problem)}
    if len(mesh.faces) == 0:
        return {"valid": False, "problem": "no triangles"}
    size = np.bincount(separate_parts(mesh.faces, len(mesh.vertices)))
    return {
        "valid": bool(np.isfinite(mesh.vertices).all()),
        "closed": mesh_is_closed(mesh),
        "pieces": int((size > 0).sum()),
        "crumbs": int(((size > 0) & (size < 0.02 * size.sum())).sum()),
        "triangles": len(mesh.faces),
        "megabytes": path.stat().st_size / 1e6,
    }
