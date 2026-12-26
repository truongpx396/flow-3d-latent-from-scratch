# GENERATED from chapters/ch18_evaluation/main.py: edit the chapter, not this file.
"""Library code from chapters/ch18_evaluation. Its page explains every line."""

import numpy as np
import torch

from flow3d.core.conventions import Mesh
from flow3d.core.device import seeded
from flow3d.geometry.distance import mesh_distance


def sharp_edge_points(mesh: Mesh, count: int, bend: float = 40.0, seed: int = 0) -> torch.Tensor:
    """Random points (count, 3) on the edges where a closed mesh bends sharply."""
    a, b, c = np.moveaxis(mesh.vertices[mesh.faces], 1, 0)
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(min=1e-20)
    f = mesh.faces
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    face = np.tile(np.arange(len(f)), 3)
    order = np.lexsort(np.sort(edges, axis=1).T)  # both sides of an edge stand side by side
    edges, face = np.sort(edges[order], axis=1), face[order]
    pair = np.flatnonzero((edges[1:] == edges[:-1]).all(axis=1))
    same = (normal[face[pair]] * normal[face[pair + 1]]).sum(axis=1)
    ends = mesh.vertices[edges[pair[same < np.cos(np.radians(bend))]]]  # (sharp edges, 2, 3)
    if len(ends) == 0:
        return torch.zeros(0, 3)
    ends, random = torch.as_tensor(ends, dtype=torch.float32), seeded(seed, 31)
    long = (ends[:, 1] - ends[:, 0]).norm(dim=-1)
    which = torch.multinomial(long, count, replacement=True, generator=random)
    share = torch.rand(count, 1, generator=random)
    return ends[which, 0] * (1 - share) + ends[which, 1] * share


def edge_gap(edges: torch.Tensor, new: Mesh) -> float:
    """How far the new surface stays away from points on the true sharp edges, on average."""
    return mesh_distance(edges, new).mean().item() if len(new.faces) and len(edges) else 1.0
