# GENERATED from chapters/ch03_training_data/main.py: edit the chapter, not this file.
"""Library code from chapters/ch03_training_data. Its page explains every line."""

import numpy as np
import torch

from flow3d.core.conventions import Mesh, cell_to_world
from flow3d.data.clean import distance_grid
from flow3d.geometry.inside import signed_distance
from flow3d.geometry.points import sample_surface


def areas(mesh: Mesh) -> np.ndarray:
    """The area of every triangle: half the length of the cross product of two sides."""
    a, b, c = np.moveaxis(mesh.vertices[mesh.faces], 1, 0)
    return np.linalg.norm(np.cross(b - a, c - a), axis=-1) / 2


def sharp_edges(mesh: Mesh, degrees: float = 30) -> np.ndarray:
    """Edges where the surface bends by more than an angle, as line pieces (count, 2, 3)."""
    a, b, c = np.moveaxis(mesh.vertices[mesh.faces], 1, 0)
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True).clip(min=1e-12)
    edges = np.sort(np.concatenate([mesh.faces[:, p] for p in ([0, 1], [1, 2], [2, 0])]), axis=1)
    face = np.tile(np.arange(len(mesh.faces)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))  # equal edges now stand side by side
    edges, face = edges[order], face[order]
    pair = np.flatnonzero((edges[1:] == edges[:-1]).all(axis=1))
    bend = (normal[face[pair]] * normal[face[pair + 1]]).sum(-1)
    return mesh.vertices[edges[pair[bend < np.cos(np.radians(degrees))]]]


def query_points(mesh: Mesh, count: int, generator: torch.Generator) -> tuple:
    """Points with their signed distance: half very near, a quarter near, a quarter anywhere."""
    base, _ = sample_surface(mesh, count, generator)
    push = torch.randn(count, 3, generator=generator)
    push[: count // 2] *= 0.01
    push[count // 2 : 3 * count // 4] *= 0.05
    points = (base + push).clamp(-0.5, 0.5)
    points[3 * count // 4 :] = torch.rand(count - 3 * count // 4, 3, generator=generator) - 0.5
    return points, signed_distance(points, mesh)


def narrow_band(mesh: Mesh, n: int) -> tuple:
    """Cells (K, 3) that may touch the surface, and the distance at their 8 corners (K, 8)."""
    centers = distance_grid(mesh, n)
    cells = torch.nonzero(centers.abs() <= 0.8661 / n)  # half of the diagonal of a cell
    corner = torch.tensor([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)])
    every, number = torch.unique(
        (cells[:, None] + corner).reshape(-1, 3), dim=0, return_inverse=True
    )
    values = signed_distance(cell_to_world(every, n) - 0.5 / n, mesh)
    return cells, values[number].view(-1, 8)


def describe(mesh: Mesh, seed: int, band: int = 32) -> dict[str, torch.Tensor]:
    """Everything a later chapter may want to know about one clean mesh."""
    random = torch.Generator().manual_seed(seed)
    points, normals = sample_surface(mesh, 4096, random)
    lines = torch.as_tensor(sharp_edges(mesh), dtype=torch.float32)
    sharp = torch.zeros(0, 3)
    if len(lines):  # longer edges get more points
        length = (lines[:, 1] - lines[:, 0]).norm(dim=-1)
        chosen = torch.multinomial(length, 1024, replacement=True, generator=random)
        share = torch.rand(1024, 1, generator=random)
        sharp = lines[chosen, 0] + share * (lines[chosen, 1] - lines[chosen, 0])
    where, distance = query_points(mesh, 8192, random)
    cells, corners = narrow_band(mesh, band)
    out = {"surface_points": points, "surface_normals": normals, "sharp_points": sharp}
    out |= {"query_points": where, "query_distance": distance}
    return out | {"cells": cells, "cell_distance": corners}
