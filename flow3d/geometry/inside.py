# GENERATED from chapters/ch02_storing_shapes/main.py: edit the chapter, not this file.
"""Library code from chapters/ch02_storing_shapes. Its page explains every line."""

import math

import torch

from flow3d.core.conventions import Mesh
from flow3d.geometry.distance import mesh_distance


def winding_number(points: torch.Tensor, mesh: Mesh, pairs: int = 4_000_000) -> torch.Tensor:
    """How often the surface wraps around each point (P, 3): 1 inside, 0 outside."""
    corners = torch.as_tensor(mesh.vertices[mesh.faces], dtype=points.dtype)
    parts = []
    for some in points.split(max(1, pairs // len(corners))):
        a, b, c = (corners - some[:, None, None]).unbind(dim=2)  # seen from the point
        la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
        volume = (a * torch.linalg.cross(b, c)).sum(-1)
        ab, bc, ca = (a * b).sum(-1), (b * c).sum(-1), (c * a).sum(-1)
        angle = 2 * torch.atan2(volume, la * lb * lc + ab * lc + bc * la + ca * lb)
        parts.append(angle.sum(dim=1) / (4 * math.pi))  # 4 pi is the full sphere
    return torch.cat(parts)


def inside(points: torch.Tensor, mesh: Mesh) -> torch.Tensor:
    """True for points inside the mesh. Small holes do no harm."""
    return winding_number(points, mesh) > 0.5


def signed_distance(points: torch.Tensor, mesh: Mesh) -> torch.Tensor:
    """Distance to the surface: negative inside, positive outside."""
    distance = mesh_distance(points, mesh)
    return torch.where(inside(points, mesh), -distance, distance)
