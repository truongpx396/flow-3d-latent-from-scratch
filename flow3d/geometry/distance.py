# GENERATED from chapters/ch02_storing_shapes/main.py: edit the chapter, not this file.
"""Library code from chapters/ch02_storing_shapes. Its page explains every line."""

import torch

from flow3d.core.conventions import Mesh


def sphere_distance(points: torch.Tensor, radius: float) -> torch.Tensor:
    """Exact signed distance from points (..., 3) to a ball around the origin."""
    return points.norm(dim=-1) - radius


def edge_distance(points: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance from points (P, 3) to the line pieces a-b (F, 3), shape (P, F)."""
    along = b - a
    to_point = points[:, None] - a
    share = (to_point * along).sum(-1) / (along * along).sum(-1).clamp(min=1e-20)
    nearest = share.clamp(0, 1)[..., None] * along  # stay between the two ends
    return (to_point - nearest).norm(dim=-1)


def triangle_distance(points: torch.Tensor, corners: torch.Tensor) -> torch.Tensor:
    """Distance from points (P, 3) to triangles (F, 3, 3), shape (P, F)."""
    a, b, c = corners.unbind(dim=1)
    normal = torch.nn.functional.normalize(torch.linalg.cross(b - a, c - a), dim=-1)
    above = torch.ones(len(points), len(a), dtype=torch.bool)
    edges = []
    for start, end in ((a, b), (b, c), (c, a)):
        inward = torch.linalg.cross(normal, end - start)
        above &= ((points[:, None] - start) * inward).sum(-1) > 0
        edges.append(edge_distance(points, start, end))
    plane = ((points[:, None] - a) * normal).sum(-1).abs()
    nearest_edge = torch.stack(edges).amin(dim=0)
    return torch.where(above & (normal.norm(dim=-1) > 0), plane, nearest_edge)


def mesh_distance(points: torch.Tensor, mesh: Mesh, pairs: int = 4_000_000) -> torch.Tensor:
    """Distance from points (P, 3) to the nearest triangle, without a sign, shape (P,)."""
    corners = torch.as_tensor(mesh.vertices[mesh.faces], dtype=points.dtype)
    rows = max(1, pairs // len(corners))  # work in parts, to save memory
    return torch.cat([triangle_distance(p, corners).amin(dim=1) for p in points.split(rows)])
