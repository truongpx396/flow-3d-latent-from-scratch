# GENERATED from chapters/ch02_storing_shapes/main.py: edit the chapter, not this file.
"""Library code from chapters/ch02_storing_shapes. Its page explains every line."""

import torch

from flow3d.core.conventions import Mesh


def sample_surface(mesh: Mesh, count: int, generator: torch.Generator) -> tuple:
    """Random points spread evenly over a mesh, and the normal at each of them."""
    corners = torch.as_tensor(mesh.vertices[mesh.faces], dtype=torch.float32)
    a, ab, ac = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    normal = torch.linalg.cross(ab, ac)  # its length is twice the area
    ends = normal.norm(dim=-1).double().cumsum(0)  # lay all areas in one long line
    spots = torch.rand(count, generator=generator, dtype=torch.float64) * ends[-1]
    face = torch.searchsorted(ends, spots).clamp(max=len(ends) - 1)
    u, v = torch.rand(2, count, 1, generator=generator)
    beyond = u + v > 1  # these fall outside the triangle, so fold them back
    u, v = torch.where(beyond, 1 - u, u), torch.where(beyond, 1 - v, v)
    points = a[face] + u * ab[face] + v * ac[face]
    return points, torch.nn.functional.normalize(normal[face], dim=-1)


def farthest_points(points: torch.Tensor, count: int) -> torch.Tensor:
    """Pick points far from each other: each new one is the farthest from all chosen ones."""
    chosen, gap = [0], (points - points[0]).norm(dim=-1)
    for _ in range(count - 1):
        chosen.append(int(gap.argmax()))
        gap = torch.minimum(gap, (points - points[chosen[-1]]).norm(dim=-1))
    return torch.tensor(chosen)
