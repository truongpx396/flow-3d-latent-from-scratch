"""From a distance grid to triangles, and from triangles to points on the surface."""

import warnings

import numpy as np
import torch

from flow3d.core.conventions import Mesh, with_border


def grid_to_mesh(grid: torch.Tensor) -> Mesh:
    """The surface of one distance grid (n, n, n), where the distance is zero.

    This uses the trusted version from scikit-image. Chapter 02 builds the algorithm by hand.
    """
    from skimage.measure import marching_cubes

    n = grid.shape[-1]
    solid = with_border(grid[None])[0].detach().cpu().float().numpy()
    if not (solid < 0).any():
        return Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # inside scikit-image, not ours
        vertices, faces, _, _ = marching_cubes(solid, level=0.0, gradient_direction="descent")
    # Index 1 is the first real cell, whose center lies half a cell from the edge of the cube.
    return Mesh((vertices - 0.5) / n - 0.5, faces.astype(np.int64))


def mesh_points(mesh: Mesh, count: int, generator: torch.Generator) -> tuple:
    """Random points spread evenly over a mesh, and the outward direction at each of them."""
    if len(mesh.faces) == 0:
        return torch.zeros(0, 3), torch.zeros(0, 3)
    corners = torch.as_tensor(np.asarray(mesh.vertices)[mesh.faces], dtype=torch.float32)
    a, ab, ac = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    normal = torch.linalg.cross(ab, ac)  # its length is twice the area of the triangle
    # A bigger triangle gets more points. searchsorted has no limit on the number of triangles.
    ends = normal.norm(dim=-1).double().cumsum(0)
    spots = torch.rand(count, generator=generator, dtype=torch.float64) * ends[-1]
    face = torch.searchsorted(ends, spots).clamp(max=len(ends) - 1)
    u, v = torch.rand(2, count, 1, generator=generator)
    outside = u + v > 1  # fold the other half of the square back into the triangle
    u, v = torch.where(outside, 1 - u, u), torch.where(outside, 1 - v, v)
    points = a[face] + u * ab[face] + v * ac[face]
    return points, torch.nn.functional.normalize(normal[face], dim=-1)
