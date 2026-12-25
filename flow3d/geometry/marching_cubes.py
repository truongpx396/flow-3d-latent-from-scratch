# GENERATED from chapters/ch02_storing_shapes/main.py: edit the chapter, not this file.
"""Library code from chapters/ch02_storing_shapes. Its page explains every line."""

import numpy as np
import torch

from flow3d.core.conventions import Mesh, with_border

CORNERS = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)])
NUMBER = {tuple(c): i for i, c in enumerate(CORNERS.tolist())}


def cube_sides() -> list[list[int]]:
    """The corner numbers of all six sides, counter-clockwise seen from outside."""
    sides = []
    for axis in range(3):
        for side in (0, 1):
            ring = []
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                corner = [0, 0, 0]
                corner[axis], corner[(axis + 1) % 3], corner[(axis + 2) % 3] = side, u, v
                ring.append(NUMBER[tuple(corner)])
            sides.append(ring if side else ring[::-1])
    return sides


def triangles_for(case: int) -> list[list[tuple[int, int]]]:
    """Triangles for one of the 256 cases. Each corner of a triangle is a cut cube edge."""
    full = [bool(case >> i & 1) for i in range(8)]
    following = {}
    for ring in cube_sides():
        for i in range(4):
            if full[ring[i]] and not full[ring[(i + 1) % 4]]:  # we leave the inside here
                j = i
                while full[ring[j - 1]]:  # walk back to where we came in
                    j -= 1
                came_in = tuple(sorted((ring[j - 1], ring[j])))
                following[came_in] = tuple(sorted((ring[i], ring[(i + 1) % 4])))
    triangles = []
    while following:
        loop = [next(iter(following))]
        while loop[0] != (after := following.pop(loop[-1])):
            loop.append(after)
        triangles += [[loop[0], loop[k], loop[k + 1]] for k in range(1, len(loop) - 1)]
    return triangles


TABLE = [triangles_for(case) for case in range(256)]


def marching_cubes(grid: torch.Tensor) -> Mesh:
    """The surface of a distance grid (n, n, n), where the distance is zero."""
    n = grid.shape[0]
    values = with_border(grid[None].float())[0].numpy()  # so that no surface is cut off
    m = n + 2
    case = np.zeros((m - 1,) * 3, dtype=np.int64)
    for i, (x, y, z) in enumerate(CORNERS):
        case += (values[x : x + m - 1, y : y + m - 1, z : z + m - 1] < 0).astype(np.int64) << i
    found = []
    for k in np.unique(case):
        cubes = np.argwhere(case == k)
        for triangle in TABLE[k]:
            ends = [np.stack([cubes + CORNERS[e] for e in edge], axis=1) for edge in triangle]
            found.append(np.stack(ends, axis=1))  # (cubes, 3 cuts, 2 ends, 3)
    if not found:
        return Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    ends = np.concatenate(found).reshape(-1, 2, 3)
    flat = ends @ np.array([m * m, m, 1])
    _, first, number = np.unique(flat @ np.array([m**3, 1]), return_index=True, return_inverse=True)
    a, b = ends[first, 0], ends[first, 1]
    va, vb = values[tuple(a.T)], values[tuple(b.T)]
    share = (va / (va - vb))[:, None]  # where the straight line crosses zero
    vertices = a + share * (b - a)
    return Mesh((vertices - 0.5) / n - 0.5, number.reshape(-1, 3))
