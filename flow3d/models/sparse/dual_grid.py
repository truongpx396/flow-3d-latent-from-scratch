# GENERATED from chapters/ch13_sparse_autoencoder/main.py: edit the chapter, not this file.
"""Library code from chapters/ch13_sparse_autoencoder. Its page explains every line."""

import torch

from flow3d.core.conventions import Mesh
from flow3d.geometry.render import cover
from flow3d.models.sparse.tensor import Sparse


def crossings(mesh: Mesh, n: int) -> tuple[torch.Tensor, ...]:
    """Where triangles cross the lines of the grid: axis, cell, point and direction (1 or -1)."""
    corners = (torch.as_tensor(mesh.vertices[mesh.faces]).double() + 0.5) * n  # in cells
    corners = corners + torch.tensor([1.0, 1.7, 2.3]).double() * 1e-5  # no line may hit an edge
    found = []
    for axis in range(3):
        a, b = [i for i in range(3) if i != axis]
        flat = corners[..., [a, b]]
        # `cover` looks at the middle of pixels. Our lines run through whole numbers.
        face, row, column, weight = cover(flat + 0.5, n + 1)
        point = torch.zeros(len(face), 3, dtype=torch.double)
        point[:, a], point[:, b] = column.double(), row.double()
        point[:, axis] = (weight * corners[face][..., axis]).sum(-1)
        p, q, r = flat[face].unbind(1)
        turn = (q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0])
        side = turn.sign() * (-1 if axis == 1 else 1)  # x and z are in the other order for y
        found.append((torch.full((len(face),), axis), point.floor().long(), point, side))
    return tuple(torch.cat(part) for part in zip(*found, strict=True))


def around(axis: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """The four cells around each line, in a circle: (count, 4, 3)."""
    circle = torch.zeros(3, 4, 3, dtype=torch.long)
    for i in range(3):
        a, b = (i + 1) % 3, (i + 2) % 3
        circle[i, 1, a] = circle[i, 2, a] = circle[i, 2, b] = circle[i, 3, b] = -1
    return cell[:, None] + circle[axis]


def to_dual_grid(mesh: Mesh, n: int) -> Sparse:
    """Cells near the surface, each with 6 numbers: a point (0 to 1 inside the cell) and 3 flags."""
    axis, cell, point, side = crossings(mesh, n)
    owners = around(axis, cell).reshape(-1, 3)
    cells, row = owners.unique(dim=0, return_inverse=True)
    total = torch.zeros(len(cells), 3).double().index_add(0, row, point.repeat_interleave(4, 0))
    count = row.bincount()
    flags = torch.zeros(len(cells), 3, dtype=torch.double)
    flags[row[::4], axis] = side  # the first of the four is the cell that starts the line
    values = torch.cat([total / count[:, None] - cells, flags], dim=1).float()
    # A surface at the edge of the cube also touches cells just outside. So the list is wider.
    cells = torch.nn.functional.pad(cells + 1, (1, 0))
    return Sparse.of(cells, values, n + 3, 1)


def from_dual_grid(x: Sparse) -> Mesh:
    """One square, made of two triangles, for every line that is crossed."""
    n = x.size - 3
    points = (x.cells[:, 1:] - 1 + x.values[:, :3]) / n - 0.5
    row, axis = x.values[:, 3:].abs().gt(0.5).nonzero().unbind(1)
    four = around(axis, x.cells[row, 1:])
    corner = x.find(torch.nn.functional.pad(four, (1, 0)))
    whole = (corner < len(x)).all(dim=1)  # a network may forget a cell: skip that square
    corner, side = corner[whole], x.values[row, 3 + axis][whole]
    corner = torch.where(side[:, None] > 0, corner, corner.flip(1))
    faces = torch.cat([corner[:, [0, 1, 2]], corner[:, [0, 2, 3]]])
    return Mesh(points.numpy(), faces.numpy())
