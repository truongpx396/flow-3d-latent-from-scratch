# GENERATED from chapters/ch16_clean_mesh/main.py: edit the chapter, not this file.
"""Library code from chapters/ch16_clean_mesh. Its page explains every line."""

import heapq

import numpy as np
import torch

from flow3d.core.conventions import Mesh
from flow3d.core.device import seeded
from flow3d.core.metrics import mesh_is_closed
from flow3d.core.surface import mesh_points
from flow3d.geometry.distance import mesh_distance

LONG = 1e-4  # a small extra price for long edges


def quadrics(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """One 4 x 4 table for each corner: the sum of its planes. Large triangles count more."""
    a, b, c = np.moveaxis(points[faces], 1, 0)
    normal = np.cross(b - a, c - a)
    twice = np.linalg.norm(normal, axis=1, keepdims=True)  # twice the area
    normal = normal / np.maximum(twice, 1e-20)
    plane = np.concatenate([normal, -(normal * a).sum(1, keepdims=True)], axis=1)
    table = plane[:, :, None] * plane[:, None] * twice[:, None] / 2
    total = np.zeros((len(points), 4, 4))
    for corner in range(3):
        np.add.at(total, faces[:, corner], table)
    return total


def best_places(q: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The price and the best place for merging the points a and b, each (count, 3)."""
    size = np.trace(q[:, :3, :3], axis1=1, axis2=2)[:, None]
    soft = 1e-3 * size + 1e-12  # how strongly we pull toward the middle
    left = q[:, :3, :3] + soft[..., None] * np.eye(3)
    right = soft * (a + b) / 2 - q[:, :3, 3]
    place = np.linalg.solve(left, right[..., None])[..., 0]
    x = np.concatenate([place, np.ones((len(place), 1))], axis=1)
    price = np.einsum("ni,nij,nj->n", x, q, x)
    return price + LONG * size[:, 0] * ((a - b) ** 2).sum(1), place


def allowed(points, faces, around: list[set], a: int, b: int, place) -> bool:
    """A collapse must not tear the surface or turn a triangle over."""
    shared = around[a] & around[b]
    beside = [set(faces[list(around[v])].ravel().tolist()) for v in (a, b)]
    moved = faces[list((around[a] | around[b]) - shared)]
    if len(shared) != 2 or len(beside[0] & beside[1]) != 4 or len(moved) == 0:
        return False  # the two corners also touch somewhere else: a hole would close there
    before = points[moved]
    after = np.where(((moved == a) | (moved == b))[..., None], place, before)
    old, new = (np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) for t in (before, after))
    size = np.linalg.norm(old, axis=1) * np.linalg.norm(new, axis=1)
    return bool(((old * new).sum(1) > 0.2 * size).all())


def collapse_edges(mesh: Mesh, wanted: int) -> Mesh:
    """Remove the least important edges until only `wanted` triangles are left."""
    points, faces = mesh.vertices.astype(float), mesh.faces.copy()
    q, around, age = quadrics(points, faces), [set() for _ in points], [0] * len(points)
    for f, corners in enumerate(faces.tolist()):
        for v in corners:
            around[v].add(f)
    alive, left, heap = np.ones(len(faces), dtype=bool), len(faces), []

    def offer(pairs: np.ndarray) -> None:
        """Put these edges into the heap with their price."""
        a, b = pairs.T
        prices, places = best_places(q[a] + q[b], points[a], points[b])
        for price, (u, v), place in zip(prices.tolist(), pairs.tolist(), places, strict=True):
            heapq.heappush(heap, (price, u, v, age[u], age[v], place.tolist()))

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    offer(np.unique(np.sort(edges, axis=1), axis=0))
    while heap and left > wanted:
        _, a, b, age_a, age_b, place = heapq.heappop(heap)
        if (age[a], age[b]) != (age_a, age_b) or not allowed(points, faces, around, a, b, place):
            continue
        gone = around[a] & around[b]
        alive[list(gone)], left = False, left - len(gone)
        for v in np.unique(faces[list(gone)]).tolist():
            around[v] -= gone
        rows = list(around[b])
        faces[rows] = np.where(faces[rows] == b, a, faces[rows])
        around[a], around[b] = around[a] | around[b], set()
        points[a], q[a] = place, q[a] + q[b]
        age[a], age[b] = age[a] + 1, age[b] + 1
        near = np.unique(faces[list(around[a])])
        offer(np.stack(np.broadcast_arrays(a, near[near != a]), axis=1))
    used, faces = np.unique(faces[alive], return_inverse=True)
    return Mesh(points[used], faces.reshape(-1, 3))


def simplify(mesh: Mesh, wanted: int) -> Mesh:
    """A mesh with about `wanted` triangles. A closed mesh stays closed."""
    if len(mesh.faces) <= wanted:
        return mesh
    if len(mesh.faces) > 20 * wanted:
        try:
            from fast_simplification import simplify as fast
        except ImportError:
            return collapse_edges(mesh, wanted)  # slower, same goal
        share = 1 - 4 * wanted / len(mesh.faces)
        points, faces = fast(mesh.vertices.astype(np.float32), mesh.faces.astype(np.int32), share)
        rough = Mesh(points.astype(float), faces.astype(np.int64))
        mesh = rough if mesh_is_closed(rough) or not mesh_is_closed(mesh) else mesh
    return collapse_edges(mesh, wanted)


def to_surface(points: torch.Tensor, mesh: Mesh) -> torch.Tensor:
    """The exact distance from each point (count, 3) to a mesh."""
    vertices = torch.as_tensor(mesh.vertices, dtype=points.dtype)
    corners, out = vertices[torch.as_tensor(mesh.faces)], torch.zeros(len(points))
    low, high = corners.amin(dim=1), corners.amax(dim=1)
    room = ((points + 0.5) * 4).floor() @ torch.tensor([100.0, 10.0, 1.0])
    for number in room.unique():
        chosen = room == number
        some = points[chosen]
        reach = torch.cdist(some, vertices).amin(dim=1).max()
        near = (low <= some.amax(0) + reach) & (high >= some.amin(0) - reach)
        few = Mesh(mesh.vertices, mesh.faces[near.all(dim=1).numpy()])
        out[chosen] = mesh_distance(some, few)
    return out


def surface_gap(a: Mesh, b: Mesh, count: int = 1500) -> dict[str, float]:
    """How far two surfaces lie apart, in percent of the longest side of our cube."""
    gaps = [
        to_surface(mesh_points(one, count, seeded(0, i))[0], other)
        for i, (one, other) in enumerate(((a, b), (b, a)))
    ]
    every = 100 * torch.cat(gaps)
    return {"average": every.mean().item(), "worst": every.max().item()}
