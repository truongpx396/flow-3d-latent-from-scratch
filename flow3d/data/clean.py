# GENERATED from chapters/ch03_training_data/main.py: edit the chapter, not this file.
"""Library code from chapters/ch03_training_data. Its page explains every line."""

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch

from flow3d.core.conventions import Mesh, cell_centers, normalize
from flow3d.core.metrics import mesh_is_closed
from flow3d.geometry.inside import signed_distance, winding_number
from flow3d.geometry.marching_cubes import marching_cubes
from flow3d.geometry.voxels import mesh_to_grid


def weld(mesh: Mesh, repairs: list[str]) -> Mesh:
    """Join points in the same place, then drop empty and repeated triangles."""
    size = np.ptp(mesh.vertices, axis=0).max() or 1.0
    place = np.round(mesh.vertices / size * 1e5).astype(np.int64)
    _, first, number = np.unique(place, axis=0, return_index=True, return_inverse=True)
    if len(first) < len(mesh.vertices):
        repairs.append(f"joined {len(mesh.vertices) - len(first)} loose corners")
    faces = number.reshape(-1)[mesh.faces]
    a, b, c = faces.T
    solid = faces[(a != b) & (b != c) & (c != a)]
    if len(solid) < len(faces):
        repairs.append(f"removed {len(faces) - len(solid)} triangles without area")
    _, keep = np.unique(np.sort(solid, axis=1), axis=0, return_index=True)
    if len(keep) < len(solid):
        repairs.append(f"removed {len(solid) - len(keep)} repeated triangles")
    return Mesh(mesh.vertices[first], solid[np.sort(keep)])


def agree(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which triangles to turn so that all neighbors agree, and the connected part of each."""
    owners, rows = defaultdict(list), faces.tolist()
    for f, (a, b, c) in enumerate(rows):
        for u, v in ((a, b), (b, c), (c, a)):
            owners[min(u, v), max(u, v)].append((f, u < v))
    turn, part = np.zeros(len(faces), dtype=bool), np.full(len(faces), -1)
    for start in range(len(faces)):
        if part[start] >= 0:
            continue
        part[start], todo = start, [start]
        while todo:
            f = todo.pop()
            a, b, c = rows[f]
            for u, v in ((a, b), (b, c), (c, a)):
                shared = owners[min(u, v), max(u, v)]
                for g, way in shared if len(shared) == 2 else ():
                    if part[g] < 0:
                        turn[g] = turn[f] ^ (way == (u < v))  # the same way means: disagree
                        part[g] = start
                        todo.append(g)
    return turn, part


def face_outward(mesh: Mesh, repairs: list[str]) -> Mesh:
    """Turn triangles so that all of them look outward."""
    turn, part = agree(mesh.faces)
    faces = np.where(turn[:, None], mesh.faces[:, ::-1], mesh.faces)
    for one in np.unique(part):
        chosen = part == one
        corners = mesh.vertices[faces[chosen]]
        a, b, c = np.moveaxis(corners - corners.mean(axis=(0, 1)), 1, 0)
        if np.einsum("ij,ij->", a, np.cross(b, c)) < 0:  # negative volume: it looks inward
            faces[chosen], turn[chosen] = faces[chosen][:, ::-1], ~turn[chosen]
    if turn.any():
        repairs.append(f"turned {turn.sum()} triangles outward")
    return Mesh(mesh.vertices, faces)


def fill_holes(mesh: Mesh, repairs: list[str], widest: float = 0.6) -> Mesh:
    """Close holes up to a given width with a fan of triangles around the middle."""
    edges = {(u, v) for a, b, c in mesh.faces.tolist() for u, v in ((a, b), (b, c), (c, a))}
    following = defaultdict(list)
    for u, v in sorted(edges):
        if (v, u) not in edges:
            following[v].append(u)  # the lid walks along the rim the other way
    vertices, faces, holes = list(mesh.vertices), list(mesh.faces), 0
    while following:
        rim = [next(iter(following))]
        while rim[-1] in following and rim[-1] not in rim[:-1]:
            steps = following[rim[-1]]
            rim.append(steps.pop())
            if not steps:
                del following[rim[-2]]
        start = rim.index(rim[-1])  # where the loop begins
        if start == len(rim) - 1:
            continue  # the rim ends somewhere: this is not a loop
        for u, v in zip(rim[:start], rim[1 : start + 1], strict=True):
            following[u].append(v)  # this part belongs to another hole that touches here
        rim = rim[start:]
        corners = mesh.vertices[rim[:-1]]
        if np.ptp(corners, axis=0).max() > widest:
            continue  # too large to guess
        vertices.append(corners.mean(axis=0))
        faces += [[u, v, len(vertices) - 1] for u, v in zip(rim[:-1], rim[1:], strict=True)]
        holes += 1
    if holes:
        repairs.append(f"closed {holes} hole{'s' if holes > 1 else ''}")
    return Mesh(np.array(vertices), np.array(faces))


def distance_grid(mesh: Mesh, n: int) -> torch.Tensor:
    """Signed distances like `mesh_to_grid`, but exact only near the surface, and much faster."""
    if n < 32 or n % 4:
        return mesh_to_grid(mesh, n)
    m = n // 4
    coarse = mesh_to_grid(mesh, m)[None, None]
    smooth = torch.nn.functional.interpolate(coarse, size=(n, n, n), mode="trilinear")[0, 0]
    block = torch.nn.functional.interpolate(coarse, size=(n, n, n), mode="nearest")[0, 0]
    # A cell is at most 0.87 / m away from the center of its coarse cell.
    grid = block.sign() * smooth.abs().clamp(min=0.13 / m)
    near = block.abs() <= 1 / m
    grid[near] = signed_distance(cell_centers(n)[near], mesh)
    return grid


@dataclass
class Cleaned:
    """A clean mesh, or None with the reason for the rejection."""

    mesh: Mesh | None
    repairs: list[str]
    reason: str = ""
    flags: dict = field(default_factory=dict)


def verdict(mesh: Mesh, cells: int = 24) -> tuple[str, float]:
    """Why a repaired mesh must be rejected (empty text: keep it), and its largest winding."""
    from skimage.measure import label

    wrap = winding_number(cell_centers(cells).reshape(-1, 3), mesh)
    full = wrap > 0.5
    unclear = ((wrap > 0.2) & (wrap < 0.8)).sum().item()
    if full.sum() < 8:
        return "it has almost no inside, so it is not a solid object", 0.0
    if unclear > 0.05 * full.sum():
        share = unclear / full.sum().item()
        return f"it is still open: {share:.0%} of its volume is unclear", 0.0
    piece = label(full.view(cells, cells, cells).numpy(), connectivity=1)
    sizes = np.bincount(piece[piece > 0])
    if sizes.max() < 0.9 * sizes.sum():
        return "it holds several separate objects", 0.0
    return "", wrap.max().item()


def clean(mesh: Mesh, grid: int = 64) -> Cleaned:
    """Repair a mesh and bring it to our size, or reject it with a reason."""
    if len(mesh.faces) == 0:
        return Cleaned(None, [], "the file has no triangles")
    repairs = []
    try:
        mesh = normalize(weld(mesh, repairs))[0]
    except ValueError as problem:
        return Cleaned(None, repairs, str(problem))
    if len(mesh.faces) == 0:
        return Cleaned(None, repairs, "all its triangles are empty")
    mesh = fill_holes(face_outward(mesh, repairs), repairs)
    reason, wrap = verdict(mesh)
    if reason:
        return Cleaned(None, repairs, reason)
    if not mesh_is_closed(mesh) or wrap > 1.5:
        mesh = normalize(marching_cubes(distance_grid(mesh, grid)))[0]
        repairs.append(f"built the surface again on a {grid} x {grid} x {grid} grid")
    return Cleaned(mesh, repairs, "", {"closed": mesh_is_closed(mesh), "repairs": len(repairs)})
