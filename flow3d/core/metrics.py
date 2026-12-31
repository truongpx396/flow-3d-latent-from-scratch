"""Scores for shapes: overlap, F-score, Chamfer distance, copying and mesh health.

Shapes are distance grids (batch, n, n, n) or surface points (count, 3).
"""

import numpy as np
import torch

from flow3d.core.conventions import Mesh
from flow3d.core.device import seeded
from flow3d.core.surface import grid_to_mesh, mesh_points


def overlap_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Overlap (shared volume / joined volume) of every shape in `a` with every shape in `b`."""
    x, rows = (a < 0).flatten(1).float(), []
    for part in b.split(512):  # thousands of shapes at once would need too much memory
        y = (part < 0).flatten(1).float()
        shared = x @ y.T
        joined = x.sum(1)[:, None] + y.sum(1)[None] - shared
        rows.append(shared / joined.clamp(min=1))
    return torch.cat(rows, dim=1)


def overlap(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Overlap of each shape in `a` with the shape at the same place in `b`."""
    x, y = (a < 0).flatten(1), (b < 0).flatten(1)
    return (x & y).sum(1).float() / (x | y).sum(1).clamp(min=1)


def shrink(grid: torch.Tensor, side: int = 64) -> torch.Tensor:
    """One distance grid (n, n, n) with at most `side` cells per side."""
    step = grid.shape[-1] // side
    if step <= 1:
        return grid
    return torch.nn.functional.avg_pool3d(grid[None, None].float(), step)[0, 0]


def nearest_training_shape(
    samples: torch.Tensor, training: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The highest overlap of each sample with any training shape, and which shape that is.

    An overlap near 1 means the model may be copying.
    """
    best = overlap_matrix(samples, training).max(dim=1)
    return best.values, best.indices


def surface_points(grid: torch.Tensor, count: int, seed: int = 0) -> tuple:
    """Points spread over the surface of one distance grid, and their outward directions."""
    return mesh_points(grid_to_mesh(grid), count, seeded(seed, 11))


def _nearest(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For every point of `a`: the distance to its nearest point in `b`, and which one that is."""
    parts = [torch.cdist(part, b).min(dim=1) for part in a.split(500)]
    return torch.cat([p.values for p in parts]), torch.cat([p.indices for p in parts])


def shape_scores(
    a: torch.Tensor, b: torch.Tensor, count: int = 2000, dense: int = 20000, tolerance: float = 0.02
) -> dict[str, float]:
    """Compare two distance grids: F-score, Chamfer distance and the angle between surfaces.

    F-score: the share of points within the tolerance of the other surface, in both directions.
    Chamfer: the average distance to the other surface, added for both directions.
    Each surface is covered with `dense` points, so that `count` test points always have a close
    neighbor when the shapes agree. With few points, even two equal shapes would score badly.
    """
    (pa, na), (pb, nb) = surface_points(a, dense, 1), surface_points(b, dense, 2)
    if len(pa) == 0 or len(pb) == 0:
        return {"fscore": 0.0, "chamfer": 1.0, "normal_error_deg": 180.0}
    a_to_b, partner = _nearest(pa[:count], pb)
    b_to_a, _ = _nearest(pb[:count], pa)
    precision = (a_to_b < tolerance).float().mean().item()
    recall = (b_to_a < tolerance).float().mean().item()
    f = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    match = (na[:count] * nb[partner]).sum(-1).clamp(-1, 1)
    return {
        "fscore": f,
        "chamfer": (a_to_b.mean() + b_to_a.mean()).item(),
        "normal_error_deg": torch.rad2deg(match.arccos()).mean().item(),
    }


def pieces(grid: torch.Tensor) -> int:
    """How many separate solid pieces a distance grid holds."""
    from skimage.measure import label

    return int(label((grid < 0).cpu().numpy(), connectivity=1).max())


def mesh_is_closed(mesh: Mesh) -> bool:
    """True when every edge joins exactly two faces that agree on which side is out."""
    if len(mesh.faces) == 0:
        return False
    f = mesh.faces
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    if (edges[:, 0] == edges[:, 1]).any():
        return False
    key = edges[:, 0].astype(np.int64) * (int(f.max()) + 1) + edges[:, 1]
    back = edges[:, 1].astype(np.int64) * (int(f.max()) + 1) + edges[:, 0]
    return bool(len(np.unique(key)) == len(key) and np.isin(key, back).all())


def average_with_range(values, seed: int = 0) -> dict[str, float]:
    """The mean, and a range that would hold it 95 times out of 100.

    The range comes from drawing the same number of values again and again, with repeats.
    """
    x = torch.as_tensor(values, dtype=torch.float64).flatten()
    if len(x) == 0:
        raise ValueError("there are no values to average")
    picks = torch.randint(0, len(x), (1000, len(x)), generator=seeded(seed, 95))
    means = x[picks].mean(dim=1)
    low, high = means.quantile(0.025).item(), means.quantile(0.975).item()
    return {"mean": x.mean().item(), "low": low, "high": high}
