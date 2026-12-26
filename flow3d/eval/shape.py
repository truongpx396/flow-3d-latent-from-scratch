# GENERATED from chapters/ch18_evaluation/main.py: edit the chapter, not this file.
"""Library code from chapters/ch18_evaluation. Its page explains every line."""

import torch

from flow3d.core.conventions import Mesh
from flow3d.core.device import seeded
from flow3d.core.surface import mesh_points


def nearest(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For every point of `a`: how far its nearest point in `b` is, and which one that is."""
    parts = [torch.cdist(part, b).min(dim=1) for part in a.split(500)]
    return torch.cat([p.values for p in parts]), torch.cat([p.indices for p in parts])


def f_score(from_true: torch.Tensor, from_new: torch.Tensor, close: float) -> float:
    """Join both shares of points that have a close partner."""
    r = (from_true <= close).float().mean().item()
    p = (from_new <= close).float().mean().item()
    return 2 * r * p / (r + p) if r + p else 0.0


def shape_error(true: Mesh, new: Mesh, count: int = 2000, dense: int = 20_000) -> dict[str, float]:
    """Compare two meshes. Test `count` points of each with `dense` points of the other."""
    names = ("fscore_1pct", "fscore_2pct", "fscore_5pct")
    (p, n), (q, m) = (mesh_points(x, dense, seeded(0, i)) for i, x in enumerate((true, new)))
    if len(p) == 0 or len(q) == 0:  # nothing there: the worst possible scores
        return dict.fromkeys(names, 0.0) | {"chamfer": 1.0, "worst": 1.0, "normal_error_deg": 180.0}
    from_true, partner = nearest(p[:count], q)
    from_new, _ = nearest(q[:count], p)
    turn = (n[:count] * m[partner]).sum(-1).clamp(-1, 1).arccos()
    limits = zip(names, (0.01, 0.02, 0.05), strict=True)
    scores = {name: f_score(from_true, from_new, close) for name, close in limits}
    return scores | {
        "chamfer": (from_true.mean() + from_new.mean()).item(),
        "worst": max(from_true.max(), from_new.max()).item(),
        "normal_error_deg": torch.rad2deg(turn).mean().item(),
    }
