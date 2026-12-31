# GENERATED from chapters/ch21_fine_tuning/main.py: edit the chapter, not this file.
"""Library code from chapters/ch21_fine_tuning. Its page explains every line."""

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from flow3d.core.conventions import read_mesh
from flow3d.core.device import seeded
from flow3d.core.metrics import overlap_matrix
from flow3d.core.stages import GridField
from flow3d.geometry.points import sample_surface
from flow3d.geometry.render import render


def storable(run, shapes: GridField) -> torch.Tensor:
    """How well the frozen autoencoder rebuilds each shape: overlap from 0 to 1."""
    rebuilt = run.rebuild(shapes).values
    return overlap_matrix(rebuilt, shapes.values.cpu()).diag()


def nearest(shapes: torch.Tensor, others: torch.Tensor) -> float:
    """The overlap of each shape with the most similar other shape, on average."""
    return overlap_matrix(shapes, others).amax(dim=1).mean().item()


def copying_sign(made: torch.Tensor, training: torch.Tensor, unseen: torch.Tensor) -> float:
    """Above 0: new shapes are closer to the training shapes than real unseen objects are."""
    return nearest(made, training) - nearest(unseen, training)


def add_photos_and_points(pack: Path, count: int = 4, size: int = 224) -> int:
    """Photos from the front in random colors, and many surface points, for each object."""
    files = sorted((pack / "shapes").glob("*.safetensors"))
    for number, file in enumerate(files):
        mesh, random = read_mesh(pack / "clean" / f"{file.stem}.glb"), seeded(number, 21)
        views = []
        for turn, tilt, *color in torch.rand(count, 5, generator=random).tolist():
            paint = tuple(int(60 + 180 * c) for c in color)
            drawn = render(mesh, size, turn=120 * turn - 60, tilt=30 * tilt, color=paint)
            mask = drawn["mask"][..., None].float()
            views.append((torch.cat([drawn["color"], mask], dim=-1) * 255).round().byte())
        points, normals = sample_surface(mesh, 16384, random)
        new = {"views": torch.stack(views), "surface_points": points, "surface_normals": normals}
        save_file(load_file(file) | new, str(file))
    return len(files)
