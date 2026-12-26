"""Pale lines run over the surface: the texture is empty beside its charts."""

import numpy as np
import torch
from fine_shapes import KINDS, SIZE

from flow3d.core.pictures import make_sheet
from flow3d.core.surface import grid_to_mesh
from flow3d.geometry.bake import bake, textured_photo
from flow3d.geometry.export_glb import corner_normals
from flow3d.geometry.lighting import develop
from flow3d.geometry.render import cover
from flow3d.geometry.simplify import simplify
from flow3d.geometry.unwrap import unwrap
from flow3d.simple.toy_furniture import furniture_grids, materials, random_furniture

PIXELS, SMALLER = 512, 4  # a viewer uses a smaller copy of the texture for objects far away


def shrink(texture: torch.Tensor) -> torch.Tensor:
    """The smaller copy: each new pixel is the average of 4 x 4 old ones."""
    side = PIXELS // SMALLER
    return texture.view(side, SMALLER, side, SMALLER, 5).mean(dim=(1, 3))


def make():
    """The same objects with an empty background in the texture, and with colors in the gap."""
    rows = [[], []]
    for kind in KINDS:
        toy = random_furniture(1, 8, (kind,))
        mesh = simplify(grid_to_mesh(furniture_grids(toy, 64)[0]), 1000)
        places, _ = unwrap(mesh, PIXELS)
        good, _ = bake(mesh, places, lambda p, toy=toy: materials(toy, p[None])[0], PIXELS)
        _, row, column, _ = cover(torch.as_tensor(places, dtype=torch.float32) * PIXELS, PIXELS)
        bad = torch.ones_like(good)
        bad[row, column] = good[row, column]
        for pictures, texture in zip(rows, (bad, good), strict=True):
            photo = textured_photo(mesh, places, corner_normals(mesh), shrink(texture), size=SIZE)
            pictures.append(develop(photo).numpy())
    assert np.abs(rows[0][0].astype(int) - rows[1][0]).max() > 60, "the lines must be visible"
    names = ("white background in the texture", "the colors run into the gap")
    return make_sheet([(n, np.stack(r)) for n, r in zip(names, rows, strict=True)])
