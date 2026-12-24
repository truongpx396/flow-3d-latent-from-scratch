"""Turns a distance grid into triangles with marching cubes, and saves them."""

from pathlib import Path

from flow3d.core.conventions import write_mesh
from flow3d.core.stages import Decoder, Field, register
from flow3d.core.surface import grid_to_mesh


@register("decoder", "simple")
class MarchingCubes(Decoder):
    """Marching cubes from scikit-image, without any cleanup."""

    def __init__(self, settings):
        self.settings = settings

    def export(self, field: Field, path: Path) -> Path:
        """Save the first shape of a field as a mesh file."""
        mesh = grid_to_mesh(field.values[0])
        if len(mesh.faces) == 0:
            raise ValueError("this shape is empty: no cell lies inside it")
        return write_mesh(path, mesh)
