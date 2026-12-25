# GENERATED from chapters/ch03_training_data/main.py: edit the chapter, not this file.
"""Library code from chapters/ch03_training_data. Its page explains every line."""

from pathlib import Path

import torch

from flow3d.core.settings import SettingsError
from flow3d.core.stages import GridField, ShapeSource, register
from flow3d.data.pack import clean_folder, drop_copies


@register("shape_source", "mesh_folder")
class MeshFolder(ShapeSource):
    """Shapes from a folder of mesh files. They are cleaned at the start of every run."""

    def __init__(self, settings):
        folder = Path(settings.data.folder)
        if not settings.data.folder or not folder.is_dir():
            raise SettingsError(f"data.folder is not a folder: {settings.data.folder!r}")
        self.card = folder.name
        self.rows, _, self.grids = clean_folder(folder, settings.data.grid)
        drop_copies(self.rows, self.grids)

    def items(self, split: str) -> GridField:
        """The distance grids of one split."""
        names = [r["id"] for r in self.rows if r["kept"] and r["split"] == split]
        if not names:
            raise SettingsError(f"the folder has no usable shapes in the {split} split")
        return GridField(torch.stack([self.grids[name] for name in names]))
