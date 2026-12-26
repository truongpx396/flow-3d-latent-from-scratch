# GENERATED from chapters/ch13_sparse_autoencoder/main.py: edit the chapter, not this file.
"""Library code from chapters/ch13_sparse_autoencoder. Its page explains every line."""

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from flow3d.core.settings import SettingsError
from flow3d.core.stages import register
from flow3d.data.pack import PackShapes, complete
from flow3d.models.sparse.band import BRICK, BandField
from flow3d.models.sparse.tensor import Sparse


def save_band(path: Path, band: Sparse) -> None:
    """One object in one file: the places of its bricks, and distances as small whole numbers."""
    whole = (band.values * 127).round().to(torch.int8)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"cells": band.cells[:, 1:].to(torch.int16).contiguous(), "values": whole}, str(path))


@register("shape_source", "bands")
class BandPack(PackShapes):
    """The shapes of a data pack with fine bands from `tools/packs/add_bands.py`."""

    def items(self, split: str) -> BandField:
        """The bands of one split, with photos if the pack has them."""
        rows = [r["id"] for r in self.report["shapes"] if r["kept"] and r["split"] == split]
        folder = self.folder / f"bands-{self.grid}"
        if not rows or not all((folder / f"{name}.safetensors").exists() for name in rows):
            tool = f"python tools/packs/add_bands.py {self.folder} --grid {self.grid}"
            raise SettingsError(f"{folder} does not have all shapes. Make them with: {tool}")
        cells, values, views = [], [], []
        for i, name in enumerate(rows):
            part = load_file(str(folder / f"{name}.safetensors"))
            cells.append(torch.nn.functional.pad(part["cells"].long(), (1, 0), value=i))
            values.append(part["values"])
            whole = load_file(str(self.folder / f"shapes/{name}.safetensors"))
            views.append(complete(whole).get("views"))
        band = Sparse(torch.cat(cells), torch.cat(values), self.grid // BRICK, len(rows))
        return BandField(band, {} if views[0] is None else {"views": torch.stack(views)})
