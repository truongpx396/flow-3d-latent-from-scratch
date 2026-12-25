# GENERATED from chapters/ch15_materials/main.py: edit the chapter, not this file.
"""Library code from chapters/ch15_materials. Its page explains every line."""

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from flow3d.core.settings import SettingsError
from flow3d.core.stages import register
from flow3d.data.bands import BandPack
from flow3d.models.sparse.material_autoencoder import PaintedBand, squeeze_colors


def save_paint(path: Path, paint: torch.Tensor) -> None:
    """The materials of one object (bricks, 40) as bytes, with the square roots of the colors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"paint": (squeeze_colors(paint) * 255).round().byte()}, str(path))


@register("shape_source", "painted_bands")
class PaintedPack(BandPack):
    """A data pack with fine bands and with materials on the same bricks."""

    def items(self, split: str) -> PaintedBand:
        """The bands of one split together with their paint."""
        plain = super().items(split)
        rows = [r["id"] for r in self.report["shapes"] if r["kept"] and r["split"] == split]
        files = [self.folder / f"paint-{self.grid}" / f"{name}.safetensors" for name in rows]
        if not all(file.exists() for file in files):
            tool = f"python tools/packs/add_bands.py {self.folder} --grid {self.grid}"
            raise SettingsError(f"{self.folder} needs materials: {tool} --materials")
        paint = [load_file(str(file))["paint"] for file in files]
        if [len(p) for p in paint] != plain.kept.counts().tolist():
            raise SettingsError(f"the materials in {self.folder} do not fit its bands")
        return PaintedBand(plain.kept, plain.kept.put(torch.cat(paint)), plain.extra)
