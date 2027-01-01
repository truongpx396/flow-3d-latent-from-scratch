"""Training data on disk, so that a graphics card does not wait while the processor makes it.

`flow3d milestone m3 --prepare-only` writes it. Later runs in the same folder find it by themselves.
"""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors import SafetensorError
from safetensors.torch import load_file

from flow3d.core.settings import Settings
from flow3d.core.stages import GridField
from flow3d.train.precompute import remember

CODE = Path(__file__).resolve().parents[1]
# Simple formulas are faster than reading a large file, and data packs are files already.
SLOW_SOURCES = ("toy_furniture", "painted_furniture")


def worth_saving(settings: Settings) -> bool:
    """Does making this data take long enough?"""
    return settings.data.source in SLOW_SOURCES


def key_of(settings: Settings) -> str:
    """A short text that changes with everything that the data depends on, also our code."""
    facts = {
        "data": asdict(settings.data),
        "condition": asdict(settings.condition),
        "generator": settings.generator.name,
        "seed": settings.run.seed,
    }
    mixed = hashlib.sha256(json.dumps(facts, sort_keys=True).encode())
    for file in sorted(CODE.rglob("*.py")):
        mixed.update(file.read_bytes())
    return mixed.hexdigest()[:16]


class Prepared:
    """The folder `prepared` beside the runs, for one group of settings."""

    def __init__(self, runs: Path, settings: Settings):
        self.settings, self.key = settings, key_of(settings)
        self.folder = Path(runs) / "prepared" / self.key

    def _read(self, name: str) -> dict[str, torch.Tensor] | None:
        path = self.folder / f"{name}.safetensors"
        if not path.exists():
            return None
        try:
            return load_file(path)
        except (SafetensorError, OSError):  # such as a file that Google Drive has not finished
            print(f"  {path} cannot be read, so this data is made again")
            return None

    def shapes(self, split: str) -> GridField | None:
        """The shapes of a split, or None when nobody has prepared them."""
        found = self._read(f"{split}-shapes")
        if found is None:
            return None
        kind = GridField
        if self.settings.data.source == "painted_furniture":
            from flow3d.data.painted import PaintedGrid as kind  # built in chapter 15
        return kind(found.pop("values"), {k.removeprefix("extra."): v for k, v in found.items()})

    def photos(self, split: str) -> torch.Tensor | None:
        """What the generator looks at, or None when nobody has prepared it."""
        found = self._read(f"{split}-photos")
        return None if found is None else found["photos"]

    def save(self, split: str, shapes: GridField, photos: torch.Tensor | None) -> None:
        """Write both files, unless they are there already."""
        extra = {f"extra.{name}": x for name, x in shapes.extra.items()}
        parts = {"shapes": {"values": shapes.values, **extra}}
        if photos is not None:
            parts["photos"] = {"photos": photos.cpu()}
        for name, tensors in parts.items():
            path = self.folder / f"{split}-{name}.safetensors"
            if self._read(path.stem) is None:
                path.unlink(missing_ok=True)  # a damaged file
            remember(path, self.key, lambda t=tensors: t)
