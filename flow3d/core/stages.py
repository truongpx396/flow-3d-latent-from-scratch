"""The five pipeline stages, and the two kinds of data they pass to each other.

    ShapeSource -> Autoencoder -> Generator -> Decoder -> Reporter

A settings file picks each stage by name. A better stage registers a new name, so swapping one
needs no code change in the others. Stages never import each other. They share only `Latent`
and `Field`.
"""

import difflib
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.core.settings import SettingsError

KINDS = ("shape_source", "autoencoder", "generator", "decoder", "reporter")

_REGISTRY: dict[tuple[str, str], type] = {}


# ---------------------------------------------------------------------------------- shared data


@dataclass
class Latent:
    """A batch of compressed shapes.

    tokens: (batch, count, channels). `mean` and `std` undo the scaling: raw = tokens * std + mean.
    coords: optional cell of each token. mask: optional, True for real tokens, False for padding.
    """

    tokens: torch.Tensor
    coords: torch.Tensor | None = None
    mask: torch.Tensor | None = None
    mean: torch.Tensor | None = None
    std: torch.Tensor | None = None

    def raw(self) -> torch.Tensor:
        """Tokens in the autoencoder's own scale."""
        if self.mean is None or self.std is None:
            return self.tokens
        return self.tokens * self.std + self.mean

    def with_tokens(self, tokens: torch.Tensor) -> "Latent":
        """The same latent with new token values."""
        return replace(self, tokens=tokens)

    def __getitem__(self, index) -> "Latent":
        """Some shapes of the batch, with their cells and masks. The scale stays the same."""
        rows = {n: getattr(self, n) for n in ("tokens", "coords", "mask")}
        return replace(self, **{n: v if v is None else v[index] for n, v in rows.items()})

    def to(self, device) -> "Latent":
        """The same latent on another device."""
        every = {n: getattr(self, n) for n in self.__annotations__}
        return Latent(**{n: v if v is None else v.to(device) for n, v in every.items()})

    def __len__(self) -> int:
        return len(self.tokens)


class Field:
    """A batch of shapes that can be asked for the distance at any point."""

    grid_size: int

    def distance(self, points: torch.Tensor) -> torch.Tensor:
        """Signed distance at points (batch, count, 3), shape (batch, count)."""
        raise NotImplementedError

    def materials(self, points: torch.Tensor) -> torch.Tensor | None:
        """Color, roughness and metalness (batch, count, 5), or None when there are none."""
        return None

    def small(self, side: int = 64, device=None) -> torch.Tensor:
        """Grids with at most `side` cells per side, for comparing many shapes with each other.

        Thousands of full grids would not fit into the memory. `device` may do the work.
        """
        if self.grid_size <= side:
            return self.values
        step = self.grid_size // side
        parts = [self[i : i + 4].values[:, None].float() for i in range(0, len(self), 4)]
        return torch.cat([F.avg_pool3d(p.to(device), step)[:, 0].cpu() for p in parts])

    def memory(self) -> int:
        """How many bytes the shapes need."""
        return self.values.numel() * 4

    def __len__(self) -> int:
        raise NotImplementedError


class GridField(Field):
    """Distances stored on a regular grid, shape (batch, n, n, n), indexed [x, y, z].

    `extra` holds more facts about each shape, such as "surface_points" or "views". Every tensor
    in it has one row for each shape. Most stages do not need them.
    """

    def __init__(self, values: torch.Tensor, extra: dict[str, torch.Tensor] | None = None):
        if values.ndim != 4 or len(set(values.shape[1:])) != 1:
            raise ValueError(f"expected (batch, n, n, n), got {tuple(values.shape)}")
        self.values, self.extra = values, extra or {}
        self.grid_size = values.shape[-1]

    def distance(self, points: torch.Tensor) -> torch.Tensor:
        """Blend the eight nearest cell centers. Outside the centers, the edge value is used."""
        # grid_sample wants (z, y, x) order and positions in [-1, 1].
        where = (points.flip(-1) * 2)[:, :, None, None]
        out = F.grid_sample(self.values[:, None], where, align_corners=False, padding_mode="border")
        return out[:, 0, :, 0, 0]

    def __getitem__(self, index) -> "GridField":
        index = slice(index, index + 1 or None) if isinstance(index, int) else index
        return type(self)(self.values[index], {n: v[index] for n, v in self.extra.items()})

    def to(self, device) -> "GridField":
        """The same shapes on another device."""
        extra = {n: v.to(device) for n, v in self.extra.items()}
        return type(self)(self.values.to(device), extra)

    def __len__(self) -> int:
        return len(self.values)


# ---------------------------------------------------------------------------------- interfaces


class ShapeSource:
    """Where training shapes come from."""

    card = "unknown"  # id of the dataset card

    def items(self, split: str) -> GridField:
        """All shapes of a split ("train" or "test") as one batch of distance grids."""
        raise NotImplementedError

    def meshes(self, split: str) -> list:
        """The same shapes as triangles, for sources that can make pictures of them."""
        raise SettingsError(f"the shape source {type(self).__name__} cannot make photos")


def kinds_of(source: ShapeSource, split: str) -> list[str]:
    """What each shape of a split is, such as "chair". Empty when the source does not know."""
    if hasattr(source, "objects"):  # toys know what they are
        return source.objects(split).names()
    rows = getattr(source, "report", {}).get("shapes", [])
    kinds = [r.get("group") for r in rows if r["kept"] and r["split"] == split]
    return kinds if all(isinstance(kind, str) for kind in kinds) else []


class Autoencoder(nn.Module):
    """Squeezes shapes into latents and rebuilds them."""

    trainable = True

    def encode(self, shape: GridField) -> Latent:
        """Shapes to latents."""
        raise NotImplementedError

    def decode(self, latent: Latent) -> Field:
        """Latents back to shapes."""
        raise NotImplementedError

    def loss(self, shape: GridField) -> torch.Tensor:
        """One number to make smaller during training."""
        raise NotImplementedError


class Generator(nn.Module):
    """Makes new latents from noise."""

    progress = 1.0  # how much of the training is done, from 0 to 1. The pipeline sets it.
    middle: torch.Tensor | None = None  # the rough structure of the last samples, if there is one
    scale: tuple[torch.Tensor, torch.Tensor] | None = None  # mean and spread it was trained with
    frozen_bytes = 0  # memory for weights that it uses, but does not train

    def parts(self) -> list[tuple[str, nn.Module, Callable]]:
        """The models to train, one after another: a stage name, a model and its loss.

        Most generators have one. The loss gets (model, latent, condition).
        """
        return [("generator", self, lambda model, latent, seen: model.loss(latent, seen))]

    def prepare(self, latent: Latent, photos: torch.Tensor | None, folder: Path) -> None:
        """Called once before the training, with all training latents. Most need nothing."""

    def photos(self, source, shapes, split: str, settings, device) -> torch.Tensor:
        """What it looks at, for the photos of all shapes: (shapes, photos of each, ...)."""
        from flow3d.models.image_guidance import conditions  # built in chapter 11

        return conditions(source, shapes, split, settings, device)

    def photo_from_file(self, path: Path, settings, device) -> torch.Tensor:
        """The same for one photo of your own."""
        from flow3d.models.image_guidance import condition_from_file

        return condition_from_file(path, settings, device)

    def preparation_seconds(self, some: Latent, photo: torch.Tensor | None) -> float:
        """How long `prepare` will take, measured with one batch."""
        return 0.0

    def loss(self, latent: Latent, condition: torch.Tensor | None = None) -> torch.Tensor:
        """One number to make smaller during training."""
        raise NotImplementedError

    def sample(self, condition: torch.Tensor | None, seed: int, count: int = 1) -> Latent:
        """New latents. The same seed gives the same result."""
        raise NotImplementedError


class Decoder:
    """Writes a shape to a file.

    Most decoders only follow rules. One with `trainable = True` is also an `nn.Module`. It has
    `pictures(shapes)`, made once from the training shapes, and `loss(latent, shapes, pictures)`.
    """

    trainable = False
    suffix = ".glb"  # the kind of file it writes

    def export(self, field: Field, path: Path) -> Path:
        """Save the first shape of a field. Returns the path."""
        raise NotImplementedError


class Reporter:
    """Judges a finished run."""

    def report(self, run) -> dict:
        """Write report.json and an image sheet into the run folder. Returns the report."""
        raise NotImplementedError


# ---------------------------------------------------------------------------------- registry


def register(kind: str, name: str):
    """Class decorator: make a stage available to settings files under a name."""
    if kind not in KINDS:
        raise ValueError(f"unknown stage kind {kind!r}: choose one of {', '.join(KINDS)}")

    def add(cls: type) -> type:
        old = _REGISTRY.get((kind, name))
        if old is not None and old.__qualname__ != cls.__qualname__:
            raise ValueError(f"{kind} {name!r} is already registered by {old.__module__}")
        _REGISTRY[(kind, name)] = cls
        return cls

    return add


def names(kind: str) -> list[str]:
    """Registered names of one kind."""
    load_all()
    return sorted(n for k, n in _REGISTRY if k == kind)


def find(kind: str, name: str) -> type:
    """The class registered under a name, or an error that says what to do."""
    load_all()
    if (kind, name) in _REGISTRY:
        return _REGISTRY[(kind, name)]
    known = names(kind)
    close = difflib.get_close_matches(name, known, n=1)
    hint = f" Did you mean {close[0]!r}?" if close else ""
    raise SettingsError(f"unknown {kind} {name!r}.{hint} Available: {', '.join(known)}")


def build(kind: str, name: str, settings) -> object:
    """Create a stage. Every stage takes the whole settings object as its only argument."""
    return find(kind, name)(settings)


def load_all() -> None:
    """Import every module that registers a stage."""
    import importlib

    import flow3d

    root = Path(flow3d.__file__).parent
    for package in ("simple", "data", "models", "geometry", "distill", "finetune", "eval"):
        for file in sorted((root / package).rglob("*.py")):
            if file.stem != "__init__":
                importlib.import_module(
                    ".".join(("flow3d", *file.relative_to(root).with_suffix("").parts))
                )
