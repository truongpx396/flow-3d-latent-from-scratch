"""The five pipeline stages, and the two kinds of data they pass to each other.

    ShapeSource -> Autoencoder -> Generator -> Decoder -> Reporter

A settings file picks each stage by name. A better stage registers a new name, so swapping one
needs no code change in the others. Stages never import each other. They share only `Latent`
and `Field`.
"""

import difflib
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.core.settings import SettingsError

KINDS = ("shape_source", "autoencoder", "generator", "decoder", "reporter")

# Names that arrive in later chapters, so an early choice gives a helpful message.
COMING = {
    ("shape_source", "toy_furniture"): 8,
    ("shape_source", "mesh_folder"): 3,
    ("shape_source", "pack"): 3,
    ("autoencoder", "dense"): 6,
    ("autoencoder", "vecset"): 9,
    ("autoencoder", "sparse"): 13,
    ("autoencoder", "materials"): 15,
    ("generator", "dense_flow"): 7,
    ("generator", "vecset_flow"): 10,
    ("generator", "two_stage"): 14,
    ("generator", "few_step"): 19,
    ("decoder", "clean_mesh"): 16,
    ("decoder", "splats"): 17,
    ("reporter", "full"): 18,
}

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

    def __len__(self) -> int:
        raise NotImplementedError


class GridField(Field):
    """Distances stored on a regular grid, shape (batch, n, n, n), indexed [x, y, z]."""

    def __init__(self, values: torch.Tensor):
        if values.ndim != 4 or len(set(values.shape[1:])) != 1:
            raise ValueError(f"expected (batch, n, n, n), got {tuple(values.shape)}")
        self.values = values
        self.grid_size = values.shape[-1]

    def distance(self, points: torch.Tensor) -> torch.Tensor:
        """Blend the eight nearest cell centers. Outside the centers, the edge value is used."""
        # grid_sample wants (z, y, x) order and positions in [-1, 1].
        where = (points.flip(-1) * 2)[:, :, None, None]
        out = F.grid_sample(self.values[:, None], where, align_corners=False, padding_mode="border")
        return out[:, 0, :, 0, 0]

    def __getitem__(self, index) -> "GridField":
        chosen = self.values[index]
        return GridField(chosen if chosen.ndim == 4 else chosen[None])

    def __len__(self) -> int:
        return len(self.values)


# ---------------------------------------------------------------------------------- interfaces


class ShapeSource:
    """Where training shapes come from."""

    card = "unknown"  # id of the dataset card

    def items(self, split: str) -> GridField:
        """All shapes of a split ("train" or "test") as one batch of distance grids."""
        raise NotImplementedError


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

    def loss(self, latent: Latent, condition: torch.Tensor | None = None) -> torch.Tensor:
        """One number to make smaller during training."""
        raise NotImplementedError

    def sample(self, condition: torch.Tensor | None, seed: int, count: int = 1) -> Latent:
        """New latents. The same seed gives the same result."""
        raise NotImplementedError


class Decoder:
    """Writes a shape to a file."""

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
    if (kind, name) in COMING:
        raise SettingsError(f"{kind} {name!r} is built in chapter {COMING[(kind, name)]:02d}")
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
    import pkgutil

    import flow3d

    for package in ("simple", "data", "models", "geometry", "distill", "eval"):
        folder = Path(flow3d.__file__).parent / package
        for info in pkgutil.walk_packages([str(folder)], prefix=f"flow3d.{package}."):
            importlib.import_module(info.name)
