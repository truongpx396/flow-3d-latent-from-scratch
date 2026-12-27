"""Squeezes the shapes once, saves them, and goes on after a break. One thing is wrong."""

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from flow3d.core.stages import GridField


def first_start(autoencoder, shapes: torch.Tensor, path: Path) -> dict[str, torch.Tensor]:
    """Squeeze all shapes, save the result, and return what the training needs."""
    tokens = torch.cat([autoencoder.encode(GridField(part)).tokens for part in shapes.split(100)])
    mean, std = tokens.mean((0, 1)), tokens.std((0, 1))
    save_file({"tokens": tokens, "mean": mean, "std": std}, path)
    return {"tokens": (tokens - mean) / std, "mean": mean, "std": std}


def go_on(path: Path) -> dict[str, torch.Tensor]:
    """After a break: read the file, so that nothing must be squeezed a second time."""
    saved = load_file(path)
    tokens, mean, std = saved["tokens"], saved["mean"], saved["std"]
    return {"tokens": tokens, "mean": mean, "std": std}
