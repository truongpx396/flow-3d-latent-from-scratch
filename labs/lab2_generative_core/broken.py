"""Joins the two trained parts of milestone M2. One thing in this file is wrong."""

import torch

from flow3d.core.stages import GridField, Latent


def shrink(autoencoder, shapes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Squeeze the training shapes, and scale every channel. Also returns the scale."""
    tokens = torch.cat([autoencoder.encode(GridField(part)).tokens for part in shapes.split(100)])
    mean, std = tokens.mean((0, 1)), tokens.std((0, 1))
    return (tokens - mean) / std, mean, std


def unscale(tokens: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Bring tokens back to the scale that the decoder knows."""
    return tokens * std + mean


def make_shapes(autoencoder, flow, mean: torch.Tensor, std: torch.Tensor, count: int):
    """New shapes: from noise to tokens, back to the old scale, and through the decoder."""
    tokens = flow.sample(None, seed=0, count=count).tokens
    raw = unscale(tokens, std, mean)
    return autoencoder.decode(Latent(raw)).values
