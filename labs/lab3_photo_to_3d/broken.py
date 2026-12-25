"""Turns photos into tokens for a photo-guided generator. One thing in this file is wrong."""

import torch
import torch.nn.functional as F


def look(photos: torch.Tensor) -> torch.Tensor:
    """What a photo shows: 64 tokens, one for each part of 4 x 4 pixels, with 16 numbers each.

    photos: (count, 3, 32, 32), bytes.
    """
    grey = photos.float().mean(dim=1, keepdim=True) / 255
    return F.unfold(grey, kernel_size=4, stride=4).transpose(1, 2)


def scale_of(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The mean and the spread of every number, over a group of photos."""
    mean, spread = tokens.mean(dim=0), tokens.std(dim=0, correction=0)
    return mean, spread.clamp(min=0.05)


class PhotoReader:
    """Photos to tokens with mean 0 and spread 1. A network learns best from such numbers."""

    def __init__(self, train_photos: torch.Tensor):
        self.mean, self.spread = scale_of(look(train_photos))

    def read(self, photos: torch.Tensor) -> torch.Tensor:
        """Tokens of one photo or of many, (count, 64, 16)."""
        tokens = look(photos)
        mean, spread = scale_of(tokens)
        return (tokens - mean) / spread
