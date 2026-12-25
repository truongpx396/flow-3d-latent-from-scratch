"""Every photo gives a random good shape: the photo tokens never reach the model."""

import torch
from shared import SIZE, photo_model, photograph, shapes

from flow3d.core.metrics import overlap
from flow3d.core.pictures import GREY, make_sheet, shade


@torch.no_grad()
def make():
    """Ask with a strength of 0, which has the same effect as a photo that gets lost."""
    real = shapes(6, 1)
    model, photos = photo_model(), photograph(real)
    lost, seen = model.shapes(photos, 5, strength=0), model.shapes(photos, 5)
    match = [overlap(made, real).mean().item() for made in (lost, seen)]
    assert match[0] < match[1] - 0.15, f"the photo must make a difference, not {match}"
    return make_sheet([
        ("the photos show these shapes", shade(real, SIZE, color=GREY)),
        ("the photos get lost on their way", shade(lost, SIZE)),
        ("the photos arrive", shade(seen, SIZE)),
    ])  # fmt: skip
