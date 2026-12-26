"""Shapes are swollen or torn: the guidance is too strong."""

import torch
from shared import SIZE, photo_model, photograph, shapes

from flow3d.core.metrics import overlap
from flow3d.core.pictures import GREY, make_sheet, shade


@torch.no_grad()
def make():
    """The same photos and the same noise, with a strength of 30 and of 1.5."""
    real = shapes(6, 1)
    model, photos = photo_model(), photograph(real)
    strong, right = model.shapes(photos, 5, strength=30), model.shapes(photos, 5)
    match = [overlap(made, real).mean().item() for made in (strong, right)]
    assert match[0] < match[1] - 0.1, f"too much strength must do harm, not {match}"
    return make_sheet([
        ("the photos show these shapes", shade(real, SIZE, color=GREY)),
        ("strength 30", shade(strong, SIZE)),
        ("strength 1.5", shade(right, SIZE)),
    ])  # fmt: skip
