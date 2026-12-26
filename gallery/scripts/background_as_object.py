"""Slabs and walls instead of the object: nobody has removed the background of the photo."""

import torch
from shared import SIZE, photo_model, photograph, shapes

from flow3d.core.metrics import overlap
from flow3d.core.pictures import BACKGROUND, make_sheet, shade


def in_a_room(photos: torch.Tensor) -> torch.Tensor:
    """Put a dark wall and a floor behind the objects."""
    room = torch.full((32, 32, 3), 90, dtype=torch.uint8)
    room[21:] = torch.tensor([150, 120, 90], dtype=torch.uint8)
    empty = (photos == torch.tensor(BACKGROUND, dtype=torch.uint8)).all(-1, keepdim=True)
    return torch.where(empty, room, photos)


@torch.no_grad()
def make():
    """The same objects, once in a room and once cut out."""
    real = shapes(6, 1)
    model, photos = photo_model(), photograph(real)
    room = in_a_room(photos)
    wrong, right = model.shapes(room, 5), model.shapes(photos, 5)
    match = [overlap(made, real).mean().item() for made in (wrong, right)]
    assert match[0] < match[1] - 0.15, f"the background must do harm, not {match}"
    big = torch.nn.functional.interpolate(room.permute(0, 3, 1, 2).float(), (SIZE, SIZE))
    return make_sheet([
        ("photos with a wall and a floor", big.permute(0, 2, 3, 1).byte().numpy()),
        ("made from these photos", shade(wrong, SIZE)),
        ("made from photos without background", shade(right, SIZE)),
    ])  # fmt: skip
