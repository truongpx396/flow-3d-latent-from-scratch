"""The hidden side is flat: with one step, the model returns the average of all possible backs."""

import torch
from shared import SIZE, PerfectMemory, noise

from flow3d.core.conventions import cell_centers
from flow3d.core.metrics import overlap_matrix
from flow3d.core.pictures import GREY, make_sheet, shade


def shapes_with_equal_fronts(count: int) -> torch.Tensor:
    """Boxes that look the same from the front (+Z). Each has a ball somewhere on its back."""
    places = cell_centers(32)
    outside = (places - torch.tensor([0, 0, 0.2])).abs() - torch.tensor([0.45, 0.45, 0.15])
    box = outside.clamp(min=0).norm(dim=-1) + outside.amax(-1).clamp(max=0)
    source = torch.Generator().manual_seed(0)
    middle = 0.5 * torch.rand(count, 2, generator=source) - 0.25
    middle = torch.cat([middle, torch.full((count, 1), -0.1)], dim=1)
    ball = (places - middle[:, None, None, None]).norm(dim=-1) - 0.2
    return torch.minimum(box, ball)


def make():
    """One photo from the front fits all these shapes. Compare one step with 25 steps."""
    real = shapes_with_equal_fronts(60)
    model, start = PerfectMemory(real), noise(6, 32, 0)
    one, many = model.sample(start, steps=1), model.sample(start)
    behind = {"turn": 215.0, "tilt": 25.0}
    size = [(grids < 0)[..., :14].sum().item() / 6 for grids in (one, many)]
    assert size[0] < 0.3 * size[1], f"one step must lose the back, not {size}"
    assert overlap_matrix(many, many).mean() < 0.98
    return make_sheet([
        ("seen from the front, all six are equal", shade(many, SIZE, turn=0, tilt=0, color=GREY)),
        ("from behind, made with 1 step", shade(one, SIZE, **behind)),
        ("from behind, made with 25 steps", shade(many, SIZE, **behind)),
    ])  # fmt: skip
