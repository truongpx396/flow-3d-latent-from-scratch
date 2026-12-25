"""New shapes are copies of training shapes: the model knows its few training shapes by heart."""

from shared import SIZE, PerfectMemory, noise, shapes

from flow3d.core.metrics import nearest_training_shape
from flow3d.core.pictures import GREY, make_sheet, shade


def make():
    """New shapes above, and the nearest training shape below each of them."""
    train = shapes(8, 1)
    new = PerfectMemory(train).sample(noise(6, 32, 1))
    close, which = nearest_training_shape(new, train)
    assert close.min() > 0.98, "every new shape must be a copy"
    return make_sheet([
        ("new shapes", shade(new, SIZE)),
        ("nearest training shapes", shade(train[which], SIZE, color=GREY)),
    ])  # fmt: skip
