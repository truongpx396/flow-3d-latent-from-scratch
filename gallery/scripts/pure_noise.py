"""New shapes are pure noise: the sampler follows the arrows in the wrong direction."""

from shared import SIZE, PerfectMemory, noise, shapes

from flow3d.core.metrics import nearest_training_shape, pieces
from flow3d.core.pictures import make_sheet, shade


def make():
    """The same noise and the same arrows, followed backward and forward."""
    real = shapes(8, 1, 16)
    model, start = PerfectMemory(real), noise(6, 16, 1)
    wrong, right = model.sample(start, direction=-1), model.sample(start)
    assert min(pieces(g) for g in wrong) > 20, "the wrong direction must leave only crumbs"
    assert nearest_training_shape(right, real)[0].min() > 0.95
    return make_sheet([
        ("velocity = noise - data", shade(wrong, SIZE)),
        ("velocity = data - noise", shade(right, SIZE)),
    ])  # fmt: skip
