"""Every new shape looks the same: they all start from the same noise."""

from shared import SIZE, PerfectMemory, noise, shapes

from flow3d.core.metrics import overlap_matrix
from flow3d.core.pictures import make_sheet, shade


def make():
    """One noise for all shapes, and then a new noise for each shape."""
    model = PerfectMemory(shapes(40, 2))
    same = model.sample(noise(1, 32, 0).expand(6, -1))
    different = model.sample(noise(6, 32, 0))
    assert overlap_matrix(same, same).min() > 0.99
    assert overlap_matrix(different, different).mean() < 0.7
    return make_sheet([
        ("the same noise every time", shade(same, SIZE)),
        ("new noise for each shape", shade(different, SIZE)),
    ])  # fmt: skip
