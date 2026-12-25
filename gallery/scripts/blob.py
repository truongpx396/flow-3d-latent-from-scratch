"""All rebuilt shapes are the same blob: the KL weight is 30,000 times too large."""

import torch
from shared import SIZE, autoencoder, shapes

from flow3d.core.metrics import overlap, overlap_matrix
from flow3d.core.pictures import GREY, make_sheet, shade
from flow3d.core.stages import GridField


@torch.no_grad()
def make():
    """Rebuild unseen shapes with a KL weight of 30, and with the usual one."""
    real = shapes(6, 1)
    failed, healthy = autoencoder(30.0), autoencoder(1e-3)
    blobs = failed.decode(failed.encode(GridField(real))).values
    rebuilt = healthy.decode(healthy.encode(GridField(real))).values
    assert overlap_matrix(blobs, blobs).min() > 0.9, "the blobs must all be alike"
    assert overlap(rebuilt, real).mean() > 0.8, "the healthy model must rebuild well"
    return make_sheet([
        ("real shapes", shade(real, SIZE, color=GREY)),
        ("rebuilt, KL weight 30", shade(blobs, SIZE)),
        ("rebuilt, KL weight 0.001", shade(rebuilt, SIZE)),
    ])  # fmt: skip
