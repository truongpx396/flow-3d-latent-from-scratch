"""Small pieces float around the shape: a few tokens of the latents are wrong."""

import torch
from shared import SIZE, autoencoder, shapes

from flow3d.core.metrics import pieces
from flow3d.core.pictures import make_sheet, shade
from flow3d.core.stages import GridField, Latent


@torch.no_grad()
def make():
    """Disturb about one token in seven, as a flow model does that is not fully trained."""
    model, real = autoencoder(1e-3), shapes(40, 1)
    real = real[(real < 0).sum((1, 2, 3)).argsort()[4:16:2]]  # slim ones show it best
    tokens = model.encode(GridField(real)).tokens
    source = torch.Generator().manual_seed(1)
    error = 3 * tokens.std((0, 1)) * torch.randn(tokens.shape, generator=source)
    chosen = torch.rand(6, 64, 1, generator=source) < 0.14
    broken = model.decode(Latent(tokens + error * chosen)).values
    clean = model.decode(Latent(tokens)).values
    count = [pieces(g) for g in broken]
    assert sum(c > 1 for c in count) >= 4, f"most shapes must have crumbs, not {count}"
    return make_sheet([
        ("a few wrong tokens in each latent", shade(broken, SIZE)),
        ("right latents", shade(clean, SIZE)),
    ])  # fmt: skip
