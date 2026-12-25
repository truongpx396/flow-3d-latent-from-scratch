"""The hand-worked example, and what the first generator promises."""

import torch

from flow3d.core.settings import from_dict
from flow3d.core.stages import build


def test_hand_worked_grid():
    """A 2 x 2 x 2 shape, half mixed with noise, as worked out in the lesson."""
    clean = torch.tensor([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0])
    noise = torch.tensor([1.0, -1.0, 0.0, 2.0, 1.0, -1.0, 0.0, -2.0])
    mixed = 0.5 * noise + 0.5 * clean
    assert mixed.tolist() == [0.0, -1.0, -0.5, 0.5, 1.0, 0.0, 0.5, -0.5]
    guess = torch.where(torch.arange(8) < 4, mixed[:4].mean(), mixed[4:].mean())
    assert guess.tolist() == [-0.25] * 4 + [0.25] * 4
    assert torch.equal(guess < 0, clean < 0), "the averaged guess finds the right cells"


def test_shapes_and_seed():
    s = from_dict({"run": {"seed": 0}, "generator": {"width": 48, "layers": 1, "heads": 4}})
    coder, maker = build("autoencoder", "simple", s), build("generator", "simple", s)
    with torch.no_grad():
        for p in maker.parameters():
            p += 0.02 * torch.randn_like(p)
    grids = [coder.decode(maker.sample(None, seed, 3)).values for seed in (1, 1, 2)]
    assert grids[0].shape == (3, 32, 32, 32)
    assert torch.equal(grids[0], grids[1]) and not torch.equal(grids[0], grids[2])
