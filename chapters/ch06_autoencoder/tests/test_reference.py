"""The squeeze by hand, the KL term against PyTorch, and the autoencoder as a pipeline stage."""

import pytest
import torch
import torch.nn.functional as F

from flow3d.core.settings import SettingsError, from_dict
from flow3d.core.stages import GridField, Latent, build
from flow3d.models import dense_autoencoder
from flow3d.models.dense_autoencoder import channel_scale, pull_to_center
from flow3d.simple.shapes import distance_grids, random_shapes


def settings(**autoencoder):
    chosen = {"name": "dense", "latent_channels": 8, "width": 32} | autoencoder
    return from_dict({"run": {"seed": 0}, "autoencoder": chosen})


def test_hand_worked_squeeze():
    """Four numbers become one. A row that follows the pattern 1, 2, 2, 1 comes back exactly."""
    pattern = torch.tensor([1.0, 2, 2, 1])
    for row, code, back in (([3, 6, 6, 3], 3.0, [3, 6, 6, 3]), ([3, 6, 5, 3], 2.8, None)):
        z = (torch.tensor(row).float() @ pattern) / 10
        assert z.item() == pytest.approx(code)
        assert torch.allclose(z * pattern, torch.tensor(back or [2.8, 5.6, 5.6, 2.8]).float())


def test_pull_to_center_by_hand_and_against_pytorch():
    """Mean 1 and spread 1 cost 0.5. The formula agrees with torch.distributions."""
    assert pull_to_center(torch.ones(1), torch.zeros(1)).item() == pytest.approx(0.5)
    mean, log_var = torch.randn(2, 100)
    code = torch.distributions.Normal(mean, (log_var / 2).exp())
    bell = torch.distributions.Normal(torch.zeros(100), torch.ones(100))
    right = torch.distributions.kl_divergence(code, bell).mean()
    assert torch.allclose(pull_to_center(mean, log_var), right, atol=1e-5)


def test_shapes_and_registration():
    model = build("autoencoder", "dense", settings())
    shape = GridField(distance_grids(random_shapes(3, 0), 32))
    latent = model.encode(shape)
    assert latent.tokens.shape == (3, 64, 8)
    assert model.decode(latent).values.shape == (3, 32, 32, 32)
    assert torch.equal(latent.tokens, model.encode(shape).tokens), "encoding must not be random"


def test_token_order_matches_the_grid_positions(monkeypatch):
    """Token 1 is the next cube along z, so its place agrees with flow3d.nn.positions."""
    # Without the exchange between neighbors, each token depends on its own cube only.
    monkeypatch.setattr(dense_autoencoder.Refine, "forward", lambda self, x: x)
    model = build("autoencoder", "dense", settings())
    torch.manual_seed(0)
    a = torch.rand(1, 32, 32, 32) * 0.1
    b = a.clone()
    b[0, 2:6, 2:6, 26:30] += 0.1  # inside the cube x=0, y=0, z=3
    change = (model.encode(GridField(a)).tokens - model.encode(GridField(b)).tokens).abs().sum(-1)
    assert torch.nonzero(change[0]).tolist() == [[3]]


def test_latent_scale_returns_the_input():
    tokens = torch.randn(50, 64, 8) * torch.arange(1, 9) + 3
    mean, std = channel_scale(tokens)
    scaled = (tokens - mean) / std
    assert scaled.mean((0, 1)).abs().max() < 1e-4
    assert torch.allclose(scaled.std((0, 1)), torch.ones(8), atol=1e-4)
    assert torch.allclose(Latent(scaled, mean=mean, std=std).raw(), tokens, atol=1e-4)


def test_wrong_sizes_are_explained():
    with pytest.raises(SettingsError, match="latent_tokens"):
        build("autoencoder", "dense", settings(latent_tokens=100))


def test_overfits_one_shape():
    torch.manual_seed(0)
    model = build("autoencoder", "dense", settings())
    shape = GridField(distance_grids(random_shapes(1, 3), 32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(80):
        loss = model.loss(shape)
        first = loss.item() if first is None else first
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.3 * first
    back = model.decode(model.encode(shape)).values
    assert F.l1_loss(back.clamp(-0.125, 0.125), shape.values.clamp(-0.125, 0.125)) < 0.02
