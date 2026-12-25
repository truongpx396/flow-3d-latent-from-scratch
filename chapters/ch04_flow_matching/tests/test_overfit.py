"""A small network can learn one tiny set of points, so the training code works."""

import torch
import torch.nn as nn

from flow3d.flow.paths import flow_loss
from flow3d.flow.sampler import heun


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.out = nn.Linear(64, 2)

    def forward(self, x, t, condition=None):
        return self.out(self.body(torch.cat([x, t[:, None]], dim=-1)))


def test_two_points():
    torch.manual_seed(0)
    points = torch.tensor([[1.5, 1.0], [-1.5, 0.5]])
    model, batch = Net(), points.repeat(128, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    for _ in range(600):
        loss = flow_loss(model, batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    made = heun(model, torch.randn(200, 2), steps=30)
    gap = torch.cdist(made, points).min(dim=1)
    assert (gap.values < 0.3).float().mean() > 0.9
    assert 0.3 < (gap.indices == 0).float().mean() < 0.7, "both points are reached equally often"
