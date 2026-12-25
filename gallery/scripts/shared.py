"""Models that several gallery pictures share. A trained one is trained once per program."""

from functools import cache

import torch

import flow3d.models.dense_autoencoder  # noqa: F401  (makes the name "dense" known)
from flow3d.core.settings import from_dict
from flow3d.core.stages import GridField, build
from flow3d.simple.shapes import distance_grids, random_shapes

SIZE = 110  # pixels per shape


@torch.enable_grad()  # also when the caller has switched them off
def train(model: torch.nn.Module, loss, steps: int, peak: float) -> None:
    """A short training with a falling learning rate."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak)
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = peak * min(1, (step + 1) / 20) * (1 - 0.95 * step / steps)
        value = loss()
        optimizer.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()


@cache
def shapes(count: int, seed: int, cells: int = 32) -> torch.Tensor:
    """Distance grids of random formula shapes."""
    return distance_grids(random_shapes(count, seed), cells)


@cache
def autoencoder(kl_weight: float) -> torch.nn.Module:
    """The autoencoder of chapter 06, with half the width and a chosen KL weight."""
    torch.manual_seed(0)
    chosen = {"name": "dense", "latent_tokens": 64, "latent_channels": 8, "width": 16}
    model = build("autoencoder", "dense", from_dict({"run": {"seed": 0}, "autoencoder": chosen}))
    model.kl_weight = kl_weight
    data = shapes(1500, 0)

    def loss() -> torch.Tensor:
        """Rebuilding error of a random batch."""
        return model.loss(GridField(data[torch.randint(0, len(data), (16,))]))

    train(model, loss, 200, 3e-3)
    return model


class PerfectMemory:
    """A flow model that knows its training shapes by heart.

    For a few shapes, the best answer to "where do these noisy numbers lead?" is a formula. It is
    the average of all training shapes, weighted by how well each of them fits. A large network
    learns the same answer when it trains for too long on too few shapes.
    """

    def __init__(self, grids: torch.Tensor):
        self.grids = grids
        self.data = grids.clamp(-0.2, 0.2).flatten(1) / 0.2

    def velocity(self, x: torch.Tensor, t: float) -> torch.Tensor:
        """The arrow from noise to data at time t, for noisy shapes (batch, numbers)."""
        misfit = torch.cdist(x, t * self.data) ** 2 / (2 * (1 - t) ** 2)
        clean = (-misfit).softmax(dim=1) @ self.data
        return (clean - x) / (1 - t)

    def sample(self, noise: torch.Tensor, direction: int = 1, steps: int = 25) -> torch.Tensor:
        """Walk from noise to distance grids. With direction -1 it follows the arrows backward."""
        x = noise
        for i in range(steps):
            x = x + direction * self.velocity(x, i / steps) / steps
        return x.unflatten(1, self.grids.shape[1:])


def noise(count: int, cells: int, seed: int) -> torch.Tensor:
    """Starting points for the generator, one row of numbers for each shape."""
    return torch.randn(count, cells**3, generator=torch.Generator().manual_seed(seed))
