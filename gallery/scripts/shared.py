"""Models that several gallery pictures share. A trained one is trained once per program."""

from functools import cache

import torch

import flow3d.models.dense_autoencoder  # noqa: F401  (makes the name "dense" known)
import flow3d.simple  # noqa: F401  (makes the name "simple" known)
from flow3d.core.pictures import BLUE, shade
from flow3d.core.settings import from_dict
from flow3d.core.stages import GridField, Latent, build
from flow3d.flow.paths import flow_loss, velocity_from_clean
from flow3d.flow.sampler import euler
from flow3d.models.image_guidance import follow
from flow3d.nn.set_transformer import SetTransformer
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


class PhotoModel(torch.nn.Module):
    """A small model that turns photos into shapes. It works on blocks of the distance grid."""

    def __init__(self):
        super().__init__()
        self.place, self.where = (torch.nn.Parameter(0.5 * torch.randn(1, 64, 128)) for _ in "ab")
        self.enter, self.net = torch.nn.Linear(16, 128), SetTransformer(64, 128, 3, 4, other=128)
        self.nothing = torch.nn.Parameter(torch.zeros(1, 64, 16))  # means "no photo"
        self.coder = build(
            "autoencoder", "simple", from_dict({"run": {"seed": 0}, "data": {"grid": 32}})
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, photo: torch.Tensor) -> torch.Tensor:
        """The arrow from noise to data, for tokens of a photo."""
        clean = self.net(x, t, self.enter(photo) + self.where, place=self.place)
        return velocity_from_clean(x, clean, t)

    def shapes(self, photos: torch.Tensor, seed: int, strength: float = 1.5) -> torch.Tensor:
        """One shape for each photo (count, 32, 32, 3), as distance grids."""
        noise = torch.randn(len(photos), 64, 64, generator=torch.Generator().manual_seed(seed))
        seen, nothing = photo_tokens(photos), self.nothing.expand(len(photos), -1, -1)

        def arrow(x: torch.Tensor, t: torch.Tensor, _=None) -> torch.Tensor:
            """The arrow without a photo, plus what the photo adds."""
            return follow(self(x, t, nothing), self(x, t, seen), strength)

        return self.coder.decode(Latent(euler(arrow, noise, 25))).values


def photo_tokens(photos: torch.Tensor) -> torch.Tensor:
    """64 tokens for each photo (count, 32, 32, 3), one for each part of 4 x 4 pixels."""
    grey = photos.float().mean(dim=-1)[:, None] / 127.5 - 1
    return torch.nn.functional.unfold(grey, kernel_size=4, stride=4).transpose(1, 2)


def photograph(grids: torch.Tensor) -> torch.Tensor:
    """One small photo of each shape."""
    return torch.from_numpy(shade(grids, 32, color=BLUE))


@cache
def photo_model() -> PhotoModel:
    """The model above, trained on photos of simple shapes. One photo in ten is hidden."""
    torch.manual_seed(0)
    model, data = PhotoModel(), shapes(1200, 0)
    latents, photos = model.coder.encode(GridField(data)).tokens, photo_tokens(photograph(data))

    def loss() -> torch.Tensor:
        """How wrong the arrows of a random batch are."""
        pick = torch.randint(0, len(data), (32,))
        hide = torch.rand(32, 1, 1) < 0.1
        return flow_loss(model, latents[pick], torch.where(hide, model.nothing, photos[pick]))

    train(model, loss, 700, 2e-3)
    return model
