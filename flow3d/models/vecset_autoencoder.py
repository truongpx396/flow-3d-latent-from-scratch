# GENERATED from chapters/ch09_vecset_autoencoder/main.py: edit the chapter, not this file.
"""Library code from chapters/ch09_vecset_autoencoder. Its page explains every line."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow3d.core.conventions import cell_centers, cell_to_world
from flow3d.core.device import seeded
from flow3d.core.settings import SettingsError
from flow3d.core.stages import Autoencoder, Field, GridField, Latent, register
from flow3d.models.dense_autoencoder import pull_to_center
from flow3d.nn.attention import Attention
from flow3d.simple.autoencoder import BAND


def far_points(points: torch.Tensor, count: int) -> torch.Tensor:
    """Numbers of points that lie far apart, (batch, count), for points (batch, many, 3)."""
    rows = torch.arange(len(points), device=points.device)
    newest = points.norm(dim=-1).argmax(dim=1)
    chosen, gap = [newest], torch.full(points.shape[:2], torch.inf, device=points.device)
    for _ in range(count - 1):
        gap = torch.minimum(gap, (points - points[rows, newest][:, None]).norm(dim=-1))
        newest = gap.argmax(dim=1)
        chosen.append(newest)
    return torch.stack(chosen, dim=1)


def point_waves(points: torch.Tensor, speeds: int = 6) -> torch.Tensor:
    """Positions (..., 3) as waves of many speeds, so that close points look different."""
    angle = points[..., None] * math.pi * 2.0 ** torch.arange(speeds, device=points.device)
    return torch.cat([points, angle.sin().flatten(-2), angle.cos().flatten(-2)], dim=-1)


class SetBlock(nn.Module):
    """Look at a list of tokens, their own or another one, and then think."""

    def __init__(self, width: int, heads: int, cross: bool = False):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.norm3 = nn.LayerNorm(width) if cross else None
        self.look = Attention(width, heads)
        self.think = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x: torch.Tensor, other: torch.Tensor | None = None) -> torch.Tensor:
        """x: (batch, tokens, width). other: (batch, any count, width)."""
        other = None if self.norm3 is None else self.norm3(other)
        x = x + self.look(self.norm1(x), other)
        return x + self.think(self.norm2(x))


class SetEncoder(nn.Module):
    """Chosen surface points ask all surface points. Each question makes one vector."""

    def __init__(self, width: int, heads: int, channels: int):
        super().__init__()
        waves = point_waves(torch.zeros(1, 3)).shape[-1]
        self.enter = nn.Linear(waves + 3, width)
        self.block = SetBlock(width, heads, cross=True)
        self.squeeze = nn.Linear(width, 2 * channels)

    def forward(self, points: torch.Tensor, normals: torch.Tensor, count: int) -> tuple:
        """Middle and spread of `count` vectors, each (batch, count, channels)."""
        x = self.enter(torch.cat([point_waves(points), normals], dim=-1))
        chosen = far_points(points, count)[..., None].expand(-1, -1, x.shape[-1])
        mean, log_var = self.squeeze(self.block(x.gather(1, chosen), x)).chunk(2, dim=-1)
        return mean, log_var.clamp(-10, 5)


class SetDecoder(nn.Module):
    """The vectors talk to each other once. Then any place can ask them for its distance."""

    def __init__(self, width: int, heads: int, channels: int, layers: int):
        super().__init__()
        self.unpack = nn.Linear(channels, width)
        self.blocks = nn.ModuleList(SetBlock(width, heads) for _ in range(layers))
        self.enter = nn.Linear(point_waves(torch.zeros(1, 3)).shape[-1], width)
        self.ask = SetBlock(width, heads, cross=True)
        self.leave = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def talk(self, tokens: torch.Tensor) -> torch.Tensor:
        """Let the vectors exchange what they know. Needed only once for each shape."""
        x = self.unpack(tokens)
        for block in self.blocks:
            x = block(x)
        return x

    def answer(self, known: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
        """Distances (batch, count) at places (batch, count, 3)."""
        return self.leave(self.ask(self.enter(point_waves(places)), known))[..., 0] * BAND


class VecSetField(Field):
    """Shapes that are stored as vectors. Every distance is worked out when it is asked for."""

    def __init__(self, answer, tokens: torch.Tensor, grid_size: int):
        self.answer, self.tokens, self.grid_size = answer, tokens, grid_size

    def distance(self, points: torch.Tensor) -> torch.Tensor:
        """Signed distance at points (batch, count, 3), in parts to save memory."""
        return torch.cat([self.answer(self.tokens, p) for p in points.split(16384, dim=1)], dim=1)

    def on_grid(self, n: int) -> torch.Tensor:
        """Distances at the cell centers of any grid, (batch, n, n, n)."""
        centers = cell_centers(n, self.tokens.device).view(1, -1, 3)
        return self.distance(centers.expand(len(self), -1, -1)).view(-1, n, n, n)

    @property
    def values(self) -> torch.Tensor:
        """Distances on the usual grid of this run."""
        return self.on_grid(self.grid_size)

    def __len__(self) -> int:
        return len(self.tokens)


def training_places(shape: GridField, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Places (batch, count, 3) with their true distance: half near the surface, half anywhere."""
    if "query_points" in shape.extra:  # the source knows exact distances
        some = torch.randint(0, shape.extra["query_points"].shape[1], (count,))
        return shape.extra["query_points"][:, some], shape.extra["query_distance"][:, some]
    flat, n = shape.values.flatten(1), shape.grid_size
    near = torch.multinomial((flat.abs() < 2 / n).float(), count // 2, replacement=True)
    anywhere = torch.randint(0, n**3, (len(flat), count - count // 2), device=flat.device)
    cell = torch.cat([near, anywhere], dim=1)
    index = torch.stack([cell // n**2, cell // n % n, cell % n], dim=-1)
    # Move away from the cell centers: a field must be right in between, too.
    places = cell_to_world(index, n) + (torch.rand(index.shape, device=flat.device) - 0.5) / n
    return places, shape.distance(places)


def surface_from_grid(grids: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Points on the surface of distance grids, and their normals, both (batch, count, 3)."""
    n, field = grids.shape[-1], GridField(grids)
    # Private random numbers on the processor: the same grid must always give the same points.
    random, near = seeded(n, 31), (grids.abs() < 1 / n).flatten(1).float().cpu()
    near = near + (near.sum(1, keepdim=True) == 0)  # a shape without surface must not crash
    cell = torch.multinomial(near, count, replacement=True, generator=random)
    index = torch.stack([cell // n**2, cell // n % n, cell % n], dim=-1)
    points = (index + torch.rand(index.shape, generator=random)) / n - 0.5
    points, step = points.to(grids.device), torch.eye(3, device=grids.device) * 0.5 / n

    def slope(p: torch.Tensor) -> torch.Tensor:
        """The direction in which the distance grows fastest."""
        p = p.clamp(1 / n - 0.5, 0.5 - 1 / n)  # the grid knows nothing beyond its last centers
        both = [field.distance(p + s) - field.distance(p - s) for s in step]
        return F.normalize(torch.stack(both, dim=-1), dim=-1)

    for _ in range(3):
        points = (points - field.distance(points)[..., None] * slope(points)).clamp(-0.5, 0.5)
    return points, slope(points)


def seen_points(shape: GridField, count: int, sharp: int, shuffle: bool) -> tuple:
    """`count` surface points with normals. `sharp` of them lie on edges, with normal zero."""
    x = shape.extra
    if "surface_points" not in x:
        return surface_from_grid(shape.values, count)
    sharp = sharp if "sharp_points" in x else 0

    def some(name: str, wanted: int) -> torch.Tensor:
        """Numbers of the points to use: random ones, or always the first ones."""
        many = x[name].shape[1]
        return (torch.randperm(many) if shuffle else torch.arange(many))[:wanted]

    chosen = some("surface_points", count - sharp)
    points, normals = x["surface_points"][:, chosen], x["surface_normals"][:, chosen]
    if sharp:
        edge = x["sharp_points"][:, some("sharp_points", sharp)]
        points = torch.cat([points, edge], dim=1)
        normals = torch.cat([normals, torch.zeros_like(edge)], dim=1)
    return points, normals


@register("autoencoder", "vecset")
class VecSetAutoencoder(Autoencoder):
    """Squeezes surface points into a set of vectors, and answers with distances."""

    kl_weight = 1e-3

    def __init__(self, settings):
        super().__init__()
        a, self.grid_size = settings.autoencoder, settings.data.grid
        self.count = a.latent_tokens
        if self.count < 1:
            raise SettingsError("autoencoder.latent_tokens must be at least 1")
        self.points, self.sharp, self.places = a.points, a.points // 4, 2 * a.points
        heads = max(4, a.width // 64)
        self.encoder = SetEncoder(a.width, heads, a.latent_channels)
        self.decoder = SetDecoder(a.width, heads, a.latent_channels, a.layers)

    def codes(self, shape: GridField, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Middle and spread of `count` vectors."""
        seen = seen_points(shape, self.points, self.sharp, shuffle=self.training)
        return self.encoder(*seen, count)

    def encode(self, shape: GridField) -> Latent:
        """The middle of each vector. Nothing random here."""
        return Latent(self.codes(shape, self.count)[0])

    def decode(self, latent: Latent) -> VecSetField:
        """Shapes that can be read anywhere."""
        return VecSetField(self.decoder.answer, self.decoder.talk(latent.raw()), self.grid_size)

    def loss(self, shape: GridField) -> torch.Tensor:
        """Error of the distances at some places, plus a little KL to keep the codes tidy."""
        count = max(1, self.count >> int(torch.randint(0, 6, ())))  # all, a half, a quarter, ...
        mean, log_var = self.codes(shape, count)
        known = self.decoder.talk(mean + torch.randn_like(mean) * (log_var / 2).exp())
        places, truth = training_places(shape, self.places)
        guess, truth = self.decoder.answer(known, places), truth.clamp(-BAND, BAND)
        error = (guess - truth).abs().mean() / BAND
        return error + self.kl_weight * pull_to_center(mean, log_var)
