# GENERATED from chapters/ch17_splats/main.py: edit the chapter, not this file.
"""Library code from chapters/ch17_splats. Its page explains every line."""

from pathlib import Path

import torch
import torch.nn as nn

from flow3d.core.conventions import cell_centers, linear_to_srgb, srgb_to_linear
from flow3d.core.settings import SettingsError
from flow3d.core.stages import Decoder, Field, Latent, register
from flow3d.core.surface import grid_to_mesh
from flow3d.geometry.lighting import take_photo
from flow3d.models.sparse.ops import neighbors
from flow3d.models.sparse.shape_autoencoder import SparseBlock, from_latent
from flow3d.models.sparse.tensor import Sparse
from flow3d.models.splats.export_ply import write_splats
from flow3d.models.splats.render import Splats, render_on_gpu, render_splats

EACH = 3  # splats for each small cell
SPLIT = 4  # small cells along each side of a token's cube
SMALL, LARGE = 0.3, 1.2  # the size of a splat stays between these, measured in small cells
SIDES = [(360 * 0.618 * i % 360, -25 + 80 * (i + 0.5) / 12) for i in range(12)]  # turn, tilt
CLAY = (0.55, 0.52, 0.48, 0.8, 0.0)  # the look of shapes without materials


def surface_cells(field: Field, size: int) -> torch.Tensor:
    """The cells (object, x, y, z) of a grid that the surface passes through, or almost."""
    points = cell_centers(size).view(1, -1, 3).to(field.values.device)
    distance = field.distance(points.expand(len(field), -1, -1))
    half = 0.87 / size  # from the middle of a cell to its corner
    return (distance.abs() < half).view(len(field), size, size, size).nonzero()


def bend(cells: torch.Tensor, free: torch.Tensor, places, size: int, count: int) -> list[Splats]:
    """Free numbers (cells, EACH, 14) to real splats, cut into one part for each object."""
    move, scale, rotation, opacity, color = free.split((3, 3, 4, 1, 3), dim=-1)
    middle = (cells[:, None, 1:] + 0.5) / size - 0.5
    all_of_them = Splats(
        middle + torch.tanh(places + move) / size,
        (SMALL + (LARGE - SMALL) * torch.sigmoid(scale - 1)) / size,
        rotation + torch.tensor([1.0, 0, 0, 0], device=free.device),  # 1, 0, 0, 0: not turned
        torch.sigmoid(opacity[..., 0] + 1),
        srgb_to_linear(torch.sigmoid(color)),
    )
    parts = [all_of_them[cells[:, 0] == i] for i in range(count)]
    return [Splats(*(getattr(p, n).flatten(0, 1) for n in p.__annotations__)) for p in parts]


class SplatNet(nn.Module):
    """Tokens and the known shape to the splats of each object."""

    def __init__(self, channels: int, width: int, size: int):
        super().__init__()
        self.size, half = size, width // 2  # size: tokens per side of the cube
        self.enter = nn.Linear(channels, width)
        self.coarse = nn.ModuleList(SparseBlock(width) for _ in range(2))
        self.split = nn.Linear(width, SPLIT**3 * half)  # another part for each small cell
        self.fine = nn.ModuleList(SparseBlock(half) for _ in range(2))
        self.leave = nn.Sequential(nn.LayerNorm(half), nn.Linear(half, EACH * 14))
        self.leave[1].weight.data.mul_(0.1)  # all splats start almost alike ...
        nn.init.zeros_(self.leave[1].bias)
        self.places = nn.Parameter(0.5 * torch.randn(EACH, 3))  # ... but not in one place

    def forward(self, latent: Latent, field: Field) -> list[Splats]:
        """One `Splats` for each object of the batch."""
        x = from_latent(latent, self.size)
        cells = surface_cells(field, SPLIT * self.size)
        row = x.find(torch.cat([cells[:, :1], cells[:, 1:] // SPLIT], dim=1))
        cells, row = cells[row < len(x)], row[row < len(x)]  # small cells without a token: skip
        x, near = x.put(self.enter(x.values)), neighbors(x)
        for block in self.coarse:
            x = block(x, near)
        inside = cells[:, 1:] % SPLIT
        child = (inside[:, 0] * SPLIT + inside[:, 1]) * SPLIT + inside[:, 2]
        parts = self.split(x.values).unflatten(-1, (SPLIT**3, -1))[row, child]
        y = Sparse(cells, parts, SPLIT * self.size, len(field))
        near = neighbors(y)
        for block in self.fine:
            y = block(y, near)
        free = self.leave(y.values).float().unflatten(-1, (EACH, 14))
        return bend(cells, free, self.places, SPLIT * self.size, len(field))


def true_picture(shape: Field, mesh, turn: float, tilt: float, size: int) -> torch.Tensor:
    """One object in studio light, in the form of `render_splats`."""

    def paint_at(points: torch.Tensor) -> torch.Tensor:
        """The material of the shape, or plain clay."""
        found = shape.materials(points[None])
        return torch.tensor(CLAY).expand(len(points), 5) if found is None else found[0]

    raw = take_photo(mesh, paint_at, "studio", turn, tilt, size)
    return torch.cat([linear_to_srgb(raw[..., :3]) * raw[..., 3:], raw[..., 3:]], dim=-1)


def true_pictures(shapes: Field, size: int) -> torch.Tensor:
    """All shapes from all sides: (shapes, sides, size, size, 4) as bytes."""
    taken = []
    for i in range(len(shapes)):
        one = shapes[i].to("cpu")
        mesh = grid_to_mesh(one.values[0])
        taken += [true_picture(one, mesh, *side, size) for side in SIDES]
    return (torch.stack(taken) * 255).round().byte().unflatten(0, (-1, len(SIDES)))


def latent_of(field: Field) -> Latent:
    """The latent of the first shape. The pipeline sends it along in `field.extra`."""
    if "tokens" not in field.extra:
        raise ValueError("this shape comes without its latent, so it cannot become splats")
    names = ("tokens", "coords", "mask")
    return Latent(*(field.extra[name][:1] for name in names)).to("cpu")


def draw(splats: Splats, turn: float, tilt: float, size: int) -> torch.Tensor:
    """With gsplat on an NVIDIA card, otherwise with our own renderer on the processor."""
    if splats.center.device.type == "cuda":
        return render_on_gpu(splats, turn, tilt, size)
    here = Splats(*(getattr(splats, n).cpu() for n in splats.__annotations__))
    return render_splats(here, turn, tilt, size)


def gap(splats: Splats, side: int, true: torch.Tensor) -> torch.Tensor:
    """The average difference between the drawn and the true picture of one side."""
    drawn = draw(splats, *SIDES[side], true.shape[1])
    return (drawn - true[side].to(drawn.device) / 255).abs().mean()


@register("decoder", "splats")
class SplatDecoder(nn.Module, Decoder):
    """Splats from sparse tokens. Learns from pictures of the training shapes."""

    trainable = True
    suffix = ".ply"
    pixels = 96  # per side of a training picture

    def __init__(self, settings):
        super().__init__()
        self.facts = {}
        a = settings.autoencoder
        if a.name not in ("sparse", "materials"):
            raise SettingsError("splats need autoencoder.name = 'sparse' or 'materials'")
        numbers = a.latent_channels * (2 if a.name == "materials" else 1)
        self.net = SplatNet(numbers, a.width, settings.data.grid // 8)

    def pictures(self, shapes: Field) -> torch.Tensor:
        """What the decoder learns from: (shapes, sides, size, size, 4) as bytes."""
        return true_pictures(shapes, self.pixels)

    def loss(self, latent: Latent, shape: Field, pictures: torch.Tensor) -> torch.Tensor:
        """The average difference between drawn and true pictures, from one side of each object."""
        side = torch.randint(0, len(SIDES), (len(latent),)).tolist()
        found = self.net(latent, shape)
        return sum(map(gap, found, side, pictures)) / len(found)

    @torch.no_grad()
    def splats(self, field: Field) -> Splats:
        """The splats of the first shape."""
        found = self.net.cpu()(latent_of(field), field[0].to("cpu"))[0]
        if len(found) == 0:
            raise ValueError("this shape is empty: no cell lies on its surface")
        return found[found.opacity > 0.02]  # nobody would see the others

    def export(self, field: Field, path: Path) -> Path:
        """Save the first shape of a field."""
        found = self.splats(field)
        self.facts = {"splats": len(found)}
        return write_splats(path, found)
