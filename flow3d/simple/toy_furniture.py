"""Toy furniture made from boxes and cylinders: chairs, tables, stools, shelves, lamps and more.

Like the formula shapes, it needs no download and no license. But it has thin legs, corners and
several parts, so it is much closer to real objects. Every part also has a color, a roughness and
a metalness. All small runs from chapter 08 on use it.
"""

from dataclasses import dataclass

import numpy as np
import torch

from flow3d.core.conventions import Mesh, cell_centers
from flow3d.core.device import seeded
from flow3d.core.settings import SettingsError
from flow3d.core.stages import GridField, ShapeSource, register

KINDS = ("chair", "table", "stool", "shelf", "lamp", "sofa", "bed")
PARTS = 8  # no object has more parts than this
NONE, BOX, CYLINDER = 0, 1, 2
POINTS = 1024  # surface points that are kept for each object, and half as many edge points
SIDES = 24  # flat sides of a cylinder when it becomes a mesh

# Linear color, roughness, metalness.
PAINTS = {
    "oak": (0.45, 0.25, 0.10, 0.7, 0.0),
    "walnut": (0.12, 0.05, 0.02, 0.6, 0.0),
    "white": (0.75, 0.75, 0.72, 0.4, 0.0),
    "red cloth": (0.50, 0.04, 0.04, 0.95, 0.0),
    "blue cloth": (0.05, 0.13, 0.42, 0.95, 0.0),
    "green cloth": (0.06, 0.28, 0.12, 0.95, 0.0),
    "steel": (0.55, 0.56, 0.58, 0.25, 1.0),
    "brass": (0.70, 0.45, 0.12, 0.3, 1.0),
}
HARD = ("oak", "walnut", "white")
SOFT = ("red cloth", "blue cloth", "green cloth")
METAL = ("steel", "brass")


@dataclass
class Furniture:
    """A batch of objects. Every object is a list of parts, filled up with empty ones."""

    kind: torch.Tensor  # (batch,) number of the name in KINDS
    form: torch.Tensor  # (batch, PARTS) NONE, BOX or CYLINDER
    center: torch.Tensor  # (batch, PARTS, 3)
    half: torch.Tensor  # (batch, PARTS, 3) half of the size. A cylinder stands along y.
    paint: torch.Tensor  # (batch, PARTS, 5) linear color, roughness, metalness

    def __len__(self) -> int:
        return len(self.kind)

    def __getitem__(self, index) -> "Furniture":
        """Some of the objects."""
        index = [index] if isinstance(index, int) else index
        return Furniture(*(getattr(self, name)[index] for name in self.__annotations__))

    def names(self) -> list[str]:
        """The kind of every object in words."""
        return [KINDS[i] for i in self.kind.tolist()]


class _Builder:
    """Collects the parts of one object. Sizes are free: `finish` makes the longest side 1."""

    def __init__(self, random: torch.Generator):
        self.random, self.parts = random, []

    def number(self, low: float, high: float) -> float:
        """A random number in a range."""
        return low + (high - low) * torch.rand((), generator=self.random).item()

    def coin(self, share: float = 0.5) -> bool:
        """True in this share of all cases."""
        return self.number(0, 1) < share

    def choose(self, names: tuple[str, ...]) -> tuple:
        """A random paint from a list of names."""
        return PAINTS[names[int(self.number(0, len(names) - 1e-6))]]

    def add(self, form: int, low: tuple, high: tuple, paint: tuple) -> None:
        """One part between two corners."""
        self.parts.append((form, low, high, paint))

    def legs(self, wide: float, deep: float, top: float, thick: float, paint, round_=False) -> None:
        """Four legs below the corners of a rectangle."""
        for x in (-wide, wide - thick):
            for z in (-deep, deep - thick):
                form = CYLINDER if round_ else BOX
                self.add(form, (x, 0, z), (x + thick, top, z + thick), paint)


def _chair(b: _Builder) -> None:
    w, d, seat = b.number(0.19, 0.27), b.number(0.19, 0.27), b.number(0.38, 0.5)
    t, board = b.number(0.07, 0.1), b.number(0.07, 0.1)
    wood, cloth = b.choose(HARD + METAL), b.choose(HARD + SOFT)
    b.legs(w, d, seat, t, wood, b.coin())
    b.add(BOX, (-w, seat, -d), (w, seat + board, d), cloth)
    b.add(BOX, (-w, seat, -d), (w, 1.0, -d + board), cloth)
    if b.coin(0.4):  # armrests
        for x in (-w, w - t):
            b.add(BOX, (x, seat + 0.2, -d), (x + t, seat + 0.2 + t, d), wood)


def _table(b: _Builder) -> None:
    w, d, h = b.number(0.35, 0.5), b.number(0.25, 0.4), b.number(0.35, 0.75)
    t, board = b.number(0.07, 0.11), b.number(0.06, 0.09)
    wood, top = b.choose(HARD + METAL), b.choose(HARD)
    if b.coin(0.3):  # one foot in the middle
        b.add(CYLINDER, (-0.18, 0, -0.18), (0.18, t, 0.18), wood)
        b.add(CYLINDER, (-t / 1.5, 0, -t / 1.5), (t / 1.5, h, t / 1.5), wood)
        r = max(w, d)
        b.add(CYLINDER, (-r, h, -r), (r, h + board, r), top)
        return
    b.legs(w, d, h, t, wood, b.coin())
    b.add(BOX, (-w, h, -d), (w, h + board, d), top)
    if b.coin(0.3):  # a shelf below the top
        b.add(BOX, (-w, h * 0.3, -d), (w, h * 0.3 + board, d), top)


def _stool(b: _Builder) -> None:
    r, h = b.number(0.2, 0.32), b.number(0.45, 0.9)
    t, board, metal = b.number(0.07, 0.1), b.number(0.08, 0.14), b.choose(HARD + METAL)
    b.legs(r * 0.72, r * 0.72, h, t, metal, b.coin())
    b.add(CYLINDER, (-r, h, -r), (r, h + board, r), b.choose(SOFT + HARD))


def _shelf(b: _Builder) -> None:
    w, d, t, wood = b.number(0.2, 0.4), b.number(0.12, 0.2), b.number(0.06, 0.08), b.choose(HARD)
    back = b.choose(HARD)
    b.add(BOX, (-w, 0, -d), (-w + t, 1, d), wood)
    b.add(BOX, (w - t, 0, -d), (w, 1, d), wood)
    b.add(BOX, (-w, 0, -d), (w, 1, -d + t), back)
    count = 3 + int(b.number(0, 2.999))
    for i in range(count):
        y = i / (count - 1) * (1 - t)
        b.add(BOX, (-w, y, -d), (w, y + t, d), wood)


def _lamp(b: _Builder) -> None:
    foot, shade, h = b.number(0.12, 0.2), b.number(0.15, 0.28), b.number(0.2, 0.35)
    t, metal = b.number(0.035, 0.05), b.choose(METAL)
    b.add(CYLINDER, (-foot, 0, -foot), (foot, b.number(0.05, 0.09), foot), metal)
    b.add(CYLINDER, (-t, 0, -t), (t, 1 - h / 2, t), metal)
    b.add(CYLINDER, (-shade, 1 - h, -shade), (shade, 1, shade), b.choose(SOFT + ("white",)))


def _sofa(b: _Builder) -> None:
    d, seat, back = b.number(0.2, 0.26), b.number(0.16, 0.22), b.number(0.36, 0.48)
    arm, foot, cloth = b.number(0.08, 0.13), b.number(0.05, 0.08), b.choose(SOFT)
    b.legs(0.46, d - 0.02, foot, 0.08, b.choose(HARD + METAL))
    b.add(BOX, (-0.5, foot, -d), (0.5, seat, d), cloth)
    b.add(BOX, (-0.5, foot, -d), (0.5, back, -d + 0.12), cloth)
    for x in (-0.5, 0.5 - arm):
        b.add(BOX, (x, foot, -d), (x + arm, seat + 0.1, d), cloth)


def _bed(b: _Builder) -> None:
    w, h, t = b.number(0.22, 0.4), b.number(0.12, 0.2), b.number(0.06, 0.08)
    wood, cloth = b.choose(HARD), b.choose(SOFT + ("white",))
    b.legs(w, 0.5, h, 0.08, wood)
    b.add(BOX, (-w, h, -0.5), (w, h + 0.06, 0.5), wood)
    b.add(BOX, (-w + 0.01, h + 0.06, -0.49), (w - 0.01, h + 0.17, 0.49), cloth)
    b.add(BOX, (-w, 0, -0.5), (w, b.number(0.38, 0.6), -0.5 + t), wood)
    if b.coin():
        b.add(BOX, (-w, 0, 0.5 - t), (w, h + 0.2, 0.5), wood)


BUILDERS = dict(zip(KINDS, (_chair, _table, _stool, _shelf, _lamp, _sofa, _bed), strict=True))


def random_furniture(count: int, seed: int, kinds: tuple[str, ...] = KINDS) -> Furniture:
    """Random objects, centered, with the longest side exactly 1. A seed gives a fixed list."""
    random = seeded(seed, 23)
    kind = torch.zeros(count, dtype=torch.long)
    form = torch.zeros(count, PARTS, dtype=torch.long)
    center, half = torch.zeros(count, PARTS, 3), torch.ones(count, PARTS, 3)
    paint = torch.zeros(count, PARTS, 5)
    for i in range(count):
        builder = _Builder(random)
        name = kinds[int(builder.number(0, len(kinds) - 1e-6))]
        BUILDERS[name](builder)
        used, kind[i] = len(builder.parts), KINDS.index(name)
        low = torch.tensor([p[1] for p in builder.parts], dtype=torch.float32)
        high = torch.tensor([p[2] for p in builder.parts], dtype=torch.float32)
        size = (high.amax(0) - low.amin(0)).max()
        middle = (high.amax(0) + low.amin(0)) / 2
        form[i, :used] = torch.tensor([p[0] for p in builder.parts])
        center[i, :used] = ((low + high) / 2 - middle) / size
        half[i, :used] = (high - low) / 2 / size
        paint[i, :used] = torch.tensor([p[3] for p in builder.parts])
    return Furniture(kind, form, center, half, paint)


# ---------------------------------------------------------------------------------- distances


def part_distances(furniture: Furniture, points: torch.Tensor) -> torch.Tensor:
    """Signed distance from points (batch, count, 3) to each part, shape (batch, count, PARTS)."""
    q = points[:, :, None] - furniture.center[:, None]
    half = furniture.half[:, None]
    box = q.abs() - half
    around = torch.stack([q[..., 0::2].norm(dim=-1) - half[..., 0], box[..., 1]], dim=-1)

    def solid(gaps: torch.Tensor) -> torch.Tensor:
        """Distance to a solid from the distances to its sides."""
        return gaps.clamp(min=0).norm(dim=-1) + gaps.amax(dim=-1).clamp(max=0)

    form = furniture.form[:, None]
    out = torch.where(form == CYLINDER, solid(around), solid(box))
    return torch.where(form == NONE, 9.0, out)


def distance(furniture: Furniture, points: torch.Tensor) -> torch.Tensor:
    """Signed distance (batch, count) at points (batch, count, 3).

    Exact outside. Inside, where two parts touch, it can be too close to zero.
    """
    return part_distances(furniture, points).amin(dim=-1)


def materials(furniture: Furniture, points: torch.Tensor) -> torch.Tensor:
    """Color, roughness and metalness (batch, count, 5) of the part that is nearest."""
    owner = part_distances(furniture, points).argmin(dim=-1)
    return furniture.paint.gather(1, owner[..., None].expand(-1, -1, 5))


def furniture_grids(furniture: Furniture, n: int) -> torch.Tensor:
    """Distances at the cell centers of an n x n x n grid, shape (batch, n, n, n)."""
    centers, parts = cell_centers(n).reshape(1, -1, 3), []
    step = max(1, 400_000 // n**3)  # small parts keep memory low
    for start in range(0, len(furniture), step):
        chosen = furniture[slice(start, start + step)]
        parts.append(distance(chosen, centers.expand(len(chosen), -1, -1)).view(-1, n, n, n))
    return torch.cat(parts)


# ---------------------------------------------------------------------------------- points


def _on_parts(furniture: Furniture, count: int, random: torch.Generator, edges: bool) -> tuple:
    """Random points (batch, count, 3) on the sides or on the edges of all parts, and normals."""
    b = len(furniture)
    a = furniture.half
    if edges:  # for boxes the length of all edges, for cylinders that of both rims
        size = torch.where(furniture.form == BOX, a.sum(-1) * 8, a[..., 0] * 4 * torch.pi)
    else:
        box = 8 * (a[..., 0] * a[..., 1] + a[..., 1] * a[..., 2] + a[..., 0] * a[..., 2])
        size = torch.where(
            furniture.form == BOX, box, 2 * torch.pi * a[..., 0] * (a[..., 0] + 2 * a[..., 1])
        )
    size = torch.where(furniture.form == NONE, 0.0, size)
    part = torch.multinomial(size, count, replacement=True, generator=random)

    def of_part(x: torch.Tensor) -> torch.Tensor:
        """The rows of the chosen parts."""
        return x.gather(1, part[..., None].expand(-1, -1, 3))

    half, center = of_part(a), of_part(furniture.center)
    side = torch.sign(torch.rand(b, count, 3, generator=random) - 0.5)
    where = torch.rand(b, count, 3, generator=random) * 2 - 1
    # Boxes: one of the three directions is free on an edge, and one is fixed on a side.
    weight = half if edges else half.prod(-1, keepdim=True) / half
    axis = torch.multinomial(weight.flatten(0, 1), 1, generator=random).view(b, count, 1)
    chosen = torch.zeros(b, count, 3).scatter_(2, axis, 1.0)
    unit = torch.where(chosen.bool() == edges, where, side)
    normal = chosen * side
    # Cylinders: the wall around, or one of the two flat ends.
    angle = torch.rand(b, count, generator=random) * 2 * torch.pi
    ring = torch.stack([angle.cos(), torch.zeros_like(angle), angle.sin()], dim=-1)
    ends = half[..., 0] / (half[..., 0] + 2 * half[..., 1])
    flat = torch.rand(b, count, generator=random) < (1.0 if edges else ends)
    reach = torch.ones(b, count) if edges else torch.rand(b, count, generator=random).sqrt()
    up = torch.tensor([0.0, 1.0, 0.0])
    on_end = ring * reach[..., None] + side[..., 1:2] * up
    on_wall = ring + where[..., 1:2] * up
    around = (furniture.form.gather(1, part) == CYLINDER)[..., None]
    unit = torch.where(around, torch.where(flat[..., None], on_end, on_wall), unit)
    normal = torch.where(around, torch.where(flat[..., None], side[..., 1:2] * up, ring), normal)
    return center + unit * half, normal


def surface_samples(furniture: Furniture, count: int, seed: int, edges: bool = False) -> tuple:
    """Exact random points on the surface (batch, count, 3), and their normals.

    With `edges`, the points lie only where the surface bends sharply. Points that are hidden
    inside another part are left out.
    """
    random, points, normals = seeded(seed, 29, edges), [], []
    for start in range(0, len(furniture), 256):
        some = furniture[slice(start, start + 256)]
        p, n = _on_parts(some, 4 * count, random, edges)
        # One small step outward must lead out of the object. If not, two parts touch there.
        clear = distance(some, p) > -1e-4 if edges else distance(some, p + 1e-3 * n) > 5e-4
        seen = clear.float() + 1e-9
        keep = torch.multinomial(seen, count, generator=random)[..., None].expand(-1, -1, 3)
        points.append(p.gather(1, keep))
        normals.append(n.gather(1, keep))
    return torch.cat(points), torch.cat(normals)


# ---------------------------------------------------------------------------------- triangles


def _box_mesh() -> tuple[np.ndarray, np.ndarray]:
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    sides = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return corners, np.array([t for a, b, c, d in sides for t in ((a, b, c), (a, c, d))])


def _cylinder_mesh() -> tuple[np.ndarray, np.ndarray]:
    angle = np.arange(SIDES) / SIDES * 2 * np.pi
    ring = np.stack([np.cos(angle), np.zeros(SIDES), np.sin(angle)], axis=1)
    points = np.concatenate([ring - [0, 1, 0], ring + [0, 1, 0], [[0, -1, 0], [0, 1, 0]]])
    faces = []
    for i in range(SIDES):
        j, up = (i + 1) % SIDES, SIDES
        faces += [(i, i + up, j + up), (i, j + up, j), (2 * up, i, j), (2 * up + 1, j + up, i + up)]
    return points, np.array(faces)


def part_meshes(furniture: Furniture, index: int) -> list[tuple[Mesh, tuple]]:
    """Every part of one object as a closed mesh, with its color, roughness and metalness."""
    base, out = {BOX: _box_mesh(), CYLINDER: _cylinder_mesh()}, []
    for p in range(PARTS):
        form = int(furniture.form[index, p])
        if form != NONE:
            points, faces = base[form]
            center = furniture.center[index, p].double().numpy()
            vertices = points * furniture.half[index, p].double().numpy() + center
            out.append((Mesh(vertices, faces), tuple(furniture.paint[index, p].tolist())))
    return out


def furniture_mesh(furniture: Furniture, index: int) -> Mesh:
    """One object as triangles with colors. Parts overlap, which is fine for a picture."""
    parts = part_meshes(furniture, index)
    shift = np.cumsum([0] + [len(m.vertices) for m, _ in parts])
    return Mesh(
        np.concatenate([m.vertices for m, _ in parts]),
        np.concatenate([m.faces + s for (m, _), s in zip(parts, shift, strict=False)]),
        np.concatenate([np.tile(paint[:3], (len(m.vertices), 1)) for m, paint in parts]),
    )


# ---------------------------------------------------------------------------------- the source


def query_samples(furniture: Furniture, count: int, seed: int) -> tuple:
    """Places (b, count, 3) with exact distances: half near the surface, half anywhere."""
    near, _ = surface_samples(furniture, count // 2, seed + 1)
    random = seeded(seed, 23)
    near = (near + 0.03 * torch.randn(near.shape, generator=random)).clamp(-0.5, 0.5)
    anywhere = torch.rand(len(near), count - count // 2, 3, generator=random) - 0.5
    places = torch.cat([near, anywhere], dim=1)
    rows = torch.arange(len(near)).split(256)
    return places, torch.cat([distance(furniture[r], places[r]) for r in rows])


@register("shape_source", "toy_furniture")
class ToyFurniture(ShapeSource):
    """Random toy furniture. Training and test objects come from different seeds."""

    card = "toy-furniture"

    def __init__(self, settings):
        self.data, self.seed = settings.data, settings.run.seed
        unknown = set(self.data.categories) - set(KINDS)
        if unknown:
            raise SettingsError(f"unknown kinds {sorted(unknown)}: choose from {', '.join(KINDS)}")

    def objects(self, split: str) -> Furniture:
        """The parts behind a split."""
        count = {"train": self.data.train_shapes, "test": self.data.test_shapes}[split]
        kinds = tuple(self.data.categories) or KINDS
        return random_furniture(count, self.seed * 2 + (split == "test"), kinds)

    def items(self, split: str) -> GridField:
        """All objects of a split as distance grids, with exact points on their surface."""
        objects = self.objects(split)
        points, normals = surface_samples(objects, POINTS, self.seed)
        sharp, _ = surface_samples(objects, POINTS // 2, self.seed, edges=True)
        extra = {"surface_points": points, "surface_normals": normals, "sharp_points": sharp}
        places, truth = query_samples(objects, 2 * POINTS, self.seed)
        extra |= {"query_points": places, "query_distance": truth}
        return GridField(furniture_grids(objects, self.data.grid), extra)

    def meshes(self, split: str) -> list[Mesh]:
        """All objects of a split as triangles, for taking pictures."""
        objects = self.objects(split)
        return [furniture_mesh(objects, i) for i in range(len(objects))]
