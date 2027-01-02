<!-- GENERATED from main.py: edit main.py, not this file -->
# A Clean Mesh for Real Tools

*Last verified: 2026-12-26.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch16_clean_mesh/main.ipynb), or on your own computer.

**In one sentence:** We turn a generated shape into a small, clean and colored file that opens in ordinary 3D programs.

**Everyday analogy:** A statue comes out of the mold with crumbs, rough seams and far too much weight. Somebody has to brush it, trim it, paint it and pack it. Only then can it be sold.

## What you will build

A decoder for the end of our pipeline. It cleans a mesh, removes most of its triangles, unfolds its surface, stores the materials in pictures, and writes a file. The new command `flow3d export` does all of it.

![A generated shape goes through five steps and leaves as one file](images/overview.svg)

## At a glance

After this chapter you can:

- Repair a generated mesh, and check that it is closed
- Reduce the number of triangles, and measure how much the shape changed
- Unfold a surface, and store its materials in two pictures
- Write a file that ordinary 3D programs can open
- Explain why dense triangles are not the topology of an artist

| | |
|---|---|
| Read first | chapter 02, chapter 03 |
| Reading time | about 45 minutes |
| Computing time | about 1 minute on a laptop without a GPU |
| In Google Colab | up to 5 minutes, measured with a T4 |
| With the exercises | about 5 hours (estimate) |
| Memory and disk | 2 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (required) |

## What is wrong with the raw mesh?

Marching cubes gives us triangles. But a game or a 3D program needs more than that. A raw mesh has five problems:

- **Crumbs.** Small loose pieces float around the object. The model put them there by mistake.
- **Far too many triangles.** Each cell at the surface makes about two of them. A flat table top does not need 10,000 triangles.
- **No place for colors.** The materials exist only inside our own code.
- **Holes or turned sides.** Some tools cut or damage the surface.
- **Our own axes and sizes.** They must fit the rules of the file.

We start with one toy chair. We damage it on purpose, in the way a small model does: a slightly bumpy surface, two crumbs and one hole.

```python
import numpy as np
import torch

from flow3d.core.conventions import Mesh, cell_centers
from flow3d.core.device import seeded
from flow3d.core.metrics import mesh_is_closed
from flow3d.core.show import show_mesh
from flow3d.core.surface import grid_to_mesh
from flow3d.simple.toy_furniture import furniture_grids, materials, random_furniture

SIDE = 64
chair = random_furniture(1, 4, ("chair",))
bumps = torch.randn(1, 1, 16, 16, 16, generator=seeded(0))
bumps = torch.nn.functional.interpolate(bumps, size=(SIDE,) * 3, mode="trilinear")[0, 0]
grid = furniture_grids(chair, SIDE)[0] + 0.15 / SIDE * bumps
for place in ((0.3, 0.3, 0.2), (-0.35, -0.1, 0.3)):  # two crumbs
    ball = (cell_centers(SIDE) - torch.tensor(place)).norm(dim=-1) - 0.03
    grid = torch.minimum(grid, ball)
raw = grid_to_mesh(grid)
hole = np.abs(raw.triangle_centers() - raw.triangle_centers()[2000]).max(axis=1) < 0.03
raw = Mesh(raw.vertices, raw.faces[~hole])
print(f"{len(raw.faces):,} triangles, closed: {mesh_is_closed(raw)}")
show_mesh(raw, "raw", "A chair with a bumpy surface, two loose balls and a hole")
```

Expected output:

```text
17,401 triangles, closed: False
```

[![A chair with a bumpy surface, two loose balls and a hole](expected/images/raw.png)](expected/images/raw.glb)

## Step 1: clean up

Chapter 03 wrote tools that repair files: join loose corners, turn all sides outward, and close holes. We use them again. Only one thing is new: finding the crumbs.

Two triangles belong together when they share an edge. So a mesh falls apart into separate pieces. We measure the surface of each piece, and drop those that are tiny compared with the largest one.

Is a small piece always a mistake? No! A lamp may hang on a wire that the grid lost. So the limit is low, and the function reports what it removed.

```python
import numpy as np

from flow3d.core.conventions import Mesh
from flow3d.data.clean import agree, face_outward, fill_holes, weld


def triangle_sizes(mesh: Mesh) -> np.ndarray:
    """The area of every triangle."""
    a, b, c = np.moveaxis(mesh.vertices[mesh.faces], 1, 0)
    return np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2


def drop_crumbs(mesh: Mesh, repairs: list[str], share: float = 0.03) -> Mesh:
    """Remove pieces whose surface is less than this share of the largest piece."""
    _, part = agree(mesh.faces)  # the number of the piece that each triangle belongs to
    area = np.bincount(part, weights=triangle_sizes(mesh), minlength=len(mesh.faces))
    keep = area[part] >= share * area.max()
    if keep.all():
        return mesh
    repairs.append(f"removed {len(np.unique(part[~keep]))} loose pieces")
    used, faces = np.unique(mesh.faces[keep], return_inverse=True)
    return Mesh(mesh.vertices[used], faces.reshape(-1, 3))


def cleanup(mesh: Mesh) -> tuple[Mesh, list[str]]:
    """Repair a generated mesh. Also returns what was done, in words."""
    repairs: list[str] = []
    mesh = drop_crumbs(weld(mesh, repairs), repairs)
    return fill_holes(face_outward(mesh, repairs), repairs), repairs
```

Is every hole closed now? The rim of our hole touches itself at one corner, so the tool counts two holes. The test is the one from chapter 02: each edge must belong to exactly two triangles that agree about the outside.

```python
from flow3d.geometry.cleanup import cleanup

tidy, repairs = cleanup(raw)
print("\n".join(f"- {text}" for text in repairs))
print(f"{len(tidy.faces):,} triangles, closed: {mesh_is_closed(tidy)}")
```

Expected output:

```text
- joined 1 loose corners
- removed 2 triangles without area
- removed 2 loose pieces
- closed 2 holes
17,156 triangles, closed: True
```

## Step 2: fewer triangles

The classic way to simplify a mesh is the *edge collapse*. We take one edge and pull its two ends together into one point. One corner and two triangles disappear. Then we take the next edge, until few enough triangles are left.

Which edge comes first? The one that changes the shape least. We need a price for each collapse.

### Work it out on paper

The price is the squared distance to the old surface. Each corner remembers the flat *planes* of its triangles. If we move the corner to a new place, we measure the distance to each of these planes, square it, and add up.

Look at the corner (1, 1, 1) of a box. Three planes meet there: x = 1, y = 1 and z = 1.

| The corner moves to | Distances to the planes | Price |
|---|---|---|
| (1, 1, 1), it stays | 0, 0, 0 | 0 |
| (0.5, 1, 1), along an edge | 0.5, 0, 0 | 0.5² = 0.25 |
| (0.5, 0.5, 1), across the top | 0.5, 0.5, 0 | 0.25 + 0.25 = 0.5 |

Now a point in the middle of the flat top. All its triangles lie in the same plane z = 1. It can move anywhere on the top, and the price stays 0. So flat areas lose their triangles first, and corners stay until the end. That is what we want!

In code, we do not keep a list of planes. A plane is four numbers p = (a, b, c, d), with a·x + b·y + c·z + d = 0 for its points. The squared distance is a sum of products of these numbers. So all planes of a corner fit into one 4 × 4 table, called a *quadric*. When two corners merge, we add their tables.

```python
import heapq

import numpy as np
import torch

from flow3d.core.conventions import Mesh
from flow3d.core.device import seeded
from flow3d.core.metrics import mesh_is_closed
from flow3d.core.surface import mesh_points
from flow3d.geometry.distance import mesh_distance

LONG = 1e-4  # a small extra price for long edges


def quadrics(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """One 4 x 4 table for each corner: the sum of its planes. Large triangles count more."""
    a, b, c = np.moveaxis(points[faces], 1, 0)
    normal = np.cross(b - a, c - a)
    twice = np.linalg.norm(normal, axis=1, keepdims=True)  # twice the area
    normal = normal / np.maximum(twice, 1e-20)
    plane = np.concatenate([normal, -(normal * a).sum(1, keepdims=True)], axis=1)
    table = plane[:, :, None] * plane[:, None] * twice[:, None] / 2
    total = np.zeros((len(points), 4, 4))
    for corner in range(3):
        np.add.at(total, faces[:, corner], table)
    return total
```

Where should the merged point lie? At the place with the lowest price. A small system of equations finds it. On flat areas, every place is equally good, and the equations have no single answer. So we pull a little toward the middle of the edge.

There is a trap here. On a flat table top, all prices are 0. Without a further rule, one corner swallows its neighbors again and again, until it has hundreds of them. Every step then takes longer. Our first version needed 22 seconds for one table. With a tiny extra price for long edges, it needs 3.

```python
def best_places(q: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The price and the best place for merging the points a and b, each (count, 3)."""
    size = np.trace(q[:, :3, :3], axis1=1, axis2=2)[:, None]
    soft = 1e-3 * size + 1e-12  # how strongly we pull toward the middle
    left = q[:, :3, :3] + soft[..., None] * np.eye(3)
    right = soft * (a + b) / 2 - q[:, :3, 3]
    place = np.linalg.solve(left, right[..., None])[..., 0]
    x = np.concatenate([place, np.ones((len(place), 1))], axis=1)
    price = np.einsum("ni,nij,nj->n", x, q, x)
    return price + LONG * size[:, 0] * ((a - b) ** 2).sum(1), place


def allowed(points, faces, around: list[set], a: int, b: int, place) -> bool:
    """A collapse must not tear the surface or turn a triangle over."""
    shared = around[a] & around[b]
    beside = [set(faces[list(around[v])].ravel().tolist()) for v in (a, b)]
    moved = faces[list((around[a] | around[b]) - shared)]
    if len(shared) != 2 or len(beside[0] & beside[1]) != 4 or len(moved) == 0:
        return False  # the two corners also touch somewhere else: a hole would close there
    before = points[moved]
    after = np.where(((moved == a) | (moved == b))[..., None], place, before)
    old, new = (np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) for t in (before, after))
    size = np.linalg.norm(old, axis=1) * np.linalg.norm(new, axis=1)
    return bool(((old * new).sum(1) > 0.2 * size).all())
```

Now the loop. All edges wait in a *heap*, a list that always hands out its cheapest entry. After each collapse, the prices around the new point have changed. We put the new prices into the heap, and ignore the old ones: every corner has an age, and an entry with an old age does not count.

```python
def collapse_edges(mesh: Mesh, wanted: int) -> Mesh:
    """Remove the least important edges until only `wanted` triangles are left."""
    points, faces = mesh.vertices.astype(float), mesh.faces.copy()
    q, around, age = quadrics(points, faces), [set() for _ in points], [0] * len(points)
    for f, corners in enumerate(faces.tolist()):
        for v in corners:
            around[v].add(f)
    alive, left, heap = np.ones(len(faces), dtype=bool), len(faces), []

    def offer(pairs: np.ndarray) -> None:
        """Put these edges into the heap with their price."""
        a, b = pairs.T
        prices, places = best_places(q[a] + q[b], points[a], points[b])
        for price, (u, v), place in zip(prices.tolist(), pairs.tolist(), places, strict=True):
            heapq.heappush(heap, (price, u, v, age[u], age[v], place.tolist()))

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    offer(np.unique(np.sort(edges, axis=1), axis=0))
    while heap and left > wanted:
        _, a, b, age_a, age_b, place = heapq.heappop(heap)
        if (age[a], age[b]) != (age_a, age_b) or not allowed(points, faces, around, a, b, place):
            continue
        gone = around[a] & around[b]
        alive[list(gone)], left = False, left - len(gone)
        for v in np.unique(faces[list(gone)]).tolist():
            around[v] -= gone
        rows = list(around[b])
        faces[rows] = np.where(faces[rows] == b, a, faces[rows])
        around[a], around[b] = around[a] | around[b], set()
        points[a], q[a] = place, q[a] + q[b]
        age[a], age[b] = age[a] + 1, age[b] + 1
        near = np.unique(faces[list(around[a])])
        offer(np.stack(np.broadcast_arrays(a, near[near != a]), axis=1))
    used, faces = np.unique(faces[alive], return_inverse=True)
    return Mesh(points[used], faces.reshape(-1, 3))
```

Python loops are slow. For large meshes, there is a compiled tool with the same idea, called [fast-simplification](https://github.com/pyvista/fast-simplification). It is optional: `uv sync --group geometry` installs it. We let it do the first, rough part, and finish with our own version, which is more careful.

We also need an honest number for the damage. We put random points on both surfaces and measure how far away the other surface is. The average tells us about the whole shape, and the largest value about the worst spot.

```python
def simplify(mesh: Mesh, wanted: int) -> Mesh:
    """A mesh with about `wanted` triangles. A closed mesh stays closed."""
    if len(mesh.faces) <= wanted:
        return mesh
    if len(mesh.faces) > 20 * wanted:
        try:
            from fast_simplification import simplify as fast
        except ImportError:
            return collapse_edges(mesh, wanted)  # slower, same goal
        share = 1 - 4 * wanted / len(mesh.faces)
        points, faces = fast(mesh.vertices.astype(np.float32), mesh.faces.astype(np.int32), share)
        rough = Mesh(points.astype(float), faces.astype(np.int64))
        mesh = rough if mesh_is_closed(rough) or not mesh_is_closed(mesh) else mesh
    return collapse_edges(mesh, wanted)
```

To be fast, `to_surface` looks only at triangles in the neighborhood. The distance to the nearest corner tells how far it has to look, because the surface cannot be farther away than that.

```python
def to_surface(points: torch.Tensor, mesh: Mesh) -> torch.Tensor:
    """The exact distance from each point (count, 3) to a mesh."""
    vertices = torch.as_tensor(mesh.vertices, dtype=points.dtype)
    corners, out = vertices[torch.as_tensor(mesh.faces)], torch.zeros(len(points))
    low, high = corners.amin(dim=1), corners.amax(dim=1)
    room = ((points + 0.5) * 4).floor() @ torch.tensor([100.0, 10.0, 1.0])
    for number in room.unique():
        chosen = room == number
        some = points[chosen]
        reach = torch.cdist(some, vertices).amin(dim=1).max()
        near = (low <= some.amax(0) + reach) & (high >= some.amin(0) - reach)
        few = Mesh(mesh.vertices, mesh.faces[near.all(dim=1).numpy()])
        out[chosen] = mesh_distance(some, few)
    return out


def surface_gap(a: Mesh, b: Mesh, count: int = 1500) -> dict[str, float]:
    """How far two surfaces lie apart, in percent of the longest side of our cube."""
    gaps = [
        to_surface(mesh_points(one, count, seeded(0, i))[0], other)
        for i, (one, other) in enumerate(((a, b), (b, a)))
    ]
    every = 100 * torch.cat(gaps)
    return {"average": every.mean().item(), "worst": every.max().item()}
```

How few triangles are enough? We try four sizes.

```python
import time

from flow3d.core.pictures import draw_mesh, make_sheet
from flow3d.core.show import show
from flow3d.geometry.simplify import simplify, surface_gap

small, pictures = {}, [np.asarray(draw_mesh(tidy, 220))]
print(f"{'triangles':>10}{'seconds':>9}{'average gap':>13}{'worst gap':>11}{'closed':>8}")
for wanted in (4000, 1000, 300, 60):
    start = time.perf_counter()
    small[wanted] = simplify(tidy, wanted)
    seconds, gap = time.perf_counter() - start, surface_gap(tidy, small[wanted])
    print(f"{len(small[wanted].faces):>10,}{seconds:>9.1f}{gap['average']:>12.2f}%"
          f"{gap['worst']:>10.2f}%{mesh_is_closed(small[wanted])!s:>8}")  # fmt: skip
    pictures.append(np.asarray(draw_mesh(small[wanted], 220)))
rows = [(f"{len(tidy.faces):,} triangles, then 4000, 1000, 300 and 60", np.stack(pictures))]
show(make_sheet(rows), "simpler", "The same chair with fewer and fewer triangles")
```

Expected output:

```text
 triangles  seconds  average gap  worst gap  closed
     4,000      0.7        0.01%      0.05%    True
     1,000      0.9        0.04%      0.32%    True
       300      0.8        0.12%      0.80%    True
        60      0.8        1.59%      9.64%    True
```

![The same chair with fewer and fewer triangles](expected/images/simpler.png)

With 1,000 triangles the chair looks nearly the same, and the bumps are even smaller. With 60, the legs end in points. The right number depends on the use. A phone game wants a few hundred triangles for a chair, a film wants many thousands.

## Dense triangles are not artist topology

Let us be honest about the result. Our mesh is *small and closed*, but it does not look like the work of an artist. The word for the pattern of the triangles is **topology**. Look at both in a 3D program with the lines switched on:

| | Our mesh | The mesh of an artist |
|---|---|---|
| Basic piece | Triangles in every direction | Mostly four-sided pieces in clean rows |
| Edges | Close to the real edge, a little crooked | Exactly on the edge |
| Bending, such as an arm | Folds in ugly ways | Extra rows where it bends |
| Changing it by hand | Hard | Easy: rows can be selected and moved |
| Good for | Viewing, games with static objects, 3D printing | Animation, and further work by people |

So do not promise "ready for production" when you export a generated shape. These tools can bring you closer:

| Tool | Idea | Good to know |
|---|---|---|
| [Instant Meshes](https://github.com/wjakob/instant-meshes), [QuadriFlow](https://github.com/hjwdzh/QuadriFlow) | Classic: cover the surface with an even pattern of four-sided pieces | Free, no training. Thin parts can suffer |
| [TreeMeshGPT](https://github.com/sail-sg/TreeMeshGPT), [LATO.2](https://github.com/LoHhhha/LATO.2) | Learned: a model builds a mesh with few pieces, as an artist would | Open licenses. Limited to a certain number of triangles |
| [Meshtron](https://arxiv.org/abs/2412.09548) | Learned: writes a mesh like a text, piece by piece | A paper with many good ideas |

[MeshAnything V2](https://github.com/buaacyw/MeshAnythingV2) is well known too, but its license forbids commercial use.

## Step 3: unfold the surface

The materials should go into a picture, the *texture*. The file then needs to know which point of the picture belongs to which point of the surface. So each corner gets two more numbers, u and v: its place in the picture. Finding them is called **unwrapping**.

Think of a cardboard box. You cut it along some edges, and it lies flat. Each flat piece is called a *chart*. Nothing may overlap, or two parts of the object would share the same paint.

Our method unfolds any shape like a box:

1. Each triangle looks mainly in one of six directions: left, right, up, down, front or back.
2. Neighbors with the same direction form one chart.
3. Each chart is pressed flat along its direction.
4. All charts are laid side by side into the picture.

```python
import numpy as np

from flow3d.core.conventions import Mesh

WAYS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)


def neighbor_pairs(faces: np.ndarray) -> np.ndarray:
    """All pairs of triangles that share an edge, (count, 2)."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    order = np.lexsort(edges.T)
    same = (edges[order[1:]] == edges[order[:-1]]).all(axis=1)
    return np.stack([order[:-1][same], order[1:][same]], axis=1) % len(faces)


def find_charts(mesh: Mesh, rounds: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """The direction (0 to 5) and the chart number of every triangle."""
    a, b, c = np.moveaxis(mesh.vertices[mesh.faces], 1, 0)
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
    p, q = neighbor_pairs(mesh.faces).T
    fits = normal @ WAYS.T
    way = fits.argmax(axis=1)
    for _ in range(rounds):  # follow the neighbors, when the direction still fits well
        votes = np.where(fits > 0.5, 0.5 * fits, -9.0)
        np.add.at(votes, (p, way[q]), 1.0)
        np.add.at(votes, (q, way[p]), 1.0)
        way = votes.argmax(axis=1)
    joined = way[p] == way[q]
    p, q, chart = p[joined], q[joined], np.arange(len(mesh.faces))
    while (chart[p] != chart[q]).any():  # the smallest number spreads through each chart
        low = np.minimum(chart[p], chart[q])
        for side in (p, q):
            np.minimum.at(chart, chart[side].copy(), low)
        chart = chart[chart]
    return way, np.unique(chart, return_inverse=True)[1]
```

Packing is like filling shelves. We sort the charts by height and place them in rows. How large may they be? We try a scale, see if everything fits, and move closer to the best scale from both sides.

Between two charts we leave a gap of some pixels. We will see soon why it matters.

```python
def pack(sizes: np.ndarray, size: int, gap: int = 6) -> tuple[np.ndarray, float]:
    """Places (count, 2) for rectangles in a square picture, and the scale in pixels."""
    order = np.argsort(-sizes[:, 1])

    def shelves(scale: float) -> np.ndarray | None:
        """Places in rows from top to bottom, or None when it does not fit."""
        places, x, y, tall = np.zeros_like(sizes), 0.0, 0.0, 0.0
        for i in order:
            wide, high = sizes[i] * scale + gap
            if x + wide > size:  # the row is full: start the next one
                x, y, tall = 0.0, y + tall, 0.0
            places[i] = x, y
            x, tall = x + wide, max(tall, high)
            if x > size or y + tall > size:
                return None
        return places

    low, high = 0.0, size / sizes.max()
    for _ in range(18):
        middle = (low + high) / 2
        low, high = (low, middle) if shelves(middle) is None else (middle, high)
    return shelves(low) + gap / 2, low


def unwrap(mesh: Mesh, size: int = 1024) -> tuple[np.ndarray, int]:
    """The place of every corner in the picture, (triangles, 3, 2) from 0 to 1. Also the charts."""
    way, chart = find_charts(mesh)
    axes = np.array([[2, 1], [0, 2], [0, 1]])[way // 2]  # the two directions that stay
    flat = np.take_along_axis(mesh.vertices[mesh.faces], axes[:, None], axis=2)
    count = chart.max() + 1
    low, high = np.full((count, 2), np.inf), np.full((count, 2), -np.inf)
    np.minimum.at(low, chart, flat.min(axis=1))
    np.maximum.at(high, chart, flat.max(axis=1))
    lying = (high - low)[:, 1] > (high - low)[:, 0]  # turn tall charts on their side
    flat = np.where(lying[chart][:, None, None], (flat - low[chart][:, None])[..., ::-1],
                    flat - low[chart][:, None])  # fmt: skip
    sizes = np.where(lying[:, None], (high - low)[:, ::-1], high - low)
    places, scale = pack(sizes, size)
    return (flat * scale + places[chart][:, None]) / size, int(count)
```

Our method is easy to follow, but it cuts often and wastes some space. The free tool [xatlas](https://github.com/jpcy/xatlas) makes fewer and larger charts. It is part of the optional `geometry` group. Both give the same kind of answer, so the next steps do not care.

```python
def unwrap_with_xatlas(mesh: Mesh, size: int = 1024) -> tuple[np.ndarray, int]:
    """The same answer from the tool xatlas, which must be installed."""
    import xatlas

    atlas = xatlas.Atlas()
    atlas.add_mesh(mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32))
    options = xatlas.PackOptions()
    options.resolution, options.padding = size, 4
    atlas.generate(pack_options=options)
    _, corners, places = atlas[0]
    return np.asarray(places)[np.asarray(corners).astype(np.int64)], atlas.chart_count
```

Let us look at the unfolded chair. Every color is one chart.

```python
from PIL import Image, ImageDraw

from flow3d.geometry.unwrap import find_charts, unwrap

low_poly = small[1000]
places, count = unwrap(low_poly, 512)
chart = find_charts(low_poly)[1]
colors = np.random.default_rng(1).integers(90, 230, (count, 3))
flat = Image.new("RGB", (512, 512), (246, 246, 248))
draw = ImageDraw.Draw(flat)
for corners, c in zip(places * 512, chart, strict=True):
    draw.polygon([tuple(p) for p in corners], fill=tuple(colors[c].tolist()), outline=(60, 60, 70))
used = (np.asarray(flat) != (246, 246, 248)).any(axis=-1).mean()
print(f"{count} charts, {used:.0%} of the picture is used")
show(flat, "unfolded", "The unfolded chair: flat pieces in rows, each in its own color")
```

Expected output:

```text
49 charts, 47% of the picture is used
```

![The unfolded chair: flat pieces in rows, each in its own color](expected/images/unfolded.png)

## Step 4: bake the materials

Now every pixel of the texture belongs to a point on the surface. We ask our field for the material at this point, and write it into the pixel. This is called *baking*.

Three details decide if it looks good:

- **Linear or sRGB?** The standard wants the base color in sRGB. Roughness and metalness stay linear.
- **Two pictures.** One holds the base color. The other one holds roughness in green and metalness in blue. That is the rule of our file format.
- **The gap.** A viewer mixes neighboring pixels. At the border of a chart, it would mix in the empty background. That makes thin lines on the object, called *seams*. So we let the colors run over the border into the gap.

```python
import math

import numpy as np
import torch
import torch.nn.functional as F

from flow3d.core.conventions import Mesh
from flow3d.core.pictures import view_axes
from flow3d.geometry.lighting import AWAY, ZOOM, light_up
from flow3d.geometry.render import cover


def bleed(picture: torch.Tensor, known: torch.Tensor, steps: int = 8) -> torch.Tensor:
    """Let the colors (size, size, channels) run over the border of the known pixels."""
    values = (picture * known[..., None]).permute(2, 0, 1)[:, None]
    mask, window = known[None, None].float(), torch.ones(1, 1, 3, 3)
    for _ in range(steps):
        total, count = F.conv2d(values, window, padding=1), F.conv2d(mask, window, padding=1)
        values = torch.where(mask > 0, values, total / count.clamp(min=1))
        mask = (count > 0).float()
    middle = picture[known].mean(dim=0)[:, None, None, None]  # far away: any calm color
    return torch.where(mask > 0, values, middle)[:, 0].permute(1, 2, 0)
```

The renderer of chapter 02 has a function `cover`. It tells which pixels a flat triangle covers. We use it here for the picture of the unfolded surface. So each pixel learns its triangle, and from the three corners its place in the world.

```python
def bake(mesh: Mesh, places: np.ndarray, paint_at, size: int = 1024) -> tuple[torch.Tensor, float]:
    """The materials as a picture (size, size, 5), and the share of pixels claimed twice.

    `paint_at(points)` gives (count, 5): linear color, roughness and metalness.
    """
    flat = torch.as_tensor(places, dtype=torch.float32) * size
    corners = torch.as_tensor(mesh.vertices[mesh.faces], dtype=torch.float32)
    face, row, column, weight = cover(flat, size)
    points = (corners[face] * weight[..., None]).sum(1)
    picture, claims = torch.zeros(size, size, 5), torch.zeros(size, size)
    picture[row, column] = paint_at(points).float()
    inside = (weight > 1e-3).all(dim=-1)  # the border between two triangles belongs to both
    claims.index_put_((row[inside], column[inside]), torch.ones(()), accumulate=True)
    known = torch.zeros(size, size, dtype=torch.bool)
    known[row, column] = True
    twice = (claims > 1).sum() / known.sum()
    return bleed(picture, known), twice.item()
```

To check the texture, we need a small viewer that uses *only* the triangles and the picture, as every other program will do. It is the renderer of chapter 02 with one more step: each pixel looks up its color in the texture.

```python
def textured_photo(mesh: Mesh, places, normals, texture, light="noon", turn=35.0, tilt=25.0,
                   size=128) -> torch.Tensor:  # fmt: skip
    """A linear photo with a mask, (size, size, 4). It knows only what the file contains.

    places: (triangles, 3, 2). normals: (triangles, 3, 3). texture: (pixels, pixels, 5).
    """
    axes = view_axes(turn, tilt)
    corners = torch.as_tensor(mesh.vertices[mesh.faces], dtype=torch.float32)
    seen = corners @ axes.T
    deep = AWAY - seen[..., 2]
    flat = torch.stack([seen[..., 0], -seen[..., 1]], dim=-1) / deep[..., None] * ZOOM + 0.5
    face, row, column, weight = cover(flat * size, size)
    near = 1 / (weight / deep[face]).sum(-1)
    pixel = row * size + column
    front = torch.full((size * size,), math.inf).scatter_reduce(0, pixel, near, "amin")
    first = near == front[pixel]
    face, pixel = face[first], pixel[first]
    share = (weight[first] / deep[face] * near[first][:, None])[..., None]  # weights in the world

    def blend(values) -> torch.Tensor:
        """The value of each pixel from the three corners of its triangle."""
        return (torch.as_tensor(values, dtype=torch.float32)[face] * share).sum(1)

    points, spot = blend(corners), (blend(places) * len(texture)).long().clamp(0, len(texture) - 1)
    eye = F.normalize(AWAY * axes[2] - points, dim=-1)
    paint = texture[spot[:, 1], spot[:, 0]]
    color = light_up(paint, F.normalize(blend(normals), dim=-1), eye, light)
    photo = torch.zeros(size * size, 4)
    photo[pixel] = torch.cat([color, torch.ones(len(color), 1)], dim=-1)
    return photo.view(size, size, 4)
```

The viewer also needs to know in which direction the surface looks at each corner: the *normals*. For a round leg, neighbors should share a normal, and the leg looks smooth. For the edge of a table top, they must not, or the edge looks like soft butter. So we average only over triangles that differ by less than 40 degrees.

```python
import io
import json
import struct
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from flow3d.core.conventions import Mesh, linear_to_srgb
from flow3d.core.stages import Decoder, Field, register
from flow3d.core.surface import grid_to_mesh
from flow3d.geometry.bake import bake
from flow3d.geometry.cleanup import cleanup
from flow3d.geometry.simplify import simplify, surface_gap
from flow3d.geometry.unwrap import unwrap, unwrap_with_xatlas


def corner_normals(mesh: Mesh, sharp: float = 40.0) -> np.ndarray:
    """A direction for each corner of each triangle, (triangles, 3, 3). Sharp edges stay sharp."""
    a, b, c = np.moveaxis(mesh.vertices[mesh.faces], 1, 0)
    large = np.cross(b - a, c - a)  # longer for larger triangles, so they count more
    unit = large / np.maximum(np.linalg.norm(large, axis=1, keepdims=True), 1e-20)
    point = mesh.faces.ravel()
    order, count = np.argsort(point, kind="stable"), np.bincount(point)
    start, many = np.cumsum(count) - count, count[point]
    mine = np.repeat(np.arange(len(point)), many)  # all pairs of corners in the same place
    step = np.arange(len(mine)) - np.repeat(np.cumsum(many) - many, many)
    other = order[start[point[mine]] + step]
    close = (unit[mine // 3] * unit[other // 3]).sum(1) > np.cos(np.radians(sharp))
    total = np.zeros((len(point), 3))
    np.add.at(total, mine[close], large[other[close] // 3])
    total /= np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-20)
    return np.where((total == 0).all(1, keepdims=True), [0.0, 1.0, 0.0], total).reshape(-1, 3, 3)
```

Bake the chair and look at it in two lights. The upper row asks our field directly. The lower row uses only the small mesh and its texture.

```python
from flow3d.core.conventions import linear_to_srgb
from flow3d.geometry.bake import bake, textured_photo
from flow3d.geometry.export_glb import corner_normals
from flow3d.geometry.lighting import color_error, develop, take_photo


def chair_paint(points: torch.Tensor) -> torch.Tensor:
    """The true material of the toy chair."""
    return materials(chair, points[None])[0]


texture, twice = bake(low_poly, places, chair_paint, 512)
normals = corner_normals(low_poly)
print(f"pixels that two triangles claim: {twice:.2%}")
true, ours = [], []
for light in ("noon", "evening"):
    for turn in (35.0, 215.0):
        true.append(take_photo(tidy, chair_paint, light, turn, size=200))
        ours.append(textured_photo(low_poly, places, normals, texture, light, turn, size=200))
error = np.mean([color_error(a, b) for a, b in zip(true, ours, strict=True)])
print(f"color error between both rows: {error:.1f} (below 2, hardly anybody sees it)")
rows = [(f"asked directly, {len(tidy.faces):,} triangles", torch.stack([develop(p) for p in true])),
        (f"from the texture, {len(low_poly.faces):,} triangles",
         torch.stack([develop(p) for p in ours]))]  # fmt: skip
rows = [(words, pictures.numpy()) for words, pictures in rows]
show(make_sheet(rows), "baked", "The chair from both sides in two lights, before and after baking",
     exact=True)  # fmt: skip
```

Expected output:

```text
pixels that two triangles claim: 0.00%
color error between both rows: 0.8 (below 2, hardly anybody sees it)
```

![The chair from both sides in two lights, before and after baking](expected/images/baked.png)

## Step 5: write the file

Which file type? We use **glTF binary** (GLB), the packed form of an open standard. Browsers, game engines and 3D programs read it, and it holds everything in one file. It also has the same axes as our project, so nothing has to be turned.

A GLB file is surprisingly simple. It has two blocks:

1. A text in the form of JavaScript Object Notation (JSON). It says what the file contains: meshes, materials, pictures.
2. One long row of bytes with all numbers and pictures. The text says where each part begins.

We write it by hand, so that nothing stays a mystery. First, the numbers. Corners that agree in place, direction and texture are stored once.

```python
def as_png(picture: torch.Tensor) -> bytes:
    """A picture with values from 0 to 1 as the content of a PNG file."""
    out = io.BytesIO()
    Image.fromarray((picture * 255).round().byte().numpy()).save(out, "PNG", optimize=True)
    return out.getvalue()


def unique_corners(mesh: Mesh, places, normals) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """The numbers of each different corner, and three corner numbers for each triangle."""
    parts = {"POSITION": mesh.vertices[mesh.faces], "NORMAL": normals}
    if places is not None:
        parts["TEXCOORD_0"] = places
    table = np.concatenate([p.reshape(-1, p.shape[-1]) for p in parts.values()], axis=1)
    _, first, row = np.unique(table.round(6), axis=0, return_index=True, return_inverse=True)
    corners = {n: p.reshape(-1, p.shape[-1])[first].astype("<f4") for n, p in parts.items()}
    return corners, row.reshape(-1).astype("<u4")
```

Then the text block, and both together. The label `generated` in the file tells everybody that a model made this object. Our page about [responsible use](../../docs/responsible-use.md) explains why we add it.

```python
def glb(mesh: Mesh, normals, places=None, texture=None, facts: dict | None = None) -> bytes:
    """The content of a .glb file. Without a texture, the object gets one calm blue."""
    corners, index = unique_corners(mesh, places, normals)
    body, views, accessors = b"", [], []

    def add(content: bytes) -> int:
        """Append bytes, and return the number of their view. Parts start at a multiple of 4."""
        nonlocal body
        views.append({"buffer": 0, "byteOffset": len(body), "byteLength": len(content)})
        body += content + b"\0" * (-len(content) % 4)
        return len(views) - 1

    for name, values in (corners | {"index": index}).items():
        view = add(values.tobytes())
        views[view]["target"] = 34963 if name == "index" else 34962  # triangles, or corners
        kind = {1: "SCALAR", 2: "VEC2", 3: "VEC3"}[1 if values.ndim == 1 else values.shape[1]]
        number = 5125 if name == "index" else 5126  # whole numbers, or decimals
        accessors.append({"bufferView": view, "componentType": number, "count": len(values),
                          "type": kind})  # fmt: skip
        if name == "POSITION":  # the standard asks for the outer box
            accessors[-1] |= {"min": values.min(0).tolist(), "max": values.max(0).tolist()}
    paint, extra = {"baseColorFactor": [0.09, 0.27, 0.67, 1.0], "metallicFactor": 0.0}, {}
    if texture is not None:
        blank = torch.zeros_like(texture[..., 3])
        pictures = (linear_to_srgb(texture[..., :3]),
                    torch.stack([blank, texture[..., 3], texture[..., 4]], -1))  # fmt: skip
        images = [{"bufferView": add(as_png(p)), "mimeType": "image/png"} for p in pictures]
        paint = {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1}}
        extra = {"images": images, "textures": [{"source": 0}, {"source": 1}]}
    return pack_glb(corners, accessors, views, paint, extra, body, facts or {})
```

The last function adds the fixed parts of the text and the headers.

```python
def pack_glb(corners, accessors, views, paint, extra, body: bytes, facts: dict) -> bytes:
    """The text block and the byte block, each with its length and its name."""
    names = {name: i for i, name in enumerate(corners)}
    text = {
        "asset": {"version": "2.0", "generator": "flow3d-from-scratch",
                  "extras": {"generated": True} | facts},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "object"}],
        "meshes": [{"primitives": [{"attributes": names, "indices": len(corners), "material": 0}]}],
        "materials": [{"name": "surface", "pbrMetallicRoughness": paint}],
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(body)}],
    } | extra  # fmt: skip
    words = json.dumps(text, separators=(",", ":")).encode()
    words += b" " * (-len(words) % 4)
    blocks = struct.pack("<II", len(words), 0x4E4F534A) + words  # the name spells "JSON"
    blocks += struct.pack("<II", len(body), 0x004E4942) + body  # and this one "BIN"
    return struct.pack("<4sII", b"glTF", 2, 12 + len(blocks)) + blocks
```

Write the chair, and read it back with another program: the library *trimesh*. It knows nothing about our code. If it finds the right colors at the right places, the file is good.

```python
import trimesh

from flow3d.core.show import folder
from flow3d.geometry.export_glb import glb

path = folder() / "chair.glb"
path.write_bytes(glb(low_poly, normals, places, texture))
back = trimesh.load_scene(path).to_mesh()
spot = (back.visual.uv * [1, -1] + [0, 1]) * 512  # trimesh turns the picture upside down
seen = np.asarray(back.visual.material.baseColorTexture)[spot[:, 1].astype(int) % 512,
                                                         spot[:, 0].astype(int) % 512]  # fmt: skip
wanted = linear_to_srgb(chair_paint(torch.tensor(back.vertices, dtype=torch.float32))[:, :3]) * 255
share = (np.abs(seen[:, :3] - wanted.numpy()).max(axis=1) < 12).mean()
print(f"{path.stat().st_size / 1e6:.2f} MB, {len(back.faces):,} triangles")
print(f"corners with the right color: {share:.0%}")
```

Expected output:

```text
0.07 MB, 1,000 triangles
corners with the right color: 98%
```

A few corners lie exactly where two materials meet. There, both colors are right.

Now try it yourself. Open the file in the browser with our viewer, or load it into a program such as [Blender](https://www.blender.org/). The website of the standard also has a [checker](https://github.khronos.org/glTF-Validator/) that tests every number of a file.

```bash
uv run flow3d view chapters/ch16_clean_mesh/output/chair.glb
```

## All steps as one decoder

Our pipeline has a stage for this: the decoder. It gets a field and writes a file. The new one is called `clean_mesh`. It also remembers some facts, so that we always see what the export has changed.

```python
@register("decoder", "clean_mesh")
class CleanMesh(Decoder):
    """Marching cubes, cleanup, fewer triangles, a texture and a .glb file."""

    def __init__(self, settings):
        self.wanted, self.size = settings.decoder.faces, settings.decoder.texture
        self.facts: dict = {}  # what the last export did

    def export(self, field: Field, path: Path) -> Path:
        """Save the first shape of a field."""
        raw = grid_to_mesh(field.values[0])
        if len(raw.faces) == 0:
            raise ValueError("this shape is empty: no cell lies inside it")
        dense, repairs = cleanup(raw)
        mesh = simplify(dense, self.wanted)
        gap = surface_gap(dense, mesh) if mesh is not dense else {"average": 0.0, "worst": 0.0}
        self.facts = {"triangles before": len(dense.faces), "triangles": len(mesh.faces),
                      "average gap in %": round(gap["average"], 3),
                      "worst gap in %": round(gap["worst"], 2)}  # fmt: skip
        places = texture = None
        if field.materials(torch.zeros(1, 1, 3)) is not None:
            places, charts = self.unfold(mesh)
            texture, _ = bake(mesh, places, lambda p: field.materials(p[None])[0], self.size)
            self.facts["charts"] = charts
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(glb(mesh, corner_normals(mesh), places, texture, self.facts))
        self.facts["repairs"] = repairs
        return path

    def unfold(self, mesh: Mesh) -> tuple[np.ndarray, int]:
        """xatlas when it is installed, otherwise our own method."""
        try:
            return unwrap_with_xatlas(mesh, self.size)
        except ImportError:
            return unwrap(mesh, self.size)
```

The pipeline can use it by name. We test it with twelve toys. For each file we ask three things: is the surface closed, is the number of triangles right, and how far did the surface move?

```python
from flow3d.core.conventions import read_mesh
from flow3d.core.settings import load
from flow3d.core.stages import GridField, build
from flow3d.data.clean import weld

settings = load("configs/smoke.toml")
decoder = build("decoder", settings.decoder.name, settings)
many = random_furniture(12, 21)


class Toys(GridField):
    """Toy furniture that knows its materials from formulas."""

    def materials(self, points: torch.Tensor) -> torch.Tensor:
        """The material at any points."""
        return materials(many[self.extra["number"]], points)


toys = Toys(furniture_grids(many, SIDE), {"number": torch.arange(12)})
closed, facts, start = 0, [], time.perf_counter()
for i in range(len(toys)):
    path = decoder.export(toys[i], folder() / f"toy-{i:02d}.glb")
    closed += mesh_is_closed(weld(read_mesh(path), []))
    facts.append(decoder.facts)
seconds = (time.perf_counter() - start) / len(toys)
off = max(abs(f["triangles"] / settings.decoder.faces - 1) for f in facts)
print(f"{seconds:.1f} s for each file, closed: {closed} of {len(toys)}")
print(f"triangles before: {np.mean([f['triangles before'] for f in facts]):,.0f} on average")
print(f"triangles after:  {settings.decoder.faces:,} wanted, at most {off:.1%} away")
print(f"average gap: {np.mean([f['average gap in %'] for f in facts]):.2f}% of the longest side")
print(f"worst gap:   {max(f['worst gap in %'] for f in facts):.2f}%")
```

Expected output:

```text
1.1 s for each file, closed: 12 of 12
triangles before: 17,882 on average
triangles after:  1,000 wanted, at most 0.0% away
average gap: 0.02% of the longest side
worst gap:   0.56%
```

## Before and after

This table compares the end of our pipeline before and after this chapter. The numbers are from our recorded run.

| | Before | Now |
|---|---|---|
| Triangles for one toy | About 18,000 | 1,000, or any number you ask for |
| Distance between both surfaces | 0 | 0.02% of the longest side, on average |
| Loose pieces | Stay in the file | Removed and reported |
| Color, roughness, metalness | Only inside our code | In two pictures inside the file |
| Opens in other programs | Yes, in plain blue | Yes, with materials |

Is it good enough? The goals of this project are in [the list of targets](../../docs/targets.md).

## The script

`script.py` exports shapes from a finished run, for example from the one of chapter 15. The command `flow3d export` does the same and has more options:

```bash
uv run flow3d export --run runs/ch15 --format glb --faces 2000 --count 4
```

It prints the report for each file: triangles before and after, and how far the surface moved.

```python
import argparse
from pathlib import Path

from flow3d.core.pipeline import open_run
from flow3d.core.settings import load
from flow3d.core.stages import build


def main(argv: list[str] | None = None) -> list[Path]:
    """Turn new shapes of a finished run into clean files. Returns their paths."""
    parser = argparse.ArgumentParser(description="Export shapes as clean meshes")
    parser.add_argument("--run", type=Path, required=True, help="a finished run folder")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args(argv)
    pipeline, settings = open_run(args.run), load(args.config)
    decoder = build("decoder", settings.decoder.name, settings)
    shapes, _ = pipeline.sample(0, args.count)
    paths = []
    for i in range(args.count):
        paths.append(decoder.export(shapes[i], args.run / "exports" / f"shape-{i:02d}.glb"))
        print(paths[-1], decoder.facts)
    return paths
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| [Legs become thin or break, and round parts get corners](../../gallery/README.md#over_simplified) | Too few triangles for this shape | Ask for more triangles, and look at the worst gap in the report |
| [Thin lines run over the surface](../../gallery/README.md#texture_seams) | The texture has no color beyond the border of the charts | Let the colors run into the gap, and leave at least 4 pixels between charts |
| [The object is huge, tiny or lies on its side in another program](../../gallery/README.md#wrong_scale) | The other program expects another unit or another up direction | Set the unit when you load the file. Test with the "L" shape of chapter 02 |
| You look into the object from outside | The triangles are turned inside out | Turn them with `face_outward`, or practice it in [lab 5](../../labs/lab5_usable_assets/README.md) |
| The colors are too pale or too dark | Linear numbers were saved without the change to sRGB | Convert only the base color, never roughness or metalness |

## Going bigger

| | This chapter | Baseline | Pro size |
|---|---|---|---|
| Cells per side of the grid | 64 | 256 | 512 to 1024 |
| Triangles before | About 15,000 | About 500,000 | Several million |
| Triangles after | 1,000 | 20,000 | 50,000 and more |
| Texture | 512 pixels | 1024 pixels | 2048 to 4096 pixels |
| Tools | Our own code | fast-simplification first, then our code | The same steps on the graphics card, as in [CuMesh](https://github.com/JeffreyXiang/CuMesh) |

Many products add one more picture, the *normal map*. It stores the fine bumps of the dense mesh, so that the small one looks more detailed than it is.

## Recap

- A generated mesh needs five steps: clean, simplify, unfold, bake and write.
- An edge collapse is cheap when the surface hardly moves. Quadrics measure this.
- A texture needs a place for every corner, and a gap with color around every chart.
- Base color is saved as sRGB. Roughness and metalness stay linear.
- The result is a small, closed mesh of triangles. It is not the topology of an artist.

## Quiz

Answer first, then open the explanation.

**Question 1.** A corner lies in the middle of a flat table top. What does it cost to move it along the top?

- A. Nothing: it stays in the plane of all its triangles
- B. The square of the distance that it moves
- C. Always the same small price

<details><summary>Show the answer</summary>

- A is right. All its planes are the same one, and it does not leave it.
- B is wrong. Only the distance to the planes counts, not the way along them.
- C is wrong. The price depends on the planes of this corner.

Read again: [Step 2: fewer triangles](#step-2-fewer-triangles).

</details>

**Question 2.** Why do we add a tiny price for long edges?

- A. Long edges are always wrong
- B. On flat areas all prices are 0, and one corner would collect hundreds of neighbors
- C. It makes the shape more exact

<details><summary>Show the answer</summary>

- A is wrong. Long edges are fine, and flat areas should have them.
- B is right. Then every step gets slower. The tiny price keeps the triangles even.
- C is wrong. The shape becomes a tiny bit less exact. We do it for speed.

Read again: [Step 2: fewer triangles](#step-2-fewer-triangles).

</details>

**Question 3.** Which picture is saved in sRGB?

- A. The base color
- B. Roughness and metalness
- C. Both pictures

<details><summary>Show the answer</summary>

- A is right. The standard asks for sRGB colors and linear numbers for the rest.
- B is wrong. These are plain numbers, not colors. A change would make smooth things rough.
- C is wrong. Only colors are seen by eyes, so only they use sRGB.

Read again: [Step 4: bake the materials](#step-4-bake-the-materials).

</details>

**Question 4.** Thin bright lines appear where two charts meet. What is missing?

- A. More triangles
- B. Color in the gap around the charts
- C. A second light

<details><summary>Show the answer</summary>

- A is wrong. The lines are in the picture, not in the shape.
- B is right. The viewer mixes neighboring pixels, and finds the background there.
- C is wrong. The lines stay in every light.

Read again: [Step 4: bake the materials](#step-4-bake-the-materials).

</details>

**Question 5.** May we call our result ready for animation?

- A. Yes, because it is closed
- B. Yes, when it has enough triangles
- C. No: its triangles do not follow the form, so it bends badly

<details><summary>Show the answer</summary>

- A is wrong. Closed only means without holes.
- B is wrong. More triangles do not bring them into rows.
- C is right. Animation needs clean rows of pieces. That is an extra step.

Read again: [Dense triangles are not artist topology](#dense-triangles-are-not-artist-topology).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch16.e1 | warm-up | Calculate the price of a collapse |
| ch16.e2 | warm-up | Choose the right picture and color space for each material |
| ch16.e3 | core | Choose the number of triangles for a game |
| ch16.e4 | core | Find the parts of an edge list that make a mesh open |
| ch16.e5 | stretch | Read the text block of a GLB file |

## Further reading

- [Surface Simplification Using Quadric Error Metrics](https://www.cs.cmu.edu/~garland/Papers/quadrics.pdf): the paper behind step 2, short and clear.
- [The glTF 2.0 standard](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html): everything a file may contain. The overview at its start is enough for a first look.
- [glTF-Validator](https://github.com/KhronosGroup/glTF-Validator): tells you what is wrong with a file.
- [Quad remeshing explained](https://hwan-h-heo.github.io/blogs/posts/quad-remesh): how four-sided pieces are made.

**Next:** chapter 17 turns the same latent into Gaussian splats, a second way to show an object.
