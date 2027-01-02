<!-- GENERATED from main.py: edit main.py, not this file -->
# From Messy Models to Training Data

*Last verified: 2026-12-25.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch03_training_data/main.ipynb), or on your own computer.

**In one sentence:** Raw 3D files are full of holes, copies and unclear licenses, and this chapter turns them into clean training examples or rejects them with a reason.

**Everyday analogy:** A cook washes the vegetables before cooking. Some have a bad spot that can be cut out. Others go straight into the bin, and the cook can always say why.

## What you will build

A cleaning line for 3D models. A file goes in at one end. At the other end you get a training example, or one sentence that says why there is none. The same line works for eleven files and for a million.

![A file passes the license check, cleaning, copy check and split, and may be rejected at each of the first three](images/line.svg)

## At a glance

After this chapter you can:

- Decide from its license whether a 3D model may be used
- Repair a broken mesh, or give a clear reason to reject it
- Sample points, distances and pictures from a clean mesh
- Split shapes into training and test data without leaks

| | |
|---|---|
| Read first | chapter 01, chapter 02 |
| Reading time | about 55 minutes |
| Computing time | about 1 minute on a laptop without a GPU |
| In Google Colab | up to 5 minutes, measured with a T4 |
| With the exercises | about 3.5 hours (estimate) |
| Memory and disk | 2 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (required) |

## Where shapes come from, and may you use them?

Every 3D model was made by someone, and it belongs to them. A **license** says what others may do with it. This is the first question and not the last one, because no amount of cleaning can fix a missing license.

Large datasets make this confusing. Most of them are only *lists of links*. The list has one license, and each object on it has its own. An open list does not make its objects open.

| License of the object | May we train a model for any use? | Why |
|---|---|---|
| CC0 | Yes | The creator gave up all rights |
| CC-BY | Yes, with credit | Name the creator and link the license |
| MIT, Apache-2.0 | Yes, with the license text | Common for models inside code projects |
| CC-BY-SA | Not here | Works made from it may have to use the same license |
| CC-BY-NC | No | Not for commercial use |
| CC-BY-ND | No | No changed versions |
| Nothing written | No | Without a license, all rights stay with the creator |

This is a plain summary and not legal advice. The dataset table in [our resource list](../../docs/resources.md#5-datasets) names the license of each large dataset.

Some creators ask that their work is not used for training. Respect that, even if the license would allow it. A file `OPT_OUT.txt` with one object id per line is enough.

We keep the credits in one table, `CREDITS.csv`. The check reads one row of it.

```python
import csv
import tomllib
from pathlib import Path

ALLOWED = ("CC0-1.0", "CC-BY-3.0", "CC-BY-4.0", "MIT", "Apache-2.0", "ODC-BY-1.0")
CREDIT_COLUMNS = ("object_id", "title", "creator", "license", "link", "changes")


def read_credits(folder: Path) -> dict[str, dict] | None:
    """The rows of CREDITS.csv by object id, or None when there is no such file."""
    path = Path(folder) / "CREDITS.csv"
    if not path.exists():
        return None
    with open(path, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    missing = [c for c in CREDIT_COLUMNS if rows and c not in rows[0]]
    if missing:
        raise ValueError(f"{path} has no column {', '.join(missing)}")
    return {row["object_id"]: row for row in rows}


def read_opt_outs(folder: Path) -> set[str]:
    """Object ids whose creators do not want their work used for training."""
    path = Path(folder) / "OPT_OUT.txt"
    return set(path.read_text(encoding="utf-8").split()) if path.exists() else set()


def license_problem(credit: dict | None, opted_out: set[str] = frozenset()) -> str:
    """Why this object may not be used for training, or an empty text when it may."""
    if credit is None or not credit["license"].strip():
        return "no license is written down, so all rights stay with the creator"
    if credit["object_id"] in opted_out:
        return "the creator opted out"
    if credit["license"] not in ALLOWED:
        return f"the license {credit['license']} does not allow every use"
    if not credit["creator"].strip():
        return "the creator is unknown, so we cannot give credit"
    return ""
```

Our sample folder comes with a credit table. Let us ask about one chair, and about two cases that must fail.

```python
from pathlib import Path

from flow3d.data.credits import license_problem, read_credits

SAMPLES = Path("../../data/samples")
credits = read_credits(SAMPLES)
chair_credit = credits["chair"]
print("chair:          ", license_problem(chair_credit) or "fine")
print("same, but NC:   ", license_problem(chair_credit | {"license": "CC-BY-NC-4.0"}))
print("not in the list:", license_problem(credits.get("sofa")))
```

Expected output:

```text
chair:           fine
same, but NC:    the license CC-BY-NC-4.0 does not allow every use
not in the list: no license is written down, so all rights stay with the creator
```

A whole dataset needs a description too. This is called a **dataset card**. It answers the questions that you will ask yourself in a year: where did this come from, what was removed, and what is wrong with it? Cards live in `data/cards/`, and the next function checks them.

```python
CARD_FIELDS = ("id", "source_url", "revision", "license", "object_licenses", "commercial_use")
CARD_FIELDS += ("objects", "bytes", "categories", "filters", "split_rule", "known_problems")
CARD_FIELDS += ("alternative", "sample")


def read_card(path: Path) -> dict:
    """The fields of a dataset card: TOML between two lines of three plus signs."""
    parts = Path(path).read_text(encoding="utf-8").split("+++")
    if len(parts) < 3:
        raise ValueError(f"{path} must start with TOML between two +++ lines")
    return tomllib.loads(parts[1])


def card_problems(card: dict) -> list[str]:
    """Everything that is missing or not allowed in a dataset card."""
    out = [f"add {name}" for name in CARD_FIELDS if card.get(name) in (None, "", [], {})]
    if card.get("commercial_use") is not True:
        out.append("commercial_use must be true for data on the main path")
    for name in card.get("object_licenses", []):
        if name not in ALLOWED:
            out.append(f"the object license {name} is not on the allowed list")
    for name in ("objects", "bytes", "categories"):
        counts = card.get(name, {})
        if not isinstance(counts, dict) or not all(isinstance(n, int) for n in counts.values()):
            out.append(f"{name} must give a whole number for each group")
    return out
```

## What is wrong with real files

Look at two of our samples. The left one is clean. The right one is what you often get from the internet.

```python
from PIL import Image

from flow3d.core.conventions import read_mesh
from flow3d.core.metrics import mesh_is_closed
from flow3d.core.pictures import draw_mesh
from flow3d.core.show import show


def side_by_side(meshes: list, size: int = 220) -> Image.Image:
    """Several meshes in one picture."""
    sheet = Image.new("RGB", (size * len(meshes), size), "white")
    for i, one in enumerate(meshes):
        sheet.paste(draw_mesh(one, size), (i * size, 0))
    return sheet


whole, broken = read_mesh(SAMPLES / "chair.glb"), read_mesh(SAMPLES / "broken_chair.glb")
for name, one in (("chair", whole), ("broken chair", broken)):
    size = (one.vertices.max(0) - one.vertices.min(0)).max()
    print(f"{name}: {len(one.faces)} faces, size {size:.1f}, closed: {mesh_is_closed(one)}")
show(side_by_side([whole, broken]), "damage", "A clean chair, and the same chair with damage")
```

Expected output:

```text
chair: 108 faces, size 1.0, closed: True
broken chair: 112 faces, size 47.0, closed: False
```

![A clean chair, and the same chair with damage](expected/images/damage.png)

| Damage | Why it matters |
|---|---|
| Odd size and place | The network would have to learn every size separately |
| Loose corners | Each triangle has its own three points, so nothing is connected |
| Repeated faces | They count twice, and the inside becomes unclear |
| Turned faces | Inside and outside are swapped in places |
| Holes | There is no clear inside |

A mesh without any holes is called **watertight**. If you filled it with water, nothing would drip out. We need this, because "inside" must have a clear answer everywhere.

## Repair, one damage at a time

We start with loose corners. Points in the same place become one point. Then we drop triangles that have lost their area, or that come twice.

```python
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch

from flow3d.core.conventions import Mesh, cell_centers, normalize
from flow3d.core.metrics import mesh_is_closed
from flow3d.geometry.inside import signed_distance, winding_number
from flow3d.geometry.marching_cubes import marching_cubes
from flow3d.geometry.voxels import mesh_to_grid


def weld(mesh: Mesh, repairs: list[str]) -> Mesh:
    """Join points in the same place, then drop empty and repeated triangles."""
    size = np.ptp(mesh.vertices, axis=0).max() or 1.0
    place = np.round(mesh.vertices / size * 1e5).astype(np.int64)
    _, first, number = np.unique(place, axis=0, return_index=True, return_inverse=True)
    if len(first) < len(mesh.vertices):
        repairs.append(f"joined {len(mesh.vertices) - len(first)} loose corners")
    faces = number.reshape(-1)[mesh.faces]
    a, b, c = faces.T
    solid = faces[(a != b) & (b != c) & (c != a)]
    if len(solid) < len(faces):
        repairs.append(f"removed {len(faces) - len(solid)} triangles without area")
    _, keep = np.unique(np.sort(solid, axis=1), axis=0, return_index=True)
    if len(keep) < len(solid):
        repairs.append(f"removed {len(solid) - len(keep)} repeated triangles")
    return Mesh(mesh.vertices[first], solid[np.sort(keep)])
```

### Turned faces

Two neighbors share an edge. If both look outward, they walk along this edge in *opposite* directions. Draw two triangles next to each other and try it: one goes from A to B, and the other goes from B to A.

So we start at one triangle and visit its neighbors, then their neighbors, and so on. Whoever walks the same way as its neighbor is turned around. At the end all triangles agree. But they may all look inward, so we check the volume and turn the whole part if it is negative.

```python
def agree(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which triangles to turn so that all neighbors agree, and the connected part of each."""
    owners, rows = defaultdict(list), faces.tolist()
    for f, (a, b, c) in enumerate(rows):
        for u, v in ((a, b), (b, c), (c, a)):
            owners[min(u, v), max(u, v)].append((f, u < v))
    turn, part = np.zeros(len(faces), dtype=bool), np.full(len(faces), -1)
    for start in range(len(faces)):
        if part[start] >= 0:
            continue
        part[start], todo = start, [start]
        while todo:
            f = todo.pop()
            a, b, c = rows[f]
            for u, v in ((a, b), (b, c), (c, a)):
                shared = owners[min(u, v), max(u, v)]
                for g, way in shared if len(shared) == 2 else ():
                    if part[g] < 0:
                        turn[g] = turn[f] ^ (way == (u < v))  # the same way means: disagree
                        part[g] = start
                        todo.append(g)
    return turn, part
```

Each part now agrees with itself. The next function checks the volume of each part, and turns it if needed.

```python
def face_outward(mesh: Mesh, repairs: list[str]) -> Mesh:
    """Turn triangles so that all of them look outward."""
    turn, part = agree(mesh.faces)
    faces = np.where(turn[:, None], mesh.faces[:, ::-1], mesh.faces)
    for one in np.unique(part):
        chosen = part == one
        corners = mesh.vertices[faces[chosen]]
        a, b, c = np.moveaxis(corners - corners.mean(axis=(0, 1)), 1, 0)
        if np.einsum("ij,ij->", a, np.cross(b, c)) < 0:  # negative volume: it looks inward
            faces[chosen], turn[chosen] = faces[chosen][:, ::-1], ~turn[chosen]
    if turn.any():
        repairs.append(f"turned {turn.sum()} triangles outward")
    return Mesh(mesh.vertices, faces)
```

### Holes

In a closed mesh, every edge belongs to two triangles. An edge with only one triangle lies at the rim of a hole. We follow such edges until we are back at the start. Then we put a new point in the middle, and connect it to the whole rim.

This is only safe for small holes. For a large hole, a flat lid would be a wild guess about the shape. So we leave large holes open, and let the final check decide.

```python
def fill_holes(mesh: Mesh, repairs: list[str], widest: float = 0.6) -> Mesh:
    """Close holes up to a given width with a fan of triangles around the middle."""
    edges = {(u, v) for a, b, c in mesh.faces.tolist() for u, v in ((a, b), (b, c), (c, a))}
    following = defaultdict(list)
    for u, v in sorted(edges):
        if (v, u) not in edges:
            following[v].append(u)  # the lid walks along the rim the other way
    vertices, faces, holes = list(mesh.vertices), list(mesh.faces), 0
    while following:
        rim = [next(iter(following))]
        while rim[-1] in following and rim[-1] not in rim[:-1]:
            steps = following[rim[-1]]
            rim.append(steps.pop())
            if not steps:
                del following[rim[-2]]
        start = rim.index(rim[-1])  # where the loop begins
        if start == len(rim) - 1:
            continue  # the rim ends somewhere: this is not a loop
        for u, v in zip(rim[:start], rim[1 : start + 1], strict=True):
            following[u].append(v)  # this part belongs to another hole that touches here
        rim = rim[start:]
        corners = mesh.vertices[rim[:-1]]
        if np.ptp(corners, axis=0).max() > widest:
            continue  # too large to guess
        vertices.append(corners.mean(axis=0))
        faces += [[u, v, len(vertices) - 1] for u, v in zip(rim[:-1], rim[1:], strict=True)]
        holes += 1
    if holes:
        repairs.append(f"closed {holes} hole{'s' if holes > 1 else ''}")
    return Mesh(np.array(vertices), np.array(faces))
```

### When parts overlap: build the surface again

Many models are made of parts that are pushed into each other, such as a leg inside a seat. Each part is closed, but there are walls inside the object. The cure comes from chapter 02. We compute a distance grid, and marching cubes makes one new surface around everything.

Exact distances for all cells are slow. So we first use a coarse grid, and then compute exact values only near the surface.

```python
def distance_grid(mesh: Mesh, n: int) -> torch.Tensor:
    """Signed distances like `mesh_to_grid`, but exact only near the surface, and much faster."""
    if n < 32 or n % 4:
        return mesh_to_grid(mesh, n)
    m = n // 4
    coarse = mesh_to_grid(mesh, m)[None, None]
    smooth = torch.nn.functional.interpolate(coarse, size=(n, n, n), mode="trilinear")[0, 0]
    block = torch.nn.functional.interpolate(coarse, size=(n, n, n), mode="nearest")[0, 0]
    # A cell is at most 0.87 / m away from the center of its coarse cell.
    grid = block.sign() * smooth.abs().clamp(min=0.13 / m)
    near = block.abs() <= 1 / m
    grid[near] = signed_distance(cell_centers(n)[near], mesh)
    return grid
```

This cure has a price. The new surface has rounded edges, as you saw in chapter 02. So we use it only when we must.

## Keep or reject?

After the repairs, we test the result with the winding number on a small grid. A good mesh answers 0 or 1 everywhere. A value in between means that the point is neither clearly inside nor clearly outside.

| Test | Rejected when |
|---|---|
| Is there anything? | There are no triangles |
| Is there an inside? | Almost no cell has a winding number above one half |
| Is the inside clear? | More than 5% of the volume is unclear |
| Is it one object? | The largest piece holds less than 90% of the volume |

```python
@dataclass
class Cleaned:
    """A clean mesh, or None with the reason for the rejection."""

    mesh: Mesh | None
    repairs: list[str]
    reason: str = ""
    flags: dict = field(default_factory=dict)


def verdict(mesh: Mesh, cells: int = 24) -> tuple[str, float]:
    """Why a repaired mesh must be rejected (empty text: keep it), and its largest winding."""
    from skimage.measure import label

    wrap = winding_number(cell_centers(cells).reshape(-1, 3), mesh)
    full = wrap > 0.5
    unclear = ((wrap > 0.2) & (wrap < 0.8)).sum().item()
    if full.sum() < 8:
        return "it has almost no inside, so it is not a solid object", 0.0
    if unclear > 0.05 * full.sum():
        share = unclear / full.sum().item()
        return f"it is still open: {share:.0%} of its volume is unclear", 0.0
    piece = label(full.view(cells, cells, cells).numpy(), connectivity=1)
    sizes = np.bincount(piece[piece > 0])
    if sizes.max() < 0.9 * sizes.sum():
        return "it holds several separate objects", 0.0
    return "", wrap.max().item()
```

Now all steps in a row. The order matters: we can only find neighbors after the corners are joined, and only find holes after all faces agree.

```python
def clean(mesh: Mesh, grid: int = 64) -> Cleaned:
    """Repair a mesh and bring it to our size, or reject it with a reason."""
    if len(mesh.faces) == 0:
        return Cleaned(None, [], "the file has no triangles")
    repairs = []
    try:
        mesh = normalize(weld(mesh, repairs))[0]
    except ValueError as problem:
        return Cleaned(None, repairs, str(problem))
    if len(mesh.faces) == 0:
        return Cleaned(None, repairs, "all its triangles are empty")
    mesh = fill_holes(face_outward(mesh, repairs), repairs)
    reason, wrap = verdict(mesh)
    if reason:
        return Cleaned(None, repairs, reason)
    if not mesh_is_closed(mesh) or wrap > 1.5:
        mesh = normalize(marching_cubes(distance_grid(mesh, grid)))[0]
        repairs.append(f"built the surface again on a {grid} x {grid} x {grid} grid")
    return Cleaned(mesh, repairs, "", {"closed": mesh_is_closed(mesh), "repairs": len(repairs)})
```

Does it save our broken chair?

```python
from flow3d.data.clean import clean

result = clean(broken)
for repair in result.repairs:
    print("-", repair)
print("closed now:", mesh_is_closed(result.mesh), " faces:", len(result.mesh.faces))
show(side_by_side([broken, result.mesh]), "repair", "The broken chair before and after the repair")
```

Expected output:

```text
- joined 280 loose corners
- removed 6 repeated triangles
- turned 20 triangles outward
- closed 2 holes
closed now: True  faces: 112
```

![The broken chair before and after the repair](expected/images/repair.png)

And what about the hopeless files?

```python
for name in ("loose_triangles", "chair_and_lamp"):
    print(f"{name}: {clean(read_mesh(SAMPLES / f'{name}.glb')).reason}")
```

Expected output:

```text
loose_triangles: it has almost no inside, so it is not a solid object
chair_and_lamp: it holds several separate objects
```

## Sample what the network will see

Networks do not read meshes. They read points, distances and pictures. So we take samples from each clean mesh once, and store them.

### Work it out on paper

We want 700 points on two triangles. The first has legs of length 3 and 4 with a right angle, and the second has legs of 1 and 2.

1. Areas: 3 · 4 / 2 = 6, and 1 · 2 / 2 = 1. Together 7.
2. The first triangle gets 6/7 of the points, which is 600.
3. The second one gets 1/7, which is 100.

If we gave both the same number, the small triangle would be 6 times too crowded.

```python
import numpy as np
import torch

from flow3d.core.conventions import Mesh, cell_to_world
from flow3d.data.clean import distance_grid
from flow3d.geometry.inside import signed_distance
from flow3d.geometry.points import sample_surface


def areas(mesh: Mesh) -> np.ndarray:
    """The area of every triangle: half the length of the cross product of two sides."""
    a, b, c = np.moveaxis(mesh.vertices[mesh.faces], 1, 0)
    return np.linalg.norm(np.cross(b - a, c - a), axis=-1) / 2


def sharp_edges(mesh: Mesh, degrees: float = 30) -> np.ndarray:
    """Edges where the surface bends by more than an angle, as line pieces (count, 2, 3)."""
    a, b, c = np.moveaxis(mesh.vertices[mesh.faces], 1, 0)
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True).clip(min=1e-12)
    edges = np.sort(np.concatenate([mesh.faces[:, p] for p in ([0, 1], [1, 2], [2, 0])]), axis=1)
    face = np.tile(np.arange(len(mesh.faces)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))  # equal edges now stand side by side
    edges, face = edges[order], face[order]
    pair = np.flatnonzero((edges[1:] == edges[:-1]).all(axis=1))
    bend = (normal[face[pair]] * normal[face[pair + 1]]).sum(-1)
    return mesh.vertices[edges[pair[bend < np.cos(np.radians(degrees))]]]
```

Let us check the areas, and count the sharp edges of the chair.

```python
import numpy as np

from flow3d.core.conventions import Mesh
from flow3d.data.sample import areas, sharp_edges

corners = np.array([[0.0, 0, 0], [3, 0, 0], [0, 4, 0], [1, 0, 0], [0, 0, 2]])
two = Mesh(corners, np.array([[0, 1, 2], [0, 3, 4]]))
print("areas:", areas(two).tolist(), " points:", (700 * areas(two) / areas(two).sum()).tolist())
print("sharp edge pieces of the chair:", len(sharp_edges(result.mesh)))
```

Expected output:

```text
areas: [6.0, 1.0]  points: [600.0, 100.0]
sharp edge pieces of the chair: 70
```

Why do sharp edges get extra points? Because even spreading almost misses them. An edge has no area, so few points land close to it. Autoencoders then learn round corners. Extra points on the edges cure this.

Each training example holds five things:

| Name | What it is | Who needs it |
|---|---|---|
| Surface points and normals | Even samples on the surface | The encoder in chapter 09 |
| Sharp points | Samples on sharp edges | The encoder in chapter 09 |
| Query points and distances | Questions with answers: "how far is it from here?" | The loss of an autoencoder |
| Narrow band | The cells near the surface | Sparse voxels in chapter 13 |
| Views | Pictures from 8 sides | The photo input in chapter 11 |

Query points lie mostly near the surface, because that is where the details are. A **narrow band** keeps only the cells that touch the surface. All others are clearly inside or outside.

```python
def query_points(mesh: Mesh, count: int, generator: torch.Generator) -> tuple:
    """Points with their signed distance: half very near, a quarter near, a quarter anywhere."""
    base, _ = sample_surface(mesh, count, generator)
    push = torch.randn(count, 3, generator=generator)
    push[: count // 2] *= 0.01
    push[count // 2 : 3 * count // 4] *= 0.05
    points = (base + push).clamp(-0.5, 0.5)
    points[3 * count // 4 :] = torch.rand(count - 3 * count // 4, 3, generator=generator) - 0.5
    return points, signed_distance(points, mesh)
```

Next comes the narrow band. Then `describe` collects everything about one mesh.

```python
def narrow_band(mesh: Mesh, n: int) -> tuple:
    """Cells (K, 3) that may touch the surface, and the distance at their 8 corners (K, 8)."""
    centers = distance_grid(mesh, n)
    cells = torch.nonzero(centers.abs() <= 0.8661 / n)  # half of the diagonal of a cell
    corner = torch.tensor([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)])
    every, number = torch.unique(
        (cells[:, None] + corner).reshape(-1, 3), dim=0, return_inverse=True
    )
    values = signed_distance(cell_to_world(every, n) - 0.5 / n, mesh)
    return cells, values[number].view(-1, 8)


def describe(mesh: Mesh, seed: int, band: int = 32) -> dict[str, torch.Tensor]:
    """Everything a later chapter may want to know about one clean mesh."""
    random = torch.Generator().manual_seed(seed)
    points, normals = sample_surface(mesh, 4096, random)
    lines = torch.as_tensor(sharp_edges(mesh), dtype=torch.float32)
    sharp = torch.zeros(0, 3)
    if len(lines):  # longer edges get more points
        length = (lines[:, 1] - lines[:, 0]).norm(dim=-1)
        chosen = torch.multinomial(length, 1024, replacement=True, generator=random)
        share = torch.rand(1024, 1, generator=random)
        sharp = lines[chosen, 0] + share * (lines[chosen, 1] - lines[chosen, 0])
    where, distance = query_points(mesh, 8192, random)
    cells, corners = narrow_band(mesh, band)
    out = {"surface_points": points, "surface_normals": normals, "sharp_points": sharp}
    out |= {"query_points": where, "query_distance": distance}
    return out | {"cells": cells, "cell_distance": corners}
```

Here is one complete training example, and a look at its three kinds of points.

```python
from flow3d.core.plots import point_plot
from flow3d.data.sample import describe

example = describe(result.mesh, seed=0)
for name, values in example.items():
    print(f"{name:16} {tuple(values.shape)}")
print(f"the band keeps {len(example['cells']) / 32**3:.0%} of all cells")
side = [1, 0]
views = [(name, 4 * example[key][:, [2, 1]]) for name, key in
         (("surface points", "surface_points"), ("sharp points", "sharp_points"),
          ("query points", "query_points"))]
show(point_plot(views), "samples", "Three kinds of samples of the chair, seen from the side")
```

Expected output:

```text
surface_points   (4096, 3)
surface_normals  (4096, 3)
sharp_points     (1024, 3)
query_points     (8192, 3)
query_distance   (8192,)
cells            (2736, 3)
cell_distance    (2736, 8)
the band keeps 8% of all cells
```

![Three kinds of samples of the chair, seen from the side](expected/images/samples.png)

## Take pictures

In chapter 11, a photo will decide which shape comes out. For that we need pairs of a picture and a shape. We have no photos, so we draw them.

**Mitsuba** is a free renderer that follows light as in the real world, with soft shadows. It runs on the processor. If it is not installed, our own renderer from chapter 02 takes over. Both use the same cameras, so the outlines agree.

```python
import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import torch

from flow3d.core.conventions import Mesh, linear_to_srgb, write_mesh
from flow3d.core.pictures import view_axes
from flow3d.geometry.render import render

DISTANCE, ANGLE = 2.0, 40.0  # camera distance, and how wide it sees in degrees


def camera_angles(count: int) -> list[tuple[float, float]]:
    """Cameras around the object, by turns looking a little and a lot from above."""
    return [(35.0 + 360 * i / count, 15.0 if i % 2 else 30.0) for i in range(count)]
```

Mitsuba wants a description of the whole scene: a camera, a grey sky, a sun and our mesh. The sun shines from behind the camera, a little from the side.

```python
def with_mitsuba(mesh: Mesh, size: int, turn: float, tilt: float, quality: int = 32) -> np.ndarray:
    """One picture with real light, (size, size, 4), linear colors and a mask."""
    import mitsuba as mi

    mi.set_variant("scalar_rgb")  # this variant needs no extra system packages
    mi.set_log_level(mi.LogLevel.Error)
    right, up, toward = view_axes(turn, tilt).tolist()
    camera = mi.ScalarTransform4f().look_at([DISTANCE * t for t in toward], [0, 0, 0], [0, 1, 0])
    film = {"type": "hdrfilm", "width": size, "height": size, "pixel_format": "rgba"}
    paint = {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.09, 0.27, 0.67]}}
    sun = [-toward[i] - 0.5 * right[i] - 1.2 * up[i] for i in range(3)]
    with tempfile.TemporaryDirectory() as folder:
        path = write_mesh(Path(folder) / "shape.ply", mesh, up="y")
        scene = mi.load_dict({
            "type": "scene",
            "integrator": {"type": "path", "max_depth": 4, "hide_emitters": True},
            "sensor": {"type": "perspective", "fov": ANGLE, "to_world": camera, "film": film,
                       "sampler": {"type": "independent", "sample_count": quality}},
            "sky": {"type": "constant", "radiance": 0.7},
            "sun": {"type": "directional", "direction": sun, "irradiance": 1.8},
            "shape": {"type": "ply", "filename": str(path), "face_normals": True,
                      "paint": {"type": "twosided", "inner": paint}},
        })
        return np.array(mi.render(scene))
```

The next function chooses the tool and draws all views. It also saves the camera angles, because a later model must know where a picture was taken from.

```python
def render_views(mesh: Mesh, count: int = 8, size: int = 128, tool: str = "auto") -> dict:
    """Pictures from all around: "views" (count, size, size, 4) and "cameras" (count, 4).

    Each camera is (turn, tilt, distance, angle of view). `tool` is "mitsuba", "own" or "auto".
    """
    if tool == "auto":
        tool = "mitsuba" if importlib.util.find_spec("mitsuba") else "own"
    views, cameras = [], []
    for turn, tilt in camera_angles(count):
        if tool == "mitsuba":
            picture = torch.from_numpy(with_mitsuba(mesh, size, turn, tilt)).float()
            color, mask = linear_to_srgb(picture[..., :3]), picture[..., 3:].clamp(0, 1)
        else:
            drawn = render(mesh, size, turn, tilt, DISTANCE, ANGLE)
            color, mask = drawn["color"], drawn["mask"][..., None].float()
        views.append((torch.cat([color * (mask > 0), mask], dim=-1) * 255).round().byte())
        cameras.append([turn, tilt, DISTANCE, ANGLE])
    return {"views": torch.stack(views), "cameras": torch.tensor(cameras)}
```

Four pictures are enough to see that the cameras go around the chair.

```python
import torch

from flow3d.data.render_views import render_views

pictures = render_views(result.mesh, count=4, size=160)["views"].float() / 255
flat = pictures[..., :3] * pictures[..., 3:] + (1 - pictures[..., 3:])  # white background
row = (torch.cat(list(flat), dim=1) * 255).byte().numpy()
show(Image.fromarray(row), "views", "The repaired chair from four sides, with soft shadows")
```

![The repaired chair from four sides, with soft shadows](expected/images/views.png)

## Copies and the split

We test a model with shapes it has never seen. So we put some shapes aside, the **test split**. The others are the **training split**.

There is a trap. The internet is full of near copies: the same chair in another size, or with another color. If one copy is in training and the other in the test, the model gets a good grade for remembering. This is a **data leak**.

So we compare every pair of shapes with the overlap from chapter 00.

- Overlap above 0.9: the same object. We keep only the one that needed the fewest repairs.
- Overlap between 0.7 and 0.9: close relatives. We keep both, but always in the same split.

Relatives of relatives belong together too. If A is like B, and B is like C, then all three form one group.

```python
import hashlib

import torch


def groups(similar: torch.Tensor, limit: float) -> list[int]:
    """A group number for each shape. Shapes above the limit share a group, also in chains."""
    group = list(range(len(similar)))
    for i, j in torch.nonzero(similar.triu(diagonal=1) > limit).tolist():
        old, new = max(group[i], group[j]), min(group[i], group[j])
        group = [new if g == old else g for g in group]
    return group


def lucky_number(name: str) -> float:
    """A number in [0, 1) that depends only on the name, and is the same on every computer."""
    return int(hashlib.sha256(name.encode()).hexdigest()[:12], 16) / 16**12


def split(names: list[str], group: list[int], test_share: float = 0.2) -> list[str]:
    """Put each whole group into "train" or "test"."""
    first = {}
    for name, g in zip(names, group, strict=True):
        first.setdefault(g, name)  # the first name speaks for the group
    numbers = {g: lucky_number(name) for g, name in first.items()}
    test = {g for g, number in numbers.items() if number < test_share}
    if not test and len(numbers) > 1:
        test = {min(numbers, key=numbers.get)}  # a small folder still needs a test shape
    return ["test" if g in test else "train" for g in group]
```

Why do we use the name, and not a random number? Because the data will grow. With a number made from the name, old shapes stay in their split when new ones arrive.

## The whole line

Now we connect everything. `prepare` takes a folder and works through all files. One bad file must never stop the line, so problems are written down and not raised.

```python
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from flow3d.core.conventions import read_mesh, write_mesh
from flow3d.core.metrics import overlap_matrix
from flow3d.core.settings import SettingsError
from flow3d.core.stages import GridField, ShapeSource, register
from flow3d.data.clean import clean, distance_grid
from flow3d.data.credits import license_problem, read_credits, read_opt_outs
from flow3d.data.render_views import render_views
from flow3d.data.sample import describe
from flow3d.data.split import groups, split

ENDINGS = (".glb", ".gltf", ".obj", ".ply", ".stl", ".off")
```

The first function cleans every file. It returns one report row per file, and the clean meshes with their distance grids.

```python
def clean_folder(source: Path, grid: int, need_license: bool = True) -> tuple:
    """Clean every mesh of a file or folder. Returns report rows, meshes and distance grids."""
    source = Path(source)
    folder = source if source.is_dir() else source.parent
    files = sorted(f for f in folder.iterdir() if f.suffix.lower() in ENDINGS)
    files = files if source.is_dir() else [source]
    credits, opted_out = read_credits(folder) or {}, read_opt_outs(folder)
    rows, meshes, grids = [], {}, {}
    for file in files:
        credit = credits.get(file.stem)
        row = {"id": file.stem, "license": credit["license"] if credit else "unknown"}
        reason, repairs = license_problem(credit, opted_out) if need_license else "", []
        if not reason:
            try:
                result = clean(read_mesh(file))
                reason, repairs, meshes[file.stem] = result.reason, result.repairs, result.mesh
            except Exception as problem:  # a file that cannot be read must not stop the others
                reason = f"it cannot be read: {problem}"
        if not reason:
            grids[file.stem] = distance_grid(meshes[file.stem], grid)
        rows.append(row | {"kept": not reason, "reason": reason, "repairs": repairs})
    return rows, meshes, grids
```

The second function removes copies, makes the split and saves the results. With `pack=True` it also writes a **data pack**: one folder with everything that training needs.

```python
def drop_copies(rows: list[dict], grids: dict[str, torch.Tensor]) -> None:
    """Reject copies, and give the remaining rows a group and a split."""
    kept = sorted((r for r in rows if r["kept"]), key=lambda r: (len(r["repairs"]), r["id"]))
    if not kept:
        return
    every = torch.stack([grids[row["id"]] for row in kept])
    similar = overlap_matrix(every, every)
    for i, row in enumerate(kept):
        for j in range(i):
            if row["kept"] and kept[j]["kept"] and similar[i, j] > 0.9:
                row["kept"] = False
                row["reason"] = f"a copy of {kept[j]['id']} (overlap {similar[i, j]:.2f})"
    alive = [i for i, row in enumerate(kept) if row["kept"]]
    group = groups(similar[alive][:, alive], limit=0.7)
    parts = split([kept[i]["id"] for i in alive], group)
    for i, g, part in zip(alive, group, parts, strict=True):
        kept[i] |= {"group": g, "split": part}


def prepare(source: Path, out: Path, grid: int = 32, views: int = 0, pack: bool = False) -> list:
    """Clean a file or folder, and write clean meshes, a report and maybe a data pack."""
    out = Path(out)
    rows, meshes, grids = clean_folder(source, grid, need_license=pack)
    drop_copies(rows, grids)
    for i, row in enumerate(rows):
        if not row["kept"]:
            continue
        name, mesh = row["id"], meshes[row["id"]]
        write_mesh(out / "clean" / f"{name}.glb", mesh)
        if pack:
            tensors = describe(mesh, seed=i) | {"grid": grids[name]}
            tensors |= render_views(mesh, views) if views else {}
            (out / "shapes").mkdir(exist_ok=True)
            tensors = {k: v.contiguous() for k, v in tensors.items()}
            save_file(tensors, str(out / "shapes" / f"{name}.safetensors"))
    out.mkdir(parents=True, exist_ok=True)
    report = {"grid": grid, "packed": pack, "shapes": rows}
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (out / "report.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    return rows
```

Let us send all eleven files through the line.

```python
import tempfile

from flow3d.data.pack import prepare

with tempfile.TemporaryDirectory() as folder:
    rows = prepare(SAMPLES, Path(folder), grid=32, views=0, pack=True)
    size = sum(f.stat().st_size for f in Path(folder, "shapes").iterdir()) / 1e6
for row in rows:
    print(f"{row['id']:16}", row["split"] if row["kept"] else f"REJECTED: {row['reason']}")
print(f"{sum(r['kept'] for r in rows)} of {len(rows)} files kept, {size:.1f} MB in the pack")
```

Expected output:

```text
bowling_pin      train
broken_chair     REJECTED: a copy of chair (overlap 1.00)
chair            train
chair_again      REJECTED: a copy of chair (overlap 1.00)
chair_and_lamp   REJECTED: it holds several separate objects
lamp             train
loose_triangles  REJECTED: it has almost no inside, so it is not a solid object
low_chair        train
shelf            train
table            test
vase             test
7 of 11 files kept, 4.0 MB in the pack
```

You can use the same line on your own files, without writing any code:

```bash
uv run flow3d data my_model.glb
uv run flow3d data my_folder --out my_pack --pack
```

The first command only cleans and reports. The second one makes a data pack, so it asks for a license for every file.

### Two new shape sources

In chapter 00, the shapes came from formulas. The project chooses its source by name, in the settings file. We now add two names. `mesh_folder` cleans a folder at the start of each run, which is fine for a few files. `pack` reads a finished pack, which is much faster.

A pack also holds points and photos. Later chapters need them, so we hand them over as extra facts about each shape. Two small repairs come first. A round object has no sharp edges, so it gets surface points instead. And large packs store photos as compressed files, so we unpack them.

```python
EXTRAS = ("surface_points", "surface_normals", "sharp_points", "query_points")
EXTRAS += ("query_distance", "views")


def complete(shape: dict) -> dict[str, torch.Tensor]:
    """The tensors of one stored object, in the form that training expects."""
    out = {n: v.float() if v.is_floating_point() else v for n, v in shape.items()}
    if "sharp_points" in out and len(out["sharp_points"]) == 0:  # round objects have no edges
        out["sharp_points"] = out["surface_points"][:1024]
    if "views_webp" in out:  # photos as compressed files, one after the other
        ends = out["views_ends"].tolist()
        files = [out["views_webp"][a:b].numpy() for a, b in zip([0, *ends], ends, strict=False)]
        photos = [np.array(Image.open(io.BytesIO(f.tobytes())).convert("RGBA")) for f in files]
        out["views"] = torch.from_numpy(np.stack(photos))
    return out
```

The source itself reads the files of one split and stacks them.

```python
@register("shape_source", "pack")
class PackShapes(ShapeSource):
    """Shapes from a data pack made by `prepare`."""

    def __init__(self, settings):
        self.folder, self.grid = Path(settings.data.pack), settings.data.grid
        if not settings.data.pack or not (self.folder / "report.json").exists():
            raise SettingsError(
                f"data.pack={settings.data.pack!r} is not a data pack. "
                "Make one with: flow3d data FOLDER --pack"
            )
        self.report = json.loads((self.folder / "report.json").read_text(encoding="utf-8"))
        self.card, wanted = self.folder.name, set(settings.data.categories)
        rows = self.report["shapes"]
        if wanted - {r.get("group") for r in rows}:
            raise SettingsError(f"{self.folder} does not know all of data.categories: {wanted}")
        self.report["shapes"] = [r for r in rows if not wanted or r.get("group") in wanted]

    def items(self, split: str) -> GridField:
        """The distance grids of one split, with points and photos if the pack has them."""
        if self.report["grid"] != self.grid:
            raise SettingsError(f"this pack has data.grid={self.report['grid']}, not {self.grid}")
        names = [r["id"] for r in self.report["shapes"] if r["kept"] and r["split"] == split]
        if not names:
            raise SettingsError(f"the pack {self.folder} has no shapes in the {split} split")
        files = [str(self.folder / "shapes" / f"{name}.safetensors") for name in names]
        shapes = [complete(load_file(file)) for file in files]
        shared = [n for n in EXTRAS if all(n in s for s in shapes)]
        extra = {n: torch.stack([s[n] for s in shapes]) for n in shared}
        return GridField(torch.stack([s["grid"].float() for s in shapes]), extra)
```

The other source uses the same two functions, but keeps everything in memory.

```python
from pathlib import Path

import torch

from flow3d.core.settings import SettingsError
from flow3d.core.stages import GridField, ShapeSource, register
from flow3d.data.pack import clean_folder, drop_copies


@register("shape_source", "mesh_folder")
class MeshFolder(ShapeSource):
    """Shapes from a folder of mesh files. They are cleaned at the start of every run."""

    def __init__(self, settings):
        folder = Path(settings.data.folder)
        if not settings.data.folder or not folder.is_dir():
            raise SettingsError(f"data.folder is not a folder: {settings.data.folder!r}")
        self.card = folder.name
        self.rows, _, self.grids = clean_folder(folder, settings.data.grid)
        drop_copies(self.rows, self.grids)

    def items(self, split: str) -> GridField:
        """The distance grids of one split."""
        names = [r["id"] for r in self.rows if r["kept"] and r["split"] == split]
        if not names:
            raise SettingsError(f"the folder has no usable shapes in the {split} split")
        return GridField(torch.stack([self.grids[name] for name in names]))
```

## Before and after

How much does cleaning help? We can measure it, because we can break shapes on purpose. We take four clean shapes and damage each one in four ways. Then we compare the inside of the damaged and of the repaired mesh with the true one. An overlap of 1 is perfect.

```python
from flow3d.core.metrics import overlap_matrix
from flow3d.data.clean import distance_grid


def damage(mesh: Mesh, kind: str, random) -> Mesh:
    """Break a clean mesh in one way."""
    faces = mesh.faces.copy()
    if kind == "turned faces":
        some = random.random(len(faces)) < 0.3
        faces[some] = faces[some][:, ::-1]
    elif kind == "inside out":
        faces = faces[:, ::-1]
    elif kind == "holes":
        faces = np.delete(faces, random.choice(len(faces), 3, replace=False), axis=0)
    else:  # repeated faces
        faces = np.concatenate([faces, faces[random.random(len(faces)) < 0.5]])
    return Mesh(mesh.vertices, faces)


def score(mesh: Mesh | None, truth: torch.Tensor) -> float:
    """Overlap with the true shape. A rejected mesh scores 0."""
    if mesh is None:
        return 0.0
    return overlap_matrix(distance_grid(mesh, 32)[None], truth[None]).item()


random, table = np.random.default_rng(0), {}
for kind in ("turned faces", "inside out", "holes", "repeated faces"):
    pairs = []
    for name in ("chair", "shelf", "lamp", "vase"):
        good = clean(read_mesh(SAMPLES / f"{name}.glb")).mesh
        truth, hurt = distance_grid(good, 32), damage(good, kind, random)
        pairs.append((score(hurt, truth), score(clean(hurt).mesh, truth)))
    table[kind] = np.mean(pairs, axis=0)
    print(f"{kind:15} before {table[kind][0]:.2f}, after {table[kind][1]:.2f}")
before, after = np.mean(list(table.values()), axis=0)
print(f"{'average':15} before {before:.2f}, after {after:.2f}")
```

Expected output:

```text
turned faces    before 0.43, after 1.00
inside out      before 0.00, after 1.00
holes           before 1.00, after 1.00
repeated faces  before 0.97, after 1.00
average         before 0.60, after 1.00
```

Look at the holes. Even without a repair, the winding number finds the right inside. But where the surface is missing, we cannot sample any points on it. So we close holes anyway. Turned faces are the real danger, and cleaning cures them completely.

The settings change by a few lines. Everything else in the project stays the same:

| | Before | After |
|---|---|---|
| `run.size` | `"smoke"` | `"custom"`, because a smoke run may not need extra files |
| `data.source` | `"formula"` | `"pack"` |
| `data.pack` | not used | `"my_pack"` |
| Shapes | Five simple families | Any mesh that passes the line |

## The script

The file `script.py` runs the line with a settings file. It does the same as `flow3d data`, in a form that you can change.

```python
import argparse
from pathlib import Path

from flow3d.core.settings import load
from flow3d.data.pack import prepare


def main(argv: list[str] | None = None) -> list[dict]:
    """Clean the folder named in the settings, and write a data pack."""
    parser = argparse.ArgumentParser(description="Turn a folder of meshes into a data pack")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--out", type=Path, default=Path("output/pack"))
    parser.add_argument("changes", nargs="*", help="such as data.grid=64")
    args = parser.parse_args(argv)
    data = load(args.config, args.changes).data
    rows = prepare(Path(data.folder), args.out, grid=data.grid, pack=True)
    kept = sum(row["kept"] for row in rows)
    print(f"{kept} of {len(rows)} shapes kept. Report: {args.out / 'report.json'}")
    return rows
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| Test scores are far too good | Near copies sit in both splits | Group copies first, and split whole groups |
| A hollow vase comes out solid | We ask only "inside or outside", and small openings are closed | Often fine; else keep the wall and use a finer grid |
| Edges are round after cleaning | The surface was built again on a grid | Use a finer grid, or repair the file by hand |
| Thin leaves or paper disappear | They have no inside | Give them a thickness first |
| The shape lies on its side | The file has +z up | Read it with `up="z"` |
| Half of the data is rejected | The limits do not fit your data | Read the reasons in the report before you change a limit |

## Going bigger

| | This chapter | Pro size |
|---|---|---|
| Shapes | 11 files | 100,000 and more |
| Time | Seconds on one core | Hours on many machines, one file per task |
| Comparing copies | Every pair | Short codes for each shape, compared by a search index |
| Distances | Our own code | A compiled tool or a graphics card |
| Quality | Rules | Rules, and a model that rates how nice an object looks |

## Recap

- Ask for the license of each object first, not only for that of the list.
- Repair in this order: join corners, agree on faces, close holes, and rebuild only if needed.
- Reject a file when its inside stays unclear, and always write down the reason.
- Sample points by area, and give extra points to sharp edges and to the space near the surface.
- Put near copies into the same split, or your test measures memory.

## Quiz

Answer first, then open the explanation.

**Question 1.** A list of 500,000 links has an MIT license. May you train on all objects behind the links?

- A. Yes, MIT allows everything
- B. Only on objects whose own license allows it
- C. Only if you never publish the model

<details><summary>Show the answer</summary>

- A is wrong. MIT covers the list, not the objects.
- B is right. Each object keeps the license that its creator gave it.
- C is wrong. The license of each object counts in any case.

Read again: [Where shapes come from, and may you use them?](#where-shapes-come-from-and-may-you-use-them).

</details>

**Question 2.** Two neighboring triangles walk along their shared edge in the same direction. What does that mean?

- A. One of them looks the wrong way
- B. There is a hole between them
- C. They are copies of each other

<details><summary>Show the answer</summary>

- A is right. When both look outward, they walk in opposite directions.
- B is wrong. At a hole, an edge belongs to only one triangle.
- C is wrong. Copies share all three edges.

Read again: [Turned faces](#turned-faces).

</details>

**Question 3.** Why do we not always build the surface again on a grid?

- A. It needs a graphics card
- B. It makes holes
- C. It rounds off sharp edges

<details><summary>Show the answer</summary>

- A is wrong. It runs on any processor.
- B is wrong. The new surface has no holes. That is why we use it.
- C is right. Marching cubes cannot make a corner inside a cell. So we rebuild only when we must.

Read again: [When parts overlap: build the surface again](#when-parts-overlap-build-the-surface-again).

</details>

**Question 4.** Chair A and chair B have an overlap of 0.8. Where do they go?

- A. One into training and one into the test
- B. Both into the same split
- C. Both are removed

<details><summary>Show the answer</summary>

- A is wrong. Then the model has nearly seen the test shape. This is a data leak.
- B is right. They are different enough to keep, but too similar to separate.
- C is wrong. Only copies above 0.9 are removed, and one of them stays.

Read again: [Copies and the split](#copies-and-the-split).

</details>

**Question 5.** Why do most query points lie near the surface?

- A. Distances are faster to compute there
- B. The details of the shape are there
- C. Points far away have no distance

<details><summary>Show the answer</summary>

- A is wrong. The cost is the same everywhere.
- B is right. Far from the surface, all shapes look nearly the same.
- C is wrong. Every point has a distance. We also keep some far points.

Read again: [Sample what the network will see](#sample-what-the-network-will-see).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch03.e1 | warm-up | Share points between triangles by area |
| ch03.e2 | warm-up | Decide about five licenses |
| ch03.e3 | core | Write a dataset card for the sample folder |
| ch03.e4 | core | Find copies that were turned |
| ch03.e5 | stretch | Measure a data leak |

## Further reading

- [Datasets](../../docs/resources.md#5-datasets) compares ten sources with their sizes and licenses.
- [License traps](../../docs/resources.md#11-license-traps) lists tools and data that look free but are not.
- [Tools](../../docs/resources.md#6-tools) names fast libraries for cleaning and sampling.
