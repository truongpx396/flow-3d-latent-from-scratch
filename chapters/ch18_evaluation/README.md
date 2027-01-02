<!-- GENERATED from main.py: edit main.py, not this file -->
# Is It Really Good?

*Last verified: 2026-12-26.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch18_evaluation/main.ipynb), or on your own computer.

**In one sentence:** We measure a finished model from several sides, find out what each score cannot see, and compare two models fairly.

**Everyday analogy:** A restaurant with one bad dish can still get four stars on average. A guest wants to know more: is the food fresh, is the menu varied, and was yesterday only a lucky day?

## What you will build

A complete report card for any model of this course, and a tool that compares two models. The command `flow3d eval` uses both. This chapter replaces the last piece of our pipeline: the reporter.

![Shapes from both halves of the model go through several checks into one report card](images/overview.svg)

## At a glance

After this chapter you can:

- Build the F-score and three other scores, and say what each cannot see
- Score a whole set of new shapes for variety, copies and damage
- Check how well a shape fits a photo when no true shape is known
- Decide whether a difference between two models is real or luck
- Read a complete report card with a critical eye

| | |
|---|---|
| Read first | chapter 06, chapter 07, chapter 11, chapter 16 |
| Reading time | about 45 minutes |
| Computing time | about 4 minutes on a laptop without a GPU |
| In Google Colab | 6 to 20 minutes, measured with a T4 |
| With the exercises | about 3.5 hours, or 6 hours with the full-size work on a graphics card (estimate) |
| Memory and disk | 2 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (required) |

## Two halves, two sets of scores

Our models have two halves. The autoencoder squeezes and rebuilds shapes. The generator invents latents. When a result looks bad, we must know which half is to blame:

| Half | Question | How to test it |
|---|---|---|
| Autoencoder | Does a rebuilt shape look like the original? | Compare each pair |
| Generator | Are new shapes real, varied and not copied? | Compare two *sets*, because no original exists |

A generator can never be better than its autoencoder. So we always test the autoencoder first, and we never mix both results into one number.

## The F-score in detail

You know the F-score from chapter 06. Now we build it. Cover both surfaces with points. Then ask two questions:

1. Which share of the *true* points has a new point close to it? This finds *missing* parts.
2. Which share of the *new* points has a true point close to it? This finds *extra* parts.

The F-score joins both shares $r$ and $p$ into one number, and it is only high when both are high:

$$F = \frac{2 \cdot r \cdot p}{r + p}$$

### Work it out on paper

To keep it simple, our "surfaces" have five points each and lie on a line. Points count as close when they are at most 0.2 apart.

- True points: 0, 1, 2, 3, 4
- New points: 0, 0.1, 1.1, 2, 9

1. The true points 0, 1 and 2 have a close partner. For 3 and 4, the nearest new point is 2, which is too far. So r = 3/5 = 0.6.
2. The new points 0, 0.1, 1.1 and 2 are close to a true point, and 9 is not. So p = 4/5 = 0.8.
3. F = 2 · 0.6 · 0.8 / (0.6 + 0.8) = 0.96 / 1.4 = 0.686.

In a chair, the missing points could be a leg, and the 9 could be a crumb in the air.

```python
import torch

from flow3d.core.conventions import Mesh
from flow3d.core.device import seeded
from flow3d.core.surface import mesh_points


def nearest(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For every point of `a`: how far its nearest point in `b` is, and which one that is."""
    parts = [torch.cdist(part, b).min(dim=1) for part in a.split(500)]
    return torch.cat([p.values for p in parts]), torch.cat([p.indices for p in parts])


def f_score(from_true: torch.Tensor, from_new: torch.Tensor, close: float) -> float:
    """Join both shares of points that have a close partner."""
    r = (from_true <= close).float().mean().item()
    p = (from_new <= close).float().mean().item()
    return 2 * r * p / (r + p) if r + p else 0.0
```

Check our result from the paper:

```python
from flow3d.eval.shape import f_score, nearest

true = torch.tensor([[0.0], [1.0], [2.0], [3.0], [4.0]])
new = torch.tensor([[0.0], [0.1], [1.1], [2.0], [9.0]])
print(f"F-score: {f_score(nearest(true, new)[0], nearest(new, true)[0], 0.2):.3f}")
```

Expected output:

```text
F-score: 0.686
```

For real meshes, we add three more numbers. Each looks at the same pairs of nearest points in its own way:

- `chamfer`: the average distance in both directions, added up.
- `worst`: the largest distance of all.
- `normal_error_deg`: the angle between both surfaces, in degrees.

```python
def shape_error(true: Mesh, new: Mesh, count: int = 2000, dense: int = 20_000) -> dict[str, float]:
    """Compare two meshes. Test `count` points of each with `dense` points of the other."""
    names = ("fscore_1pct", "fscore_2pct", "fscore_5pct")
    (p, n), (q, m) = (mesh_points(x, dense, seeded(0, i)) for i, x in enumerate((true, new)))
    if len(p) == 0 or len(q) == 0:  # nothing there: the worst possible scores
        return dict.fromkeys(names, 0.0) | {"chamfer": 1.0, "worst": 1.0, "normal_error_deg": 180.0}
    from_true, partner = nearest(p[:count], q)
    from_new, _ = nearest(q[:count], p)
    turn = (n[:count] * m[partner]).sum(-1).clamp(-1, 1).arccos()
    limits = zip(names, (0.01, 0.02, 0.05), strict=True)
    scores = {name: f_score(from_true, from_new, close) for name, close in limits}
    return scores | {
        "chamfer": (from_true.mean() + from_new.mean()).item(),
        "worst": max(from_true.max(), from_new.max()).item(),
        "normal_error_deg": torch.rad2deg(turn).mean().item(),
    }
```

## A score for sharp edges

Small models like to round off corners. The average scores hardly notice, because edges are only a tiny part of a surface. So we test the edges alone.

Take points that lie exactly on the sharp edges of the true object. How far away is the new surface? For a sharp copy, the answer is 0. For a corner that is rounded with radius $r$, the surface stays behind by $r \cdot (\sqrt{2} - 1)$. With r = 0.1, that is 0.041.

Where are the sharp edges? Two triangles meet at every edge of a mesh. If their directions differ by more than 40 degrees, we call the edge sharp.

```python
import numpy as np
import torch

from flow3d.core.conventions import Mesh
from flow3d.core.device import seeded
from flow3d.geometry.distance import mesh_distance


def sharp_edge_points(mesh: Mesh, count: int, bend: float = 40.0, seed: int = 0) -> torch.Tensor:
    """Random points (count, 3) on the edges where a closed mesh bends sharply."""
    a, b, c = np.moveaxis(mesh.vertices[mesh.faces], 1, 0)
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(min=1e-20)
    f = mesh.faces
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    face = np.tile(np.arange(len(f)), 3)
    order = np.lexsort(np.sort(edges, axis=1).T)  # both sides of an edge stand side by side
    edges, face = np.sort(edges[order], axis=1), face[order]
    pair = np.flatnonzero((edges[1:] == edges[:-1]).all(axis=1))
    same = (normal[face[pair]] * normal[face[pair + 1]]).sum(axis=1)
    ends = mesh.vertices[edges[pair[same < np.cos(np.radians(bend))]]]  # (sharp edges, 2, 3)
    if len(ends) == 0:
        return torch.zeros(0, 3)
    ends, random = torch.as_tensor(ends, dtype=torch.float32), seeded(seed, 31)
    long = (ends[:, 1] - ends[:, 0]).norm(dim=-1)
    which = torch.multinomial(long, count, replacement=True, generator=random)
    share = torch.rand(count, 1, generator=random)
    return ends[which, 0] * (1 - share) + ends[which, 1] * share


def edge_gap(edges: torch.Tensor, new: Mesh) -> float:
    """How far the new surface stays away from points on the true sharp edges, on average."""
    return mesh_distance(edges, new).mean().item() if len(new.faces) and len(edges) else 1.0
```

## Break a chair on purpose

Which score sees which mistake? We do not guess. We take one good chair and break it in five ways. Then we know the truth, and we can test the scores themselves.

```python
import torch.nn.functional as F

from flow3d.core.conventions import cell_centers
from flow3d.core.pictures import make_sheet, shade
from flow3d.core.show import show
from flow3d.simple.toy_furniture import NONE, furniture_grids, random_furniture, surface_samples

SIDE = 64
chair = random_furniture(1, 4, ("chair",))
good = furniture_grids(chair, SIDE)[0]


def soften(grid: torch.Tensor, times: int) -> torch.Tensor:
    """Round off all edges: give each cell the average of its neighbors."""
    x = grid[None, None]
    for _ in range(times):
        x = F.avg_pool3d(F.pad(x, (1,) * 6, mode="replicate"), 3, stride=1)
    return x[0, 0]


one_leg_less = random_furniture(1, 4, ("chair",))
one_leg_less.form[0, 0] = NONE
bumps = torch.randn(1, 1, 24, 24, 24, generator=seeded(0))
crumb = (cell_centers(SIDE) - 0.35).norm(dim=-1) - 0.04
broken = {
    "the same chair": good,
    "moved 3 cells": torch.roll(good, 3, dims=0),
    "round edges": soften(good, 3),
    "bumpy": good + 0.012 * F.interpolate(bumps, SIDE, mode="trilinear")[0, 0],
    "a leg is missing": furniture_grids(one_leg_less, SIDE)[0],
    "with a crumb": torch.minimum(good, crumb),
}
views = [shade(torch.stack(list(broken.values())), 150, turn=turn) for turn in (35, 215)]
show(make_sheet([(", ".join(broken), views[0]), ("from the back", views[1])]),
     "broken", "One chair in six versions, from the front and the back")  # fmt: skip
```

![One chair in six versions, from the front and the back](expected/images/broken.png)

Now all scores for all six versions:

```python
from flow3d.core.surface import grid_to_mesh
from flow3d.eval.shape import shape_error
from flow3d.eval.sharp import edge_gap, sharp_edge_points

true_mesh = grid_to_mesh(good)
edges, _ = surface_samples(chair, 300, 0, edges=True)
print(f"{'':18}{'F 1%':>7}{'F 2%':>7}{'F 5%':>7}{'worst':>8}{'angle':>7}{'edges':>8}")
table = {}
for name, grid in broken.items():
    mesh = grid_to_mesh(grid)
    s = table[name] = shape_error(true_mesh, mesh) | {"edges": edge_gap(edges[0], mesh)}
    print(f"{name:18}{s['fscore_1pct']:7.2f}{s['fscore_2pct']:7.2f}{s['fscore_5pct']:7.2f}"
          f"{s['worst']:8.1%}{s['normal_error_deg']:6.0f}°{s['edges']:8.2%}")  # fmt: skip
```

Expected output:

```text
                     F 1%   F 2%   F 5%   worst  angle   edges
the same chair       0.96   1.00   1.00    1.5%     3°   0.63%
moved 3 cells        0.52   0.64   1.00    4.9%    28°   2.14%
round edges          0.79   1.00   1.00    2.2%    13°   1.65%
bumpy                0.77   0.99   1.00    4.9%    19°   0.80%
a leg is missing     0.92   0.95   0.96   28.9%    11°   2.61%
with a crumb         0.96   0.99   0.99   25.6%     3°   0.63%
```

Take your time with this table. It holds the main lesson of this chapter:

- **A chair without a leg gets an F-score of 0.95.** One leg is only a small part of the surface. Nobody can sit on this chair, and the score is happy. The column "worst" sees it at once.
- **At a tolerance of 5%, almost everything looks perfect.** So always write the tolerance beside an F-score. A score without it means nothing.
- **Bumps hide well.** They hardly change the distances, but the angle jumps from 3 to about 19 degrees.
- **Round edges show best in the last column.** It more than doubles.
- **Even the same chair does not get 1.00 at 1%.** We compare random points, and they never meet exactly. This is the limit of the method, and no model can beat it.

No single score sees everything. So a report needs several scores, and pictures.

## Score a whole set: variety

A generator gives us new shapes without an original. We can only compare sets: 64 new shapes with 64 real ones that the model has never seen. Two questions help:

1. **Coverage.** For every new shape, mark the real shape that is most similar. Which share of the real shapes gets a mark? A model that always makes the same chair marks only one.
2. **The guessing game.** Put both sets into one pile. For each shape, find its nearest neighbor in the pile. Does the neighbor come from the same set? If the new shapes are as good as real ones, this is pure luck: 50%. At 100%, both sets are easy to tell apart. This is called **nearest-neighbor accuracy**.

How similar are two shapes? We use the overlap from chapter 00, because it is fast.

```python
import torch

from flow3d.core.metrics import overlap_matrix


def variety(new: torch.Tensor, real: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compare two sets of distance grids. Both answers hold only zeros and ones.

    covered: (real,) 1 when a real shape is the most similar one for some new shape.
    same_set: (new + real,) 1 when the nearest neighbor of a shape comes from its own set.
    """
    pile = torch.cat([new, real])
    alike = overlap_matrix(pile, pile).fill_diagonal_(-1)  # nobody is a neighbor of itself
    covered = torch.zeros(len(real))
    covered[alike[: len(new), len(new) :].argmax(dim=1)] = 1
    is_new = torch.arange(len(pile)) < len(new)
    return covered, (is_new[alike.argmax(dim=1)] == is_new).float()
```

## Is it a copy?

There is a simple way to win both games: store the training shapes and hand them out. So we also look for the most similar *training* shape of every new shape.

But when is a shape a copy? Two simple stools always look alike, even when nobody copied. So we need a comparison. We ask the same question for real shapes that the model has never seen. Only when the new shapes are *closer* to the training set than these, we have a problem.

```python
import torch

from flow3d.core.metrics import overlap_matrix

COPY = 0.95  # two shapes with a higher overlap count as the same shape


def copying(new: torch.Tensor, training: torch.Tensor, real: torch.Tensor) -> dict:
    """How close new shapes come to the training set. Unseen real shapes show what is normal."""
    best = overlap_matrix(new, training).max(dim=1)
    normal = overlap_matrix(real, training).amax(dim=1)
    return {
        "closest": best.values,  # (new,) the overlap with the most similar training shape
        "which": best.indices,  # (new,) the number of that shape
        "copies": (best.values > COPY).float().mean().item(),
        "copies_of_real": (normal > COPY).float().mean().item(),
    }
```

Again we test the scores first, with five "models" that we understand completely:

```python
from flow3d.core.metrics import pieces
from flow3d.eval.copying import copying
from flow3d.eval.variety import variety

COUNT = 64
training = furniture_grids(random_furniture(1000, 0), 32)
unseen = furniture_grids(random_furniture(COUNT, 1), 32)
fresh = furniture_grids(random_furniture(COUNT, 7), 32)
holes = torch.rand(COUNT, 8, 8, 8, generator=seeded(1)) < 0.2
holes = holes.repeat_interleave(4, 1).repeat_interleave(4, 2).repeat_interleave(4, 3)
models = {
    "a perfect model": fresh,
    "always one chair": furniture_grids(chair, 32).repeat(COUNT, 1, 1, 1),
    "makes only chairs": furniture_grids(random_furniture(COUNT, 9, ("chair",)), 32),
    "hands out copies": training[:COUNT],
    "breaks everything": torch.where(holes, torch.ones(()), fresh),
}
print(f"{'':20}{'coverage':>9}{'same set':>10}{'copies':>8}{'one piece':>11}")
sets = {}
for name, new in models.items():
    covered, same_set = variety(new, unseen)
    copied = copying(new, training, unseen)
    whole = sum(pieces(g) == 1 for g in new) / COUNT
    sets[name] = [covered.mean().item(), same_set.mean().item(), copied["copies"], whole]
    print(f"{name:20}{sets[name][0]:9.0%}{sets[name][1]:10.0%}{sets[name][2]:8.0%}{whole:11.0%}")
print(f"unseen real shapes that look like copies: {copied['copies_of_real']:.0%}")
```

Expected output:

```text
                     coverage  same set  copies  one piece
a perfect model           53%       55%     44%       100%
always one chair           2%       98%      0%       100%
makes only chairs         19%       87%      6%       100%
hands out copies          61%       47%    100%       100%
breaks everything         56%       52%      2%        50%
unseen real shapes that look like copies: 45%
```

Look at three rows:

- **The perfect model covers only about half of the real shapes.** That is normal. Several new shapes share the same neighbor. So never read coverage alone. Compare it with the value of real shapes.
- **The copy machine gets the same variety scores as the perfect model.** Only the third column catches it.
- **The last model breaks every shape, and variety does not notice.** A broken chair is still most similar to a chair. Only the last column, and your eyes, can see it.

Here are the shapes that got such good variety scores:

```python
names = ("a perfect model", "breaks everything")
rows = [(name, shade(models[name][:8], 110)) for name in names]
show(make_sheet(rows), "fooled", "Eight perfect shapes above, and the same shapes with holes below")
```

![Eight perfect shapes above, and the same shapes with holes below](expected/images/fooled.png)

## Does the shape match the photo?

When the true object is known, we compare with it, as for the autoencoder. But for a photo from the internet, no true shape exists. Then we compare the shape with the photo itself.

Colors do not help, because our shape has none. We use the outline:

1. Cut the object out of the photo, and keep only its outline: a picture with "object" and "background".
2. Look at the shape from 72 sides, and draw each outline.
3. Keep the side that fits best. The score is the overlap of both outlines, from 0 to 1.

We try many sides because nobody tells us where the camera stood.

```python
import torch
import torch.nn.functional as F

from flow3d.core.conventions import cell_centers
from flow3d.core.metrics import shrink
from flow3d.core.pictures import view_axes
from flow3d.data.background import GREY, frame
from flow3d.models.image_guidance import photos_of

SIZE = 32  # pixels per side of an outline
VIEWS = [(turn, tilt) for turn in range(-180, 180, 15) for tilt in (10, 20, 30)]


def photo_outline(photo: torch.Tensor) -> torch.Tensor:
    """The outline (SIZE, SIZE) of an object on an even grey background, from (3, h, w) bytes."""
    seen = (photo.float() / 255 - GREY).abs().amax(dim=0) > 0.03
    rows, columns = torch.where(seen)
    out = torch.zeros(SIZE, SIZE, dtype=torch.bool)
    if len(rows) == 0:
        return out
    part = seen[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1].float()
    high, wide = (max(1, round(SIZE * n / max(part.shape))) for n in part.shape)
    top, left = (SIZE - high) // 2, (SIZE - wide) // 2
    small = F.interpolate(part[None, None], (high, wide), mode="area")[0, 0] > 0.5
    out[top : top + high, left : left + wide] = small
    return out
```

The outlines of a shape need no renderer. We take the centers of all cells inside the shape and mark the pixels where they land. The camera is the one of our photos: 2 units away. So things close to the camera look larger.

```python
def outlines(grid: torch.Tensor, views: list[tuple]) -> torch.Tensor:
    """The outlines (views, SIZE, SIZE) of one distance grid from several sides."""
    grid = shrink(grid)  # 64 cells per side are enough for 32 pixels
    n, inside = grid.shape[-1], cell_centers(grid.shape[-1])[grid < 0]
    out = torch.zeros(len(views), SIZE, SIZE, dtype=torch.bool)
    if len(inside) == 0:
        return out
    axes = torch.stack([view_axes(*view) for view in views])  # right, up, toward the camera
    seen = torch.einsum("vij,pj->vpi", axes, inside)
    flat = seen[..., :2] * torch.tensor([1.0, -1.0]) / (2 - seen[..., 2:])
    half = 0.25 / n  # half of a cell, 2 units away
    low, high = flat.amin(1, keepdim=True) - half, flat.amax(1, keepdim=True) + half
    zoom = SIZE / (high - low).amax(dim=-1, keepdim=True)
    place = (flat - (low + high) / 2) * zoom + SIZE / 2
    view = torch.arange(len(views))[:, None].expand(place.shape[:2])
    for x in (-1, 0, 1):  # a cell is wider than its center: also mark its sides
        for y in (-1, 0, 1):
            pixel = place + 0.99 * half * zoom * torch.tensor([x, y])
            column, row = pixel.floor().long().clamp(0, SIZE - 1).unbind(-1)
            out[view, row, column] = True
    return out


def outline_match(grid: torch.Tensor, photo: torch.Tensor) -> tuple[float, torch.Tensor]:
    """How well the best view of a shape fits the photo, from 0 to 1, and the outline there."""
    wanted, ours = photo_outline(photo), outlines(grid, VIEWS)
    shared = (ours & wanted).flatten(1).sum(1)
    score = shared / (ours | wanted).flatten(1).sum(1).clamp(min=1)
    return score.max().item(), ours[score.argmax()]
```

The next function belongs to the report. It fetches the photos that the pipeline showed to the generator.

```python
def photos_shown(run, count: int) -> torch.Tensor | None:
    """The photos of the first test objects, (count, 3, 64, 64) bytes. None without photos."""
    if run.settings.condition.image_encoder == "none":
        return None
    shapes = run.items("test")[slice(0, count)]
    if "views" in shapes.extra:  # a data pack brings its own photos
        first = shapes.extra["views"][:, 0].float() / 255
        return torch.stack([(frame(v, 64) * 255).round().byte() for v in first])
    meshes = run.source.meshes("test")[:count]
    return photos_of(meshes, 2, 64, run.settings.run.seed + len("test"))[:, 0]
```

Test it. We photograph 24 real objects. Each photo is compared with the right object and with all wrong ones.

```python
from flow3d.eval.image_match import SIZE, outline_match, photo_outline
from flow3d.models.image_guidance import photos_of
from flow3d.simple.toy_furniture import furniture_mesh

objects = random_furniture(24, 1)
grids = furniture_grids(objects, 32)
photos = photos_of([furniture_mesh(objects, i) for i in range(24)], 1, 64, seed=3)[:, 0]
match = torch.tensor([[outline_match(g, p)[0] for g in grids] for p in photos])  # (photos, objects)
right = match.diag().mean().item()
wrong = match[~torch.eye(24, dtype=torch.bool)].mean().item()
first = (match.argmax(dim=1) == torch.arange(24)).float().mean().item()
print(f"right object {right:.2f}, wrong object {wrong:.2f}")
print(f"the right object is the best of all 24 for {first:.0%} of the photos")
```

Expected output:

```text
right object 0.85, wrong object 0.55
the right object is the best of all 24 for 75% of the photos
```

Look at one chair with its own photo, and with the photo of something else:

```python
def as_picture(outline: torch.Tensor) -> np.ndarray:
    """An outline as a dark shape with 128 x 128 pixels."""
    k = 128 // SIZE
    big = outline.repeat_interleave(k, 0).repeat_interleave(k, 1)
    return np.where(big[..., None].numpy(), 60, 246).repeat(3, axis=-1).astype(np.uint8)


number = objects.names().index("chair")
other = int(match[:, number].argmin())
rows = []
for words, i in (("own photo", number), ("another photo", other)):
    score, ours = outline_match(grids[number], photos[i])
    picture = F.interpolate(photos[i][None].float(), 128)[0].permute(1, 2, 0).byte().numpy()
    parts = [picture, as_picture(photo_outline(photos[i])), as_picture(ours)]
    rows.append((f"{words}, its outline, best view of the chair: {score:.2f}", np.stack(parts)))
show(make_sheet(rows), "outlines", "A chair fits the outline of its own photo, not that of another")
```

![A chair fits the outline of its own photo, not that of another](expected/images/outlines.png)

The score has clear limits. An outline does not show the inside of a shelf. The front and the back of a chair have almost the same outline. And a wrong object still gets more than half, because every piece of furniture fills the middle of the picture. So the wrong photos are part of the result: without them, a value of 0.6 may look good.

Research papers often use a large network that compares pictures. It sees more than outlines, but it has blind spots too, and it needs textures or good renders.

## Can others use the file?

The next check needs no other shape. It opens the exported file as another program would do, and looks for damage.

```python
from pathlib import Path

import numpy as np

from flow3d.core.conventions import read_mesh
from flow3d.core.metrics import mesh_is_closed
from flow3d.data.clean import weld


def separate_parts(faces: np.ndarray, corners: int) -> np.ndarray:
    """A number for every triangle. Triangles that hang together get the same one."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    links = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
    graph = coo_matrix((np.ones(len(links)), links.T), shape=(corners, corners))
    return connected_components(graph, directed=False)[1][faces[:, 0]]


def health(path: Path) -> dict:
    """What a file holds. An unreadable or empty file counts as not valid."""
    try:
        mesh = weld(read_mesh(path), [])  # join corners that a texture has split
    except Exception as problem:  # whatever is wrong with the file, the report must go on
        return {"valid": False, "problem": str(problem)}
    if len(mesh.faces) == 0:
        return {"valid": False, "problem": "no triangles"}
    size = np.bincount(separate_parts(mesh.faces, len(mesh.vertices)))
    return {
        "valid": bool(np.isfinite(mesh.vertices).all()),
        "closed": mesh_is_closed(mesh),
        "pieces": int((size > 0).sum()),
        "crumbs": int(((size > 0) & (size < 0.02 * size.sum())).sum()),
        "triangles": len(mesh.faces),
        "megabytes": path.stat().st_size / 1e6,
    }
```

Small pieces with less than 2% of all triangles count as crumbs. We write two files and check them:

```python
from flow3d.core.conventions import write_mesh
from flow3d.core.show import folder
from flow3d.eval.mesh_health import health

folder().mkdir(parents=True, exist_ok=True)
for name in ("the same chair", "with a crumb"):
    path = write_mesh(folder() / "checked.glb", grid_to_mesh(broken[name]))
    print(f"{name}:", {k: v for k, v in health(path).items() if k != "megabytes"})
```

Expected output:

```text
the same chair: {'valid': True, 'closed': True, 'pieces': 1, 'crumbs': 0, 'triangles': 15676}
with a crumb: {'valid': True, 'closed': True, 'pieces': 2, 'crumbs': 1, 'triangles': 15924}
```

Two more numbers belong into every report: the *time* for one shape, and the *memory*. They decide whether anybody can use the model.

## What only people can judge

All scores above are helpers. In the end, people look at the shapes. That is why the main goal of this course is a test with people: they see a generated shape and four photos, and choose the photo it was made from. Guessing gives 25%.

You need no special tool. `flow3d eval --run DIR --people 50` writes a page with 50 questions. Send it to a few friends. Each of them sends back a small file. Then this command counts the answers:

```bash
uv run python -m flow3d.core.human_test score runs/m3/people answers/*.json
```

Do not judge your own shapes. You know which photo was used, and you want the model to be good.

## Is the difference real?

You change your model, and the F-score goes from 0.81 to 0.83. Better? Maybe. If you make new shapes with another seed, the *same* model may also jump by 0.02.

We need a range for the difference. The idea is short: if we had tested other objects, how different would the result be? We have no other objects, but we can pretend. Draw objects from our list at random, with repeats, and calculate the average difference again. Do it 4,000 times. The middle 95% of all results are the range. This method is called the **bootstrap**.

- If the whole range lies above 0, the second model is better.
- If the range contains 0, we have not found a real difference.

Two details matter:

1. **Use pairs when you can.** Give both models the same photos. Then calculate the difference for each photo first. Hard photos are hard for both models, and this cancels out.
2. **Many scores mean many chances for luck.** With 95% ranges, one of 20 comparisons shows a difference that does not exist. A report with 10 scores would often fool us. So we divide the 5% among all scores.

```python
import statistics
import time

import torch

from flow3d.core.device import seeded


def difference(a: torch.Tensor, b: torch.Tensor, pairs: bool, chance: float = 0.05) -> dict:
    """The average of b minus the average of a, with a range.

    a, b: one value for each object. With `pairs`, both lists belong to the same objects.
    chance: how often we accept a wrong alarm when both models are equal.
    """
    a, b, random = a.double(), b.double(), seeded(0, 95)

    def redraw(x: torch.Tensor) -> torch.Tensor:
        """4,000 averages of values that are drawn from x with repeats."""
        picks = torch.randint(0, len(x), (4000, len(x)), generator=random)
        average = x.mean()  # few objects make the range too small, so we widen it a little
        return average + (x[picks].mean(dim=1) - average) * (len(x) / max(1, len(x) - 1)) ** 0.5

    many = redraw(b - a) if pairs else redraw(b) - redraw(a)
    low, high = many.quantile(chance / 2).item(), many.quantile(1 - chance / 2).item()
    return {"difference": (b.mean() - a.mean()).item(), "low": low, "high": high,
            "real": not low <= 0 <= high}  # fmt: skip
```

Before we trust this function, we test it with models that we know. Both "models" below draw their scores from the same bell curve, so every alarm is a wrong one. Then we make the second model really better.

```python
from flow3d.eval.compare import difference


def alarms(gain: float, objects: int, pairs: bool, tests: int = 300) -> float:
    """How often a comparison reports a real difference. Objects differ more than models do."""
    found, random = 0, seeded(5)
    for _ in range(tests):
        hard = 0.10 * torch.randn(objects, generator=random)  # some objects are harder
        a, b = (0.8 + hard + 0.03 * torch.randn(objects, generator=random) for _ in range(2))
        found += difference(a, b + gain, pairs)["real"]
    return found / tests


print(f"equal models, 32 objects:            {alarms(0.00, 32, True):.0%} wrong alarms")
print(f"2% better, 32 objects, no pairs:     found in {alarms(0.02, 32, False):.0%}")
print(f"2% better, 32 objects, with pairs:   found in {alarms(0.02, 32, True):.0%}")
```

Expected output:

```text
equal models, 32 objects:            6% wrong alarms
2% better, 32 objects, no pairs:     found in 0%
2% better, 32 objects, with pairs:   found in 78%
```

Wrong alarms are rare, as we asked. And pairs help a lot: with the same 32 objects, we find a small gain much more often.

## The complete report

Now we join everything. First, the scores of one finished run. Every score is a list with one value for each object, so that we can compare two runs later.

```python
import statistics
import time
from dataclasses import dataclass, field

import torch

from flow3d.core.metrics import average_with_range, pieces
from flow3d.core.pictures import BLUE, GREY, image_sheet, shade
from flow3d.core.report import write_report
from flow3d.core.stages import Reporter, register
from flow3d.core.surface import grid_to_mesh
from flow3d.eval.copying import copying
from flow3d.eval.image_match import outline_match, photos_shown
from flow3d.eval.mesh_health import health
from flow3d.eval.shape import shape_error
from flow3d.eval.sharp import edge_gap, sharp_edge_points
from flow3d.eval.variety import variety


@dataclass
class Scores:
    """Everything we measured in one run."""

    values: dict[str, torch.Tensor] = field(default_factory=dict)  # one value for each object
    files: list[dict] = field(default_factory=list)  # the health of each exported file
    seconds: list[float] = field(default_factory=list)  # time for one shape, for each seed
    walking: list[float] = field(default_factory=list)  # the part of the generator in it
    facts: dict = field(default_factory=dict)  # copies, and which training shape is closest
    shapes: dict[str, torch.Tensor] = field(default_factory=dict)  # grids for the pictures
```

The first function rebuilds test objects with the autoencoder alone. The generator takes no part in this, so a bad score here has only one possible cause.

```python
def score_autoencoder(run, count: int, scores: Scores) -> None:
    """Rebuild test objects and compare each with its original."""
    shapes, rows = run.items("test")[slice(0, count)], []
    rebuilt = run.rebuild(shapes).values
    for i, (old, new) in enumerate(zip(shapes.values, rebuilt, strict=True)):
        true, made = grid_to_mesh(old), grid_to_mesh(new)
        known = shapes.extra.get("sharp_points")
        edges = sharp_edge_points(true, 300) if known is None else known[i, :300]
        rows.append(shape_error(true, made) | {"edge_gap": edge_gap(edges, made)})
    scores.values |= {f"rebuilt {k}": torch.tensor([r[k] for r in rows]) for k in rows[0]}
    scores.shapes |= {"test": shapes.values, "rebuilt": rebuilt}
```

The generator gets several seeds, because one lucky batch proves nothing. For a photo-guided model, shape number 3 of every seed belongs to photo number 3. So we first average over the seeds, and then have one value for each photo.

```python
def fits_photos(made: torch.Tensor, real: torch.Tensor, photos: torch.Tensor) -> dict:
    """Compare each new shape with its photo, and with the true object in that photo."""
    pairs = list(zip(made, photos, real, strict=True))
    outline = [outline_match(new, photo)[0] for new, photo, _ in pairs]
    close = [shape_error(grid_to_mesh(r), grid_to_mesh(new))["fscore_2pct"] for new, _, r in pairs]
    return {"outline": torch.tensor(outline), "photo fscore": torch.tensor(close)}
```

The time for one shape has two parts: the walk of the generator, and the work of the decoder. We also measure the walk alone, because chapter 19 makes only this part faster.

```python
def walking_time(run, count: int) -> float:
    """Seconds that the generator alone needs for one shape."""
    start = time.perf_counter()
    run.new_latent(0, count).tokens.sum().item()  # reading a number waits for the graphics card
    return (time.perf_counter() - start) / count
```

Now all scores of the generator, for each seed:

```python
def score_generator(run, count: int, seeds: int, scores: Scores) -> None:
    """Make new shapes with several seeds. Compare them with real ones and with the photos."""
    unseen = run.items("test")[slice(0, count)]
    real, coarse = unseen.values, unseen.small()  # coarse grids are enough to compare many shapes
    training = run.items("train").small(device=run.device)
    photos, found = photos_shown(run, count), {}
    run.sample(0, 1)  # the first call is always slow, so it does not count
    for seed in range(seeds):
        made, seconds = run.sample(run.settings.run.seed + seed, count)
        scores.seconds.append(seconds / count)
        scores.walking.append(walking_time(run, count))
        new = made.small()
        covered, same_set = variety(new, coarse)
        copied = copying(new, training, coarse)
        whole = torch.tensor([float(pieces(g) == 1) for g in made.values])
        one = {"covered": covered, "same set": same_set, "one piece": whole}
        if photos is not None:
            one |= fits_photos(made.values, real, photos)
        for name, values in one.items():
            found.setdefault(name, []).append(values)
        if seed == 0:
            scores.shapes["new"], scores.facts = made.values, copied
            scores.files = check_files(run, made, count)
    scores.values |= {name: torch.stack(v).mean(dim=0) for name, v in found.items()}
```

Two functions remain. One exports all shapes and checks the files. The other calls everything.

```python
def measure(run, count: int = 0, seeds: int = 1) -> Scores:
    """All scores of a finished run."""
    count = min(count or run.settings.sample.count, len(run.items("test")))
    scores = Scores()
    score_autoencoder(run, count, scores)
    score_generator(run, count, seeds, scores)
    return scores


def check_files(run, made, count: int) -> list[dict]:
    """Export every shape as a mesh file and look at the result."""
    folder, files = run.folder.path / "samples" / "checked", []
    for i in range(count):
        path = folder / f"{i:02d}{run.decoder.suffix}"
        try:
            run.decoder.export(made[i], path)
        except ValueError as problem:  # an empty shape
            files.append({"valid": False, "problem": str(problem)})
            continue
        splats = run.decoder.suffix != ".glb"  # splats have no triangles to check
        files.append({"valid": True} if splats else health(path))
    return files
```

Three small helpers follow: one score of the old report card, the words, and the pictures. All shapes in the pictures have one plain color. A nice texture can hide a bad shape, so we never judge a shape with its colors.

```python
def closest_fscore(run, s: Scores) -> dict:
    """The F-score of each new shape with the training shape that is most similar."""
    training = run.items("train")[s.facts["which"].cpu()].values
    pairs = zip(training, s.shapes["new"], strict=True)
    return average_with_range(
        [shape_error(grid_to_mesh(a), grid_to_mesh(b))["fscore_2pct"] for a, b in pairs]
    )


def limits(s: Scores) -> str:
    """The limits of these numbers, in words."""
    return (
        f"Overlap above 0.95 with a training shape: {s.facts['copies']:.0%} of the new shapes, "
        f"and {s.facts['copies_of_real']:.0%} of unseen real shapes. "
        "Real shapes reach a coverage of only about 50% and a nearest-neighbor accuracy near 50%. "
        "image_similarity is the overlap of outlines. Unrelated furniture reaches about 0.6."
    )


def draw(run, s: Scores) -> None:
    """New shapes, their closest training shapes, and originals with their rebuilt versions."""
    training = run.items("train")[s.facts["which"].cpu()].values
    rows = [("new shapes", s.shapes["new"], BLUE), ("closest training shapes", training, GREY),
            ("unseen shapes", s.shapes["test"], GREY),
            ("rebuilt by the autoencoder", s.shapes["rebuilt"], BLUE)]  # fmt: skip
    pictures = [(words, shade(grids[:8], color=color)) for words, grids, color in rows]
    image_sheet(pictures, run.folder.path / "images" / "report.png")


```

Last, the reporter. It fills in the same report card as before, with more fields.

```python
@register("reporter", "full")
class FullReporter(Reporter):
    """The complete report card: both halves, files, speed and plain pictures."""

    def __init__(self, settings):
        self.settings, self.scores = settings, None

    def report(self, run) -> dict:
        """Measure a finished run, and write its report card and its pictures."""
        s = self.scores = measure(run)
        v, files = {k: average_with_range(x) for k, x in s.values.items()}, s.files
        rebuilt = {"fscore_2pct": "fscore_2pct", "chamfer": "chamfer",
                   "normal_error_deg": "normal_error_deg", "sharp_edge_error": "edge_gap"}
        generator = {"samples": len(files), "coverage": v["covered"],
                     "nearest_neighbor_accuracy": v["same set"],
                     "nearest_train_fscore": closest_fscore(run, s)}  # fmt: skip
        if "outline" in v:
            generator |= {"image_similarity": v["outline"], "photo_fscore": v["photo fscore"]}
        draw(run, s)
        return write_report(
            run.folder, model=run.model_id, card=run.source.card, device=run.device,
            autoencoder={name: v[f"rebuilt {ours}"] for name, ours in rebuilt.items()}
            | {"objects": len(s.values["rebuilt chamfer"])},
            generator=generator,
            mesh={"valid_file_rate": sum(f["valid"] for f in files) / len(files),
                  "clean_closed_rate": sum(f.get("closed", False) for f in files) / len(files),
                  "one_piece_rate": v["one piece"]["mean"],
                  "median_faces": int(statistics.median(f.get("triangles", 0) for f in files))},
            speed={"seconds_per_asset": round(statistics.median(s.seconds), 4),
                   "generator_seconds": round(statistics.median(s.walking), 5),
                   "sampling_steps": self.settings.sample.steps,
                   "peak_memory_gb": run.peak_memory_gb()},
            images=["images/report.png"], notes=limits(s),
        )  # fmt: skip
```

And the comparison of two runs. For each score, we must know which direction is good, and whether both runs judged the same objects.

```python
SCORES = {  # name: (words, is more better?, do both runs judge the same objects?)
    "rebuilt fscore_2pct": ("autoencoder: F-score at 2%", True, True),
    "rebuilt normal_error_deg": ("autoencoder: angle between surfaces", False, True),
    "rebuilt edge_gap": ("autoencoder: gap at sharp edges", False, True),
    "photo fscore": ("F-score with the object in the photo", True, True),
    "outline": ("outline match with the photo", True, True),
    "covered": ("coverage", True, True),
    "same set": ("nearest-neighbor accuracy", False, False),
    "one piece": ("shapes in one piece", True, False),
}


def compare_scores(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> list[dict]:
    """One row for each score that both runs have. `verdict` is about the second run."""
    names = [name for name in SCORES if name in a and name in b]
    rows = []
    for name in names:
        words, more, pairs = SCORES[name]
        d = difference(a[name], b[name], pairs, chance=0.05 / len(names))
        good = (d["difference"] > 0) == more
        verdict = ("better" if good else "worse") if d["real"] else "no real difference"
        first, second = a[name].mean().item(), b[name].mean().item()
        rows.append({"score": words, "first": first, "second": second, "verdict": verdict} | d)
    return rows


def as_table(rows: list[dict]) -> str:
    """The rows as text for a terminal."""
    lines = [f"{'':38}{'first':>8}{'second':>8}  {'range of the difference':<25}second run is"]
    for r in rows:
        span = f"{r['low']:+.3f} to {r['high']:+.3f}"
        numbers = f"{r['first']:8.3f}{r['second']:8.3f}"
        lines.append(f"{r['score']:38}{numbers}  {span:<25}{r['verdict']}")
    return "\n".join(lines)
```

### Compare the speed fairly, too

Time is harder to measure than it looks. Your computer does other work in between, and it gets slower when it is hot. If you measure the first model now and the second one a minute later, you may measure the weather. So let both models race *in turns*, several times, and take the middle value.

```python
def race(runs: list, count: int = 16, rounds: int = 7) -> list[tuple[float, float]]:
    """Seconds for one shape of each run: (generator alone, whole shape). They run in turns."""
    times = [([], []) for _ in runs]
    for turn in range(rounds + 1):
        for run, (walk, whole) in zip(runs, times, strict=True):
            start = time.perf_counter()
            latent = run.new_latent(turn, count)
            latent.tokens.sum().item()  # reading a number waits for the graphics card
            middle = time.perf_counter()
            run.unpack(latent)
            if turn:  # the first turn is always slower, so it does not count
                walk.append((middle - start) / count)
                whole.append((time.perf_counter() - start) / count)
    return [(statistics.median(walk), statistics.median(whole)) for walk, whole in times]
```

## Two real models

Time for real models. We train the small generator of chapter 07 on toy furniture, twice: once for a short time, and once longer. Both share one autoencoder, so only the generator differs.

```python
import tempfile
from pathlib import Path

from flow3d.core.pipeline import Pipeline, open_run
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load

runs = tempfile.TemporaryDirectory()  # use a real folder, such as "runs", to keep the models


def quiet(text: str) -> None:
    """Print only the headlines of the training."""
    if "step" not in text:
        print(text)


def train_one(name: str, *changes: str) -> Path:
    """Train the model of this chapter with a few changed settings. Returns its folder."""
    settings = load("configs/smoke.toml", [f"run.name={name}", *changes])
    run = RunFolder.create(settings, Path(runs.name))
    Pipeline(run, say=quiet).run()
    return run.path


short = train_one("short", "train.steps=200")
long = train_one("long", f"autoencoder.from_run={short}")
report = RunFolder(long).report()
print("the longer run:")
for half in ("autoencoder", "generator", "mesh", "speed"):
    print(f"  {half}")
    for name, value in report[half].items():
        value = f"{value['mean']:.3f}" if isinstance(value, dict) else value
        print(f"    {name:28}{value}")
```

Expected output:

```text
  autoencoder: one-batch check passed (loss fell to 11%)
  generator: one-batch check passed (loss fell to 5%)
  report: scoring and drawing
  autoencoder: taken from TEMP/short
  generator: one-batch check passed (loss fell to 5%)
  report: scoring and drawing
the longer run:
  autoencoder
    fscore_2pct                 0.811
    chamfer                     0.029
    normal_error_deg            30.223
    sharp_edge_error            0.025
    objects                     32
  generator
    samples                     32
    coverage                    0.500
    nearest_neighbor_accuracy   0.750
    nearest_train_fscore        0.683
  mesh
    valid_file_rate             1.0
    clean_closed_rate           1.0
    one_piece_rate              0.28125
    median_faces                4821
  speed
    seconds_per_asset           0.0163
    generator_seconds           0.01884
    sampling_steps              25
    peak_memory_gb              1.43
```

Always look at the picture beside the numbers:

```python
from PIL import Image

show(Image.open(long / "images" / "report.png"), "report",
     "The picture of the report: new, copied, unseen and rebuilt shapes")  # fmt: skip
```

![The picture of the report: new, copied, unseen and rebuilt shapes](expected/images/report.png)

Compare the last two rows first. The autoencoder already loses thin legs, before the generator does anything. So the generator cannot make good chairs, however long we train it. This report gives a clear order: first improve the autoencoder.

Now compare two models. First a test of our honesty: we compare the longer run *with itself*, with other seeds. The averages differ a little, and a careless reader would celebrate. Then we compare the short run with the long one.

```python
from flow3d.eval.compare import as_table, compare_scores, race
from flow3d.eval.full import Scores, measure, score_generator

first, second = open_run(short), open_run(long)
a, b = (measure(run, count=64, seeds=2) for run in (first, second))
again = Scores(dict(b.values))
second.settings.run.seed += 100  # the same model with other seeds
score_generator(second, 64, 2, again)
```

First the speed, then both tables:

```python
for name, (walk, whole) in zip(("short", "long"), race([first, second]), strict=True):
    print(f"{name:6} generator {walk * 1000:.1f} ms, whole shape {whole * 1000:.1f} ms")
print()
same = compare_scores(b.values, again.values)
print("The same model twice")
print(as_table(same))
print("\nShort training, then long training")
rows = compare_scores(a.values, b.values)
print(as_table(rows))
```

Expected output:

```text
short  generator 9.5 ms, whole shape 10.5 ms
long   generator 9.9 ms, whole shape 10.8 ms

The same model twice
                                         first  second  range of the difference  second run is
autoencoder: F-score at 2%               0.817   0.817  +0.000 to +0.000         no real difference
autoencoder: angle between surfaces     29.344  29.344  +0.000 to +0.000         no real difference
autoencoder: gap at sharp edges          0.025   0.025  +0.000 to +0.000         no real difference
coverage                                 0.516   0.555  -0.079 to +0.160         no real difference
nearest-neighbor accuracy                0.754   0.770  -0.098 to +0.129         no real difference
shapes in one piece                      0.227   0.180  -0.181 to +0.087         no real difference

Short training, then long training
                                         first  second  range of the difference  second run is
autoencoder: F-score at 2%               0.817   0.817  +0.000 to +0.000         no real difference
autoencoder: angle between surfaces     29.344  29.344  +0.000 to +0.000         no real difference
autoencoder: gap at sharp edges          0.025   0.025  +0.000 to +0.000         no real difference
coverage                                 0.445   0.516  -0.082 to +0.236         no real difference
nearest-neighbor accuracy                0.828   0.754  -0.174 to +0.037         no real difference
shapes in one piece                      0.055   0.227  +0.070 to +0.274         better
```

The first table says "no real difference" everywhere, although the numbers are not equal. In the second table, only one score of the generator gets the word "better". The autoencoder is shared, so its rows cannot change.

What does "no real difference" mean? It does *not* mean that both models are equal. It means that our test was too small to find a difference. With more objects, it may appear.

Our range also has a blind spot: it knows nothing about the luck of the *training*. The same recipe with another training seed gives another model, and it may be a bit better or worse. Before you claim that a new idea works, train the old and the new recipe with at least two seeds each.

Last, the same seeds side by side. Both models start from the same noise, so each column is a fair pair:

```python
rows_of_shapes = [("short training", shade(a.shapes["new"][:8], 110)),
                  ("long training", shade(b.shapes["new"][:8], 110))]  # fmt: skip
show(make_sheet(rows_of_shapes), "pairs", "Eight shapes of the short and of the long training")
runs.cleanup()
```

![Eight shapes of the short and of the long training](expected/images/pairs.png)

Both models take the same time, as they should: they have the same size and the same number of steps.

Your eyes see the difference in quality at once: the short training makes rubble. But coverage and nearest-neighbor accuracy found no real difference. They only ask which real shape is most *similar*, and rubble is also most similar to something. The score "in one piece" caught it. This is why a report needs several scores, and always a picture.

## Before and after

This table compares the reporter of chapter 00 with the new one.

| | Before | Now |
|---|---|---|
| Autoencoder | F-score, distance, angle | The same, plus sharp edges and the worst place |
| Variety | Coverage | Coverage and nearest-neighbor accuracy |
| Copies | The closest training shape | The same, compared with unseen real shapes |
| Photo | Not tested | F-score with the true object, and the outline |
| Files | The mesh in memory | The exported file, opened again |
| Two models | You compare numbers by eye | A range for each difference, and a verdict |

## The script

`script.py` writes the full report for any finished run, or compares two. The command `flow3d eval` does the same:

```bash
uv run flow3d eval --run runs/m3-image-to-3d
uv run flow3d eval --run runs/new --compare runs/old
```

A new run can also use the full report from the start. Write `name = "full"` under `[reporter]` in its settings.

```python
import argparse
from pathlib import Path

from flow3d.core.pipeline import open_run
from flow3d.core.stages import build
from flow3d.eval.compare import as_table, compare_scores
from flow3d.eval.full import measure


def main(argv: list[str] | None = None) -> dict | list[dict]:
    """Write the report of one run, or compare it with another run."""
    parser = argparse.ArgumentParser(description="Score a finished model")
    parser.add_argument("--run", type=Path, required=True, help="a finished run folder")
    parser.add_argument("--compare", type=Path, help="another run, to compare with")
    parser.add_argument("--count", type=int, default=32, help="shapes for the comparison")
    args = parser.parse_args(argv)
    run = open_run(args.run)
    if args.compare is None:
        report = build("reporter", "full", run.settings).report(run)
        print(f"written: {args.run / 'report.json'} and {args.run / 'images/report.png'}")
        return report
    old, new = (measure(r, args.count, seeds=3) for r in (open_run(args.compare), run))
    rows = compare_scores(old.values, new.values)
    print(as_table(rows))
    return rows
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| The scores rise, but the shapes look worse | The score cannot see this mistake | Look at the pictures of every report, and add a score that sees it |
| The model has perfect variety, and [shapes look familiar](../../gallery/README.md#copied) | It hands out training shapes | Compare "copies" with the value for unseen real shapes |
| Coverage is low, and [all shapes look alike](../../gallery/README.md#all_alike) | The generator makes only a few kinds | Train longer, or lower the guidance |
| Your score is far better than in a paper | Another tolerance, another size of the objects, or test shapes that were in the training set | Use the same rule for both, and measure both yourself |
| Every small change seems to help | You compare single numbers without a range | Use more objects, pairs, and `compare_scores` |

## Going bigger

| | This chapter | Baseline | Pro size |
|---|---|---|---|
| Test objects | 64 | 200 | 1,000 and more |
| Seeds for each object | 2 | 3 | 4 |
| Trained models for each idea | 1 | 2 | 3 |
| Points for each surface | 20,000 | 100,000 | 1,000,000 |
| Comparison with photos | Outline | Outline, and a network such as DINOv2 | Several networks, and tests with people |
| People | You | 10 | 50 and more, who do not know the models |

Never choose your settings with the test objects. When you try 50 versions and keep the best, you have trained on the test, only slowly. Large projects keep a last set of objects that nobody touches until the end.

## Recap

- Score the autoencoder and the generator separately, because they fail in different ways.
- Every score is blind for something: an F-score of 0.95 can hide a missing leg.
- Variety scores need a comparison with real shapes and a check for copies.
- A difference counts only when its range does not contain 0.
- Pictures without color, and people, have the last word.

## Quiz

Answer first, then open the explanation.

**Question 1.** A chair without a leg gets an F-score of 0.95. Why so high?

- A. The F-score has a mistake
- B. A leg is only a small part of the surface, and the rest fits
- C. The tolerance is too small

<details><summary>Show the answer</summary>

- A is wrong. It does exactly what it promises: it counts points.
- B is right. The score is an average over the whole surface. It does not know what is important.
- C is wrong. A smaller tolerance would make the score lower, but not because of the leg.

Read again: [Break a chair on purpose](#break-a-chair-on-purpose).

</details>

**Question 2.** The nearest-neighbor accuracy of a generator is 98%. What does that mean?

- A. 98% of its shapes are good
- B. It copies the training shapes
- C. Its shapes are easy to tell apart from real ones

<details><summary>Show the answer</summary>

- A is wrong. This score is best at 50%, not at 100%.
- B is wrong. Copies of training shapes look like real shapes, so they get a value near 50%.
- C is right. Almost every shape has its nearest neighbor in its own set, so both sets differ.

Read again: [Score a whole set: variety](#score-a-whole-set-variety).

</details>

**Question 3.** Half of the new shapes have a very similar training shape. Is the model copying?

- A. Only if unseen real shapes have one much less often
- B. Yes, always
- C. No, because 50% is pure luck

<details><summary>Show the answer</summary>

- A is right. Simple objects look alike. Unseen real shapes show how often this happens without copying.
- B is wrong. Two simple stools look alike, even when nobody copied.
- C is wrong. The 50% belong to another score, the nearest-neighbor accuracy.

Read again: [Is it a copy?](#is-it-a-copy).

</details>

**Question 4.** The range of a difference goes from −0.01 to +0.04. What may you say?

- A. The new model is better by 0.015
- B. We have not found a real difference with this test
- C. Both models are equally good

<details><summary>Show the answer</summary>

- A is wrong. The range contains 0, so this gain can be luck.
- B is right. More objects would make the range smaller. Then a difference may appear.
- C is wrong. Our test is too small to know that.

Read again: [Is the difference real?](#is-the-difference-real).

</details>

**Question 5.** Why do we give both models the same photos?

- A. It saves memory
- B. It makes the scores higher
- C. Hard photos are hard for both, and this cancels out in the difference

<details><summary>Show the answer</summary>

- A is wrong. The memory stays the same.
- B is wrong. The scores stay the same. Only the range gets smaller.
- C is right. With pairs, small gains become visible with fewer objects.

Read again: [Is the difference real?](#is-the-difference-real).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch18.e1 | warm-up | Calculate an F-score from two lists of distances |
| ch18.e2 | warm-up | Name the score that sees each mistake |
| ch18.e3 | core | Build a shape that has a good score and is useless |
| ch18.e4 | core | Decide which of three new ideas really helped |
| ch18.e5 | stretch | Find copies that were turned to hide them |

## Further reading

- [What do single-view 3D reconstruction networks learn?](https://arxiv.org/abs/1905.03678): why the F-score replaced older scores, with clear pictures.
- [PointFlow](https://arxiv.org/abs/1906.12320): explains coverage and nearest-neighbor accuracy, and their weak points.
- [Dora](https://arxiv.org/abs/2412.17808): a test for autoencoders that looks at sharp edges.
- [Papers and tools for this course](../../docs/resources.md): the part about evaluation lists more tests.

**Next:** chapter 19 makes the generator several times faster. The comparison of this chapter tells us what the speed costs.
