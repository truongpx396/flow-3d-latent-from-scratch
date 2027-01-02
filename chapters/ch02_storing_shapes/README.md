<!-- GENERATED from main.py: edit main.py, not this file -->
# Ways to Store a Shape

*Last verified: 2026-12-25.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch02_storing_shapes/main.ipynb), or on your own computer.

**In one sentence:** A shape can be stored as triangles, points, blocks, distances or soft blobs, and you can turn each form into the others.

**Everyday analogy:** One song can be sheet music, a recording or a piano roll. It is the same song, but each form is good for something else. You play from one, listen to another and edit the third.

## What you will build

A small toolbox that converts shapes between five forms. It includes marching cubes and a tiny renderer, both written by hand. Every tool is compared with a trusted library.

![Five ways to store a shape, and the conversions between them](images/forms.svg)

## At a glance

After this chapter you can:

- Explain meshes, points, voxels, distance fields and splats in one sentence each
- Convert one form into another with code you wrote yourself
- Choose the right form for a job, and name what it loses
- Notice a turned, mirrored or inside-out shape at first glance

| | |
|---|---|
| Read first | chapter 00, chapter 01 |
| Reading time | about 50 minutes |
| Computing time | about 1 minute on a laptop without a GPU |
| In Google Colab | up to 5 minutes, measured with a T4 |
| With the exercises | about 3.5 hours (estimate) |
| Memory and disk | 2 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (optional) |

## One test shape for everything

We use a letter "L" with three arms of different lengths. The tall arm points up (+y), the medium arm points right (+x), and the short arm points to the front (+z).

Why such a dull shape? Because it never looks right by accident. A ball looks fine even when your code mirrors it. The "L" gives you away at once.

Our axes are the same everywhere in this course:

| Rule | Value |
|---|---|
| Up | +y |
| Front | +z |
| Size | The longest side is 1, centered at the origin |
| Faces | Counter-clockwise, seen from outside |
| Distance | Negative inside, positive outside |

## Meshes: a skin of triangles

A **mesh** is two lists. The first holds points in space, called **vertices**. The second holds triangles, called **faces**. Each face names three vertices by their numbers.

The order of the three numbers matters. Seen from outside, they run counter-clockwise. This tells every program which side is out. The direction that points straight out of a face is its **normal**.

```python
import torch

from flow3d.core.conventions import l_shape_mesh
from flow3d.core.show import show_mesh

mesh = l_shape_mesh()
print("vertices:", mesh.vertices.shape, " faces:", mesh.faces.shape)
print("first face joins vertices", mesh.faces[0].tolist())
show_mesh(mesh, "l_shape", "The test shape: tall arm up, medium arm right, short arm front")
```

Expected output:

```text
vertices: (20, 3)  faces: (36, 3)
first face joins vertices [3, 2, 1]
```

[![The test shape: tall arm up, medium arm right, short arm front](expected/images/l_shape.png)](expected/images/l_shape.glb)

Meshes are small and exact, and every 3D program reads them. But they are hard for a network to produce. How many triangles should there be, and in which order? That is why generators work with other forms, and make a mesh only at the end.

## How far is a point from a triangle?

Distances are the bridge from meshes to all other forms. So we start with one point and one triangle.

### Work it out on paper

Take the triangle with the corners (0, 0, 0), (4, 0, 0) and (0, 3, 0). It lies flat on the ground, where z = 0.

| Point | Nearest place | Distance |
|---|---|---|
| (1, 1, 2) | Straight below, inside the triangle | 2 |
| (2, −1, 0) | On the bottom edge, at (2, 0, 0) | 1 |
| (5, 0, 0) | The corner (4, 0, 0) | 1 |
| (4, 3, 0) | On the long edge, at (2.56, 1.08, 0) | 2.4 |

For the last row, the long edge lies on the line 3x + 4y = 12. The distance to a line is \|3 · 4 + 4 · 3 − 12\| / 5 = 12 / 5 = 2.4.

So there are only two cases. If the point is above the inside of the triangle, the plane is nearest. Otherwise one of the three edges is nearest, and that includes the corners.

```python
import torch

from flow3d.core.conventions import Mesh


def sphere_distance(points: torch.Tensor, radius: float) -> torch.Tensor:
    """Exact signed distance from points (..., 3) to a ball around the origin."""
    return points.norm(dim=-1) - radius


def edge_distance(points: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance from points (P, 3) to the line pieces a-b (F, 3), shape (P, F)."""
    along = b - a
    to_point = points[:, None] - a
    share = (to_point * along).sum(-1) / (along * along).sum(-1).clamp(min=1e-20)
    nearest = share.clamp(0, 1)[..., None] * along  # stay between the two ends
    return (to_point - nearest).norm(dim=-1)


def triangle_distance(points: torch.Tensor, corners: torch.Tensor) -> torch.Tensor:
    """Distance from points (P, 3) to triangles (F, 3, 3), shape (P, F)."""
    a, b, c = corners.unbind(dim=1)
    normal = torch.nn.functional.normalize(torch.linalg.cross(b - a, c - a), dim=-1)
    above = torch.ones(len(points), len(a), dtype=torch.bool)
    edges = []
    for start, end in ((a, b), (b, c), (c, a)):
        inward = torch.linalg.cross(normal, end - start)
        above &= ((points[:, None] - start) * inward).sum(-1) > 0
        edges.append(edge_distance(points, start, end))
    plane = ((points[:, None] - a) * normal).sum(-1).abs()
    nearest_edge = torch.stack(edges).amin(dim=0)
    return torch.where(above & (normal.norm(dim=-1) > 0), plane, nearest_edge)


def mesh_distance(points: torch.Tensor, mesh: Mesh, pairs: int = 4_000_000) -> torch.Tensor:
    """Distance from points (P, 3) to the nearest triangle, without a sign, shape (P,)."""
    corners = torch.as_tensor(mesh.vertices[mesh.faces], dtype=points.dtype)
    rows = max(1, pairs // len(corners))  # work in parts, to save memory
    return torch.cat([triangle_distance(p, corners).amin(dim=1) for p in points.split(rows)])
```

Let us check the table.

```python
from flow3d.geometry.distance import triangle_distance

corners = torch.tensor([[[0.0, 0, 0], [4, 0, 0], [0, 3, 0]]])
points = torch.tensor([[1.0, 1, 2], [2, -1, 0], [5, 0, 0], [4, 3, 0]])
print([round(d, 3) for d in triangle_distance(points, corners)[:, 0].tolist()])
```

Expected output:

```text
[2.0, 1.0, 1.0, 2.4]
```

## Inside or outside?

A distance has no direction yet. We also want to know the side. Imagine you stand at the point and turn your head to follow the surface.

In 2D, picture a fence around you. You follow it with your eyes once around. If you are inside, you turn a full circle, which is 360°. If you are outside, you turn right and then back again, which adds up to 0°.

In 3D, the full circle becomes a full sphere of view. Each triangle covers a part of it. We add up all parts, and divide by the full sphere. The result is the **winding number**: 1 inside and 0 outside.

The great thing is what happens with a broken mesh. If one triangle is missing, the sum is a little less than 1. So we ask "is it more than one half?", and small holes do no harm.

```python
import math

import torch

from flow3d.core.conventions import Mesh
from flow3d.geometry.distance import mesh_distance


def winding_number(points: torch.Tensor, mesh: Mesh, pairs: int = 4_000_000) -> torch.Tensor:
    """How often the surface wraps around each point (P, 3): 1 inside, 0 outside."""
    corners = torch.as_tensor(mesh.vertices[mesh.faces], dtype=points.dtype)
    parts = []
    for some in points.split(max(1, pairs // len(corners))):
        a, b, c = (corners - some[:, None, None]).unbind(dim=2)  # seen from the point
        la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
        volume = (a * torch.linalg.cross(b, c)).sum(-1)
        ab, bc, ca = (a * b).sum(-1), (b * c).sum(-1), (c * a).sum(-1)
        angle = 2 * torch.atan2(volume, la * lb * lc + ab * lc + bc * la + ca * lb)
        parts.append(angle.sum(dim=1) / (4 * math.pi))  # 4 pi is the full sphere
    return torch.cat(parts)


def inside(points: torch.Tensor, mesh: Mesh) -> torch.Tensor:
    """True for points inside the mesh. Small holes do no harm."""
    return winding_number(points, mesh) > 0.5


def signed_distance(points: torch.Tensor, mesh: Mesh) -> torch.Tensor:
    """Distance to the surface: negative inside, positive outside."""
    distance = mesh_distance(points, mesh)
    return torch.where(inside(points, mesh), -distance, distance)
```

The formula for `angle` is the only magic here. It gives the part of the view that one triangle covers, and it was published by Van Oosterom and Strackee in 1983. The tests compare it with the library `libigl`.

```python
from flow3d.core.conventions import Mesh
from flow3d.geometry.inside import signed_distance, winding_number

two = torch.tensor([[-0.2, 0.3, -0.1], [0.4, 0.4, 0.4]])
print("whole mesh:      ", [round(w, 2) for w in winding_number(two, mesh).tolist()])
broken = Mesh(mesh.vertices, mesh.faces[4:])
print("4 faces missing: ", [round(w, 2) for w in winding_number(two, broken).tolist()])
print("faces turned in: ", [round(w, 2) for w in winding_number(two, mesh.flipped()).tolist()])
print("signed distances:", [round(d, 2) for d in signed_distance(two, mesh).tolist()])
```

Expected output:

```text
whole mesh:       [1.0, 0.0]
4 faces missing:  [0.99, -0.0]
faces turned in:  [-1.0, 0.0]
signed distances: [-0.1, 0.64]
```

The third line shows how to find an inside-out mesh: its winding number is −1.

## Voxels and distance grids

Cut the cube into small cells, like a stack of dice. A cell of such a grid is a **voxel**. We can store one of two things in each cell.

- **Full or empty.** This is simple, but the surface looks like toy bricks.
- **The signed distance to the surface.** The numbers change smoothly, and the surface is where they cross zero. This is a **signed distance field (SDF)**. Stored in a grid, we call it a **distance grid**.

### Why distances beat blocks

Look at one row of three cells, with centers at 0, 1 and 2. The surface is at 1.3.

- Full or empty: the first two cells are full. The surface could be anywhere between 1 and 2.
- Distances: the values are −1.3, −0.3 and 0.7. A straight line between −0.3 and 0.7 crosses zero at 1 + 0.3 / (0.3 + 0.7) = 1.3. That is exact.

So a distance grid knows where the surface is *between* the cells.

```python
import numpy as np
import torch

from flow3d.core.conventions import Mesh, cell_centers
from flow3d.geometry.inside import signed_distance


def mesh_to_grid(mesh: Mesh, n: int) -> torch.Tensor:
    """Signed distance at every cell center of an n x n x n grid."""
    return signed_distance(cell_centers(n).reshape(-1, 3), mesh).view(n, n, n)
```

For the blocks we draw a square wherever a full cell touches an empty one. Two full neighbors have no wall between them.

```python
def voxels_to_mesh(full: torch.Tensor) -> Mesh:
    """The outer walls of all full cells, as a mesh made of squares."""
    n, corners = full.shape[0], []
    padded = torch.nn.functional.pad(full, (1,) * 6)  # empty cells all around
    for axis in range(3):
        for side in (0, 1):
            neighbor = torch.roll(padded, 1 - 2 * side, dims=axis)
            wall = torch.nonzero(padded & ~neighbor) - 1  # full here, empty next door
            u, v = (axis + 1) % 3, (axis + 2) % 3
            ring = torch.zeros(4, 3, dtype=torch.long)
            ring[:, axis] = side
            ring[:, u], ring[:, v] = torch.tensor([0, 1, 1, 0]), torch.tensor([0, 0, 1, 1])
            ring = ring if side else ring.flip(0)  # counter-clockwise from outside
            corners.append((wall[:, None] + ring).reshape(-1, 3))
    every = torch.cat(corners)
    points, number = torch.unique(every, dim=0, return_inverse=True)  # share equal corners
    squares = number.view(-1, 4)
    faces = torch.cat([squares[:, [0, 1, 2]], squares[:, [0, 2, 3]]])
    return Mesh(points.numpy().astype(np.float64) / n - 0.5, faces.numpy())
```

Let us store the "L" in a small grid. The row below starts outside the medium arm and walks into it, so the sign changes on the way.

```python
from flow3d.core.show import show
from flow3d.geometry.voxels import mesh_to_grid, voxels_to_mesh

grid = mesh_to_grid(mesh, 20)
print("grid:", tuple(grid.shape), " full cells:", int((grid < 0).sum()))
print("one row of distances:", [round(d, 2) for d in grid[2:8, 2, 8].tolist()])
show_mesh(voxels_to_mesh(grid < 0), "blocks", "The same L, built from 20 x 20 x 20 blocks")
```

Expected output:

```text
grid: (20, 20, 20)  full cells: 512
one row of distances: [0.07, 0.02, -0.03, -0.08, -0.11, -0.08]
```

[![The same L, built from 20 x 20 x 20 blocks](expected/images/blocks.png)](expected/images/blocks.glb)

## Marching cubes: from distances back to triangles

How do we get a mesh out of a distance grid? **Marching cubes** visits every little cube between eight cell centers. Each corner of the cube is either inside or outside. The surface must pass between the inside corners and the outside corners.

1. Find the edges of the cube with one end inside and the other end outside. The surface cuts each of them once.
2. Find the exact place on the edge, with the straight line from the last section.
3. Join the cuts to triangles.

For step 3, most programs copy a famous table with 256 rows. We build it ourselves, with one rule. On each side of the cube, walk around the four corners. Whenever you leave a group of inside corners, draw a line back to where you entered it. The lines of all six sides join into closed loops, and each loop is filled with triangles.

![One corner inside gives one triangle. Four corners inside give a square](images/cubes.svg)

Two neighbors share a side, and both use the same rule there. So their lines always match, and the mesh has no gaps.

```python
import numpy as np
import torch

from flow3d.core.conventions import Mesh, with_border

CORNERS = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)])
NUMBER = {tuple(c): i for i, c in enumerate(CORNERS.tolist())}


def cube_sides() -> list[list[int]]:
    """The corner numbers of all six sides, counter-clockwise seen from outside."""
    sides = []
    for axis in range(3):
        for side in (0, 1):
            ring = []
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                corner = [0, 0, 0]
                corner[axis], corner[(axis + 1) % 3], corner[(axis + 2) % 3] = side, u, v
                ring.append(NUMBER[tuple(corner)])
            sides.append(ring if side else ring[::-1])
    return sides
```

Now the rule itself. `following` remembers, for each cut edge, which cut edge comes next. The loop at the end follows these steps until it is back at the start.

```python
def triangles_for(case: int) -> list[list[tuple[int, int]]]:
    """Triangles for one of the 256 cases. Each corner of a triangle is a cut cube edge."""
    full = [bool(case >> i & 1) for i in range(8)]
    following = {}
    for ring in cube_sides():
        for i in range(4):
            if full[ring[i]] and not full[ring[(i + 1) % 4]]:  # we leave the inside here
                j = i
                while full[ring[j - 1]]:  # walk back to where we came in
                    j -= 1
                came_in = tuple(sorted((ring[j - 1], ring[j])))
                following[came_in] = tuple(sorted((ring[i], ring[(i + 1) % 4])))
    triangles = []
    while following:
        loop = [next(iter(following))]
        while loop[0] != (after := following.pop(loop[-1])):
            loop.append(after)
        triangles += [[loop[0], loop[k], loop[k + 1]] for k in range(1, len(loop) - 1)]
    return triangles


TABLE = [triangles_for(case) for case in range(256)]
```

With the table, the main function is short. It gives each cut edge one number, so neighboring triangles share their vertices.

```python
def marching_cubes(grid: torch.Tensor) -> Mesh:
    """The surface of a distance grid (n, n, n), where the distance is zero."""
    n = grid.shape[0]
    values = with_border(grid[None].float())[0].numpy()  # so that no surface is cut off
    m = n + 2
    case = np.zeros((m - 1,) * 3, dtype=np.int64)
    for i, (x, y, z) in enumerate(CORNERS):
        case += (values[x : x + m - 1, y : y + m - 1, z : z + m - 1] < 0).astype(np.int64) << i
    found = []
    for k in np.unique(case):
        cubes = np.argwhere(case == k)
        for triangle in TABLE[k]:
            ends = [np.stack([cubes + CORNERS[e] for e in edge], axis=1) for edge in triangle]
            found.append(np.stack(ends, axis=1))  # (cubes, 3 cuts, 2 ends, 3)
    if not found:
        return Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    ends = np.concatenate(found).reshape(-1, 2, 3)
    flat = ends @ np.array([m * m, m, 1])
    _, first, number = np.unique(flat @ np.array([m**3, 1]), return_index=True, return_inverse=True)
    a, b = ends[first, 0], ends[first, 1]
    va, vb = values[tuple(a.T)], values[tuple(b.T)]
    share = (va / (va - vb))[:, None]  # where the straight line crosses zero
    vertices = a + share * (b - a)
    return Mesh((vertices - 0.5) / n - 0.5, number.reshape(-1, 3))
```

Now the full circle: mesh to distances and back to a mesh.

```python
from flow3d.core.conventions import signed_volume
from flow3d.core.metrics import mesh_is_closed
from flow3d.geometry.marching_cubes import marching_cubes

back = marching_cubes(mesh_to_grid(mesh, 32))
print("faces:", len(back.faces), " closed:", mesh_is_closed(back))
print(f"volume before {signed_volume(mesh):.4f}, after {signed_volume(back):.4f}")
show_mesh(back, "back", "The L after a trip through a 32 x 32 x 32 distance grid")
```

Expected output:

```text
faces: 2764  closed: True
volume before 0.0640, after 0.0622
```

[![The L after a trip through a 32 x 32 x 32 distance grid](expected/images/back.png)](expected/images/back.glb)

Look closely at the edges of the result. They are cut off a little, because a straight line inside one cube cannot make a corner. Chapter 12 repairs this.

## Points: a cloud on the surface

Points are the simplest form. A **point cloud** is a list of positions on the surface. We often store the normal at each point too.

How do you spread points evenly? Large triangles must receive more points than small ones. So we pick a triangle by its area, and then a random place in it.

```python
import torch

from flow3d.core.conventions import Mesh


def sample_surface(mesh: Mesh, count: int, generator: torch.Generator) -> tuple:
    """Random points spread evenly over a mesh, and the normal at each of them."""
    corners = torch.as_tensor(mesh.vertices[mesh.faces], dtype=torch.float32)
    a, ab, ac = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    normal = torch.linalg.cross(ab, ac)  # its length is twice the area
    ends = normal.norm(dim=-1).double().cumsum(0)  # lay all areas in one long line
    spots = torch.rand(count, generator=generator, dtype=torch.float64) * ends[-1]
    face = torch.searchsorted(ends, spots).clamp(max=len(ends) - 1)
    u, v = torch.rand(2, count, 1, generator=generator)
    beyond = u + v > 1  # these fall outside the triangle, so fold them back
    u, v = torch.where(beyond, 1 - u, u), torch.where(beyond, 1 - v, v)
    points = a[face] + u * ab[face] + v * ac[face]
    return points, torch.nn.functional.normalize(normal[face], dim=-1)


def farthest_points(points: torch.Tensor, count: int) -> torch.Tensor:
    """Pick points far from each other: each new one is the farthest from all chosen ones."""
    chosen, gap = [0], (points - points[0]).norm(dim=-1)
    for _ in range(count - 1):
        chosen.append(int(gap.argmax()))
        gap = torch.minimum(gap, (points - points[chosen[-1]]).norm(dim=-1))
    return torch.tensor(chosen)
```

The second function picks a few well-spread points from many. This is **farthest point sampling (FPS)**. Chapter 09 needs it.

```python
from flow3d.core.plots import point_plot
from flow3d.geometry.points import farthest_points, sample_surface

cloud, normals = sample_surface(mesh, 3000, torch.Generator().manual_seed(0))
few = cloud[farthest_points(cloud, 150)]
views = [("3000 random points, from the front", 4 * cloud[:, :2]),
         ("150 random points", 4 * cloud[:150, :2]), ("150 well-spread points", 4 * few[:, :2])]
show(point_plot(views), "points", "Random points form clumps and gaps. Well-spread points do not")
```

![Random points form clumps and gaps. Well-spread points do not](expected/images/points.png)

A point cloud has no surface between its points. So it is easy to make and to feed into a network, but hard to print or to paint.

## Splats: soft blobs

A **splat** is a point with a size, a direction, a color and an opacity. Thousands of them overlap, and together they look like a photo. Below, each splat is a round soft blob. We draw them with one formula: the brightness falls off with the distance from the center.

```python
from PIL import Image

from flow3d.core.pictures import view_axes


def draw_splats(centers, normals, radius: float, size: int = 200) -> torch.Tensor:
    """Mix soft blobs into one picture. Blobs in front count more."""
    right, up, toward = view_axes(35, 25)
    line = (torch.arange(size) + 0.5) / size * 1.5 - 0.75
    y, x = torch.meshgrid(-line, line, indexing="ij")
    front = (normals @ toward) > 0
    centers, normals = centers[front], normals[front]
    order = (centers @ toward).argsort(descending=True)  # nearest first
    picture, light = torch.zeros(size, size), torch.ones(size, size)
    for center, normal in zip(centers[order], normals[order]):
        far = (x - center @ right) ** 2 + (y - center @ up) ** 2
        cover = 0.9 * torch.exp(-far / (2 * radius**2))
        picture += light * cover * (0.35 + 0.65 * (normal @ toward))
        light *= 1 - cover  # what is behind receives less light
    return picture + light * 0.97


pictures = [draw_splats(cloud[:k], normals[:k], r) for k, r in ((150, 0.03), (3000, 0.012))]
image = Image.fromarray((torch.cat(pictures, 1).clamp(0, 1) * 255).byte().numpy())
show(image, "splats", "Left: 150 large splats. Right: 3000 small ones")
```

![Left: 150 large splats. Right: 3000 small ones](expected/images/splats.png)

Splats are fast to draw and good at hair, leaves and glass. But they have no surface, so you cannot 3D print them. Chapter 17 builds a real splat decoder.

## A tiny renderer

We want to look at shapes without any 3D program. A **renderer** turns a mesh into a picture. Ours works like this:

1. Place a camera, and find out where each vertex lands in the picture.
2. For each triangle, list the pixels that it may cover.
3. For each pixel, keep the triangle that is nearest to the camera.
4. Color the pixel by the angle between the surface and the light.

Step 3 needs a **depth map**: a picture that stores the distance to the camera instead of a color.

```python
import math

import torch
import torch.nn.functional as F

from flow3d.core.conventions import Mesh
from flow3d.core.pictures import BLUE, view_axes


def candidates(low: torch.Tensor, high: torch.Tensor) -> tuple:
    """Every (triangle, row, column) inside the boxes low..high, each (F, 2)."""
    wide = (high - low + 1).clamp(min=0)
    count = wide[:, 0] * wide[:, 1]
    face = torch.repeat_interleave(torch.arange(len(low)), count)
    step = torch.arange(len(face)) - (count.cumsum(0) - count)[face]
    column = low[face, 0] + step % wide[face, 0]
    return face, low[face, 1] + step // wide[face, 0], column


def cover(flat: torch.Tensor, size: int) -> tuple:
    """Which pixels each flat triangle (F, 3, 2) covers, and the weight of its corners."""
    low = flat.amin(dim=1).floor().long().clamp(0, size)
    high = flat.amax(dim=1).ceil().long().clamp(-1, size - 1)
    face, row, column = candidates(low, high)
    pixel = torch.stack([column + 0.5, row + 0.5], dim=-1)
    a, b, c = flat[face].unbind(dim=1)

    def area(p, q, r):
        """Twice the area of flat triangles, with a sign."""
        return (q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0])

    parts = torch.stack([area(pixel, b, c), area(a, pixel, c), area(a, b, pixel)], dim=-1)
    weight = parts / area(a, b, c)[:, None]
    hit = (weight >= 0).all(dim=-1)  # also False for triangles without any area
    return face[hit], row[hit], column[hit], weight[hit]
```

The main function puts the camera at a given distance and angle. It returns four pictures, because later chapters need all of them.

```python
def render(
    mesh: Mesh,
    size: int = 256,
    turn: float = 35.0,
    tilt: float = 25.0,
    distance: float = 2.0,
    view: float = 40.0,
    color: tuple = BLUE,
) -> dict[str, torch.Tensor]:
    """Draw a mesh. Returns "color" and "normal" (size, size, 3), "depth" and "mask"."""
    axes = view_axes(turn, tilt)  # right, up, toward the camera
    corners = torch.as_tensor(mesh.vertices[mesh.faces], dtype=torch.float32)
    seen = corners @ axes.T
    deep = distance - seen[..., 2]  # how far each corner is in front of the camera
    zoom = 0.5 / math.tan(math.radians(view) / 2)
    flat = torch.stack([seen[..., 0], -seen[..., 1]], dim=-1) / deep[..., None] * zoom + 0.5
    face, row, column, weight = cover(flat * size, size)
    near = 1 / (weight / deep[face]).sum(-1)  # 1 / depth is straight in the picture
    place = row * size + column
    depth = torch.full((size * size,), math.inf).scatter_reduce(0, place, near, "amin")
    first = near == depth[place]
    owner = torch.full((size * size,), -1).scatter_(0, place[first], face[first])
    edge1, edge2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    normals = F.normalize(torch.linalg.cross(edge1, edge2), dim=-1)
    light = F.normalize(0.5 * axes[0] + 0.8 * axes[1] + axes[2], dim=0)
    mask, normal = owner >= 0, normals[owner]
    bright = 0.35 + 0.65 * (normal @ light).clamp(min=0)
    paint = torch.tensor(color) / 255 * bright[:, None]
    return {
        "color": torch.where(mask[:, None], paint, 0.965).view(size, size, 3),
        "normal": torch.where(mask[:, None], normal, 0.0).view(size, size, 3),
        "depth": torch.where(mask, depth, 0.0).view(size, size),
        "mask": mask.view(size, size),
    }
```

Here is the "L" as color, depth and normals. In the depth picture, bright means near. In the last picture, red, green and blue stand for the x, y and z direction of the normal.

```python
from flow3d.geometry.render import render

picture = render(mesh, size=220)
near = picture["depth"][picture["mask"]]
print(f"the camera is 2 away; the shape lies between {near.min():.2f} and {near.max():.2f}")
depth = torch.where(picture["mask"], 1 - (picture["depth"] - 1.4) / 1.2, 0)
panels = [picture["color"], depth[..., None].expand(-1, -1, 3), picture["normal"] / 2 + 0.5]
image = Image.fromarray((torch.cat(panels, 1).clamp(0, 1) * 255).byte().numpy())
show(image, "render", "The L from our renderer: color, depth and normals")
```

Expected output:

```text
the camera is 2 away; the shape lies between 1.84 and 2.32
```

![The L from our renderer: color, depth and normals](expected/images/render.png)

## Which form loses how much?

Time to measure. We store a perfect ball in blocks and in distances, at three sizes. Then we turn both into meshes. How far do the normals point in the wrong direction?

```python
from flow3d.core.conventions import cell_centers
from flow3d.core.plots import line_plot
from flow3d.geometry.distance import sphere_distance


def normal_error(ball: Mesh) -> float:
    """Average angle in degrees between the mesh normals and those of a perfect ball."""
    points, normals = sample_surface(ball, 4000, torch.Generator().manual_seed(0))
    truth = torch.nn.functional.normalize(points, dim=-1)
    return torch.rad2deg((normals * truth).sum(-1).clamp(-1, 1).arccos()).mean().item()


sizes, errors = (16, 32, 64), {"voxels": [], "field": []}
for n in sizes:
    ball = sphere_distance(cell_centers(n), 0.4)
    errors["voxels"].append(normal_error(voxels_to_mesh(ball < 0)))
    errors["field"].append(normal_error(marching_cubes(ball)))
    blocks, distances = errors["voxels"][-1], errors["field"][-1]
    print(f"{n} cells: blocks {blocks:.1f} degrees, distances {distances:.1f} degrees")
chart = line_plot({"blocks": (sizes, errors["voxels"]), "distances": (sizes, errors["field"])},
                  "Error of the surface direction", "cells per side", "degrees")
show(chart, "errors", "Blocks stay wrong at every size, and distances get better and better")
```

Expected output:

```text
16 cells: blocks 43.4 degrees, distances 3.5 degrees
32 cells: blocks 45.6 degrees, distances 1.7 degrees
64 cells: blocks 44.8 degrees, distances 0.9 degrees
```

![Blocks stay wrong at every size, and distances get better and better](expected/images/errors.png)

This result surprises many people. Smaller blocks do not help the normals at all, because every wall still faces along an axis. With distances, the error halves each time the grid gets twice as fine.

But finer grids are expensive. Twice as many cells per side means 8 times as many numbers:

| Form | Numbers for our L | Good at | Bad at |
|---|---|---|---|
| Mesh | 20 vertices and 36 faces | Exact, small, works everywhere | Hard for a network to produce |
| Points | 3,000 × 3 = 9 thousand | Easy to read into a network | No surface between the points |
| Voxels, 64³ | 262 thousand bits | Simple, any number of holes | Blocky, grows with n³ |
| Distance grid, 64³ | 262 thousand numbers | Smooth, easy to turn into a mesh | Grows with n³, needs closed shapes |
| Splats | 3,000 × 14 = 42 thousand | Looks real, fast to draw | No surface to print or edit |

So a 3D generator usually learns distances, compresses them, and makes a mesh or splats at the very end. That is the plan of this whole course.

## Use it on your own files

The file `script.py` puts the toolbox to work. It reads a mesh file, turns it into a distance grid and writes the mesh that comes back.

```python
import argparse
from pathlib import Path

from flow3d.core.conventions import normalize, read_mesh, write_mesh
from flow3d.core.settings import load
from flow3d.geometry.marching_cubes import marching_cubes
from flow3d.geometry.voxels import mesh_to_grid


def main(argv: list[str] | None = None) -> None:
    """Send a mesh through a distance grid, and save what comes back."""
    parser = argparse.ArgumentParser(description="Mesh to distance grid, and back")
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("changes", nargs="*", help="such as data.grid=64")
    args = parser.parse_args(argv)
    n = load(args.config, args.changes).data.grid
    mesh, _, _ = normalize(read_mesh(args.source))
    back = marching_cubes(mesh_to_grid(mesh, n))
    write_mesh(args.target, back)
    print(f"{args.source.name}: {len(mesh.faces)} faces in, {len(back.faces)} faces out")
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| The shape lies on its side | The file has +z up, and ours has +y | Read it with `read_mesh(path, up="z")` |
| In another program, the shape is [tiny, huge or on its back](../../gallery/README.md#wrong_scale) | That program expects another unit or up direction | Set both when you load the file |
| The shape looks fine but [is mirrored](../../gallery/README.md#mirrored) | One axis was flipped, or two were swapped | Send the "L" through your code and look at the arms |
| The mesh is [black or see-through](../../gallery/README.md#inside_out) | The faces point inward | Check that `signed_volume` is positive |
| Everything counts as "outside" | The faces are turned, so the winding number is −1 | Turn them with `mesh.flipped()` |
| The surface has a hole at the edge of the cube | The shape touches the border | Add a border of outside cells, as `with_border` does |
| Thin parts disappear, or [have holes](../../gallery/README.md#holes) | They are thinner than one cell | Use a finer grid |

## Going bigger

| | This chapter | Pro size |
|---|---|---|
| Grid | 32³, all cells | 1024³, only the cells near the surface (chapter 13) |
| Distances | Every point against every triangle | A search tree that skips far triangles |
| Marching cubes | NumPy on the processor | The same table on a graphics card |
| Renderer | One light, flat colors | Mitsuba (chapter 03) and splats (chapter 17) |

## Recap

- Meshes are exact and small, but hard for a network to produce.
- The winding number tells inside from outside, even when the mesh has small holes.
- A distance grid knows where the surface lies between its cells, and blocks do not.
- Marching cubes turns distances into triangles with one simple rule per cube side.
- Send an unsymmetric shape through every conversion, and check that it comes back unturned.

## Quiz

Answer first, then open the explanation.

**Question 1.** The winding number of a point is −1. What does that tell you?

- A. The point is outside the mesh
- B. The point is inside a mesh whose faces are turned inward
- C. The mesh has a hole

<details><summary>Show the answer</summary>

- A is wrong. Outside points have the winding number 0.
- B is right. The surface wraps around the point once, but its faces look the wrong way.
- C is wrong. A hole gives a value between 0 and 1, such as 0.97.

Read again: [Inside or outside?](#inside-or-outside).

</details>

**Question 2.** Two neighbor cells hold the distances −0.1 and 0.3. The cells are 1 apart. Where is the surface?

- A. 0.25 from the first cell
- B. 0.5 from the first cell
- C. 0.75 from the first cell

<details><summary>Show the answer</summary>

- A is right. 0.1 / (0.1 + 0.3) = 0.25. The surface is closer to the cell with the smaller distance.
- B is wrong. This would be right for full and empty cells, where nothing more is known.
- C is wrong. This is the distance from the second cell.

Read again: [Voxels and distance grids](#voxels-and-distance-grids).

</details>

**Question 3.** You double the cells per side of a distance grid. How much more memory does it need?

- A. 2 times
- B. 4 times
- C. 8 times

<details><summary>Show the answer</summary>

- A is wrong. The grid grows along three directions, not one.
- B is wrong. That is how the surface grows. But a dense grid stores all cells.
- C is right. 2 × 2 × 2 = 8. This is why chapter 13 keeps only the cells near the surface.

Read again: [Which form loses how much?](#which-form-loses-how-much).

</details>

**Question 4.** Why is an "L" with three different arms a better test shape than a ball?

- A. It has fewer triangles
- B. It looks different after every turn or flip
- C. Its distances are easier to compute

<details><summary>Show the answer</summary>

- A is wrong. Speed is not the point here.
- B is right. A mirrored ball looks the same as before, so the mistake stays hidden.
- C is wrong. The formula for a ball is in fact the easiest of all.

Read again: [One test shape for everything](#one-test-shape-for-everything).

</details>

**Question 5.** You want to 3D print a generated shape. Which form is the worst choice?

- A. A distance grid
- B. A closed mesh
- C. Splats

<details><summary>Show the answer</summary>

- A is wrong. Marching cubes turns it into a mesh that can be printed.
- B is wrong. This is what a printer program wants.
- C is right. Soft blobs have no surface, so there is nothing to print.

Read again: [Splats: soft blobs](#splats-soft-blobs).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch02.e1 | warm-up | Find where the surface crosses an edge |
| ch02.e2 | warm-up | Compute the memory of finer grids |
| ch02.e3 | core | Spot a mirrored shape |
| ch02.e4 | core | Build two shapes from one with distances |
| ch02.e5 | stretch | Find inside and outside with a ray |

## Further reading

- [3D basics](../../docs/resources.md#stage-0-3d-basics) links to distance formulas, marching cubes and mesh tools.
- [Usable assets](../../docs/resources.md#9-turning-latents-into-usable-assets) shows how sharp edges are kept, and how splats are made.
- [Tools](../../docs/resources.md#6-tools) lists fast libraries for every conversion in this chapter.
