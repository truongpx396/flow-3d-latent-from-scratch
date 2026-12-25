# %% [markdown]
# # Exercises: ways to store a shape
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import torch

from flow3d.core.conventions import Mesh, l_shape_distance, l_shape_mesh
from flow3d.core.exercises import check_all
from flow3d.geometry.distance import sphere_distance
from flow3d.geometry.points import sample_surface

# %% [markdown]
# ## ch02.e1 (warm-up): where does the surface cross?
#
# Two cell centers lie at the positions `a` and `b` on a line. The distances there are `da` and `db`, with different signs. Return the position where the straight line between them is zero.
#
# <details><summary>Hint</summary>
#
# Which share of the way from a to b do you have to walk? It is da / (da − db).
#
# </details>


# %%
def e1(a: float, b: float, da: float, db: float) -> float:
    """Position of the surface between a and b."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """The example of the lesson, and a turned one."""
    assert abs(answer(1, 2, -0.3, 0.7) - 1.3) < 1e-6, "The lesson finds 1.3 here."
    assert abs(answer(4, 2, 0.5, -1.5) - 3.5) < 1e-6, "Also try it with a larger than b."


# %% [markdown]
# ## ch02.e2 (warm-up): memory of a grid
#
# How many megabytes does a distance grid need? It has `n` cells per side, and each number takes 4 bytes. One megabyte is 1,000,000 bytes. Then return the largest `n` out of 64, 128, 256, 512 and 1024 that fits into 1,000 megabytes.
#
# <details><summary>Hint</summary>
#
# The grid has n · n · n cells. Try the five sizes one by one.
#
# </details>


# %%
def e2_megabytes(n: int) -> float:
    """Megabytes of a grid with n cells per side."""
    raise NotImplementedError


def e2_largest() -> int:
    """The largest size that fits into 1,000 megabytes."""
    raise NotImplementedError


def check_e2(megabytes, largest) -> None:
    """Two sizes, and the limit."""
    assert abs(megabytes(100) - 4) < 1e-9, "100 cells per side need 4 megabytes."
    assert abs(megabytes(64) - 1.048576) < 1e-9, "64 cells per side need about 1 megabyte."
    assert largest() == 512, "Compute the megabytes for all five sizes."


# %% [markdown]
# ## ch02.e3 (core): spot the mirrored shape
#
# You receive 2,000 surface points of the "L". Someone may have flipped one axis, or swapped two axes. Return `True` when the points still belong to the right "L".
#
# This is a very useful check for your own code. Run it on every new tool that reads or writes shapes.
#
# <details><summary>Hint</summary>
#
# Points on the surface have the distance zero. `l_shape_distance(points)` gives the distance to the right "L". Allow a tiny error.
#
# </details>


# %%
def e3(points: torch.Tensor) -> bool:
    """True when the points lie on the right "L"."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """The right shape, three flips and three swaps."""
    points, _ = sample_surface(l_shape_mesh(), 2000, torch.Generator().manual_seed(0))
    assert answer(points), "This one is the right shape."
    for axis in range(3):
        flip = torch.ones(3)
        flip[axis] = -1
        assert not answer(points * flip), f"You missed a flip of axis {'xyz'[axis]}."
    for order in ([1, 0, 2], [0, 2, 1], [2, 1, 0]):
        assert not answer(points[:, order]), f"You missed the axis order {order}."


# %% [markdown]
# ## ch02.e4 (core): join and cut with distances
#
# Distances make it easy to combine shapes. You have the distances to two shapes, `a` and `b`. Return the distances to three new shapes: both joined, only the shared part, and `a` with `b` cut away.
#
# <details><summary>Hint</summary>
#
# A point is in the joined shape when at least one distance is negative. Which one of min and max gives that? To cut away b, first turn b inside out with a minus sign.
#
# </details>


# %%
def e4(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Joined, shared, and a without b."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """Compare the signs on random points."""
    points = torch.rand(5000, 3, generator=torch.Generator().manual_seed(1)) - 0.5
    a, b = sphere_distance(points, 0.35), sphere_distance(points - torch.tensor([0.2, 0, 0]), 0.3)
    joined, shared, cut = answer(a, b)
    ina, inb = a < 0, b < 0
    assert torch.equal(joined < 0, ina | inb), "The joined shape is not right yet."
    assert torch.equal(shared < 0, ina & inb), "The shared part is not right yet."
    assert torch.equal(cut < 0, ina & ~inb), "The cut shape is not right yet."


# %% [markdown]
# ## ch02.e5 (stretch): inside or outside with a ray
#
# There is an older way to find the inside. Shoot a ray from the point in any direction, and count the triangles it hits. An odd number means inside. Write it for points (P, 3) and a mesh.
#
# Use the direction `(0.123, 0.456, 0.789)`. A ray along an axis can hit an edge exactly, and then it counts twice.
#
# <details><summary>Hint</summary>
#
# Solve point + t · direction = a + u · (b − a) + v · (c − a) for t, u and v. It is a hit when t > 0, u ≥ 0, v ≥ 0 and u + v ≤ 1. `torch.linalg.solve` solves many such systems at once. The matrix has the columns (−direction, b − a, c − a).
#
# </details>


# %%
def e5(points: torch.Tensor, mesh: Mesh) -> torch.Tensor:
    """True for points inside the mesh."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """Compare with the exact "L"."""
    points = torch.rand(2000, 3, generator=torch.Generator().manual_seed(2)) - 0.5
    right = l_shape_distance(points) < 0
    wrong = (answer(points, l_shape_mesh()) != right).sum().item()
    assert wrong == 0, f"{wrong} of 2000 points are on the wrong side."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch02.e1": lambda: check_e1(e1),
            "ch02.e2": lambda: check_e2(e2_megabytes, e2_largest),
            "ch02.e3": lambda: check_e3(e3),
            "ch02.e4": lambda: check_e4(e4),
            "ch02.e5": lambda: check_e5(e5),
        }
    )
