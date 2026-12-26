# %% [markdown]
# # Exercises: shapes as sets of vectors
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import torch

from flow3d.core.conventions import cell_centers
from flow3d.core.exercises import check_all
from flow3d.nn.attention import attention

# %% [markdown]
# ## ch09.e1 (warm-up): one vector by hand
#
# One vector asks two points. The matches after scaling are 0 and 1.0986, which is the logarithm of 3. The values of the points are (8, 0) and (0, 4). What does the vector get?
#
# <details><summary>Hint</summary>
#
# The softmax takes e to the power of each match: 1 and 3. Divide both by their sum.
#
# </details>


# %%
def e1() -> tuple[float, float]:
    """The two numbers of the vector."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """Compare with the attention of chapter 05."""
    keys, values = torch.tensor([[1.0], [3.0]]).log(), torch.tensor([[8.0, 0.0], [0.0, 4.0]])
    right = attention(torch.ones(1, 1), keys, values)[0][0]
    assert torch.allclose(torch.tensor(answer()), right), "First the shares, then the mix."


# %% [markdown]
# ## ch09.e2 (warm-up): numbers to store
#
# How many numbers does each form need for one shape?
#
# 1. A distance grid with 128 cells per side.
# 2. The codes of a grid autoencoder: one code with 8 numbers for each cube of 8 × 8 × 8 cells.
# 3. A set of 512 vectors with 16 numbers.
#
# <details><summary>Hint</summary>
#
# In the second form there are 16 cubes per side.
#
# </details>


# %%
def e2() -> tuple[int, int, int]:
    """Numbers in the grid, in the codes, and in the set."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """One after the other."""
    names = ("the grid", "the codes", "the set")
    right = (128**3, (128 // 8) ** 3 * 8, 512 * 16)
    for name, given, wanted in zip(names, answer(), right, strict=True):
        assert given == wanted, f"Count {name} again."


# %% [markdown]
# ## ch09.e3 (core): points on sharp edges
#
# A box has six sides and twelve edges. Points that are spread evenly over the sides almost never hit an edge. Write a function that returns `count` points on a box. A share of `sharp` must lie exactly on edges, and the others anywhere on the sides. The box is centered at zero, and `half` holds half of its size along x, y and z.
#
# <details><summary>Hint</summary>
#
# Start with random points inside the box. On a side, one of the three coordinates is at its limit. On an edge, two are. `torch.rand(count, 3).argsort(dim=1)` gives a random order of the axes for each point.
#
# For evenly spread points, large sides would need more points. You may ignore this here.
#
# </details>


# %%
def e3(half: torch.Tensor, count: int, sharp: float) -> torch.Tensor:
    """Points (count, 3) on a box, a share of them on its edges."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """Count how many coordinates are at their limit."""
    torch.manual_seed(0)
    half = torch.tensor([0.5, 0.2, 0.3])
    points = answer(half, 1000, 0.25)
    assert points.shape == (1000, 3), "Return one row for each point."
    assert (points.abs() <= half + 1e-6).all(), "Some points lie outside the box."
    at_limit = ((points.abs() - half).abs() < 1e-6).sum(dim=1)
    assert (at_limit >= 1).all(), "Some points lie inside the box, not on its surface."
    assert abs(int((at_limit >= 2).sum()) - 250) <= 2, "A quarter must lie on edges."
    corners = points[at_limit >= 2].sign().unique(dim=0)
    assert len(corners) >= 8, "All parts of the box need points."
    along = (points[at_limit == 2] / half).abs().min(dim=1).values
    assert along.std() > 0.1, "Spread the points along the edges."


# %% [markdown]
# ## ch09.e4 (core): does the order matter?
#
# Write a test that every encoder of sets must pass. Your function gets an encoder and some points. It returns `True` when the order of the points does not matter. One of our two examples only looks right for some orders.
#
# <details><summary>Hint</summary>
#
# Try several random orders, not one. Computers round sums a little differently in each order, so allow a tiny difference.
#
# </details>


# %%
def e4(encoder, points: torch.Tensor) -> bool:
    """True when the encoder ignores the order of the points (count, 3)."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """Three encoders: a good one, a bad one, and one that is bad only sometimes."""
    torch.manual_seed(0)
    points = torch.randn(40, 3)
    assert answer(lambda p: p.exp().sum(dim=0), points) is True, "A sum ignores the order."
    weights = torch.arange(40.0)[:, None]
    assert answer(lambda p: (p * weights).sum(dim=0), points) is False, "This one uses the order."

    def often_right(p: torch.Tensor) -> torch.Tensor:
        """The largest values, but the last ten points are forgotten."""
        return p[:30].max(dim=0).values

    assert answer(often_right, points) is False, "Try more orders: this one is right by luck."


# %% [markdown]
# ## ch09.e5 (stretch): ask only near the surface
#
# Reading a grid with 128 cells per side takes 2 million questions. Most of them are far from the surface. Return the inside of a shape on a grid with `n` cells per side, as `True` and `False`. Use at most 40% of the usual number of questions.
#
# `distance` takes points (count, 3) and returns true distances.
#
# <details><summary>Hint</summary>
#
# Ask first on a grid with `n / 4` cells per side. A cell of this coarse grid has a diagonal of 1.73 · 4 / n. If the distance at its center is larger than half of the diagonal, the whole cell lies on one side of the surface. Ask again only in the other cells.
#
# </details>


# %%
def e5(distance, n: int) -> torch.Tensor:
    """True inside the shape, (n, n, n)."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """A sphere, with a counter for the questions."""
    asked = []

    def distance(points: torch.Tensor) -> torch.Tensor:
        """A sphere that counts how often it is asked."""
        asked.append(len(points))
        return points.norm(dim=-1) - 0.31

    n = 48
    found = answer(distance, n)
    right = cell_centers(n).norm(dim=-1) < 0.31
    assert found.shape == (n, n, n) and torch.equal(found.bool(), right), "Some cells are wrong."
    share = sum(asked) / n**3
    assert share <= 0.4, f"You asked {share:.0%} of the usual questions."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch09.e1": lambda: check_e1(e1),
            "ch09.e2": lambda: check_e2(e2),
            "ch09.e3": lambda: check_e3(e3),
            "ch09.e4": lambda: check_e4(e4),
            "ch09.e5": lambda: check_e5(e5),
        }
    )
