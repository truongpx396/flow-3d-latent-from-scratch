# %% [markdown]
# # Worked solutions: shapes as sets of vectors
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import torch

from flow3d.core.conventions import cell_centers
from flow3d.core.exercises import check_all

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch09.e1: one vector by hand
#
# The shares are 1/4 and 3/4. So the vector gets a quarter of (8, 0) and three quarters of (0, 4). That makes (2, 3).


# %%
def e1() -> tuple[float, float]:
    """The two numbers of the vector."""
    return 0.25 * 8, 0.75 * 4


# %% [markdown]
# ## ch09.e2: numbers to store
#
# The grid has 2,097,152 numbers, the codes have 32,768, and the set has 8,192. The set would stay the same size for a finer grid.


# %%
def e2() -> tuple[int, int, int]:
    """Numbers in the grid, in the codes, and in the set."""
    return 128**3, 16**3 * 8, 512 * 16


# %% [markdown]
# ## ch09.e3: points on sharp edges
#
# We start inside the box and push one or two coordinates to their limit. Which ones is random for each point.


# %%
def e3(half: torch.Tensor, count: int, sharp: float) -> torch.Tensor:
    """Points (count, 3) on a box, a share of them on its edges."""
    points = torch.rand(count, 3) * 2 - 1
    pushed = torch.where(torch.arange(count) < round(count * sharp), 2, 1)
    order = torch.rand(count, 3).argsort(dim=1)
    limit = torch.where(torch.rand(count, 3) < 0.5, -1.0, 1.0)
    return torch.where(order < pushed[:, None], limit, points) * half


# %% [markdown]
# ## ch09.e4: does the order matter?
#
# Twenty orders catch the third encoder almost surely. For each axis, it is wrong when the largest value lands among the last ten points.


# %%
def e4(encoder, points: torch.Tensor) -> bool:
    """True when the encoder ignores the order of the points (count, 3)."""
    first = encoder(points)
    orders = [torch.randperm(len(points)) for _ in range(20)]
    return all(torch.allclose(encoder(points[o]), first, rtol=1e-4) for o in orders)


# %% [markdown]
# ## ch09.e5: ask only near the surface
#
# Large models do the same when they write a mesh. A distance is a promise: nothing of the surface is closer than this. So one question can settle 64 small cells.


# %%
def e5(distance, n: int) -> torch.Tensor:
    """True inside the shape, (n, n, n)."""
    coarse = distance(cell_centers(n // 4).reshape(-1, 3)).view(n // 4, n // 4, n // 4)
    unsure = coarse.abs() <= 0.5 * 3**0.5 * 4 / n

    def finer(grid: torch.Tensor) -> torch.Tensor:
        """Repeat every cell four times along each axis."""
        return grid.repeat_interleave(4, 0).repeat_interleave(4, 1).repeat_interleave(4, 2)

    inside, ask = finer(coarse < 0), finer(unsure)
    inside[ask] = distance(cell_centers(n)[ask]) < 0
    return inside


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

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
