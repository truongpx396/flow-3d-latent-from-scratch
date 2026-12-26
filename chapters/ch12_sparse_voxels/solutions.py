# %% [markdown]
# # Worked solutions: working only where the surface is
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
from dataclasses import replace

import torch

from flow3d.core.exercises import check_all
from flow3d.models.sparse.tensor import Sparse

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch12.e1: a neighbor by its key
#
# 36 means x + 1 = 3 and y + 1 = 6, so the cell is (2, 5). The neighbor (1, 5) has the key 26, which is in the list. The neighbor (2, 6) has the key 37, which is not.


# %%
def e1() -> tuple[tuple[int, int], bool, bool]:
    """The cell with the key 36, and whether the two neighbors are active."""
    return (2, 5), True, False


# %% [markdown]
# ## ch12.e2: a convolution on three cells
#
# The first two cells are neighbors, so they get 10 · 1 + 2 = 12 and 10 · 2 + 1 = 21. The third cell is alone and gets 10 · 4 = 40.


# %%
def e2() -> tuple[float, float, float]:
    """The new values of the three cells."""
    return 12.0, 21.0, 40.0


# %% [markdown]
# ## ch12.e3: memory from an area
#
# The layer of active cells has the volume area · 2/n. One cell has the volume 1/n³. So there are 2 · area · n² active cells.
#
# A chair with an area of 2, at 256 cells per side, 10 layers and 64 channels, needs about 0.67 GB. The full cube would need 43 GB.


# %%
def e3(area: float, n: int, layers: int, channels: int) -> float:
    """Gigabytes for the values of one object with n cells per side."""
    return 2 * area * n**2 * layers * channels * 4 / 1e9


# %% [markdown]
# ## ch12.e4: two lists become one batch
#
# The object number is the first digit of the key. So all cells of later lists come after those of earlier ones, and nothing has to be sorted.


# %%
def e4(lists: list[Sparse]) -> Sparse:
    """One batch with the objects of all lists."""
    cells, before = [], 0
    for x in lists:
        move = torch.tensor([before, 0, 0, 0])
        cells.append(x.cells + move)
        before += x.batch
    values = torch.cat([x.values for x in lists])
    return replace(lists[0], cells=torch.cat(cells), values=values, batch=before)


# %% [markdown]
# ## ch12.e5: attention in small windows
#
# With these numbers, `to_rows` could build one row for each window instead of one for each object. Many large models do this, and move the windows by half their size in every second layer. Otherwise a message could never leave its window.


# %%
def e5(x: Sparse, window: int) -> torch.Tensor:
    """The window number of each cell, (count,)."""
    corner = torch.cat([x.cells[:, :1], x.cells[:, 1:] // window], dim=1)
    return corner.unique(dim=0, return_inverse=True)[1]


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch12.e1": lambda: check_e1(e1),
            "ch12.e2": lambda: check_e2(e2),
            "ch12.e3": lambda: check_e3(e3),
            "ch12.e4": lambda: check_e4(e4),
            "ch12.e5": lambda: check_e5(e5),
        }
    )
