# %% [markdown]
# # Worked solutions: fine shapes in few tokens
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import torch

from flow3d.core.conventions import Mesh
from flow3d.core.exercises import check_all

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch13.e1: squeeze a tiny brick
#
# The average is (0 + 2 − 1 + 1) / 4 = 0.5. Along x, the rows have the averages 1 and 0, so the slope is −1. Along y, the columns have the averages −0.5 and 1.5, so the slope is 2.
#
# The decoder gives 0.5 + 0.5 − 1 = 0 for the first cell, and the others fit too. The brick is flat, so it comes back exactly.


# %%
def e1() -> tuple[tuple[float, float, float], bool]:
    """The three numbers, and whether the brick comes back without an error."""
    return (0.5, -1.0, 2.0), True


# %% [markdown]
# ## ch13.e2: which side is it?
#
# The first brick touches 0.8, so it is outside. The third one lies between −0.9 and −0.7, so it is inside. The fifth one touches 1.0, so it is outside.


# %%
def e2() -> tuple[int, int, int]:
    """The sides of the first, the third and the fifth brick."""
    return 1, -1, 1


# %% [markdown]
# ## ch13.e3: be generous with children
#
# A limit of 0.5 is the same as a score above 0. With a lower limit, holes become rare, and the list becomes a little longer.


# %%
def e3(scores: torch.Tensor, limit: float) -> torch.Tensor:
    """Which children to keep: (count, 8), True or False."""
    keep = scores.sigmoid() > limit
    keep[torch.arange(len(scores)), scores.argmax(dim=1)] = True
    return keep


# %% [markdown]
# ## ch13.e4: how thin may a sheet be?
#
# Rows of centers are 1/n apart. A sheet with the thickness t catches one of them with the chance t · n, and never misses when t is at least 1/n. For 0.004, that means 250 cells per side. Then there is only one row inside, so the surface is still rough. Two or three rows are better.


# %%
def e4(t: float, n: int) -> float:
    """The chance that a flat sheet is found."""
    return min(1.0, t * n)


def e4_cells() -> int:
    """Cells per side for a sheet that is 0.004 thick."""
    return round(1 / 0.004)


# %% [markdown]
# ## ch13.e5: count the holes
#
# The same count tells you whether any mesh is closed. Chapter 03 used a similar test to clean the training data.


# %%
def e5(mesh: Mesh) -> int:
    """How many edges belong to only one triangle."""
    faces = torch.as_tensor(mesh.faces)
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).sort(dim=1).values
    return int((edges.unique(dim=0, return_counts=True)[1] == 1).sum())


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch13.e1": lambda: check_e1(e1),
            "ch13.e2": lambda: check_e2(e2),
            "ch13.e3": lambda: check_e3(e3),
            "ch13.e4": lambda: check_e4(e4, e4_cells),
            "ch13.e5": lambda: check_e5(e5),
        }
    )
