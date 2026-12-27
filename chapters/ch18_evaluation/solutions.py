# %% [markdown]
# # Worked solutions: is it really good?
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import torch

from flow3d.core.exercises import check_all
from flow3d.core.metrics import overlap_matrix

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch18.e1: an F-score from distances
#
# The two shares have names in the literature: the first is called *recall*, the second *precision*.


# %%
def e1(from_true: list[float], from_new: list[float], close: float) -> float:
    """The F-score."""
    r = sum(d <= close for d in from_true) / len(from_true)
    p = sum(d <= close for d in from_new) / len(from_new)
    return 2 * r * p / (r + p) if r + p else 0.0


# %% [markdown]
# ## ch18.e2: which score sees it?
#
# In real life, a model has several problems at once. Then you need all scores together.


# %%
def e2() -> dict[str, str]:
    """For "bumps", "no legs", "one idea" and "good memory": the name of a score."""
    return {"bumps": "angle", "no legs": "worst", "one idea": "coverage", "good memory": "copies"}


# %% [markdown]
# ## ch18.e3: a good score, a useless shape
#
# We make the chair hollow. Its shell is thin like paper, and the new inner surface lies close to the old one. So the F-score stays high. A 3D printer would make an empty skin, and the chair would break at once. The overlap sees this, because it looks at the volume.


# %%
def e3(grid: torch.Tensor) -> torch.Tensor:
    """A damaged copy of the grid that still gets a good F-score."""
    wall = 1 / 64  # one cell
    return torch.maximum(grid, -(grid + wall))


# %% [markdown]
# ## ch18.e4: which ideas really helped?
#
# With many objects, even a tiny gain becomes "real". Real does not mean important. So also ask how large the gain is.


# %%
def e4(ranges: dict[str, tuple[float, float]], useful: float) -> list[str]:
    """The names of the ideas that helped, in the same order."""
    return [name for name, (low, high) in ranges.items() if low > 0 and high >= useful]


# %% [markdown]
# ## ch18.e5: copies in disguise
#
# A careful check would also look for mirrored copies, and for copies with another size.


# %%
def e5(new: torch.Tensor, training: torch.Tensor) -> torch.Tensor:
    """True for each new shape that is a copy, also when it was turned."""
    best = [overlap_matrix(torch.rot90(new, k, (1, 3)), training).amax(1) for k in range(4)]
    return torch.stack(best).amax(0) > 0.95


# %% [markdown]
# ## Check the solutions

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch18.e1": lambda: check_e1(e1),
            "ch18.e2": lambda: check_e2(e2),
            "ch18.e3": lambda: check_e3(e3),
            "ch18.e4": lambda: check_e4(e4),
            "ch18.e5": lambda: check_e5(e5),
        }
    )
