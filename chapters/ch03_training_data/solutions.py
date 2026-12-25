# %% [markdown]
# # Worked solutions: from messy models to training data
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import torch

from flow3d.core.exercises import check_all
from flow3d.core.metrics import overlap_matrix

from exercises import SAMPLES, check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch03.e1: share points by area
#
# In real code we do not hand out exact numbers. We draw each point at random, with these shares as chances.


# %%
def e1(areas: list[float], count: int) -> list[float]:
    """Points for each triangle."""
    return [count * area / sum(areas) for area in areas]


# %% [markdown]
# ## ch03.e2: five licenses
#
# A needs a credit, and D needs nothing. B, C and E are out. For C you could write to the creator and ask.


# %%
def e2() -> set[str]:
    """The letters of the usable objects."""
    return {"A", "D"}


# %% [markdown]
# ## ch03.e3: a dataset card
#
# Your own words may differ. The counts and the licenses must be right.


# %%
def e3() -> dict:
    """A complete dataset card."""
    size = sum(f.stat().st_size for f in SAMPLES.glob("*.glb"))
    return {
        "id": "samples",
        "source_url": "https://github.com/truongpx396/flow-3d-latent-from-scratch",
        "revision": "the version of this repository",
        "license": "MIT",
        "object_licenses": ["CC0-1.0"],
        "commercial_use": True,
        "objects": {"all": 11},
        "bytes": {"all": size},
        "categories": {"clean": 8, "damaged": 3},
        "filters": ["two copies", "loose triangles", "two objects in one file"],
        "split_rule": "Near copies form a group, and a number made from the name picks the split",
        "known_problems": "Far too few shapes to train on, no colors, and mostly furniture",
        "alternative": "The formula shapes of chapter 00",
        "sample": "data/samples",
    }


# %% [markdown]
# ## ch03.e4: turned copies
#
# This makes the check four times as slow. For large datasets, one first turns each object into a standard direction.


# %%
def e4(a: torch.Tensor, b: torch.Tensor) -> float:
    """The best overlap over four turns."""
    turned = torch.stack([torch.rot90(b, k, dims=(0, 2)) for k in range(4)])
    return overlap_matrix(a[None], turned).max().item()


# %% [markdown]
# ## ch03.e5: measure a leak
#
# With the careless split, the test grades memory. The careful split still has a small leak, because neighbors in the row of balls are similar too.


# %%
def e5(grids: torch.Tensor, splits: list[str]) -> float:
    """Share of test shapes with a near copy in training."""
    test = torch.tensor([part == "test" for part in splits])
    best = overlap_matrix(grids[test], grids[~test]).max(dim=1).values
    return (best > 0.7).float().mean().item()


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch03.e1": lambda: check_e1(e1),
            "ch03.e2": lambda: check_e2(e2),
            "ch03.e3": lambda: check_e3(e3),
            "ch03.e4": lambda: check_e4(e4),
            "ch03.e5": lambda: check_e5(e5),
        }
    )
