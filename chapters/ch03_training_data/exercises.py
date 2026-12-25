# %% [markdown]
# # Exercises: from messy models to training data
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
from pathlib import Path

import torch

from flow3d.core.conventions import cell_centers, l_shape_distance
from flow3d.core.exercises import check_all
from flow3d.data.credits import card_problems

SAMPLES = Path(__file__).resolve().parents[2] / "data" / "samples"

# %% [markdown]
# ## ch03.e1 (warm-up): share points by area
#
# You get the areas of some triangles, and a number of points. Return how many points each triangle should get. The numbers need not be whole.
#
# <details><summary>Hint</summary>
#
# The share of a triangle is its area divided by the sum of all areas.
#
# </details>


# %%
def e1(areas: list[float], count: int) -> list[float]:
    """Points for each triangle."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """The example of the lesson, and three triangles."""
    assert [round(n) for n in answer([6, 1], 700)] == [600, 100], "The lesson finds 600 and 100."
    assert [round(n) for n in answer([1, 1, 2], 100)] == [25, 25, 50]


# %% [markdown]
# ## ch03.e2 (warm-up): five licenses
#
# Which of these objects may go into our training data? Return the letters.
#
# - A: a chair with the license `CC-BY-4.0`, and the creator is named
# - B: a lamp with the license `CC-BY-NC-4.0`
# - C: a car without any license text, free to download
# - D: a vase with `CC0-1.0`
# - E: a table with `CC-BY-ND-4.0`
#
# <details><summary>Hint</summary>
#
# The letters `NC` forbid commercial use, and the letters `ND` forbid changed versions. Free to download does not mean free to use.
#
# </details>


# %%
def e2() -> set[str]:
    """The letters of the usable objects."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """One mistake at a time."""
    chosen = set(answer())
    for letter, why in (("B", "NC"), ("C", "no license"), ("E", "ND")):
        assert letter not in chosen, f"{letter} may not be used: {why}."
    assert chosen == {"A", "D"}, "You left out an object that may be used."


# %% [markdown]
# ## ch03.e3 (core): a dataset card
#
# Write a dataset card for the folder `data/samples`, as a dictionary. It needs every field in `flow3d.data.credits.CARD_FIELDS`. Look into the folder and into `data/cards/formula-shapes.md` for help. Put all eleven objects into the group "all" for `objects`, and sort them into the categories "clean" and "damaged".
#
# Be honest in `known_problems`. That field helps the next person most.
#
# <details><summary>Hint</summary>
#
# `sum(f.stat().st_size for f in SAMPLES.glob("*.glb"))` gives the number of bytes. The files `broken_chair`, `loose_triangles` and `chair_and_lamp` are damaged.
#
# </details>


# %%
def e3() -> dict:
    """A complete dataset card."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """The same rules as for real cards, and the right counts."""
    card = answer()
    problems = card_problems(card)
    assert not problems, "Your card has problems: " + "; ".join(problems)
    files = list(SAMPLES.glob("*.glb"))
    assert card["objects"] == {"all": len(files)}, "Count the .glb files in the folder."
    assert card["categories"] == {"clean": 8, "damaged": 3}, "Three files are damaged."
    assert card["bytes"] == {"all": sum(f.stat().st_size for f in files)}, "Count the bytes."
    assert len(card["known_problems"]) > 20, "Say a little more about the problems."


# %% [markdown]
# ## ch03.e4 (core): turned copies
#
# Someone turned a chair by 90 degrees around the up axis. Our copy check misses it. Return the highest overlap of two distance grids (n, n, n) over all four quarter turns.
#
# <details><summary>Hint</summary>
#
# `torch.rot90(grid, k, dims=(0, 2))` turns a grid k times around the y axis. The overlap is the number of shared cells divided by the number of joined cells.
#
# </details>


# %%
def e4(a: torch.Tensor, b: torch.Tensor) -> float:
    """The best overlap over four turns."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """The "L" in four directions, and a mirrored one."""
    grid = l_shape_distance(cell_centers(24))
    for k in range(4):
        found = answer(grid, torch.rot90(grid, k, dims=(0, 2)))
        assert abs(found - 1) < 1e-6, f"You missed the copy that was turned {k} times."
    assert answer(grid, grid.flip(2)) < 0.95, "A mirrored L is not a turned copy."


# %% [markdown]
# ## ch03.e5 (stretch): measure a leak
#
# You get distance grids (count, n, n, n) and their splits. Return the share of test shapes that have a near copy in the training split. A near copy has an overlap above 0.7.
#
# Run this on every dataset you download. Many famous ones have a leak.
#
# <details><summary>Hint</summary>
#
# `flow3d.core.metrics.overlap_matrix(test, train)` compares every test shape with every training shape.
#
# </details>


# %%
def e5(grids: torch.Tensor, splits: list[str]) -> float:
    """Share of test shapes with a near copy in training."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """Ten balls of clearly different size, each stored twice."""
    centers = cell_centers(24)
    radii = torch.linspace(0.12, 0.48, 10).repeat_interleave(2)
    balls = centers.norm(dim=-1)[None] - radii[:, None, None, None]
    careful = ["test" if i < 4 else "train" for i in range(20)]
    careless = ["test" if i % 2 else "train" for i in range(20)]
    grids = balls[torch.arange(20)]
    assert answer(grids, careless) == 1, "Here every test shape has a copy in training."
    assert answer(grids, careful) < 0.6, "Here most test shapes have no copy in training."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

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
