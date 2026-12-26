# %% [markdown]
# # Exercises: is it really good?
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import torch

from flow3d.core.device import seeded
from flow3d.core.exercises import check_all
from flow3d.core.metrics import overlap
from flow3d.core.surface import grid_to_mesh
from flow3d.eval.shape import shape_error
from flow3d.simple.toy_furniture import furniture_grids, random_furniture

# %% [markdown]
# ## ch18.e1 (warm-up): an F-score from distances
#
# You get two lists of distances: from each true point to the nearest new point, and from each new point to the nearest true point. Return the F-score. Points with a distance of at most `close` count as close.
#
# <details><summary>Hint</summary>
#
# First calculate both shares, as in "Work it out on paper". If both are 0, the F-score is 0.
#
# </details>


# %%
def e1(from_true: list[float], from_new: list[float], close: float) -> float:
    """The F-score."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """A partly good shape, a perfect one, and one that is far away."""
    ours = answer([0.0, 0.1, 0.0, 0.5], [0.0, 0.1], 0.2)
    assert abs(ours - 6 / 7) < 1e-6, "The shares are 3/4 and 2/2."
    assert answer([0.0], [0.0], 0.1) == 1, "A perfect copy has the F-score 1."
    assert answer([5.0], [5.0], 0.1) == 0, "Nothing is close, so the F-score is 0."


# %% [markdown]
# ## ch18.e2 (warm-up): which score sees it?
#
# Four models have one problem each. Choose the score that shows the problem best: "worst", "angle", "coverage" or "copies".
#
# - "bumps": the surface is rough like sand.
# - "no legs": one leg is missing in some shapes.
# - "one idea": the model always makes the same table.
# - "good memory": the model hands out its training shapes.
#
# <details><summary>Hint</summary>
#
# Look at both tables in the lesson: the six chairs and the five "models".
#
# </details>


# %%
def e2() -> dict[str, str]:
    """For "bumps", "no legs", "one idea" and "good memory": the name of a score."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """Each score fits exactly one problem."""
    ours = answer()
    assert ours["bumps"] == "angle", "Bumps hardly move the surface, but they turn it."
    assert ours["no legs"] == "worst", "A missing leg leaves some points very far away."
    assert ours["one idea"] == "coverage", "One table can mark only one real shape."
    assert ours["good memory"] == "copies", "Copies look perfect to every other score."


# %% [markdown]
# ## ch18.e3 (core): a good score, a useless shape
#
# Now you are the cheater. You get the distance grid of a chair, 64 cells per side. Damage it so that nobody would want the chair, but keep the F-score at 2% above 0.9. The overlap with the good chair must drop below 0.75.
#
# <details><summary>Hint</summary>
#
# The F-score only looks at the *surface*. What happens inside the chair? A cell with a positive distance is empty.
#
# </details>


# %%
def e3(grid: torch.Tensor) -> torch.Tensor:
    """A damaged copy of the grid that still gets a good F-score."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """A thin shell, or anything else that fools the score."""
    chair = furniture_grids(random_furniture(1, 4, ("chair",)), 64)[0]
    ours = answer(chair.clone())
    score = shape_error(grid_to_mesh(chair), grid_to_mesh(ours))["fscore_2pct"]
    shared = overlap(chair[None], ours[None]).item()
    assert shared < 0.75, f"The overlap is still {shared:.2f}. Damage more."
    assert score > 0.9, f"The F-score fell to {score:.2f}. The surface must stay in place."


# %% [markdown]
# ## ch18.e4 (core): which ideas really helped?
#
# You tried three ideas. For each one you have the range of the difference to the old model, for an F-score. Return the names of the ideas that really helped.
#
# There is a trap: a gain must also be large enough to matter. Leave out ideas whose *whole range* lies below `useful`.
#
# <details><summary>Hint</summary>
#
# An idea helped when `low` is above 0. It may matter when `high` is at least `useful`.
#
# </details>


# %%
def e4(ranges: dict[str, tuple[float, float]], useful: float) -> list[str]:
    """The names of the ideas that helped, in the same order."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """Luck, a real gain, a tiny gain and a loss."""
    ranges = {"wider": (-0.01, 0.05), "longer": (0.02, 0.06), "tuned": (0.001, 0.003),
              "faster": (-0.08, -0.03)}  # fmt: skip
    assert answer(ranges, 0.01) == ["longer"], "Only one idea has a clear and useful gain."
    assert answer(ranges, 0.0) == ["longer", "tuned"], "Now the tiny gain counts, too."


# %% [markdown]
# ## ch18.e5 (stretch): copies in disguise
#
# A model hands out training shapes, but it turns some of them by 90, 180 or 270 degrees around the vertical axis. Then `copying` misses them. Write a check that also finds turned copies. Return one True or False for each new shape: True when its overlap with a training shape is above 0.95 in *any* of the four directions.
#
# <details><summary>Hint</summary>
#
# `torch.rot90(grids, k, dims=(1, 3))` turns a batch of grids around the y axis. Use `overlap_matrix` from `flow3d.core.metrics` for each k from 0 to 3.
#
# </details>


# %%
def e5(new: torch.Tensor, training: torch.Tensor) -> torch.Tensor:
    """True for each new shape that is a copy, also when it was turned."""
    raise NotImplementedError


def check_e5(answer) -> None:
    """Six turned copies and six honest shapes."""
    training = furniture_grids(random_furniture(40, 3, ("sofa", "bed", "chair")), 32)
    turns = torch.randint(0, 4, (6,), generator=seeded(2)).tolist()
    stolen = torch.stack([torch.rot90(training[i], k, (0, 2)) for i, k in enumerate(turns)])
    honest = furniture_grids(random_furniture(6, 11, ("shelf",)), 32)
    ours = answer(torch.cat([stolen, honest]), training)
    assert ours[:6].all(), "Some turned copies were not found."
    assert not ours[6:].any(), "Some honest shapes were called copies."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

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
