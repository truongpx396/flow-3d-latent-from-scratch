# %% [markdown]
# # Exercises: your first 3D shapes
#
# Replace each `raise NotImplementedError` with your answer. Then run `python exercises.py` in this folder. It tells you which answers are right.

# %%
import torch

from flow3d.core.exercises import check_all
from flow3d.core.metrics import nearest_training_shape
from flow3d.core.settings import load
from flow3d.simple.shapes import FormulaShapes, distance_grids, random_shapes

# %% [markdown]
# ## ch00.e1 (warm-up): count the solid cells
#
# Return the share of cells that lie inside each shape. `grids` has the shape `(batch, n, n, n)`, and the result has the shape `(batch,)`.
#
# <details><summary>Hint</summary>
#
# Inside means negative. `(grids < 0).float()` gives ones and zeros. Their average is the share.
#
# </details>


# %%
def e1(grids: torch.Tensor) -> torch.Tensor:
    """The share of solid cells of each shape."""
    raise NotImplementedError


def check_e1(answer) -> None:
    """A ball of radius 0.5 fills 52% of its cube."""
    grids = distance_grids(random_shapes(3, 0, ("sphere",)), 32)
    share = answer(grids)
    assert share.shape == (3,), "Return one number per shape."
    assert (share - 0.5236).abs().max() < 0.01, "A ball should fill about 52% of its cube."


# %% [markdown]
# ## ch00.e2 (core): your own mix of shapes
#
# Return a list of setting changes that trains on rings and capsules only, with seed 7 and 300 steps. Then try them: `uv run flow3d milestone m1 ...`. Which family is harder to learn?
#
# <details><summary>Hint</summary>
#
# Each change looks like `section.name=value`, for example `train.batch_size=32`. Look up the names in `configs/smoke.toml`. A list is written `["a","b"]`.
#
# </details>


# %%
def e2() -> list[str]:
    """Changes for the settings file."""
    raise NotImplementedError


def check_e2(answer) -> None:
    """Load the settings with the changes, and look at the shapes they give."""
    settings = load("configs/smoke.toml", answer())
    assert settings.run.seed == 7, "The seed should be 7."
    assert settings.train.steps == 300, "Train for 300 steps."
    families = set(FormulaShapes(settings).shapes("train").names())
    assert families == {"ring", "capsule"}, "Use only rings and capsules."


# %% [markdown]
# ## ch00.e3 (core): does it copy?
#
# Return the share of new shapes whose overlap with some training shape is above `limit`. A share near 1 with a limit of 0.98 is a warning sign.
#
# <details><summary>Hint</summary>
#
# `nearest_training_shape(made, training)` returns the best overlap of each new shape, and which training shape it was.
#
# </details>


# %%
def e3(made: torch.Tensor, training: torch.Tensor, limit: float = 0.98) -> float:
    """The share of new shapes that look like copies."""
    raise NotImplementedError


def check_e3(answer) -> None:
    """Two exact copies among four shapes."""
    training = distance_grids(random_shapes(20, 1, ("box",)), 16)
    fresh = distance_grids(random_shapes(2, 2, ("ring",)), 16)
    assert nearest_training_shape(fresh, training)[0].max() < 0.9
    share = answer(torch.cat([training[:2], fresh]), training)
    assert abs(share - 0.5) < 1e-6, "Two of these four shapes are copies, so the share is 0.5."


# %% [markdown]
# ## ch00.e4 (stretch): fit into a time limit
#
# You know the seconds per step and the minutes you have. Return the largest number of steps that fits, in whole hundreds. Keep 10% of the time free for the report.
#
# <details><summary>Hint</summary>
#
# Change the minutes into seconds and take 90% of them. Divide by the seconds per step. Then round down to whole hundreds with `// 100 * 100`.
#
# </details>


# %%
def e4(seconds_per_step: float, minutes: float) -> int:
    """Steps that fit into the time, in whole hundreds."""
    raise NotImplementedError


def check_e4(answer) -> None:
    """Three cases worked out by hand."""
    assert answer(0.1, 5) == 2700, "0.9 x 5 x 60 / 0.1 = 2700."
    assert answer(0.25, 3) == 600, "0.9 x 3 x 60 / 0.25 = 648, so 600 in whole hundreds."
    assert answer(10, 1) == 0, "When nothing fits, return 0."


# %% [markdown]
# ## Check your answers
#
# Run this file to see your progress.

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch00.e1": lambda: check_e1(e1),
            "ch00.e2": lambda: check_e2(e2),
            "ch00.e3": lambda: check_e3(e3),
            "ch00.e4": lambda: check_e4(e4),
        }
    )
