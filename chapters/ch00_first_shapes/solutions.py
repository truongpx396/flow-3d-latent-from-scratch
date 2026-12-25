# %% [markdown]
# # Worked solutions: your first 3D shapes
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import torch

from flow3d.core.exercises import check_all
from flow3d.core.metrics import nearest_training_shape

from exercises import check_e1, check_e2, check_e3, check_e4

# %% [markdown]
# ## ch00.e1: count the solid cells
#
# We average over the three grid directions and keep the batch.


# %%
def e1(grids: torch.Tensor) -> torch.Tensor:
    """The share of solid cells of each shape."""
    return (grids < 0).float().mean(dim=(1, 2, 3))


# %% [markdown]
# ## ch00.e2: your own mix of shapes
#
# Rings are harder. A ring is thin, so a small error breaks it. A capsule is thick, and it stays in one piece even when the surface is bumpy.


# %%
def e2() -> list[str]:
    """Changes for the settings file."""
    return ['data.categories=["ring","capsule"]', "run.seed=7", "train.steps=300"]


# %% [markdown]
# ## ch00.e3: does it copy?
#
# Comparing gives True or False for each shape. Their average is the share.


# %%
def e3(made: torch.Tensor, training: torch.Tensor, limit: float = 0.98) -> float:
    """The share of new shapes that look like copies."""
    overlap, _ = nearest_training_shape(made, training)
    return (overlap > limit).float().mean().item()


# %% [markdown]
# ## ch00.e4: fit into a time limit
#
# Rounding down is the safe choice, because a run that is too long gets cut off.


# %%
def e4(seconds_per_step: float, minutes: float) -> int:
    """Steps that fit into the time, in whole hundreds."""
    return int(round(0.9 * minutes * 60 / seconds_per_step, 6) // 100 * 100)


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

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
